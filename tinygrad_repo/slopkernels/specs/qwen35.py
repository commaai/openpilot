from __future__ import annotations
from dataclasses import dataclass
import functools
from tinygrad import Tensor
from slopkernels.specs.ops import apply_rope, causal_sdpa, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class Qwen35Config:
  n_blk: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  rope_dim: int
  vocab_size: int
  max_context: int
  rope_theta: float
  norm_eps: float
  ssm_layers: tuple[bool, ...]
  conv_kernel: int
  n_k_heads: int
  n_v_heads: int
  head_k_dim: int
  head_v_dim: int

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> Qwen35Config:
    a = "qwen35"
    n_blk = kv[f"{a}.block_count"] - kv.get(f"{a}.nextn_predict_layers", 0)
    n_heads = kv[f"{a}.attention.head_count"]
    head_dim = kv.get(f"{a}.attention.key_length", kv[f"{a}.embedding_length"] // n_heads)
    interval = kv.get(f"{a}.full_attention_interval", 4)
    ssm_layers = (tuple(bool(x) for x in kv[f"{a}.attention.recurrent_layers"][:n_blk]) if f"{a}.attention.recurrent_layers" in kv
                  else tuple((i + 1) % interval != 0 for i in range(n_blk)))
    ctx, n_v = kv[f"{a}.context_length"], kv[f"{a}.ssm.time_step_rank"]
    return Qwen35Config(
      n_blk=n_blk, n_heads=n_heads, n_kv_heads=kv[f"{a}.attention.head_count_kv"], head_dim=head_dim,
      rope_dim=kv.get(f"{a}.rope.dimension_count", head_dim),
      vocab_size=len(kv.get("tokenizer.ggml.tokens", ())) or kv.get(f"{a}.vocab_size", int(weights["token_embd.weight"].shape[0])),
      max_context=min(max_context, ctx) if max_context is not None else ctx,
      rope_theta=kv.get(f"{a}.rope.freq_base", 10000000.0), norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6),
      ssm_layers=ssm_layers, conv_kernel=kv[f"{a}.ssm.conv_kernel"], n_k_heads=kv[f"{a}.ssm.group_count"],
      n_v_heads=n_v, head_k_dim=kv[f"{a}.ssm.state_size"], head_v_dim=kv[f"{a}.ssm.inner_size"] // n_v,
    )

def qwen35_spec(tokens:Tensor, w:dict[str, Tensor], c:Qwen35Config) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  x = w["token_embd.weight"][tokens.to(w["token_embd.weight"].device)].float()
  freqs = rope_freqs(c.rope_dim, T, c.rope_theta, x.device)
  for i in range(c.n_blk):
    p = f"blk.{i}."
    h = rmsnorm(x, w[p+"attn_norm.weight"], c.norm_eps)
    if c.ssm_layers[i]:
      qkv = linear(h, w[p+"attn_qkv.weight"]).float()
      gate = linear(h, w[p+"attn_gate.weight"]).float().reshape(B, T, c.n_v_heads, c.head_v_dim)
      beta = linear(h, w[p+"ssm_beta.weight"]).float().sigmoid().reshape(B, T, c.n_v_heads).transpose(1, 2)
      alpha = ((linear(h, w[p+"ssm_alpha.weight"]).float() + w[p+"ssm_dt.bias"].float()).softplus() * w[p+"ssm_a"].float())
      alpha = alpha.reshape(B, T, c.n_v_heads, 1).transpose(1, 2).exp()
      cw = w[p+"ssm_conv1d.weight"].float().flatten(1)
      padded = qkv.pad((None, (c.conv_kernel - 1, 0), None))
      conv = functools.reduce(lambda a, b: a + b, (padded[:, j:j + T] * cw[:, j] for j in range(c.conv_kernel))).silu()
      qd = c.n_k_heads * c.head_k_dim
      q, k, v = conv.split([qd, qd, c.n_v_heads * c.head_v_dim], dim=-1)
      rep = c.n_v_heads // c.n_k_heads
      q, k = (((zr := z.reshape(B, T, c.n_k_heads, c.head_k_dim)) * (zr.square().sum(-1, keepdim=True) + 1e-6).rsqrt())
              .repeat(1, 1, rep, 1).transpose(1, 2) for z in (q, k))
      q = q * (c.head_k_dim ** -0.5)
      v = v.reshape(B, T, c.n_v_heads, c.head_v_dim).transpose(1, 2)
      state = Tensor.zeros(B, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=x.device)
      outs = []
      for t in range(T):
        s1 = state * alpha[:, :, t:t + 1]
        delta = (v[:, :, t].unsqueeze(-1) - (s1 * k[:, :, t].unsqueeze(-2)).sum(-1, keepdim=True)) * beta[:, :, t].unsqueeze(-1).unsqueeze(-1)
        state = s1 + delta * k[:, :, t].unsqueeze(-2)
        outs.append((state * q[:, :, t].unsqueeze(-2)).sum(-1))
      core = Tensor.stack(*outs, dim=1)
      z = rmsnorm(core, w[p+"ssm_norm.weight"], c.norm_eps) * gate.silu()
      sub = linear(z.reshape(B, T, -1), w[p+"ssm_out.weight"])
    else:
      qg = linear(h, w[p+"attn_q.weight"]).reshape(B, T, c.n_heads, 2, c.head_dim)
      q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(B, T, c.n_heads * c.head_dim)
      k = linear(h, w[p+"attn_k.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      v = linear(h, w[p+"attn_v.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
      q, k = rmsnorm(q, w[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, w[p+"attn_k_norm.weight"], c.norm_eps)
      q, k = apply_rope(q, freqs, interleaved=False), apply_rope(k, freqs, interleaved=False)
      attn = causal_sdpa(q, k, v).transpose(1, 2).reshape(B, T, -1)
      sub = linear(attn * gate.sigmoid(), w[p+"attn_output.weight"])
    x = x + sub
    h = rmsnorm(x, w[p+"post_attention_norm.weight"], c.norm_eps)
    x = x + linear(linear(h, w[p+"ffn_gate.weight"]).silu() * linear(h, w[p+"ffn_up.weight"]), w[p+"ffn_down.weight"])
  return finalize_logits(linear(rmsnorm(x, w["output_norm.weight"], c.norm_eps), w.get("output.weight", w["token_embd.weight"])), c.vocab_size)
