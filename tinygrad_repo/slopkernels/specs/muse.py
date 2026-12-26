from __future__ import annotations
from dataclasses import dataclass
from tinygrad import Tensor
from slopkernels.specs.ops import apply_rope, causal_sdpa, finalize_logits, linear, rmsnorm, rope_freqs

@dataclass(frozen=True)
class MuseConfig:
  n_blk: int
  n_heads: int
  n_kv_heads: int
  head_dim: int
  vocab_size: int
  max_context: int
  sw: int
  swa_layers: tuple[bool, ...]
  rope_layers: tuple[bool, ...]
  rope_theta: float
  norm_eps: float
  post_norm_eps: float
  logit_scale: float
  logit_softcap: float

  @staticmethod
  def from_kv(kv:dict, weights:dict[str, Tensor], max_context:int|None=None) -> MuseConfig:
    a, n_blk = "muse-glimmer", kv["muse-glimmer.block_count"] - kv.get("muse-glimmer.nextn_predict_layers", 0)
    n_heads, n_kv_heads = kv[f"{a}.attention.head_count"], kv[f"{a}.attention.head_count_kv"]
    head_dim = kv.get(f"{a}.attention.key_length", kv[f"{a}.embedding_length"] // n_heads)
    sw, pat = kv.get(f"{a}.attention.sliding_window", 0), kv.get(f"{a}.attention.sliding_window_pattern", 0)
    swa_pat = (tuple(bool(x) for x in pat[:n_blk]) if isinstance(pat, list) else
               tuple((i + 1) % pat != 0 for i in range(n_blk)) if isinstance(pat, int) and pat > 0 else ())
    ctx = kv[f"{a}.context_length"]
    return MuseConfig(
      n_blk=n_blk, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=head_dim,
      vocab_size=kv.get(f"{a}.vocab_size", len(kv.get("tokenizer.ggml.tokens", ())) or int(weights["token_embd.weight"].shape[0])),
      max_context=min(max_context, ctx) if max_context is not None else ctx, sw=sw,
      swa_layers=swa_pat or (bool(sw),) * n_blk, rope_layers=swa_pat or (True,) * n_blk,
      rope_theta=kv.get(f"{a}.rope.freq_base", 10000.0), norm_eps=kv.get(f"{a}.attention.layer_norm_rms_epsilon", 1e-6),
      post_norm_eps=1e-8, logit_scale=kv.get(f"{a}.logit_scale", 1.0), logit_softcap=kv.get(f"{a}.final_logit_softcapping", 0.0),
    )

def muse_spec(tokens:Tensor, w:dict[str, Tensor], c:MuseConfig) -> Tensor:
  B, T = int(tokens.shape[0]), int(tokens.shape[1])
  x = rmsnorm(w["token_embd.weight"][tokens.to(w["token_embd.weight"].device)], None, c.norm_eps)
  freqs = rope_freqs(c.head_dim, T, c.rope_theta, x.device)
  for i in range(c.n_blk):
    p, is_swa = f"blk.{i}.", c.swa_layers[i]
    h = rmsnorm(x, w[p+"attn_norm.weight"], c.norm_eps)
    q = linear(h, w[p+"attn_q.weight"]).reshape(B, T, c.n_heads, c.head_dim).transpose(1, 2)
    k = linear(h, w[p+"attn_k.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
    v = linear(h, w[p+"attn_v.weight"]).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
    gate = linear(h, w[p+"attn_gate.weight"])
    q, k = rmsnorm(q, w[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, w[p+"attn_k_norm.weight"], c.norm_eps)
    if c.rope_layers[i]: q, k = apply_rope(q, freqs, interleaved=True), apply_rope(k, freqs, interleaved=True)
    attn = causal_sdpa(q, k, v, window=c.sw if is_swa else 0).transpose(1, 2).reshape(B, T, -1)
    x = x + rmsnorm(linear(attn * gate.sigmoid(), w[p+"attn_output.weight"]), w[p+"post_attention_norm.weight"], c.post_norm_eps)
    h = rmsnorm(x, w[p+"ffn_norm.weight"], c.norm_eps)
    ff = linear(linear(h, w[p+"ffn_gate.weight"]).silu() * linear(h, w[p+"ffn_up.weight"]), w[p+"ffn_down.weight"])
    x = x + rmsnorm(ff, w[p+"post_ffw_norm.weight"], c.post_norm_eps)
  return finalize_logits(linear(rmsnorm(x, w["output_norm.weight"], c.norm_eps), w["output.weight"]), c.vocab_size, c.logit_scale, c.logit_softcap)
