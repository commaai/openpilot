from __future__ import annotations
import functools
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models.helpers import embed, kv_update, make_lin, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.qwen35 import Qwen35Config

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = Qwen35Config.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  attn_i = next((i for i in range(c.n_blk) if not c.ssm_layers[i]), None)
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights[f"blk.{attn_i}.attn_k.weight"].shape[0]) // c.head_dim if attn_i is not None else c.n_kv_heads
  qd, vd = c.n_k_heads * c.head_k_dim, c.n_v_heads * c.head_v_dim
  conv_ch, rep = 2 * qd + vd, c.n_v_heads // c.n_k_heads

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)

  _lin = make_lin(weights)
  kvs = {i: Tensor.zeros(2, 1, n_kv, max_phys, c.head_dim, dtype=dtypes.half, device=None if isinstance(dev, tuple) else dev)
         for i in range(c.n_blk) if not c.ssm_layers[i]}
  if isinstance(dev, tuple): kvs = {i: kv.shard(dev, 2) for i, kv in kvs.items()}
  conv_states = {i: Tensor.zeros(1, c.conv_kernel - 1, conv_ch, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  rec_states = {i: Tensor.zeros(1, c.n_v_heads, c.head_v_dim, c.head_k_dim, device=dev) for i in range(c.n_blk) if c.ssm_layers[i]}
  frq_t = rope_freqs(c.rope_dim, flen, c.rope_theta, dev)
  Tensor.realize(*kvs.values(), *conv_states.values(), *rec_states.values(), frq_t)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T, T_pad = tokens.shape[1], tokens.max_shape[1]
    symbolic, initial = isinstance(T, UOp), Tensor(start_pos).eq(0)
    x = embed(weights["token_embd.weight"], tokens.to(dev)).float()
    for i in range(c.n_blk):
      p = f"blk.{i}."
      h = rmsnorm(x, weights[p+"attn_norm.weight"], c.norm_eps)
      if c.ssm_layers[i]:
        qkv = _lin(p+"attn_qkv.weight", h)
        out_gate = _lin(p+"attn_gate.weight", h).reshape(1, T, c.n_v_heads, c.head_v_dim)
        beta = _lin(p+"ssm_beta.weight", h).sigmoid().reshape(1, T, c.n_v_heads)
        log_alpha = ((_lin(p+"ssm_alpha.weight", h).float() + weights[p+"ssm_dt.bias"].float()).softplus()
                     * weights[p+"ssm_a"].float()).reshape(1, T, c.n_v_heads, 1)
        cs_t = conv_states[i]
        window = initial.where(0, cs_t).cat(qkv.cast(cs_t.dtype), dim=1).pad_to((1, c.conv_kernel - 1 + T_pad, conv_ch)).contiguous()
        conv_store = cs_t.uop.store(window[:, T:T + c.conv_kernel - 1].uop)
        cw = weights[p+"ssm_conv1d.weight"].flatten(1)
        conv = functools.reduce(lambda a, b: a + b, (window[:, j:j + T_pad] * cw[:, j] for j in range(c.conv_kernel))).silu()
        if symbolic:
          out_gate = out_gate.pad_to((1, T_pad, c.n_v_heads, c.head_v_dim))
          beta, log_alpha = beta.pad_to((1, T_pad, c.n_v_heads)), log_alpha.pad_to((1, T_pad, c.n_v_heads, 1))
        q, k, v = conv.split([qd, qd, vd], dim=-1)
        q, k = (((z.reshape(1, T_pad, c.n_k_heads, c.head_k_dim).rmsnorm(eps=1e-6 / c.head_k_dim) / c.head_k_dim**0.5)
                 .repeat(1, 1, rep, 1).transpose(1, 2)) for z in (q, k))
        q = q * c.head_k_dim**-0.5
        v = v.reshape(1, T_pad, c.n_v_heads, c.head_v_dim).transpose(1, 2)
        core = unwrap(ops.gated_delta(q, k, v, beta.transpose(1, 2).float(), log_alpha.transpose(1, 2).exp(),
                                      Tensor(rec_states[i].uop.after(conv_store)), start_pos, T)).transpose(1, 2)
        z = (rmsnorm(core, weights[p+"ssm_norm.weight"], c.norm_eps) * out_gate.silu()).cast(x.dtype).contiguous()
        if symbolic: z = z[:, :T]
        sub = _lin(p+"ssm_out.weight", z.reshape(1, T, -1))
      else:
        qg = _lin(p+"attn_q.weight", h).reshape(1, T, c.n_heads, 2, c.head_dim)
        q, gate = qg[:, :, :, 0, :].transpose(1, 2), qg[:, :, :, 1, :].reshape(1, T, c.n_heads * c.head_dim)
        k = _lin(p+"attn_k.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
        v = _lin(p+"attn_v.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
        q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
        frq = frq_t[start_pos:start_pos + T]
        q, k = apply_rope(q, frq, interleaved=False), apply_rope(k, frq, interleaved=False)
        assigned_kv = kv_update(kvs[i].transpose(0, 1), Tensor.stack(k, v, dim=1), start_pos)
        attn = unwrap(ops.flash_attn(q, assigned_kv, (start_pos,), sw=0, causal=True, ring=0)).transpose(1, 2).reshape(1, T, -1)
        sub = _lin(p+"attn_output.weight", attn * gate.sigmoid())
      x = x + sub
      h = rmsnorm(x, weights[p+"post_attention_norm.weight"], c.norm_eps)
      x = x + _lin(p+"ffn_down.weight", _lin(p+"ffn_gate.weight", h).silu() * _lin(p+"ffn_up.weight", h))

    lg = _lin("output.weight", rmsnorm(x[:, -1:], weights["output_norm.weight"], c.norm_eps))[:, 0].to(tokens.device)
    return sample(lg, temperature, c.vocab_size)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, recurrent=any(c.ssm_layers))
