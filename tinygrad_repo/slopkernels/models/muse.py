from __future__ import annotations
from tinygrad import Tensor, TinyJit, UOp, dtypes
from tinygrad.helpers import round_up, unwrap
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models.helpers import embed, kv_update, make_lin, prefill_sizes, sample
from slopkernels.specs.ops import apply_rope, rmsnorm, rope_freqs
from slopkernels.specs.muse import MuseConfig

def build(kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  c, dev = MuseConfig.from_kv(kv, weights, max_context), weights["token_embd.weight"].device
  weights = {k: v for k, v in weights.items() if not k.startswith("blk.") or int(k.split(".")[1]) < c.n_blk}
  # may exceed c.n_kv_heads when from_gguf repeats K/V weights for shard > n_kv_heads
  n_kv = int(weights["blk.0.attn_k.weight"].shape[0]) // c.head_dim

  cs_list, flen, max_phys = prefill_sizes(c.max_context, chunk_sizes)
  ring_n = round_up(max(c.sw * 2, c.sw + max(cs_list, default=1)), 64) if c.sw > 0 else max_phys
  ring = ring_n if any(c.swa_layers) and ring_n < c.max_context else 0

  _lin = make_lin(weights)
  kvs = [Tensor.zeros(2, 1, n_kv, ring if ring and c.swa_layers[i] else max_phys, c.head_dim,
                      dtype=dtypes.half, device=None if isinstance(dev, tuple) else dev) for i in range(c.n_blk)]
  if isinstance(dev, tuple): kvs = [kv.shard(dev, 2) for kv in kvs]
  frq_t = rope_freqs(c.head_dim, flen, c.rope_theta, dev)
  Tensor.realize(*kvs, frq_t)

  def _step(tokens:Tensor, temperature:Tensor, start_pos:int|UOp) -> Tensor:
    T = tokens.shape[1]
    x = rmsnorm(embed(weights["token_embd.weight"], tokens.to(dev)), None, c.norm_eps)
    for i in range(c.n_blk):
      p, is_swa = f"blk.{i}.", c.swa_layers[i]
      ring_i, sw_i = (ring if is_swa else 0), (c.sw if is_swa else 0)
      h = rmsnorm(x, weights[p+"attn_norm.weight"], c.norm_eps)
      q = _lin(p+"attn_q.weight", h).reshape(1, T, c.n_heads, c.head_dim).transpose(1, 2)
      k = _lin(p+"attn_k.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
      v = _lin(p+"attn_v.weight", h).reshape(1, T, n_kv, c.head_dim).transpose(1, 2)
      gate = _lin(p+"attn_gate.weight", h)
      q, k = rmsnorm(q, weights[p+"attn_q_norm.weight"], c.norm_eps), rmsnorm(k, weights[p+"attn_k_norm.weight"], c.norm_eps)
      if c.rope_layers[i]:
        frq = frq_t[start_pos:start_pos + T]
        q, k = apply_rope(q, frq, interleaved=True), apply_rope(k, frq, interleaved=True)
      assigned_kv = kv_update(kvs[i].transpose(0, 1), Tensor.stack(k, v, dim=1), start_pos, ring_i)
      attn = unwrap(ops.flash_attn(q, assigned_kv, (start_pos,), sw=sw_i, causal=True, ring=ring_i)).transpose(1, 2).reshape(1, T, -1)
      x = x + rmsnorm(_lin(p+"attn_output.weight", attn * gate.sigmoid()), weights[p+"post_attention_norm.weight"], c.post_norm_eps)
      h = rmsnorm(x, weights[p+"ffn_norm.weight"], c.norm_eps)
      ff = _lin(p+"ffn_down.weight", _lin(p+"ffn_gate.weight", h).silu() * _lin(p+"ffn_up.weight", h))
      x = x + rmsnorm(ff, weights[p+"post_ffw_norm.weight"], c.post_norm_eps)

    lg = _lin("output.weight", rmsnorm(x[:, -1:], weights["output_norm.weight"], c.norm_eps))[:, 0].to(tokens.device)
    return sample(lg, temperature, c.vocab_size, c.logit_scale, c.logit_softcap)

  return LLMRunner({cs: TinyJit(_step) for cs in (1, *cs_list)}, weights, c.max_context, c.sw, ring)
