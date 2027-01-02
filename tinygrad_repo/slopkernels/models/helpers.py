from __future__ import annotations
from typing import Callable
from tinygrad import Tensor, UOp, dtypes
from tinygrad.helpers import round_up
from tinygrad.llm import ops
from tinygrad.llm.gguf import find_packed
from slopkernels.specs.ops import finalize_logits, linear

def prefill_sizes(max_context:int, chunk_sizes:tuple[int, ...]|None) -> tuple[tuple[int, ...], int, int]:
  default_cs: tuple[int, ...] = ((64, 256) if max_context >= 512 else (32,) if max_context >= 32 else ())
  cs_list = tuple(sorted(set(chunk_sizes if chunk_sizes is not None else default_cs)))
  assert all(cs >= 32 and cs % 32 == 0 and cs <= max_context for cs in cs_list), f"invalid prefill chunk_sizes={cs_list}"
  return cs_list, max_context + max(cs_list, default=1) - 1, round_up(max_context, 64)

def embed(w:Tensor, idx:Tensor) -> Tensor:
  if w.uop.axis is None: return w[idx]
  return (Tensor.arange(w.shape[0]) == idx.unsqueeze(-1)).unsqueeze(-1).where(w, 0).sum(-2, dtype=w.dtype)

def kv_update(cache:Tensor, kv:Tensor, sp:int|UOp, ring:int=0) -> Tensor:
  p = sp % ring if ring else sp
  if not ring or kv.max_shape[3] == 1: return Tensor(cache.uop.after(cache[:, :, :, p:p + kv.shape[3]].uop.store(kv.cast(cache.dtype).uop)))
  in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(kv.shape[3])).reshape(1, 1, 1, ring, 1)
  vp = kv.cast(cache.dtype).pad_to((*kv.shape[:3], ring, kv.shape[4]))
  rolled = vp.cat(vp, dim=3)[:, :, :, ring - p:2 * ring - p]
  return Tensor(cache.uop.after(cache.uop.store(in_range.where(rolled, cache).uop)))

def make_lin(weights:dict[str, Tensor]) -> Callable[[str, Tensor], Tensor]:
  packed = {k: (fp[0], fp[1], int(w.shape[1]), int(w.shape[0]), w.uop.axis)
            for k, w in weights.items() if w.ndim == 2 and (fp := find_packed(w, int(w.shape[-1]))) is not None}
  def _lin(key:str, x:Tensor) -> Tensor:
    if (p := packed.get(key)) is not None:
      if (o := ops.linear_quant(p[1], x, p[0], in_features=p[2], out_features=p[3], shard_axis=p[4])) is not None: return o
    elif (o := ops.linear_dense(weights[key], x)) is not None: return o
    return linear(x, weights[key])
  return _lin

def sample(lg:Tensor, temperature:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  logits = finalize_logits(lg, vocab_size, scale, softcap) / temperature.float().maximum(1e-12)
  gumbel = logits - Tensor.rand_like(logits).maximum(1e-12).log().neg().log()
  return (ret if (ret := ops.argmax(gumbel, keepdim=True)) is not None else gumbel.argmax(-1, keepdim=True)).cast(dtypes.int32)
