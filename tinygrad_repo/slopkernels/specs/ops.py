from __future__ import annotations
import math
from tinygrad import Tensor

def rmsnorm(x:Tensor, w:Tensor|None, eps:float) -> Tensor:
  y = x.float() * (x.float().square().mean(-1, keepdim=True) + eps).rsqrt()
  return y if w is None else y * w.float()

def linear(x:Tensor, w:Tensor) -> Tensor: return x.linear(w.transpose())

def rope_freqs(dim:int, end:int, theta:float, device:str|tuple[str, ...]|None=None) -> Tensor:
  freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2) / dim))
  freqs = Tensor.arange(end).unsqueeze(1) * freqs.unsqueeze(0)
  return freqs.cos().cat(freqs.sin(), dim=-1).clone(device)

def apply_rope(x:Tensor, freqs:Tensor, interleaved:bool=False) -> Tensor:
  if (n := freqs.shape[-1]) < x.shape[-1]: return apply_rope(x[..., :n], freqs, interleaved).cat(x[..., n:], dim=-1)
  if interleaved: x = x.rearrange("b h t (d two) -> b h t (two d)", two=2)
  cos, sin = freqs.unsqueeze(-3).chunk(2, dim=-1)
  x1, x2 = x.chunk(2, dim=-1)
  y = (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
  return y.rearrange("b h t (two d) -> b h t (d two)", two=2) if interleaved else y

def causal_sdpa(q:Tensor, k:Tensor, v:Tensor, window:int=0) -> Tensor:
  T = q.shape[2]
  q_pos, k_pos = Tensor.arange(T).to(q.device).reshape(1, 1, T, 1), Tensor.arange(T).to(q.device).reshape(1, 1, 1, T)
  valid = (k_pos <= q_pos) & (k_pos > q_pos - window) if window else (k_pos <= q_pos)
  mask = valid.where(0.0, -math.inf).cast(q.dtype)
  return q.scaled_dot_product_attention(k, v, attn_mask=mask, enable_gqa=True)

def finalize_logits(logits:Tensor, vocab_size:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
  logits = logits.float() * scale
  if softcap: logits = (logits / softcap).tanh() * softcap
  if (pad := int(logits.shape[-1]) - vocab_size) > 0: logits = logits[..., :vocab_size].pad((0, pad), value=-math.inf)
  return logits
