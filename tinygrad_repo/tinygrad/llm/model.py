from __future__ import annotations
import copy, enum, functools, itertools, json, math, pathlib, re
from dataclasses import dataclass, replace
from typing import Callable
from tinygrad import Tensor, nn, UOp, TinyJit, getenv, function, dtypes, Device
from tinygrad.llm import ops
from tinygrad.llm.gguf import gguf_parse, gguf_shard, GGUFPackedTable, _GGML_QUANT, find_packed
from tinygrad.llm.hf import hf_load
from tinygrad.llm.ops import amd_custom_kernels_supported
from tinygrad.llm.runner import LLMRunner
from tinygrad.uop.ops import resolve, smax, ssimplify
from tinygrad.helpers import SLOP, unwrap, round_up, ceildiv, get_child

StartPos = tuple[int|UOp, ...]
Sublayer = Callable[[Tensor], tuple[Tensor, Tensor|None]]

# ***** linear & MoE layers (pure tinygrad math + optional custom kernel speedup) *****

def fp8_matmul(x:Tensor, weight:Tensor, scale:Tensor, block_size:tuple[int, int]) -> Tensor:
  block_n, block_k = block_size
  n, k = weight.shape[-2:]
  x_blocks = x.float().pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... t g k -> ... g t k")
  w_blocks = weight.pad((0, -k % block_k)).unflatten(-1, (-1, block_k)).rearrange("... n g k -> ... g k n")
  limit = 224.0 if weight.dtype == dtypes.fp8e4m3fnuz else 448.0
  x_scale = x_blocks.abs().max(-1, keepdim=True).clamp(min_=1e-10) / limit
  partials = ((x_blocks / x_scale).clamp(-limit, limit).cast(weight.dtype).contiguous().float() @ w_blocks.float()).contiguous()
  return (partials * x_scale * scale.transpose(-1, -2).repeat_interleave(block_n, -1)[..., None, :n]).sum(-3).cast(x.dtype)

def _default_chunk_size(c:TransformerConfig, dev:str|tuple[str, ...]|None) -> int:
  if (t := ops.amd_target(dev)) is None or t[0] not in (11, 12) or c.max_context < 512 or c.head_dim % 64 or not 64 <= c.head_dim <= 512: return 32
  if (ssm := c.ssm) is not None and ((isinstance(dev, tuple) and ssm.kda) or ssm.state_size % 32
      or not 32 <= ssm.state_size <= 256 or (ssm.inner_size // ssm.time_step_rank) % 4): return 32
  if c.rel_attn is not None: return 256 if c.max_context % 64 == 0 and c.n_heads // c.n_kv_heads <= 8 else 32
  return 256 if not (c.sliding_window > 65536 or c.attn_sinks or c.indexer or c.kv_lora_rank or c.compress_ratios or c.max_context % 32) else 32

class Linear(nn.Linear):
  ggml_type:int|None = None
  packed:Tensor|None = None
  use_custom_quant = True
  shard_axis:int|None = None
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  def __init__(self, in_features:int, out_features:int, bias=True, groups:int=1):
    super().__init__(in_features, out_features, bias)
    self.in_features, self.out_features, self.groups = in_features, out_features, groups
  def set_quantized(self, decoded:Tensor):
    self.weight = decoded
    if (found:=find_packed(decoded, self.in_features)) is None: return
    self.ggml_type, self.packed, self.shard_axis = found[0], found[1], decoded.uop.axis

  def __call__(self, x:Tensor) -> Tensor:
    out = self._forward(x)
    return out if self.scale is None else out * self.scale

  def _forward(self, x:Tensor) -> Tensor:
    if self.weight_scale_inv is not None:
      out = fp8_matmul(x, self.weight, self.weight_scale_inv, self.weight_block_size)
      return out + self.bias if self.bias is not None else out
    if self.use_custom_quant and amd_custom_kernels_supported((self.packed if self.packed is not None else self.weight).device):
      if self.ggml_type is None: self.set_quantized(self.weight)
      custom = (ops.linear_quant(self.packed, x, self.ggml_type, in_features=self.in_features, out_features=self.out_features,
                                 groups=self.groups, shard_axis=self.shard_axis, bias=self.bias)
                if self.ggml_type is not None and self.packed is not None
                else (ops.linear_dense(self.weight, x, bias=self.bias) if self.groups == 1 else None))
      if custom is not None: return custom
    if self.groups > 1:
      out = (x.unsqueeze(-2) @ self.weight.reshape(self.groups, -1, self.in_features).transpose(-1, -2)).squeeze(-2)
      return out if self.bias is None else out + self.bias.reshape(self.groups, -1)
    return super().__call__(x)

class ExpertWeights:
  """Like Linear but with num_experts dimension. Weight shape: (num_experts, out_features, in_features)."""
  ggml_type:int|None = None
  packed:Tensor|None = None
  use_custom_quant = True
  scale:Tensor|None = None
  weight_scale_inv:Tensor|None = None
  weight_block_size:tuple[int, int] = (128, 128)
  def __init__(self, num_experts:int, in_features:int, out_features:int, bias:bool=False):
    self.in_features, self.weight = in_features, Tensor.zeros(num_experts, out_features, in_features)
    if bias: self.bias = Tensor.zeros(num_experts, out_features)
  def set_quantized(self):
    if (found:=find_packed(self.weight, self.in_features)) is not None: self.ggml_type, self.packed = found
  def __call__(self, sel:Tensor, x:Tensor) -> Tensor:
    if self.weight_scale_inv is not None:
      ret = fp8_matmul(x.unsqueeze(-2), self.weight[sel], self.weight_scale_inv[sel], self.weight_block_size).squeeze(-2)
    else:
      if self.use_custom_quant and self.ggml_type is None and amd_custom_kernels_supported(self.weight.device):
        self.set_quantized()
        if self.ggml_type is None: self.use_custom_quant = False
      if (self.use_custom_quant and self.ggml_type is not None and self.packed is not None
          and not (self.weight.uop.axis == 0 and hasattr(self, 'bias'))
          and (out := ops.expert_moe(self.packed, self.weight, sel, x, self.ggml_type)) is not None): ret = out
      else: ret = (x.unsqueeze(-2) @ self.weight[sel].transpose(-1, -2)).contiguous().squeeze(-2)
    if self.scale is not None: ret = ret * self.scale[sel].unsqueeze(-1)
    return ret if not hasattr(self, 'bias') else ret + self.bias[sel]

class ExpertGating(enum.IntEnum):
  SOFTMAX = 1
  SIGMOID = 2
  SOFTMAX_WEIGHT = 3  # softmax over the top-k selected logits
  SQRT_SOFTPLUS = 4

@dataclass(frozen=True)
class YaRNConfig:
  factor: float
  orig_ctx_len: int
  beta_fast: float
  beta_slow: float
  mscale: float|None = None

@functools.cache
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, device:str|tuple[str, ...]|None=None, yarn:YaRNConfig|None=None) -> Tensor:
  freqs = 1.0 / (theta ** (Tensor.arange(0, dim, 2) / dim))
  concentration = 1.0
  if yarn is not None and yarn.factor > 1.0:
    concentration = 0.1 * math.log(yarn.factor) + 1.0 if yarn.mscale is None else 1.0
    d_half = dim // 2
    low = max(0, math.floor(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_fast * 2 * math.pi)) / math.log(theta)))
    high = min(dim-1, math.ceil(d_half * math.log(yarn.orig_ctx_len / (yarn.beta_slow * 2 * math.pi)) / math.log(theta)))
    interp = 1 - ((Tensor.arange(d_half).float() - low) / max(0.001, high-low)).clamp(0, 1)
    freqs = freqs * interp + (freqs / yarn.factor) * (1 - interp)
  freqs = Tensor.arange(end).unsqueeze(dim=1) * freqs.unsqueeze(dim=0)
  return (freqs.cos() * concentration).cat(freqs.sin() * concentration, dim=-1).clone(device)

def gated_activation(gate:Tensor, up:Tensor, config:TransformerConfig) -> Tensor:
  alpha, limit, up_bias, situ = config.swiglu_alpha, config.swiglu_limit, config.swiglu_up_bias, config.situ
  if situ is not None: return (gate / situ[0]).tanh() * situ[0] * gate.sigmoid() * (up / situ[1]).tanh() * situ[1]
  if limit is not None and limit > 0: gate, up = gate.clamp(max_=limit), up.clamp(-limit, limit)
  # TODO: remove the need for this contiguous
  return gate * (gate * alpha).sigmoid().contiguous() * (up + up_bias)

def apply_rope(x:Tensor, freqs_cis:Tensor, interleaved:bool=False, last:bool=False) -> Tensor:
  # rotates freqs_cis.shape[-1] dims of x: the leading dims by default, the trailing dims if last=True
  if (n:=freqs_cis.shape[-1]) < x.shape[-1]:
    if last: return x[..., :-n].cat(apply_rope(x[..., -n:], freqs_cis, interleaved), dim=-1)
    return apply_rope(x[..., :n], freqs_cis, interleaved).cat(x[..., n:], dim=-1)
  assert x.shape[-1] % 2 == 0
  if interleaved: x = x.rearrange("b h t (d two) -> b h t (two d)", two=2)
  cos, sin = freqs_cis.unsqueeze(-3).chunk(2, dim=-1)
  x1, x2 = x.chunk(2, dim=-1)
  x = (x1 * cos - x2 * sin).cat(x2 * cos + x1 * sin, dim=-1)
  return x.rearrange("b h t (two d) -> b h t (d two)", two=2) if interleaved else x

def _update_cache(cache:Tensor, value:Tensor, start_pos:StartPos, dim:int, ring:int=0) -> Tensor:
  assert not ring or value.max_shape[dim] <= ring, "chunk too big for the ring cache"
  def store(c:Tensor, v:Tensor, pos:int|UOp) -> UOp:
    p = pos % ring if ring else pos
    if not ring or v.max_shape[dim] == 1:
      return c.shrink(tuple((p, p+v.shape[dim]) if i == dim else None for i in range(c.ndim))).uop.store(v.cast(c.dtype).uop)
    in_range = ((Tensor.arange(ring) + Tensor(ring - p)) % ring < Tensor(v.shape[dim])).reshape(tuple(ring if i == dim else 1 for i in range(c.ndim)))
    vp = v.cast(c.dtype).pad_to(tuple(ring if i == dim else s for i, s in enumerate(v.shape)))
    rolled = vp.cat(vp, dim=dim).shrink(tuple((ring-p, 2*ring-p) if i == dim else None for i in range(c.ndim)))
    return c.uop.store(in_range.where(rolled, c).uop)
  stores = ([store(cache, value, start_pos[0])] if len(start_pos) == 1 else [store(cache[b:b+1], value[b:b+1], p) for b, p in enumerate(start_pos)])
  return Tensor(cache.uop.after(*stores))

def _cache_prefix(cache:Tensor, start_pos:StartPos, n_tokens:int|UOp, dim:int) -> Tensor:
  end = ssimplify(smax(start_pos) + n_tokens)
  cache = cache.shrink(tuple((0, end) if i == dim else None for i in range(cache.ndim)))
  if len(start_pos) > 1:
    keys = Tensor.arange(end).reshape(tuple(end if i == dim else 1 for i in range(cache.ndim)))
    ends = (Tensor.stack(*(Tensor(p) for p in start_pos)) + Tensor(n_tokens)).reshape(len(start_pos), *((1,) * (cache.ndim-1)))
    cache = (keys < ends).where(cache, 0)  # future entries can be uninitialized, including NaNs
  return cache

def sink_attention(q:Tensor, k:Tensor, v:Tensor, mask:Tensor|None, sink:Tensor|None) -> Tensor:
  if sink is None: return q.scaled_dot_product_attention(k, v, attn_mask=mask, enable_gqa=True)
  if (g := int(q.shape[-3] // k.shape[-3])) > 1: k, v = k.repeat_interleave(g, dim=-3), v.repeat_interleave(g, dim=-3)
  qk = q.matmul(k.transpose(-2, -1), dtype=dtypes.float32) / math.sqrt(q.shape[-1])
  if mask is not None: qk = qk + mask
  qk, sink = qk.cast(q.dtype), sink.cast(q.dtype)
  m = qk.max(-1, keepdim=True).maximum(sink)
  w = (qk - m).exp()
  return (w / (w.sum(-1, keepdim=True) + (sink - m).exp())) @ v

def _ring_k_pos(sp:int|UOp, T:int|UOp, ring:int) -> Tensor:
  return Tensor(sp + T - ring) + (Tensor.arange(ring) + Tensor(ring - (sp + T) % ring)) % ring

def _causal_mask(x:Tensor, start_pos:StartPos, window:int=0, causal:bool=True, k_pos:Tensor|None=None) -> Tensor|None:
  T = x.shape[1]
  if len(start_pos) == 1 and not window and k_pos is None and (not causal or not resolve(T != 1)): return None
  sp = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1)
  q_pos = sp + (Tensor.arange(T).reshape(1, 1, T, 1) if causal else 0)
  kp = (Tensor.arange(ssimplify(smax(start_pos) + T)) if k_pos is None else k_pos).reshape(1, 1, 1, -1)
  valid = (kp <= q_pos) if causal else (kp < sp + Tensor(T))
  if window: valid = valid & (kp > q_pos-window)
  if k_pos is not None: valid = valid & (kp >= 0)
  return valid.where(0.0, -math.inf).cast(x.dtype)

def clip_norm(x:Tensor, limit:float) -> Tensor: return x * (limit / x.square().sum(-1, keepdim=True).sqrt().maximum(limit))

def permute_rope(w:Tensor, n_heads:int, rope_dim:int) -> Tensor:
  x = w.reshape(n_heads, w.shape[0]//n_heads, -1)
  prefix = x.shape[1]-rope_dim
  return x[:, :prefix].cat(x[:, prefix:].rearrange("n (h two) d -> n (two h) d", two=2), dim=1).reshape(w.shape)

def _idx_to_mask(idx:Tensor, n:int|UOp) -> Tensor:
  return (idx.unsqueeze(-1) == Tensor.arange(n, dtype=dtypes.int32)).any(-2)

def topk_mask(x:Tensor, k:int) -> Tensor:
  if (idx := ops.topk_indices(x, k)) is not None: return _idx_to_mask(idx, x.shape[-1])
  return x.zeros_like(dtype=dtypes.bool).scatter(-1, x.topk(k)[1], True)

def tempered_logits(logits:Tensor, temperature:Tensor, config:TransformerConfig) -> Tensor:
  logits = logits * config.logit_scale
  if (cap:=config.logit_softcap): logits = (logits / cap).tanh() * cap
  # mask instead of slicing so argmax keeps a splittable width
  if (pad:=logits.shape[-1] - config.vocab_size): logits = logits[..., :config.vocab_size].pad((0, pad), value=-math.inf)
  return logits / temperature.maximum(1e-12)

# Gumbel-max trick: argmax(logits/temp - log(-log(uniform))) is equivalent to sampling from softmax(logits/temp)
def _gumbel(x:Tensor) -> Tensor: return x - Tensor.rand_like(x).maximum(1e-12).log().neg().log()

def _argmax(x:Tensor, keepdim:bool=False) -> Tensor:
  return ret if (ret := ops.argmax(x, keepdim=keepdim)) is not None else x.argmax(-1, keepdim=keepdim)

def _verify_draft(logits:Tensor, draft_probs:Tensor, tokens:Tensor, temperature:Tensor) -> Tensor:
  target_probs, draft_tokens, greedy = (logits:=logits.contiguous()).softmax(-1), tokens[:, 1:], temperature.eq(0)
  target_p, draft_p = (probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1) for probs in (target_probs[:, :-1], draft_probs))
  residual = ((target_probs - draft_probs.pad((None, (0, 1), None))).relu() + target_probs * 1e-20).log()
  sampled = _argmax(greedy.where(logits, _gumbel(residual)))
  accepted = greedy.where(sampled[:, :-1] == draft_tokens, Tensor.rand_like(target_p) * draft_p < target_p)
  return accepted.where(draft_tokens, sampled[:, :-1]).cat(sampled[:, -1:], accepted.logical_not().cumsum(-1).eq(0).sum(-1, keepdim=True), dim=1)

def pairwise_topk(x: Tensor, k: int) -> tuple[Tensor, Tensor]:
  n = x.shape[-1]
  vals = Tensor.arange(n).reshape(1,1,n).cast(x.dtype).expand(x.shape)
  cmp = (x.unsqueeze(-1) > x.unsqueeze(-2)) | ((x.unsqueeze(-1) == x.unsqueeze(-2)) & \
    (Tensor.arange(n).reshape(1,1,n,1) < Tensor.arange(n).reshape(1,1,1,n)))
  sel = x.const_like(0).scatter(-1, cmp.sum(axis=-1).cast('int32'), vals)[:,:,n-k:].cast('int32')
  return x.gather(-1, sel), sel

def rolling_window(state:Tensor, x:Tensor, initial:Tensor) -> tuple[Tensor, UOp]:
  # assemble the window in a static-size buffer: [state | x rows | zero-pad], state is zeroed when initial
  T, T_pad = x.shape[1], x.max_shape[1]
  window = initial.where(0, state).cat(x.cast(state.dtype), dim=1).pad_to((x.shape[0], state.shape[1] + T_pad, *x.shape[2:])).contiguous()
  # the last state.shape[1] rows before the padding become the next state
  return window, state.uop.store(window[:, T:T+state.shape[1]].uop)

def short_conv(state:Tensor, x:Tensor, weight:Tensor, initial:Tensor, dilation:int=1, silu:bool=True) -> tuple[Tensor, UOp]:
  assert state.shape[1] == (weight.shape[-1]-1)*dilation, f"state has {state.shape[1]} rows, expected {(weight.shape[-1]-1)*dilation}"
  (window, store), T_pad = rolling_window(state, x, initial), x.max_shape[1]
  out = functools.reduce(lambda a,b: a+b, (window[:, i*dilation:i*dilation+T_pad] * weight[..., i] for i in range(weight.shape[-1])))
  return out.silu() if silu else out, store

@dataclass(frozen=True)
class SSMConfig:
  conv_kernel: int
  state_size: int
  group_count: int
  time_step_rank: int
  inner_size: int
  kda: bool = False
  gate_lower_bound: float|None = None  # kda: bounded decay gate
  full_rank: tuple[bool, bool] = (False, False)  # kda: the output (g) and decay (f) gates are full rank or low rank
  silu_gate: bool = False

@dataclass(frozen=True)
class HCConfig:  # manifold-constrained hyper-connections: count residual streams, mixed by a doubly stochastic matrix
  count: int
  sinkhorn_iters: int
  eps: float
  low_rank: int = 0
  head: bool = False
  pre_delayed: bool = False

@dataclass(frozen=True)
class PLEConfig:
  layers: tuple[int, ...]
  head_dim: int
  multipliers: tuple[int, ...]
  vocab_sizes: tuple[int, ...]
  pad: int
  conv_kernel: int
  token_map: tuple[int, ...] = ()
  offset: int = 0
  cut_at_pad: bool = True

  def layer(self, i:int) -> PLEConfig|None:
    if i not in self.layers: return None
    j, n, v = self.layers.index(i), len(self.layers), self.vocab_sizes
    mults, heads = len(self.multipliers) // n, len(v) // n
    return replace(self, multipliers=self.multipliers[j*mults:][:mults], vocab_sizes=v[j*heads:][:heads], offset=sum(v[:j*heads]))

@dataclass(frozen=True)
class IndexerCandsConfig:  # later indexers search only the top blocks of source_layer
  source_layer: int
  top_k_blocks: int
  block_size: int

@dataclass(frozen=True)
class IndexerConfig:  # select top_k tokens by scoring individual keys or pools of kpool keys
  n_heads: int
  head_dim: int
  top_k: int
  kpool: int = 1
  norm_eps: float = 1e-6
  rope_dim: int = 0
  rope_interleave: bool = True
  msa: bool = False
  qsa: bool = False
  candidates: IndexerCandsConfig|None = None

@dataclass(frozen=True)
class RelAttnConfig:  # relative position attention
  length: int
  extent: int
  qk_clip: float
  rel_clip: float
  log_scale_floor: int
  log_scale_alpha: float
  conv_kernel: int

@dataclass(frozen=True)
class LoopConfig:  # run blocks [start, end) count times
  start: int
  end: int
  count: int
  gate_rank: int

@dataclass(frozen=True)
class DFlashConfig:
  config: TransformerConfig
  target_layers: tuple[int, ...]
  block_size: int
  markov_rank: int
  n_draft: int = 3

@dataclass(frozen=True)
class TransformerConfig:
  num_blocks: int
  dim: int
  hidden_dim: int
  n_heads: int
  n_kv_heads: int
  norm_eps: float
  vocab_size: int
  head_dim: int
  rope_theta: float
  rope_dim: int
  v_head_dim: int
  yarn: YaRNConfig|None = None
  max_context: int = 0
  qk_norm: int = 0
  num_experts: int = 0
  num_experts_per_tok: int = 0
  norm_topk_prob: bool = False
  expert_gating_func: ExpertGating = ExpertGating.SOFTMAX
  expert_group_count: int = 0
  expert_group_used: int = 0
  q_lora_rank: int = 0
  kv_lora_rank: int = 0
  shared_expert_dim: int = 0
  ssm_layers: tuple[bool, ...] = ()
  attn_output_gate: bool = False
  attn_gate: bool = False
  attn_output_bias: bool = False
  attn_sinks: bool = False
  ssm: SSMConfig|None = None
  shared_expert_gate: bool = True
  leading_dense_blocks: int = 0
  dense_hidden_dim: int = 0
  routed_scaling_factor: float = 1.0
  qkv_bias: bool = False
  expert_bias: bool = False
  expert_proj_bias: bool = False
  swiglu_alpha: float = 1.0
  swiglu_limit: float|None = None
  swiglu_up_bias: float = 0.0
  sliding_window: int = 0
  sliding_window_layers: tuple[bool, ...] = ()
  rope_layers: tuple[bool, ...] = ()
  hc: HCConfig|None = None
  indexer: IndexerConfig|None = None
  ple: PLEConfig|None = None
  indexer_shared: tuple[bool, ...] = ()
  rope_interleave: bool = False
  expert_latent_dim: int = 0
  situ: tuple[float, float]|None = None
  attn_res_block_size: int = 0
  attn_res_new_block: bool = False
  attn_res_normed: bool = False
  attn_head_gate: bool = False
  mla_nope: bool = False  # NoPE (No Positional Embeddings)
  compress_ratios: tuple[int, ...] = ()
  kv_source_layers: tuple[int, ...] = ()
  indexer_candidates: IndexerCandsConfig|None = None
  compress_rope_theta: float = 0.0
  o_groups: int = 0
  o_lora_rank: int = 0
  hash_layers: int = 0
  expert_hash: bool = False
  expert_gate_up: bool = False
  token_embd_norm: bool = False
  post_norm_eps: float = 0.0
  padded_vocab_size: int = 0
  logit_scale: float = 1.0
  logit_softcap: float = 0.0
  rel_attn: RelAttnConfig|None = None
  loop: LoopConfig|None = None
  fused: frozenset[str] = frozenset()
  causal: bool = True
  dflash: DFlashConfig|None = None

class AttentionResidual:
  def __init__(self, config:TransformerConfig, new_block:bool=False, queries:int|None=None):
    self.weight = Tensor.zeros(config.dim) if queries is None else Tensor.zeros(queries, config.dim)
    self.norm_eps, self.new_block, self.normed = config.norm_eps, new_block, config.attn_res_normed

  def mix(self, xs:Tensor) -> Tensor:  # xs: (B, T, N, D) streams -> (B, T, D), or (B, T, Q, D) with Q queries
    if (out := ops.attn_res_mix(xs, self.weight, normed=self.normed, norm_eps=self.norm_eps)) is not None: return out
    xn = xs.rmsnorm(eps=self.norm_eps)
    scores = (xn.unsqueeze(-2) * self.weight.reshape(-1, xs.shape[-1])).sum(-1) * (int(xs.shape[-1])**-0.5 if self.normed else 1.0)
    out = (scores.softmax(2).unsqueeze(-1) * (xn if self.normed else xs).unsqueeze(3)).sum(2)
    return out if self.weight.ndim > 1 else out.squeeze(2)

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    out, aux = sublayer(self.mix(xs))
    # (B, T, N+1, D) if new_block else (B, T, N, D)
    return (xs.cat(out.unsqueeze(2), dim=2) if self.new_block else xs[:, :, :-1].cat(xs[:, :, -1:] + out.unsqueeze(2), dim=2)), aux, pre

def weighted_sum(xs:Tensor, w:Tensor) -> Tensor: return (xs * w.unsqueeze(-1)).sum(2)

class HyperConnection:
  def __init__(self, config:TransformerConfig, head:bool=False):
    self.count, self.eps, self.iters, self.norm_eps = (hc:=unwrap(config.hc)).count, hc.eps, hc.sinkhorn_iters, config.norm_eps
    self.pre_delayed = hc.pre_delayed
    self.fn = Linear(self.count * config.dim, (n:=self.count * (1 if head else 2 + self.count)), bias=False)
    self.base, self.scale = {"weight": Tensor.zeros(n)}, {"weight": Tensor.zeros(1 if head else 3)}

  def pre(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    base, scale, mix = self.base["weight"], self.scale["weight"], self.fn(xs.flatten(2).rmsnorm(eps=self.norm_eps))
    return (mix[..., :self.count] * scale[0] + base[:self.count]).sigmoid() + self.eps, mix

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    pre, mix = self.pre(xs)
    return weighted_sum(xs, pre), mix

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    """mHC: the sublayer sees a pre-weighted sum of the (B, T, hc, D) streams, its output is added back by post onto the streams mixed by comb"""
    if self.pre_delayed and pre is None: pre = Tensor([1.0] + [0.0] * (self.count - 1), device=xs.device)
    if (hc_c := ops.hc_coeffs(xs, self.fn, self.base["weight"], self.scale["weight"], count=self.count, iters=self.iters,
                              eps=self.eps, norm_eps=self.norm_eps)) is not None: own, post, comb = hc_c
    else:
      (own, mix), base, scale = self.pre(xs), self.base["weight"], self.scale["weight"]
      post = (mix[..., self.count:2*self.count] * scale[1] + base[self.count:2*self.count]).sigmoid() * 2
      comb = (mix[..., 2*self.count:] * scale[2] + base[2*self.count:]).reshape(*mix.shape[:-1], self.count, self.count).softmax(-1) + self.eps
      # sinkhorn: normalize the columns then the rows, alternating, to make comb doubly stochastic
      for i in range(2 * self.iters - 1): comb = comb / (comb.sum(-1 if i % 2 else -2, keepdim=True) + self.eps)
    out, aux = sublayer(weighted_sum(xs, own if pre is None else pre))
    return out.unsqueeze(2) * post.unsqueeze(-1) + (comb.transpose(-1, -2) @ xs), aux, None if pre is None else own

class GroupedRMSNorm:  # x: (B, T, count, dim), w: (count*dim,)
  def __init__(self, count:int, dim:int, eps:float): self.weight, self.eps = Tensor.zeros(count*dim), eps
  def __call__(self, x:Tensor) -> Tensor: return x.rmsnorm(eps=self.eps) * self.weight.reshape(x.shape[-2:])

class GatedResidual(HyperConnection):
  def __init__(self, config:TransformerConfig, inject:bool=True):
    self.count, self.dim, self.low_rank = (hc:=unwrap(config.hc)).count, config.dim, hc.low_rank
    self.norm = GroupedRMSNorm(self.count, self.dim, config.norm_eps)
    self.up = Linear(self.low_rank, self.count*self.dim, bias=False)
    if inject and "down_inject" in config.fused: self.down_inject = Linear(self.count*self.dim, self.low_rank + self.count, bias=False)
    else:
      self.down = Linear(self.count*self.dim, self.low_rank, bias=False)
      if inject: self.inject = Linear(self.count*self.dim, self.count, bias=False)

  def mix(self, xs:Tensor) -> tuple[Tensor, Tensor]:
    xn = self.norm(xs).flatten(2)
    if hasattr(self, "down_inject"): down, inject = (self.down_inject(xn) / self.count).split([self.low_rank, self.count], dim=-1)
    else: down, inject = self.down(xn) / self.count, self.inject(xn) / self.count if hasattr(self, "inject") else xn
    return (self.up(down.silu()).sigmoid() * xn).reshape(xs.shape).mean(2), inject

  def __call__(self, xs:Tensor, sublayer:Sublayer, pre:Tensor|None=None) -> tuple[Tensor, Tensor|None, Tensor|None]:
    mixed, inject = self.mix(xs)
    out, aux = sublayer(mixed)
    return xs + out.unsqueeze(2) * inject.sigmoid().unsqueeze(-1) * 2, aux, pre

class LoopCtrl:
  def __init__(self, config:TransformerConfig):
    D, R, self.msg_query = config.dim, unwrap(config.loop).gate_rank, AttentionResidual(config, queries=4)
    self.down, self.gain, self.forget = ({n: Linear(i, o, bias=False) for n in ("q", "k", "v", "ffn")} for i, o in ((2*D, R), (R, D), (R, D)))
  def __call__(self, msgs:Tensor, h:Tensor, n:str) -> Tensor:
    i = ("q", "k", "v", "ffn").index(n)
    if (out := ops.loop_ctrl(msgs, h, self.down[n].weight, self.forget[n].weight, self.gain[n].weight, i)) is not None: return out
    m, h = msgs[:, :, i], h if h.ndim == 3 else h[:, :, i]  # h: (B, T, D), or (B, T, 3, D) for q, k and v
    z = self.down[n](h.rmsnorm(eps=1e-6).cat(m.rmsnorm(eps=1e-6), dim=-1))
    return h * (1 - self.forget[n](z).tanh()) + m * self.gain[n](z).tanh()

class FFNBlock:
  def __init__(self, config:TransformerConfig):
    self.config = config

    # --- RMSNorms --------------------------------------------------------
    self.attn_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    self.ffn_norm:  Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.post_norm_eps: self.post_attention_norm, self.post_ffw_norm = (nn.RMSNorm(config.dim, config.post_norm_eps) for _ in range(2))
    if config.hc is not None:
      hc = GatedResidual if config.hc.low_rank else HyperConnection
      self.hc_attn, self.hc_ffn = hc(config), hc(config)
      if config.hc.low_rank: self.attn_norm = self.ffn_norm = lambda x: x
    if config.ple is not None: self.ple = PLELayer(config)
    if config.attn_res_block_size:
      self.attn_res_score, self.ffn_res_score = AttentionResidual(config, config.attn_res_new_block), AttentionResidual(config)
    if config.loop: self.loop_ctrl = LoopCtrl(config)

    # --- feed-forward (MoE or dense) -------------------------------------
    if config.num_experts > 0:
      self.ffn_gate_inp = Linear(config.dim, config.num_experts, bias=config.expert_proj_bias)  # router
      if config.expert_bias: self.exp_probs_b = {"bias": Tensor.zeros(config.num_experts)}
      if config.expert_hash: self.ffn_gate_tid2eid = {"weight": Tensor.zeros(config.vocab_size, config.num_experts_per_tok, dtype=dtypes.int32)}
      expert_dim = config.expert_latent_dim or config.dim
      if config.expert_gate_up: self.ffn_gate_up_exps = ExpertWeights(config.num_experts, expert_dim, 2*config.hidden_dim)
      else:
        self.ffn_gate_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
        self.ffn_up_exps = ExpertWeights(config.num_experts, expert_dim, config.hidden_dim, bias=config.expert_proj_bias)
      self.ffn_down_exps = ExpertWeights(config.num_experts, config.hidden_dim, expert_dim, bias=config.expert_proj_bias)
      if config.shared_expert_dim > 0:
        self.ffn_gate_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_up_shexp = Linear(config.dim, config.shared_expert_dim, bias=False)
        self.ffn_down_shexp = Linear(config.shared_expert_dim, config.dim, bias=False)
        if config.shared_expert_gate: self.ffn_gate_inp_shexp = {"weight": Tensor.zeros(config.dim)}
      if config.expert_latent_dim:
        self.ffn_routed_down, self.ffn_routed_up = Linear(config.dim, expert_dim, bias=False), Linear(expert_dim, config.dim, bias=False)
        self.ffn_routed_norm = nn.RMSNorm(expert_dim, config.norm_eps)
    else:
      self.ffn_gate    = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_up      = Linear(config.dim, config.hidden_dim, bias=False)
      self.ffn_down    = Linear(config.hidden_dim, config.dim, bias=False)

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None) -> Tensor:
    if hasattr(self, 'ffn_down_exps'):
      h = (self.ffn_routed_down(x) if self.config.expert_latent_dim else x).unsqueeze(2)  # (B, T, 1, D) - add expert dim for broadcasting
      logits = self.ffn_gate_inp(x)
      bias = self.exp_probs_b["bias"] if hasattr(self, 'exp_probs_b') else None
      gating, normalize_topk = self.config.expert_gating_func, self.config.norm_topk_prob
      # fast path: without selection bias, normalized SOFTMAX is equivalent to SOFTMAX_WEIGHT
      if gating == ExpertGating.SOFTMAX and bias is None and normalize_topk:
        gating, normalize_topk = ExpertGating.SOFTMAX_WEIGHT, False
      if   gating == ExpertGating.SOFTMAX_WEIGHT: scores = logits
      elif gating == ExpertGating.SOFTMAX:        scores = logits.softmax(-1)
      elif gating == ExpertGating.SIGMOID:        scores = logits.sigmoid()
      elif gating == ExpertGating.SQRT_SOFTPLUS:  scores = logits.softplus().sqrt()

      route_scores = scores if bias is None else scores + bias
      if self.config.expert_group_count > 1:
        groups = route_scores.unflatten(-1, (self.config.expert_group_count, -1))
        gscore = groups.topk(1 if bias is None else 2)[0].sum(-1)
        keep = topk_mask(gscore, self.config.expert_group_used)
        route_scores = keep.unsqueeze(-1).where(groups, -math.inf).flatten(-2)
      _, sel = pairwise_topk(route_scores, self.config.num_experts_per_tok)
      if hasattr(self, 'ffn_gate_tid2eid'): sel = self.ffn_gate_tid2eid["weight"][unwrap(tokens)]
      probs = scores.gather(-1, sel)
      # SOFTMAX_WEIGHT applies softmax after top-k selection
      if gating == ExpertGating.SOFTMAX_WEIGHT: probs = probs.softmax(-1)
      if normalize_topk: probs = probs / probs.sum(axis=-1, keepdim=True)
      probs = probs * self.config.routed_scaling_factor
      gate, up = self.ffn_gate_up_exps(sel, h).chunk(2, -1) if self.config.expert_gate_up else (self.ffn_gate_exps(sel, h), self.ffn_up_exps(sel, h))
      x_down = self.ffn_down_exps(sel, gated_activation(gate, up, self.config).contiguous())  # ([ndev,] B, T, k, D)
      out = (x_down * probs.unsqueeze(-1)).sum(axis=-2)  # ([ndev,] B, T, D)
      if out.ndim == x.ndim + 1: out = out.sum(0)
      if self.config.expert_latent_dim: out = self.ffn_routed_up(self.ffn_routed_norm(out))
      if hasattr(self, 'ffn_gate_shexp'):
        shexp = self.ffn_down_shexp(gated_activation(self.ffn_gate_shexp(x), self.ffn_up_shexp(x), self.config).contiguous())
        if hasattr(self, 'ffn_gate_inp_shexp'): shexp = shexp * (x * self.ffn_gate_inp_shexp["weight"]).sum(axis=-1, keepdim=True).sigmoid()
        out = out + shexp
      return out
    return self.ffn_down(gated_activation(self.ffn_gate(x), self.ffn_up(x), self.config))

  # given the token-prefix match, return how much cached state this block can still reuse
  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len
  def _init_state(self, x:Tensor): raise NotImplementedError
  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor: raise NotImplementedError
  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    # a full indexer layer selects the top-k tokens for itself and the shared layers after it (MLATransformerBlock)
    return idx_mask
  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> tuple[Tensor, Tensor|None]:
    mask = self._indexer_mask(x, start_pos, idx_mask)
    return self._attention(x, start_pos, mask), mask

  def __call__(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, tokens:Tensor|None=None, pre:Tensor|None=None,
               prev_pass:Tensor|None=None, hiddens:list[Tensor]|None=None):
    if hiddens is not None: hiddens.append(x)
    self._init_state(x)
    if hasattr(self, 'ple'): self.ple._init_state(x)
    # we pass in the weights implicitly so we unpack the GGUF on the fly
    @function(precompile=True, allow_implicit=True)
    def _run(x:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None, prev_pass:Tensor|None):
      if hasattr(self, 'ple'): x = x + self.ple(x, start_pos)  # (B, T, hc, D)
      msgs = None if prev_pass is None else self.loop_ctrl.msg_query.mix(prev_pass)
      def attn_in(h): return h if msgs is None else Tensor.stack(*(self.loop_ctrl(msgs, h, n) for n in "qkv"), dim=2)
      def ffn_in(h): return h if msgs is None else self.loop_ctrl(msgs, h, "ffn")
      res_attn = res_ffn = lambda xs, sublayer, pre: (xs + (ret:=sublayer(xs))[0], ret[1], pre)
      if self.config.hc is not None: res_attn, res_ffn = self.hc_attn, self.hc_ffn
      elif self.config.attn_res_block_size: res_attn, res_ffn = self.attn_res_score, self.ffn_res_score
      elif self.config.post_norm_eps:
        def res_attn(xs, sublayer, pre): return (xs + self.post_attention_norm((ret:=sublayer(xs))[0]), ret[1], pre)
        def res_ffn(xs, sublayer, pre): return (xs + self.post_ffw_norm((ret:=sublayer(xs))[0]), ret[1], pre)
      x, idx_mask, pre = res_attn(x, lambda h: self._attend(self.attn_norm(attn_in(h)), start_pos, idx_mask), pre)
      out, _, pre = res_ffn(x, lambda h: (self._feed_forward(self.ffn_norm(ffn_in(h)), tokens), None), pre)
      return (out.contiguous(), *(t for t in (idx_mask, pre) if t is not None))
    out, *rest = _run(x, start_pos, idx_mask, tokens, pre, prev_pass)
    if (hc:=self.config.hc) is not None and hc.pre_delayed: pre = rest.pop()
    return out, rest[0] if rest else None, pre

class TransformerBlock(FFNBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    assert config.v_head_dim == config.head_dim, "TransformerBlock requires v_head_dim == head_dim"

    # --- attention projections (all linear, bias-free) ------------------
    q_proj_out       = config.head_dim * config.n_heads * (2 if config.attn_output_gate else 1)
    kv_proj_out      = config.head_dim * config.n_kv_heads
    self.attn_q      = Linear(config.dim, q_proj_out,  bias=config.qkv_bias)
    self.attn_k      = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
    self.attn_v      = Linear(config.dim, kv_proj_out, bias=config.qkv_bias)
    self.attn_output = Linear(config.head_dim * config.n_heads, config.dim, bias=config.attn_output_bias)
    if config.attn_gate: self.attn_gate = Linear(config.dim, config.head_dim * config.n_heads, bias=False)
    if config.qk_norm: self.attn_q_norm, self.attn_k_norm = nn.RMSNorm(config.qk_norm, config.norm_eps), nn.RMSNorm(config.qk_norm, config.norm_eps)
    if config.attn_sinks: self.attn_sinks = {"weight": Tensor.zeros(config.n_heads)}
    self.indexer = Indexer(config) if config.indexer else None
    self.ring = 0

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    q, k, v = self.attn_q(x), self.attn_k(x), self.attn_v(x)
    if self.config.qk_norm and self.config.qk_norm != self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    B, T, _ = x.shape
    gate = self.attn_gate(x) if self.config.attn_gate else None
    if self.config.attn_output_gate:
      qg = q.reshape(B, T, self.config.n_heads, 2, self.config.head_dim)
      q, gate = qg[:, :, :, 0, :], qg[:, :, :, 1, :].reshape(B, T, self.config.n_heads * self.config.head_dim)
    q = q.reshape(B, T, self.config.n_heads,    self.config.head_dim).transpose(1, 2)  # (B,H,T,Hd)
    k = k.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    v = v.reshape(B, T, self.config.n_kv_heads, self.config.head_dim).transpose(1, 2)  # (B,KvH,T,Hd)
    if self.config.qk_norm == self.config.head_dim: q, k = self.attn_q_norm(q), self.attn_k_norm(k)

    if self.config.rope_dim:
      freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
      q = apply_rope(q[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(q[..., self.config.rope_dim:], dim=-1)
      k = apply_rope(k[..., :self.config.rope_dim], freqs, self.config.rope_interleave).cat(k[..., self.config.rope_dim:], dim=-1)

    # NOTE: we don't want to change self.cache_kv, the function API doesn't support this well
    sw, causal, ring = self.config.sliding_window, self.config.causal, self.ring
    assert not ring or (len(start_pos) == 1 and x.max_shape[1] + sw <= ring), "chunk too big for the SWA ring cache"
    assigned_kv = _update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v).transpose(0, 1), start_pos, 3, ring)
    # optional custom flash attention speedup on the KV cache
    if idx_mask is None and not hasattr(self, 'attn_sinks') and (attn := ops.flash_attn(q, assigned_kv, start_pos,
                                                                                        sw=sw, causal=causal, ring=ring)) is not None:
      attn = attn.transpose(1, 2).reshape(B, T, -1)
      return self.attn_output(attn if gate is None else (attn * gate.sigmoid()))
    assigned_kv = (assigned_kv if ring else _cache_prefix(assigned_kv, start_pos, T, 3)).transpose(0, 1)
    k, v = assigned_kv[0], assigned_kv[1]
    mask = (idx_mask.repeat_interleave(self.config.n_heads // int(idx_mask.shape[1]), dim=1) if idx_mask is not None else
            _causal_mask(x, start_pos, sw, causal, k_pos=_ring_k_pos(start_pos[0], T, ring) if ring else None))
    attn = sink_attention(q, k, v, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1) if hasattr(self, 'attn_sinks') else None)  # (B,H,T,Hd)
    attn = attn.transpose(1, 2).reshape(B, T, -1)                                    # back to (B,T,D)
    return self.attn_output(attn if gate is None else (attn * gate.sigmoid()))

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    if self.indexer is None or self.config.max_context <= self.indexer.idx.top_k: return idx_mask
    return self.indexer(x, x, start_pos, self.freqs_cis)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int:
    return prefix_len if not self.ring or cached_len <= self.ring or cached_len - prefix_len <= self.ring - self.config.sliding_window + 1 else 0

  def _init_state(self, x:Tensor, use_ring:bool=False):
    if not hasattr(self, "cache_kv"):
      n = self.config.max_context
      if (use_ring or isinstance(x.shape[1], UOp)) and (w:=self.config.sliding_window):
        n = min(round_up(max(2 * w, w + x.max_shape[1]), 64), n)
      self.ring = n if n < self.config.max_context else 0
      # zeroed so the flash kernels can safely read whole tiles past the valid region (masked lanes multiply by 0)
      self.cache_kv = Tensor.zeros(2, x.shape[0], self.config.n_kv_heads, n, self.config.head_dim,
                                   dtype=dtypes.half, device=x.device if isinstance(x.device, str) else None)
      if isinstance(x.device, tuple): self.cache_kv = self.cache_kv.shard(x.device, 2).realize()
      # start_pos and T have independent symbolic bounds, the slice can overrun the context by all but one of T
      if self.config.rope_dim:
        self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context + x.max_shape[1]-1, self.config.rope_theta,
                                              device=x.device, yarn=self.config.yarn)
    if self.indexer: self.indexer._init_state(x)

class DFlashBlock(TransformerBlock):
  def __init__(self, config:TransformerConfig, n_targets:int):
    super().__init__(replace(config, causal=False))
    self.ctx_norm, self.attn_k_ctx_norm = nn.RMSNorm(config.dim, config.norm_eps), nn.RMSNorm(config.head_dim, config.norm_eps)
    self.attn_k_ctx, self.attn_v_ctx = (Linear(config.dim, config.n_kv_heads*config.head_dim, bias=False) for _ in range(2))
    self.ctx_mix = {"weight": Tensor.zeros(n_targets)}

  def _init_state(self, x:Tensor, use_ring:bool=True): super()._init_state(x, use_ring)

  def cache_ctx(self, feats:Tensor, start_pos:StartPos) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for dflash"
    self._init_state(ctx:=self.ctx_norm((feats * self.ctx_mix["weight"]).sum(-1)))
    (B, T, _), c = ctx.shape, self.config
    k, v = (w(ctx).reshape(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2) for w in (self.attn_k_ctx, self.attn_v_ctx))
    k = apply_rope(self.attn_k_ctx_norm(k), self.freqs_cis[start_pos[0]:start_pos[0]+T])
    return _update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v).transpose(0, 1), start_pos, 3, self.ring)

class DFlash:
  def __init__(self, config:TransformerConfig):
    dflash = unwrap(config.dflash)
    assert 0 < dflash.n_draft < dflash.block_size
    self.config, self.dflash, cfg = config, dflash, dflash.config
    D, V, R, swa, n_tgt = cfg.dim, config.vocab_size, dflash.markov_rank, cfg.sliding_window_layers, len(dflash.target_layers)
    self.blk = [DFlashBlock(replace(cfg, sliding_window=cfg.sliding_window if not swa or swa[i] else 0), n_tgt) for i in range(cfg.num_blocks)]
    self.token_embd_norm, self.output_norm = nn.RMSNorm(D, cfg.norm_eps), nn.RMSNorm(D, cfg.norm_eps)
    self.markov_ctx_norm, self.markov_ctx_mix = nn.RMSNorm(D, cfg.norm_eps), {"weight": Tensor.zeros(n_tgt)}
    self.mask_embd, self.markov_w1, self.markov_w2 = {"weight": Tensor.zeros(dflash.block_size-1, D)}, nn.Embedding(V, R), Linear(R, V)
    self.joint_proj = Linear(2*R + 2*D, 3*R)

  def cache_ctx(self, hiddens:list[Tensor], start_pos:StartPos) -> list[Tensor]:
    feats = Tensor.stack(*(s[:, :, -1] if s.ndim == 4 else s for s in (hiddens[i] for i in self.dflash.target_layers)), dim=-1)
    if not hasattr(self, "markov_ctx"):
      m_len = min(round_up(max(32, feats.max_shape[1], self.dflash.block_size) + 1, 64), self.config.max_context)
      self.markov_ring = m_len if m_len < self.config.max_context else 0
      self.markov_ctx = Tensor.zeros(feats.shape[0], m_len, self.config.dim, dtype=dtypes.half, device=feats.device)
    markov = self.markov_ctx_norm((feats * self.markov_ctx_mix["weight"]).sum(-1))
    return [b.cache_ctx(feats, start_pos) for b in self.blk] + [_update_cache(self.markov_ctx, markov, start_pos, 1, self.markov_ring)]

  def __call__(self, anchor_id:UOp, anchor_pos:UOp, temperature:Tensor, token_embd:nn.Embedding, output:Linear) -> tuple[Tensor, Tensor]:
    anchor = Tensor(anchor_id, dtype=dtypes.int32, device=token_embd.weight.device).reshape(1)
    x = self.token_embd_norm(token_embd(anchor).float()).cat(self.mask_embd["weight"][:self.dflash.n_draft].float(), dim=0).unsqueeze(0)
    for b in self.blk: x = b(x, (anchor_pos,))[0]
    logits = output(h:=self.output_norm(x[:, 1:]))
    mp = (anchor_pos - 1) % int(self.markov_ctx.shape[1])
    ctx = self.markov_ctx[:, mp:mp+1].float().squeeze(1)
    state, drafts, probs = Tensor.zeros(1, self.dflash.markov_rank, device=ctx.device), [anchor], []
    for i in range(self.dflash.n_draft):
      gate, cand, markov = self.joint_proj(state.cat(self.markov_w1(drafts[-1]).float(), h[:, i], ctx, dim=-1)).chunk(3, dim=-1)
      state = (c:=cand.tanh()) + gate.sigmoid() * (state - c)
      bias = self.markov_w2(markov.tanh()).pad((None, (0, logits.shape[-1] - self.config.vocab_size)))
      probs.append((col:=tempered_logits(logits[:, i] + bias, temperature, self.config).contiguous()).softmax(-1))
      drafts.append(_argmax(_gumbel(col)))
    return Tensor.stack(*drafts, dim=1).cast(dtypes.int32), Tensor.stack(*probs, dim=1)

class RelAttentionBlock(TransformerBlock):
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    ra, H, Hkv, hd, D = unwrap(config.rel_attn), config.n_heads, config.n_kv_heads, config.head_dim, config.dim
    self.attn_gate, self.attn_rel, self.attn_sink_proj = (Linear(D, n, bias=False) for n in (H*hd, H*ra.length, H))
    self.attn_q_clip, self.attn_rel_clip = {"weight": Tensor.zeros(H, hd)}, {"weight": Tensor.zeros(H, ra.length)}
    self.attn_rel_bias = {"weight": Tensor.zeros(config.sliding_window or ra.extent, ra.length)}
    self.attn_k_conv, self.attn_v_conv = ({"weight": Tensor.zeros(Hkv*hd, ra.conv_kernel)} for _ in range(2))
    self.attn_post_conv, self.ffn_post_conv = ({"weight": Tensor.zeros(D, ra.conv_kernel)} for _ in range(2))
    if not config.sliding_window:
      self.attn_q_inp_norm, self.attn_k_inp_norm, self.attn_v_inp_norm, self.attn_norm = *(nn.RMSNorm(D, config.norm_eps) for _ in "qkv"), lambda x: x
      self.attn_k_conv_proj, self.attn_v_conv_proj = (Linear(D, Hkv*ra.conv_kernel, bias=False) for _ in range(2))
      if config.attn_res_block_size: self.attn_res_score = AttentionResidual(config, config.attn_res_new_block, 3)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _conv(self, conv:dict[str, Tensor], x:Tensor, taps:Tensor|None=None) -> Tensor:
    (B, T, C), T_pad, H, w = x.shape, x.max_shape[1], self.config.n_kv_heads, conv["weight"]
    if taps is not None: w = w + taps.pad_to((B, T_pad, taps.shape[-1])).reshape(B, T_pad, H, -1).flip(-1).repeat_interleave(int(C)//H, dim=2)
    state, hist, pos = self.conv_states[conv["weight"]], w.max_shape[-1]-1, self.start_pos
    R = int(state.shape[1])
    assert T_pad <= R - hist, f"conv ring buffer too small for T_pad={T_pad}, capacity={R - hist}"
    p, xc = pos % R, x.cast(state.dtype).pad_to((B, R, C))
    in_range = ((Tensor.arange(R) - Tensor(pos)) % R < Tensor(T)).reshape(1, R, 1)
    ring = Tensor(state.uop.after(state.uop.store(in_range.where(xc.cat(xc, dim=1)[:, R-p:2*R-p], state).uop)))
    t = Tensor(pos) + Tensor.arange(T_pad) - hist
    out = functools.reduce(lambda a,b: a+b, (((s:=t+i) >= 0).reshape(1, T_pad, 1).where(ring[:, s % R], 0) * w[..., i] for i in range(w.shape[-1])))
    return (x + out[:, :T]) / math.sqrt((1 if taps is None else 2) * w.shape[-1] + 1)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for relative attention"
    (B, T), cfg, ra, H, window = x.shape[:2], self.config, unwrap(self.config.rel_attn), self.config.n_heads, self.config.sliding_window
    self.start_pos, pos = start_pos[0], Tensor(start_pos[0]) + Tensor.arange(T)
    log_scale = 1 if window else (1 + ra.log_scale_alpha * ((pos + 1).float() / ra.log_scale_floor).maximum(1).log()).reshape(1, T, 1, 1)
    xq, xk, xv = (x, x, x) if x.ndim == 3 else (x[:, :, 0], x[:, :, 1], x[:, :, 2])
    if not window: xq, xk, xv = self.attn_q_inp_norm(xq), self.attn_k_inp_norm(xk), self.attn_v_inp_norm(xv)
    q = self.attn_q(xq).reshape(B, T, H, -1).float() * self.attn_q_clip["weight"]
    k = self._conv(self.attn_k_conv, self.attn_k(xk), None if window else self.attn_k_conv_proj(xk)).reshape(B, T, cfg.n_kv_heads, -1)
    v = self._conv(self.attn_v_conv, self.attn_v(xv), None if window else self.attn_v_conv_proj(xv)).reshape(B, T, cfg.n_kv_heads, -1)
    q, k, v = clip_norm(q, ra.qk_clip) * log_scale, clip_norm(k, ra.qk_clip), v.rmsnorm(eps=cfg.norm_eps)
    sp, ring = start_pos[0], self.ring
    assert not ring or x.max_shape[1] + window <= ring, "chunk too big for the SWA ring cache"
    ckv = _update_cache(self.cache_kv.transpose(0, 1), Tensor.stack(k, v, dim=1).transpose(2, 3), start_pos, 3, ring)
    kv = ckv if ring else _cache_prefix(ckv, start_pos, T, 3)
    k_pos = _ring_k_pos(sp, T, ring) if ring else Tensor.arange(kv.shape[3])
    rel_q = clip_norm(self.attn_rel(xq).reshape(B, T, H, -1).float() * self.attn_rel_clip["weight"], ra.rel_clip) * log_scale
    rel = (rel_q @ self.attn_rel_bias["weight"].T).transpose(1, 2)  # (B, H, T, E)
    dist = (pos.reshape(T, 1) - k_pos).clamp(0, rel.shape[-1])
    bias = rel.pad((0, 1)).contiguous().gather(-1, dist.expand(B, H, T, -1).cast(dtypes.int32))
    if (mask:=_causal_mask(x, start_pos, window, k_pos=k_pos if ring else None)) is not None: bias = bias + mask
    sink = self.attn_sink_proj(xq).transpose(1, 2).unsqueeze(-1).float().contiguous()
    attn = ops.rel_flash_attn(q, ckv, rel, sink, sp, T, window=window, ring=ring)
    attn = (sink_attention(q.transpose(1, 2), kv[:, 0], kv[:, 1], bias, sink) if attn is None else attn).transpose(1, 2).reshape(B, T, -1)
    return self._conv(self.attn_post_conv, self.attn_output(attn * self.attn_gate(xq).sigmoid()))

  def _feed_forward(self, x:Tensor, tokens:Tensor|None=None) -> Tensor: return self._conv(self.ffn_post_conv, super()._feed_forward(x, tokens))

  def _init_state(self, x:Tensor, use_ring:bool=True):
    if not hasattr(self, "conv_states"):
      self.conv_states = {w: Tensor.zeros(x.shape[0], w.shape[1]-1 + max(32, x.max_shape[1]), w.shape[0], device=x.device)
                          for w in (c["weight"] for c in (self.attn_k_conv, self.attn_v_conv, self.attn_post_conv, self.ffn_post_conv))}
    super()._init_state(x, use_ring)

class PLELayer:
  def __init__(self, config:TransformerConfig):
    self.table: GGUFPackedTable
    self.ple, self.count, self.dim = unwrap(config.ple), unwrap(config.hc).count, config.dim
    self.max_context, self.hist, width = config.max_context, (self.ple.conv_kernel - 1) * len(self.ple.multipliers), self.count * config.dim
    rows = len(self.ple.vocab_sizes) * self.ple.head_dim
    if self.ple.conv_kernel:
      self.key, self.value = (Linear(rows, out, bias=False) for out in (width, config.dim))
      self.norm_key, self.norm_query, self.norm_conv = (GroupedRMSNorm(self.count, self.dim, config.norm_eps) for _ in range(3))
      self.conv1d = {"weight": Tensor.zeros(width, self.ple.conv_kernel)}
    else: self.kv, self.gate, self.eps = Linear(rows, width + config.dim, bias=False), {"weight": Tensor.zeros(self.count, self.dim)}, config.norm_eps

  def _init_state(self, x:Tensor):
    if self.ple.conv_kernel and not hasattr(self, "conv_state"):
      self.conv_state = Tensor.zeros(x.shape[0], self.hist, self.count*self.dim, device=x.device)

  def write_rows(self, tokens:list[int], start_pos:int, n_toks:int, chunk_size:int):
    # hash the n-grams ending at each token (t0*m0 ^ t1*m1 ^ ..., pad before the start or a pad)
    ple, n, ids, offsets = self.ple, len(self.ple.multipliers), [], list(itertools.accumulate(self.ple.vocab_sizes, initial=self.ple.offset))
    for p in range(start_pos, start_pos+n_toks):
      ctx = [ple.pad if p < i or ple.cut_at_pad and ple.pad in tokens[p-i:p] else tokens[p-i] for i in range(n)]
      if ple.token_map: ctx = [ple.token_map[c] for c in ctx]
      hashes = list(itertools.accumulate((c*m for c,m in zip(ctx, ple.multipliers)), lambda a,b: a^b))[1:]
      ids.append([hashes[j*(n-1)//len(ple.vocab_sizes)] % v + o for j,(v,o) in enumerate(zip(ple.vocab_sizes, offsets))])
    self.table.write(start_pos, ids, self.max_context+chunk_size)

  def __call__(self, x:Tensor, start_pos:StartPos) -> Tensor:
    assert len(start_pos) == 1, "independent positions are not supported for per-layer embeddings"
    pos = start_pos[0]
    (B, T), T_pad, n = x.shape[:2], x.max_shape[1], len(self.ple.multipliers)
    emb = self.table.read(pos, T_pad, x.device).reshape(B, T_pad, -1)[:, :T].float()
    k, v = (self.key(emb), self.value(emb)) if self.ple.conv_kernel else self.kv(emb).split([self.count*self.dim, self.dim], dim=-1)
    k = k.reshape(x.shape)
    kq = self.norm_key(k) * self.norm_query(x) if self.ple.conv_kernel else k.rmsnorm(eps=self.eps) * self.gate["weight"] * x.rmsnorm(eps=self.eps)
    s = kq.sum(-1, keepdim=True) * self.dim**-0.5
    gated = v.unsqueeze(2) * (s.sign() * s.abs().clamp(min_=1e-6).sqrt()).sigmoid()
    if not self.ple.conv_kernel: return gated
    conv, store = short_conv(self.conv_state, self.norm_conv(gated).flatten(2), self.conv1d["weight"], Tensor(pos).eq(0), n)
    return Tensor((gated + conv[:, :T].reshape(gated.shape)).contiguous().uop.after(store))

class Indexer:
  def __init__(self, config:TransformerConfig, compressor:Compressor|None=None):
    self.idx, self.max_context = (idx:=unwrap(config.indexer)), config.max_context
    self.attn_q_b = Linear(config.q_lora_rank or config.dim, idx.n_heads * idx.head_dim, bias=False)
    if compressor is not None: self.compressor = compressor
    elif not config.compress_ratios:
      self.attn_k = Linear(config.dim, idx.head_dim, bias=False)
      self.k_norm = (nn.RMSNorm if idx.msa or idx.qsa else nn.LayerNorm)(idx.head_dim, eps=idx.norm_eps)
    if idx.msa or idx.qsa: self.q_norm = nn.RMSNorm(idx.head_dim, eps=idx.norm_eps)
    else: self.proj = Linear(config.dim, idx.n_heads, bias=False)
    if idx.kpool > 1 and not (idx.msa or idx.qsa or config.compress_ratios):
      self.compressor_gate, self.compressor_ape = Linear(config.dim, idx.head_dim, bias=False), {"weight": Tensor.zeros(idx.kpool, idx.head_dim)}

  def _init_state(self, x:Tensor):
    if hasattr(self, "compressor"): self.compressor._init_state(x)
    elif hasattr(self, "attn_k") and not hasattr(self, "cache_kg"):
      self.cache_kg = Tensor.zeros(x.shape[0], round_up(self.max_context, self.idx.kpool),
                                  *((2, self.idx.head_dim) if hasattr(self, "compressor_gate") else (self.idx.head_dim,)),
                                  dtype=dtypes.half, device=x.device)

  def __call__(self, x:Tensor, q:Tensor, start_pos:StartPos, freqs:Tensor|None=None, index_k:Tensor|None=None, idx_mask:Tensor|None=None) -> Tensor:
    (B, T, _), idx, S = x.shape, self.idx, ssimplify(smax(start_pos) + x.shape[1])
    if index_k is None and hasattr(self, "compressor"): index_k = self.compressor(x, start_pos, unwrap(freqs))  # pooled, roped and cached
    k = index_k.float() if index_k is not None else self.attn_k(x) if idx.qsa else self.k_norm(self.attn_k(x))
    iq = self.attn_q_b(q).reshape(B, T, idx.n_heads, idx.head_dim)
    if idx.msa or idx.qsa: iq = self.q_norm(iq)
    if idx.rope_dim:
      rot = Tensor.stack(*(unwrap(freqs)[p:p+T] for p in start_pos))
      if not (idx.qsa or index_k is not None):
        k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
      iq = apply_rope(iq.transpose(1, 2), rot, idx.rope_interleave, index_k is not None).transpose(1, 2)
    if hasattr(self, "compressor_gate"):
      # cache an indexer key and a pooling gate per token, a pool's key is the gate softmax weighted sum of its keys
      kg = k.stack(self.compressor_gate(x), dim=2)  # (B, T, kpool, 2, D)
      kg = _update_cache(self.cache_kg, kg, start_pos, 1).float().reshape(B, -1, idx.kpool, 2, idx.head_dim)
      k = ((kg[..., 1, :] + self.compressor_ape["weight"]).softmax(2) * kg[..., 0, :]).sum(2)  # (B, S, D)
    elif index_k is None:
      k = _update_cache(self.cache_kg, k, start_pos, 1).float()  # (B, S, D)
    if idx.qsa:
      k, rot = self.k_norm(k.reshape(B, -1, idx.kpool, idx.head_dim).mean(2)), unwrap(freqs)[:self.max_context:idx.kpool]
      k = apply_rope(k[..., :idx.rope_dim].unsqueeze(1), rot, idx.rope_interleave).squeeze(1).cat(k[..., idx.rope_dim:], dim=-1)
    scores = iq @ k.transpose(-1, -2).unsqueeze(1)
    if idx.msa:   scores = scores.reshape(B, T, idx.n_heads, scores.shape[-1] // idx.kpool, idx.kpool).max(-1).transpose(1, 2)
    elif idx.qsa: scores = (scores.relu() * idx.head_dim**-0.5).sum(2).unsqueeze(1)
    else:         scores = (scores.relu() * (self.proj(x) * (idx.n_heads * idx.head_dim)**-0.5).unsqueeze(-1)).sum(2).unsqueeze(1)
    # the query sees the top_k/kpool best complete pools and the tokens of its own pool while incomplete (the tail)
    q_pos = Tensor.stack(*(Tensor(p) for p in start_pos)).reshape(-1, 1, 1, 1) + Tensor.arange(T).reshape(1, 1, T, 1)
    k_pos = Tensor.arange(S)
    scores = ((Tensor.arange(scores.shape[-1]) + 1) * idx.kpool <= q_pos + 1).where(scores, -math.inf)
    if index_k is not None:
      cand = idx_mask[:, 1:] if idx_mask is not None and idx_mask.shape[1] == 2 else None
      if cand is not None: scores = cand.where(scores, -math.inf)
      if (cand is None and (idx.candidates is None or ceildiv(int(scores.shape[-1]), idx.candidates.block_size) <= idx.candidates.top_k_blocks)
          and (t := ops.amd_target(scores.device)) is not None and t[0] == 9 and scores.max_shape[-2] == 1
          and (p_idx := ops.topk_indices(scores, idx.top_k // idx.kpool)) is not None): return p_idx
      picked = topk_mask(scores, idx.top_k // idx.kpool) & (scores > -math.inf)
      if cand is not None: return picked.cat(cand, dim=1)
      if idx.candidates is None: return picked
      top_k_blocks, block_size, n = idx.candidates.top_k_blocks, idx.candidates.block_size, scores.shape[-1]
      blocks = scores.pad((0, -n % block_size), value=-math.inf).reshape(*scores.shape[:-1], -1, block_size).max(-1)
      blocks = (Tensor.arange(blocks.shape[-1]) == ((q_pos + 1) // idx.kpool - 1) // block_size).where(math.inf, blocks)
      return picked.cat(topk_mask(blocks, min(top_k_blocks, int(blocks.shape[-1]))).repeat_interleave(block_size, dim=-1)[..., :n], dim=1)
    if idx.msa: scores = (Tensor.arange(scores.shape[-1]) == q_pos // idx.kpool).where(math.inf, scores)
    # selected incomplete pools add only tail/future tokens, handled by the final tail and causal mask
    picked = topk_mask(scores, idx.top_k // idx.kpool).repeat_interleave(idx.kpool, dim=-1)[..., :S]
    return ((picked | (k_pos >= (q_pos + 1) // idx.kpool * idx.kpool)) & (k_pos <= q_pos)).where(0.0, -math.inf).cast(x.dtype)

class Compressor:
  def __init__(self, config:TransformerConfig, ratio:int, dim:int, stride:int|None=None):
    self.ratio, self.span, self.dim, self.max_context, self.stride = ratio, 1 + (ratio == 4), dim, config.max_context, stride or ratio
    self.kv, self.norm = Linear(config.dim, dim * self.span, bias=False), nn.RMSNorm(dim, config.norm_eps)
    if ratio > 1: self.gate = Linear(config.dim, dim * self.span, bias=False)
    if not config.kv_source_layers: self.ape = {"weight": Tensor.zeros(ratio, dim * self.span)}

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_pools"):
      self.cache_kg = Tensor.empty(x.shape[0], self.ratio * self.span, 2, self.dim * self.span, device=x.device)
      # zeroed: a NaN in the masked incomplete pools would still poison the attention
      self.cache_pools = Tensor.zeros(x.shape[0], round_up(ceildiv(self.max_context + x.max_shape[1], self.stride) + 2, 64), self.dim,
                                      dtype=dtypes.half, device=x.device)

  def pool(self, x:Tensor, start_pos:StartPos) -> Tensor:
    B, d, r, pos = x.shape[0], self.dim, self.ratio, start_pos[0]
    kv, n_pools = self.kv(x), ceildiv(x.max_shape[1] + r - 1, r)
    kg, store = rolling_window(self.cache_kg, kv.stack(self.gate(x) if r > 1 else kv.zeros_like(), dim=2), Tensor(pos).eq(0))
    kg = Tensor(kg.uop.after(store)).pad_to((B, self.cache_kg.shape[1] + n_pools*r, *kg.shape[2:])) # (B, r*span + n_pools*r, 2, d*span)
    groups = kg[:, r-pos%r:r-pos%r+(n_pools+self.span-1)*r].reshape(B, -1, r, 2, kg.shape[-1])
    ape = self.ape["weight"] if hasattr(self, "ape") else Tensor.zeros(1, dtype=kg.dtype, device=kg.device)
    if self.span > 1:
      empty = Tensor([0.0, -math.inf], device=kg.device).reshape(2, 1)
      prev = ((Tensor.arange(n_pools) == 0) & (Tensor(pos) < r)).reshape(1, n_pools, 1, 1, 1).where(empty, groups[:, :-1, ..., :d])
      groups, ape = prev.cat(groups[:, 1:, ..., d:], dim=2), ape[:, :d].cat(ape[:, d:])
    return self.norm(((groups[..., 1, :] + ape).softmax(2) * groups[..., 0, :]).sum(2))

  def __call__(self, x:Tensor, start_pos:StartPos, freqs:Tensor, pools:Tensor|None=None) -> Tensor:
    first_pool, pools = start_pos[0] // self.ratio, self.pool(x, start_pos) if pools is None else pools
    rot = freqs[::self.ratio][first_pool:first_pool+pools.shape[1]]
    return _update_cache(self.cache_pools, apply_rope(pools.unsqueeze(1), rot, True, True).squeeze(1), (first_pool,), 1)

class MLATransformerBlock(FFNBlock):
  kv_b_block_size:tuple[int, int] = (128, 128)
  def __init__(self, config:TransformerConfig):
    super().__init__(config)
    qk_nope_head_dim = config.head_dim - config.rope_dim
    if config.q_lora_rank > 0:
      self.attn_q_a = Linear(config.dim, config.q_lora_rank, bias=False)
      self.attn_q_a_norm = nn.RMSNorm(config.q_lora_rank, config.norm_eps)
      self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    else:
      self.attn_q = Linear(config.dim, config.n_heads * config.head_dim, bias=False)
    self.attn_kv_a_mqa = Linear(config.dim, config.kv_lora_rank + config.rope_dim, bias=False)
    self.attn_kv_a_norm = nn.RMSNorm(config.kv_lora_rank, config.norm_eps)
    self.attn_k_b = {"weight": Tensor.zeros(config.n_heads, config.kv_lora_rank, qk_nope_head_dim)}
    self.attn_v_b = {"weight": Tensor.zeros(config.n_heads, config.v_head_dim, config.kv_lora_rank)}
    self.attn_output = Linear(config.n_heads * config.v_head_dim, config.dim, bias=False)
    self.indexer = Indexer(config) if config.indexer else None
    if config.attn_output_gate: self.attn_gate = Linear(config.dim, config.n_heads * config.v_head_dim, bias=False)
    if config.attn_head_gate: self.attn_gate = Linear(config.dim, config.n_heads, bias=False)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    B, T, _ = x.shape
    q_nope_head_dim = self.config.head_dim - self.config.rope_dim
    q_proj = self.attn_q_b(self.attn_q_a_norm(self.attn_q_a(x))) if self.config.q_lora_rank > 0 else self.attn_q(x)
    q = q_proj.reshape(B, T, self.config.n_heads, self.config.head_dim).transpose(1, 2)
    q_nope, q_rope = q[..., :q_nope_head_dim], q[..., q_nope_head_dim:]
    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos)) if not self.config.mla_nope else None
    if freqs is not None: q_rope = apply_rope(q_rope, freqs, self.config.rope_interleave)
    if 'weight_scale_inv' in self.attn_k_b:
      q_nope = fp8_matmul(q_nope, self.attn_k_b['weight'], self.attn_k_b['weight_scale_inv'], self.kv_b_block_size[::-1])
    else: q_nope = q_nope @ self.attn_k_b['weight'].transpose(-1, -2)
    q = q_nope.cat(q_rope, dim=-1)

    kv_a = self.attn_kv_a_mqa(x)
    c_kv = self.attn_kv_a_norm(kv_a[..., :self.config.kv_lora_rank])
    k_rope = kv_a[..., self.config.kv_lora_rank:].reshape(B, T, 1, self.config.rope_dim).transpose(1, 2)
    if freqs is not None: k_rope = apply_rope(k_rope, freqs, self.config.rope_interleave)

    k_store = c_kv.reshape(B, 1, T, self.config.kv_lora_rank).cat(k_rope.reshape(B, 1, T, self.config.rope_dim), dim=-1)
    k = _cache_prefix(_update_cache(self.cache_k, k_store, start_pos, 2), start_pos, T, 2)
    v = k[..., :self.config.kv_lora_rank]

    attn = q @ k.transpose(-1, -2) * ((self.config.yarn and self.config.yarn.mscale or 1.0) ** 2 / self.config.head_dim ** 0.5)
    mask = idx_mask if idx_mask is not None else _causal_mask(x, start_pos)
    if mask is not None: attn = attn + mask
    attn = attn.softmax(-1)
    attn = attn @ v
    if 'weight_scale_inv' in self.attn_v_b:
      attn = fp8_matmul(attn, self.attn_v_b['weight'], self.attn_v_b['weight_scale_inv'], self.kv_b_block_size)
    else: attn = attn @ self.attn_v_b['weight'].transpose(-1, -2)
    attn = attn.transpose(1, 2).reshape(B, T, -1)
    if self.config.attn_head_gate: return self.attn_output(attn * self.attn_gate(x).sigmoid().repeat_interleave(self.config.v_head_dim, -1))
    return self.attn_output(attn * self.attn_gate(x).sigmoid() if self.config.attn_output_gate else attn)

  def _indexer_mask(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> Tensor|None:
    # a full indexer layer selects the top-k tokens for itself and the shared layers after it
    if self.indexer is not None and self.config.max_context > self.indexer.idx.top_k:
      return self.indexer(x, self.attn_q_a_norm(self.attn_q_a(x)), start_pos, self.freqs_cis)
    return idx_mask

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_k"):
      self.cache_k = Tensor.empty(x.shape[0], 1, self.config.max_context, self.config.kv_lora_rank + self.config.rope_dim, device=x.device)
      self.freqs_cis = precompute_freqs_cis(self.config.rope_dim, self.config.max_context, self.config.rope_theta,
                                            device=x.device, yarn=self.config.yarn)
    if self.indexer: self.indexer._init_state(x)

class CompressedAttentionBlock(FFNBlock):
  __slots__ = ("kv_source",)
  def __init__(self, config:TransformerConfig, ratio:int, kv_source:CompressedAttentionBlock|None=None):
    super().__init__(config)
    self.ratio, self.attn_sinks, self.kv_source, self.ring = ratio, {"weight": Tensor.zeros(config.n_heads)}, kv_source, 0
    self.attn_q_a, self.attn_q_a_norm = Linear(config.dim, config.q_lora_rank, bias=False), nn.RMSNorm(config.q_lora_rank, config.norm_eps)
    self.attn_q_b = Linear(config.q_lora_rank, config.n_heads * config.head_dim, bias=False)
    self.attn_kv, self.attn_kv_a_norm = Linear(config.dim, config.head_dim, bias=False), nn.RMSNorm(config.head_dim, config.norm_eps)
    self.attn_output_a = Linear(config.n_heads*config.head_dim//config.o_groups, config.o_groups*config.o_lora_rank, False, groups=config.o_groups)
    self.attn_output_b = Linear(config.o_groups * config.o_lora_rank, config.dim, bias=False)
    # v4.0: CSA (ratio 4) or HCA (ratio 128); v4.1: CSA (ratio 1 or 2), only kv sources own a compressor
    if ratio and kv_source is None: self.attn_compressor = Compressor(config, ratio, config.head_dim)
    self.indexer = None
    if (idx:=config.indexer) is not None:
      cfg, r = (replace(config, dim=config.head_dim), 1) if config.kv_source_layers else (config, ratio)
      compressor = Compressor(cfg, r, idx.head_dim, ratio) if kv_source is None else None
      self.indexer = Indexer(replace(config, indexer=replace(idx, kpool=ratio, top_k=idx.top_k * ratio)), compressor)

  def _reusable_prefix_len(self, prefix_len:int, cached_len:int) -> int: return prefix_len if prefix_len == cached_len else 0

  def _pools(self, x:Tensor, start_pos:StartPos) -> tuple[Tensor|None, Tensor|None]:  # the pools of the attention and of the indexer
    if not self.ratio: return None, None
    if self.kv_source is not None:  # v4.1 non-source: read the caches of the source
      return self.kv_source.attn_compressor.cache_pools, unwrap(self.kv_source.indexer).compressor.cache_pools if self.indexer is not None else None
    # v4.0: the indexer compresses x on its own
    if self.indexer is None or not self.config.kv_source_layers: return self.attn_compressor(x, start_pos, self.freqs_cis), None
    new_pools = self.attn_compressor.pool(x, start_pos)  # v4.1 source: the index keys come from the new pools
    index_k = self.indexer.compressor(new_pools, (start_pos[0] // self.ratio,), self.freqs_cis[::self.ratio])
    return self.attn_compressor(x, start_pos, self.freqs_cis, new_pools), index_k

  def _attend(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None) -> tuple[Tensor, Tensor|None]:
    assert len(start_pos) == 1, "independent positions are not supported for compressed attention"
    (pools, index_k), q_a, mask = self._pools(x, start_pos), self.attn_q_a_norm(self.attn_q_a(x)), None if self.kv_source is None else idx_mask
    if (ix:=self.indexer) is not None and self.config.max_context > ix.idx.top_k:
      mask = ix(x, q_a, start_pos, self.freqs_cis, index_k, idx_mask)
    return self._attention(x, start_pos, None if mask is None else mask[:, :1], pools, q_a), (
      mask.clone() if self.indexer is not None and mask is not None and mask.dtype == dtypes.int32 else mask)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None, pools:Tensor|None=None, q_a:Tensor|None=None) -> Tensor:
    (B, T, _), cfg, pos, S = x.shape, self.config, start_pos[0], self.config.sliding_window
    assert not self.ring or x.max_shape[1] + S <= self.ring, "chunk too big for the SWA ring cache"
    freqs = Tensor.stack(*(self.freqs_cis[p:p+T] for p in start_pos))
    q = self.attn_q_b(self.attn_q_a_norm(self.attn_q_a(x)) if q_a is None else q_a).reshape(B, T, cfg.n_heads, -1)
    if not cfg.kv_source_layers: q = q.rmsnorm(eps=cfg.norm_eps)
    kw = _update_cache(self.cache_kv, apply_rope(self.attn_kv_a_norm(self.attn_kv(x)).unsqueeze(1), freqs, True, True).squeeze(1),
                       start_pos, 1, self.ring)
    if (o := ops.compressed_attn(q, kw, pools if self.ratio else None, idx_mask, self.attn_sinks["weight"], self.freqs_cis, pos,
                                 sw=S, ratio=self.ratio, rope_dim=cfg.rope_dim)) is not None:
      return self.attn_output_b(self.attn_output_a(o.reshape(B, T, cfg.o_groups, -1)).reshape(B, T, -1))
    q = apply_rope(q.transpose(1, 2), freqs, True, True)
    k = (kw if self.ring else _cache_prefix(kw, start_pos, T, 1)).unsqueeze(1)
    mask = unwrap(_causal_mask(x, start_pos, S, k_pos=_ring_k_pos(pos, T, self.ring) if self.ring else None)).expand(B, 1, T, -1)
    if self.ratio:
      k = k.cat(pools:=unwrap(pools).unsqueeze(1), dim=2)  # (B, 1, K+P, Hd): window tokens then all pools
      if idx_mask is None: idx_mask = (Tensor.arange(pools.shape[-2]) + 1) * self.ratio <= Tensor.arange(T).reshape(T, 1) + Tensor(pos) + 1
      elif idx_mask.dtype == dtypes.int32: idx_mask = _idx_to_mask(idx_mask, int(pools.shape[-2]))
      mask = mask.cat(idx_mask.where(0.0, -math.inf).expand(B, 1, T, -1), dim=-1)
    cos, sin = freqs.chunk(2, dim=-1)
    o = apply_rope(sink_attention(q, k, k, mask, self.attn_sinks["weight"].reshape(1, -1, 1, 1)), cos.cat(-sin, dim=-1), True, True).transpose(1, 2)
    return self.attn_output_b(self.attn_output_a(o.reshape(B, T, cfg.o_groups, -1)).reshape(B, T, -1))

  def _init_state(self, x:Tensor):
    if not hasattr(self, "cache_kv"):
      R, (theta, yarn) = max((cfg:=self.config).compress_ratios), (cfg.compress_rope_theta, cfg.yarn) if self.ratio else (cfg.rope_theta, None)
      n = min(round_up(max(2 * cfg.sliding_window, cfg.sliding_window + x.max_shape[1]), 64), cfg.max_context)
      self.ring = n if n < cfg.max_context else 0
      self.cache_kv = Tensor.zeros(x.shape[0], n, cfg.head_dim, dtype=dtypes.half, device=x.device)
      self.freqs_cis = precompute_freqs_cis(cfg.rope_dim, round_up(cfg.max_context + x.max_shape[1], R) + 2*R, theta, device=x.device, yarn=yarn)
    if hasattr(self, "attn_compressor"): self.attn_compressor._init_state(x)
    if self.indexer: self.indexer._init_state(x)

class GatedDeltaNetBlock(FFNBlock):
  def __init__(self, config:TransformerConfig, ssm:SSMConfig):
    super().__init__(config)
    self.head_k_dim, self.num_k_heads, self.num_v_heads = ssm.state_size, ssm.group_count, ssm.time_step_rank
    assert self.num_v_heads % self.num_k_heads == 0
    self.head_v_dim, self.ssm_conv_kernel = ssm.inner_size // ssm.time_step_rank, ssm.conv_kernel
    self.conv_channels, self.q_dim = ssm.inner_size + 2*ssm.group_count*ssm.state_size, ssm.state_size*ssm.group_count
    if ssm.kda:
      self.qkv_dims = (self.q_dim, self.q_dim, ssm.inner_size)
      self.attn_q, self.attn_k, self.attn_v = (Linear(config.dim, d, bias=False) for d in self.qkv_dims)
      self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v = ({"weight": Tensor.zeros(d, 1, ssm.conv_kernel)} for d in self.qkv_dims)
      if ssm.full_rank[0]: self.ssm_g = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_g_a, self.ssm_g_b = Linear(config.dim, self.head_v_dim, bias=False), Linear(self.head_v_dim, ssm.inner_size, bias=False)
      if ssm.full_rank[1]: self.ssm_f = Linear(config.dim, ssm.inner_size, bias=False)
      else: self.ssm_f_a, self.ssm_f_b = Linear(config.dim, self.head_k_dim, bias=False), Linear(self.head_k_dim, ssm.inner_size, bias=False)
      self.ssm_beta = Linear(config.dim, self.num_v_heads, bias=False)
    else:
      self.ssm_conv1d = {"weight": Tensor.zeros(self.conv_channels, self.ssm_conv_kernel)}
      if "attn_qkv_gate" in config.fused: self.attn_qkv_gate = Linear(config.dim, self.conv_channels + ssm.inner_size, bias=False)
      else: self.attn_qkv, self.attn_gate = Linear(config.dim, self.conv_channels, bias=False), Linear(config.dim, ssm.inner_size, bias=False)
      if "ssm_beta_alpha" in config.fused: self.ssm_beta_alpha = Linear(config.dim, 2 * self.num_v_heads, bias=False)
      else: self.ssm_beta, self.ssm_alpha = Linear(config.dim, self.num_v_heads, bias=False), Linear(config.dim, self.num_v_heads, bias=False)
    self.ssm_dt = {"bias": Tensor.zeros(ssm.inner_size if ssm.kda else self.num_v_heads)}
    self.ssm_a = Tensor.zeros(self.num_v_heads, 1) if ssm.kda else Tensor.zeros(self.num_v_heads)
    self.ssm_norm, self.ssm_out = nn.RMSNorm(self.head_v_dim, config.norm_eps), Linear(ssm.inner_size, config.dim, bias=False)

  def _attention(self, x:Tensor, start_pos:StartPos, idx_mask:Tensor|None=None) -> Tensor:
    B, T, _ = x.shape
    assert len(start_pos) == 1, "independent positions are not supported for recurrent blocks"
    # bind ints to a variable so the reset flag stays a runtime value (it toggles when generation restarts at position 0)
    pos = start_pos[0]
    pos = pos if isinstance(pos, UOp) else UOp.variable("start_pos", 0, self.config.max_context-1).bind(pos)
    initial = Tensor(pos).eq(0)
    is_kda = unwrap(self.config.ssm).kda
    symbolic = isinstance(T, UOp)
    T_pad = x.max_shape[1]  # symbolic chunks are padded to their max size: one graph serves every size

    # input processing
    if is_kda:
      out_gate = self.ssm_g(x) if hasattr(self, "ssm_g") else self.ssm_g_b(self.ssm_g_a(x))
      beta, alpha = self.ssm_beta(x), self.ssm_f(x) if hasattr(self, "ssm_f") else self.ssm_f_b(self.ssm_f_a(x))
      conv_ins: tuple[Tensor, ...] = (self.attn_q(x), self.attn_k(x), self.attn_v(x))
    else:
      if hasattr(self, "attn_qkv_gate"): qkv, out_gate = self.attn_qkv_gate(x).split([self.conv_channels, self.num_v_heads * self.head_v_dim], dim=-1)
      else: qkv, out_gate = self.attn_qkv(x), self.attn_gate(x)
      beta, alpha = self.ssm_beta_alpha(x).chunk(2, dim=-1) if hasattr(self, "ssm_beta_alpha") else (self.ssm_beta(x), self.ssm_alpha(x))
      conv_ins = (qkv,)
    out_gate = out_gate.reshape(B, T, self.num_v_heads, self.head_v_dim)
    beta = beta.sigmoid().reshape(B, T, self.num_v_heads)
    g, a = (alpha.float() + self.ssm_dt["bias"]).reshape(B, T, self.num_v_heads, -1), self.ssm_a.reshape(self.num_v_heads, -1)
    # the decay: log_alpha = softplus(g) * A, or bounded by gate_lower_bound: sigmoid(g * |A|) * lb
    log_alpha = g.softplus() * a if (lb:=unwrap(self.config.ssm).gate_lower_bound) is None else (g * a.abs()).sigmoid() * lb

    # qkv conv, conv_state is reset when starting from position 0
    convs = (self.ssm_conv1d_q, self.ssm_conv1d_k, self.ssm_conv1d_v) if is_kda else (self.ssm_conv1d,)
    states = self.conv_states if is_kda else [self.conv_state]
    conv_outs, conv_state_stores = zip(*(short_conv(s, inp, w["weight"].flatten(1), initial) for s, inp, w in zip(states, conv_ins, convs)))
    # padded steps are exact no-ops: beta=0 (delta rule off), log_alpha=0 (decay 1 after exp)
    if symbolic:
      out_gate = out_gate.pad_to((B, T_pad, self.num_v_heads, self.head_v_dim))
      beta, log_alpha = beta.pad_to((B, T_pad, self.num_v_heads)), log_alpha.pad_to((B, T_pad, *log_alpha.shape[2:]))
    q, k, v = conv_outs if is_kda else conv_outs[0].split([self.q_dim, self.q_dim, self.conv_channels - 2*self.q_dim], dim=-1)
    q, k = (z.reshape(B, T_pad, self.num_k_heads, self.head_k_dim) for z in (q, k))
    # l2 norm x/sqrt(sum(x²)+1e-6) as in the FLA kernels, then the v heads share the k heads
    q, k = ((z.rmsnorm(eps=1e-6/self.head_k_dim) / self.head_k_dim**0.5).repeat(1, 1, self.num_v_heads//self.num_k_heads, 1) for z in (q, k))
    v = v.reshape(B, T_pad, self.num_v_heads, self.head_v_dim)
    # layout the per-step operands to broadcast against the (B, H, V, K) state
    q, k, v, beta = (z.transpose(1, 2).float() for z in (q, k, v, beta))
    q = q * self.head_k_dim**-0.5
    alpha = log_alpha.transpose(1, 2).exp()  # per-channel decay for kda, per-head otherwise (B, H, T, K|1)

    # recurrent: scan over the (padded) tokens, updating the recurrent state. collect the per-step outputs
    state_dep = Tensor(self.recurrent_state.uop.after(*conv_state_stores))
    if (core_out := ops.gated_delta(q, k, v, beta, alpha, state_dep, pos, T)) is not None:
      core = core_out.transpose(1, 2)
    else:
      q, k, v, beta, alpha = q.unsqueeze(-2), k.unsqueeze(-2), v.unsqueeze(-1), beta.unsqueeze(-1).unsqueeze(-1), alpha.unsqueeze(-2)
      state = initial.where(0, self.recurrent_state.float())
      outs = []
      for t in range(T_pad):
        s1 = state * alpha[:, :, t]  # decay the state
        delta = (v[:, :, t] - (s1*k[:, :, t]).sum(-1, keepdim=True)) * beta[:, :, t]  # the delta rule update
        state = s1 + delta * k[:, :, t]
        outs.append((state * q[:, :, t]).sum(-1))

      # store the updated recurrent state in place, then read the stacked outputs after the state and conv writes
      state_store = self.recurrent_state.uop.after(self.recurrent_state.uop.store(state.cast(self.recurrent_state.dtype).uop))
      conv_writes = [c.uop.after(st) for c, st in zip(states, conv_state_stores)]
      core = Tensor(Tensor.stack(*outs, dim=1).contiguous().uop.after(state_store, *conv_writes))

    # output; undo the padding before the output projection
    z = (self.ssm_norm(core) * (out_gate.silu() if unwrap(self.config.ssm).silu_gate else out_gate.sigmoid())).cast(x.dtype).contiguous()
    if symbolic: z = z[:, :T]
    return self.ssm_out(z.reshape(B, T, -1))

  def _init_state(self, x):
    if not hasattr(self, "recurrent_state"):
      if kda:=unwrap(self.config.ssm).kda:
        self.conv_states = [Tensor.zeros(x.shape[0], self.ssm_conv_kernel-1, d, device=x.device, axis=-1) for d in self.qkv_dims]
      else: self.conv_state = Tensor.zeros(x.shape[0], self.ssm_conv_kernel-1, self.conv_channels, device=x.device)
      self.recurrent_state = Tensor.zeros(x.shape[0], self.num_v_heads, self.head_v_dim, self.head_k_dim, device=x.device,
                                          axis=1 if kda else None)

class Transformer:
  def __init__(self, config:TransformerConfig):
    dense_config = replace(config, num_experts=0, num_experts_per_tok=0, shared_expert_dim=0, hidden_dim=config.dense_hidden_dim or config.hidden_dim)
    if config.ssm: config = replace(config, qk_norm=config.head_dim)
    self.config = config
    block_cls = RelAttentionBlock if config.rel_attn else MLATransformerBlock if config.kv_lora_rank > 0 else TransformerBlock
    self.blk:list[FFNBlock] = []
    last_kv_source:CompressedAttentionBlock|None = None
    for i in range(config.num_blocks):
      c = dense_config if i < config.leading_dense_blocks else config
      if config.loop and not config.loop.start <= i < config.loop.end: c = replace(c, loop=None)
      if config.sliding_window_layers and not config.sliding_window_layers[i]: c = replace(c, sliding_window=0)
      if config.rope_layers and not config.rope_layers[i]: c = replace(c, rope_dim=0)
      if config.indexer_shared and config.indexer_shared[i]: c = replace(c, indexer=None)
      if config.attn_res_block_size and i % config.attn_res_block_size == 0: c = replace(c, attn_res_new_block=True)
      if config.ple: c = replace(c, ple=config.ple.layer(i))
      if (cand:=config.indexer_candidates) is not None and i == cand.source_layer: c = replace(c, indexer=replace(unwrap(c.indexer), candidates=cand))
      if i < config.hash_layers: c = replace(c, expert_hash=True, expert_bias=False)
      if config.compress_ratios:
        self.blk.append(blk:=CompressedAttentionBlock(c, config.compress_ratios[i], None if i in config.kv_source_layers else last_kv_source))
        if i in config.kv_source_layers: last_kv_source = blk
      else: self.blk.append(GatedDeltaNetBlock(c, config.ssm) if config.ssm and config.ssm_layers[i] else block_cls(c))
    self.token_embd  = nn.Embedding(config.padded_vocab_size or config.vocab_size, config.dim)
    if config.token_embd_norm: self.token_embd_norm = nn.RMSNorm(config.dim, config.norm_eps)
    self.output_norm: Callable[[Tensor], Tensor] = nn.RMSNorm(config.dim, config.norm_eps)
    if config.hc and config.hc.head: self.output_hc = HyperConnection(config, head=True)
    if config.hc and config.hc.low_rank: self.output_hc, self.output_norm = GatedResidual(config, inject=False), lambda x: x
    if config.attn_res_block_size: self.output_res_score = AttentionResidual(config)
    self.output = Linear(config.dim, config.padded_vocab_size or config.vocab_size, bias=False)
    self.max_context = config.max_context
    self.has_recurrent_block = any(isinstance(b, GatedDeltaNetBlock) for b in self.blk)
    self._cached_tokens: list[int] = []
    self._position_count: int|None = None
    # we specialize the JIT for prefill and rollout
    self.prefill_jit = TinyJit(self.forward)
    self.rollout_jit = TinyJit(self.forward)
    if config.dflash is not None:
      assert not self.has_recurrent_block
      self.dflash, self.spec_jit = DFlash(config), TinyJit(self._spec_step)

  def forward(self, tokens:Tensor, temperature:Tensor, *start_pos:int|UOp, draft_probs:Tensor|None=None) -> Tensor:
    x = self.token_embd(t:=tokens.to(self.token_embd.weight.device)).float()  # (B, T, D)
    if hasattr(self, 'token_embd_norm'): x = self.token_embd_norm(x)
    if (hc:=self.config.hc) is not None: x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
    elif self.config.attn_res_block_size: x = x.unsqueeze(2)
    idx_mask, pre = None, None
    hiddens: list[Tensor]|None = [] if self.config.dflash else None
    for block in (self.looped_blk if self.config.loop else self.blk): x, idx_mask, pre = block(x, start_pos, idx_mask, t, pre, hiddens=hiddens)
    if pre is not None: x = weighted_sum(x, pre)
    elif hc is not None: x = self.output_hc.mix(x)[0] if hasattr(self, 'output_hc') else x.mean(2)
    elif self.config.attn_res_block_size: x = self.output_res_score.mix(x)
    # only run the output projection on the last token
    x = self.output_norm(x if hiddens is not None else x[:, -1:])
    logits = tempered_logits((self.output(x[:, -1:])[:, -1] if draft_probs is None else self.output(x)).to(tokens.device), temperature, self.config)
    out = _argmax(_gumbel(logits), keepdim=True) if draft_probs is None else _verify_draft(logits, draft_probs, tokens, temperature)
    if hiddens is not None: Tensor.realize(out, *self.dflash.cache_ctx(hiddens + [x], start_pos))
    return out

  # built on first use: the copies keep their caches and stay out of the state_dict at load
  @functools.cached_property
  def looped_blk(self) -> list[Callable]:
    loop = unwrap(self.config.loop)
    passes = [[copy.copy(b) for b in self.blk[loop.start:loop.end]] for _ in range(loop.count)]
    def run_loop(prelude:Tensor, start_pos:StartPos, idx_mask:Tensor|None, tokens:Tensor|None, pre:Tensor|None, hiddens:list[Tensor]|None=None):
      h, prev_pass = prelude, None
      for i, blocks in enumerate(passes):
        if i > 0: prev_pass, h = h[:, :, prelude.shape[2]:], prelude
        for block in blocks: h, idx_mask, pre = block(h, start_pos, idx_mask, tokens, pre, prev_pass, hiddens)
      return h, idx_mask, pre
    return [*self.blk[:loop.start], run_loop, *self.blk[loop.end:]]

  def __call__(self, tokens:Tensor, start_pos:StartPos, temperature:Tensor) -> Tensor:
    assert len(start_pos) in (1, tokens.shape[0]), "expected one shared position or one position per batch row"
    if self._position_count is None: self._position_count = len(start_pos)
    assert len(start_pos) == self._position_count, "position count is fixed for this model"
    positions = tuple(UOp.variable(f"start_pos_{b}", 0, self.max_context-1).bind(p) if isinstance(p, int) else p for b, p in enumerate(start_pos))
    return (self.prefill_jit if resolve(tokens.shape[1] != 1) else self.rollout_jit)(tokens.contiguous(), temperature, *positions)

  @staticmethod
  def from_gguf(gguf:Tensor|str|pathlib.Path, max_context:int|None=None, realize=bool(getenv("REALIZE", 0)),
                shard:int=1, draft:Tensor|str|pathlib.Path|None=None, n_draft:int=3) -> tuple[Transformer|LLMRunner, dict]:
    load_model: Callable|None = None
    if SLOP == 2:
      assert draft is None, "SLOP=2 is not supported with draft"
      try: from slopkernels.models import check_supported, load_model
      except ImportError as e: raise RuntimeError("SLOP=2 requires the optional slopkernels package (not included in wheels)") from e
    # TODO: remove the need for copy to default device
    kv, entries = gguf_parse(gguf.to(None).realize() if isinstance(gguf, Tensor) else gguf)
    if draft is not None:
      assert shard == 1, "tensor parallel is not supported for draft"
      dkv, dentries = gguf_parse(draft.to(None).realize() if isinstance(draft, Tensor) else draft)
      assert dkv['general.architecture'] == 'dflash'
      kv.update({k: v for k, v in dkv.items() if k.startswith('dflash.')})
      entries.update({f"dflash.{k}": v for k, v in dentries.items()})
    arch = kv['general.architecture']
    if load_model is not None: check_supported(arch, Device.DEFAULT)
    # kimi-k31 is kimi-k3 plus dsa indexers
    if arch == 'kimi-k31': arch, kv = 'kimi-k3', {k.replace('kimi-k31.', 'kimi-k3.', 1): v for k, v in kv.items()}
    kda, mla_nope = arch in ('kimi-linear', 'glm5-next', 'kimi-k3', 'bailingmoe3'), arch in ('kimi-linear', 'glm5-next', 'kimi-k3')
    ple_entry = entries.pop('per_layer_token_embd.weight', None)
    if arch == 'bailingmoe3': entries = {k.replace('ssm_f_a', 'ssm_f').replace('ssm_g_a', 'ssm_g'):v for k,v in entries.items()}
    if arch == 'muse-glimmer':
      # muse-glimmer GGUF stores tensors as 4D with trailing GGML 1s (leading 1s after reversal)
      for k, (d, sh, t) in entries.items():
        while len(sh) > 1 and sh[0] == 1: sh = sh[1:]
        entries[k] = (d, sh, t)
    n_heads, n_kv_heads = kv[f'{arch}.attention.head_count'], kv[f'{arch}.attention.head_count_kv']
    assert shard >= 1, f"shard must be at least 1, got {shard}"
    if shard > 1 and f'{arch}.attention.relative_length' in kv: raise NotImplementedError("tensor parallel is not supported for relative attention")
    shard_map, repeats = {}, {}
    if shard > 1:
      if not kv.get(f'{arch}.attention.kv_lora_rank') and n_kv_heads < shard and shard % n_kv_heads == 0:
        # too few KV heads to split: repeat each one so every device holds one
        repeats = {k: shard // n_kv_heads for k in entries if k.split('.', 2)[-1] in ('attn_k.weight', 'attn_v.weight', 'attn_k.bias', 'attn_v.bias')}
        n_kv_heads = shard
      heads = n_heads if kv.get(f'{arch}.attention.kv_lora_rank') else n_kv_heads
      assert heads % shard == 0, f"tensor parallel needs the attention heads to split over {shard} devices"
      # shard MLA heads and routed experts while replicating latent projections, KV cache and shared experts
      rules = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight', 'ffn_gate.weight',
        'ffn_up.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'attn_v_b.weight', 'attn_output_a.weight')}, 'ffn_down_exps.weight':2,
        **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight', 'attn_output_b.weight')}}
      if kda: rules.update({w: 0 for w in ('ssm_conv1d_q.weight', 'ssm_conv1d_k.weight', 'ssm_f.weight',
        'ssm_conv1d_v.weight', 'ssm_dt.bias', 'ssm_a', 'ssm_beta.weight', 'ssm_f_b.weight', 'ssm_g.weight', 'ssm_g_b.weight', 'attn_gate.weight')})
      elif arch == 'muse-glimmer': rules['attn_gate.weight'] = 0
      shard_map = {name: rules[k] for name in entries if (k:=re.sub(r"^blk\.\d+\.", "", name)) in rules}
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    ep = any(shape[-1] % (shard*_GGML_QUANT.get(typ, (1,))[0]) for k,(_,shape,typ) in entries.items() if k.endswith('ffn_down_exps.weight'))
    ep_axis = 0 if amd_custom_kernels_supported(devices) else None
    state_dict = gguf_shard(entries, devices, {k: v for k, v in ((k, ep_axis if ep and '_exps.' in k else v) for k, v in shard_map.items())
                                               if v is not None}, repeats)

    # all float state items should be float16, not float32
    state_dict = {k:v.cast('float16') if getenv("HALF", 1) and dtypes.is_float(v.dtype)
                  and not (k.startswith('dflash.') and v.dtype == dtypes.bfloat16) and not k.endswith('.scale') else v
                  for k,v in state_dict.items()}

    # some models like Llama 3.2 don't have an output.weight, they just tie to the token_embd.weight
    if 'output.weight' not in state_dict: state_dict['output.weight'] = state_dict['token_embd.weight']
    if load_model is not None:
      m = load_model(arch, kv, state_dict, max_context=max_context)
      if realize: Tensor.realize(*(s.replace(s.contiguous()) for s in nn.state.get_parameters(m)))
      return m, kv

    hc = HCConfig(kv[f'{arch}.hyper_connection.count'], kv.get(f'{arch}.hyper_connection.sinkhorn_iterations', 0),
                  kv.get(f'{arch}.hyper_connection.epsilon', 0.0),
                  kv.get(f'{arch}.hyper_connection.low_rank', 0),
                  'output_hc_fn.weight' in state_dict, arch == 'deepseek41') if f'{arch}.hyper_connection.count' in kv else None
    if hc is not None: state_dict = {re.sub(r'(hc_attn|hc_ffn|output_hc|\.ple)_', r'\1.', k):v for k,v in state_dict.items()}
    state_dict = {k.replace('.engram_', '.ple.'):v for k,v in state_dict.items()}

    kpool = kv.get(f'{arch}.attention.indexer.block_size' if arch == 'minimax-m3' else f'{arch}.attention.indexer.kpool',
                   1 if f'{arch}.attention.indexer.top_k' in kv else None)
    if arch == 'qwen4exp': kpool = max(kv[f'{arch}.attention.compress_ratios'])
    indexer = IndexerConfig(kv[f'{arch}.attention.indexer.head_count'], kv[f'{arch}.attention.indexer.key_length'],
                            kv[f'{arch}.attention.indexer.top_k'], kpool,
                            kv.get(f'{arch}.attention.layer_norm_epsilon') or kv[f'{arch}.attention.layer_norm_rms_epsilon']) if kpool else None
    if indexer is not None: state_dict = {k.replace('.indexer_compressor_', '.indexer.compressor_'):v for k,v in state_dict.items()}
    if arch.startswith('deepseek4'):
      state_dict = {k.replace('compressor_', 'compressor.').replace('.indexer.attn_k.', '.indexer.compressor.kv.')
                     .replace('.indexer.k_norm.', '.indexer.compressor.norm.'):v for k,v in state_dict.items()}
    if arch == 'glm-dsa': indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], norm_eps=1e-6)
    if arch.startswith('deepseek4'): indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'])
    if arch in ('minimax-m3', 'qwen4exp'):
      indexer = replace(unwrap(indexer), rope_dim=kv[f'{arch}.rope.dimension_count'], rope_interleave=False, msa=arch == 'minimax-m3',
                        qsa=arch == 'qwen4exp', top_k=kv[f'{arch}.attention.indexer.top_k'] * kv.get(f'{arch}.attention.indexer.block_size', 1))
      state_dict = {k.replace('.indexer.q_proj', '.indexer.attn_q_b').replace('.indexer.k_proj', '.indexer.attn_k'):v for k,v in state_dict.items()}

    max_context = min(max_context, kv[f'{arch}.context_length']) if max_context is not None else kv[f'{arch}.context_length']

    num_blocks = kv[f'{arch}.block_count'] - kv.get(f'{arch}.nextn_predict_layers', 0)
    ssm, candidates = None, None
    ssm_layers: tuple[bool, ...] = ()
    if f'{arch}.attention.indexer.candidate_source_layer' in kv:
      candidates = IndexerCandsConfig(**{k: kv[f'{arch}.attention.indexer.candidate_{k}'] for k in ('source_layer', 'top_k_blocks', 'block_size')})
    if arch in ('qwen35', 'qwen35moe', 'qwen4exp'):
      ssm = SSMConfig(**{k: kv[f'{arch}.ssm.{k}'] for k in ('conv_kernel','state_size','group_count','time_step_rank','inner_size')},
                      silu_gate=arch != 'qwen4exp')
      ssm_layers = (tuple(kv[f'{arch}.attention.recurrent_layers'][:num_blocks]) if f'{arch}.attention.recurrent_layers' in kv else
                    tuple((i+1) % kv[f'{arch}.full_attention_interval'] != 0 for i in range(num_blocks)))
    elif kda:
      ssm_layers = tuple(x == 0 for x in n_kv_heads)[:num_blocks]
      n_kv_heads = max(n_kv_heads)
      ssm = SSMConfig(kv[f'{arch}.ssm.conv_kernel'], kv[f'{arch}.kda.head_dim'], n_heads, n_heads, n_heads*kv[f'{arch}.kda.head_dim'], kda=True,
                      gate_lower_bound=kv.get(f'{arch}.kda.gate_lower_bound'), full_rank=(arch in ('kimi-k3', 'bailingmoe3'), arch == 'bailingmoe3'))
      for i, is_ssm in enumerate(ssm_layers):
        if not is_ssm: continue
        state_dict[f"blk.{i}.ssm_a"] = state_dict[f"blk.{i}.ssm_a"].reshape(n_heads, 1)
        state_dict[f"blk.{i}.ssm_out.weight"] = state_dict.pop(f"blk.{i}.attn_output.weight")
    if arch in ('qwen35', 'qwen35moe', 'glm4moe', 'gpt-oss'):
      state_dict = {k.replace('post_attention_norm', 'ffn_norm'):v for k,v in state_dict.items()}
    if arch == 'inkling2_loop':
      assert len(set(n_heads)) == len(set(n_kv_heads)) == 1, "head counts that change per layer are not supported"
      n_heads, n_kv_heads = n_heads[0], n_kv_heads[0]
      state_dict = {re.sub(r'loop_(q|k|v|ffn)_ctrl_(\w+)', r'loop_ctrl.\2.\1', k).replace('loop_msg_query', 'loop_ctrl.msg_query')
                    .replace('_res_query', '_res_score'):v for k,v in state_dict.items()}
      # unused: blk.0's attention mixes one stream, the model has no weight for it
      state_dict['blk.0.attn_res_score.weight'] = Tensor.zeros(kv[f'{arch}.embedding_length'])

    if arch == 'muse-glimmer': state_dict['token_embd_norm.weight'] = Tensor.ones(kv[f'{arch}.embedding_length'])
    swa = kv.get(f'{arch}.attention.sliding_window_pattern', 2 if arch == 'gpt-oss' else 0)
    swa_layers = tuple(swa) if isinstance(swa, list) else tuple((i+1) % swa != 0 for i in range(num_blocks)) if swa else ()
    kv_lora_rank = kv.get(f'{arch}.attention.kv_lora_rank', 0)
    head_dim = kv.get(f'{arch}.attention.key_length_mla', kv.get(f'{arch}.attention.key_length', kv[f'{arch}.embedding_length'] // n_heads))
    rope_dim, log_mul = kv.get(f'{arch}.rope.dimension_count', head_dim), kv.get(f'{arch}.rope.scaling.yarn_log_multiplier', 0.0)
    mscale = log_mul * math.log(kv.get(f'{arch}.rope.scaling.factor', 1.0)) + 1.0 if kv_lora_rank or arch.startswith('deepseek') else None
    yarn = YaRNConfig(factor=kv[f'{arch}.rope.scaling.factor'],
                      orig_ctx_len=kv.get(f'{arch}.rope.scaling.original_context_length', kv[f'{arch}.context_length']),
                      beta_fast=kv.get(f'{arch}.rope.scaling.yarn_beta_fast', 32.0), mscale=mscale,
                      beta_slow=kv.get(f'{arch}.rope.scaling.yarn_beta_slow', 1.0)) if kv.get(f'{arch}.rope.scaling.type') == 'yarn' else None

    # Keep packed GGUF Q/K weights intact with interleaved RoPE when no norm/bias precedes RoPE; otherwise permute weights.
    rope_interleave = arch in ('bailingmoe3', 'muse-glimmer') or (not kda and 'blk.0.attn_q.bias' not in state_dict
      and 'blk.0.attn_q_norm.weight' not in state_dict and ((arch == 'llama' and rope_dim == head_dim) or kv_lora_rank > 0))
    for name in (() if rope_interleave else state_dict):
      if kda or '.indexer.' in name or name.startswith('dflash.'): continue
      if ('attn_q.weight' in name or 'attn_q_b.weight' in name) and (arch == 'llama' or kv_lora_rank):
        state_dict[name] = permute_rope(state_dict[name], n_heads, rope_dim)
      elif arch == 'llama' and 'attn_k.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], n_kv_heads, state_dict[name].shape[0]//n_kv_heads)
      elif kv_lora_rank and 'attn_kv_a_mqa.weight' in name:
        state_dict[name] = permute_rope(state_dict[name], 1, state_dict[name].shape[0]-kv_lora_rank)
    swiglu_oai = arch in ('gpt-oss', 'minimax-m3')
    config = TransformerConfig(
      num_blocks=num_blocks, dim=kv[f'{arch}.embedding_length'],
      hidden_dim=kv.get(f'{arch}.expert_feed_forward_length', kv.get(f'{arch}.feed_forward_length', 0)),
      n_heads=n_heads, n_kv_heads=n_kv_heads, norm_eps=kv[f'{arch}.attention.layer_norm_rms_epsilon'],
      vocab_size=len(kv['tokenizer.ggml.tokens']),
      head_dim=head_dim,
      rope_theta=kv.get(f'{arch}.rope.freq_base', 10000.0), rope_dim=rope_dim, yarn=yarn,
      v_head_dim=kv.get(f'{arch}.attention.value_length_mla', kv.get(f'{arch}.attention.value_length', head_dim)),
      max_context=max_context,
      qk_norm=int(state_dict['blk.0.attn_q_norm.weight'].shape[0]) if 'blk.0.attn_q_norm.weight' in state_dict else 0,
      num_experts=kv.get(f'{arch}.expert_count', 0), num_experts_per_tok=kv.get(f'{arch}.expert_used_count', 0),
      norm_topk_prob=kv.get(f'{arch}.expert_weights_norm', arch in ('qwen3moe', 'qwen35moe', 'kimi-linear', 'qwen4exp', 'inkling2_loop')),
      expert_gating_func=ExpertGating(kv.get(f'{arch}.expert_gating_func',
        ExpertGating.SOFTMAX_WEIGHT if arch == 'gpt-oss' else ExpertGating.SIGMOID if arch == 'inkling2_loop' else ExpertGating.SOFTMAX)),
      expert_group_count=kv.get(f'{arch}.expert_group_count', 0), expert_group_used=kv.get(f'{arch}.expert_group_used_count', 0),
      kv_lora_rank=kv_lora_rank, q_lora_rank=kv.get(f'{arch}.attention.q_lora_rank', 0),
      leading_dense_blocks=kv.get(f'{arch}.leading_dense_block_count', 0),
      shared_expert_dim=kv.get(
        f'{arch}.expert_shared_feed_forward_length',
        kv.get(f'{arch}.expert_shared_count', 0) * kv.get(f'{arch}.expert_feed_forward_length', 0)),
      shared_expert_gate=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_inp_shexp.weight" in state_dict,
      dense_hidden_dim=kv.get(f'{arch}.feed_forward_length', 0) if kv.get(f'{arch}.leading_dense_block_count', 0) else 0,
      routed_scaling_factor=kv.get(f'{arch}.expert_weights_scale', 1.0), attn_output_gate=arch in ('qwen35', 'qwen35moe', 'kimi-k3', 'qwen4exp'),
      attn_gate=arch == 'muse-glimmer',
      ssm=ssm, ssm_layers=ssm_layers, attn_head_gate=arch == 'bailingmoe3', rope_interleave=rope_interleave, mla_nope=mla_nope,
      qkv_bias='blk.0.attn_q.bias' in state_dict,
      expert_bias=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0) + kv.get(f'{arch}.hash_layer_count', 0)}.exp_probs_b.bias" in state_dict,
      expert_proj_bias='blk.0.ffn_gate_exps.bias' in state_dict, attn_output_bias='blk.0.attn_output.bias' in state_dict,
      swiglu_alpha=1.702 if swiglu_oai else 1.0, swiglu_limit=7.0 if swiglu_oai else kv.get(f'{arch}.swiglu_clamp_exp', [None])[0],
      swiglu_up_bias=1.0 if swiglu_oai else 0.0, attn_sinks='blk.0.attn_sinks.weight' in state_dict,
      sliding_window=kv.get(f'{arch}.attention.sliding_window', 0), sliding_window_layers=swa_layers, hc=hc, indexer=indexer,
      rope_layers=swa_layers if arch == 'muse-glimmer' else (),
      # without indexer.types, GLM-5.2+ (1M context) runs the indexer on blocks 0-2 and every 4th after (6, 10, ..), GLM-5/5.1 on all
      indexer_shared=tuple(not full for full in kv[f'{arch}.attention.indexer.types']) if f'{arch}.attention.indexer.types' in kv else
        tuple(i > 2 and i % 4 != 2 for i in range(num_blocks)) if arch == 'glm-dsa' and kv[f'{arch}.context_length'] >= 1048576 else
        tuple(f'blk.{i}.indexer.attn_q_b.weight' not in state_dict for i in range(num_blocks)) if arch.startswith('deepseek4') else (),
      ple=PLEConfig(tuple(kv[f'{arch}.ple.layers']), ple_entry[1][1], tuple(kv[f'{arch}.ple.layer_multipliers']),
                    tuple(kv[f'{arch}.ple.head_vocab_sizes']), kv.get(f'{arch}.ple.eos_token_id', kv.get(f'{arch}.engram.pad_token_id', 0)),
                    kv.get(f'{arch}.ple.conv_kernel', 0), tuple(kv.get(f'{arch}.engram.token_map', ())),
                    cut_at_pad=f'{arch}.ple.eos_token_id' in kv) if ple_entry else None,
      expert_latent_dim=kv.get(f'{arch}.expert_latent_length', 0), attn_res_block_size=kv.get(f'{arch}.attn_res.block_size', 0),
      situ=(kv[f'{arch}.activation.situ_beta'], kv[f'{arch}.activation.situ_linear_beta']) if f'{arch}.activation.situ_beta' in kv else None,
      compress_ratios=tuple(kv[f'{arch}.attention.compress_ratios'][:num_blocks]) if arch.startswith('deepseek4') else (),
      kv_source_layers=tuple(kv.get(f'{arch}.attention.kv_source_layers', ())), indexer_candidates=candidates,
      compress_rope_theta=kv.get(f'{arch}.attention.compress_rope_freq_base', 0.0), o_groups=kv.get(f'{arch}.attention.output_group_count', 0),
      o_lora_rank=kv.get(f'{arch}.attention.output_lora_rank', 0), hash_layers=kv.get(f'{arch}.hash_layer_count', 0),
      expert_gate_up=f"blk.{kv.get(f'{arch}.leading_dense_block_count', 0)}.ffn_gate_up_exps.weight" in state_dict,
      token_embd_norm='token_embd_norm.weight' in state_dict, padded_vocab_size=int(state_dict['token_embd.weight'].shape[0]),
      post_norm_eps=1e-8 if arch == 'muse-glimmer' else 0.0, logit_scale=kv.get(f'{arch}.logit_scale', 1.0),
      logit_softcap=kv.get(f'{arch}.final_logit_softcapping', 0.0),
      rel_attn=RelAttnConfig(*(kv[f'{arch}.{k}'] for k in ('attention.relative_length', 'attention.relative_extent', 'attention.qk_clip',
        'attention.relative_clip', 'attention.log_scale_floor', 'attention.log_scale_alpha', 'shortconv.l_cache')))
        if f'{arch}.attention.relative_length' in kv else None, attn_res_normed=arch == 'inkling2_loop',
      loop=LoopConfig(*(kv[f'{arch}.loop.{k}'] for k in ('start', 'end', 'count', 'gate_rank'))) if f'{arch}.loop.count' in kv else None,
      fused=frozenset(w for w in ("down_inject", "attn_qkv_gate", "ssm_beta_alpha") if any(k.endswith(f".{w}.weight") for k in state_dict)))
    if 'dflash.block_count' in kv:
      draft_head_dim, draft_q_norm = kv['dflash.attention.key_length'], 'dflash.blk.0.attn_q_norm.weight'
      draft_cfg = TransformerConfig(kv['dflash.block_count'], config.dim, kv['dflash.feed_forward_length'], kv['dflash.attention.head_count'],
        kv['dflash.attention.head_count_kv'], kv['dflash.attention.layer_norm_rms_epsilon'], config.vocab_size, draft_head_dim,
        kv.get('dflash.rope.freq_base', 10000.0), kv.get('dflash.rope.dimension_count', draft_head_dim), draft_head_dim, max_context=max_context,
        qk_norm=int(state_dict[draft_q_norm].shape[0]) if draft_q_norm in state_dict else 0,
        sliding_window=kv.get('dflash.attention.sliding_window', 0),
        sliding_window_layers=tuple(kv.get('dflash.attention.sliding_window_pattern', ())))
      config = replace(config, dflash=DFlashConfig(draft_cfg, tuple(kv['dflash.target_layers']), kv['dflash.block_size'],
                                                   int(state_dict['dflash.markov_w1.weight'].shape[1]), n_draft))
    model = Transformer(config)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    scales = {k.removesuffix('.scale'): state_dict.pop(k) for k in list(state_dict) if k.endswith('.scale')}
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)  # NOTE: rope_freqs.weight (32,) is unused
    for k, v in scales.items(): get_child(model, k).scale = v
    # NOTE: without this contiguous, it unpacks the weights from the model every time. we shouldn't need this, but for now it's faster
    if realize:
      for s in (params:=nn.state.get_parameters(model)): s.replace(s.contiguous())
      Tensor.realize(*params)
    for i in config.ple.layers if config.ple else (): model.blk[i].ple.table = GGUFPackedTable(unwrap(ple_entry))
    return model, kv

  @staticmethod
  def from_hf(path:str|pathlib.Path, max_context:int|None=None,
              realize=bool(getenv("REALIZE", 0)), shard:int=1) -> tuple[Transformer, dict]:
    path = pathlib.Path(path)
    cfg = json.loads((path/'config.json').read_text())
    assert cfg['architectures'][0] == 'GlmMoeDsaForCausalLM', "from_hf only supports glm-dsa checkpoints"
    assert shard >= 1 and cfg['num_attention_heads'] % shard == 0, "tensor parallel must divide the attention heads"
    devices = tuple(Device.canonicalize(f'{Device.DEFAULT}:{i}') for i in range(shard))
    hf_names = {'token_embd.weight': 'model.embed_tokens.weight', 'output_norm.weight': 'model.norm.weight', 'output.weight': 'lm_head.weight',
                'attn_norm.weight': 'input_layernorm.weight', 'ffn_norm.weight': 'post_attention_layernorm.weight',
                'attn_q_a.weight': 'self_attn.q_a_proj.weight', 'attn_q_a_norm.weight': 'self_attn.q_a_layernorm.weight',
                'attn_q_b.weight': 'self_attn.q_b_proj.weight', 'attn_kv_a_mqa.weight': 'self_attn.kv_a_proj_with_mqa.weight',
                'attn_kv_a_norm.weight': 'self_attn.kv_a_layernorm.weight', 'attn_k_b.weight': 'self_attn.kv_b_proj.weight',
                'attn_output.weight': 'self_attn.o_proj.weight', 'indexer.attn_q_b.weight': 'self_attn.indexer.wq_b.weight',
                'indexer.attn_k.weight': 'self_attn.indexer.wk.weight', 'indexer.proj.weight': 'self_attn.indexer.weights_proj.weight',
                'indexer.k_norm.weight': 'self_attn.indexer.k_norm.weight', 'indexer.k_norm.bias': 'self_attn.indexer.k_norm.bias',
                'ffn_gate_inp.weight': 'mlp.gate.weight', 'exp_probs_b.bias': 'mlp.gate.e_score_correction_bias',
                **{f'ffn_{p}.weight': f'mlp.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_shexp.weight': f'mlp.shared_experts.{p}_proj.weight' for p in ('gate', 'up', 'down')},
                **{f'ffn_{p}_exps.weight': f'mlp.experts.{{}}.{p}_proj.weight' for p in ('gate', 'up', 'down')}}
    shard_axes = {**{w: 0 for w in ('token_embd.weight', 'output.weight', 'attn_q_b.weight', 'attn_k_b.weight', 'ffn_gate.weight', 'ffn_up.weight')},
                  **{w: 1 for w in ('attn_output.weight', 'ffn_down.weight', 'ffn_gate_exps.weight', 'ffn_up_exps.weight')},
                  **{w: 2 for w in ('ffn_down_exps.weight',)}}

    global_names = ('token_embd.weight', 'output_norm.weight', 'output.weight')
    sources:dict[str, str|list[str]] = {k: hf_names[k] for k in global_names}
    for layer in range(cfg['num_hidden_layers']):
      for key, source in hf_names.items():
        if key in global_names or (key.startswith('indexer.') and cfg['indexer_types'][layer] != 'full'): continue
        source = f'model.layers.{layer}.' + source
        sources[f'blk.{layer}.{key}'] = [source.format(i) for i in range(cfg['n_routed_experts'])] if '{}' in source else source
    shard_map = {name: shard_axes[key] for name in sources if (key:=re.sub(r'^blk\.\d+\.', '', name)) in shard_axes}
    state_dict = hf_load(path, devices, sources, shard_map)
    block_size = tuple(cfg['quantization_config']['weight_block_size'])
    nope, value = cfg['qk_nope_head_dim'], cfg['v_head_dim']
    step = math.gcd(block_size[0], nope, value)

    config = TransformerConfig(
      num_blocks=cfg['num_hidden_layers'], dim=cfg['hidden_size'], hidden_dim=cfg['moe_intermediate_size'],
      n_heads=cfg['num_attention_heads'], n_kv_heads=1, norm_eps=cfg['rms_norm_eps'], vocab_size=cfg['vocab_size'],
      head_dim=cfg['qk_nope_head_dim'] + cfg['qk_rope_head_dim'], v_head_dim=cfg['v_head_dim'],
      rope_theta=cfg['rope_parameters']['rope_theta'], rope_dim=cfg['qk_rope_head_dim'],
      max_context=min(max_context, cfg['max_position_embeddings']) if max_context is not None else cfg['max_position_embeddings'],
      num_experts=cfg['n_routed_experts'], num_experts_per_tok=cfg['num_experts_per_tok'], norm_topk_prob=cfg['norm_topk_prob'],
      expert_gating_func=ExpertGating.SIGMOID if cfg['scoring_func'] == 'sigmoid' else ExpertGating.SOFTMAX,
      kv_lora_rank=cfg['kv_lora_rank'], q_lora_rank=cfg['q_lora_rank'], leading_dense_blocks=cfg['first_k_dense_replace'],
      shared_expert_dim=cfg['n_shared_experts'] * cfg['moe_intermediate_size'], shared_expert_gate=False, expert_bias=True,
      dense_hidden_dim=cfg['intermediate_size'], routed_scaling_factor=cfg['routed_scaling_factor'],
      indexer=IndexerConfig(cfg['index_n_heads'], cfg['index_head_dim'], cfg['index_topk'], rope_dim=cfg['qk_rope_head_dim'],
                            rope_interleave=cfg['indexer_rope_interleave']),
      indexer_shared=tuple(t != 'full' for t in cfg['indexer_types']), rope_interleave=cfg['rope_interleave'])
    model = Transformer(config)
    for p in (nn.state.get_parameters(model) if shard > 1 else []): p.to_(devices)
    for i, block in enumerate(model.blk):
      assert isinstance(block, MLATransformerBlock)
      prefix = f'blk.{i}.'
      w = state_dict[prefix+'attn_k_b.weight']
      kv = w.reshape(config.n_heads, nope + value, config.kv_lora_rank)
      state_dict[prefix+'attn_k_b.weight'] = kv[:, :nope].transpose(1, 2)
      state_dict[prefix+'attn_v_b.weight'] = kv[:, nope:]
      if (scale:=state_dict.get(prefix+'attn_k_b.weight_scale_inv')) is not None:
        # Repeat scales to align their blocks with each head's K/V slices.
        scales = scale.repeat_interleave(block_size[0] // step, -2)[:w.shape[0] // step].reshape(config.n_heads, -1, scale.shape[-1])
        state_dict[prefix+'attn_k_b.weight_scale_inv'] = scales[:, :nope // step].transpose(-1, -2)
        state_dict[prefix+'attn_v_b.weight_scale_inv'] = scales[:, nope // step:]
        block.kv_b_block_size = (step, block_size[1])
    for name, scale in state_dict.items():
      if not name.endswith('.weight_scale_inv'): continue
      projection = get_child(model, name.removesuffix('.weight_scale_inv'))
      if isinstance(projection, dict): projection['weight_scale_inv'] = scale
      else: projection.weight_scale_inv, projection.weight_block_size = scale, block_size
    nn.state.load_state_dict(model, state_dict, verbose=False, consume=True, realize=False)
    if realize:
      params = nn.state.get_parameters(model)
      packed = [s.bitcast(dtypes.uint8).contiguous() for s in params]
      Tensor.realize(*packed)
      for s, data in zip(params, packed): s.replace(data.bitcast(s.dtype))
    return model, cfg

  def warmup(self, prefill:int=1):
    for i in range(2): list(zip(range(2), self.generate([i if prefill > 1 else 0] * max(prefill, 1))))

  def get_start_pos(self, tokens:list[int]) -> int:
    # recurrent state can't be partially reused after divergence: reuse it only when tokens extend the cached prefix
    if self.has_recurrent_block:
      return len(self._cached_tokens) if self._cached_tokens and len(self._cached_tokens) < len(tokens) \
        and tokens[:len(self._cached_tokens)] == self._cached_tokens else 0
    prefix_len = sum(1 for _ in itertools.takewhile(lambda ab: ab[0] == ab[1], zip(tokens[:-1], self._cached_tokens)))
    if self.config.dflash is not None and prefix_len != len(self._cached_tokens): return 0
    return min(block._reusable_prefix_len(prefix_len, len(self._cached_tokens)) for block in self.blk)

  def _spec_step(self, anchor_id:UOp, anchor_pos:UOp, temperature:Tensor) -> Tensor:
    draft_tokens, draft_probs = self.dflash(anchor_id, anchor_pos, temperature, self.token_embd, self.output)
    return self.forward(draft_tokens, temperature, anchor_pos, draft_probs=draft_probs)

  def generate(self, tokens:list[int], chunk_size:int|None=None, temperature:float=0.0):
    if chunk_size is None: chunk_size = _default_chunk_size(self.config, self.token_embd.weight.device)
    if self.has_recurrent_block and not amd_custom_kernels_supported(self.token_embd.weight.device): chunk_size = 1
    v_start_pos = UOp.variable("start_pos", 0, self.max_context-1)
    v_toks = UOp.variable("toks", 1, chunk_size)
    # TODO: use UOp.variable for temperature once float variables are supported
    temp = Tensor([temperature])
    # recompute start_pos from what's currently valid in the caches
    start_pos = self.get_start_pos(tokens)
    out, prompt_len = None, len(tokens)
    while len(tokens) < self.max_context:
      if (dflash:=self.config.dflash) is not None and 0 < start_pos == len(tokens)-1 < self.max_context - dflash.n_draft - 1:
        res = self.spec_jit(UOp.variable("draft_anchor", 0, self.config.vocab_size - 1).bind(tokens[-1]),
                             UOp.variable("draft_pos", 1, self.max_context - dflash.n_draft - 1).bind(start_pos), temp)
        *outs, n = map(int, res.flatten().data())
        start_pos, out, step = start_pos + n + 1, None, outs[:n+1]
      else:
        n_toks = min(chunk_size, len(tokens) - start_pos)
        for i in self.config.ple.layers if self.config.ple else (): self.blk[i].ple.write_rows(tokens, start_pos, n_toks, chunk_size)
        sp, nt = v_start_pos.bind(start_pos), v_toks.bind(n_toks)
        if start_pos < prompt_len: inp = Tensor([tokens[start_pos:start_pos+n_toks] + [0] * (chunk_size - n_toks)], dtype="int32")[:, :nt]
        else: inp = Tensor([[tokens[-1]]], dtype="int32") if out is None else out
        out = self(inp, (sp,), temp).realize()
        start_pos += n_toks
        # chunked prefill: keep processing until all prompt tokens are consumed
        if start_pos < len(tokens): continue
        step = [int(out.item())]
      for tok in step:
        tokens.append(tok)
        self._cached_tokens = tokens[:-1]
        yield tok
