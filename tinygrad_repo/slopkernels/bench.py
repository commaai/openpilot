"""End-to-end exhaustive LLM kernel benchmark & adversarial verification suite for slopkernels on AMD GPUs."""
from __future__ import annotations

import argparse, functools, json, math, multiprocessing.connection as mp_conn, os, pathlib, re, statistics, sys, time
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

if str(root := pathlib.Path(__file__).resolve().parent.parent) not in sys.path: sys.path.insert(0, str(root))

from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.codegen import to_program, to_program_cache, to_program_config, to_program_context, to_program_key, schedule_cache
from tinygrad.codegen.compile import compile_linear, lower_linear
from tinygrad.device import DEV, host_of, Buffer
from tinygrad.dtype import AddrSpace, DType
from tinygrad.engine.realize import ExecContext, link_linear, pm_exec
from tinygrad.engine.worker import _WorkerContext, _init_worker
from tinygrad.helpers import ALL2ALL, NO_MEMORY_PLANNER, PARALLEL, ceildiv, colored, prod, unwrap
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.llm.model import GatedDeltaNetBlock, HCConfig, SSMConfig, TransformerBlock, TransformerConfig
from tinygrad.renderer import Renderer
from tinygrad.uop.ops import AxisType, KernelInfo, Ops, ParamArg
from tinygrad.uop.uir import parse_uir

import slopkernels
from slopkernels.src.amd import _amd_load

_QUANT_META: dict[str, tuple[int, int, DType, str]] = {
  "Q8_0": (8, 272, dtypes.uint16, "q8_0"), "Q6_K": (14, 210, dtypes.uint16, "q6"), "Q5_K": (13, 176, dtypes.uint32, "q5_k"),
  "Q4_K": (12, 144, dtypes.uint32, "q4_k"), "Q3_K": (11, 110, dtypes.uint16, "q3_k"), "Q2_K": (10, 84, dtypes.uint16, "q2_k"),
  "IQ4_XS": (23, 136, dtypes.uint32, "iq4_xs"), "IQ4_NL": (20, 144, dtypes.uint16, "iq4_nl"), "IQ3_S": (21, 110, dtypes.uint16, "iq3_s"),
  "IQ3_XXS": (18, 98, dtypes.uint16, "iq3_xxs"), "IQ2_S": (22, 82, dtypes.uint16, "iq2_s"), "IQ2_XS": (17, 74, dtypes.uint16, "iq2_xs"),
  "IQ2_XXS": (16, 66, dtypes.uint16, "iq2_xxs"), "IQ1_S": (19, 50, dtypes.uint16, "iq1_s"), "MXFP4": (39, 136, dtypes.uint8, "mxfp4"),
  "NVFP4": (40, 144, dtypes.uint32, "nvfp4"),
}
_ALL_QUANTS: tuple[str, ...] = tuple(_QUANT_META)
_OTF_FP8_QUANTS: tuple[str, ...] = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q3_K", "Q2_K", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_S", "MXFP4")
_NON_OTF_QUANTS: tuple[str, ...] = ("IQ4_NL", "IQ2_XS", "IQ2_XXS", "IQ1_S", "NVFP4")
_QUANT_UNIT: dict[int, tuple[int, int]] = {8: (32, 34), 20: (32, 18), 39: (32, 17), 40: (64, 36)}
_IQ_LUT_LEN: dict[int, int] = {16: 512, 17: 1024, 18: 256, 19: 4096, 21: 512, 22: 2048}
_AMD_PEAKS: dict[tuple[tuple[int, ...], int], tuple[str, float, float]] = {
  ((11, 0, 0), 96): ("RX 7900 XTX", 960.0, 122.9), ((11, 0, 0), 84): ("RX 7900 XT", 800.0, 103.0),
  ((11, 0, 0), 80): ("RX 7900 GRE", 576.0, 92.0), ((11, 0, 1), 60): ("RX 7800 XT", 624.0, 74.6),
  ((11, 0, 1), 54): ("RX 7700 XT", 432.0, 70.3), ((11, 0, 2), 32): ("RX 7600", 288.0, 43.5),
  ((12, 0, 1), 64): ("RX 9070 XT", 640.0, 195.0), ((12, 0, 1), 56): ("RX 9070", 640.0, 144.4),
  ((12, 0, 0), 32): ("RX 9060 XT", 320.0, 103.0),
  ((9, 4, 2), 304): ("MI300X", 5300.0, 1307.4), ((9, 5, 0), 256): ("MI350X", 8000.0, 2309.6),
}
_KNAME_WEIGHT: dict[str, int] = {
  "amd_gated_delta": 0, "rdna4_flash_attn": 1, "rdna3_flash_attn": 1, "rdna4_gemm_f16": 2, "rdna3_gemm_f16": 2,
  "cdna_gemm_f16": 2, "amd_gemv_quant_f32": 3, "amd_flash_decode": 4, "amd_flash_decode_rel": 4, "amd_gemv_f16_f32": 5, "amd_hc_coeffs": 6,
  "amd_attn_res_mix": 6, "amd_argmax": 6, "amd_loop_ctrl": 6, "amd_indexer_topk": 6,
}

@dataclass(frozen=True)
class BenchResult:
  name: str; median_us: float; min_us: float; gb_s: float; bw_pct: float; tflops: float; tflops_pct: float  # noqa: E702

ArgSpec = tuple[tuple[int, ...], DType] | int | tuple[str, int, int]

@dataclass(frozen=True)
class KernelSpec:
  kname: str; out_shape: tuple[int, ...]; arg_specs: tuple[ArgSpec, ...]; kw: tuple[tuple[str, int | float], ...]  # noqa: E702
  out_dtype: DType = dtypes.float32

VerifyFn = Callable[[Tensor], None]
FastSetupFn = Callable[[], tuple[tuple[Tensor | UOp, ...], VerifyFn]]
E2EEntry = tuple[str, int, int, Callable[[], tuple[Tensor, dict[str, int], int]]]
_SPECIALIZED_CACHE: dict[tuple[str, tuple[tuple[str, int | float], ...]], UOp] = {}
_PRECOMPILED_HCQ: dict[tuple[str, KernelSpec], tuple[UOp, tuple[int, ...]]] = {}
_WORKER_UIRS: dict[str, UOp] = {}

def _arch_info(dev:str) -> tuple[tuple[int, ...], bool]:
  raw = getattr(Device[dev], "target", None)
  target = tuple(int(x) for x in raw) if isinstance(raw, tuple) else (11, 0, 0)
  return target, target[0] == 9

def _peak_specs(dev:str) -> tuple[str, int, float, float]:
  d, target = Device[dev], _arch_info(dev)[0]
  cus = int(getattr(d, "cu_cnt", 0)) * int(getattr(d, "xccs", 1))
  spec = _AMD_PEAKS.get((target, cus)) or next((v for (t, _), v in _AMD_PEAKS.items() if t == target),
                                               (f"gfx{target[0]}{target[1]:x}{target[2]:x}", 0.0, 0.0))
  return spec[0], cus, spec[1], spec[2]

def _packed_words(rows:int, cols:int, qname:str) -> tuple[int, int, DType, str]:
  qtype, blk_bytes, w_dt, kname = _QUANT_META[qname]
  return qtype, (rows * cols * blk_bytes // 256) // w_dt.itemsize, w_dt, kname

def _buf(t:Tensor) -> Buffer:
  b = t.uop.buffer
  assert isinstance(b, Buffer)
  return b

def _nonuniform(shape:tuple[int, ...], dtype:DType, dev:str, scale:float=0.5, freq:float=0.017, phase:float=0.3, bias:float=0.0) -> Tensor:
  t = ((((Tensor.arange(prod(shape)) % 4093).cast(dtypes.float32) + Tensor.zeros(1, dtype=dtypes.float32, device=dev)) * freq + phase).sin()
       + bias) * scale
  return t.cast(dtype).reshape(shape).contiguous().realize()

@functools.cache
def _nonuniform_lut(dtype:DType, scale:float, freq:float, phase:float, bias:float=0.0) -> tuple[np.ndarray, np.ndarray]:
  idx = np.arange(4093, dtype=np.float32)
  vals = ((np.sin(idx * np.float32(freq) + np.float32(phase)) + np.float32(bias)) * np.float32(scale)).astype(np.float32)
  if dtype == dtypes.float16: vals = vals.astype(np.float16).astype(np.float32)
  elif dtype == dtypes.bfloat16:
    u = vals.view(np.uint32)
    vals = ((u + np.uint32(0x7fff) + ((u >> 16) & np.uint32(1))) & np.uint32(0xffff0000)).view(np.float32)
  return vals, np.concatenate([vals, vals])

def _eval_nonuniform_np(start:int, count:int, dtype:DType, scale:float=0.5, freq:float=0.017, phase:float=0.3, bias:float=0.0) -> np.ndarray:
  lut, lut2 = _nonuniform_lut(dtype, scale, freq, phase, bias)
  s0 = start % 4093
  return lut2[s0:s0 + count] if count <= 4093 else np.tile(lut, (s0 + count + 4092) // 4093)[s0:s0 + count]

@functools.cache
def _make_tile_np(qname:str, seed:int=7) -> np.ndarray:
  qtype, blk_bytes, _, _ = _QUANT_META[qname]
  unit_elems, unit_bytes = _QUANT_UNIT.get(qtype, (256, blk_bytes))
  n_units = 509 if unit_elems < 256 else 127  # prime so rows & experts never alias
  rng = np.random.default_rng(seed + qtype)
  # Full [0, 256) payload exercises negative weights/scales, high nibbles/grid bits, and IQ1_S +/-0.125 delta.
  blocks = rng.integers(0, 256, size=(n_units, unit_bytes), dtype=np.uint8)
  if qtype == 39:  # MXFP4: e<2 subnormals, e<116 RDNA3 small branch, >+5 jumps for RDNA4 wRef rescale
    hi = ((np.arange(n_units) // 4) % 2) == 1
    exps = np.where(hi, rng.integers(122, 128, size=(n_units,), dtype=np.uint8), rng.integers(110, 116, size=(n_units,), dtype=np.uint8))
    exps[1], exps[2] = 0, 1
    blocks[:, 0] = exps
    return blocks.reshape(-1)
  if qtype == 40:  # NVFP4: normal UE4M3 + subnormal (exp=0) + 0x7f (-> 0.0)
    sc = rng.integers(0x10, 0x30, size=(n_units, 4), dtype=np.uint8)
    sc[::17, 0], sc[5::29, 1] = rng.integers(0, 8, size=((n_units + 16) // 17,), dtype=np.uint8), 0x7f
    blocks[:, :4] = sc
    return blocks.reshape(-1)
  # Sanitize only fp16 d/dmin headers with 16x scale jumps between adjacent slabs so RDNA4 FP8 _rescale_block fires.
  d_off, dmin_off, base_d, signed_d = {
    8: (0, None, 0.004, True), 10: (80, 82, 0.004, False), 11: (108, None, 0.002, True), 12: (0, 2, 0.002, False),
    13: (0, 2, 0.001, False), 14: (208, None, 0.001, True), 16: (0, None, 0.004, True), 17: (0, None, 0.004, True),
    18: (0, None, 0.004, True), 19: (0, None, 0.004, True), 20: (0, None, 0.002, True), 21: (0, None, 0.002, True),
    22: (0, None, 0.004, True), 23: (0, None, 0.001, True),
  }[qtype]
  hi_mask = (((np.arange(n_units) // 4) % 2) == 1) if unit_elems < 256 else ((np.arange(n_units) % 2) == 1)
  def _make_d(scale:float, allow_neg:bool) -> np.ndarray:
    mags = np.where(hi_mask, rng.uniform(scale * 12.0, scale * 20.0, size=(n_units,)),
                    rng.uniform(scale, scale * 1.5, size=(n_units,))).astype(np.float32)
    if allow_neg: mags *= rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_units,))
    return mags.astype(np.float16).view(np.uint8).reshape(n_units, 2)
  blocks[:, d_off:d_off + 2] = _make_d(base_d, signed_d)
  if dmin_off is not None: blocks[:, dmin_off:dmin_off + 2] = _make_d(base_d * 0.5, False)
  return blocks.reshape(-1)

def _dequant_rows_np(tile_np:np.ndarray, qtype:int, start_byte:int, n_rows:int, row_bytes:int, cols:int) -> np.ndarray:
  raw = tile_np[(start_byte + np.arange(n_rows * row_bytes, dtype=np.int64)) % tile_np.size]
  try:
    from gguf import GGMLQuantizationType, dequantize
    return dequantize(raw, GGMLQuantizationType(qtype)).astype(np.float32, copy=False).reshape(n_rows, cols)
  except ImportError:
    return ggml_data_to_tensor(Tensor(raw, device="CPU"), n_rows * cols, qtype).reshape(n_rows, cols).numpy()

def _check_col_slices(n:int, cr:int=4) -> list[tuple[int, int]]:
  if n <= cr * 2: return [(0, n)]
  mid = min(n - cr, max(cr, (n // 2) + (16 if n >= 256 else 0)))
  return [(s, min(cr, n - s)) for s in dict.fromkeys([0, mid, n - cr])]

def _assert_close(got:np.ndarray, ref:np.ndarray, rtol:float, atol:float) -> None:
  np.testing.assert_allclose(got, ref, rtol=rtol, atol=max(atol, rtol * float(np.max(np.abs(ref))) if ref.size else atol))

class _BenchWorkspace:
  """Reusable GPU scratch workspace: 1 compiled uint8 tiler + pooled nonuniform/output buffers -> zero setup compiles."""
  MAX_TILE_SRC = 65536
  def __init__(self, dev:str):
    self.dev = Device.canonicalize(dev)
    self._pools: dict[tuple[DType, float, float, float, float], Tensor] = {}
    self._packed_buf: Tensor | None = None
    self._tiler_src: Tensor | None = None
    self._out_pool: Tensor | None = None
    self._tiler_linked: Any = None
    self._packed_cap = self._packed_filled = self._out_cap = 0
    self._packed_state: tuple[str, int] | None = None
    self._src_cache: dict[tuple[str, int], Tensor] = {}

  def out_tensor(self, shape:tuple[int, ...], dtype:DType=dtypes.float32) -> Tensor:
    need = ((need_b := prod(shape) * dtype.itemsize) + 3) // 4
    if self._out_pool is None or self._out_cap < need:
      self._out_cap = max(need, 8 * 1024 * 1024)
      self._out_pool = Tensor.empty(self._out_cap, dtype=dtypes.float32, device=self.dev).realize()
    return Tensor(UOp.from_buffer(_buf(self._out_pool).view(need_b, 0).ensure_allocated(), dtype, self.dev)).reshape(shape)

  def _ensure_tiler(self, need_bytes:int) -> None:
    if need_bytes <= self._packed_cap and self._tiler_linked is not None: return
    cap = max(need_bytes, 64 * 1024 * 1024)
    self._packed_buf = Tensor.empty(cap, dtype=dtypes.uint8, device=self.dev).realize()
    self._packed_cap, self._packed_state, self._packed_filled = cap, None, 0
    def pv(slot:int, name:str, hi:int) -> UOp:
      return UOp.variable(name, 1, hi).replace(arg=ParamArg(slot, dtypes.weakint, (1, hi), name, AddrSpace.ALU, None))
    p_dst, p_src = UOp.param(0, dtypes.uint8, (cap,)), UOp.param(1, dtypes.uint8, (self.MAX_TILE_SRC,))
    v_nb, v_sl, v_wg = pv(2, "n_bytes", cap), pv(3, "src_len", self.MAX_TILE_SRC), pv(4, "n_wg", (cap + 255) // 256)
    g, l = UOp.range(v_wg, 0, AxisType.GLOBAL), UOp.range(256, 1, AxisType.LOCAL)
    idx = g * 256 + l
    ok = idx < v_nb
    kern = p_dst[idx.valid(ok)].store(p_src[(idx % v_sl).valid(ok)].load()).end(l, g).sink(arg=KernelInfo(name="bench_tile_u8", opts_to_apply=()))
    self._tiler_src = Tensor.empty(self.MAX_TILE_SRC, dtype=dtypes.uint8, device=self.dev).realize()
    b_nb, b_sl, b_wg = UOp.variable("n_bytes", 1, cap), UOp.variable("src_len", 1, self.MAX_TILE_SRC), UOp.variable("n_wg", 1, (cap + 255) // 256)
    linear, externs = Tensor(self._packed_buf.uop.after(kern.call(self._packed_buf.uop, self._tiler_src.uop, b_nb, b_sl, b_wg))).linear_with_externs()
    self._tiler_linked = link_linear(compile_linear(linear, beam=0, profile=False, cache=True), list(externs))

  def tile_u8(self, n_bytes:int, tile_np:np.ndarray, state_key:tuple[str, int]|None=None) -> Tensor:
    self._ensure_tiler(n_bytes)
    assert self._packed_buf is not None and self._tiler_src is not None and self._tiler_linked is not None
    if state_key is None or self._packed_state != state_key or self._packed_filled < n_bytes:
      if state_key is None or (src_t := self._src_cache.get(state_key)) is None:
        src_t = Tensor(np.pad(tile_np, (0, self.MAX_TILE_SRC - tile_np.size)), device=self.dev).realize()
        if state_key is not None: self._src_cache[state_key] = src_t
      _buf(self._tiler_src).copy_from(_buf(src_t))
      ctx = ExecContext({"n_bytes": n_bytes, "src_len": int(tile_np.size), "n_wg": (n_bytes + 255) // 256},
                        update_stats=False, wait=True, cache=True)
      for raw in self._tiler_linked.src: pm_exec.rewrite(raw.without_after, ctx)
      self._packed_state, self._packed_filled = state_key, (n_bytes if state_key is not None else 0)
    return Tensor(UOp.from_buffer(_buf(self._packed_buf).view(n_bytes, 0), dtypes.uint8, self.dev))

  def packed(self, n_bytes:int, qname:str, seed:int=7) -> tuple[Tensor, np.ndarray]:
    tile_np = _make_tile_np(qname, seed)
    return self.tile_u8(n_bytes, tile_np, (qname, seed)), tile_np

  def nonuniform(self, shape:tuple[int, ...], dtype:DType, scale:float=0.5, freq:float=0.017, phase:float=0.3, bias:float=0.0) -> Tensor:
    need, key = prod(shape), (dtype, scale, freq, phase, bias)
    if (pool := self._pools.get(key)) is None or pool.numel() < need:
      pool = self._pools[key] = _nonuniform((max(need, 4 * 1024 * 1024 if dtype.itemsize <= 2 else 2 * 1024 * 1024),),
                                            dtype, self.dev, scale=scale, freq=freq, phase=phase, bias=bias)
    return Tensor(UOp.from_buffer(_buf(pool).view(need * dtype.itemsize, 0), dtype, self.dev)).reshape(shape)

def _make_cache_flusher(flush_mb:int, dev:str) -> Callable[[], None]:
  if flush_mb <= 0: return lambda: None
  n_f32, n_wg, threads = flush_mb * 1024 * 1024 // 4, 1024, 256
  # Incompressible data so DCC cannot bypass VRAM; temporal vector loads evict L2/L3.
  src = ((((Tensor.arange(n_f32, dtype=dtypes.uint32) + Tensor.zeros(1, dtype=dtypes.uint32, device=dev))
           * 2654435761) >> 24).cast(dtypes.float32) * 0.001).contiguous().realize()
  dst = Tensor.empty(n_wg * threads, dtype=dtypes.float32, device=dev).realize()
  p_dst, p_src = UOp.param(0, dtypes.float32, (n_wg * threads,)), UOp.param(1, dtypes.float32, (n_f32,))
  g, l = UOp.range(n_wg, 0, AxisType.GLOBAL), UOp.range(threads, 1, AxisType.LOCAL)
  tid, n_v4, stride = g * threads + l, n_f32 // 4, n_wg * threads
  it, acc = UOp.range((n_v4 + stride - 1) // stride, 2), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc[0].store(UOp.const(0.0, dtypes.float32)))
  idx = tid + it * stride
  v4 = _amd_load(p_src[idx.minimum(n_v4 - 1) * 4], 4, stream=False)
  upd = acc[0].store(acc.after(it)[0].load() + (idx < n_v4).where(v4[0] + v4[1] + v4[2] + v4[3], 0.0)).end(it)
  kern = p_dst[tid].store(acc.after(upd)[0].load()).end(l, g).sink(arg=KernelInfo(name="bench_flush_l2", opts_to_apply=()))
  Device[dev].synchronize()
  linear, externs = Tensor(dst.uop.after(kern.call(dst.uop, src.uop))).linear_with_externs()
  linked = link_linear(compile_linear(linear, beam=0, profile=False, cache=True), list(externs))
  ctx, keep = ExecContext({}, update_stats=False, wait=True, cache=True), (src, dst, linked)
  def _flush() -> None:
    _ = keep
    for raw in linked.src: pm_exec.rewrite(raw.without_after, ctx)
  _flush()
  return _flush

def _bind_alloc_device(k:UOp, dev:str|tuple[str, ...]) -> UOp:
  if k.op is Ops.SINK and k.arg is None:
    return k.substitute({b: b.replace(src=b.src[:1] + UOp.device_range_src(dev), arg=replace(b.arg, device=dev))
                         for b in k.toposort() if b.op is Ops.ALLOC and b.arg.device is None})
  return k

def _krun(name:str, shp:tuple[int, ...], dev:str|tuple[str, ...], *args:Tensor|UOp, axis:int|None=None,
          dtype:DType=dtypes.float32, **kw:int|float) -> Tensor:
  kw_key = tuple(sorted(kw.items()))
  if (k := _SPECIALIZED_CACHE.get((name, kw_key))) is None:
    k = _SPECIALIZED_CACHE[(name, kw_key)] = unwrap(slopkernels.get(name)).specialize(**kw)
  k, o = _bind_alloc_device(k, dev), UOp.alloc(shp, dtype, device=dev, axis=axis)
  used = {p.arg.slot for p in k.toposort() if p.op is Ops.PARAM}
  return Tensor(o.after(k.call(o, *(UOp.const(0) if i not in used else (a.uop if isinstance(a, Tensor) else a) for i, a in enumerate(args, 1)))))

@functools.cache
def _iq_lut(t:int, dev:str|tuple[str, ...]) -> tuple[UOp, int]:
  if t not in _IQ_LUT_LEN: return Tensor(np.array([0], dtype=np.uint32), device=dev).realize().uop, 1
  from tinygrad.runtime.autogen import ggml_common as g
  grid, nw = {16:(g.iq2xxs_grid, 2), 17:(g.iq2xs_grid, 2), 19:(g.iq1s_grid, 2), 22:(g.iq2s_grid, 2), 18:(g.iq3xxs_grid, 1), 21:(g.iq3s_grid, 1)}[t]
  words = tuple((v >> (32 * i)) & 0xffffffff for v in grid for i in range(nw))
  return Tensor(np.array(words, dtype=np.uint32), device=dev).realize().uop, len(words)

def _exec_span_s(linked:UOp, ctx:ExecContext) -> float:
  """Execute a linked LINEAR and return true GPU wall-clock span (max(end) - min(start)), capturing inter-kernel barriers."""
  tot = 0.0
  for raw in linked.src:
    c = raw.without_after
    ets = pm_exec.rewrite(c, ctx)
    if (info := c.arg.hcq) is not None:
      slots = {d: cast(Buffer, s.buffer) for d, s in zip(info.device, c.src[1:])} if info.kernels and info.kernels[0][3] else {}
      st_en = [(slots[d].host.view(fmt="Q")[p[0]], slots[d].host.view(fmt="Q")[p[1]], Device[d].timestamp_divider)
               for d, _, _, p, *_ in info.kernels if p]
      if st_en: tot += float(max(en for _, en, _ in st_en) - min(st for st, _, _ in st_en)) / st_en[0][2] / 1e6
      else: tot += sum(map(unwrap, ets[1:]))
    else: tot += sum(map(unwrap, ets))
  return tot

def _scan_amd_spills(dev:str) -> tuple[int, int, list[tuple[int, str]]]:
  """Inspect compiled AMD ELF descriptors in to_program_cache for VGPR spills (private_segment_size > 0)."""
  if not dev.startswith("AMD"): return 0, 0, []
  try: from tinygrad.runtime.ops_amd import _amd_program_image
  except ImportError: return 0, 0, []
  spills: list[tuple[int, str]] = []
  for prg in to_program_cache.values():
    if len(prg.src) > 3 and isinstance(lib := prg.src[3].arg, bytes) and lib[:4] == b"\x7fELF" and lib[18:20] == b"\xe0\x00":
      data, _ = _amd_program_image(dev, lib)
      if data.private_segment_size > 0:
        spills.append((int(data.private_segment_size), str(getattr(prg.src[0].arg, "name", prg.src[0].arg))))
  spills.sort(key=lambda x: (-x[0], x[1]))
  return len(spills), (spills[0][0] if spills else 0), spills

def _time_spec(spec:KernelSpec, raw_args:tuple[Tensor | UOp, ...], verify:VerifyFn|None, warmup:int, iters:int,
               flush_fn:Callable[[], None], ws:_BenchWorkspace, dev:str) -> tuple[float, float]:
  Device[dev].synchronize()
  if (pre := _PRECOMPILED_HCQ.get((dev, spec))) is not None:
    hcq_lin, ext_slots = pre
    out = ws.out_tensor(spec.out_shape, spec.out_dtype)
    externs = [out.uop.base if s == 0 else (a.uop.base if isinstance(a := raw_args[s - 1], Tensor) else (a if a.is_bound_var else a.base))
               for s in ext_slots]
    linked = link_linear(hcq_lin, externs)
  else:
    out = _krun(spec.kname, spec.out_shape, dev, *raw_args, axis=None, dtype=spec.out_dtype, **dict(spec.kw))
    linear, exts = out.linear_with_externs()
    externs = list(exts)
    linked = link_linear(compile_linear(linear, beam=0, profile=True, cache=True), externs)
  var_vals = {f"e{i}": int(x.arg.val) for i, x in enumerate(externs) if x.is_bound_var}
  ctx = ExecContext(var_vals, tuple(externs), update_stats=False, wait=True, cache=True)
  _exec_span_s(linked, ctx)
  if verify is not None: verify(out)
  elif not math.isfinite(first := float(out.flatten()[:1].float().item())): raise RuntimeError(f"non-finite benchmark output: {first}")
  for _ in range(max(0, warmup - 1)): _exec_span_s(linked, ctx)
  times_us: list[float] = []
  for _ in range(iters):
    flush_fn()
    times_us.append(_exec_span_s(linked, ctx) * 1e6)
  return statistics.median(times_us), min(times_us)

# ******** zero-semaphore parallel UIR emit + specialize + deduplicated compilation ********

def _worker_emit_uir(name:str) -> str:
  slopkernels.get(name)
  return name

def _worker_specialize(task:tuple[int, KernelSpec, str, dict[str, Any]]) -> tuple[int, UOp, UOp, tuple[int, ...]]:
  idx, spec, dev, ctx = task
  with Context(**{**ctx, "ALLOW_DEVICE_USAGE": 0, "SPEC": 0}):
    if (uir := _WORKER_UIRS.get(spec.kname)) is None:
      uir = _WORKER_UIRS[spec.kname] = parse_uir((slopkernels.UIR_DIR / f"{spec.kname}.uir").read_text(encoding="utf-8"))
    k = uir.specialize(**dict(spec.kw))
    k_dev, o = _bind_alloc_device(k, dev), UOp.alloc(spec.out_shape, spec.out_dtype, device=dev)
    used = {p.arg.slot for p in k_dev.toposort() if p.op is Ops.PARAM}
    d_args: list[UOp] = []
    for i, a in enumerate(spec.arg_specs, 1):
      if i not in used: d_args.append(UOp.const(0))
      elif isinstance(a, int): d_args.append(UOp.const(a))
      elif isinstance(a[0], str): d_args.append(UOp.variable(a[0], a[1], a[2]).bind(a[1]))
      else: d_args.append(UOp.new_buffer(dev, prod(a[0]), a[1]).reshape(a[0]))
    linear, externs = Tensor(o.after(k_dev.call(o, *d_args))).linear_with_externs()
    buf_to_slot = {(a if a.is_bound_var else a.base): i + 1 for i, a in enumerate(d_args) if a.op is not Ops.CONST}
    return idx, k, linear, tuple(buf_to_slot.get(e if e.is_bound_var else e.base, 0) for e in externs)

def _worker_compile(task:tuple[Any, UOp, Renderer, dict[str, Any]]) -> tuple[Any, UOp]:
  key, ast, ren, ctx = task
  with Context(**{**ctx, "ALLOW_DEVICE_USAGE": 0}): return key, to_program(ast, ren)

def _worker_hcq_compile(task:tuple[int, UOp, str, dict[str, Any]]) -> tuple[int, UOp]:
  idx, lin_compiled, dev_str, ctx = task
  with Context(**{**ctx, "DEV": dev_str, "ALLOW_DEVICE_USAGE": 0}):
    import tinygrad.runtime.ops_amd, tinygrad.runtime.support.usb  # noqa: F401, E401
    return idx, lower_linear(lin_compiled, True)

def _compile_cache_key(linear:UOp) -> tuple[Any, ...]:
  return (linear, 0, False, True, ALL2ALL >= 1, tuple(DEV.value), NO_MEMORY_PLANNER.value,
          *[x.value for x in to_program_config])

def _sub_programs(linear:UOp, ren:Renderer) -> UOp:
  subs = {c: c.replace(src=(to_program_cache[to_program_key(c.body, ren)], *c.src[1:])) for c in linear.toposort()
          if c.op is Ops.CALL and c.body.op is Ops.SINK and isinstance(c.body.arg, KernelInfo)}
  return linear.substitute(subs) if subs else linear

def _pipe_worker(conn:Any) -> None:
  _init_worker()
  while (msg := conn.recv()) is not None:
    fn, batch = msg
    try: conn.send((True, [fn(item) for item in batch]))
    except BaseException as e: conn.send((False, e))

class _PipePool:
  """Zero-semaphore process pool over OS duplex pipes (avoids Python 3.14 SemLock sem_unlink races)."""
  def __init__(self, n_workers:int):
    ctx = _WorkerContext()
    self._conns: list[Any] = []
    self._procs: list[Any] = []
    for _ in range(n_workers):
      p_conn, c_conn = ctx.Pipe()
      p = ctx.Process(target=_pipe_worker, args=(c_conn,), daemon=True)
      p.start()
      c_conn.close()
      self._conns.append(p_conn)
      self._procs.append(p)

  def __enter__(self) -> _PipePool: return self
  def __exit__(self, *_:Any) -> None:
    for c in self._conns:
      try: c.send(None)
      except OSError: pass
      c.close()
    for p in self._procs:
      p.join(timeout=5)
      if p.is_alive(): p.terminate(); p.join()  # noqa: E702

  def imap_unordered(self, fn:Callable[[Any], Any], items:Iterable[Any], chunksize:int=1) -> Iterator[Any]:
    it, cs = iter(items), max(1, chunksize)
    def nxt() -> list[Any]: return [x for _, x in zip(range(cs), it)]
    busy: list[Any] = []
    for c in self._conns:
      if not (b := nxt()): break
      c.send((fn, b))
      busy.append(c)
    while busy:
      ready: list[Any] = mp_conn.wait(busy)
      for c in ready:
        ok, res = c.recv()
        if not ok: raise res
        if b := nxt(): c.send((fn, b))
        else: busy.remove(c)
        yield from res

def _compile_linears(linears:list[UOp], dev:str, jobs:int, pool:_PipePool|None=None,
                     priorities:list[int]|None=None) -> tuple[int, float]:
  """Deduplicate and compile all unique KernelInfo ASTs + HCQ graphs for a batch of linears into tinygrad caches."""
  if not linears: return 0, 0.0
  t0, ren, ctx = time.perf_counter(), Device.renderer_for(dev), {v.key: v.value for v in to_program_context}
  dev_str = ";".join(dict.fromkeys([str(Device.target_for(dev)), str(Device.target_for(host_of()))]))
  unique_asts: dict[Any, UOp] = {}
  for lin in linears:
    for c in lin.toposort():
      if c.op is Ops.CALL and c.body.op is Ops.SINK and isinstance(c.body.arg, KernelInfo):
        if (k := to_program_key(c.body, ren)) not in to_program_cache and k not in unique_asts: unique_asts[k] = c.body
  n_w = min(max(1, jobs), 16, max(len(unique_asts), len(linears)))
  with (nullcontext(pool) if pool is not None else (_PipePool(n_w) if n_w > 1 else nullcontext())) as p:
    def _run(fn:Callable[[Any], Any], items:list[Any], cs:int=1) -> Iterator[Any]:
      return p.imap_unordered(fn, items, chunksize=cs) if p is not None else map(fn, items)
    if unique_asts:
      tasks = sorted(((k, a, ren, ctx) for k, a in unique_asts.items()), key=lambda x: len(x[1].toposort()), reverse=True)
      for key, prg in _run(_worker_compile, tasks): to_program_cache[key] = prg
    pri = priorities if priorities is not None else list(range(len(linears)))
    hcq_tasks = sorted(((i, _sub_programs(lin, ren), dev_str, ctx) for i, lin in enumerate(linears)
                        if _compile_cache_key(lin) not in schedule_cache), key=lambda x: (pri[x[0]], x[0]))
    for i, hcq_lin in _run(_worker_hcq_compile, hcq_tasks, max(1, len(hcq_tasks) // (max(1, n_w) * 4))):
      schedule_cache[_compile_cache_key(linears[i])] = hcq_lin
  return len(unique_asts), time.perf_counter() - t0

def _precompile_specs(specs:list[KernelSpec], dev:str, jobs:int) -> tuple[int, float]:
  if not specs: return 0, 0.0
  t0, dev, ctx = time.perf_counter(), Device.canonicalize(dev), {v.key: v.value for v in to_program_context}
  knames = sorted({s.kname for s in specs}, key=lambda n: (_KNAME_WEIGHT.get(n, 9), n))
  uniq_specs = list(dict.fromkeys(specs))
  n_w = min(max(1, jobs), max(len(uniq_specs), len(knames)))
  with (_PipePool(n_w) if n_w > 1 else nullcontext()) as pool:
    def _run(fn:Callable[[Any], Any], items:list[Any], cs:int=1) -> Iterator[Any]:
      return pool.imap_unordered(fn, items, chunksize=cs) if pool is not None else map(fn, items)
    list(_run(_worker_emit_uir, knames))
    spec_tasks = sorted(((i, sp, dev, ctx) for i, sp in enumerate(uniq_specs)), key=lambda x: (_KNAME_WEIGHT.get(x[1].kname, 9), x[1].kname))
    linears: list[UOp] = [UOp.const(0)] * len(uniq_specs)
    exts: list[tuple[int, ...]] = [()] * len(uniq_specs)
    for idx, k, lin, ext_slots in _run(_worker_specialize, spec_tasks, max(1, len(spec_tasks) // (n_w * 4))):
      _SPECIALIZED_CACHE[(uniq_specs[idx].kname, uniq_specs[idx].kw)], linears[idx], exts[idx] = k, lin, ext_slots
    n_comp, _ = _compile_linears(linears, dev, jobs, pool=pool, priorities=[_KNAME_WEIGHT.get(sp.kname, 9) for sp in uniq_specs])
    for idx, lin in enumerate(linears): _PRECOMPILED_HCQ[(dev, uniq_specs[idx])] = (schedule_cache[_compile_cache_key(lin)], exts[idx])
  return n_comp, time.perf_counter() - t0

# ******** numpy reference verifiers ********

def _verify_sdpa_np(out_np:np.ndarray, q_np:np.ndarray, k_np:np.ndarray, v_np:np.ndarray,
                    causal:bool, q_start:int=0, rtol:float=5e-3, atol:float=5e-3) -> None:
  scores = (q_np @ k_np.T) * np.float32(1.0 / math.sqrt(q_np.shape[-1]))
  if causal:
    scores = np.where(np.arange(k_np.shape[0])[None, :] <= q_start + np.arange(q_np.shape[0])[:, None], scores, np.float32(-np.inf))
  probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
  _assert_close(out_np, (probs / np.sum(probs, axis=-1, keepdims=True)) @ v_np, rtol=rtol, atol=atol)

def _rel_attn_ref(q:np.ndarray, kv:np.ndarray, rel:np.ndarray, sink:np.ndarray, start_pos:int, window:int) -> np.ndarray:
  (_, H, T, D), N, E = q.shape, kv.shape[3], rel.shape[-1]
  out = np.zeros(q.shape, dtype=np.float32)
  for t in range(T):
    L = min(start_pos + 1 + t, N)
    j = np.arange(max(0, L - window) if window else 0, L)
    k, v = (np.repeat(kv[i][:, :, j].astype(np.float32), H // kv.shape[2], axis=1) for i in range(2))
    dist = L - 1 - j
    s = np.einsum("bhd,bhnd->bhn", q[:, :, t].astype(np.float32), k) / np.sqrt(D)
    s = s + np.where(dist < E, rel[:, :, t][..., np.minimum(dist, E - 1)], 0.0)
    m = np.maximum(s.max(-1), sink[:, :, t])
    p = np.exp(s - m[..., None])
    out[:, :, t] = np.einsum("bhn,bhnd->bhd", p, v) / (p.sum(-1) + np.exp(sink[:, :, t] - m))[..., None]
  return out

# ******** exhaustive adversarial benchmark suite ********

def _build_benchmark_entries(dev:str, ws:_BenchWorkspace) -> list[tuple[str, int, int, FastSetupFn, KernelSpec]]:
  target, cdna = _arch_info(dev)
  CR, arch = 4, ("cdna" if cdna else "rdna4" if target[0] == 12 else "rdna3")
  entries: list[tuple[str, int, int, FastSetupFn, KernelSpec]] = []
  seen: set[str] = set()
  def _add(name:str, io_bytes:int, flops:int, setup_fn:FastSetupFn, spec:KernelSpec) -> None:
    if name not in seen: seen.add(name); entries.append((name, io_bytes, flops, setup_fn, spec))  # noqa: E702

  def _make_x(rows:int, cols:int, dt:DType, freq:float, zero_row:bool) -> tuple[Tensor, np.ndarray | None]:
    if not zero_row: return ws.nonuniform((rows, cols), dt, scale=0.5, freq=freq, phase=0.3, bias=0.15), None
    x_np = _eval_nonuniform_np(0, rows * cols, dt, 0.5, freq, 0.3, bias=0.15).reshape(rows, cols).copy()
    x_np[0, :] = 0.0
    if rows > 1: x_np[-1, :min(64, cols)] = 0.0
    return Tensor(x_np.astype(np.float16 if dt == dtypes.float16 else np.float32), device=dev).realize(), x_np

  def _add_qlinear(qname:str, m:int, n:int, k:int, x_dt:DType, *, group_rows:int=0, groups:int=1,
                   arch_override:int|None=None, zero_row:bool=False, label_suffix:str="") -> None:
    qtype, w_len, w_dt, _ = _packed_words(groups * n, k, qname)
    raw_bytes, row_bytes, lut_len, tot_m = w_len * w_dt.itemsize, k * _QUANT_META[qname][1] // 256, _IQ_LUT_LEN.get(qtype, 1), groups * m
    is_gemm = groups == 1 and m % 16 == 0 and n % 16 == 0
    if is_gemm:
      mt = 8 if m % 128 == 0 and m >= 256 else 4 if m % 64 == 0 else 2 if m % 32 == 0 else 1
      kw: dict[str, int | float] = dict(qtype=qtype, m_blks=m // (mt * 16), m_tiles=mt, out_features=n, in_features=k, raw_bytes=raw_bytes)
      spec = KernelSpec(f"{arch}_gemm_f16", (m, n), (((raw_bytes,), dtypes.uint8), ((m, k), dtypes.float16), ((lut_len,), dtypes.uint32), m),
                        tuple(sorted(kw.items())))
    else:
      kw = dict(qtype=qtype, tokens=tot_m, x_rows=tot_m, out_features=n, in_features=k, raw_bytes=raw_bytes,
                group_rows=group_rows, use_sel=0, x_share=1, ndev=1, arch=target[0] if arch_override is None else arch_override, num_experts=0)
      spec = KernelSpec("amd_gemv_quant_f32", (tot_m, n), (((raw_bytes,), dtypes.uint8), ((tot_m, k), dtypes.float32),
                        ((lut_len,), dtypes.int32), ((lut_len,), dtypes.uint32)), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w_u8, tile_np = ws.packed(raw_bytes, qname, seed=7)
      eff_xdt = dtypes.float16 if is_gemm else x_dt
      x, x_np_z = _make_x(tot_m, k, eff_xdt, 0.013, zero_row)
      lut, _ = _iq_lut(qtype, dev)
      col_slices = _check_col_slices(n, CR)
      def _verify(out:Tensor) -> None:
        out_np = out.numpy()
        rtol, atol = (8e-2, 8e-2) if (is_gemm and target[0] == 12 and m >= 64 and n >= 2048 and n % 128 == 0) else (4e-2, 5e-2)
        if groups == 1:
          w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, s * row_bytes, cnt, row_bytes, k) for s, cnt in col_slices], axis=0)
          cm = min(m, 128)
          xh = x_np_z[:cm] if x_np_z is not None else _eval_nonuniform_np(0, cm * k, eff_xdt, 0.5, 0.013, 0.3, bias=0.15).reshape(cm, k)
          got_c, ref_c = np.concatenate([out_np[:cm, s:s + cnt] for s, cnt in col_slices], axis=1), xh @ w_ref.T
          if m > 128:
            xt = x_np_z[m - 8:] if x_np_z is not None else _eval_nonuniform_np((m - 8) * k, 8 * k, eff_xdt, 0.5, 0.013, 0.3, bias=0.15).reshape(8, k)
            got_c = np.concatenate([got_c, np.concatenate([out_np[m - 8:, s:s + cnt] for s, cnt in col_slices], axis=1)], axis=0)
            ref_c = np.concatenate([ref_c, xt @ w_ref.T], axis=0)
          _assert_close(got_c, ref_c, rtol=rtol, atol=atol)
        else:
          gs, rs = [], []
          for g_i in (0, groups - 1):
            w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, (g_i * n + s) * row_bytes, cnt, row_bytes, k) for s, cnt in col_slices], axis=0)
            gs.append(np.concatenate([out_np[g_i * m:(g_i + 1) * m, s:s + cnt] for s, cnt in col_slices], axis=1))
            rs.append(_eval_nonuniform_np(g_i * m * k, m * k, x_dt, 0.5, 0.013, 0.3, bias=0.15).reshape(m, k) @ w_ref.T)
          _assert_close(np.concatenate(gs, axis=0), np.concatenate(rs, axis=0), rtol=rtol, atol=atol)
      return ((w_u8, x, lut, UOp.const(m)) if is_gemm else (w_u8, x, lut, lut)), _verify
    kind = "gemm" if is_gemm else ("gquant" if groups > 1 else "gemv")
    _add(f"quant_{kind}_{qname}_{f'G{groups}_' if groups > 1 else ''}{m}x{n}x{k}{'_zrow' if zero_row else ''}{label_suffix}",
         raw_bytes + tot_m * k * (2 if is_gemm else x_dt.itemsize) + tot_m * n * 4, 2 * tot_m * n * k, _setup, spec)

  def _add_moe(qname:str, n_exp:int, topk:int, mn:int, mk:int, *, t_tok:int=1, down_proj:bool=False,
               route_mode:str="uniform", zero_row:bool=False, label_suffix:str="") -> None:
    qtype, per_e_words, w_dt, _ = _packed_words(mn, mk, qname)
    raw_bytes, row_bytes, m_tot = n_exp * per_e_words * w_dt.itemsize, mk * _QUANT_META[qname][1] // 256, t_tok * topk
    x_rows, x_share, lut_len = ((m_tot, 1) if down_proj else (t_tok, topk)) + (_IQ_LUT_LEN.get(qtype, 1),)
    kw: dict[str, int | float] = dict(qtype=qtype, tokens=m_tot, x_rows=x_rows, out_features=mn, in_features=mk, raw_bytes=raw_bytes,
                                      group_rows=0, use_sel=1, x_share=x_share, ndev=1, arch=target[0], num_experts=n_exp)
    spec = KernelSpec("amd_gemv_quant_f32", (m_tot, mn),
                      (((raw_bytes,), dtypes.uint8), ((x_rows, mk), dtypes.float32), ((m_tot,), dtypes.int32), ((lut_len,), dtypes.uint32)),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w_u8, tile_np = ws.packed(raw_bytes, qname, seed=19 if t_tok == 1 else 23)
      if route_mode == "single_last": sel_np = np.full((m_tot,), n_exp - 1, dtype=np.int32)
      elif route_mode == "skewed":
        rng_m = np.random.default_rng(17 + n_exp + t_tok)
        sel_np = np.where(rng_m.random(m_tot) < 0.65, rng_m.integers(0, min(2, n_exp), size=(m_tot,)),
                          rng_m.integers(0, n_exp, size=(m_tot,))).astype(np.int32)
      elif route_mode == "pad16":  # variable-length symbolic-T prefill: only 16 tokens active, rest padded -1
        sel_np = np.full((m_tot,), -1, dtype=np.int32)
        act = min(16 * topk, m_tot)
        sel_np[:act] = np.random.default_rng(31 + n_exp + t_tok).integers(0, n_exp, size=(act,), dtype=np.int32)
      elif route_mode == "pad0": sel_np = np.full((m_tot,), -1, dtype=np.int32)
      elif route_mode == "pad_oob":  # multi-GPU row_mask: valid experts + -1 (below) + n_exp (above local_experts)
        sel_np = np.random.default_rng(41 + n_exp + t_tok).integers(0, n_exp, size=(m_tot,), dtype=np.int32)
        sel_np[1::3] = -1
        sel_np[2::3] = n_exp
      else:
        sel_np = (((np.arange(topk, dtype=np.int32) * 37 + 5) % n_exp) if t_tok == 1 else
                  np.random.default_rng(7 + n_exp + t_tok).integers(0, n_exp, size=(m_tot,), dtype=np.int32))
      sel = Tensor(sel_np, dtype=dtypes.int32, device=dev).realize()
      x, x_np_z = _make_x(x_rows, mk, dtypes.float32, 0.011, zero_row)
      lut, _ = _iq_lut(qtype, dev)
      col_slices = _check_col_slices(mn, CR)
      def _verify(out:Tensor) -> None:
        out_np, tol = out.numpy(), ((8e-2, 8e-2) if (target[0] == 12 and t_tok >= 16) else (4e-2, 5e-2))
        uses_routed_moe = ((target[0] == 12 and qname in _OTF_FP8_QUANTS) or
                           (target[0] == 9 and qname in ("Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ2_XXS", "IQ1_S") and mk % 256 == 0
                            and (m_tot >= n_exp or qname in ("IQ1_S", "IQ2_XXS")))) and (
                           (m_tot // x_share) >= 16 and mn >= 64 and mn % 64 == 0 and mk >= 256 and mn * mk >= 65536)
        if route_mode == "pad0":
          # Routed MoE only scatters active tiles; unrouted -1 rows are masked by model.py's weighted sum.
          if not uses_routed_moe: np.testing.assert_allclose(out_np, 0.0, rtol=0.0, atol=1e-6)
          return
        slots = list(range(min(m_tot, 16))) + (list(range(m_tot // 2, m_tot // 2 + 4)) if m_tot > 40 else []) + (
          list(range(m_tot - 4, m_tot)) if m_tot > 20 else [])
        got_r, ref_r = [], []
        for s_i in slots:
          eid, xr = int(sel_np[s_i]), s_i // x_share
          if eid < 0 or eid >= n_exp:
            if not uses_routed_moe:
              got_r.append(np.concatenate([out_np[s_i, s:s + cnt] for s, cnt in col_slices], axis=0))
              ref_r.append(np.zeros(got_r[-1].shape, dtype=np.float32))
          else:
            w_ref = np.concatenate([_dequant_rows_np(tile_np, qtype, (eid * mn + s) * row_bytes, cnt, row_bytes, mk)
                                    for s, cnt in col_slices], axis=0)
            x_r = x_np_z[xr] if x_np_z is not None else _eval_nonuniform_np(xr * mk, mk, dtypes.float32, 0.5, 0.011, 0.3, bias=0.15)
            got_r.append(np.concatenate([out_np[s_i, s:s + cnt] for s, cnt in col_slices], axis=0))
            ref_r.append(x_r @ w_ref.T)
        if got_r: _assert_close(np.stack(got_r), np.stack(ref_r), rtol=tol[0], atol=tol[1])
      return (w_u8, x, sel, lut), _verify
    n_act = 0 if route_mode == "pad0" else 1 if route_mode == "single_last" else min(16 * topk if route_mode == "pad16" else m_tot, n_exp)
    eff_m = 0 if route_mode == "pad0" else (min(16 * topk, m_tot) if route_mode == "pad16" else m_tot)
    _add(f"{'moe_prefill' if t_tok >= 16 else 'moe_gemv'}_{qname}_{f'T{t_tok}_' if t_tok > 1 else ''}E{n_exp}k{topk}_{mn}x{mk}"
         f"{'_down' if down_proj else ''}{f'_{route_mode}' if route_mode != 'uniform' else ''}{'_zrow' if zero_row else ''}{label_suffix}",
         n_act * per_e_words * w_dt.itemsize, 2 * eff_m * mn * mk, _setup, spec)

  def _add_dense(w_dt:DType, m:int, n:int, k:int) -> None:
    vc = 4 if k % 128 == 0 else 1
    kw: dict[str, int | float] = dict(tokens=m, out_features=n, in_blks=k // (32 * vc), val_chunk=vc, arch=target[0])
    spec = KernelSpec(f"amd_gemv_{w_dt.name}_f32", (m, n), (((n, k), w_dt), ((m, k), dtypes.float32)), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      w, x = ws.nonuniform((n, k), w_dt, scale=0.25, freq=0.019, phase=0.3), ws.nonuniform((m, k), dtypes.float32, scale=0.5, freq=0.023, phase=0.3)
      col_slices = _check_col_slices(n, CR)
      def _verify(out:Tensor) -> None:
        out_np = out.numpy()
        w_ref = np.concatenate([_eval_nonuniform_np(s * k, cnt * k, w_dt, 0.25, 0.019, 0.3).reshape(cnt, k) for s, cnt in col_slices], axis=0)
        x_np = _eval_nonuniform_np(0, m * k, dtypes.float32, 0.5, 0.023, 0.3).reshape(m, k)
        tol = 1.5e-2 if w_dt == dtypes.bfloat16 else 3e-3
        _assert_close(np.concatenate([out_np[:, s:s + cnt] for s, cnt in col_slices], axis=1), x_np @ w_ref.T, rtol=tol, atol=tol)
      return (w, x), _verify
    _add(f"dense_gemv_{w_dt.name}_{m}x{n}x{k}", n * k * w_dt.itemsize + m * (k + n) * 4, 2 * m * n * k, _setup, spec)

  def _verify_sdpa_heads(out_np:np.ndarray, b:int, fh:int, fhkv:int, fm:int, fn:int, fd:int, eff_vlen:int, causal:bool, q_start:int,
                         q_np_all:np.ndarray|None, kv_np_all:np.ndarray|None, q_params:tuple[float, float], kv_params:tuple[float, float],
                         tol:float, check_finite:bool) -> None:
    if check_finite and not np.all(np.isfinite(out_np)): raise AssertionError("non-finite output from NaN-poisoned KV tail")
    g, kv_plane = fh // fhkv, b * fhkv * fn * fd
    for bi, hi in dict.fromkeys([(0, 0), (0, g // 2), (0, g - 1), (b - 1, fh - 1)]):
      hkv = hi // g
      if q_np_all is not None and kv_np_all is not None:
        q_np = q_np_all[bi, hi].astype(np.float32)
        k_np, v_np = kv_np_all[0, bi, hkv, :eff_vlen].astype(np.float32), kv_np_all[1, bi, hkv, :eff_vlen].astype(np.float32)
      else:
        q_off, k_off = ((bi * fh + hi) * fm) * fd, ((bi * fhkv + hkv) * fn) * fd
        q_np = _eval_nonuniform_np(q_off, fm * fd, dtypes.float16, 0.2, *q_params).reshape(fm, fd)
        k_np = _eval_nonuniform_np(k_off, eff_vlen * fd, dtypes.float16, 0.2, *kv_params).reshape(eff_vlen, fd)
        v_np = _eval_nonuniform_np(kv_plane + k_off, eff_vlen * fd, dtypes.float16, 0.2, *kv_params).reshape(eff_vlen, fd)
      _verify_sdpa_np(out_np[bi, hi], q_np, k_np, v_np, causal=causal, q_start=q_start, rtol=tol, atol=tol)

  def _add_fa_pre(fh:int, fhkv:int, fm:int, fn:int, fd:int, *, b:int=1, valid_len:int|None=None,
                  q_start_from_end:int=1, valid_kv_offset:int=0, score_mode:str="", nan_tail:bool=False) -> None:
    vlen_arg = fn if valid_len is None else valid_len
    v_hi, q_spec = max(fn, vlen_arg, 1), (("q_len", 1, fm) if q_start_from_end == 0 else fm)
    kw: dict[str, int | float] = dict(B=b, H=fh, H_KV=fhkv, m_blks=fm // 32, d_blks=fd // 64, n_blks=fn // 32,
                                      valid_kv_offset=valid_kv_offset, q_start_from_end=q_start_from_end, window=0, ring=0, extent=0)
    spec = KernelSpec(f"{arch}_flash_attn", (b, fh, fm, fd),
                      (((b, fh, fm, fd), dtypes.float16), ((2, b, fhkv, fn, fd), dtypes.float16), ("valid_kv_len", 0, v_hi), q_spec),
                      tuple(sorted(kw.items())))
    eff_vlen = (vlen_arg + valid_kv_offset) if q_start_from_end == 1 else (vlen_arg + valid_kv_offset + fm)
    q_start = (eff_vlen - fm) if q_start_from_end == 1 else (vlen_arg + valid_kv_offset)
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      q_np_all: np.ndarray | None = None
      kv_np_all: np.ndarray | None = None
      if score_mode or (nan_tail and eff_vlen < fn):
        rng_s = np.random.default_rng(91 + fm + fd + len(score_mode))
        if score_mode:
          q_np_all = (0.25 + rng_s.uniform(-0.04, 0.04, size=(b, fh, fm, fd))).astype(np.float16)
          kv_np_all = rng_s.uniform(-0.15, 0.15, size=(2, b, fhkv, fn, fd)).astype(np.float16)
          sp_pos, sc = max(32, min(q_start - 16, (q_start // 64) * 32)), 1.0 / (0.25 * math.sqrt(fd) * math.log2(math.e))
          if score_mode == "spike":
            kv_np_all[0, :, :, sp_pos:sp_pos + 8, :] = np.float16(16.5 * sc)
            kv_np_all[1, :, :, :sp_pos, :] = rng_s.uniform(-80.0, 80.0, size=(b, fhkv, sp_pos, fd)).astype(np.float16)
            kv_np_all[1, :, :, sp_pos:, :] = rng_s.uniform(-0.05, 0.05, size=(b, fhkv, fn - sp_pos, fd)).astype(np.float16)
          elif score_mode == "lazy":
            kv_np_all[0, :, :, :sp_pos, :], kv_np_all[0, :, :, sp_pos:sp_pos + 8, :] = np.float16(0.0), np.float16(13.5 * sc)
          else:
            kv_np_all[0, :, :, :sp_pos, :], kv_np_all[0, :, :, sp_pos:sp_pos + 8, :] = np.float16(-18.0 * sc), np.float16(-3.0 * sc)
        else:
          q_np_all = rng_s.normal(0, 0.2, (b, fh, fm, fd)).astype(np.float16)
          kv_np_all = rng_s.normal(0, 0.2, (2, b, fhkv, fn, fd)).astype(np.float16)
        if nan_tail and eff_vlen < fn: kv_np_all[:, :, :, eff_vlen:, :] = np.nan
        q, kv = Tensor(q_np_all, device=dev).realize(), Tensor(kv_np_all, device=dev).realize()
      else:
        q = ws.nonuniform((b, fh, fm, fd), dtypes.float16, scale=0.2, freq=0.029, phase=0.3)
        kv = ws.nonuniform((2, b, fhkv, fn, fd), dtypes.float16, scale=0.2, freq=0.031, phase=0.7)
      v_arg = UOp.variable("valid_kv_len", 0, v_hi).bind(vlen_arg)
      q_arg = UOp.variable("q_len", 1, fm).bind(fm) if q_start_from_end == 0 else UOp.const(fm)
      return (q, kv, v_arg, q_arg), lambda out: _verify_sdpa_heads(
        out.numpy(), b, fh, fhkv, fm, fn, fd, eff_vlen, True, q_start, q_np_all, kv_np_all,
        (0.029, 0.3), (0.031, 0.7), 2e-2 if score_mode else 5e-3, nan_tail)
    _add(f"flash_attn_prefill_{f'B{b}_' if b > 1 else ''}H{fh}_KV{fhkv}_M{fm}_N{fn}{f'_V{eff_vlen}' if eff_vlen != fn else ''}_D{fd}"
         f"{'_qfe0' if q_start_from_end == 0 else ''}{f'_{score_mode}' if score_mode else ''}{'_nantail' if (nan_tail and eff_vlen < fn) else ''}",
         b * ((fh * fm * fd + 2 * fhkv * eff_vlen * fd) * 2 + fh * fm * fd * 4), 4 * b * fh * fm * eff_vlen * fd, _setup, spec)

  def _add_fa_dec(fh:int, fhkv:int, ctx:int, fd:int, *, b:int=1, valid_len:int|None=None, valid_kv_offset:int=0, nan_tail:bool=False) -> None:
    vlen_arg = (ctx - valid_kv_offset) if valid_len is None else valid_len
    eff_vlen, c_val = vlen_arg + valid_kv_offset, min(max(8, 64 // (b * fhkv)), 64, ceildiv(ctx, 64))
    v_hi = max(ctx, vlen_arg, 1)
    kw: dict[str, int | float] = dict(B=b, H_KV=fhkv, G=fh // fhkv, d_blks=fd // 64, n_blks=ctx // 64, C=c_val, valid_kv_offset=valid_kv_offset,
                                      arch=target[0], window=0, T=1, causal=1, ring=0)
    spec = KernelSpec("amd_flash_decode", (b, fh, 1, fd),
                      (((b, fh, 1, fd), dtypes.float16), ((2, b, fhkv, ctx, fd), dtypes.float16), ("valid_kv_len", 0, v_hi)),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      q_np_all: np.ndarray | None = None
      kv_np_all: np.ndarray | None = None
      if nan_tail and eff_vlen < ctx:
        rng_d = np.random.default_rng(131 + ctx + fd + eff_vlen)
        q_np_all, kv_np_all = rng_d.normal(0, 0.2, (b, fh, 1, fd)).astype(np.float16), rng_d.normal(0, 0.2, (2, b, fhkv, ctx, fd)).astype(np.float16)
        kv_np_all[:, :, :, eff_vlen:, :] = np.nan
        q, kv = Tensor(q_np_all, device=dev).realize(), Tensor(kv_np_all, device=dev).realize()
      else:
        q = ws.nonuniform((b, fh, 1, fd), dtypes.float16, scale=0.2, freq=0.037, phase=0.3)
        kv = ws.nonuniform((2, b, fhkv, ctx, fd), dtypes.float16, scale=0.2, freq=0.041, phase=1.1)
      return (q, kv, UOp.variable("valid_kv_len", 0, v_hi).bind(vlen_arg)), lambda out: _verify_sdpa_heads(
        out.numpy(), b, fh, fhkv, 1, ctx, fd, eff_vlen, False, 0, q_np_all, kv_np_all, (0.037, 0.3), (0.041, 1.1), 5e-3, nan_tail)
    _add(f"flash_attn_decode_{f'B{b}_' if b > 1 else ''}H{fh}_KV{fhkv}_N{ctx}{f'_V{eff_vlen}' if eff_vlen != ctx else ''}_D{fd}"
         f"{f'_off{valid_kv_offset}' if valid_kv_offset else ''}{'_nantail' if (nan_tail and eff_vlen < ctx) else ''}",
         b * (2 * fhkv * eff_vlen * fd * 2 + fh * fd * 6), 4 * b * fh * eff_vlen * fd, _setup, spec)

  def _add_fa_dec_rel(fh:int, fhkv:int, ctx:int, fd:int, vlen:int, window:int, ext:int, T:int=1) -> None:
    c = min(max(1, max(8, 64 // fhkv) // T), 64, ceildiv(window, 256) if window and T > 1 else ceildiv(ctx, 64))
    kw: dict[str, int | float] = dict(B=1, H_KV=fhkv, G=fh // fhkv, d_blks=fd // 64, n_blks=ctx // 64, arch=target[0],
                                      C=c, valid_kv_offset=1, window=window, extent=ext, T=T, ring=0)
    spec = KernelSpec("amd_flash_decode_rel", (1, fh, T, fd), (((1, fh, T, fd), dtypes.float16), ((2, 1, fhkv, ctx, fd), dtypes.float16),
                      ((1, fh, T, ext), dtypes.float32), ((1, fh, T), dtypes.float32), ("valid_kv_len", 0, ctx), T),
                      tuple(sorted(kw.items())))
    nkv = min(vlen, window) if window else vlen
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      rng_r = np.random.default_rng(137 + ctx + window + T)
      q_np, kv_np = rng_r.normal(0, 0.2, (1, fh, T, fd)).astype(np.float16), rng_r.normal(0, 0.2, (2, 1, fhkv, ctx, fd)).astype(np.float16)
      rel_np, sink_np = rng_r.normal(0, 1, (1, fh, T, ext)).astype(np.float32), rng_r.normal(0, 1, (1, fh, T)).astype(np.float32)
      args = tuple(Tensor(a, device=dev).realize() for a in (q_np, kv_np, rel_np, sink_np))
      return (*args, UOp.variable("valid_kv_len", 0, ctx).bind(vlen - 1), UOp.const(T)), lambda out: _assert_close(
        out.numpy(), _rel_attn_ref(q_np, kv_np, rel_np, sink_np, vlen - 1, window), 5e-3, 5e-3)
    _add(f"flash_attn_decode_rel_H{fh}_KV{fhkv}_N{ctx}_V{vlen}_D{fd}{f'_W{window}' if window else ''}{f'_T{T}' if T > 1 else ''}",
         2 * fhkv * nkv * fd * 2 + T * fh * (fd * 6 + ext * 4), 4 * T * fh * nkv * fd, _setup, spec)

  def _add_gd(gh:int, gt:int, gd_k:int, ak:int, *, b:int=1, gd_v:int|None=None, start_pos:int=1, wide_alpha:bool=False) -> None:
    gv = gd_k if gd_v is None else gd_v
    kw: dict[str, int | float] = dict(batch=b, heads=gh, tokens=gt, v_tiles=gv // 4, k_blks=gd_k // 32, alpha_k=ak, arch=target[0])
    spec = KernelSpec("amd_gated_delta", (b, gh, gt, gv),
                      (((b, gh, gt, gd_k), dtypes.float32), ((b, gh, gt, gd_k), dtypes.float32), ((b, gh, gt, gv), dtypes.float32),
                       ((b, gh, gt), dtypes.float32), ((b, gh, gt, ak), dtypes.float32), ((b, gh, gv, gd_k), dtypes.float32),
                       ("start_pos", 0, 1024), gt), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      q = ws.nonuniform((b, gh, gt, gd_k), dtypes.float32, scale=0.05, freq=0.043, phase=0.3)
      k = ws.nonuniform((b, gh, gt, gd_k), dtypes.float32, scale=0.05, freq=0.047, phase=0.5)
      v = ws.nonuniform((b, gh, gt, gv), dtypes.float32, scale=0.2, freq=0.053, phase=0.9)
      beta_np = (_eval_nonuniform_np(0, b * gh * gt, dtypes.float32, 0.05, 0.059, 0.3) + np.float32(0.1)).reshape(b, gh, gt)
      a_sc, a_off = (0.42, 0.57) if wide_alpha else (0.05, 0.9)
      alpha_np = (_eval_nonuniform_np(0, b * gh * gt * ak, dtypes.float32, a_sc, 0.061, 0.3) + np.float32(a_off)).reshape(b, gh, gt, ak)
      init_st = (np.full((b, gh, gv, gd_k), np.nan, dtype=np.float32) if start_pos == 0 else
                 _eval_nonuniform_np(0, b * gh * gv * gd_k, dtypes.float32, 0.1, 0.037, 0.2).reshape(b, gh, gv, gd_k))
      beta, alpha, state = Tensor(beta_np, device=dev).realize(), Tensor(alpha_np, device=dev).realize(), Tensor(init_st, device=dev).realize()
      def _verify(out:Tensor) -> None:
        out_np, st_np = out.numpy(), state.numpy()
        for bi, hi in dict.fromkeys([(0, 0), (b - 1, gh - 1)]):
          q_off, v_off = (bi * gh + hi) * gt * gd_k, (bi * gh + hi) * gt * gv
          q0 = _eval_nonuniform_np(q_off, gt * gd_k, dtypes.float32, 0.05, 0.043, 0.3).reshape(gt, gd_k)
          k0 = _eval_nonuniform_np(q_off, gt * gd_k, dtypes.float32, 0.05, 0.047, 0.5).reshape(gt, gd_k)
          v0 = _eval_nonuniform_np(v_off, gt * gv, dtypes.float32, 0.2, 0.053, 0.9).reshape(gt, gv)
          b0, a0 = beta_np[bi, hi], alpha_np[bi, hi]
          st = np.zeros((gv, gd_k), dtype=np.float32) if start_pos == 0 else init_st[bi, hi].copy()
          ref = np.empty((gt, gv), dtype=np.float32)
          for t in range(gt):
            st *= a0[t]
            st += np.outer((v0[t] - st @ k0[t]) * b0[t], k0[t])
            ref[t] = st @ q0[t]
          _assert_close(out_np[bi, hi], ref, rtol=3e-3, atol=5e-4)
          _assert_close(st_np[bi, hi], st, rtol=3e-3, atol=5e-4)
      return (q, k, v, beta, alpha, state, UOp.variable("start_pos", 0, 1024).bind(start_pos), UOp.const(gt)), _verify
    _add(f"gated_delta_{'kda_' if ak > 1 else ''}{f'B{b}_' if b > 1 else ''}H{gh}_T{gt}_{f'D{gd_k}' if gv == gd_k else f'K{gd_k}_V{gv}'}"
         f"{'_sp0' if start_pos == 0 else ''}{'_wa' if wide_alpha else ''}",
         b * gh * (2 * gv * gd_k + gt * (2 * gd_k + 2 * gv + ak + 1)) * 4, b * gh * gt * 6 * gv * gd_k, _setup, spec)

  def _add_hc(t_h:int, feats:int, iters:int, *, zero_flat:bool=False, large_mix:bool=False) -> None:
    kw: dict[str, int | float] = dict(tokens=t_h, features=feats, iters=iters, eps=1e-6, norm_eps=1e-6, arch=target[0])
    spec = KernelSpec("amd_hc_coeffs", (t_h, 24),
                      (((t_h, 24), dtypes.float32), ((t_h, feats), dtypes.float32), ((24,), dtypes.float32), ((3,), dtypes.float32)),
                      tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      m_sc = 12.0 if large_mix else 0.5
      mix = ws.nonuniform((t_h, 24), dtypes.float32, scale=m_sc, freq=0.067, phase=0.3)
      flat = (Tensor.zeros(t_h, feats, dtype=dtypes.float32, device=dev).contiguous().realize() if zero_flat else
              ws.nonuniform((t_h, feats), dtypes.float32, scale=0.5, freq=0.071, phase=0.3))
      base_np = _eval_nonuniform_np(0, 24, dtypes.float16, 0.2, 0.073, 0.3)
      scale_np = (_eval_nonuniform_np(0, 3, dtypes.float32, 0.2, 0.079, 0.3) + np.float32(1.0)).astype(np.float16).astype(np.float32)
      base, scale = Tensor(base_np, device=dev).realize(), Tensor(scale_np, device=dev).realize()
      def _verify(out:Tensor) -> None:
        m_np = _eval_nonuniform_np(0, t_h * 24, dtypes.float32, m_sc, 0.067, 0.3).reshape(t_h, 24)
        if zero_flat: rms = np.full((t_h, 1), 1.0 / math.sqrt(1e-6), dtype=np.float32)
        else:
          csq = np.concatenate([[0.0], np.cumsum(_nonuniform_lut(dtypes.float32, 0.5, 0.071, 0.3)[0].astype(np.float64) ** 2)])
          tot_sq, full, rem = float(csq[4093]), *divmod(feats, 4093)
          rms = np.array([[1.0 / math.sqrt((full * tot_sq + float(
            csq[s0 + rem] - csq[s0] if s0 + rem <= 4093 else (tot_sq - csq[s0]) + csq[s0 + rem - 4093])) / feats + 1e-6)]
            for s0 in ((ti * feats) % 4093 for ti in range(t_h))], dtype=np.float32)
        m_n = m_np * rms
        def sig(z:np.ndarray) -> np.ndarray: return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        pre, post = sig(m_n[:, :4] * scale_np[0] + base_np[:4]) + 1e-6, sig(m_n[:, 4:8] * scale_np[1] + base_np[4:8]) * 2.0
        c_raw = (m_n[:, 8:] * scale_np[2] + base_np[8:]).reshape(t_h, 4, 4)
        comb = np.exp(np.clip(c_raw - np.max(c_raw, axis=-1, keepdims=True), -60.0, 0.0))
        comb = comb / np.sum(comb, axis=-1, keepdims=True) + 1e-6
        for i in range(2 * iters - 1): comb = comb / (np.sum(comb, axis=(-1 if i % 2 else -2), keepdims=True) + 1e-6)
        _assert_close(out.numpy(), np.concatenate([pre, post, comb.reshape(t_h, 16)], axis=-1), rtol=3e-3, atol=3e-3)
      return (mix, flat, base, scale), _verify
    _add(f"hc_coeffs_{t_h}x{feats}{f'_it{iters}' if iters != 2 else ''}{'_zflat' if zero_flat else '_lmix' if large_mix else ''}",
         t_h * feats * 4, 0, _setup, spec)

  def _add_attn_res(tok:int, ns:int, nq:int, d:int, normed:int=1, round_w:int=1) -> None:
    kw: dict[str, int | float] = dict(tokens=tok, n_streams=ns, n_queries=nq, features=d, normed=normed, round_w=round_w, norm_eps=1e-6,
                                      arch=target[0])
    spec = KernelSpec("amd_attn_res_mix", (tok, nq, d), (((tok, ns, d), dtypes.float32), ((nq, d), dtypes.float32)), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      xs, w = ws.nonuniform((tok, ns, d), dtypes.float32, 0.5, 0.067), ws.nonuniform((nq, d), dtypes.float32, 0.3, 0.071)
      def _verify(out:Tensor) -> None:
        x_np = _eval_nonuniform_np(0, tok * ns * d, dtypes.float32, 0.5, 0.067).reshape(tok, ns, d)
        w_np = _eval_nonuniform_np(0, nq * d, dtypes.float16 if round_w else dtypes.float32, 0.3, 0.071).reshape(nq, d)
        xn = x_np / np.sqrt(np.mean(x_np * x_np, axis=-1, keepdims=True) + np.float32(1e-6))
        lg = np.einsum("tnd,qd->tqn", xn, w_np) * np.float32(d ** -0.5 if normed else 1.0)
        p = np.exp(lg - np.max(lg, axis=-1, keepdims=True))
        _assert_close(out.numpy(), np.einsum("tqn,tnd->tqd", p / np.sum(p, axis=-1, keepdims=True), xn if normed else x_np), 3e-3, 3e-3)
      return (xs, w), _verify
    _add(f"attn_res_mix_{tok}x{ns}x{nq}x{d}", (tok * ns * d + nq * d + tok * nq * d) * 4,
         tok * (ns * d * 2 + nq * ns * d * 4), _setup, spec)

  def _add_argmax(ba:int, vo:int) -> None:
    spec = KernelSpec("amd_argmax", (ba, 1), (((ba, vo), dtypes.float32),), (("batch", ba), ("vocab", vo)), dtypes.int32)
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      return (ws.nonuniform((ba, vo), dtypes.float32, 5.0, 0.061),), lambda out: np.testing.assert_array_equal(
        out.numpy(), _eval_nonuniform_np(0, ba * vo, dtypes.float32, 5.0, 0.061).reshape(ba, vo).argmax(-1, keepdims=True))
    _add(f"argmax_{ba}x{vo}", (ba * vo + ba) * 4, 0, _setup, spec)

  def _add_loop_ctrl(tok:int, d:int, r:int, hs:int=1, ho:int=0, ms:int=4, mo:int=3, round_w:int=1) -> None:
    kw: dict[str, int | float] = dict(tokens=tok, features=d, rank=r, h_stride=hs, h_off=ho, m_stride=ms, m_off=mo, round_w=round_w, arch=target[0])
    cfgs = (((tok, hs, d), 0.5, 0.053), ((tok, ms, d), 0.5, 0.059), ((r, 2*d), 0.05, 0.061), ((d, r), 0.1, 0.067), ((d, r), 0.1, 0.071))
    spec = KernelSpec("amd_loop_ctrl", (tok, d), tuple((s, dtypes.float32) for s, _, _ in cfgs), tuple(sorted(kw.items())))
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      def _verify(out:Tensor) -> None:
        h_n, m_n, wd_n, wf_n, wg_n = (_eval_nonuniform_np(0, prod(s), dtypes.float16 if j >= 2 and round_w else dtypes.float32, sc, fr).reshape(s)
                                      for j, (s, sc, fr) in enumerate(cfgs))
        h_n, m_n = h_n[:, ho, :], m_n[:, mo, :]
        z = np.concatenate([x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + np.float32(1e-6)) for x in (h_n, m_n)], axis=-1) @ wd_n.T
        _assert_close(out.numpy(), h_n * (1.0 - np.tanh(z @ wf_n.T)) + m_n * np.tanh(z @ wg_n.T), 3e-3, 3e-3)
      return tuple(ws.nonuniform(s, dtypes.float32, sc, fr) for s, sc, fr in cfgs), _verify
    _add(f"loop_ctrl_{tok}x{d}x{r}", (tok * 3 * d + r * 4 * d) * 4, tok * 8 * d * r, _setup, spec)

  def _add_indexer_topk(rows:int, n:int, k:int) -> None:
    spec = KernelSpec("amd_indexer_topk", (rows, k), (((rows, n), dtypes.float32), ("n_cols", 0, n)),
                      (("N", n), ("arch", target[0]), ("k", k), ("rows", rows)), dtypes.int32)
    def _setup() -> tuple[tuple[Tensor | UOp, ...], VerifyFn]:
      def _verify(out:Tensor) -> None:
        idx, x_np = out.numpy(), _eval_nonuniform_np(0, rows * n, dtypes.float32, 5.0, 0.061).reshape(rows, n)
        for r in dict.fromkeys((0, rows - 1)):
          np.testing.assert_array_equal(np.sort(idx[r]), np.sort(np.argsort(-x_np[r], kind="stable")[:k]))
      return (ws.nonuniform((rows, n), dtypes.float32, 5.0, 0.061), UOp.variable("n_cols", 0, n).bind(n)), _verify
    _add(f"indexer_topk_{rows}x{n}_k{k}", rows * (n + k) * 4, 0, _setup, spec)

  # ---- 1. Quant GEMV / Grouped / SDOT4 / GEMM ----
  for qn in _ALL_QUANTS: _add_qlinear(qn, 1, 4096, 4096, dtypes.float32)
  for qn, m, n, k in (
    ("Q4_K", 1, 1024, 256), ("IQ3_XXS", 1, 1024, 256), ("Q4_K", 1, 2048, 512), ("Q6_K", 1, 2048, 768),
    ("Q4_K", 1, 3072, 1024), ("IQ4_XS", 1, 1024, 4096), ("Q4_K", 1, 512, 4096), ("Q4_K", 1, 1, 1280), ("Q8_0", 1, 17, 1280),
    ("Q4_K", 1, 63, 2048), ("IQ3_XXS", 1, 127, 4096), ("Q4_K", 1, 1025, 3328), ("Q6_K", 1, 4099, 6400), ("Q8_0", 1, 128, 4096),
    ("Q8_0", 1, 256, 7168), ("Q4_K", 1, 1536, 7168), ("Q8_0", 1, 64, 32), ("NVFP4", 1, 64, 64), ("IQ4_NL", 1, 64, 64),
    ("MXFP4", 1, 64, 96), ("Q8_0", 1, 4864, 896), ("Q8_0", 1, 576, 288), ("IQ4_NL", 1, 2048, 576), ("MXFP4", 1, 2880, 2880),
    ("MXFP4", 1, 5760, 2880), ("MXFP4", 1, 1024, 1056), ("NVFP4", 1, 2048, 320), ("NVFP4", 1, 4096, 896),
    ("Q4_K", 1, 14336, 4096), ("MXFP4", 1, 14336, 4096), ("Q4_K", 1, 4096, 14336), ("IQ3_XXS", 1, 4096, 14336),
    ("Q6_K", 1, 18944, 3584), ("Q4_K", 1, 25600, 5120), ("Q4_K", 1, 8192, 28672), ("Q4_K", 1, 28672, 8192),
    ("Q2_K", 1, 7168, 18432), ("IQ1_S", 1, 4096, 14336), ("NVFP4", 1, 14336, 4096),
    ("IQ4_XS", 1, 4096, 2048), ("IQ4_XS", 1, 4098, 2048), ("IQ4_XS", 1, 4096, 6144), ("IQ4_XS", 1, 5120, 8192),
    ("IQ4_XS", 1, 5120, 17408), ("IQ4_XS", 1, 17408, 5120), ("Q6_K", 1, 128256, 4096), ("Q4_K", 1, 151936, 4096),
    ("Q8_0", 1, 128256, 2048), ("Q4_K", 1, 262144, 2560), ("Q4_K", 2, 4096, 4096), ("MXFP4", 3, 4096, 4096),
    ("IQ3_XXS", 2, 4096, 4096),
  ): _add_qlinear(qn, m, n, k, dtypes.float32)
  for qn in ("Q4_K", "IQ4_XS"): _add_qlinear(qn, 1, 4096, 4096, dtypes.float32, arch_override=0, label_suffix="_sym")
  _add_qlinear("Q4_K", 4, 4096, 4096, dtypes.float32, arch_override=0, label_suffix="_sym")
  for qn, m, n, k, grps in (
    ("Q8_0", 1, 128, 512, 8), ("Q4_K", 2, 128, 1024, 8), ("Q4_K", 3, 96, 1280, 3), ("Q4_K", 4, 128, 1024, 8),
    ("IQ3_XXS", 4, 128, 2048, 3), ("IQ4_XS", 5, 256, 2048, 3), ("MXFP4", 8, 128, 1024, 16),
  ): _add_qlinear(qn, m, n, k, dtypes.float32, group_rows=m, groups=grps)
  for qn in _ALL_QUANTS: _add_qlinear(qn, 4, 4096, 4096, dtypes.float32)
  for qn, m, n, k in (
    ("Q4_K", 5, 4096, 3328), ("IQ4_XS", 7, 4096, 4096), ("Q4_K", 8, 4096, 4096), ("MXFP4", 8, 4096, 4096), ("Q8_0", 11, 4096, 4096),
    ("Q4_K", 13, 2048, 1280), ("Q4_K", 15, 4096, 4096), ("Q4_K", 17, 4096, 4096), ("Q4_K", 24, 4096, 4096),
    ("IQ3_XXS", 4, 4096, 1024), ("IQ3_XXS", 8, 4096, 4096), ("Q4_K", 4, 1028, 2048),
    ("Q4_K", 4, 62, 2048), ("Q4_K", 4, 14336, 4096), ("IQ4_XS", 4, 5120, 17408), ("Q8_0", 4, 1024, 1056), ("MXFP4", 7, 2880, 2880),
    ("NVFP4", 5, 2048, 1088), ("IQ4_NL", 4, 2048, 1152),
  ): _add_qlinear(qn, m, n, k, dtypes.float32)
  _add_qlinear("Q4_K", 4, 4096, 4096, dtypes.float32, zero_row=True)
  for qn in _ALL_QUANTS: _add_qlinear(qn, 32, 4096, 4096, dtypes.float16); _add_qlinear(qn, 128, 4096, 4096, dtypes.float16)  # noqa: E702
  for qn in ("Q8_0", "Q4_K", "IQ4_XS", "IQ3_XXS", "MXFP4", "NVFP4"): _add_qlinear(qn, 16, 4096, 4096, dtypes.float16)
  for qn in ("Q8_0", "Q6_K", "Q4_K", "Q2_K", "IQ4_XS", "MXFP4"): _add_qlinear(qn, 1024, 4096, 4096, dtypes.float16)
  for qn in ("Q4_K", "IQ4_XS", "MXFP4", "IQ1_S", "NVFP4"): _add_qlinear(qn, 512, 4096, 4096, dtypes.float16)
  for qn in ("Q4_K", "MXFP4"): _add_qlinear(qn, 2048, 4096, 4096, dtypes.float16)
  for qn, m, n, k in (
    ("Q4_K", 48, 4096, 4096), ("Q4_K", 320, 4096, 4096), ("Q4_K", 1088, 4096, 4096), ("Q4_K", 64, 2048, 512), ("Q4_K", 128, 2064, 4096),
    ("Q4_K", 128, 4112, 4096), ("Q4_K", 128, 1024, 4096), ("Q8_0", 128, 1536, 7168),
    ("Q4_K", 128, 512, 4096), ("Q4_K", 32, 16, 256), ("IQ3_XXS", 32, 16, 256), ("Q4_K", 32, 48, 768),
    ("Q4_K", 32, 1024, 512), ("Q4_K", 32, 1024, 1536), ("Q4_K", 128, 14336, 4096), ("Q4_K", 128, 4096, 14336), ("IQ4_XS", 128, 5120, 17408),
    ("Q4_K", 256, 8192, 8192), ("MXFP4", 256, 14336, 4096), ("Q8_0", 256, 14336, 4096), ("Q4_K", 512, 14336, 4096),
    ("Q8_0", 16, 64, 32), ("NVFP4", 16, 64, 64), ("IQ4_NL", 16, 64, 64), ("MXFP4", 32, 64, 96),
    ("Q8_0", 128, 2048, 288), ("IQ4_NL", 128, 2048, 576), ("MXFP4", 128, 2880, 2880), ("MXFP4", 256, 5760, 2880),
    ("MXFP4", 64, 1024, 1056), ("NVFP4", 128, 2048, 320),
  ): _add_qlinear(qn, m, n, k, dtypes.float16)
  _add_qlinear("Q4_K", 128, 4096, 4096, dtypes.float16, zero_row=True)
  _add_qlinear("MXFP4", 1024, 4096, 4096, dtypes.float16, zero_row=True)

  # ---- 2. MoE Decode & Prefill ----
  for qn in _ALL_QUANTS: _add_moe(qn, 64, 8, 1024, 2048)
  for qn in _OTF_FP8_QUANTS: _add_moe(qn, 64, 8, 1024, 2048, t_tok=128)
  for qn in _NON_OTF_QUANTS: _add_moe(qn, 64, 8, 1024, 2048, t_tok=32)
  for qn, ne, tk, mn, mk, t_t, dn in (
    ("Q4_K", 1, 1, 1024, 2048, 1, False), ("Q4_K", 8, 2, 14336, 4096, 1, False), ("Q4_K", 8, 2, 4096, 14336, 1, True),
    ("Q4_K", 16, 1, 8192, 5120, 1, False), ("MXFP4", 32, 4, 2880, 2880, 1, False), ("MXFP4", 128, 4, 2880, 2880, 1, True),
    ("Q4_K", 64, 8, 2048, 4096, 1, False), ("IQ4_XS", 64, 8, 2048, 4096, 1, True), ("Q4_K", 128, 8, 768, 2048, 1, False),
    ("Q4_K", 128, 8, 1536, 2048, 1, False), ("Q4_K", 128, 8, 2048, 768, 1, True), ("IQ4_XS", 128, 8, 1536, 4096, 1, False),
    ("IQ4_XS", 128, 8, 4096, 1536, 1, True), ("Q4_K", 256, 8, 1024, 3584, 1, False), ("IQ3_XXS", 384, 8, 1024, 2048, 1, False),
    ("Q4_K", 512, 8, 512, 1024, 1, False), ("Q4_K", 6, 3, 77, 1280, 1, False), ("IQ4_XS", 64, 8, 2048, 512, 1, False),
    ("Q4_K", 64, 8, 1024, 2048, 2, False), ("Q4_K", 64, 8, 1024, 2048, 4, True),
    ("Q4_K", 64, 8, 1024, 2048, 16, False), ("Q4_K", 16, 3, 64, 256, 17, False), ("Q4_K", 24, 5, 704, 1280, 33, False),
    ("Q4_K", 64, 8, 1024, 2048, 512, False), ("Q4_K", 64, 8, 2048, 1024, 128, True), ("Q4_K", 128, 8, 768, 2048, 128, False),
    ("Q4_K", 256, 8, 1024, 2048, 64, False), ("IQ3_XXS", 384, 8, 1024, 2048, 64, False), ("Q4_K", 512, 8, 512, 1024, 32, False),
    ("Q8_0", 64, 8, 1024, 384, 64, False), ("MXFP4", 64, 8, 1024, 640, 64, False), ("MXFP4", 32, 4, 2880, 2880, 64, False),
    ("NVFP4", 64, 8, 1024, 1152, 64, False),
    ("IQ1_S", 384, 6, 1536, 5120, 64, False), ("IQ2_XXS", 384, 6, 1536, 5120, 64, False),
    ("Q4_K", 8, 2, 70, 512, 16, False), ("Q4_K", 8, 2, 77, 512, 16, False),
  ): _add_moe(qn, ne, tk, mn, mk, t_tok=t_t, down_proj=dn)
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, route_mode="skewed")
  _add_moe("IQ4_XS", 128, 8, 1024, 2048, t_tok=128, route_mode="skewed")
  _add_moe("Q4_K", 512, 8, 512, 1024, t_tok=64, route_mode="single_last")
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, route_mode="pad16")
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, route_mode="pad0")
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=4, route_mode="pad_oob")
  _add_moe("Q4_K", 64, 8, 1024, 2048, t_tok=128, zero_row=True)

  # ---- 3. Dense GEMV (f16, bf16, f32) ----
  for w_dt, m, n, k in (
    (dtypes.float16, 1, 4096, 4096), (dtypes.float16, 1, 14336, 4096), (dtypes.float16, 1, 4096, 14336), (dtypes.float16, 1, 3072, 8192),
    (dtypes.float16, 1, 1024, 4096), (dtypes.float16, 1, 1, 1024), (dtypes.float16, 1, 17, 160), (dtypes.float16, 1, 63, 2048),
    (dtypes.float16, 1, 1025, 2560), (dtypes.float16, 1, 128256, 4096), (dtypes.float16, 1, 4096, 896), (dtypes.float16, 1, 2048, 384),
    (dtypes.float16, 1, 1024, 96), (dtypes.float16, 2, 4096, 4096), (dtypes.float16, 4, 4096, 4096), (dtypes.float16, 8, 4096, 4096),
    (dtypes.float16, 4, 1032, 2048), (dtypes.float16, 4, 512, 4096), (dtypes.float16, 11, 4096, 4096),
    (dtypes.bfloat16, 1, 4096, 4096), (dtypes.bfloat16, 1, 14336, 4096), (dtypes.bfloat16, 1, 4096, 14336), (dtypes.bfloat16, 1, 63, 160),
    (dtypes.bfloat16, 1, 128, 4096), (dtypes.bfloat16, 4, 4096, 4096), (dtypes.bfloat16, 13, 2048, 2048), (dtypes.bfloat16, 1, 128256, 4096),
    (dtypes.float32, 1, 4096, 4096), (dtypes.float32, 1, 128, 4096), (dtypes.float32, 1, 63, 96), (dtypes.float32, 4, 4096, 4096),
    (dtypes.float32, 7, 2048, 2048),
  ): _add_dense(w_dt, m, n, k)

  # ---- 4. Flash Attention Prefill (all GQA 1..8, D=64..512, q_start=0, NaN KV tails, spike/lazy/neg softmax) ----
  if not cdna:
    for fh, fhkv, fm, fn, fd, b, vl, qfe in (
      (32, 8, 32, 128, 128, 1, 32, 1), (32, 8, 64, 128, 128, 1, 64, 1),
      (32, 8, 32, 2048, 128, 1, None, 1), (32, 8, 32, 512, 64, 1, None, 1), (32, 8, 32, 128, 128, 1, 33, 1),
      (32, 8, 32, 256, 128, 1, 100, 0), (32, 8, 32, 64, 128, 1, 33, 1),
      (32, 32, 256, 2048, 128, 1, None, 1), (16, 8, 256, 2048, 128, 1, None, 1), (24, 8, 256, 2048, 128, 1, None, 1),
      (32, 8, 256, 2048, 128, 1, None, 1), (40, 8, 256, 2048, 128, 1, None, 1), (24, 4, 256, 2048, 128, 1, None, 1),
      (28, 4, 256, 2048, 128, 1, None, 1), (64, 8, 256, 2048, 128, 1, None, 1),
      (32, 8, 64, 2048, 128, 1, None, 1), (24, 8, 96, 1024, 128, 1, 777, 1), (32, 8, 128, 2048, 128, 1, None, 1),
      (32, 8, 512, 2048, 128, 1, None, 1), (32, 8, 1024, 2048, 128, 1, None, 1),
      (32, 8, 512, 2048, 64, 1, None, 1), (64, 8, 512, 4096, 128, 1, None, 1),
      (32, 8, 256, 2048, 64, 1, None, 1), (16, 4, 256, 2048, 192, 1, None, 1), (24, 4, 256, 2048, 192, 1, None, 1),
      (16, 4, 256, 2048, 256, 1, None, 1), (24, 4, 256, 2048, 256, 1, None, 1),
      (16, 4, 32, 2048, 256, 1, None, 1), (16, 4, 256, 2048, 320, 1, None, 1), (8, 4, 256, 2048, 384, 1, None, 1),
      (32, 8, 256, 2048, 128, 1, 1500, 1), (32, 8, 256, 2048, 128, 1, 1024, 0), (16, 4, 96, 1024, 128, 1, 317, 0),
      (32, 8, 256, 2048, 128, 2, None, 1), (12, 4, 96, 512, 128, 3, 333, 1), (16, 4, 128, 1024, 128, 4, None, 1),
      (8, 1, 256, 2048, 128, 1, None, 1),
      (16, 4, 128, 1024, 448, 1, None, 1),
      (16, 4, 256, 2048, 512, 1, None, 1), (8, 2, 32, 1024, 512, 1, None, 1),
    ): _add_fa_pre(fh, fhkv, fm, fn, fd, b=b, valid_len=vl, q_start_from_end=qfe,
                   nan_tail=(vl is not None and (vl if qfe == 1 else vl + fm) < fn and fn <= 1024))
    for fh, fhkv, fm, fn, fd, sm in (
      (32, 8, 32, 512, 128, "spike"), (32, 8, 256, 512, 128, "spike"), (32, 8, 512, 1024, 128, "spike"),
      (24, 4, 256, 512, 256, "spike"), (32, 8, 256, 512, 128, "lazy"), (32, 8, 256, 512, 128, "neg"),
    ): _add_fa_pre(fh, fhkv, fm, fn, fd, score_mode=sm)

  # ---- 5. Flash Attention Decode (all GQA 1..8, D=64..512, ctx 64..32768, ragged NaN tails, offsets, B=1..16) ----
  for fh, fhkv, ctx, fd, b, vl, voff in (
    (32, 32, 2048, 128, 1, None, 0), (16, 8, 2048, 128, 1, None, 0), (24, 8, 2048, 128, 1, None, 0), (32, 8, 2048, 128, 1, None, 0),
    (40, 8, 2048, 128, 1, None, 0), (24, 4, 2048, 128, 1, None, 0), (28, 4, 2048, 128, 1, None, 0), (64, 8, 2048, 128, 1, None, 0),
    (32, 8, 2048, 64, 1, None, 0), (14, 2, 2048, 64, 1, None, 0), (16, 4, 2048, 192, 1, None, 0), (24, 4, 2048, 256, 1, None, 0),
    (16, 8, 2048, 256, 1, None, 0), (16, 2, 2048, 256, 1, None, 0), (16, 4, 2048, 320, 1, None, 0), (16, 4, 2048, 384, 1, None, 0),
    (16, 4, 2048, 448, 1, None, 0), (16, 4, 2048, 512, 1, None, 0), (16, 2, 2048, 512, 1, None, 0),
    (32, 8, 64, 128, 1, 1, 0), (32, 8, 64, 128, 1, 64, 0), (32, 8, 512, 128, 1, 1, 0), (8, 8, 2048, 64, 1, 65, 0),
    (32, 8, 128, 128, 1, 37, 0), (24, 4, 128, 128, 1, 63, 0), (24, 4, 128, 128, 1, 65, 0), (32, 8, 512, 128, 1, None, 0),
    (32, 8, 2048, 128, 1, 2034, 1), (16, 4, 1024, 64, 1, 517, 3), (32, 8, 4096, 128, 1, None, 0), (32, 8, 8192, 128, 1, None, 0),
    (32, 8, 8192, 128, 1, 8173, 0), (32, 8, 16384, 128, 1, None, 0), (32, 8, 32768, 128, 1, None, 0), (24, 4, 8192, 256, 1, None, 0),
    (15, 3, 1024, 128, 3, 777, 0), (32, 8, 2048, 128, 4, None, 0), (32, 8, 2048, 128, 8, None, 0), (16, 4, 1024, 128, 16, None, 0),
    (8, 1, 4096, 128, 1, None, 0),
  ): _add_fa_dec(fh, fhkv, ctx, fd, b=b, valid_len=vl, valid_kv_offset=voff, nan_tail=(vl is not None and (vl + voff) < ctx and ctx <= 2048))
  # relative attention decode & prefill (Inkling: sliding window layers and global layers with sink)
  for fh, fhkv, ctx, fd, vl, win, ext, T in (
    (24, 8, 16384, 128, 10000, 1024, 1024, 1), (24, 8, 16384, 128, 10000, 0, 1024, 1), (24, 8, 2048, 128, 1000, 1024, 1024, 1),
    (24, 8, 16384, 128, 10000, 1024, 1024, 32), (24, 8, 16384, 128, 10000, 0, 1024, 32)): _add_fa_dec_rel(fh, fhkv, ctx, fd, vl, win, ext, T)

  # ---- 6. Gated Delta Net & KDA (scalar + WMMA, sp=0 NaN state reset, partial super-chunks, wide alpha) ----
  for gh, gt, gk, gv, ak, b, sp in (
    (16, 1, 128, 128, 1, 1, 0), (32, 1, 128, 128, 1, 1, 1), (64, 1, 128, 128, 128, 1, 1),
    (32, 1, 64, 64, 1, 1, 1), (16, 1, 256, 256, 1, 1, 1), (32, 1, 128, 128, 1, 4, 1),
    (7, 3, 128, 128, 1, 1, 1), (32, 8, 128, 128, 128, 1, 0), (32, 8, 128, 128, 128, 1, 1),
    (16, 32, 32, 16, 1, 1, 1), (16, 32, 96, 48, 1, 1, 1), (16, 32, 128, 48, 1, 1, 1),
    (16, 16, 128, 128, 1, 1, 1), (7, 17, 128, 128, 1, 1, 1), (16, 33, 64, 128, 1, 3, 0),
    (32, 64, 128, 128, 1, 1, 0), (48, 128, 128, 128, 1, 1, 1), (32, 256, 128, 128, 1, 1, 1),
    (16, 512, 128, 128, 1, 1, 1), (16, 64, 64, 64, 1, 1, 1), (16, 64, 192, 192, 1, 1, 1), (16, 64, 256, 256, 1, 1, 1),
    (16, 64, 128, 256, 1, 1, 1), (16, 64, 128, 32, 1, 1, 1), (16, 64, 128, 128, 1, 4, 1),
    (16, 64, 64, 64, 64, 1, 1), (16, 19, 128, 128, 128, 1, 1), (16, 64, 128, 128, 128, 1, 1), (32, 128, 128, 128, 128, 1, 0),
    (16, 64, 192, 192, 192, 1, 1), (16, 64, 256, 256, 256, 1, 1),
  ): _add_gd(gh, gt, gk, ak, b=b, gd_v=gv, start_pos=sp)
  for gh, gt, gk, ak in ((16, 77, 64, 1), (16, 77, 128, 1), (16, 45, 128, 128), (16, 37, 256, 256)):
    _add_gd(gh, gt, gk, ak, wide_alpha=True)

  # ---- 7. Fused mHC Coefficients ----
  for t_h, feats, iters in (
    (1, 32, 1), (1, 4096, 2), (1, 16384, 2), (1, 28672, 20), (3, 96, 3), (4, 516, 5), (4, 4100, 3),
    (17, 1536, 4), (32, 4096, 2), (128, 16384, 5), (1024, 28672, 20),
  ): _add_hc(t_h, feats, iters)
  _add_hc(4, 516, 5, zero_flat=True)
  _add_hc(4, 4100, 5, large_mix=True)

  # ---- 8. Attention Residual Mix ----
  for cfg in ((1, 5, 4, 2304, 1, 1), (32, 8, 3, 2304, 1, 1), (32, 11, 1, 2304, 1, 0), (4, 6, 2, 4096, 0, 1)): _add_attn_res(*cfg)
  for ba, vo in ((1, 128256), (1, 201024), (1, 248320), (4, 201024)): _add_argmax(ba, vo)
  for lc in ((1, 2304, 64), (4, 2304, 64, 3, 1, 4, 1, 1), (32, 2304, 64, 3, 2, 4, 2, 1), (16, 512, 128, 1, 0, 4, 0, 0)): _add_loop_ctrl(*lc)
  for rows, n, k in ((1, 4096, 2048), (1, 16384, 2048), (64, 4096, 2048), (64, 16384, 2048)): _add_indexer_topk(rows, n, k)
  return entries

# ******** real tinygrad/llm/model.py end-to-end layers (dispatch, fusion, L2/L3 & barrier coverage) ********

def _build_e2e_entries(dev:str, ws:_BenchWorkspace) -> list[E2EEntry]:
  target, cdna = _arch_info(dev)
  arch = "cdna" if cdna else "rdna4" if target[0] == 12 else "rdna3"
  def _cfg(dim:int, hidden_dim:int, n_heads:int, n_kv_heads:int, *, num_experts:int=0, num_experts_per_tok:int=0,
           ssm:SSMConfig|None=None, hc:HCConfig|None=None) -> TransformerConfig:
    return TransformerConfig(dim=dim, hidden_dim=hidden_dim, n_heads=n_heads, n_kv_heads=n_kv_heads, head_dim=128,
                             norm_eps=1e-5, rope_theta=500000.0, rope_dim=128, v_head_dim=128, max_context=2048,
                             vocab_size=32000, num_blocks=1, num_experts=num_experts, num_experts_per_tok=num_experts_per_tok, ssm=ssm, hc=hc)
  def _np_t(arr:np.ndarray) -> Tensor: return Tensor(arr, device=dev).realize()
  def _freqs_np(dim:int, end:int, theta:float=500000.0) -> np.ndarray:
    f = np.outer(np.arange(end, dtype=np.float32), 1.0 / (theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim)))
    return np.concatenate([np.cos(f), np.sin(f)], axis=-1).astype(np.float32)
  freqs_t: Tensor | None = None
  def _e2e_q4k(n_bytes:int, seed:int) -> Tensor:
    # Realistic zero-mean Q4_K weights (mean ~0, std ~0.02) tiled on GPU and DMA-copied (zero extra compile).
    blks = np.random.default_rng(seed).integers(0, 256, size=(127, 144), dtype=np.uint8)
    blks[:, 0:2], blks[:, 2:4] = np.array([0.0002], dtype=np.float16).view(np.uint8), np.array([0.0015], dtype=np.float16).view(np.uint8)
    src = ws.tile_u8(n_bytes, blks.reshape(-1))
    dst = Tensor.empty(n_bytes, dtype=dtypes.uint8, device=dev).realize()
    _buf(dst).ensure_allocated().copy_from(_buf(src).ensure_allocated())
    return dst
  def _q_lin(lin:Any, seed:int=7) -> None:
    qtype, w_len, w_dt, _ = _packed_words(lin.out_features, lin.in_features, "Q4_K")
    lin.ggml_type, lin.packed, lin.shard_axis = qtype, _e2e_q4k(w_len * w_dt.itemsize, seed), None
    lin.weight = Tensor.empty(lin.out_features, lin.in_features, dtype=dtypes.float16, device=dev).realize()
  def _q_exp(ew:Any, seed:int=19) -> None:
    ne, out_f, in_f = int(ew.weight.shape[0]), int(ew.weight.shape[1]), ew.in_features
    qtype, per_e, w_dt, _ = _packed_words(out_f, in_f, "Q4_K")
    ew.ggml_type, ew.packed = qtype, _e2e_q4k(ne * per_e * w_dt.itemsize, seed)
    ew.weight = Tensor.empty(ne, out_f, in_f, dtype=dtypes.float16, device=dev).realize()
  def _init_blk(blk:Any, is_ssm:bool=False) -> None:
    nonlocal freqs_t
    for nm in ("attn_norm", "ffn_norm", "ssm_norm"):
      if hasattr(blk, nm): getattr(blk, nm).weight = _np_t(np.ones(tuple(int(d) for d in getattr(blk, nm).weight.shape), dtype=np.float32))
    if is_ssm:
      blk.conv_state = _np_t(np.zeros((1, blk.ssm_conv_kernel - 1, blk.conv_channels), dtype=np.float32))
      blk.recurrent_state = _np_t(np.zeros((1, blk.num_v_heads, blk.head_v_dim, blk.head_k_dim), dtype=np.float32))
    else:
      blk.cache_kv = _np_t(np.zeros((2, 1, blk.config.n_kv_heads, blk.config.max_context, blk.config.head_dim), dtype=np.float16))
      if freqs_t is None: freqs_t = _np_t(_freqs_np(128, 2048 + 128))
      blk.freqs_cis = freqs_t

  blks: dict[str, Any] = {}
  def _e2e_dense(toks:int) -> tuple[Tensor, dict[str, int], int]:
    if (blk := blks.get("dense")) is None:
      blk = blks["dense"] = TransformerBlock(_cfg(4096, 14336, 32, 8))
      for i, nm in enumerate(("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")): _q_lin(getattr(blk, nm), seed=7 + i)
      _init_blk(blk)
    x = ws.nonuniform((1, toks, 4096), dtypes.float32, scale=0.5)
    sp = UOp.variable("start_pos", 1, blk.config.max_context - toks).bind(1024) if toks < 32 else 0
    if toks == 1: req, max_k = {"linear_quant": 7, "flash_decode_partial": 1, "flash_decode_combine": 1}, 23
    elif toks == 4: req, max_k = ({"amd_quant_q8_1": 7, "sdot4_quant": 7} if not cdna else {"linear_quant": 7}), 34
    else:
      req = {"linear_quant": 7, **({"linear_quant_fp8_wmma": 5} if arch == "rdna4" else {}), **({f"{arch}_flash_attn": 1} if not cdna else {})}
      max_k = 34
    return blk(x, (sp,))[0], req, max_k

  def _e2e_moe(sym_t:bool) -> tuple[Tensor, dict[str, int], int]:
    if (blk := blks.get("moe")) is None:
      blk = blks["moe"] = TransformerBlock(_cfg(2048, 1024, 16, 4, num_experts=64, num_experts_per_tok=8))
      for i, nm in enumerate(("attn_q", "attn_k", "attn_v", "attn_output")): _q_lin(getattr(blk, nm), seed=13 + i)
      blk.ffn_gate_inp.weight = _np_t(_eval_nonuniform_np(0, 64 * 2048, dtypes.float32, 0.2, 0.017, 0.3).reshape(64, 2048))
      for i, nm in enumerate(("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")): _q_exp(getattr(blk, nm), seed=19 + i)
      _init_blk(blk)
    if sym_t:
      t_v, sp = UOp.variable("T", 1, 128).bind(16), UOp.variable("start_pos", 0, blk.config.max_context - 128).bind(64)
      x = ws.nonuniform((1, 128, 2048), dtypes.float32, scale=0.5)[:, :t_v, :]
      req = {"linear_quant": 7, **({"amd_moe_route": 3} if arch in ("rdna4", "cdna") else {}), **({f"{arch}_flash_attn": 1} if not cdna else {})}
      return blk(x, (sp,))[0], req, 45
    x, sp = ws.nonuniform((1, 1, 2048), dtypes.float32, scale=0.5), UOp.variable("start_pos", 1, blk.config.max_context - 1).bind(1024)
    return blk(x, (sp,))[0], {"linear_quant": 7, "linear_f16_gemv": 1, "flash_decode_partial": 1}, 32

  def _e2e_gdn(toks:int=1) -> tuple[Tensor, dict[str, int], int]:
    if (blk := blks.get("gdn")) is None:
      ssm = SSMConfig(conv_kernel=4, state_size=128, group_count=16, time_step_rank=32, inner_size=4096)
      blk = blks["gdn"] = GatedDeltaNetBlock(_cfg(2048, 6144, 16, 4, ssm=ssm), ssm)
      for i, nm in enumerate(("attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out", "ffn_gate", "ffn_up", "ffn_down")):
        if hasattr(blk, nm): _q_lin(getattr(blk, nm), seed=29 + i)
      blk.ssm_conv1d["weight"] = _np_t(np.ones(tuple(int(d) for d in blk.ssm_conv1d["weight"].shape), dtype=np.float32))
      blk.ssm_dt["bias"] = _np_t(np.zeros(tuple(int(d) for d in blk.ssm_dt["bias"].shape), dtype=np.float32))
      blk.ssm_a = _np_t(np.full(tuple(int(d) for d in blk.ssm_a.shape), -0.5, dtype=np.float32))
      _init_blk(blk, is_ssm=True)
    x = ws.nonuniform((1, toks, 2048), dtypes.float32, scale=0.5)
    sp = UOp.variable("start_pos", 0, blk.config.max_context - toks).bind(1024 if toks == 1 else 0)
    req = {"linear_quant": 7, ("gated_delta_scalar" if toks == 1 else "gated_delta_wmma"): 1}
    return blk(x, (sp,))[0], req, (34 if toks == 1 else 46)

  def _e2e_hc() -> tuple[Tensor, dict[str, int], int]:
    # Reuses Llama-3-8B (dim=4096, hidden=14336, H=32, KV=8) + hc_coeffs_1x16384 already compiled in unit ops!
    blk = TransformerBlock(_cfg(4096, 14336, 32, 8, hc=HCConfig(count=4, sinkhorn_iters=2, eps=1e-6)))
    if (d_blk := blks.get("dense")) is not None:
      for nm in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        setattr(blk, nm, getattr(d_blk, nm))
    else:
      for i, nm in enumerate(("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")): _q_lin(getattr(blk, nm), seed=41 + i)
    for hcn in ("hc_attn", "hc_ffn"):
      hc = getattr(blk, hcn)
      sh = tuple(int(d) for d in hc.fn.weight.shape)
      hc.fn.weight = _np_t(_eval_nonuniform_np(0, prod(sh), dtypes.float32, 0.1, 0.019, 0.3).reshape(sh))
      hc.base["weight"] = _np_t(np.zeros(tuple(int(d) for d in hc.base["weight"].shape), dtype=np.float32))
      hc.scale["weight"] = _np_t(np.ones(tuple(int(d) for d in hc.scale["weight"].shape), dtype=np.float32))
    _init_blk(blk)
    x, sp = ws.nonuniform((1, 1, 4, 4096), dtypes.float32, scale=0.5), UOp.variable("start_pos", 1, blk.config.max_context - 1).bind(512)
    return blk(x, (sp,))[0], {"hc_coeffs": 2, "linear_quant": 7, "flash_decode_partial": 1}, 32

  # Approximate weight+KV bytes and matmul FLOPs per full layer
  q4_b = 144 / 256
  return [
    ("llm_e2e_dense_decode_T1", int((4096 * (4096 + 1024 + 1024 + 4096) + 3 * 4096 * 14336) * q4_b + 2 * 8 * 1024 * 128 * 2),
     2 * (4096 * 10240 + 3 * 4096 * 14336), lambda: _e2e_dense(1)),
    ("llm_e2e_dense_batch_T4", int((4096 * 10240 + 3 * 4096 * 14336) * q4_b + 2 * 8 * 1024 * 128 * 2),
     2 * 4 * (4096 * 10240 + 3 * 4096 * 14336), lambda: _e2e_dense(4)),
    ("llm_e2e_dense_prefill_T128", int((4096 * 10240 + 3 * 4096 * 14336) * q4_b),
     2 * 128 * (4096 * 10240 + 3 * 4096 * 14336) + 4 * 32 * 128 * 128 * 128, lambda: _e2e_dense(128)),
    ("llm_e2e_moe_decode_T1", int((2048 * 5120 + 3 * 8 * 1024 * 2048) * q4_b + 2 * 4 * 1024 * 128 * 2),
     2 * (2048 * 5120 + 3 * 8 * 1024 * 2048), lambda: _e2e_moe(False)),
    ("llm_e2e_moe_prefill_symT16", int((2048 * 5120 + 3 * 64 * 1024 * 2048) * q4_b),
     2 * 16 * (2048 * 5120 + 3 * 8 * 1024 * 2048), lambda: _e2e_moe(True)),
    ("llm_e2e_gated_delta_decode_T1", int((2048 * (8192 + 4096 + 32 + 32 + 4096) + 3 * 2048 * 6144) * q4_b + 32 * 128 * 128 * 8),
     2 * (2048 * 16448 + 3 * 2048 * 6144), lambda: _e2e_gdn(1)),
    ("llm_e2e_gated_delta_prefill_T64", int((2048 * (8192 + 4096 + 32 + 32 + 4096) + 3 * 2048 * 6144) * q4_b + 32 * 128 * 128 * 8),
     2 * 64 * (2048 * 16448 + 3 * 2048 * 6144) + 32 * 64 * 6 * 128 * 128, lambda: _e2e_gdn(64)),
    ("llm_e2e_hc_decode_T1", int((4096 * 10240 + 3 * 4096 * 14336) * q4_b + 2 * 8 * 512 * 128 * 2),
     2 * (4096 * 10240 + 3 * 4096 * 14336), _e2e_hc),
  ]

def _run_e2e_entries(e2e_entries:list[E2EEntry], dev:str, jobs:int, warmup:int, iters:int,
                     flush_fn:Callable[[], None], verify:bool) -> tuple[list[tuple[str, int, int, float, float]], int, float]:
  if not e2e_entries: return [], 0, 0.0
  t0 = time.perf_counter()
  built = [(name, io_b, flops, out, *out.linear_with_externs(), req, max_k) for name, io_b, flops, fn in e2e_entries for out, req, max_k in (fn(),)]
  n_comp, _ = _compile_linears([b[4] for b in built], dev, jobs)
  t_compile, out_rows = time.perf_counter() - t0, []
  for name, io_b, flops, out, linear, externs, req, max_k in built:
    linked = link_linear(schedule_cache[_compile_cache_key(linear)], list(externs))
    ectx = ExecContext({f"e{i}": int(x.arg.val) for i, x in enumerate(externs) if x.is_bound_var}, externs, update_stats=False, wait=True, cache=True)
    knames = [kn for raw in linked.src if raw.without_after.arg.hcq is not None for _, kn, *_ in raw.without_after.arg.hcq.kernels]
    for pat, min_cnt in req.items():
      if (got_cnt := sum(1 for kn in knames if pat in kn)) < min_cnt:
        raise AssertionError(f"{name}: expected >= {min_cnt} '{pat}' slopkernels, got {got_cnt} (kernels={knames})")
    if len(knames) > max_k: raise AssertionError(f"{name}: fusion regression — {len(knames)} kernels > max {max_k} (kernels={knames})")
    Device[dev].synchronize()
    _exec_span_s(linked, ectx)
    if verify:
      out_n, ob = prod(int(d.arg.val) if isinstance(d, UOp) and d.is_bound_var else int(d) for d in out.shape), out.uop.base.buffer
      assert isinstance(ob, Buffer)
      out_np = np.frombuffer(ob.as_memoryview(), dtype=np.float32)[:out_n]
      if not np.all(np.isfinite(out_np)) or float(np.max(np.abs(out_np))) == 0.0:
        raise AssertionError(f"{name}: non-finite or all-zero E2E output")
    for _ in range(max(0, warmup - 1)): _exec_span_s(linked, ectx)
    times_us: list[float] = []
    for _ in range(iters):
      flush_fn()
      times_us.append(_exec_span_s(linked, ectx) * 1e6)
    out_rows.append((name, io_b, flops, statistics.median(times_us), min(times_us)))
  return out_rows, n_comp, t_compile

# ******** summary speed report ********

_CATS: tuple[str, ...] = ("llm_e2e", "quant_gemv_decode", "quant_gemv_batch", "quant_gemm_prefill", "moe_decode", "moe_prefill",
                          "dense_gemv", "flash_attn_prefill", "flash_attn_decode", "gated_delta", "hc_coeffs", "attn_res_mix", "argmax", "loop_ctrl",
                          "indexer_topk")

_CORE_LLM_OPS: frozenset[str] = frozenset((
  "quant_gemv_Q4_K_1x4096x4096", "quant_gemv_Q4_K_1x14336x4096", "quant_gemv_Q4_K_1x4096x14336",
  "quant_gemv_Q4_K_1x8192x28672", "quant_gemv_Q4_K_1x28672x8192", "quant_gemv_Q4_K_1x151936x4096",
  "quant_gemv_Q6_K_1x4096x4096", "quant_gemv_Q6_K_1x128256x4096", "quant_gemv_Q8_0_1x4096x4096",
  "quant_gemv_IQ4_XS_1x4096x4096", "quant_gemv_IQ4_XS_1x5120x17408", "quant_gemv_MXFP4_1x4096x4096",
  "quant_gemv_MXFP4_1x14336x4096", "quant_gemv_Q4_K_4x4096x4096", "quant_gemv_Q4_K_8x4096x4096",
  "quant_gemv_Q4_K_17x4096x4096", "quant_gemv_Q4_K_24x4096x4096",
  "quant_gemm_Q4_K_128x4096x4096", "quant_gemm_Q4_K_128x14336x4096", "quant_gemm_Q4_K_512x4096x4096",
  "quant_gemm_Q4_K_1024x4096x4096", "quant_gemm_Q6_K_128x4096x4096", "quant_gemm_Q8_0_128x4096x4096",
  "quant_gemm_IQ4_XS_128x4096x4096", "quant_gemm_MXFP4_128x4096x4096", "quant_gemm_MXFP4_512x4096x4096",
  "moe_gemv_Q4_K_E64k8_1024x2048", "moe_gemv_Q4_K_E128k8_768x2048", "moe_gemv_Q4_K_E256k8_1024x3584",
  "moe_gemv_IQ4_XS_E128k8_1536x4096", "moe_gemv_MXFP4_E32k4_2880x2880",
  "moe_prefill_Q4_K_T128_E64k8_1024x2048", "moe_prefill_Q4_K_T128_E64k8_1024x2048_pad16",
  "moe_prefill_Q4_K_T128_E128k8_768x2048", "moe_prefill_MXFP4_T64_E32k4_2880x2880",
  "dense_gemv_f16_1x4096x4096", "dense_gemv_f16_1x14336x4096", "dense_gemv_bf16_1x4096x4096",
  "flash_attn_prefill_H32_KV8_M256_N2048_D128", "flash_attn_prefill_H32_KV8_M512_N2048_D128",
  "flash_attn_prefill_H32_KV8_M1024_N2048_D128", "flash_attn_prefill_H24_KV4_M256_N2048_D256",
  "flash_attn_decode_H32_KV8_N2048_D128", "flash_attn_decode_H32_KV8_N8192_D128",
  "flash_attn_decode_H32_KV8_N32768_D128", "flash_attn_decode_H24_KV4_N8192_D256",
  "gated_delta_H32_T1_D128", "gated_delta_H48_T128_D128", "gated_delta_kda_H32_T128_D128_sp0",
  "hc_coeffs_1x16384", "hc_coeffs_128x16384_it5", "attn_res_mix_1x5x4x2304", "attn_res_mix_32x8x3x2304",
  "argmax_1x201024", "argmax_1x248320", "loop_ctrl_1x2304x64", "loop_ctrl_32x2304x64", "indexer_topk_1x16384_k2048", "indexer_topk_64x4096_k2048",
))

def _is_core_llm(name:str) -> bool: return name.startswith("llm_e2e_") or name in _CORE_LLM_OPS

def _op_category(name:str) -> str:
  if name.startswith("quant_gemv_"):
    return "quant_gemv_batch" if ((m := re.search(r"_(\d+)x\d+x\d+", name)) and int(m.group(1)) >= 4) else "quant_gemv_decode"
  for pfx, cat in (("llm_e2e_", "llm_e2e"), ("quant_gquant_", "quant_gemv_decode"), ("quant_gemm_", "quant_gemm_prefill"),
                   ("moe_gemv_", "moe_decode"), ("moe_prefill_", "moe_prefill"), ("dense_gemv_", "dense_gemv"),
                   ("flash_attn_prefill_", "flash_attn_prefill"), ("flash_attn_decode_", "flash_attn_decode"),
                   ("gated_delta_", "gated_delta"), ("hc_coeffs_", "hc_coeffs"), ("attn_res_mix_", "attn_res_mix"), ("argmax_", "argmax"),
                   ("loop_ctrl_", "loop_ctrl"), ("indexer_topk_", "indexer_topk")):
    if name.startswith(pfx): return cat
  return "other"

def _geomean(xs:list[float]) -> float:
  return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0

def _print_summary(results:list[BenchResult], peak_bw:float, peak_tf:float, baseline:dict[str, float]|None=None,
                   base_meta:dict[str, Any]|None=None, cur_meta:dict[str, Any]|None=None,
                   gpu_name:str="", elapsed_s:float=0.0, compile_s:float=0.0) -> None:
  if not results: return
  by_cat: dict[str, list[BenchResult]] = {}
  for r in results: by_cat.setdefault(_op_category(r.name), []).append(r)
  cats = [c for c in _CATS if c in by_cat] + [c for c in by_cat if c not in _CATS]
  has_cmp = baseline is not None and any(r.name in baseline for r in results)
  width = 107 if has_cmp else 97
  print(f"\n{'Category':<24} {'Ops':>4} {'Geomean (us)':>13}{' Speedup' if has_cmp else ''} {'Total (ms)':>11} "
        f"{'Mean GB/s':>10} {'Mean %BW':>9} {'Mean TF':>9} {'Mean %TF':>9}\n{'-' * width}", flush=True)
  md_rows: list[str] = []
  def _row(label:str, rs:list[BenchResult]) -> str:
    gm_us, tot_ms = _geomean([r.median_us for r in rs if r.median_us > 0]), sum(r.median_us for r in rs) / 1000.0
    bw_rs, tf_rs = [r for r in rs if r.gb_s > 0], [r for r in rs if r.tflops > 0]
    m_bw, m_bwp = (statistics.mean(r.gb_s for r in bw_rs), statistics.mean(r.bw_pct for r in bw_rs)) if bw_rs else (0.0, 0.0)
    m_tf, m_tfp = (statistics.mean(r.tflops for r in tf_rs), statistics.mean(r.tflops_pct for r in tf_rs)) if tf_rs else (0.0, 0.0)
    cmp_cell, md_cmp = "", ""
    if has_cmp and baseline is not None:
      ratios = [baseline[r.name] / r.median_us for r in rs if r.name in baseline and r.median_us > 0 and baseline[r.name] > 0]
      if ratios:
        pct = (_geomean(ratios) - 1.0) * 100.0
        cmp_cell = " " + colored(f"{pct:+8.1f}%", "green" if pct >= 2.0 else "red" if pct <= -2.0 else "white")
        md_cmp = f" {pct:+.1f}% |"
      else: cmp_cell, md_cmp = f" {'-':>9}", " - |"
    bwp_s, tfp_s = (f"{m_bwp:>8.1f}%" if bw_rs and peak_bw > 0 else f"{'-':>9}"), (f"{m_tfp:>8.1f}%" if tf_rs and peak_tf > 0 else f"{'-':>9}")
    md_rows.append(f"| `{label}` | {len(rs)} | {gm_us:.1f} |{md_cmp} {tot_ms:.2f} | {m_bw:.1f} | {bwp_s.strip()} | {m_tf:.2f} | {tfp_s.strip()} |")
    return f"{label:<24} {len(rs):>4} {gm_us:>13.1f}{cmp_cell} {tot_ms:>11.2f} {m_bw:>10.1f} {bwp_s} {m_tf:>9.2f} {tfp_s}"
  for cat in cats: print(_row(cat, by_cat[cat]), flush=True)
  print("-" * width, flush=True)
  if core_rs := [r for r in results if _is_core_llm(r.name)]: print(_row("CORE_LLM", core_rs), flush=True)
  print(_row("OVERALL", results), flush=True)
  if has_cmp and baseline is not None:
    diffs = sorted(((baseline[r.name] / r.median_us, r.name, baseline[r.name], r.median_us)
                    for r in results if r.name in baseline and r.median_us > 0 and baseline[r.name] > 0), reverse=True)
    n_reg5 = sum(1 for sp, *_ in diffs if sp <= 0.95)
    n_imp5 = sum(1 for sp, *_ in diffs if sp >= 1.05)
    if base_meta and cur_meta:
      b_sp, c_sp = int(base_meta.get("n_spills", 0)), int(cur_meta.get("n_spills", 0))
      sp_col = "red" if c_sp > b_sp else "green" if c_sp < b_sp else "white"
      print(f"\nCompare meta: compile {base_meta.get('compile_s', 0):.1f}s -> {cur_meta.get('compile_s', 0):.1f}s | "
            f"kernels {base_meta.get('n_compiled', 0)} -> {cur_meta.get('n_compiled', 0)} | "
            f"spills {colored(f'{b_sp} -> {c_sp}', sp_col)} | "
            f"ops >5% faster: {n_imp5}, >5% slower: {colored(str(n_reg5), 'red' if n_reg5 else 'green')}", flush=True)
    elif n_reg5 or n_imp5:
      print(f"\nCompare counts: ops >5% faster: {n_imp5}, >5% slower: {colored(str(n_reg5), 'red' if n_reg5 else 'green')}", flush=True)
    for title, subset, col in (("Top speedups:", [d for d in diffs[:5] if d[0] >= 1.02], "green"),
                               ("Top regressions:", [d for d in reversed(diffs[-5:]) if d[0] <= 0.98], "red")):
      if subset:
        print(f"\n{title}", flush=True)
        for sp, nm, b_us, c_us in subset:
          print(f"  {colored(f'{(sp - 1) * 100:+6.1f}%', col)}  {nm:<54} {b_us:>8.1f} -> {c_us:>8.1f} us", flush=True)
  if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
    sp_txt = f", spills {cur_meta['n_spills']}" if cur_meta else ""
    md = [f"### slopkernels benchmark ({gpu_name}, {len(results)} ops in {elapsed_s:.1f}s, compile {compile_s:.1f}s{sp_txt})",
          f"| Category | Ops | Geomean (us) |{' Speedup |' if has_cmp else ''} Total (ms) | Mean GB/s | Mean %BW | Mean TF | Mean %TF |",
          f"| --- | ---: | ---: |{' ---: |' if has_cmp else ''} ---: | ---: | ---: | ---: | ---: |", *md_rows, ""]
    with open(summary_path, "a", encoding="utf-8") as f: f.write("\n".join(md))

def main() -> None:
  ap = argparse.ArgumentParser(description="Exhaustive adversarial LLM slopkernels benchmark & verification suite on AMD GPUs")
  ap.add_argument("--warmup", type=int, default=2)
  ap.add_argument("--iters", type=int, default=5)
  ap.add_argument("--filter", type=str, default="", help="Regex filter on op names")
  ap.add_argument("--jobs", type=int, default=0, help="Parallel compile workers (0=auto from PARALLEL)")
  ap.add_argument("--device", type=str, default="", help="Target device override (e.g. AMD:0, AMD:1)")
  ap.add_argument("--no-verify", action="store_true")
  ap.add_argument("--flush-mb", type=int, default=256)
  ap.add_argument("--json", type=str, default="", help="Save per-op results to JSON")
  ap.add_argument("--compare", type=str, default="", help="Compare against a baseline JSON file from --json")
  ap.add_argument("-q", "--quiet", action="store_true", help="Print only the summary speed report")
  args = ap.parse_args()

  baseline: dict[str, float] | None = None
  base_meta: dict[str, Any] | None = None
  if args.compare:
    with open(args.compare, encoding="utf-8") as f: raw_b = json.load(f)
    if isinstance(raw_b, dict): base_meta = raw_b.get("meta")
    baseline = {r["name"]: float(r["median_us"]) for r in (raw_b["results"] if isinstance(raw_b, dict) else raw_b)}

  dev, t_start = Device.canonicalize(args.device or Device.DEFAULT), time.perf_counter()
  gpu_name, cus, peak_bw, peak_tf = _peak_specs(dev)
  ws, pat = _BenchWorkspace(dev), (re.compile(args.filter) if args.filter else None)
  entries = [e for e in _build_benchmark_entries(dev, ws) if pat is None or pat.search(e[0])]
  e2e_entries = [e for e in _build_e2e_entries(dev, ws) if pat is None or pat.search(e[0])]
  jobs = args.jobs if args.jobs > 0 else (PARALLEL.value if PARALLEL.value > 0 else 1)
  n_compiled, t_compile = _precompile_specs([e[4] for e in entries], dev, jobs=jobs)
  flush_fn = _make_cache_flusher(args.flush_mb, dev)
  peak_str = f"{gpu_name} ({cus} CU, {peak_bw:.0f} GB/s, {peak_tf:.1f} TF)" if peak_bw > 0 else f"target={getattr(Device[dev], 'target', None)}"
  print(f"slopkernels LLM benchmark | DEV={dev} | {peak_str} | ops={len(entries) + len(e2e_entries)} jobs={jobs} "
        f"warmup={args.warmup} iters={args.iters} flush={args.flush_mb}MB verify={not args.no_verify}", flush=True)
  if not args.quiet:
    print(f"{'Op':<56} {'Median (us)':>12} {'Min (us)':>10} {'GB/s':>9} {'%BW':>7} {'TFLOPS':>9} {'%TF':>7}\n{'-' * 116}", flush=True)
  results: list[BenchResult] = []
  def _record(name:str, io_bytes:int, flops:int, med_us:float, min_us:float) -> None:
    gb_s = (io_bytes / 1e9) / (med_us / 1e6) if io_bytes > 0 and med_us > 0 else 0.0
    tflops = (flops / 1e12) / (med_us / 1e6) if flops > 0 and med_us > 0 else 0.0
    bw_pct, tf_pct = (100.0 * gb_s / peak_bw if peak_bw > 0 else 0.0), (100.0 * tflops / peak_tf if peak_tf > 0 else 0.0)
    results.append(r := BenchResult(name, med_us, min_us, gb_s, bw_pct, tflops, tf_pct))
    if not args.quiet:
      bw_s = f"{r.gb_s:>9.1f} {bw_pct:>6.1f}%" if peak_bw > 0 else f"{r.gb_s:>9.1f} {'-':>7}"
      tf_s = f"{r.tflops:>9.2f} {tf_pct:>6.1f}%" if peak_tf > 0 and flops > 0 else f"{r.tflops:>9.2f} {'-':>7}"
      if peak_bw > 0 and (peak_tf <= 0 or flops <= 0 or bw_pct >= tf_pct):
        bw_s = colored(bw_s, "green" if bw_pct >= 85 else "yellow" if bw_pct >= 70 else "red")
      elif peak_tf > 0 and flops > 0:
        tf_s = colored(tf_s, "green" if tf_pct >= 70 else "yellow" if tf_pct >= 40 else "red")
      print(f"{r.name:<56} {r.median_us:>12.1f} {r.min_us:>10.1f} {bw_s} {tf_s}", flush=True)
  for name, io_bytes, flops, setup_fn, spec in entries:
    raw_args, verify_fn = setup_fn()
    med_us, min_us = _time_spec(spec, raw_args, None if args.no_verify else verify_fn, args.warmup, args.iters, flush_fn, ws, dev)
    _record(name, io_bytes, flops, med_us, min_us)
  e2e_rows, n_e2e_comp, t_e2e_comp = _run_e2e_entries(e2e_entries, dev, jobs, args.warmup, args.iters, flush_fn, not args.no_verify)
  n_compiled, t_compile = n_compiled + n_e2e_comp, t_compile + t_e2e_comp
  for row in e2e_rows: _record(*row)
  if not args.quiet: print("-" * 116, flush=True)
  n_spills, max_spill, _ = _scan_amd_spills(dev)
  elapsed_s = time.perf_counter() - t_start
  cur_meta = {"gpu": gpu_name, "n_ops": len(results), "n_compiled": n_compiled, "compile_s": round(t_compile, 2),
              "elapsed_s": round(elapsed_s, 2), "n_spills": n_spills, "max_spill_bytes": max_spill}
  print(f"Compiled {n_compiled} unique kernels in {t_compile:.1f}s (ELF spills: {n_spills}, max {max_spill}B).", flush=True)
  _print_summary(results, peak_bw, peak_tf, baseline=baseline, base_meta=base_meta, cur_meta=cur_meta,
                 gpu_name=gpu_name, elapsed_s=elapsed_s, compile_s=t_compile)
  print(f"\nBenchmarked & verified {len(results)} LLM ops in {elapsed_s:.1f}s (compile {t_compile:.1f}s).", flush=True)
  if args.json:
    with open(args.json, "w") as f: json.dump({"meta": cur_meta, "results": [r.__dict__ for r in results]}, f, indent=2)

if __name__ == "__main__":
  from slopkernels.bench import main as _main
  _main()
