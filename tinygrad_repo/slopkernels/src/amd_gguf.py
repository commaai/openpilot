import functools
from collections.abc import Callable

from tinygrad import UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

from slopkernels.src.amd import (MFMA_ARG, WMMA_ARG, _amd_byte_perm, _amd_fdot2, _amd_load, _cvt_pk_f16, _ds_bpermute,
                                 _fast_fmax, _lane_xor, _nat, _reg, warp_reduce)

GGML_BLOCK_SIZE, Q8_GROUP_SIZE = 256, 32
Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K = 8, 10, 11, 12, 13, 14
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, MXFP4, NVFP4 = 16, 17, 18, 19, 20, 21, 22, 23, 39, 40
QUANT_SIZES = {Q8_0: 272, Q2_K: 84, Q3_K: 110, Q4_K: 144, Q5_K: 176, Q6_K: 210, IQ2_XXS: 66, IQ2_XS: 74,
               IQ3_XXS: 98, IQ1_S: 50, IQ4_NL: 144, IQ3_S: 110, IQ2_S: 82, IQ4_XS: 136, MXFP4: 136, NVFP4: 144}
QUANT_NAMES = {Q8_0: "q8_0", Q2_K: "q2_k", Q3_K: "q3_k", Q4_K: "q4_k", Q5_K: "q5_k", Q6_K: "q6",
               IQ2_XXS: "iq2_xxs", IQ2_XS: "iq2_xs", IQ3_XXS: "iq3_xxs", IQ1_S: "iq1_s", IQ4_NL: "iq4_nl",
               IQ3_S: "iq3_s", IQ2_S: "iq2_s", IQ4_XS: "iq4_xs", MXFP4: "mxfp4", NVFP4: "nvfp4"}
SMALL_BLOCK_QUANTS = {Q8_0: (1, 17), IQ4_NL: (1, 9), MXFP4: (1, 17), NVFP4: (2, 9)}
HALFWORD_QUANTS = {Q8_0, Q2_K, Q3_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S}
OTF_FP8_QUANTS = {Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, MXFP4, NVFP4}
_RPW2_QUANTS = {IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_XXS, IQ3_S}
_LDS_GRID_QUANTS = {IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS}
_WMMA_TBL_QUANTS = {IQ2_XXS, IQ2_XS, IQ1_S, IQ2_S, IQ3_XXS, IQ3_S}
_R3_FAST_B_QUANTS = (Q8_0, Q2_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, MXFP4, NVFP4, IQ3_XXS, IQ3_S, IQ2_S, IQ1_S)
IQ4NL_LUT = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
IQ4NL_U8_LUT = tuple(x ^ 0x80808080 for x in IQ4NL_LUT)
_IQ4NL_VALS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)
MXFP4_LUT = (0x03020100, 0x0c080604, 0xfdfeff00, 0xf4f8fafc)
MXFP4_U8_LUT = tuple(x ^ 0x80808080 for x in MXFP4_LUT)

def _qswitch(qtype:int|UOp, cases:list[tuple[int, UOp]]) -> UOp:
  if isinstance(qtype, int): return dict(cases)[qtype]
  res = cases[-1][1]
  for qt, val in reversed(cases[:-1]): res = UOp(Ops.WHERE, src=(qtype.eq(qt), val, res))
  return res
def _qsize(qtype:int|UOp) -> int|UOp:
  return QUANT_SIZES[qtype] if isinstance(qtype, int) else _qswitch(qtype, [(q, UOp.const(s, dtypes.weakint)) for q, s in QUANT_SIZES.items()])
def _qraw(raw:UOp, qt:int) -> UOp:
  if raw.dtype != dtypes.uint8 or qt == MXFP4: return raw
  return raw.bitcast(dtypes.uint16) if qt in HALFWORD_QUANTS else raw.bitcast(dtypes.uint32)
def _qraw_u32(raw:UOp) -> UOp: return raw if raw.dtype == dtypes.uint32 else raw.bitcast(dtypes.uint32)

def _sh(x:int|UOp) -> int|UOp: return x.cast(dtypes.uint32) if isinstance(x, UOp) else x
def _v4(v:UOp) -> list[UOp]: return [v[0], v[1], v[2], v[3]]
def _ld_ua(ptr:UOp, n:int, stream:bool|UOp=False) -> list[UOp]:
  al = min(4, ptr.dtype.itemsize)
  reg, tok = UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  if isinstance(stream, UOp):
    code = (f"({{{{ typedef unsigned int _u{n} __attribute__((ext_vector_type({n}), aligned({al}))); "
            f"*((_u{n}*)({{0}})) = ({{2}}) ? __builtin_nontemporal_load((const _u{n}*)({{1}})) : *((const _u{n}*)({{1}})); 0; }}}})" if n > 1 else
            f"({{{{ typedef unsigned int _u1 __attribute__((aligned({al}))); "
            "*({0}) = ({2}) ? __builtin_nontemporal_load((const _u1*)({1})) : *((const _u1*)({1})); 0; }})")
    rr = reg.after(tok[0].store(UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(reg[0], ptr, stream, inline=False)))
    return [rr[i].load() for i in range(n)]
  ld_e = f"__builtin_nontemporal_load((const _u{n}*)({{1}}))" if stream else f"*((const _u{n}*)({{1}}))"
  code = (f"({{{{ typedef unsigned int _u{n} __attribute__((ext_vector_type({n}), aligned({al}))); "
          f"*((_u{n}*)({{0}})) = {ld_e}; 0; }}}})" if n > 1 else
          f"({{{{ typedef unsigned int _u1 __attribute__((aligned({al}))); *({{0}}) = "
          f"{'__builtin_nontemporal_load((const _u1*)({1}))' if stream else '*((const _u1*)({1}))'}; 0; }}}})")
  rr = reg.after(tok[0].store(UOp.native(code, shape=(), dtype=dtypes.int32, fmt=True).call(reg[0], ptr, inline=False)))
  return [rr[i].load() for i in range(n)]
def _half(v:UOp) -> UOp: return v.cast(dtypes.uint16).bitcast(dtypes.float16).float()
def _fabs(v:UOp) -> UOp: return _nat("__builtin_fabsf({0})", dtypes.float32, v)
def _fast_rcp(v:UOp) -> UOp: return _nat("__builtin_amdgcn_rcpf({})", dtypes.float32, v)
def _lane_bpermute(src_lane:UOp, v:UOp) -> UOp: return _ds_bpermute(src_lane.cast(dtypes.int32) << 2, v, inline=False)
def _dpp_quad(v:UOp, q:int) -> UOp:
  return _nat(f"__builtin_amdgcn_update_dpp(0, (int)({{0}}), {q * 0x55}, 15, 15, true)", dtypes.uint32, v, inline=False)
def _pin_f32(v:UOp, *deps:UOp) -> UOp:
  res = _nat('({{ float _v = ({0}); __asm__ volatile("" : "+v"(_v) :: "memory"); _v; }})', dtypes.float32, v, inline=False)
  return res.after(*deps) if deps else res
def _perm_alignbyte(hi:UOp, lo:UOp, sh:int|UOp) -> UOp:
  return _nat("__builtin_amdgcn_alignbyte({}, {}, {})", dtypes.uint32, hi.cast(dtypes.uint32), lo.cast(dtypes.uint32),
              sh.cast(dtypes.uint32) if isinstance(sh, UOp) else UOp.const(sh, dtypes.uint32))
def _splat_h2(u:UOp) -> UOp: return _amd_byte_perm(u, u, UOp.const(0x01000100, dtypes.uint32)).reshape((1,)).bitcast(dtypes.half)
def _f32_to_h2(v:UOp) -> UOp: return _nat("__builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz({0}, {0}))", dtypes.uint32, v)
def _splat_f_h2(f:UOp) -> UOp: return _splat_h2(f.cast(dtypes.half).bitcast(dtypes.uint16).cast(dtypes.uint32))
def _load_byte(raw:UOp, base:UOp, off:int|UOp) -> UOp:
  w = raw.dtype.itemsize
  return raw[base + off // w].cast(dtypes.uint32) >> _sh((off % w) * 8) & 255
def _load_u32(raw:UOp, base:UOp, off:int|UOp, stream:bool=False) -> UOp:
  if raw.dtype == dtypes.uint32: return _amd_load(raw[base + off // 4]) if stream else raw[base + off // 4]
  if raw.dtype == dtypes.uint16:
    h_off = off // 2 if isinstance(off, int) and off % 2 == 0 else (off.divides(2) if isinstance(off, UOp) else None)
    if h_off is not None: return raw[base + h_off].cast(dtypes.uint32) | (raw[base + h_off + 1].cast(dtypes.uint32) << 16)
  return (_load_byte(raw, base, off) | (_load_byte(raw, base, off + 1) << 8) |
          (_load_byte(raw, base, off + 2) << 16) | (_load_byte(raw, base, off + 3) << 24))
def _nibble_lut(packed:UOp, sh:int|UOp, lut:tuple[int|UOp, ...]) -> UOp:
  nib = (packed >> _sh(sh)) & 0x0f0f0f0f
  lo = _amd_byte_perm(UOp.const(lut[1], dtypes.uint32) if isinstance(lut[1], int) else lut[1],
                      UOp.const(lut[0], dtypes.uint32) if isinstance(lut[0], int) else lut[0], nib & 0x07070707)
  hi = _amd_byte_perm(UOp.const(lut[3], dtypes.uint32) if isinstance(lut[3], int) else lut[3],
                      UOp.const(lut[2], dtypes.uint32) if isinstance(lut[2], int) else lut[2], nib & 0x07070707)
  return _amd_byte_perm(hi, lo, UOp.const(0x03020100, dtypes.uint32) | ((nib & 0x08080808) >> 1))
def _lut16_i8(nib:UOp, lut:tuple[int, ...]) -> UOp:
  lo, hi = UOp.const(lut[0] | (lut[1] << 32), dtypes.uint64), UOp.const(lut[2] | (lut[3] << 32), dtypes.uint64)
  return ((nib < 8).where(lo, hi) >> ((nib & 7).cast(dtypes.uint64) * 8)).cast(dtypes.uint8).bitcast(dtypes.int8).float()
def _e8m0_halved(e:UOp) -> UOp:
  e = e.cast(dtypes.uint32)
  return (e < 2).where((UOp.const(0x00200000, dtypes.uint32) << e).bitcast(dtypes.float), ((e - 1) << 23).bitcast(dtypes.float))
def _ue4m3_halved(e:UOp) -> UOp:
  e = e.cast(dtypes.uint32)
  exponent, mantissa = (e >> 3) & 15, e & 7
  normal = ((exponent + 119) << 23) | (mantissa << 20)
  return e.eq(0x7f).where(0.0, exponent.eq(0).where(mantissa.float() * 2**-10, normal.bitcast(dtypes.float32)))
def _iq_even_signs(s:UOp) -> UOp:
  p = s ^ (s >> 4)
  p = p ^ (p >> 2)
  p = p ^ (p >> 1)
  return s | ((p & 1) << 7)
def _sign_h2(s2:UOp) -> UOp: return ((s2 & 1) << 15) | ((s2 & 2) << 30)
def _iq_signed_word(w:UOp, s:UOp) -> UOp:
  ones = ((s.cast(dtypes.uint32) & 15) * 0x00204081) & 0x01010101
  return (w ^ (ones * 255)) + ones
def _q5_scales(raw:UOp, base:UOp, sub:UOp, stream:bool|UOp=True) -> tuple[UOp, UOp, UOp, UOp]:
  w0, w1, w2, w3 = _v4(_amd_load(raw[base], 4, stream=stream))
  lo, sh = sub < 4, _sh((sub & 3) * 8)
  b0, b4, b8 = (w1 >> sh) & 255, (w2 >> sh) & 255, (w3 >> sh) & 255
  sc_w = lo.where(b0 & 63, (b8 & 15) | ((b0 >> 6) << 4))
  mn_w = lo.where(b4 & 63, (b8 >> 4) | ((b4 >> 6) << 4))
  return _half(w0 & 0xffff), _half(w0 >> 16), sc_w.float(), mn_w.float()
def _q4k_pair_scales(hdr:list[UOp], sp:UOp) -> tuple[UOp, UOp, UOp, UOp]:
  w0, w1, w2, w3 = hdr
  d, dmin, hi, sh16 = _half(w0 & 0xffff), _half(w0 >> 16), sp >= 2, _sh((sp & 1) * 16)
  w1s, w2s, w3s = w1 >> sh16, w2 >> sh16, w3 >> sh16
  sc0 = hi.where((w3s & 15) | (((w1s >> 6) & 3) << 4), w1s & 63)
  mn0 = hi.where(((w3s >> 4) & 15) | (((w2s >> 6) & 3) << 4), w2s & 63)
  sc1 = hi.where(((w3s >> 8) & 15) | (((w1s >> 14) & 3) << 4), (w1s >> 8) & 63)
  mn1 = hi.where(((w3s >> 12) & 15) | (((w2s >> 14) & 3) << 4), (w2s >> 8) & 63)
  return d * sc0.float(), dmin * mn0.float(), d * sc1.float(), dmin * mn1.float()
def _iq4_scale(raw:UOp, base:UOp, sub:UOp, stream:bool|UOp=False) -> UOp:
  if stream is True:
    h = _amd_load(raw[base], 2, stream=True)
    h0, h1 = h[0], h[1]
  elif stream is False:
    h0, h1 = raw[base], raw[base + 1]
  else:
    h = _amd_load(raw[base], 2, stream=True)
    h0, h1 = stream.where(h[0], raw[base]), stream.where(h[1], raw[base + 1])
  return _half(h0) * ((((h1 >> _sh(4 * sub)) & 15) | (((h0 >> _sh(16 + 2 * sub)) & 3) << 4)).cast(dtypes.int32) - 32).float()
def _iq1_scale(raw:UOp, base:UOp, sub:UOp) -> tuple[UOp, UOp]:
  qh = raw[base + 17 + sub].cast(dtypes.uint32)
  return (((qh >> 12) & 7) * 2 + 1).float() * _half(raw[base]), (qh >> 15).eq(0).where(-0.125, 0.125)
def _load_grid_lds(grid:UOp, qt:int|UOp, tid:UOp, threads:int|UOp, expand_iq3x:bool=True, expand_iq3s:bool=False) -> UOp:
  g_len = grid.shape[0]
  if not expand_iq3x:
    g_lds, g_i = UOp.alloc((g_len,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range((g_len + threads - 1) // threads, 20)
    g_off = tid + g_i * threads
    return g_lds.after(g_lds[g_off.valid(g_off < g_len)].store(grid[g_off.valid(g_off < g_len)].load()).end(g_i).barrier())
  is_iq3s = (UOp.const(qt == IQ3_S, dtypes.bool) if isinstance(qt, int) else qt.eq(IQ3_S)) if expand_iq3s else UOp.const(False, dtypes.bool)
  is_iq3x = (UOp.const(qt == IQ3_XXS, dtypes.bool) if isinstance(qt, int) else qt.eq(IQ3_XXS)) | is_iq3s
  g_lds_len = is_iq3x.where(g_len * 2, g_len)
  g_lds, g_i = UOp.alloc((g_lds_len,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range((g_len + threads - 1) // threads, 20)
  g_off = tid + g_i * threads
  gv = grid[g_off.valid(g_off < g_len)].load()
  g_scale = is_iq3s.where(UOp.const(1.0, dtypes.float32), UOp.const(1.0 / 64.0, dtypes.float32))
  bf = [((gv >> (8 * i)) & 255).float() * g_scale for i in range(4)]
  pk0 = _nat("__builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz({0}, {1}))", dtypes.uint32, bf[0], bf[1])
  pk1 = _nat("__builtin_bit_cast(unsigned int, __builtin_amdgcn_cvt_pkrtz({0}, {1}))", dtypes.uint32, bf[2], bf[3])
  st_g = UOp.group(g_lds[is_iq3x.where(g_off * 2, g_off).valid(g_off < g_len)].store(is_iq3x.where(pk0, gv)),
                   g_lds[(g_off * 2 + 1).valid(is_iq3x & (g_off < g_len))].store(pk1))
  return g_lds.after(st_g.end(g_i).barrier())
def _gemv_base(q:int, isz:int, row_i:UOp, grp:UOp, out_features:UOp, in_features:UOp, wg_g:UOp, group_rows:UOp|None) -> UOp:
  g_blk = (group_rows > 0).where(wg_g * (out_features * (in_features // 256)), 0) if group_rows is not None else 0
  if q in SMALL_BLOCK_QUANTS:
    g, bw = SMALL_BLOCK_QUANTS[q]
    g_sblk = (group_rows > 0).where(wg_g * (out_features * (in_features // (Q8_GROUP_SIZE * g))), 0) if group_rows is not None else 0
    return (row_i * (in_features // (Q8_GROUP_SIZE * g)) + grp // g + g_sblk) * bw
  return (row_i * (in_features // 256) + grp // 8 + g_blk) * (QUANT_SIZES[q] // isz)
def _small_block(sb_base:UOp, sub:UOp, qt:int) -> UOp:
  g, bw = SMALL_BLOCK_QUANTS[qt]
  return sb_base + sub // g * bw

# ******** unified single-kernel direct fdot2 GEMV & MoE (RDNA3 / RDNA4 / CDNA) ********

_DOT_U8_QUANTS = {Q8_0, Q4_K, Q5_K, Q6_K, Q2_K, IQ4_XS, IQ4_NL, IQ3_S}

def _direct_group_dot_fn(raw:UOp, base:UOp, sub:UOp, qt:int, grid:UOp|None, wr:UOp, sc_r:UOp,
                         stream_w:bool|UOp=True, lane:UOp|None=None, deps:tuple[UOp, ...]=(), dpp:bool|UOp=False) -> UOp:
  c8080 = UOp.const(0x80808080, dtypes.uint32)
  sel01, sel23 = UOp.const(0x05010400, dtypes.uint32), UOp.const(0x07030602, dtypes.uint32)
  sel01z, sel23z = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32)
  z, z32 = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.uint32)
  def ld(p:UOp, lanes:int|None=None, st:bool|None=None) -> UOp:
    s_: bool|UOp = stream_w if st is None else st
    if lanes is not None: return _amd_load(p, lanes, stream=s_)
    return s_.where(p.load(arg="nontemporal"), p.load()) if isinstance(s_, UOp) else p.load(arg="nontemporal" if s_ else None)
  def put_sc(w_st:UOp, a0:UOp, a1:UOp, b0:UOp, b1:UOp) -> UOp: return UOp.group(w_st, sc_r.after(*deps).store(UOp.stack(a0, a1, b0, b1)))
  def fill8(fn_w:Callable[[UOp], UOp]) -> UOp:
    j = UOp.range(8, 33)
    return wr.after(*deps)[j].store(fn_w(j)).end(j)
  def fill4_pairs(fn_p:Callable[[UOp], tuple[UOp, UOp]]) -> UOp:
    j = UOp.range(4, 33)
    w0, w1 = fn_p(j)
    return UOp.group(wr.after(*deps)[j].store(w0), wr.after(*deps)[j + 4].store(w1)).end(j)
  def fill16_pairs(fn_p:Callable[[UOp], tuple[UOp, UOp]]) -> UOp:
    j = UOp.range(8, 33)
    h0, h1 = fn_p(j)
    return UOp.group(wr.after(*deps)[j * 2].store(h0), wr.after(*deps)[j * 2 + 1].store(h1)).end(j)
  def st_v(v:UOp) -> UOp:
    arr = UOp.alloc(v.shape, dtypes.uint32, addrspace=AddrSpace.REG)
    return arr.after(arr.after(*deps).store(v))
  def _by_dpp(dpp_fn:Callable[[], UOp], fb_fn:Callable[[], UOp]) -> UOp:
    if dpp is True: return dpp_fn()
    if dpp is False: return fb_fn()
    return UOp(Ops.WHERE, src=(dpp, dpp_fn(), fb_fn()))
  def iq2_wh2(gw:UOp, s4:UOp) -> tuple[UOp, UOp]:
    sel = (gw >> 4) & 0x03030303
    hi_b = _amd_byte_perm(z32, UOp.const(0x00514e48, dtypes.uint32), sel)
    lo_b = _amd_byte_perm(z32, UOp.const(0x00604000, dtypes.uint32), sel)
    return _amd_byte_perm(hi_b, lo_b, sel01) ^ _sign_h2(s4), _amd_byte_perm(hi_b, lo_b, sel23) ^ _sign_h2(s4 >> 2)
  def mxfp4_wh2(pw:UOp) -> tuple[UOp, UOp]:
    hi_b = (_amd_byte_perm(UOp.const(0x4a484644, dtypes.uint32), UOp.const(0x42403c00, dtypes.uint32), pw & 0x07070707)
            | ((pw & 0x08080808) << 4))
    return _amd_byte_perm(hi_b, z32, sel01z), _amd_byte_perm(hi_b, z32, sel23z)
  if qt == IQ3_XXS:
    assert grid is not None
    sc_w = ld(raw[base + 33 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    qv = ld(raw[base + 1 + sub * 4], 4).bitcast(dtypes.uint32)
    sc = _half(ld(raw[base], st=False)) * ((sc_w >> 28).float() + 0.5) * 32.0
    def iq3x_p(j:UOp) -> tuple[UOp, UOp]:
      p, k2 = j // 2, j % 2
      g_i = (((p < 2).where(qv[0], qv[1]) >> _sh((p & 1) * 16 + k2 * 8)) & 255) * 2
      s4 = _iq_even_signs((sc_w >> _sh(7 * p)) & 127) >> _sh(k2 * 4)
      return grid[g_i].load() ^ _sign_h2(s4), grid[g_i + 1].load() ^ _sign_h2(s4 >> 2)
    return put_sc(fill16_pairs(iq3x_p), sc, sc, z, z)
  if qt == Q8_0:
    ws = _ld_ua(raw[base + 1], 4, stream=stream_w) + _ld_ua(raw[base + 9], 4, stream=stream_w)
    sc = _half(ld(raw[base], st=False))
    b = UOp.const(-1152.0, dtypes.float32) * sc
    return put_sc(UOp.group(*(wr.after(*deps)[j].store(ws[j] ^ c8080) for j in range(8))), sc, sc, b, b)
  if qt in (Q4_K, Q5_K):
    sh, (d, dmin, sc, mn) = ((sub & 1) * 4).cast(dtypes.uint32), _q5_scales(raw, base, sub, stream=stream_w)
    ds, dm = d * sc, dmin * mn
    b = -(dm + UOp.const(1024.0, dtypes.float32) * ds)
    if qt == Q4_K:
      def _q4_dpp() -> UOp:
        v4 = _ld_ua(raw[base + 4 + (sub // 2) * 8 + (sub & 1) * 4], 4, stream=stream_w)
        p4 = [_lane_xor(v4[j], 1, dpp=True) for j in range(4)]
        is_ev = (sub & 1).eq(0)
        q8 = [is_ev.where(v4[j], p4[j]) for j in range(4)] + [is_ev.where(p4[j], v4[j]) for j in range(4)]
        return put_sc(UOp.group(*(wr.after(*deps)[j].store((q8[j] >> sh) & 0x0f0f0f0f) for j in range(8))), ds, ds, b, b)
      def _q4_fb() -> UOp:
        qr = st_v(ld(raw[base + 4 + (sub // 2) * 8], 8))
        return put_sc(fill8(lambda j: (qr[j].load() >> sh) & 0x0f0f0f0f), ds, ds, b, b)
      return _by_dpp(_q4_dpp, _q4_fb)
    qr = st_v(ld(raw[base + 12 + (sub // 2) * 8], 8))
    hr = st_v(ld(raw[base + 4], 8))
    w_st = fill8(lambda j: ((qr[j].load() >> sh) & 0x0f0f0f0f) | (((hr[j].load() >> sub.cast(dtypes.uint32)) & 0x01010101) << 4))
    return put_sc(w_st, ds, ds, b, b)
  if qt == Q6_K:
    ql_b, qh_b = base + (sub // 4) * 32 + (sub % 2) * 16, base + 64 + (sub // 4) * 16
    ql_sh, qh_sh = ((sub % 4 // 2) * 4).cast(dtypes.uint32), ((sub % 4) * 2).cast(dtypes.uint32)
    qlr = st_v(UOp.stack(*(_ld_ua(raw[ql_b], 4, stream=stream_w) + _ld_ua(raw[ql_b + 8], 4, stream=stream_w))))
    qhr = st_v(UOp.stack(*(_ld_ua(raw[qh_b], 4, stream=stream_w) + _ld_ua(raw[qh_b + 8], 4, stream=stream_w))))
    sc_w, d_sc = ld(raw[base + 96 + sub], st=False), _half(ld(raw[base + 104], st=False))
    s0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    s1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    w_st = fill8(lambda j: ((qlr[j].load() >> ql_sh) & 0x0f0f0f0f) | (((qhr[j].load() >> qh_sh) & 0x03030303) << 4))
    return put_sc(w_st, s0, s1, UOp.const(-1056.0, dtypes.float32) * s0, UOp.const(-1056.0, dtypes.float32) * s1)
  if qt == Q3_K:
    hm_m = ld(raw[base + sub * 2], 2).bitcast(dtypes.uint32)[0]
    qs_p = ld(raw[base + 16 + (sub // 4) * 16 + (sub % 4) * 4], 4).bitcast(dtypes.uint32)
    hmr = st_v(UOp.stack(*(_nat(f"__builtin_amdgcn_ds_swizzle((int)({{0}}), {0x18 | j << 5})", dtypes.uint32, hm_m, inline=False) for j in range(8))))
    qsr = st_v(UOp.stack(*(_dpp_quad(qs_p[j % 2], j // 2) for j in range(8))))
    sl16, sh16 = ld(raw[base + 48 + (sub % 4)], st=False).cast(dtypes.uint32), ld(raw[base + 52 + (sub % 2)], st=False).cast(dtypes.uint32)
    qs_sh, hm_sh, d_sc = ((sub % 4) * 2).cast(dtypes.uint32), sub.cast(dtypes.uint32), _half(ld(raw[base + 54], st=False))
    s = [((((sl16 >> (h * 8 + (sub // 4) * 4).cast(dtypes.uint32)) & 15) |
           (((sh16 >> (h * 8 + (sub // 2) * 2).cast(dtypes.uint32)) & 3) << 4)).cast(dtypes.int32) - 32).float() * d_sc for h in (0, 1)]
    c_lo, c_hi = UOp.const(0xbcc0c2c4, dtypes.uint32), UOp.const(0x42403c00, dtypes.uint32)
    def q3_p(j:UOp) -> tuple[UOp, UOp]:
      hm_j, qs_j = hmr[j].load(), qsr[j].load()
      hi_b = _amd_byte_perm(c_hi, c_lo, ((qs_j >> qs_sh) & 0x03030303) | (((hm_j >> hm_sh) & 0x01010101) << 2))
      return _amd_byte_perm(hi_b, z32, sel01z), _amd_byte_perm(hi_b, z32, sel23z)
    return put_sc(fill16_pairs(q3_p), s[0], s[1], z, z)
  if qt == Q2_K:
    sh, dm, sc_w = ((sub % 4) * 2).cast(dtypes.uint32), ld(raw[base + 40], 2, st=False), ld(raw[base + sub], st=False).cast(dtypes.uint32)
    dh, dmh, sc0, sc1 = _half(dm[0]), _half(dm[1]), sc_w & 255, (sc_w >> 8) & 255
    ds0, dm0, ds1, dm1 = (sc0 & 15).float() * dh, (sc0 >> 4).float() * dmh, (sc1 & 15).float() * dh, (sc1 >> 4).float() * dmh
    b0_q2, b1_q2 = -(dm0 + UOp.const(1024.0, dtypes.float32) * ds0), -(dm1 + UOp.const(1024.0, dtypes.float32) * ds1)
    def _q2_dpp() -> UOp:
      qs2 = ld(raw[base + 8 + (sub // 4) * 16 + (sub % 4) * 4], 4).bitcast(dtypes.uint32)
      qsr = st_v(UOp.stack(*(_dpp_quad(qs2[k & 1], k // 2) for k in range(8))))
      return put_sc(fill8(lambda j: (qsr[j].load() >> sh) & 0x03030303), ds0, ds1, b0_q2, b1_q2)
    def _q2_fb() -> UOp:
      qsr = st_v(ld(raw[base + 8 + (sub // 4) * 16], 8).bitcast(dtypes.uint32).cat(ld(raw[base + 16 + (sub // 4) * 16], 8).bitcast(dtypes.uint32)))
      return put_sc(fill8(lambda j: (qsr[j].load() >> sh) & 0x03030303), ds0, ds1, b0_q2, b1_q2)
    return _by_dpp(_q2_dpp, _q2_fb)
  if qt == IQ4_NL:
    pr, sc = st_v(UOp.stack(*_ld_ua(raw[base + 1], 4, stream=stream_w))), _half(ld(raw[base], st=False))
    b = UOp.const(-1152.0, dtypes.float32) * sc
    return put_sc(fill8(lambda j: _nibble_lut(pr[j % 4].load(), _sh((j // 4) * 4), IQ4NL_U8_LUT)), sc, sc, b, b)
  if qt == IQ4_XS:
    pr = st_v(UOp.stack(*_ld_ua(raw[base + 2 + sub * 4], 4, stream=stream_w))) if isinstance(stream_w, UOp) else st_v(ld(raw[base + 2 + sub * 4], 4))
    def _iq4_sc_dpp() -> UOp:
      assert lane is not None
      b8, hv = (lane // 8) * 8, ld(raw[base + (sub & 1)], st=False)
      h0, h1 = _lane_bpermute(b8, hv), _lane_bpermute(b8 + 1, hv)
      sc = _half(h0) * ((((h1 >> _sh(4 * sub)) & 15) | (((h0 >> _sh(16 + 2 * sub)) & 3) << 4)).cast(dtypes.int32) - 32).float()
      b = UOp.const(-1152.0, dtypes.float32) * sc
      return put_sc(fill8(lambda j: _nibble_lut(pr[j % 4].load(), _sh((j // 4) * 4), IQ4NL_U8_LUT)), sc, sc, b, b)
    def _iq4_sc_fb() -> UOp:
      sc = _iq4_scale(raw, base, sub, stream=False)
      b = UOp.const(-1152.0, dtypes.float32) * sc
      return put_sc(fill8(lambda j: _nibble_lut(pr[j % 4].load(), _sh((j // 4) * 4), IQ4NL_U8_LUT)), sc, sc, b, b)
    return _by_dpp(_iq4_sc_dpp, _iq4_sc_fb)
  if qt == MXFP4:
    pv = ld(raw[base + 1], 16).bitcast(dtypes.uint32)
    pr, sc = st_v(pv), _e8m0_halved(ld(raw[base], st=False))
    return put_sc(fill16_pairs(lambda j: mxfp4_wh2(pr[j % 4].load() >> _sh((j // 4) * 4))), sc, sc, z, z)
  if qt == NVFP4:
    h64 = sub % 2
    sc_w, pr = ld(raw[base], st=False), st_v(ld(raw[base + 1 + h64 * 4], 4))
    s0, s1 = _ue4m3_halved((sc_w >> _sh(h64 * 16)) & 255), _ue4m3_halved((sc_w >> _sh(h64 * 16 + 8)) & 255)
    return put_sc(fill16_pairs(lambda j: mxfp4_wh2(pr[(j // 4) * 2 + (j % 2)].load() >> _sh(((j % 4) // 2) * 4))), s0, s1, z, z)
  assert grid is not None
  if qt == IQ3_S:
    qh_u = (ld(raw[base + 33 + sub // 2], st=False).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    sc = _half(ld(raw[base], st=False)) * (1 + 2 * ((ld(raw[base + 53 + sub // 4], st=False).cast(dtypes.uint32) >> _sh((sub & 3) * 4)) & 15)).float()
    qs_v, sg_w = ld(raw[base + 1 + sub * 4], 4).bitcast(dtypes.uint32), ld(raw[base + 37 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    w_st = fill8(lambda j: _iq_signed_word(grid[(((j < 4).where(qs_v[0], qs_v[1]) >> _sh((j % 4) * 8)) & 255) |
                 (((qh_u >> _sh(j)) & 1) << 8)].load(), (sg_w >> _sh(j * 4)) & 15) ^ c8080)
    b = UOp.const(-1152.0, dtypes.float32) * sc
    return put_sc(w_st, sc, sc, b, b)
  if qt == IQ1_S:
    qh_u, qs_w = ld(raw[base + 17 + sub]).cast(dtypes.uint32), ld(raw[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    sc, is_p = (((qh_u >> 12) & 7) * 2 + 1).float() * _half(ld(raw[base])), (qh_u >> 15).eq(0)
    hi_t = is_p.where(UOp.const(0xbb003c30, dtypes.uint32), UOp.const(0xbc003bb0, dtypes.uint32))
    lo_t = is_p.where(UOp.const(0x00008000, dtypes.uint32), UOp.const(0x80000000, dtypes.uint32))
    def iq1_p(j:UOp) -> tuple[UOp, UOp]:
      p, k = j // 2, j % 2
      sel = grid[(((qs_w >> _sh(p * 8)) & 255) | (((qh_u >> _sh(3 * p)) & 7) << 8)) * 2 + k].load() & 0x03030303
      hi_b, lo_b = _amd_byte_perm(z32, hi_t, sel), _amd_byte_perm(z32, lo_t, sel)
      return _amd_byte_perm(hi_b, lo_b, sel01), _amd_byte_perm(hi_b, lo_b, sel23)
    return put_sc(fill16_pairs(iq1_p), sc, sc, z, z)
  if qt == IQ2_S:
    qh_u = (ld(raw[base + 33 + sub // 2]).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    sc_b = (ld(raw[base + 37 + sub // 2]).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    q_w, s_w = ld(raw[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0], ld(raw[base + 17 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    d_b = _half(ld(raw[base])) * 0.25
    sf0, sf1 = ((sc_b & 15).float() + 0.5) * d_b, (((sc_b >> 4) & 15).float() + 0.5) * d_b
    def iq2s_p(j:UOp) -> tuple[UOp, UOp]:
      p, k = j // 2, j % 2
      return iq2_wh2(grid[(((q_w >> _sh(p * 8)) & 255) | (((qh_u >> _sh(2 * p)) & 3) << 8)) * 2 + k].load(),
                     ((s_w >> _sh(p * 8)) & 255) >> _sh(k * 4))
    return put_sc(fill16_pairs(iq2s_p), sf0, sf1, z, z)
  if qt == IQ2_XS:
    sc_b, d_b = (ld(raw[base + 33 + sub // 2]).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255, _half(ld(raw[base])) * 0.25
    sf0, sf1 = ((sc_b & 15).float() + 0.5) * d_b, (((sc_b >> 4) & 15).float() + 0.5) * d_b
    def iq2xs_p(j:UOp) -> tuple[UOp, UOp]:
      p, k = j // 2, j % 2
      pk = ld(raw[base + 1 + sub * 4 + p]).cast(dtypes.uint32)
      return iq2_wh2(grid[(pk & 511) * 2 + k].load(), _iq_even_signs(pk >> 9) >> _sh(k * 4))
    return put_sc(fill16_pairs(iq2xs_p), sf0, sf1, z, z)
  qs_w, sg_w = ld(raw[base + 1 + sub * 4], 2).bitcast(dtypes.uint32)[0], ld(raw[base + 3 + sub * 4], 2).bitcast(dtypes.uint32)[0]
  sc = _half(ld(raw[base])) * ((sg_w >> 28).float() + 0.5) * 0.25
  def iq2xxs_p(j:UOp) -> tuple[UOp, UOp]:
    p, k = j // 2, j % 2
    return iq2_wh2(grid[((qs_w >> _sh(p * 8)) & 255) * 2 + k].load(), _iq_even_signs((sg_w >> _sh(7 * p)) & 127) >> _sh(k * 4))
  return put_sc(fill16_pairs(iq2xxs_p), sc, sc, z, z)

def _load_x_32(x:UOp, xt:UOp, grp:UOp, ones_h2:UOp, z:UOp, need_xs:bool|UOp, deps:tuple[UOp, ...]=(), rid:int=23) -> tuple[UOp, UOp, UOp]:
  xh, jx = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(8, rid)
  xv = _amd_load(x[xt, grp * 32 + jx * 4], 4)
  def _pk(a:UOp, b:UOp) -> UOp:
    return a.float().cast(dtypes.half).bitcast(dtypes.uint16).cast(dtypes.uint32) | (
      b.float().cast(dtypes.half).bitcast(dtypes.uint16).cast(dtypes.uint32) << 16)
  h0, h1 = _pk(xv[0], xv[1]), _pk(xv[2], xv[3])
  xh = xh.after(UOp.group(xh.after(*deps, jx)[jx * 2].store(h0), xh.after(*deps, jx)[jx * 2 + 1].store(h1)).end(jx))
  if isinstance(need_xs, bool) and not need_xs: return xh, z, z
  x0r, x1r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  x0r, x1r = x0r.after(x0r.after(*deps)[0].store(z)), x1r.after(x1r.after(*deps)[0].store(z))
  r_xs = UOp.range(need_xs.cast(dtypes.weakint), rid + 2) if isinstance(need_xs, UOp) else None
  x0d, x1d = (x0r.after(r_xs), x1r.after(r_xs)) if r_xs is not None else (x0r, x1r)
  js = UOp.range(8, rid + 1)
  upd = UOp.group(x0d[0].store(_amd_fdot2(ones_h2, xh[js].load(), x0d.after(js)[0].load())),
                  x1d[0].store(_amd_fdot2(ones_h2, xh[js + 8].load(), x1d.after(js)[0].load()))).end(js)
  if r_xs is not None: upd = upd.end(r_xs)
  return xh, x0r.after(upd)[0].load(), x1r.after(upd)[0].load()

def _direct_gemv_body(out:UOp, raw:UOp, x:UOp, grids:tuple[UOp, ...], out_features:UOp, in_features:UOp, qt:int|UOp,
                      rpw:int|UOp=1, wk_cap:int|UOp=16, w_rows:int|UOp=1, w1_cond:UOp|None=None,
                      stream_w:bool|UOp=False, lds_grid:bool=False, group_rows:UOp|None=None, gate:Callable|None=None,
                      xtoken:Callable|None=None, name:str="linear_", row_mask:Callable|None=None, dpp:bool|UOp=False) -> UOp:
  tokens, group_count = out.shape[0], in_features // 32
  assert isinstance(tokens, UOp)
  qtypes = (qt,) if isinstance(qt, int) else tuple(QUANT_NAMES)
  wg_groups, t_per_wg = ((group_rows > 0).where(tokens // group_rows.maximum(1), 1),
                         (group_rows > 0).where(group_rows, tokens)) if group_rows is not None else (tokens, UOp.const(1, dtypes.weakint))
  k_waves = (group_count + 31) // 32
  k_steps = (k_waves + wk_cap - 1) // wk_cap
  waves_k_m = (k_waves + k_steps - 1) // k_steps
  waves_k = w1_cond.where(1, waves_k_m) if w1_cond is not None else waves_k_m
  lanes_k = (waves_k.eq(1) & (group_count <= 8) & (out_features % (4 * rpw * w_rows)).eq(0)).where(
    8, (waves_k.eq(1) & (group_count <= 16) & (out_features % (2 * rpw * w_rows)).eq(0)).where(16, 32))
  opw, t_outer = 32 // lanes_k, t_per_wg
  wg_rows, threads = w_rows * opw * rpw, waves_k * w_rows * 32
  row_blks, steps = out_features // wg_rows, (group_count + waves_k * lanes_k - 1) // (waves_k * lanes_k)
  rb = UOp.range(wg_groups * t_outer * row_blks, 0, AxisType.GLOBAL)
  lane, wave_k, w_row = UOp.range(32, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL), UOp.range(w_rows, 2, AxisType.LOCAL)
  tid, wg_g, rem = (w_row * waves_k + wave_k) * 32 + lane, rb // (t_outer * row_blks), rb % (t_outer * row_blks)
  t_o, rblk, sub_l, which = rem // row_blks, rem % row_blks, lane % lanes_k, lane // lanes_k
  row_base = ((rblk * w_rows + w_row) * opw + which) * rpw
  tok = wg_g * t_per_wg + t_o
  if row_mask is not None:
    rm_ok = row_mask(tok)
    rpw_u = rpw if isinstance(rpw, UOp) else UOp.const(rpw, dtypes.weakint)
    rm_guard = _nat("({{ if (!({0})) {{ if ({1}) for (int _r = 0; _r < (int)({2}); ++_r) ({3})[_r] = 0.0f; return; }} 0; }})",
                    dtypes.int32, rm_ok, wave_k.eq(0) & sub_l.eq(0), rpw_u, out[tok, row_base], inline=False)
    raw, x, out = raw.after(rm_guard), x.after(rm_guard), out.after(rm_guard)
    grids = tuple(g.after(rm_guard) for g in grids)
  is_u8:bool|UOp = (qt in _DOT_U8_QUANTS) if isinstance(qt, int) else functools.reduce(lambda a, b: a | b, (qt.eq(q) for q in _DOT_U8_QUANTS))
  grid = grids[0] if grids else None
  grid_lds = _load_grid_lds(grid, qt, tid, threads) if (lds_grid and grid is not None) else grid
  ones_h2, z = UOp.const(0x3c003c00, dtypes.uint32), UOp.const(0.0, dtypes.float32)
  c6400, sel_lo, sel_hi = UOp.const(0x64006400, dtypes.uint32), UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  acc = UOp.alloc((rpw,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))

  s = UOp.range(steps, 5)
  grp_raw = sub_l + (wave_k + s * waves_k) * lanes_k
  valid_g, grp = grp_raw < group_count, grp_raw.minimum(group_count - 1)
  xh_v, xs0_v, xs1_v = _load_x_32(x, xtoken(tok) if xtoken is not None else tok, grp, ones_h2, z, is_u8, deps=(s,))
  r_i = UOp.range(rpw, 26)
  wr, sc_r = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  def _dot_for(q:int) -> UOp:
    rq = _qraw(raw, q)
    base = _gemv_base(q, rq.dtype.itemsize, row_base + r_i, grp, out_features, in_features, wg_g, group_rows)
    if gate is not None: base = gate(tok, base, q, rq.dtype.itemsize)
    sw_q = stream_w if q in (Q4_K, Q8_0, IQ4_XS) else False
    return _direct_group_dot_fn(rq, base, grp % 8, q, grid_lds if (lds_grid and q == IQ3_XXS) else grid, wr, sc_r,
                                stream_w=sw_q, lane=lane, deps=(s, r_i), dpp=dpp)
  fill_done = _qswitch(qt, [(q, _dot_for(q)) for q in qtypes])
  wr_r, sc_v = wr.after(fill_done), sc_r.after(fill_done)
  d0r, d1r = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  d0r, d1r = d0r.after(d0r.after(s, r_i, fill_done)[0].store(z)), d1r.after(d1r.after(s, r_i, fill_done)[0].store(z))
  dot_parts: list[UOp] = []
  if not (isinstance(is_u8, bool) and not is_u8):
    r_u8 = UOp.range(is_u8.cast(dtypes.weakint), 34) if isinstance(is_u8, UOp) else None
    d0u, d1u = (d0r.after(r_u8), d1r.after(r_u8)) if r_u8 is not None else (d0r, d1r)
    jd = UOp.range(4, 31)
    w0, w1 = wr_r[jd].load(), wr_r[jd + 4].load()
    d0 = _amd_fdot2(_amd_byte_perm(c6400, w0, sel_hi), xh_v[jd * 2 + 1].load(),
                    _amd_fdot2(_amd_byte_perm(c6400, w0, sel_lo), xh_v[jd * 2].load(), d0u.after(jd)[0].load()))
    d1 = _amd_fdot2(_amd_byte_perm(c6400, w1, sel_hi), xh_v[jd * 2 + 9].load(),
                    _amd_fdot2(_amd_byte_perm(c6400, w1, sel_lo), xh_v[jd * 2 + 8].load(), d1u.after(jd)[0].load()))
    u8_u = UOp.group(d0u[0].store(d0), d1u[0].store(d1)).end(jd)
    dot_parts.append(u8_u.end(r_u8) if r_u8 is not None else u8_u)
  if not (isinstance(is_u8, bool) and is_u8):
    r_wh = UOp.range(is_u8.logical_not().cast(dtypes.weakint), 35) if isinstance(is_u8, UOp) else None
    d0w, d1w = (d0r.after(r_wh), d1r.after(r_wh)) if r_wh is not None else (d0r, d1r)
    jd = UOp.range(8, 36)
    wh_u = UOp.group(d0w[0].store(_amd_fdot2(wr_r[jd].load(), xh_v[jd].load(), d0w.after(jd)[0].load())),
                     d1w[0].store(_amd_fdot2(wr_r[jd + 8].load(), xh_v[jd + 8].load(), d1w.after(jd)[0].load()))).end(jd)
    dot_parts.append(wh_u.end(r_wh) if r_wh is not None else wh_u)
  dot_done = UOp.group(*dot_parts) if len(dot_parts) > 1 else dot_parts[0]
  dot_val = (d0r.after(dot_done)[0].load() * sc_v[0].load() + d1r.after(dot_done)[0].load() * sc_v[1].load() +
             sc_v[2].load() * xs0_v + sc_v[3].load() * xs1_v)
  upd = acc[r_i].store(acc.after(s, r_i)[r_i].load() + valid_g.where(dot_val, z)).end(r_i, s)

  acc_done = acc.after(upd)
  def _red_sub(v:UOp) -> UOp:
    v = (lanes_k > 16).where(v + _lane_xor(v, 16, dpp=dpp), v)
    v = (lanes_k > 8).where(v + _lane_xor(v, 8, dpp=dpp), v)
    return warp_reduce(v, masks=(4, 2, 1), dpp=dpp)
  tok_o, has_wk = wg_g * t_per_wg + t_o, waves_k > 1
  def _mask_out(v:UOp) -> UOp: return (row_mask(tok_o).where(v, z) if row_mask is not None else v).cast(out.dtype)
  r_w1, r_o1 = UOp.range(has_wk.logical_not().cast(dtypes.weakint), 29), UOp.range(rpw, 27)
  st_w1 = out[tok_o, (row_base + r_o1).valid(has_wk.logical_not() & sub_l.eq(0))].store(_mask_out(_red_sub(acc_done[r_o1].load()))).end(r_o1, r_w1)
  r_wk, r_s, r_o2 = UOp.range(has_wk.cast(dtypes.weakint), 30), UOp.range(rpw, 28), UOp.range(rpw, 32)
  w_lds = UOp.alloc((w_rows, rpw, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_lds_r = w_lds.after(w_lds.after(r_wk)[w_row, r_s, wave_k.valid(has_wk & sub_l.eq(0))].store(_red_sub(acc_done[r_s].load())).end(r_s).barrier())
  wk_r = UOp.range(waves_k, 12)
  st_wk = out[tok_o, (row_base + r_o2).valid(has_wk & wave_k.eq(0) & sub_l.eq(0))].store(
    _mask_out(w_lds_r[w_row, r_o2, wk_r].load().reduce(wk_r, arg=(Ops.ADD, 0)))).end(r_o2, r_wk)
  kname = name + (QUANT_NAMES[qt] if isinstance(qt, int) else "quant")
  return UOp.group(st_w1, st_wk).end(lane, wave_k, w_row, rb).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

def _iq4_lds_gemv_kernel(out:UOp, raw:UOp, x:UOp, out_features:UOp, in_features:UOp, arch:UOp) -> UOp:
  # Single-token IQ4_XS decode kernel using a 1KB in-LDS f16x2 byte LUT (zero global LUT load, zero x-sum bias).
  gc = in_features // 32
  k_waves = (gc + 31) // 32
  k_steps = (k_waves + 15) // 16
  wk_full = (k_waves + k_steps - 1) // k_steps
  r3_mid = arch.eq(11) & (in_features < 8192)
  waves_k = r3_mid.where((in_features >= 6144).where(4, 2).minimum(k_waves), wk_full)
  w_rows = r3_mid.where((in_features >= 6144).where((out_features % 2).eq(0).where(2, 1), (out_features % 4).eq(0).where(4, 1)), 1)
  steps = (gc + waves_k * 32 - 1) // (waves_k * 32)
  rb = UOp.range(out_features // w_rows, 0, AxisType.GLOBAL)
  lane, wave_k, w_row = UOp.range(32, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL), UOp.range(w_rows, 2, AxisType.LOCAL)
  row, tid, thr = rb * w_rows + w_row, (w_row * waves_k + wave_k) * 32 + lane, w_rows * waves_k * 32
  g_lds, gi = UOp.alloc((256,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range((256 + thr - 1) // thr, 20)
  b = tid + gi * thr
  bm = b.minimum(255).cast(dtypes.uint32)
  u8w = _nibble_lut((bm & 15) | (((bm >> 4) & 15) << 8), 0, IQ4NL_U8_LUT)
  lut_r = g_lds.after(g_lds[b.valid(b < 256)].store(
    _cvt_pk_f16(((u8w & 255).cast(dtypes.int32) - 128).float(), (((u8w >> 8) & 255).cast(dtypes.int32) - 128).float())).end(gi).barrier())
  raw_u32, z = raw.bitcast(dtypes.uint32), UOp.const(0.0, dtypes.float32)
  acc = UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))
  s = UOp.range(steps, 5)
  grp_raw = lane + (wave_k + s * waves_k) * 32
  ok, grp = grp_raw < gc, grp_raw.minimum(gc - 1)
  x0 = [_amd_load(x[0, grp * 32 + j * 4], 4) for j in range(4)]
  x1 = [_amd_load(x[0, grp * 32 + 16 + j * 4], 4) for j in range(4)]
  blk_base, sub = (row * (in_features // 256) + grp // 8) * 34, grp % 8
  pv, sc = _amd_load(raw_u32[blk_base + 2 + sub * 4], 4, stream=False), _iq4_scale(raw_u32, blk_base, sub, stream=False)
  d = z
  for j in range(4):
    w_u = pv[j]
    for b_i in range(4):
      d = _amd_fdot2(lut_r[(w_u >> (b_i * 8)) & 255 if b_i else (w_u & 255)].load(), _cvt_pk_f16(x0[j][b_i], x1[j][b_i]), d)
  upd = acc[0].store(acc.after(s)[0].load() + ok.where(d * sc, z)).end(s)
  wsum = warp_reduce(acc.after(upd)[0].load(), full_wave=True, dpp=True)
  w_lds = UOp.alloc((w_rows, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_r, kr = w_lds.after(w_lds[w_row, wave_k.valid(lane.eq(0))].store(wsum).barrier()), UOp.range(waves_k, 12)
  return out[0, row.valid(wave_k.eq(0) & lane.eq(0))].store(w_r[w_row, kr].load().reduce(kr, arg=(Ops.ADD, 0)).cast(out.dtype)).end(
    lane, wave_k, w_row, rb).sink(arg=KernelInfo(name="linear_quant", opts_to_apply=()))

# ******** 8-lane split q8_1 quantizer + zero-LDS RDNA3/4 sudot4 multi-token GEMV ********

def _sudot4(a:UOp, b:UOp, c:UOp) -> UOp:
  return _nat("__builtin_amdgcn_sudot4(true, (int)({0}), true, (int)({1}), {2}, false)", dtypes.int32, a, b, c)

def _pack4_s8(f0:UOp, f1:UOp, f2:UOp, f3:UOp, inv:UOp) -> UOp:
  return _nat(
    "({{ float _s = ({4}); "
    "unsigned int _b0 = (unsigned int)(int)__builtin_rintf(({0}) * _s) & 255u; "
    "unsigned int _b1 = (unsigned int)(int)__builtin_rintf(({1}) * _s) & 255u; "
    "unsigned int _b2 = (unsigned int)(int)__builtin_rintf(({2}) * _s) & 255u; "
    "unsigned int _b3 = (unsigned int)(int)__builtin_rintf(({3}) * _s) & 255u; "
    "_b0 | (_b1 << 8) | (_b2 << 16) | (_b3 << 24); }})",
    dtypes.uint32, f0, f1, f2, f3, inv)

def _quant_q8_1_kernel(xq:UOp, xds:UOp, x:UOp, tokens:UOp, in_features:UOp) -> UOp:
  G = in_features // 32
  tot_g, gpw = tokens * G, 8
  blk = UOp.range((tot_g + gpw - 1) // gpw, 0, AxisType.GLOBAL)
  lane, wave = UOp.range(32, -1, AxisType.WARP), UOp.range(2, 1, AxisType.LOCAL)
  g_id, sub = blk * gpw + wave * 4 + lane // 8, lane % 8
  ok, g_s = g_id < tot_g, g_id.minimum(tot_g - 1)
  t_i, g_i, z = g_s // G, g_s % G, UOp.const(0.0, dtypes.float32)
  v = _amd_load(x[t_i, g_i * 32 + sub * 4], 4)
  f0, f1, f2, f3 = v[0].float(), v[1].float(), v[2].float(), v[3].float()
  am = _fast_fmax(_fast_fmax(_fabs(f0), _fabs(f1)), _fast_fmax(_fabs(f2), _fabs(f3)))
  sm = (f0 + f1) + (f2 + f3)
  for msk in (2, 1):
    am = _pin_f32(_fast_fmax(am, _lane_xor(am, msk, inline=False, dpp=True)))
    sm = _pin_f32(sm + _lane_xor(sm, msk, inline=False, dpp=True))
  sm_other = _pin_f32(_lane_xor(sm, 4, inline=False, dpp=True))
  am = _pin_f32(_fast_fmax(am, _lane_xor(am, 4, inline=False, dpp=True)))
  d = am * UOp.const(1.0 / 127.0, dtypes.float32)
  inv = (am > UOp.const(1e-30, dtypes.float32)).where(UOp.const(127.0, dtypes.float32) * _fast_rcp(am), z)
  return UOp.group(
    xq[t_i.valid(ok), g_i, sub].store(_pack4_s8(f0, f1, f2, f3, inv)),
    xds[t_i.valid(ok & sub.eq(0)), g_i, 0].store(d),
    xds[t_i.valid(ok & sub.eq(0)), g_i, 1].store(sm),
    xds[t_i.valid(ok & sub.eq(0)), g_i, 2].store(sm_other),
  ).end(lane, wave, blk).sink(arg=KernelInfo(name="amd_quant_q8_1", opts_to_apply=()))

def _sdot4_group_dot(raw:UOp, base:UOp, sub:UOp, qt:int, grid:UOp|None, wr:UOp, sc_r:UOp,
                     stream_w:bool=True, lane:UOp|None=None, deps:tuple[UOp, ...]=()) -> UOp:
  z = UOp.const(0.0, dtypes.float32)
  def ld(p:UOp, lanes:int|None=None, st:bool|None=None) -> UOp:
    s_ = stream_w if st is None else st
    return _amd_load(p, lanes, stream=s_) if lanes is not None else p.load(arg="nontemporal" if s_ else None)
  def st_v(v:UOp) -> UOp:
    arr = UOp.alloc(v.shape, dtypes.uint32, addrspace=AddrSpace.REG)
    return arr.after(arr.after(*deps).store(v))
  def fill8(fn_w:Callable[[UOp], UOp]) -> UOp:
    j = UOp.range(8, 22)
    return wr.after(*deps)[j].store(fn_w(j)).end(j)
  def fill4_pairs(fn_p:Callable[[UOp], tuple[UOp, UOp]]) -> UOp:
    j = UOp.range(4, 22)
    w0, w1 = fn_p(j)
    return UOp.group(wr.after(*deps)[j].store(w0), wr.after(*deps)[j + 4].store(w1)).end(j)
  def put_sc(w_st:UOp, a0:UOp, a1:UOp, b0:UOp, b1:UOp) -> UOp: return UOp.group(w_st, sc_r.after(*deps).store(UOp.stack(a0, a1, b0, b1)))
  if qt == Q8_0:
    ws = ld(raw[base + 1], 8).bitcast(dtypes.uint32).cat(ld(raw[base + 9], 8).bitcast(dtypes.uint32))
    sc = _half(ld(raw[base], st=False))
    return put_sc(wr.after(*deps).store(ws), sc, sc, z, z)
  if qt in (IQ4_XS, IQ4_NL):
    pv = ld(raw[base + 2 + sub * 4], 4) if qt == IQ4_XS else ld(raw[base + 1], 8).bitcast(dtypes.uint32)
    sc = _iq4_scale(raw, base, sub, stream=False) if qt == IQ4_XS else _half(ld(raw[base], st=False))
    pr = st_v(pv)
    return put_sc(fill8(lambda j: _nibble_lut(pr[j % 4].load(), _sh((j // 4) * 4), IQ4NL_LUT)), sc, sc, z, z)
  if qt in (Q4_K, Q5_K):
    qr = st_v(ld(raw[base + (4 if qt == Q4_K else 12) + (sub // 2) * 8], 8))
    hr = st_v(ld(raw[base + 4], 8)) if qt == Q5_K else None
    sh, (d, dmin, sc, mn) = ((sub & 1) * 4).cast(dtypes.uint32), _q5_scales(raw, base, sub, stream=stream_w)
    ds, dm = d * sc, dmin * mn
    w_st = fill8(lambda j: ((qr[j].load() >> sh) & 0x0f0f0f0f) |
                 ((((hr[j].load() >> sub.cast(dtypes.uint32)) & 0x01010101) << 4) if hr is not None else 0))
    return put_sc(w_st, ds, ds, -dm, -dm)
  if qt == Q6_K:
    ql_b, qh_b = base + (sub // 4) * 32 + (sub % 2) * 16, base + 64 + (sub // 4) * 16
    ql_sh, qh_sh = ((sub % 4 // 2) * 4).cast(dtypes.uint32), ((sub % 4) * 2).cast(dtypes.uint32)
    qlr = st_v(ld(raw[ql_b], 8).bitcast(dtypes.uint32).cat(ld(raw[ql_b + 8], 8).bitcast(dtypes.uint32)))
    qhr = st_v(ld(raw[qh_b], 8).bitcast(dtypes.uint32).cat(ld(raw[qh_b + 8], 8).bitcast(dtypes.uint32)))
    sc_w, d_sc = ld(raw[base + 96 + sub], st=False), _half(ld(raw[base + 104], st=False))
    sc0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    sc1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc
    c60, c80 = UOp.const(0x60606060, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
    w_st = fill8(lambda j: ((((qlr[j].load() >> ql_sh) & 0x0f0f0f0f) | (((qhr[j].load() >> qh_sh) & 0x03030303) << 4)) + c60) ^ c80)
    return put_sc(w_st, sc0, sc1, z, z)
  if qt == Q3_K:
    assert lane is not None
    b0, b4 = (lane // 8) * 8, (lane // 4) * 4
    hm_m = ld(raw[base + sub * 2], 2).bitcast(dtypes.uint32)[0]
    qs_p = ld(raw[base + 16 + (sub // 4) * 16 + (sub % 4) * 4], 4).bitcast(dtypes.uint32)
    sl16, sh16 = ld(raw[base + 48 + (sub % 4)], st=False).cast(dtypes.uint32), ld(raw[base + 52 + (sub % 2)], st=False).cast(dtypes.uint32)
    qs_sh, hm_sh, d_sc = ((sub % 4) * 2).cast(dtypes.uint32), sub.cast(dtypes.uint32), _half(ld(raw[base + 54], st=False))
    s = [((((sl16 >> (h * 8 + (sub // 4) * 4).cast(dtypes.uint32)) & 15) |
           (((sh16 >> (h * 8 + (sub // 2) * 2).cast(dtypes.uint32)) & 3) << 4)).cast(dtypes.int32) - 32).float() * d_sc for h in (0, 1)]
    c7c, c80 = UOp.const(0x7c7c7c7c, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
    w_st = fill8(lambda j: ((((_lane_bpermute(b4 + j // 2, (j % 2).eq(0).where(qs_p[0], qs_p[1])) >> qs_sh) & 0x03030303) |
                             (((_lane_bpermute(b0 + j, hm_m) >> hm_sh) & 0x01010101) << 2)) + c7c) ^ c80)
    return put_sc(w_st, s[0], s[1], z, z)
  if qt == Q2_K:
    qs2 = ld(raw[base + 8 + (sub // 4) * 16 + (sub % 4) * 4], 4).bitcast(dtypes.uint32)
    qsr = st_v(UOp.stack(*(_dpp_quad(qs2[k & 1], k // 2) for k in range(8))))
    sh, dm, sc_w = ((sub % 4) * 2).cast(dtypes.uint32), ld(raw[base + 40], 2, st=False), ld(raw[base + sub], st=False).cast(dtypes.uint32)
    dh, dmh, sc0, sc1 = _half(dm[0]), _half(dm[1]), sc_w & 255, (sc_w >> 8) & 255
    ds0, dm0, ds1, dm1 = (sc0 & 15).float() * dh, (sc0 >> 4).float() * dmh, (sc1 & 15).float() * dh, (sc1 >> 4).float() * dmh
    return put_sc(fill8(lambda j: (qsr[j].load() >> sh) & 0x03030303), ds0, ds1, -dm0, -dm1)
  if qt == MXFP4:
    pr, sc = st_v(ld(raw[base + 1], 16).bitcast(dtypes.uint32)), _e8m0_halved(ld(raw[base], st=False))
    return put_sc(fill8(lambda j: _nibble_lut(pr[j % 4].load(), _sh((j // 4) * 4), MXFP4_LUT)), sc, sc, z, z)
  if qt == NVFP4:
    h64 = sub % 2
    sc_w, pr = ld(raw[base], st=False), st_v(ld(raw[base + 1 + h64 * 4], 4))
    sc0, sc1 = _ue4m3_halved((sc_w >> _sh(h64 * 16)) & 255), _ue4m3_halved((sc_w >> _sh(h64 * 16 + 8)) & 255)
    return put_sc(fill8(lambda j: _nibble_lut(pr[(j // 4) * 2 + (j % 2)].load(), _sh(((j % 4) // 2) * 4), MXFP4_LUT)), sc0, sc1, z, z)
  assert grid is not None
  if qt == IQ3_XXS:
    sc_w = ld(raw[base + 33 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    qv = ld(raw[base + 1 + sub * 4], 4).bitcast(dtypes.uint32)
    sc = _half(ld(raw[base], st=False)) * ((sc_w >> 28).float() + 0.5) * 0.5
    w_st = fill8(lambda j: _iq_signed_word(grid[(((j < 4).where(qv[0], qv[1]) >> _sh(((j // 2) & 1) * 16 + (j % 2) * 8)) & 255)].load(),
                 _iq_even_signs((sc_w >> _sh(7 * (j // 2))) & 127) >> _sh((j % 2) * 4)))
    return put_sc(w_st, sc, sc, z, z)
  if qt == IQ3_S:
    qh_u = (ld(raw[base + 33 + sub // 2], st=False).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    sc = _half(ld(raw[base], st=False)) * (1 + 2 * ((ld(raw[base + 53 + sub // 4], st=False).cast(dtypes.uint32) >> _sh((sub & 3) * 4)) & 15)).float()
    qs_v, sg_w = ld(raw[base + 1 + sub * 4], 4).bitcast(dtypes.uint32), ld(raw[base + 37 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    w_st = fill8(lambda j: _iq_signed_word(grid[(((j < 4).where(qs_v[0], qs_v[1]) >> _sh((j % 4) * 8)) & 255) |
                 (((qh_u >> _sh(j)) & 1) << 8)].load(), (sg_w >> _sh(j * 4)) & 15))
    return put_sc(w_st, sc, sc, z, z)
  if qt == IQ1_S:
    qh_u, qs_w = ld(raw[base + 17 + sub], st=False).cast(dtypes.uint32), ld(raw[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    sc, delta = (((qh_u >> 12) & 7) * 2 + 1).float() * _half(ld(raw[base], st=False)), (qh_u >> 15).eq(0).where(-0.125, 0.125)
    w_st = fill8(lambda j: grid[(((qs_w >> _sh((j // 2) * 8)) & 255) | (((qh_u >> _sh(3 * (j // 2))) & 7) << 8)) * 2 + (j % 2)].load())
    b = -delta * sc
    return put_sc(w_st, sc, sc, b, b)
  if qt == IQ2_S:
    qh_u = (ld(raw[base + 33 + sub // 2], st=False).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    sc_b = (ld(raw[base + 37 + sub // 2], st=False).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255
    q_w, s_w = ld(raw[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0], ld(raw[base + 17 + sub * 2], 2).bitcast(dtypes.uint32)[0]
    d_b = _half(ld(raw[base], st=False)) * 0.25
    sf0, sf1 = ((sc_b & 15).float() + 0.5) * d_b, (((sc_b >> 4) & 15).float() + 0.5) * d_b
    w_st = fill8(lambda j: _iq_signed_word(grid[(((q_w >> _sh((j // 2) * 8)) & 255) | (((qh_u >> _sh(2 * (j // 2))) & 3) << 8)) * 2 + (j % 2)].load(),
                 ((s_w >> _sh((j // 2) * 8)) & 255) >> _sh((j % 2) * 4)))
    return put_sc(w_st, sf0, sf1, z, z)
  if qt == IQ2_XS:
    sc_b, d_b = (ld(raw[base + 33 + sub // 2], st=False).cast(dtypes.uint32) >> _sh((sub & 1) * 8)) & 255, _half(ld(raw[base], st=False)) * 0.25
    sf0, sf1 = ((sc_b & 15).float() + 0.5) * d_b, (((sc_b >> 4) & 15).float() + 0.5) * d_b
    w_st = fill8(lambda j: (pk := ld(raw[base + 1 + sub * 4 + j // 2]).cast(dtypes.uint32),
                 _iq_signed_word(grid[(pk & 511) * 2 + (j % 2)].load(), _iq_even_signs(pk >> 9) >> _sh((j % 2) * 4)))[1])
    return put_sc(w_st, sf0, sf1, z, z)
  qs_w, sg_w = ld(raw[base + 1 + sub * 4], 2).bitcast(dtypes.uint32)[0], ld(raw[base + 3 + sub * 4], 2).bitcast(dtypes.uint32)[0]
  sc = _half(ld(raw[base], st=False)) * ((sg_w >> 28).float() + 0.5) * 0.25
  w_st = fill8(lambda j: _iq_signed_word(grid[((qs_w >> _sh((j // 2) * 8)) & 255) * 2 + (j % 2)].load(),
               _iq_even_signs((sg_w >> _sh(7 * (j // 2))) & 127) >> _sh((j % 2) * 4)))
  return put_sc(w_st, sc, sc, z, z)

def _sdot4_gemv_kernel(out:UOp, raw:UOp, xq:UOp, xds:UOp, grids:tuple[UOp, ...], out_features:UOp, in_features:UOp, qt:int|UOp,
                       w_rows:UOp, waves_k:UOp, group_rows:UOp|None=None, rpw:int|UOp=1) -> UOp:
  tokens, G = out.shape[0], in_features // 32
  assert isinstance(tokens, UOp)
  qtypes = (qt,) if isinstance(qt, int) else tuple(QUANT_NAMES)
  wg_groups, t_per_wg = ((group_rows > 0).where(tokens // group_rows.maximum(1), 1),
                         (group_rows > 0).where(group_rows, tokens)) if group_rows is not None else (tokens, UOp.const(1, dtypes.weakint))
  threads, row_blks = waves_k * w_rows * 32, out_features // (w_rows * rpw)
  steps = (G + waves_k * 32 - 1) // (waves_k * 32)
  rb = UOp.range(wg_groups * row_blks, 0, AxisType.GLOBAL)
  lane, wave_k, w_row = UOp.range(32, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL), UOp.range(w_rows, 2, AxisType.LOCAL)
  tid, wg_g, rblk = (w_row * waves_k + wave_k) * 32 + lane, rb // row_blks, rb % row_blks
  row_base = (rblk * w_rows + w_row) * rpw
  need_xs:bool|UOp = (qt in (Q4_K, Q5_K, Q2_K, IQ1_S)) if isinstance(qt, int) else (qt.eq(Q4_K) | qt.eq(Q5_K) | qt.eq(Q2_K) | qt.eq(IQ1_S))
  grid = grids[0] if grids else None
  grid_lds = _load_grid_lds(grid, qt, tid, threads, expand_iq3x=False) if grid is not None else None
  z, z32i = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  acc = UOp.alloc((rpw, t_per_wg), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))
  s = UOp.range(steps, 5)
  grp_raw = lane + (wave_k + s * waves_k) * 32
  valid_g, grp = grp_raw < G, grp_raw.minimum(G - 1)
  wr, sc_r = UOp.alloc((rpw, 8), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((rpw, 4), dtypes.float32, addrspace=AddrSpace.REG)
  wr_1, sc_1 = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  r_w = UOp.range(rpw, 26)
  def _fill_sdot(q:int) -> UOp:
    rq = _qraw(raw, q)
    base = _gemv_base(q, rq.dtype.itemsize, row_base + r_w, grp, out_features, in_features, wg_g, group_rows)
    return _sdot4_group_dot(rq, base, grp % 8, q, grid_lds if q in _LDS_GRID_QUANTS else grid, wr_1, sc_1, stream_w=True, lane=lane, deps=(s, r_w))
  w_1d = _qswitch(qt, [(q, _fill_sdot(q)) for q in qtypes])
  j_cp, c_cp = UOp.range(8, 24), UOp.range(4, 25)
  w_done = UOp.group(wr.after(s, r_w)[r_w, j_cp].store(wr_1.after(w_1d)[j_cp].load()).end(j_cp),
                     sc_r.after(s, r_w)[r_w, c_cp].store(sc_1.after(w_1d)[c_cp].load()).end(c_cp)).end(r_w)
  wr_r, sc_v = wr.after(w_done), sc_r.after(w_done)
  t_i = UOp.range(t_per_wg, 6)
  tok_i = wg_g * t_per_wg + t_i
  v0, v1 = _amd_load(xq[tok_i, grp, 0], 4), _amd_load(xq[tok_i, grp, 4], 4)
  xq_buf = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG)
  xq_r = xq_buf.after(xq_buf.after(s, t_i).store(v0.cat(v1)))
  xd_v = xds[tok_i, grp, 0].load()
  xs0_v = xds[tok_i, grp, 1].load() if need_xs is True else (z if need_xs is False else need_xs.where(xds[tok_i, grp, 1].load(), z))
  xs1_v = xds[tok_i, grp, 2].load() if need_xs is True else (z if need_xs is False else need_xs.where(xds[tok_i, grp, 2].load(), z))
  r_d = UOp.range(rpw, 27)
  s0r, s1r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  s0r, s1r = s0r.after(s0r.after(s, t_i, r_d, w_done)[0].store(z32i)), s1r.after(s1r.after(s, t_i, r_d, w_done)[0].store(z32i))
  jd = UOp.range(4, 23)
  d_upd = UOp.group(s0r[0].store(_sudot4(wr_r[r_d, jd].load(), xq_r[jd].load(), s0r.after(jd)[0].load())),
                    s1r[0].store(_sudot4(wr_r[r_d, jd + 4].load(), xq_r[jd + 4].load(), s1r.after(jd)[0].load()))).end(jd)
  delta = ((s0r.after(d_upd)[0].load().float() * sc_v[r_d, 0].load() + s1r.after(d_upd)[0].load().float() * sc_v[r_d, 1].load()) * xd_v +
           sc_v[r_d, 2].load() * xs0_v + sc_v[r_d, 3].load() * xs1_v)
  upd = acc[r_d, t_i].store(acc.after(s)[r_d, t_i].load() + valid_g.where(delta, z)).end(r_d, t_i, s)
  acc_done, has_wk = acc.after(upd), (waves_k > 1) if isinstance(waves_k, UOp) else UOp.const(waves_k > 1, dtypes.bool)
  r_w1, r_o1, t_o1 = UOp.range(has_wk.logical_not().cast(dtypes.weakint), 29), UOp.range(rpw, 28), UOp.range(t_per_wg, 8)
  st_w1 = out[wg_g * t_per_wg + t_o1, (row_base + r_o1).valid(has_wk.logical_not() & lane.eq(0))].store(
    warp_reduce(acc_done[r_o1, t_o1].load(), full_wave=True, dpp=True).cast(out.dtype)).end(t_o1, r_o1, r_w1)
  r_wk, r_s, t_s = UOp.range(has_wk.cast(dtypes.weakint), 30), UOp.range(rpw, 31), UOp.range(t_per_wg, 9)
  w_lds = UOp.alloc((w_rows, rpw, t_per_wg, waves_k), dtypes.float32, addrspace=AddrSpace.LOCAL)
  w_lds_r = w_lds.after(w_lds.after(r_wk)[w_row, r_s, t_s, wave_k.valid(has_wk & lane.eq(0))].store(
    warp_reduce(acc_done[r_s, t_s].load(), full_wave=True, dpp=True)).end(t_s, r_s).barrier())
  r_o2, t_o2, wk_r = UOp.range(rpw, 32), UOp.range(t_per_wg, 10), UOp.range(waves_k, 12)
  st_wk = out[wg_g * t_per_wg + t_o2, (row_base + r_o2).valid(has_wk & wave_k.eq(0) & lane.eq(0))].store(
    w_lds_r[w_row, r_o2, t_o2, wk_r].load().reduce(wk_r, arg=(Ops.ADD, 0)).cast(out.dtype)).end(t_o2, r_o2, r_wk)
  kname = f"sdot4_{QUANT_NAMES[qt]}" if isinstance(qt, int) else "sdot4_quant"
  return UOp.group(st_w1, st_wk).end(lane, wave_k, w_row, rb).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def _sdot4_moe_kernel(out:UOp, raw:UOp, xq:UOp, xds:UOp, grid:UOp, tok_idx:UOp, tile_exp:UOp,
                      tile_off:UOp, tile_cnt:UOp, total_tiles:UOp, *, out_features:UOp, in_features:UOp,
                      qt:int|UOp, x_share:UOp, bm:int=8, w_rows:int=4, waves_k:int=1, rpw:int=2,
                      stream_w:bool=False) -> UOp:
  # Routed MoE SDOT4 kernel (ZERO WMMA, ZERO W_lds, ZERO K-loop barriers; wins on low tokens/expert & all 16 quants on RDNA3!).
  qtypes = (qt,) if isinstance(qt, int) else tuple(QUANT_NAMES)
  G_cnt, m_tiles_tot, x_rows = in_features // 32, tile_exp.shape[0], xq.shape[0]
  assert isinstance(m_tiles_tot, UOp) and isinstance(x_rows, UOp)
  row_blks, threads = out_features // (w_rows * rpw), waves_k * w_rows * 32
  steps = (G_cnt + waves_k * 32 - 1) // (waves_k * 32)
  gid = UOp.range(m_tiles_tot * row_blks, 0, AxisType.GLOBAL)
  block_m, rblk = gid // row_blks, gid % row_blks
  lane, wave_k, w_row = UOp.range(32, -1, AxisType.WARP), UOp.range(waves_k, 1, AxisType.LOCAL), UOp.range(w_rows, 2, AxisType.LOCAL)
  tid, row_base = (w_row * waves_k + wave_k) * 32 + lane, (rblk * w_rows + w_row) * rpw
  guard = _nat("({{ if ((int)({0}) >= (int)({1})) return; 0; }})", dtypes.int32, block_m, total_tiles[0].load(), inline=False)
  exp_id = tile_exp.after(guard)[block_m].load().cast(dtypes.weakint)
  cnt_m = tile_cnt.after(guard)[block_m].load().cast(dtypes.weakint)
  off_m = tile_off.after(guard)[block_m].load().cast(dtypes.weakint)
  raw_g, xq_g, xds_g, out_g = raw.after(guard), xq.after(guard), xds.after(guard), out.after(guard)
  grid_lds = _load_grid_lds(grid, qt, tid, threads, expand_iq3x=False)
  tok_lds, src_lds = UOp.alloc((bm,), dtypes.weakint, addrspace=AddrSpace.LOCAL), UOp.alloc((bm,), dtypes.weakint, addrspace=AddrSpace.LOCAL)
  r_tl = UOp.range((tid < bm).cast(dtypes.weakint), 88)
  tid_m = tid.minimum(bm - 1)
  ok_t = tid_m < cnt_m
  t_val = ok_t.where(tok_idx.after(guard)[(off_m + tid_m).valid(ok_t)].load(), UOp.const(0, dtypes.int32)).cast(dtypes.weakint)
  s_val = (t_val // x_share).maximum(0).minimum(x_rows - 1)
  tl_done = UOp.group(tok_lds.after(guard, r_tl)[tid_m.valid(tid < bm)].store(t_val),
                      src_lds.after(guard, r_tl)[tid_m.valid(tid < bm)].store(s_val)).end(r_tl).barrier()
  tok_r, src_r = tok_lds.after(tl_done), src_lds.after(tl_done)
  need_xs:bool|UOp = (qt in (Q4_K, Q5_K, Q2_K, IQ1_S)) if isinstance(qt, int) else (qt.eq(Q4_K) | qt.eq(Q5_K) | qt.eq(Q2_K) | qt.eq(IQ1_S))
  z, z32i = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.int32)
  acc = UOp.alloc((rpw, bm), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.after(guard, tl_done).store(acc.const_like(0.0)))
  s = UOp.range(steps, 5)
  grp_raw = lane + (wave_k + s * waves_k) * 32
  valid_g, grp = grp_raw < G_cnt, grp_raw.minimum(G_cnt - 1)
  wr, sc_r = UOp.alloc((rpw, 8), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((rpw, 4), dtypes.float32, addrspace=AddrSpace.REG)
  wr_1, sc_1 = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((4,), dtypes.float32, addrspace=AddrSpace.REG)
  r_w = UOp.range(rpw, 26)
  def _fill_m(q:int) -> UOp:
    rq = _qraw(raw_g, q)
    e_off = exp_id * (out_features * in_features * (QUANT_SIZES[q] // rq.dtype.itemsize) // 256)
    base = e_off + _gemv_base(q, rq.dtype.itemsize, row_base + r_w, grp, out_features, in_features, UOp.const(0, dtypes.weakint), None)
    return _sdot4_group_dot(rq, base, grp % 8, q, grid_lds if q in _LDS_GRID_QUANTS else grid, wr_1, sc_1,
                            stream_w=stream_w, lane=lane, deps=(guard, tl_done, s, r_w))
  w_1d = _qswitch(qt, [(q, _fill_m(q)) for q in qtypes])
  j_cp, c_cp = UOp.range(8, 24), UOp.range(4, 25)
  w_done = UOp.group(wr.after(s, r_w)[r_w, j_cp].store(wr_1.after(w_1d)[j_cp].load()).end(j_cp),
                     sc_r.after(s, r_w)[r_w, c_cp].store(sc_1.after(w_1d)[c_cp].load()).end(c_cp)).end(r_w)
  wr_r, sc_v = wr.after(w_done), sc_r.after(w_done)
  xq_buf = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG)
  s0r, s1r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  t_i = UOp.range(bm, 40)
  brk_i = _nat("({{ if ((int)({0}) >= (int)({1})) break; 0; }})", dtypes.int32, t_i, cnt_m, inline=False)
  sr_i = src_r.after(brk_i)[t_i].load()
  v0, v1 = _amd_load(xq_g.after(brk_i)[sr_i, grp, 0], 4), _amd_load(xq_g.after(brk_i)[sr_i, grp, 4], 4)
  xq_r = xq_buf.after(xq_buf.after(s, w_done, t_i, brk_i).store(v0.cat(v1)))
  xd_v = xds_g.after(brk_i)[sr_i, grp, 0].load()
  xs0_v = (xds_g.after(brk_i)[sr_i, grp, 1].load() if need_xs is True else
           (z if need_xs is False else need_xs.where(xds_g.after(brk_i)[sr_i, grp, 1].load(), z)))
  xs1_v = (xds_g.after(brk_i)[sr_i, grp, 2].load() if need_xs is True else
           (z if need_xs is False else need_xs.where(xds_g.after(brk_i)[sr_i, grp, 2].load(), z)))
  r_d = UOp.range(rpw, 200)
  s0i = s0r.after(s0r.after(s, w_done, t_i, brk_i, r_d)[0].store(z32i))
  s1i = s1r.after(s1r.after(s, w_done, t_i, brk_i, r_d)[0].store(z32i))
  jd = UOp.range(4, 240)
  d_upd = UOp.group(s0r[0].store(_sudot4(wr_r[r_d, jd].load(), xq_r[jd].load(), s0i.after(jd)[0].load())),
                    s1r[0].store(_sudot4(wr_r[r_d, jd + 4].load(), xq_r[jd + 4].load(), s1i.after(jd)[0].load()))).end(jd)
  delta = valid_g.where((s0r.after(d_upd)[0].load().float() * sc_v[r_d, 0].load() + s1r.after(d_upd)[0].load().float() * sc_v[r_d, 1].load()) * xd_v +
                        sc_v[r_d, 2].load() * xs0_v + sc_v[r_d, 3].load() * xs1_v, z)
  upd = UOp.group(*(acc[r_d, k].store(
    acc.after(s, w_done, t_i, brk_i)[r_d, k].load() + t_i.eq(k).where(delta, z)) for k in range(bm))).end(r_d, t_i, s)
  acc_done = acc.after(upd)
  t_ep, r_ep = UOp.range(bm, 400), UOp.range(rpw, 401)
  v_sel = UOp.const(0.0, dtypes.float32)
  for k in range(bm):
    vk = acc_done[0, k].load()
    for ri in range(1, rpw): vk = r_ep.eq(ri).where(acc_done[ri, k].load(), vk)
    v_sel = t_ep.eq(k).where(vk, v_sel)
  ep = out_g[tok_r[t_ep].load().valid(lane.eq(0) & (t_ep < cnt_m)), row_base + r_ep].store(
    warp_reduce(v_sel, full_wave=True, dpp=True).cast(out.dtype)).end(r_ep, t_ep)
  kname = f"linear_{QUANT_NAMES[qt]}_sdot4_moe" if isinstance(qt, int) else "linear_quant_sdot4_moe"
  return ep.end(lane, wave_k, w_row, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

# ******** shared quant word & exact FP16 WMMA dequant ********

def _quant_word(raw:UOp, base:UOp, sub:UOp, i:int|UOp, qt:int, grid:UOp|None) -> UOp:
  if qt == Q2_K: return (_load_u32(raw, base, 16 + (sub // 4) * 32 + (i // 4) * 16 + (i % 4) * 4) >> _sh((sub % 4) * 2)) & 0x03030303
  if qt == Q3_K:
    qs = (_load_u32(raw, base, 32 + (sub // 4) * 32 + (i // 4) * 16 + (i % 4) * 4) >> _sh((sub % 4) * 2)) & 0x03030303
    return qs | (((_load_u32(raw, base, (i // 4) * 16 + (i % 4) * 4) >> _sh(sub)) & 0x01010101) << 2)
  if qt == Q6_K:
    ql = (_load_u32(raw, base, (sub // 4) * 64 + (sub % 2) * 32 + (i // 4) * 16 + (i % 4) * 4) >> _sh((sub % 4 // 2) * 4)) & 0x0f0f0f0f
    return ql | (((_load_u32(raw, base, 128 + (sub // 4) * 32 + (i // 4) * 16 + (i % 4) * 4) >> _sh((sub % 4) * 2)) & 0x03030303) << 4)
  if qt == IQ4_NL: return _nibble_lut(_load_u32(raw, base, 2 + (i % 4) * 4), (i // 4) * 4, IQ4NL_LUT)
  if qt == NVFP4:
    return _nibble_lut(_load_u32(raw, base, 4 + (sub % 2) * 16 + (i // 4) * 8 + (i % 2) * 4), ((i // 2) % 2) * 4, MXFP4_LUT)
  assert grid is not None
  if qt == IQ3_S:
    return _iq_signed_word(grid[_load_byte(raw, base, 2 + sub * 8 + i) | (((_load_byte(raw, base, 66 + sub) >> _sh(i)) & 1) << 8)].load(),
                           _load_byte(raw, base, 74 + sub * 4 + i // 2) >> _sh((i % 2) * 4))
  if qt == IQ3_XXS:
    return _iq_signed_word(grid[_load_byte(raw, base, 2 + sub * 8 + i)].load(),
                           _iq_even_signs((_load_u32(raw, base, 66 + sub * 4) >> _sh((i // 2) * 7)) & 127) >> _sh((i % 2) * 4))
  if qt == IQ2_XXS:
    return _iq_signed_word(grid[_load_byte(raw, base, 2 + sub * 8 + i // 2) * 2 + i % 2].load(),
                           _iq_even_signs((_load_u32(raw, base, 6 + sub * 8) >> _sh((i // 2) * 7)) & 127) >> _sh((i % 2) * 4))
  if qt == IQ2_XS:
    p = raw[base + 1 + sub * 4 + i // 2].cast(dtypes.uint32)
    return _iq_signed_word(grid[(p & 511) * 2 + i % 2].load(), _iq_even_signs(p >> 9) >> _sh((i % 2) * 4))
  if qt == IQ2_S:
    gi = (_load_byte(raw, base, 2 + sub * 4 + i // 2) | (((_load_byte(raw, base, 66 + sub) >> _sh((i // 2) * 2)) & 3) << 8)) * 2 + i % 2
    return _iq_signed_word(grid[gi].load(), _load_byte(raw, base, 34 + sub * 4 + i // 2) >> _sh((i % 2) * 4))
  gi = (_load_byte(raw, base, 2 + sub * 4 + i // 2) | (((raw[base + 17 + sub].cast(dtypes.uint32) >> _sh((i // 2) * 3)) & 7) << 8)) * 2 + i % 2
  return grid[gi].load()

def _make_wmma_dequant(raw:UOp, qt:int, lane_group:UOp, kgroups:int, k_u:UOp, table:UOp|None) -> Callable[[UOp, UOp, UOp], UOp|tuple[UOp, ...]]:
  w_u, b_u = k_u // 4, k_u % 4
  w_idx = w_u if kgroups == 1 else (lane_group + kgroups * w_u)
  word_indices: tuple[int|UOp, ...] = tuple(range(4)) if kgroups == 1 else tuple(lane_group + kgroups * j for j in range(4 // kgroups))
  def dequant(base:UOp, sub:UOp, half:UOp) -> UOp|tuple[UOp, ...]:
    if qt in (Q4_K, Q5_K):
      d, dmin, sc, mn = _q5_scales(raw, base, sub, stream=False)
      w = (raw[base + (4 if qt == Q4_K else 12) + (sub // 2) * 8 + half * 4 + w_idx].load() >> _sh((sub & 1) * 4)) & 0x0f0f0f0f
      if qt == Q5_K: w |= ((raw[base + 4 + half * 4 + w_idx].load() >> _sh(sub)) & 0x01010101) << 4
      return (((w >> _sh(b_u * 8)) & 255).float() * (d * sc) - dmin * mn).cast(dtypes.float16)
    if qt == IQ4_XS:
      nib = (raw[base + 2 + sub * 4 + w_idx].load() >> _sh(b_u * 8 + half * 4)) & 15
      return (_lut16_i8(nib, IQ4NL_LUT) * _iq4_scale(raw, base, sub)).cast(dtypes.float16)
    if qt in SMALL_BLOCK_QUANTS: base = _small_block(base, sub, qt)
    if qt == IQ4_NL:
      nib = (_load_byte(raw, base, 2 + w_idx * 4 + b_u) >> _sh(half * 4)) & 15
      return (_lut16_i8(nib, IQ4NL_LUT) * _half(raw[base])).cast(dtypes.half)
    if qt == NVFP4:
      nib = (_load_byte(raw, base, 4 + (sub % 2) * 16 + half * 8 + (w_idx % 2) * 4 + b_u) >> _sh((w_idx // 2) * 4)) & 15
      return (_lut16_i8(nib, MXFP4_LUT) * _ue4m3_halved(_load_byte(raw, base, (sub % 2) * 2 + half))).cast(dtypes.half)
    if qt == MXFP4:
      if kgroups != 4:
        b_m = (raw[base + 1 + w_idx * 4 + b_u].cast(dtypes.uint32) >> _sh(half * 4)) & 15
        return (_lut16_i8(b_m, MXFP4_LUT) * _e8m0_halved(raw[base].cast(dtypes.uint32))).cast(dtypes.half)
      e = raw[base].cast(dtypes.uint32)
      small = e < 116
      c_lo = small.where(UOp.const(0x26242000, dtypes.uint32), UOp.const(0x36343000, dtypes.uint32))
      c_hi = small.where(UOp.const(0x2e2c2a28, dtypes.uint32), UOp.const(0x3e3c3a38, dtypes.uint32))
      sc2 = _e8m0_halved(e + small.where(UOp.const(7, dtypes.uint32), UOp.const(3, dtypes.uint32))).cast(dtypes.half).reshape((1,)).expand((2,))
      z_u, s01, s23, out_v = UOp.const(0, dtypes.uint32), UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32), list[UOp]()
      for wi in word_indices:
        pw = _load_u32(raw, base, 1 + wi * 4) >> _sh(half * 4)
        fpb = _amd_byte_perm(c_hi, c_lo, pw & 0x07070707) | ((pw & 0x08080808) << 4)
        v01 = _amd_byte_perm(fpb, z_u, s01).reshape((1,)).bitcast(dtypes.half) * sc2
        v23 = _amd_byte_perm(fpb, z_u, s23).reshape((1,)).bitcast(dtypes.half) * sc2
        out_v.extend((v01[0], v01[1], v23[0], v23[1]))
      return tuple(out_v)
    if qt == Q8_0:
      if kgroups == 2:
        return (_load_byte(raw, base, 2 + half * 16 + w_idx * 4 + b_u).cast(dtypes.uint8).bitcast(dtypes.int8).float() *
                _half(raw[base])).cast(dtypes.half)
      sc2 = raw[base].load().bitcast(dtypes.half).reshape((1,)).expand((2,))
      neg, c64 = UOp.const(-1152.0, dtypes.half).reshape((1,)).expand((2,)), UOp.const(0x64006400, dtypes.uint32)
      return tuple(v[k] for w in word_indices for p in range(2)
                   for u in (raw[base + 1 + half * 8 + w * 2 + p].load().cast(dtypes.uint32) ^ UOp.const(0x8080, dtypes.uint32),)
                   for v in ((_amd_byte_perm(c64, u, UOp.const(0x05010500, dtypes.uint32)).reshape((1,)).bitcast(dtypes.half) + neg) * sc2,)
                   for k in (0, 1))
    def byte(o:int|UOp) -> UOp: return _load_byte(raw, base, o)
    zero: int|UOp = 0
    minimum = UOp.const(0, dtypes.float)
    if qt == Q2_K:
      sc = byte(sub * 2 + half)
      scale, minimum = _half(raw[base + 40]) * (sc & 15).float(), _half(raw[base + 41]) * (sc >> 4).float()
    elif qt == Q3_K:
      j = sub * 2 + half
      sc_q3 = (((byte(96 + j % 8) >> _sh((j // 8) * 4)) & 15) | (((byte(104 + j % 4) >> _sh((j // 4) * 2)) & 3) << 4)).cast(dtypes.int32) - 32
      scale, zero = _half(raw[base + 54]) * sc_q3.float(), 4
    elif qt == Q6_K: scale, zero = _half(raw[base + 104]) * byte(192 + sub * 2 + half).cast(dtypes.uint8).bitcast(dtypes.int8).float(), 32
    elif qt == IQ1_S: scale, zero = _iq1_scale(raw, base, sub)
    else:
      scale = _half(raw[base])
      if qt in (IQ2_XS, IQ2_S): scale *= (((byte((66 if qt == IQ2_XS else 74) + sub) >> _sh(half * 4)) & 15).float() + 0.5) * 0.25
      elif qt == IQ3_S: scale *= (1 + 2 * ((byte(106 + sub // 2) >> _sh((sub % 2) * 4)) & 15)).float()
      elif qt == IQ3_XXS: scale *= ((_load_u32(raw, base, 66 + sub * 4) >> 28).float() + 0.5) * 0.5
      elif qt == IQ2_XXS: scale *= ((_load_u32(raw, base, 6 + sub * 8) >> 28).float() + 0.5) * 0.25
    w = _quant_word(raw, base, sub, half * 4 + w_idx, qt, table)
    return (((w >> _sh(b_u * 8)).cast(dtypes.uint8).bitcast(dtypes.int8).float() - zero) * scale - minimum).cast(dtypes.half)
  return dequant

@functools.cache
def _quant_linear_f16_wmma_kernel(out:UOp, raw:UOp, x:UOp, *grids:UOp, m_blks:UOp, m_tiles:UOp, out_features:UOp, in_features:UOp,
                                  ggml_type:int|UOp, kgroups:int, lanes:int, qtypes:tuple[int, ...]|None=None) -> UOp:
  ob, tb = UOp.range(out_features // 16, 0, AxisType.GLOBAL), UOp.range(m_blks, 1, AxisType.GLOBAL)
  lane = UOp.range(lanes, -1, axis_type=AxisType.WARP)
  col, lg, rows, frag_k = lane % 16, lane // 16, 256 // lanes, 16 // kgroups
  output, grid = ob * 16 + col, None
  qts = qtypes if qtypes is not None else ((ggml_type,) if isinstance(ggml_type, int) else tuple(QUANT_NAMES))
  if grids:
    g_n = grids[0].shape[0]
    grid = UOp.alloc((g_n,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
    g_i, g4 = UOp.range((g_n + lanes * 4 - 1) // (lanes * 4), 20), UOp.range(4, 21, AxisType.UPCAST)
    g_off = (lane + g_i * lanes) * 4 + g4
    grid = grid.after(grid[g_off.valid(g_off < g_n)].store(grids[0][g_off.valid(g_off < g_n)].load()).end(g4, g_i))
  grp, half = UOp.range(in_features // Q8_GROUP_SIZE, 4), UOp.range(2, 5)
  k_u, m_u, mt_u = UOp.range(frag_k, 10, AxisType.UPCAST), UOp.range(rows, 11, AxisType.UPCAST), UOp.range(m_tiles, 12, AxisType.UPCAST)
  w_idx = (k_u // 4) if kgroups == 1 else (lg + kgroups * (k_u // 4))
  a_el = x[(tb * m_tiles + mt_u) * 16 + col, (grp * 2 + half) * 16 + w_idx * 4 + (k_u % 4)].load()
  sb_idx = output * (in_features // GGML_BLOCK_SIZE) + grp // 8
  def _b_for(q:int) -> UOp:
    rq = _qraw(raw, q)
    if q in SMALL_BLOCK_QUANTS:
      g, bw = SMALL_BLOCK_QUANTS[q]
      base, sub = (output * (in_features // (Q8_GROUP_SIZE * g)) + grp // g) * bw, grp % g if g > 1 else UOp.const(0, dtypes.weakint)
    else: base, sub = sb_idx * (QUANT_SIZES[q] // rq.dtype.itemsize), grp % 8
    b_raw = _make_wmma_dequant(rq, q, lg, kgroups, k_u, grid if q in _WMMA_TBL_QUANTS else None)(base, sub, half)
    return ((br := UOp.alloc((frag_k,), dtypes.float16, addrspace=AddrSpace.REG)).after(
      br.after(grp, half).store(UOp.stack(*b_raw)))[k_u].load() if isinstance(b_raw, tuple) else b_raw)
  b_el = _qswitch(ggml_type, [(q, _b_for(q)) for q in qts])
  tc_axes = (((k_u.arg, frag_k), (m_u.arg, 1)), ((k_u.arg, frag_k), (m_u.arg, 1)), ((k_u.arg, 1), (m_u.arg, rows)))
  res = UOp.wmma(a_el, b_el, UOp.const((0.0,) * rows, dtypes.float32), WMMA_ARG[0], lanes, tc_upcast_axes=tc_axes).reduce(grp, half, arg=(Ops.ADD, 0))
  kname = f"linear_{QUANT_NAMES[ggml_type]}_f16_wmma" if isinstance(ggml_type, int) else "linear_quant_f16_wmma"
  return UOp(Ops.STORE, src=(out[(tb * m_tiles + mt_u) * 16 + (lg * rows + m_u if kgroups > 1 else m_u * 2 + lg), output], res.cast(out.dtype))).end(
    k_u, m_u, mt_u, tb, ob, lane).sink(arg=KernelInfo(name=kname, optimized=True))

# ******** RDNA3 Single-Buffered-B 2D FP16 WMMA (dense + MoE shared quant load/dequant) ********

_R3_B_STRIDES = {Q4_K: 6, Q5_K: 10, Q6_K: 10, Q2_K: 10, IQ4_XS: 6, IQ4_NL: 5, Q8_0: 9, MXFP4: 5, NVFP4: 5, IQ3_XXS: 4, IQ3_S: 6, IQ2_S: 5, IQ1_S: 3}

def _r3_load_b_q(q:int, rq:UOp, gn:UOp, gbg:UOp, in_features:UOp, e_off:int|UOp=0) -> list[UOp]:
  tw = QUANT_SIZES[q] // rq.dtype.itemsize
  ow = (in_features // 256) * tw
  if q in (Q4_K, Q5_K):
    sub, base = gbg % 8, e_off + (gn * (in_features // 256) + gbg // 8) * (36 if q == Q4_K else 44)
    ds0, dm0, ds1, dm1 = _q4k_pair_scales(_v4(_amd_load(rq[base], 4)), sub // 2)
    qh_v = _v4(_amd_load(rq[base + 4 + (sub & 1) * 4], 4)) if q == Q5_K else []
    return _v4(_amd_load(rq[base + (4 if q == Q4_K else 12) + (sub // 2) * 8 + (sub & 1) * 4], 4)) + qh_v + [
      _cvt_pk_f16(ds0, -dm0), _cvt_pk_f16(ds1, -dm1)]
  if q == Q6_K:
    sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * 105
    ql_b, qh_b = base + (sub // 4) * 32 + (sub % 2) * 16, base + 64 + (sub // 4) * 16
    ql_sh, qh_sh = _sh((sub % 4 // 2) * 4), _sh((sub % 4) * 2)
    ql = _v4(_amd_load(rq[ql_b], 8).bitcast(dtypes.uint32)) + _v4(_amd_load(rq[ql_b + 8], 8).bitcast(dtypes.uint32))
    qh = _v4(_amd_load(rq[qh_b], 8).bitcast(dtypes.uint32)) + _v4(_amd_load(rq[qh_b + 8], 8).bitcast(dtypes.uint32))
    return [((ql[j] >> ql_sh) & 0x0f0f0f0f) | (((qh[j] >> qh_sh) & 0x03030303) << 4) for j in range(8)] + [
      rq[base + 96 + sub].load().cast(dtypes.uint32), rq[base + 104].load().cast(dtypes.uint32)]
  if q == Q2_K:
    sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * 42
    return (_v4(_amd_load(rq[base + 8 + (sub // 4) * 16], 8).bitcast(dtypes.uint32)) +
            _v4(_amd_load(rq[base + 16 + (sub // 4) * 16], 8).bitcast(dtypes.uint32)) +
            [rq[base + sub].load().cast(dtypes.uint32), _amd_load(rq[base + 40], 2).bitcast(dtypes.uint32)[0]])
  if q == Q8_0:
    wb = e_off + (gn * (in_features // 32) + gbg) * 17
    return _v4(_amd_load(rq[wb + 1], 8).bitcast(dtypes.uint32)) + _v4(_amd_load(rq[wb + 9], 8).bitcast(dtypes.uint32)) + [
      rq[wb].load().cast(dtypes.uint32)]
  if q == MXFP4:
    wb = e_off + (gn * (in_features // 32) + gbg) * 17
    return _v4(_amd_load(rq[wb + 1], 16).bitcast(dtypes.uint32)) + [rq[wb].load().cast(dtypes.uint32)]
  if q == NVFP4:
    wb, h64 = e_off + (gn * (in_features // 64) + gbg // 2) * 9, gbg % 2
    return _v4(_amd_load(rq[wb + 1 + h64 * 4], 4)) + [rq[wb].load()]
  if q == IQ4_XS:
    sub, base = gbg % 8, e_off + (gn * (in_features // 256) + gbg // 8) * 34
    hdr = _amd_load(rq[base], 2)
    return _v4(_amd_load(rq[base + 2 + sub * 4], 4)) + [hdr[0], hdr[1]]
  if q == IQ4_NL:
    wb = e_off + (gn * (in_features // 32) + gbg) * 9
    return _v4(_amd_load(rq[wb + 1], 8).bitcast(dtypes.uint32)) + [rq[wb].load().cast(dtypes.uint32)]
  if q == IQ3_XXS:
    sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * tw
    qs = _amd_load(rq[base + 1 + sub * 4], 4).bitcast(dtypes.uint32)
    return [qs[0], qs[1], _amd_load(rq[base + 33 + sub * 2], 2).bitcast(dtypes.uint32)[0], rq[base].load().cast(dtypes.uint32)]
  if q == IQ3_S:
    sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * tw
    qs = _amd_load(rq[base + 1 + sub * 4], 4).bitcast(dtypes.uint32)
    return [qs[0], qs[1], _amd_load(rq[base + 37 + sub * 2], 2).bitcast(dtypes.uint32)[0],
            rq[base + 33 + sub // 2].load().cast(dtypes.uint32),
            rq[base + 53 + sub // 4].load().cast(dtypes.uint32), rq[base].load().cast(dtypes.uint32)]
  if q == IQ2_S:
    sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * tw
    return [_amd_load(rq[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0],
            _amd_load(rq[base + 17 + sub * 2], 2).bitcast(dtypes.uint32)[0],
            rq[base + 33 + sub // 2].load().cast(dtypes.uint32),
            rq[base + 37 + sub // 2].load().cast(dtypes.uint32), rq[base].load().cast(dtypes.uint32)]
  sub, base = gbg % 8, e_off + gn * ow + (gbg // 8) * tw  # IQ1_S
  return [_amd_load(rq[base + 1 + sub * 2], 2).bitcast(dtypes.uint32)[0],
          rq[base + 17 + sub].load().cast(dtypes.uint32), rq[base].load().cast(dtypes.uint32)]

def _r3_dequant_b_q(q:int, rq:UOp, reg:UOp, bi:UOp, gn:UOp, gbg:UOp, in_features:UOp, td:UOp, rid:int,
                    grid:UOp|None=None, exact_q:UOp|None=None, fast_h2:bool=False) -> UOp:
  c64, c80, slo, shi = (UOp.const(v, dtypes.uint32) for v in (0x64006400, 0x80808080, 0x05010500, 0x05030502))
  n1152 = UOp.const(0xe480e480, dtypes.uint32).reshape((1,)).bitcast(dtypes.half)
  n1024 = UOp.const(0xe400e400, dtypes.uint32).reshape((1,)).bitcast(dtypes.half)
  if q in (Q4_K, Q5_K):
    sub_q, m_r, j_r = gbg % 8, UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    sp = reg[bi, (4 if q == Q4_K else 8) + m_r].load()
    ds2, dm2 = _splat_h2(sp), _amd_byte_perm(sp, sp, UOp.const(0x03020302, dtypes.uint32)).reshape((1,)).bitcast(dtypes.half)
    u4 = (reg[bi, j_r].load() >> _sh(m_r * 4)) & 0x0f0f0f0f
    if q == Q5_K: u4 = u4 | (((reg[bi, 4 + j_r].load() >> _sh((sub_q // 2) * 2 + m_r)) & 0x01010101) << 4)
    if fast_h2:
      f0, f1 = ((_amd_byte_perm(c64, u4, sl).reshape((1,)).bitcast(dtypes.half) + n1024) * ds2 + dm2 for sl in (slo, shi))
      return UOp.group(td[m_r, j_r, 0].store(f0), td[m_r, j_r, 1].store(f1)).end(j_r, m_r)
    q4_base = (gn * (in_features // 256) + gbg // 8) * (36 if q == Q4_K else 44)
    ds0_e, dm0_e, ds1_e, dm1_e = _q4k_pair_scales(_v4(_amd_load(rq[q4_base], 4)), sub_q // 2)
    ds_e, ndm_e = m_r.eq(0).where(ds0_e, ds1_e), m_r.eq(0).where(-dm0_e, -dm1_e)
    he = [(((u4 >> (b * 8)) & (31 if q == Q5_K else 15)).float() * ds_e + ndm_e).cast(dtypes.half) for b in range(4)]
    if q == Q5_K or exact_q is None:
      return UOp.group(td[m_r, j_r, 0].store(UOp.stack(he[0], he[1])), td[m_r, j_r, 1].store(UOp.stack(he[2], he[3]))).end(j_r, m_r)
    f0, f1 = ((_amd_byte_perm(c64, u4, sl).reshape((1,)).bitcast(dtypes.half) + n1024) * ds2 + dm2 for sl in (slo, shi))
    return UOp.group(td[m_r, j_r, 0].store(exact_q.where(UOp.stack(he[0], he[1]), f0)),
                     td[m_r, j_r, 1].store(exact_q.where(UOp.stack(he[2], he[3]), f1))).end(j_r, m_r)
  if q == Q6_K:
    sc_w, d_f = reg[bi, 8].load(), _half(reg[bi, 9].load())
    s0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_f
    s1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_f
    k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    sc_e, u = k_r.eq(0).where(s0, s1), reg[bi, k_r * 4 + j_r].load()
    if fast_h2:
      n1056 = UOp.const(0xe420e420, dtypes.uint32).reshape((1,)).bitcast(dtypes.half)
      sc2 = _splat_f_h2(sc_e)
      f0, f1 = ((_amd_byte_perm(c64, u, sl).reshape((1,)).bitcast(dtypes.half) + n1056) * sc2 for sl in (slo, shi))
      return UOp.group(td[k_r, j_r, 0].store(f0), td[k_r, j_r, 1].store(f1)).end(j_r, k_r)
    he = [((((u >> (b * 8)) & 63).cast(dtypes.int32) - 32).float() * sc_e).cast(dtypes.half) for b in range(4)]
    return UOp.group(td[k_r, j_r, 0].store(UOp.stack(he[0], he[1])), td[k_r, j_r, 1].store(UOp.stack(he[2], he[3]))).end(j_r, k_r)
  if q == Q2_K:
    sub, sc_w, dm = gbg % 8, reg[bi, 8].load(), reg[bi, 9].load()
    dh, dmh, sc0, sc1 = _half(dm & 0xffff), _half(dm >> 16), sc_w & 255, (sc_w >> 8) & 255
    ds0, ndm0, ds1, ndm1 = (sc0 & 15).float() * dh, -(sc0 >> 4).float() * dmh, (sc1 & 15).float() * dh, -(sc1 >> 4).float() * dmh
    sh, k_r, j_r = _sh((sub % 4) * 2), UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    ds_e, ndm_e, u = k_r.eq(0).where(ds0, ds1), k_r.eq(0).where(ndm0, ndm1), (reg[bi, k_r * 4 + j_r].load() >> sh) & 0x03030303
    if fast_h2:
      ds2, dm2 = _splat_f_h2(ds_e), _splat_f_h2(ndm_e)
      f0, f1 = ((_amd_byte_perm(c64, u, sl).reshape((1,)).bitcast(dtypes.half) + n1024) * ds2 + dm2 for sl in (slo, shi))
      return UOp.group(td[k_r, j_r, 0].store(f0), td[k_r, j_r, 1].store(f1)).end(j_r, k_r)
    he = [(((u >> (b * 8)) & 3).float() * ds_e + ndm_e).cast(dtypes.half) for b in range(4)]
    return UOp.group(td[k_r, j_r, 0].store(UOp.stack(he[0], he[1])), td[k_r, j_r, 1].store(UOp.stack(he[2], he[3]))).end(j_r, k_r)
  if q == NVFP4:
    h64, sc_w = gbg % 2, reg[bi, 4].load()
    s0, s1 = _ue4m3_halved((sc_w >> _sh(h64 * 16)) & 255), _ue4m3_halved((sc_w >> _sh(h64 * 16 + 8)) & 255)
    c_lo, c_hi, z_u = UOp.const(0x42403c00, dtypes.uint32), UOp.const(0x4a484644, dtypes.uint32), UOp.const(0, dtypes.uint32)
    p0, p1 = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32)
    k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    sc2, pw = _splat_f_h2(k_r.eq(0).where(s0, s1)), reg[bi, k_r * 2 + (j_r % 2)].load() >> _sh((j_r // 2) * 4)
    fpb = _amd_byte_perm(c_hi, c_lo, pw & 0x07070707) | ((pw & 0x08080808) << 4)
    return UOp.group(td[k_r, j_r, 0].store(_amd_byte_perm(fpb, z_u, p0).reshape((1,)).bitcast(dtypes.half) * sc2),
                     td[k_r, j_r, 1].store(_amd_byte_perm(fpb, z_u, p1).reshape((1,)).bitcast(dtypes.half) * sc2)).end(j_r, k_r)
  if q in (IQ4_XS, IQ4_NL):
    if q == IQ4_XS:
      sub, h0, h1 = gbg % 8, reg[bi, 4].load(), reg[bi, 5].load()
      sc_f = _half(h0) * ((((h1 >> _sh(4 * sub)) & 15) | (((h0 >> _sh(16 + 2 * sub)) & 3) << 4)).cast(dtypes.int32) - 32).float()
    else: sc_f = _half(reg[bi, 4].load())
    k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    ux_u = _nibble_lut(reg[bi, j_r].load(), _sh(k_r * 4), IQ4NL_U8_LUT)
    if fast_h2:
      sc2 = _splat_f_h2(sc_f)
      f0, f1 = ((_amd_byte_perm(c64, ux_u, sl).reshape((1,)).bitcast(dtypes.half) + n1152) * sc2 for sl in (slo, shi))
      return UOp.group(td[k_r, j_r, 0].store(f0), td[k_r, j_r, 1].store(f1)).end(j_r, k_r)
    c4b, zf = UOp.const(0x4b000000, dtypes.uint32), UOp.const(-8388736.0, dtypes.float32)
    hs = [((_amd_byte_perm(c4b, ux_u, UOp.const(0x07060500 + b, dtypes.uint32)).bitcast(dtypes.float32) + zf) * sc_f).cast(dtypes.half)
          for b in range(4)]
    return UOp.group(td[k_r, j_r, 0].store(UOp.stack(hs[0], hs[1])), td[k_r, j_r, 1].store(UOp.stack(hs[2], hs[3]))).end(j_r, k_r)
  if q == Q8_0:
    sc2, k_r, j_r = _splat_h2(reg[bi, 8].load()), UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    w = reg[bi, k_r * 4 + j_r].load() ^ c80
    h0, h1 = ((_amd_byte_perm(c64, w, sl).reshape((1,)).bitcast(dtypes.half) + n1152) * sc2 for sl in (slo, shi))
    return UOp.group(td[k_r, j_r, 0].store(h0), td[k_r, j_r, 1].store(h1)).end(j_r, k_r)
  if q == MXFP4:
    e = reg[bi, 4].load()
    small = e < 116
    c_lo = small.where(UOp.const(0x26242000, dtypes.uint32), UOp.const(0x36343000, dtypes.uint32))
    c_hi = small.where(UOp.const(0x2e2c2a28, dtypes.uint32), UOp.const(0x3e3c3a38, dtypes.uint32))
    sc2, z_u = _splat_f_h2(_e8m0_halved(e + small.where(UOp.const(7, dtypes.uint32), UOp.const(3, dtypes.uint32)))), UOp.const(0, dtypes.uint32)
    p0, p1 = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32)
    k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    pw = reg[bi, j_r].load() >> _sh(k_r * 4)
    fpb = _amd_byte_perm(c_hi, c_lo, pw & 0x07070707) | ((pw & 0x08080808) << 4)
    return UOp.group(td[k_r, j_r, 0].store(_amd_byte_perm(fpb, z_u, p0).reshape((1,)).bitcast(dtypes.half) * sc2),
                     td[k_r, j_r, 1].store(_amd_byte_perm(fpb, z_u, p1).reshape((1,)).bitcast(dtypes.half) * sc2)).end(j_r, k_r)
  assert grid is not None and exact_q is not None
  if q == IQ3_XXS:
    sc_w, d_u = reg[bi, 2].load(), reg[bi, 3].load()
    sc_f = _half(d_u) * ((sc_w >> 28).float() + 0.5) * 32.0
    sc2, k_r, p_r, m_r = _splat_f_h2(sc_f), UOp.range(2, rid + 1), UOp.range(2, rid + 2), UOp.range(2, rid + 3)
    qw = reg[bi, k_r].load()
    sgn = _iq_even_signs((sc_w >> _sh((k_r * 2 + p_r) * 7)) & 127)
    g_idx, s4 = (qw >> _sh((p_r * 2 + m_r) * 8)) & 255, sgn >> _sh(m_r * 4)
    g0, g1 = grid[g_idx * 2].load() ^ _sign_h2(s4), grid[g_idx * 2 + 1].load() ^ _sign_h2(s4 >> 2)
    h0, h1 = g0.reshape((1,)).bitcast(dtypes.half), g1.reshape((1,)).bitcast(dtypes.half)
    e0 = UOp.stack((h0[0].float() * sc_f).cast(dtypes.half), (h0[1].float() * sc_f).cast(dtypes.half))
    e1 = UOp.stack((h1[0].float() * sc_f).cast(dtypes.half), (h1[1].float() * sc_f).cast(dtypes.half))
    return UOp.group(td[k_r, p_r * 2 + m_r, 0].store(exact_q.where(e0, h0 * sc2)),
                     td[k_r, p_r * 2 + m_r, 1].store(exact_q.where(e1, h1 * sc2))).end(m_r, p_r, k_r)
  if q == IQ3_S:
    sub, sg_w, qh_w, sc_w, d_u = gbg % 8, reg[bi, 2].load(), reg[bi, 3].load(), reg[bi, 4].load(), reg[bi, 5].load()
    qh = (qh_w >> _sh((sub & 1) * 8)) & 255
    sc_f = _half(d_u) * (1 + 2 * ((sc_w >> _sh((sub & 3) * 4)) & 15)).float()
    sc2, k_r, j_r = _splat_f_h2(sc_f), UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    qw, j8 = reg[bi, k_r].load(), k_r * 4 + j_r
    g_idx, s4 = ((qw >> _sh(j_r * 8)) & 255) | (((qh >> _sh(j8)) & 1) << 8), sg_w >> _sh(j8 * 4)
    g0, g1 = grid[g_idx * 2].load() ^ _sign_h2(s4), grid[g_idx * 2 + 1].load() ^ _sign_h2(s4 >> 2)
    h0, h1 = g0.reshape((1,)).bitcast(dtypes.half), g1.reshape((1,)).bitcast(dtypes.half)
    e0 = UOp.stack((h0[0].float() * sc_f).cast(dtypes.half), (h0[1].float() * sc_f).cast(dtypes.half))
    e1 = UOp.stack((h1[0].float() * sc_f).cast(dtypes.half), (h1[1].float() * sc_f).cast(dtypes.half))
    return UOp.group(td[k_r, j_r, 0].store(exact_q.where(e0, h0 * sc2)),
                     td[k_r, j_r, 1].store(exact_q.where(e1, h1 * sc2))).end(j_r, k_r)
  if q == IQ2_S:
    sub, q_w, s_w, qh_w, sc_w, d_u = gbg % 8, reg[bi, 0].load(), reg[bi, 1].load(), reg[bi, 2].load(), reg[bi, 3].load(), reg[bi, 4].load()
    qh, sc_b, d_b = (qh_w >> _sh((sub & 1) * 8)) & 255, (sc_w >> _sh((sub & 1) * 8)) & 255, _half(d_u) * 0.25
    sf0, sf1 = ((sc_b & 15).float() + 0.5) * d_b, (((sc_b >> 4) & 15).float() + 0.5) * d_b
    z32, sel01, sel23 = UOp.const(0, dtypes.uint32), UOp.const(0x05010400, dtypes.uint32), UOp.const(0x07030602, dtypes.uint32)
    k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
    j8 = k_r * 4 + j_r
    p, k2, sc_f = j8 // 2, j8 % 2, k_r.eq(0).where(sf0, sf1)
    sc2 = _splat_f_h2(sc_f)
    gw = grid[(((q_w >> _sh(p * 8)) & 255) | (((qh >> _sh(2 * p)) & 3) << 8)) * 2 + k2].load()
    s4, sel = ((s_w >> _sh(p * 8)) & 255) >> _sh(k2 * 4), (gw >> 4) & 0x03030303
    hi_b, lo_b = _amd_byte_perm(z32, UOp.const(0x00514e48, dtypes.uint32), sel), _amd_byte_perm(z32, UOp.const(0x00604000, dtypes.uint32), sel)
    h0 = (_amd_byte_perm(hi_b, lo_b, sel01) ^ _sign_h2(s4)).reshape((1,)).bitcast(dtypes.half)
    h1 = (_amd_byte_perm(hi_b, lo_b, sel23) ^ _sign_h2(s4 >> 2)).reshape((1,)).bitcast(dtypes.half)
    e0 = UOp.stack((h0[0].float() * sc_f).cast(dtypes.half), (h0[1].float() * sc_f).cast(dtypes.half))
    e1 = UOp.stack((h1[0].float() * sc_f).cast(dtypes.half), (h1[1].float() * sc_f).cast(dtypes.half))
    return UOp.group(td[k_r, j_r, 0].store(exact_q.where(e0, h0 * sc2)),
                     td[k_r, j_r, 1].store(exact_q.where(e1, h1 * sc2))).end(j_r, k_r)
  qs_w, qh_u, d_u = reg[bi, 0].load(), reg[bi, 1].load(), reg[bi, 2].load()  # IQ1_S
  sc_f = (((qh_u >> 12) & 7) * 2 + 1).float() * _half(d_u)
  sc2, is_p, z32 = _splat_f_h2(sc_f), (qh_u >> 15).eq(0), UOp.const(0, dtypes.uint32)
  hi_t = is_p.where(UOp.const(0xbb003c30, dtypes.uint32), UOp.const(0xbc003bb0, dtypes.uint32))
  lo_t = is_p.where(UOp.const(0x00008000, dtypes.uint32), UOp.const(0x80000000, dtypes.uint32))
  sel01, sel23 = UOp.const(0x05010400, dtypes.uint32), UOp.const(0x07030602, dtypes.uint32)
  k_r, j_r = UOp.range(2, rid + 1), UOp.range(4, rid + 2)
  j8 = k_r * 4 + j_r
  p, k = j8 // 2, j8 % 2
  sel = grid[(((qs_w >> _sh(p * 8)) & 255) | (((qh_u >> _sh(3 * p)) & 7) << 8)) * 2 + k].load() & 0x03030303
  hi_b, lo_b = _amd_byte_perm(z32, hi_t, sel), _amd_byte_perm(z32, lo_t, sel)
  h0 = _amd_byte_perm(hi_b, lo_b, sel01).reshape((1,)).bitcast(dtypes.half)
  h1 = _amd_byte_perm(hi_b, lo_b, sel23).reshape((1,)).bitcast(dtypes.half)
  e0 = UOp.stack((h0[0].float() * sc_f).cast(dtypes.half), (h0[1].float() * sc_f).cast(dtypes.half))
  e1 = UOp.stack((h1[0].float() * sc_f).cast(dtypes.half), (h1[1].float() * sc_f).cast(dtypes.half))
  return UOp.group(td[k_r, j_r, 0].store(exact_q.where(e0, h0 * sc2)),
                   td[k_r, j_r, 1].store(exact_q.where(e1, h1 * sc2))).end(j_r, k_r)

@functools.cache
def _rdna3_gemm_2d_kernel(out:UOp, raw:UOp, x:UOp, *grids:UOp, m_blks:UOp, n_blks:UOp, wm:UOp, wn:UOp, tm:UOp, tn:UOp,
                          bk:UOp, out_features:UOp, in_features:UOp, ggml_type:int|UOp, wk:int|UOp=1) -> UOp:
  qts = (ggml_type,) if isinstance(ggml_type, int) else tuple(QUANT_NAMES)
  bm, bn, waves = wm * tm * 16, wn * tn * 16, wm * wn * wk
  threads, k_groups, k8_cnt, k16_cnt = waves * 32, bk // 32, bk // 8, bk // 16
  k16_pw = k16_cnt // wk
  b_total, total_kt = bn * k_groups, (in_features // bk).maximum(1)
  b_iters, swz_m = (b_total + threads - 1) // threads, (k8_cnt - 1).minimum(7)
  x_u32 = x.flatten().bitcast(dtypes.uint32)
  gid = UOp.range(m_blks * n_blks, 0, AxisType.GLOBAL)
  swz = (m_blks % 4).eq(0).where(4, (m_blks % 2).eq(0).where(2, 1))
  grp, in_grp = gid // (swz * n_blks), gid % (swz * n_blks)
  block_m, block_n = grp * swz + in_grp % swz, in_grp // swz
  lane, wave = UOp.range(32, -1, AxisType.WARP), UOp.range(waves, 2, AxisType.LOCAL)
  tid, col, lg, wave_k, wave_mn = wave * 32 + lane, lane % 16, lane // 16, wave % wk, wave // wk
  wave_m, wave_n = wave_mn // wn, wave_mn % wn
  grid = _load_grid_lds(grids[0], ggml_type, tid, threads, expand_iq3s=True) if grids else None
  b_elems = bn * k8_cnt * 8
  has_wk = wk > 1 if isinstance(wk, UOp) else UOp.const(wk > 1, dtypes.bool)
  red_f32_elems = has_wk.where(wm * wn * wk * tm * tn * 256, 0)
  b_all_halves = b_elems.maximum(2 * red_f32_elems)
  B_lds_raw = UOp.alloc((b_all_halves,), dtypes.half, addrspace=AddrSpace.LOCAL)
  B_lds = B_lds_raw[:b_elems].reshape(1, bn, k8_cnt, 8)
  B_h2, acc = B_lds.reshape(1, bn, k8_cnt, 4, 2), UOp.alloc((tm, tn, 8), dtypes.float32, addrspace=AddrSpace.REG)
  acc, exact_q = acc.after(acc.store(acc.const_like(0.0))), out_features < 32
  b_reg_p = {q: UOp.alloc((b_iters, _R3_B_STRIDES[q]), dtypes.uint32, addrspace=AddrSpace.REG) for q in qts if q in _R3_FAST_B_QUANTS}

  def load_b_reg_q(q:int, kt:UOp, dep:tuple[UOp, ...], rid:int) -> tuple[UOp, ...]:
    if q not in _R3_FAST_B_QUANTS: return ()
    buf, bi = b_reg_p[q], UOp.range(b_iters, rid)
    bp = (tid + bi * threads).minimum(b_total - 1)
    gn = (block_n * bn + bp // k_groups).minimum(out_features - 1)
    gbg = (kt * k_groups + bp % k_groups).minimum(in_features // 32 - 1)
    vs = _r3_load_b_q(q, _qraw(raw, q), gn, gbg, in_features)
    return (UOp.group(*(buf.after(*dep)[bi, j].store(vs[j]) for j in range(_R3_B_STRIDES[q]))).end(bi),)

  def store_b_lds(buf_i:UOp, br_map:dict[int, tuple[UOp, ...]], kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    fast_qts, slow_qts = [q for q in qts if q in _R3_FAST_B_QUANTS], [q for q in qts if q not in _R3_FAST_B_QUANTS]
    def run_fast() -> UOp:
      bi = UOp.range(b_iters, rid)
      bp_raw = tid + bi * threads
      ok, bp = bp_raw < b_total, bp_raw.minimum(b_total - 1)
      bn_i, bg = bp // k_groups, bp % k_groups
      bn_v, gn, gbg = bn_i.valid(ok), (block_n * bn + bn_i).minimum(out_features - 1), (kt * k_groups + bg).minimum(in_features // 32 - 1)
      dst = B_h2.after(*dep)[buf_i]
      tmp_h2 = UOp.alloc((2, 4, 2, 2), dtypes.half, addrspace=AddrSpace.REG)
      td = tmp_h2.after(*dep, bi)
      t_r = tmp_h2.after(_qswitch(ggml_type, [
        (q, _r3_dequant_b_q(q, _qraw(raw, q), b_reg_p[q].after(br_map[q][0]), bi, gn, gbg, in_features, td, rid, grid=grid, exact_q=exact_q))
        for q in fast_qts]))
      ki_r, ji_r = UOp.range(2, rid + 4), UOp.range(4, rid + 5)
      is_q4 = (ggml_type in (Q4_K, Q5_K)) if isinstance(ggml_type, int) else (ggml_type.eq(Q4_K) | ggml_type.eq(Q5_K))
      bk_v = ((bg // 2) * 4 + ki_r * 2 + (bg % 2)) if is_q4 is True else ((bg * 2 + ki_r) if is_q4 is False else
              is_q4.where((bg // 2) * 4 + ki_r * 2 + (bg % 2), bg * 2 + ki_r))
      return UOp.group(*(dst[bn_v, (bk_v * 2 + (ji_r // 2)) ^ (bn_i & swz_m), (ji_r % 2) * 2 + p].store(t_r[ki_r, ji_r, p])
                         for p in (0, 1))).end(ji_r, ki_r, bi)
    def run_slow_all() -> UOp:
      bi = UOp.range(b_iters, rid)
      bp_raw = tid + bi * threads
      ok, bp = bp_raw < b_total, bp_raw.minimum(b_total - 1)
      bn_i, bg = bp // k_groups, bp % k_groups
      bn_v, gn, gbg = bn_i.valid(ok), (block_n * bn + bn_i).minimum(out_features - 1), (kt * k_groups + bg).minimum(in_features // 32 - 1)
      sb_idx = gn * (in_features // GGML_BLOCK_SIZE) + gbg // 8
      B_dst, k16, k_u = B_lds.after(*dep)[buf_i], UOp.range(2, rid + 1), UOp.range(16, rid + 2)
      def slow_val(q:int) -> UOp:
        rq = _qraw(raw, q)
        if q in SMALL_BLOCK_QUANTS:
          g, bw = SMALL_BLOCK_QUANTS[q]
          base, sub = (gn * (in_features // (32 * g)) + gbg // g) * bw, gbg % g if g > 1 else UOp.const(0, dtypes.weakint)
        else: base, sub = sb_idx * (QUANT_SIZES[q] // rq.dtype.itemsize), gbg % 8
        v = _make_wmma_dequant(rq, q, UOp.const(0, dtypes.weakint), 1, k_u, grid if q in _WMMA_TBL_QUANTS else None)(base, sub, k16)
        assert isinstance(v, UOp)
        return v
      val = _qswitch(ggml_type, [(q, slow_val(q)) for q in slow_qts])
      return B_dst[bn_v, (bg * 4 + k16 * 2 + k_u // 8) ^ (bn_i & swz_m), k_u % 8].store(val).end(k_u, k16, bi)
    if not slow_qts: return run_fast()
    if not fast_qts: return run_slow_all()
    assert isinstance(ggml_type, UOp)
    is_fast = functools.reduce(lambda a, b: a | b, (ggml_type.eq(q) for q in fast_qts))
    return UOp(Ops.WHERE, src=(is_fast, run_fast(), run_slow_all()))

  def compute_slice(kt_cur:UOp, B_r:UOp, acc_in:UOp, kk_start:int|UOp, kk_cnt:UOp, rid:int) -> UOp:
    n_sl = (kk_cnt // 2).maximum(1)
    sl_r, kk_r, tm_r, tn_r = UOp.range(n_sl, rid + 3), UOp.range(kk_cnt // n_sl, rid), UOp.range(tm, rid + 1), UOp.range(tn, rid + 2)
    kk_loc = (kk_start + sl_r * (kk_cnt // n_sl) + kk_r) if not (isinstance(kk_start, int) and kk_start == 0) else (sl_r * (kk_cnt // n_sl) + kk_r)
    kk = has_wk.where(wave_k * k16_pw + kk_loc, kk_loc)
    mr, nr = (block_m * bm + (wave_m * tm + tm_r) * 16 + col).minimum(x.shape[0] - 1), (wave_n * tn + tn_r) * 16 + col
    a_off = (mr * (in_features // 2) + kt_cur * (bk // 2) + kk * 8).minimum(x.shape[0] * (in_features // 2) - 8)
    a_f = _amd_load(x_u32[a_off], 4).cat(_amd_load(x_u32[a_off + 4], 4)).bitcast(dtypes.half)
    b_f = B_r[nr, (kk * 2) ^ (nr & swz_m)].cat(B_r[nr, (kk * 2 + 1) ^ (nr & swz_m)])
    w = acc[tm_r, tn_r].store(UOp.wmma(a_f, b_f, acc_in.after(sl_r, kk_r)[tm_r, tn_r], *WMMA_ARG)).end(tn_r, tm_r, kk_r)
    is_q4k = ggml_type.eq(Q4_K) if isinstance(ggml_type, UOp) else UOp.const(ggml_type == Q4_K, dtypes.bool)
    r_pin = UOp.range(((bk >= 128) | is_q4k).cast(dtypes.weakint), rid + 6)
    ti, tj = UOp.range(tm, rid + 4), UOp.range(tn, rid + 5)
    return acc[ti, tj, 7].store(_pin_f32(acc.after(w, r_pin)[ti, tj, 7].load(), w)).end(tj, ti, r_pin, sl_r)

  # Single-buffered B_lds + 1-stage register prefetch + lgkmcnt(0) RDNA3 barrier (0% bank conflicts!)
  fast_r3 = [q for q in qts if q in _R3_FAST_B_QUANTS]
  is_fast_r3 = UOp.const(ggml_type in _R3_FAST_B_QUANTS, dtypes.bool) if isinstance(ggml_type, int) else functools.reduce(
    lambda a, b: a | b, (ggml_type.eq(q) for q in fast_r3))
  def _load_b_all(kt_v:UOp, dep:tuple[UOp, ...], rid:int, r_id:int) -> UOp:
    rf = UOp.range(is_fast_r3.cast(dtypes.weakint), r_id)
    return _qswitch(ggml_type, [(q, load_b_reg_q(q, kt_v, (*dep, rf), rid)[0]) for q in fast_r3]).end(rf)
  sink_r3 = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  s0_r3 = sink_r3[0].store(UOp.const(0, dtypes.int32))
  def _r3b(*deps:UOp, bid:int=0) -> UOp:
    v = sink_r3.after(*deps)[0].load()
    return sink_r3.after(*deps)[0].store(_nat(
      f'({{{{ int _x = ({{0}}); __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory"); __builtin_amdgcn_s_barrier(); _x ^ {bid}; }}}})',
      dtypes.int32, v, inline=False))
  pre_ld = _load_b_all(UOp.const(0, dtypes.weakint), (s0_r3,), 25, 24)
  kt = UOp.range(total_kt, 10)
  br_prev: dict[int, tuple[UOp, ...]] = {q: (UOp.group(pre_ld, kt),) for q in fast_r3}
  st_cur = _r3b(store_b_lds(UOp.const(0, dtypes.weakint), br_prev, kt, (pre_ld, kt), 44), bid=1)
  r_ld = UOp.range((kt + 1 < total_kt).cast(dtypes.weakint), 11)
  ld_nxt = _load_b_all((kt + 1).minimum(total_kt - 1), (st_cur, kt, r_ld), 30, 29).end(r_ld)
  pb = compute_slice(kt, B_lds.after(st_cur, kt)[0], acc.after(st_cur, kt), 0, k16_pw, 34)
  done = _r3b(pb, ld_nxt, bid=2).end(kt)
  r_w1 = UOp.range(has_wk.logical_not().cast(dtypes.weakint), 193)
  tm_o1, tn_o1, e_o1 = UOp.range(tm, 190), UOp.range(tn, 191), UOp.range(8, 192, AxisType.UPCAST)
  om1_raw = block_m * bm + (wave_m * tm + tm_o1) * 16 + e_o1 * 2 + lg
  om1 = om1_raw.minimum(out.shape[0] - 1)
  on1 = (block_n * bn + (wave_n * tn + tn_o1) * 16 + col).minimum(out_features - 1)
  st_w1 = out[om1.valid(has_wk.logical_not() & (om1_raw < out.shape[0])), on1].store(
    acc.after(done, r_w1)[tm_o1, tn_o1, e_o1].load().cast(out.dtype)).end(e_o1, tn_o1, tm_o1, r_w1)
  r_wk = UOp.range(has_wk.cast(dtypes.weakint), 194)
  red_lds = B_lds_raw.after(done, r_wk).bitcast(dtypes.float32)
  def red_idx(wk_i, ti, tj, e): return (((((wave_mn * wk + wk_i) * tm + ti) * tn + tj) * 32 + lane) * 8 + e)
  tm_s, tn_s, e_s = UOp.range(tm, 180), UOp.range(tn, 181), UOp.range(8, 182, AxisType.UPCAST)
  red_st = red_lds[red_idx(wave_k, tm_s, tn_s, e_s).valid(has_wk)].store(acc.after(done, r_wk)[tm_s, tn_s, e_s].load()).end(e_s, tn_s, tm_s).barrier()
  red_r = red_lds.after(red_st)
  tm_o, tn_o, e_o, k_w = UOp.range(tm, 195), UOp.range(tn, 196), UOp.range(8, 197, AxisType.UPCAST), UOp.range(wk, 185)
  om_raw = block_m * bm + (wave_m * tm + tm_o) * 16 + e_o * 2 + lg
  om = om_raw.minimum(out.shape[0] - 1)
  on = (block_n * bn + (wave_n * tn + tn_o) * 16 + col).minimum(out_features - 1)
  tot = red_r[red_idx(k_w, tm_o, tn_o, e_o)].load().reduce(k_w, arg=(Ops.ADD, 0))
  st_wk = out[om.valid(has_wk & wave_k.eq(0) & (om_raw < out.shape[0])), on].store(tot.cast(out.dtype)).end(e_o, tn_o, tm_o, r_wk)
  kname = f"linear_{QUANT_NAMES[ggml_type]}_f16_wmma" if isinstance(ggml_type, int) else "linear_quant_f16_wmma"
  return UOp.group(st_w1, st_wk).end(wave, lane, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

# ******** RDNA4 Direct-FP16 Zero-LDS Split-K (M<64 & N<2048) + OTF FP8 2D WMMA ********

def _cvt_pk_fp8(a:UOp, b:UOp, old:UOp, hi:bool) -> UOp:
  return _nat(f"__builtin_amdgcn_cvt_pk_fp8_f32({{0}}, {{1}}, {{2}}, {'true' if hi else 'false'})", dtypes.uint32, a, b, old)
def _pack4_fp8(*fs:UOp) -> UOp: return _cvt_pk_fp8(fs[2], fs[3], _cvt_pk_fp8(fs[0], fs[1], UOp.const(0, dtypes.uint32), False), True)
def _b4_to_fp8(u:UOp, sc:UOp, zero_off:float, add:UOp|float=0.0) -> UOp:
  c4b, zf = UOp.const(0x4b000000, dtypes.uint32), UOp.const(zero_off, dtypes.float32)
  return _pack4_fp8(*((_amd_byte_perm(c4b, u, UOp.const(0x07060500 + b, dtypes.uint32)).bitcast(dtypes.float32) + zf) * sc + add for b in range(4)))
def _pk_max_u16(a:UOp, b:UOp) -> UOp:
  return UOp.native(
    "({{ unsigned int _x = ({0}), _y = ({1}); __builtin_bit_cast(unsigned int, __builtin_elementwise_max("
    "__builtin_bit_cast(unsigned short __attribute__((ext_vector_type(2))), _x), "
    "__builtin_bit_cast(unsigned short __attribute__((ext_vector_type(2))), _y))); }})",
    shape=(), dtype=dtypes.uint32, fmt=True).call(a, b, inline=False)
def _h2x2_to_fp8_pk(u0:UOp, u1:UOp, inv_h2:UOp) -> UOp:
  h2t = "decltype(__builtin_amdgcn_cvt_pkrtz(0.0f, 0.0f))"
  return UOp.native(
    f"({{{{ unsigned int _u0 = ({{0}}), _u1 = ({{1}}), _s = ({{2}}); "
    f"{h2t} _a = __builtin_bit_cast({h2t}, _u0) * __builtin_bit_cast({h2t}, _s); "
    f"{h2t} _b = __builtin_bit_cast({h2t}, _u1) * __builtin_bit_cast({h2t}, _s); "
    f"unsigned int _r = __builtin_amdgcn_cvt_pk_fp8_f32((float)_a[0], (float)_a[1], 0u, false); "
    f"__builtin_amdgcn_cvt_pk_fp8_f32((float)_b[0], (float)_b[1], _r, true); }}}})",
    shape=(), dtype=dtypes.uint32, fmt=True).call(u0, u1, inv_h2, inline=True)

@functools.cache
def _rdna4_zlds_f16_kernel(out:UOp, raw:UOp, x:UOp, *grids:UOp, tok:UOp, out_features:UOp, in_features:UOp,
                           ggml_type:int|UOp, waves_k:int|UOp=4, tm:int|UOp=2, tn:int|UOp=2,
                           qtypes:tuple[int, ...]|None=None, valid_tokens:UOp|None=None) -> UOp:
  qts = qtypes if qtypes is not None else ((ggml_type,) if isinstance(ggml_type, int) else tuple(QUANT_NAMES))
  bm, bn = tm * 16, tn * 16
  v_tok = valid_tokens.minimum(tok).maximum(1) if valid_tokens is not None else tok
  m_blks, n_blks, k_sb = (v_tok + bm - 1) // bm, (out_features + bn - 1) // bn, in_features // 256
  raw_u32 = _qraw_u32(raw)
  x_u32, grid = x.flatten().bitcast(dtypes.uint32), grids[0] if grids else None
  gid, lane, wk = UOp.range(m_blks * n_blks, 0, AxisType.GLOBAL), UOp.range(32, -1, AxisType.WARP), UOp.range(waves_k, 2, AxisType.LOCAL)
  block_m, block_n, col, lg = gid // n_blks, gid % n_blks, lane % 16, lane // 16
  acc = UOp.alloc((tm, tn, 8), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.store(acc.const_like(0.0)))
  c64, c4b, c80 = UOp.const(0x64006400, dtypes.uint32), UOp.const(0x4b000000, dtypes.uint32), UOp.const(0x80808080, dtypes.uint32)
  slo, shi = UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  n1152 = UOp.const(0xe480e480, dtypes.uint32).reshape((1,)).bitcast(dtypes.half)
  zf_128, zf_32, zf_0 = UOp.const(-8388736.0, dtypes.float32), UOp.const(-8388640.0, dtypes.float32), UOp.const(-8388608.0, dtypes.float32)
  z_f, z_u = UOp.const(0.0, dtypes.float32), UOp.const(0, dtypes.uint32)
  def _ld(p:UOp, n:int|None=None) -> UOp: return _amd_load(p, n) if n is not None else p.load()
  def _deq_h8(u0:UOp, u1:UOp, sc2:UOp, off_h2:UOp, add2:UOp|None=None) -> UOp:
    res: list[UOp] = []
    for u in (u0, u1):
      f0 = (_amd_byte_perm(c64, u, slo).reshape((1,)).bitcast(dtypes.half) + off_h2) * sc2
      f1 = (_amd_byte_perm(c64, u, shi).reshape((1,)).bitcast(dtypes.half) + off_h2) * sc2
      if add2 is not None: f0, f1 = f0 + add2, f1 + add2
      res += [f0[0], f0[1], f1[0], f1[1]]
    return UOp.stack(*res)
  def _deq_f32_h8(u0:UOp, u1:UOp, sc_f:UOp, zf_v:UOp, add_f:UOp|None=None) -> UOp:
    res: list[UOp] = []
    for u in (u0, u1):
      for b in range(4):
        v = (_amd_byte_perm(c4b, u, UOp.const(0x07060500 + b, dtypes.uint32)).bitcast(dtypes.float32) + zf_v) * sc_f
        res.append((v + add_f if add_f is not None else v).cast(dtypes.half))
    return UOp.stack(*res)
  sb_i = UOp.range(k_sb // waves_k, 10)
  sb = wk + sb_i * waves_k
  # Hoist superblock headers ONCE per (sb_i, tj_h) outside sp_r!
  hdr_u32 = UOp.alloc((tn, 4), dtypes.uint32, addrspace=AddrSpace.REG)
  tj_h = UOp.range(tn, 8)
  gn_h = (block_n * bn + tj_h * 16 + col).minimum(out_features - 1)
  sb_h = gn_h * k_sb + sb
  def _load_hdr(q:int) -> UOp:
    rq = _qraw(raw, q)
    base, hd = sb_h * (QUANT_SIZES[q] // rq.dtype.itemsize), hdr_u32.after(sb_i, tj_h)
    if q in (Q4_K, Q5_K):
      v4 = _ld(raw_u32[base], 4)
      return UOp.group(*(hd[tj_h, k].store(v4[k]) for k in range(4)))
    if q == IQ4_XS:
      v2 = _ld(raw_u32[base], 2)
      return UOp.group(hd[tj_h, 0].store(v2[0]), hd[tj_h, 1].store(v2[1]))
    if q == Q2_K: return hd[tj_h, 0].store(_ld(raw_u32[sb_h * 21 + 20]))
    if q in (Q6_K, Q3_K, IQ3_XXS, IQ3_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S):
      return hd[tj_h, 0].store(_ld(rq[base + (104 if q == Q6_K else 54 if q == Q3_K else 0)]).cast(dtypes.uint32))
    return hd[tj_h, 0].store(z_u)
  hdr_r = hdr_u32.after(_qswitch(ggml_type, [(q, _load_hdr(q)) for q in qts]).end(tj_h))
  sp_r = UOp.range(4, 11)
  k64 = sb * 4 + sp_r
  a_reg = UOp.alloc((2, tm, 2, 8), dtypes.half, addrspace=AddrSpace.REG)
  ma_r, tia_r, k2a_r = UOp.range(2, 12), UOp.range(tm, 13), UOp.range(2, 14)
  a_val = _amd_load(x_u32[(block_m * bm + tia_r * 16 + col).minimum(tok - 1) * (in_features // 2) +
                          k64 * 32 + (ma_r * 2 + k2a_r) * 8 + lg * 4], 4).bitcast(dtypes.half)
  a_r = a_reg.after(a_reg.after(sb_i, sp_r)[ma_r, tia_r, k2a_r].store(a_val).end(k2a_r, tia_r, ma_r))
  tj_r = UOp.range(tn, 15)
  gn = (block_n * bn + tj_r * 16 + col).minimum(out_features - 1)
  sb_blk = gn * k_sb + sb
  b_buf = UOp.alloc((2, 2, 8), dtypes.half, addrspace=AddrSpace.REG)
  def _deq_sp(q:int) -> UOp:
    rq = _qraw(raw, q)
    base, bd = sb_blk * (QUANT_SIZES[q] // rq.dtype.itemsize), b_buf.after(sb_i, sp_r, tj_r, hdr_r)
    if q in (Q4_K, Q5_K):
      ds0, dm0, ds1, dm1 = _q4k_pair_scales([hdr_r[tj_r, k].load() for k in range(4)], sp_r)
      off = 4 if q == Q4_K else 12
      p0, p1 = _ld(raw_u32[base + off + sp_r * 8 + lg * 2], 2), _ld(raw_u32[base + off + sp_r * 8 + 4 + lg * 2], 2)
      hv0 = _ld(raw_u32[base + 4 + lg * 2], 2) if q == Q5_K else None
      hv1 = _ld(raw_u32[base + 8 + lg * 2], 2) if q == Q5_K else None
      sts: list[UOp] = []
      for m_i, ds_v, dm_v in ((0, ds0, -dm0), (1, ds1, -dm1)):
        sh, sub_c = UOp.const(m_i * 4, dtypes.uint32), sp_r * 2 + m_i
        for h_i, p, hv in ((0, p0, hv0), (1, p1, hv1)):
          u0, u1 = (p[0] >> sh) & 0x0f0f0f0f, (p[1] >> sh) & 0x0f0f0f0f
          if hv is not None:
            u0, u1 = u0 | (((hv[0] >> _sh(sub_c)) & 0x01010101) << 4), u1 | (((hv[1] >> _sh(sub_c)) & 0x01010101) << 4)
          sts.append(bd[m_i, h_i].store(_deq_f32_h8(u0, u1, ds_v, zf_0, dm_v)))
      return UOp.group(*sts)
    if q == Q8_0:
      m_r = UOp.range(2, 16)
      wb = base + (sp_r * 2 + m_r) * 17
      sc2 = _splat_h2(_ld(rq[wb]).cast(dtypes.uint32))
      q0, q1 = _ld(rq[wb + 1 + lg * 4], 4).bitcast(dtypes.uint32), _ld(rq[wb + 9 + lg * 4], 4).bitcast(dtypes.uint32)
      return UOp.group(bd[m_r, 0].store(_deq_h8(q0[0] ^ c80, q0[1] ^ c80, sc2, n1152)),
                       bd[m_r, 1].store(_deq_h8(q1[0] ^ c80, q1[1] ^ c80, sc2, n1152))).end(m_r)
    if q == IQ4_XS:
      h0, h1, m_r = hdr_r[tj_r, 0].load(), hdr_r[tj_r, 1].load(), UOp.range(2, 16)
      sub_c = sp_r * 2 + m_r
      sc_f = _half(h0) * ((((h1 >> _sh(4 * sub_c)) & 15) | (((h0 >> _sh(16 + 2 * sub_c)) & 3) << 4)).cast(dtypes.int32) - 32).float()
      p = _ld(raw_u32[base + 2 + sub_c * 4 + lg * 2], 2)
      return UOp.group(*(bd[m_r, h_i].store(_deq_f32_h8(_nibble_lut(p[0], UOp.const(h_i * 4, dtypes.uint32), IQ4NL_U8_LUT),
                                                        _nibble_lut(p[1], UOp.const(h_i * 4, dtypes.uint32), IQ4NL_U8_LUT), sc_f, zf_128))
                         for h_i in (0, 1))).end(m_r)
    if q == IQ4_NL:
      m_r = UOp.range(2, 16)
      wb = base + (sp_r * 2 + m_r) * 9
      sc2, p = _splat_h2(_ld(rq[wb]).cast(dtypes.uint32)), _ld(rq[wb + 1 + lg * 4], 4).bitcast(dtypes.uint32)
      return UOp.group(*(bd[m_r, h_i].store(_deq_h8(_nibble_lut(p[0], UOp.const(h_i * 4, dtypes.uint32), IQ4NL_U8_LUT),
                                                    _nibble_lut(p[1], UOp.const(h_i * 4, dtypes.uint32), IQ4NL_U8_LUT), sc2, n1152))
                         for h_i in (0, 1))).end(m_r)
    if q == MXFP4:
      p0_s, p1_s, m_r = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32), UOp.range(2, 16)
      wb = base + (sp_r * 2 + m_r) * 17
      e = _ld(rq[wb]).cast(dtypes.uint32)
      small = e < 116
      c_lo = small.where(UOp.const(0x26242000, dtypes.uint32), UOp.const(0x36343000, dtypes.uint32))
      c_hi = small.where(UOp.const(0x2e2c2a28, dtypes.uint32), UOp.const(0x3e3c3a38, dtypes.uint32))
      sc2 = _splat_f_h2(_e8m0_halved(e + small.where(UOp.const(7, dtypes.uint32), UOp.const(3, dtypes.uint32))))
      pv = _ld(rq[wb + 1 + lg * 8], 8).bitcast(dtypes.uint32)
      sts_m: list[UOp] = []
      for h_i in (0, 1):
        res_m: list[UOp] = []
        for k in (0, 1):
          pw = (pv[k] >> UOp.const(4, dtypes.uint32)) if h_i else pv[k]
          fpb = _amd_byte_perm(c_hi, c_lo, pw & 0x07070707) | ((pw & 0x08080808) << 4)
          v0 = _amd_byte_perm(fpb, z_u, p0_s).reshape((1,)).bitcast(dtypes.half) * sc2
          v1 = _amd_byte_perm(fpb, z_u, p1_s).reshape((1,)).bitcast(dtypes.half) * sc2
          res_m += [v0[0], v0[1], v1[0], v1[1]]
        sts_m.append(bd[m_r, h_i].store(UOp.stack(*res_m)))
      return UOp.group(*sts_m).end(m_r)
    if q == NVFP4:
      wb, c_lo, c_hi = base + sp_r * 9, UOp.const(0x42403c00, dtypes.uint32), UOp.const(0x4a484644, dtypes.uint32)
      p0_s, p1_s, sc_w, sh = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32), _ld(rq[wb]), _sh(lg * 4)
      m_r = UOp.range(2, 16)
      pv4 = _ld(rq[wb + 1 + m_r * 4], 4)
      sts_n: list[UOp] = []
      for h_i in (0, 1):
        sc2 = _splat_f_h2(_ue4m3_halved((sc_w >> _sh(m_r * 16 + h_i * 8)) & 255))
        res_n: list[UOp] = []
        for k in (0, 1):
          pw = pv4[h_i * 2 + k] >> sh
          fpb = _amd_byte_perm(c_hi, c_lo, pw & 0x07070707) | ((pw & 0x08080808) << 4)
          v0 = _amd_byte_perm(fpb, z_u, p0_s).reshape((1,)).bitcast(dtypes.half) * sc2
          v1 = _amd_byte_perm(fpb, z_u, p1_s).reshape((1,)).bitcast(dtypes.half) * sc2
          res_n += [v0[0], v0[1], v1[0], v1[1]]
        sts_n.append(bd[m_r, h_i].store(UOp.stack(*res_n)))
      return UOp.group(*sts_n).end(m_r)
    if q == Q6_K:
      d_f, m_r, h_r = _half(hdr_r[tj_r, 0].load()), UOp.range(2, 16), UOp.range(2, 58)
      sub_c = sp_r * 2 + m_r
      ql_b, qh_b = base + (sub_c // 4) * 32 + (sub_c % 2) * 16, base + 64 + (sub_c // 4) * 16
      ql_sh, qh_sh = _sh((sub_c % 4 // 2) * 4), _sh((sub_c % 4) * 2)
      sc_w = _ld(rq[base + 96 + sub_c]).cast(dtypes.uint32)
      ql, qh = _ld(rq[ql_b + h_r * 8 + lg * 4], 4).bitcast(dtypes.uint32), _ld(rq[qh_b + h_r * 8 + lg * 4], 4).bitcast(dtypes.uint32)
      sc_f = ((sc_w >> _sh(h_r * 8)) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_f
      u0 = ((ql[0] >> ql_sh) & 0x0f0f0f0f) | (((qh[0] >> qh_sh) & 0x03030303) << 4)
      u1 = ((ql[1] >> ql_sh) & 0x0f0f0f0f) | (((qh[1] >> qh_sh) & 0x03030303) << 4)
      return bd[m_r, h_r].store(_deq_f32_h8(u0, u1, sc_f, zf_32)).end(h_r, m_r)
    if q == Q2_K:
      dm_w = hdr_r[tj_r, 0].load()
      dr, dmr, sc_u = _half(dm_w & 0xffff), _half(dm_w >> 16), _ld(raw_u32[sb_blk * 21 + sp_r])
      p0, p1 = _ld(raw_u32[sb_blk * 21 + 4 + (sp_r // 2) * 8 + lg * 2], 2), _ld(raw_u32[sb_blk * 21 + 4 + (sp_r // 2) * 8 + 4 + lg * 2], 2)
      sts_2: list[UOp] = []
      for m_i in (0, 1):
        sh_q2 = _sh(((sp_r * 2 + m_i) % 4) * 2)
        for h_i, p in ((0, p0), (1, p1)):
          sc_b = (sc_u >> UOp.const(m_i * 16 + h_i * 8, dtypes.uint32)) & 255
          sts_2.append(bd[m_i, h_i].store(_deq_f32_h8((p[0] >> sh_q2) & 0x03030303, (p[1] >> sh_q2) & 0x03030303,
                                                      dr * (sc_b & 15).float(), zf_0, -dmr * (sc_b >> 4).float())))
      return UOp.group(*sts_2)
    # Remaining quants (Q3_K, IQ3_XXS, IQ3_S, IQ2_XS, IQ2_S, IQ2_XXS, IQ1_S)
    d_f, m_r, h_r = _half(hdr_r[tj_r, 0].load()), UOp.range(2, 16), UOp.range(2, 58)
    sub_c = sp_r * 2 + m_r
    wb = _small_block(base, sub_c, q) if q in SMALL_BLOCK_QUANTS else base
    w0, w1 = _quant_word(rq, wb, sub_c, h_r * 4 + lg * 2, q, grid), _quant_word(rq, wb, sub_c, h_r * 4 + lg * 2 + 1, q, grid)
    u0, u1 = (w0, w1) if q == Q3_K else (w0 ^ c80, w1 ^ c80)
    if q == Q3_K:
      j = sub_c * 2 + h_r
      sc_q3 = (((_load_byte(rq, base, 96 + j % 8) >> _sh((j // 8) * 4)) & 15) |
               (((_load_byte(rq, base, 104 + j % 4) >> _sh((j // 4) * 2)) & 3) << 4)).cast(dtypes.int32) - 32
      zf_v, sc_v, add_v = UOp.const(-8388612.0, dtypes.float32), sc_q3.float() * d_f, z_f
    elif q == IQ1_S:
      sc_v, zero = _iq1_scale(rq, base, sub_c)
      zf_v, add_v = zf_128, -sc_v * zero
    else:
      zf_v, add_v = zf_128, z_f
      if q == IQ3_XXS: sc_v = d_f * ((_load_u32(rq, base, 66 + sub_c * 4) >> 28).float() + 0.5) * 0.5
      elif q == IQ3_S: sc_v = d_f * (1 + 2 * ((_load_byte(rq, base, 106 + sub_c // 2) >> _sh((sub_c % 2) * 4)) & 15)).float()
      elif q in (IQ2_XS, IQ2_S):
        sc_v = d_f * (((_load_byte(rq, base, (66 if q == IQ2_XS else 74) + sub_c) >> _sh(h_r * 4)) & 15).float() + 0.5) * 0.25
      else: sc_v = d_f * ((_load_u32(rq, base, 6 + sub_c * 8) >> 28).float() + 0.5) * 0.25
    bi = UOp.range(4, 60)
    sel_b = UOp.const(0x07060500, dtypes.uint32) + bi.cast(dtypes.uint32)
    return UOp.group(
      bd[m_r, h_r, bi].store(((_amd_byte_perm(c4b, u0, sel_b).bitcast(dtypes.float32) + zf_v) * sc_v + add_v).cast(dtypes.half)),
      bd[m_r, h_r, bi + 4].store(
        ((_amd_byte_perm(c4b, u1, sel_b).bitcast(dtypes.float32) + zf_v) * sc_v + add_v).cast(dtypes.half))).end(bi, h_r, m_r)
  b_r = b_buf.after(_qswitch(ggml_type, [(q, _deq_sp(q)) for q in qts]))
  mw_r, hw_r, ti_w = UOp.range(2, 17), UOp.range(2, 18), UOp.range(tm, 19)
  wm_done = acc[ti_w, tj_r].store(UOp.wmma(a_r[mw_r, ti_w, hw_r], b_r[mw_r, hw_r],
                                           acc.after(sb_i, sp_r, tj_r, mw_r, hw_r)[ti_w, tj_r], *WMMA_ARG)).end(ti_w, hw_r, mw_r, tj_r, sp_r, sb_i)
  acc_f = acc.after(wm_done)
  red_lds = UOp.alloc((waves_k, tm, tn, 32, 8), dtypes.float32, addrspace=AddrSpace.LOCAL)
  ti_r, tj_o, e_r = UOp.range(tm, 180), UOp.range(tn, 181), UOp.range(8, 182, AxisType.UPCAST)
  r_lds = red_lds.after(red_lds[wk, ti_r, tj_o, lane, e_r].store(acc_f[ti_r, tj_o, e_r].load()).end(e_r, tj_o, ti_r).barrier())
  tm_o, tn_o, e_o, wk_r = UOp.range(tm, 190), UOp.range(tn, 191), UOp.range(8, 192, AxisType.UPCAST), UOp.range(waves_k, 193)
  val = r_lds[wk_r, tm_o, tn_o, lane, e_o].load().reduce(wk_r, arg=(Ops.ADD, 0))
  om, on = block_m * bm + tm_o * 16 + lg * 8 + e_o, block_n * bn + tn_o * 16 + col
  kname = f"linear_{QUANT_NAMES[ggml_type]}_zlds_f16" if isinstance(ggml_type, int) else "linear_quant_zlds_f16"
  return out[om.valid((om < tok) & wk.eq(0)), on.valid(on < out_features)].store(val.cast(out.dtype)).end(
    e_o, tn_o, tm_o, wk, lane, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def _amd_moe_route_kernel(tok_idx:UOp, tile_exp:UOp, tile_off:UOp, tile_cnt:UOp, total_tiles:UOp, sel:UOp, *,
                          num_experts:UOp, ndev:UOp, bm:int|UOp=16, wave64:bool|UOp=False) -> UOp:
  m_tot, max_tiles = sel.shape[0], tile_exp.shape[0]
  assert isinstance(m_tot, UOp) and isinstance(max_tiles, UOp)
  bm_i = UOp.const(bm, dtypes.int32) if isinstance(bm, int) else bm.cast(dtypes.int32)
  blk, wave, lane = UOp.range(1, 0, AxisType.GLOBAL), UOp.range(16, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tid = wave * 32 + lane
  dev_off = UOp.range(ndev, 10, AxisType.DEVICE) * num_experts
  cnt_lds, cur_lds = UOp.alloc((512,), dtypes.int32, addrspace=AddrSpace.LOCAL), UOp.alloc((512,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  off_lds, t_off_lds = UOp.alloc((513,), dtypes.int32, addrspace=AddrSpace.LOCAL), UOp.alloc((513,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  w_sum_c, w_sum_t = UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL), UOp.alloc((16,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  z, z_idx = UOp.const(0, dtypes.int32), UOp.const(0, dtypes.weakint)
  c0 = cnt_lds[tid].store(z).barrier()
  ci = UOp.range((m_tot + 511) // 512, 11)
  idx = tid + ci * 512
  ok = idx < m_tot
  e_i = ok.where(sel[idx.valid(ok)].load() - dev_off.cast(dtypes.int32), UOp.const(-1, dtypes.int32))
  e_ok = ok & (e_i >= 0) & (e_i < num_experts.cast(dtypes.int32))
  sink_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  c1 = sink_r[0].store(_nat("(({1}) ? __atomic_fetch_add(({0}), 1, __ATOMIC_RELAXED) : 0)", dtypes.int32,
                            cnt_lds.after(c0, ci)[e_i.cast(dtypes.weakint).maximum(0).minimum(num_experts - 1)],
                            e_ok, inline=False)).end(ci).barrier()
  c_val = (tid < num_experts).where(cnt_lds.after(c1)[tid].load(), z)
  t_val = (c_val + bm_i - UOp.const(1, dtypes.int32)) // bm_i
  lc = lane.cast(dtypes.int32)
  hw_off = (UOp.const(wave64, dtypes.bool) if isinstance(wave64, bool) else wave64).where((wave & 1).cast(dtypes.int32) * 32, z)
  def _wscan(v:UOp, steps:tuple[int, ...]) -> UOp:
    for d in steps:
      p = _nat("__builtin_amdgcn_ds_bpermute({0}, {1})", dtypes.int32, (hw_off + (lc - d).maximum(0)) << 2, v, inline=False)
      v = (lc >= d).where(v + p, v)
    return v
  cs, ts = _wscan(c_val, (1, 2, 4, 8, 16)), _wscan(t_val, (1, 2, 4, 8, 16))
  b_w = UOp.group(w_sum_c[wave.valid(lane.eq(31))].store(cs), w_sum_t[wave.valid(lane.eq(31))].store(ts)).barrier()
  wc_v = _wscan((lane < 16).where(w_sum_c.after(b_w)[lane.minimum(15)].load(), z), (1, 2, 4, 8))
  wt_v = _wscan((lane < 16).where(w_sum_t.after(b_w)[lane.minimum(15)].load(), z), (1, 2, 4, 8))
  b_w2 = UOp.group(w_sum_c.after(b_w)[lane.valid(wave.eq(0) & (lane < 16))].store(wc_v),
                   w_sum_t.after(b_w)[lane.valid(wave.eq(0) & (lane < 16))].store(wt_v)).barrier()
  wc_off = (wave > 0).where(w_sum_c.after(b_w2)[(wave - 1).maximum(0)].load(), z)
  wt_off = (wave > 0).where(w_sum_t.after(b_w2)[(wave - 1).maximum(0)].load(), z)
  exc_c, exc_t = wc_off + cs - c_val, wt_off + ts - t_val
  ps_done = UOp.group(
    off_lds[tid].store(exc_c), cur_lds[tid].store(exc_c), t_off_lds[tid].store(exc_t),
    t_off_lds[num_experts.valid(tid.eq(num_experts - 1))].store(wt_off + ts)).barrier()
  cnt_f, off_r, cur_r, toff_r = cnt_lds.after(ps_done), off_lds.after(ps_done), cur_lds.after(ps_done), t_off_lds.after(ps_done)
  si = UOp.range((m_tot + 511) // 512, 14)
  idx2 = tid + si * 512
  ok2 = idx2 < m_tot
  e2 = ok2.where(sel[idx2.valid(ok2)].load() - dev_off.cast(dtypes.int32), UOp.const(-1, dtypes.int32))
  e2_ok = ok2 & (e2 >= 0) & (e2 < num_experts.cast(dtypes.int32))
  sc_done = sink_r.after(ps_done, si)[0].store(_nat(
    "({{ if ({3}) {{ int _p = __atomic_fetch_add(({0}) + (int)({2}), 1, __ATOMIC_RELAXED); ({1})[_p] = (int)({4}); }} 0; }})", dtypes.int32,
    cur_r.after(si)[z_idx], tok_idx[z_idx], e2, e2_ok, idx2, inline=False)).end(si)
  total_nt, ti_m = toff_r[num_experts].load(), UOp.range((max_tiles + 511) // 512, 16)
  t_id = tid + ti_m * 512
  t_ok, t_act = t_id < max_tiles, t_id.cast(dtypes.int32) < total_nt
  ex_f = _nat("({{ int _lo = 0, _hi = (int)({1}); for (int _k = 0; _k < 9; ++_k) {{ int _m = (_lo + _hi) >> 1; "
              "if (({0})[_m] <= (int)({2})) _lo = _m; else _hi = _m; }} _lo; }})", dtypes.int32,
              toff_r.after(ti_m)[z_idx], num_experts, t_id, inline=False).maximum(0).minimum(num_experts.cast(dtypes.int32) - 1)
  ex_w = ex_f.cast(dtypes.weakint)
  j_t = t_id.cast(dtypes.int32) - toff_r[ex_w].load()
  td_done = sink_r.after(ps_done, ti_m)[0].store(_nat(
    "({{ if ({6}) {{ ({0})[(int)({7})] = (int)({3}); ({1})[(int)({7})] = (int)({4}); ({2})[(int)({7})] = (int)({5}); }} 0; }})", dtypes.int32,
    tile_exp[z_idx], tile_off[z_idx], tile_cnt[z_idx], t_act.where(ex_f, z), t_act.where(off_r[ex_w].load() + j_t * bm_i, z),
    t_act.where((cnt_f[ex_w].load() - j_t * bm_i).minimum(bm_i).maximum(0), z), t_ok, t_id, inline=False)).end(ti_m)
  st_tot = UOp.group(total_tiles[z_idx].store(total_nt),
                     total_tiles[UOp.const(1, dtypes.weakint).valid(tid.eq(num_experts - 1))].store(wc_off + cs))
  return UOp.group(sc_done, td_done, st_tot).end(lane, wave, blk).sink(arg=KernelInfo(name="amd_moe_route", opts_to_apply=()))

def _mx_fp8_luts(e:UOp, ref_e:UOp) -> tuple[UOp, UOp]:
  de, c11 = ref_e - e, UOp.const(11, dtypes.uint32)
  ok, d4 = de <= c11, ((c11 - de.minimum(c11)) << 3) * UOp.const(0x01010101, dtypes.uint32)
  return (ok.where(UOp.const(0x0c080000, dtypes.uint32) + (d4 & UOp.const(0xffffff00, dtypes.uint32)), 0),
          ok.where(UOp.const(0x1c181410, dtypes.uint32) + d4, 0))
def _iq_sgn(s4:UOp) -> UOp: return (((s4 & 15) * 0x00204081) & 0x01010101) << 7

def _fp8_load_b128(q:int, ru:UOp, rd:UOp, gn:UOp, bg:UOp, kt_v:UOp, k_sb:UOp, in_features:UOp,
                   e_u32:int|UOp=0, e_rd:int|UOp=0) -> list[UOp]:
  gbg = kt_v * 4 + bg
  sub, sb = gbg % 8, gn * k_sb + gbg // 8
  if q == MXFP4: return _v4(_amd_load(ru[(b32 := e_u32 + ((gn * (in_features // 32) + kt_v * 4) * 17) // 4) + bg * 4], 4)) + [ru[b32 + 16].load()]
  if q == Q8_0:
    b32, off = e_u32 + (gn * (in_features // 64) + gbg // 2) * 17, (bg & 1) * 9
    return _v4(_amd_load(ru[b32 + off], 4)) + _v4(_amd_load(ru[b32 + off + 4], 4)) + [ru[b32 + 8].load()]
  if q == Q4_K: return _v4(_amd_load(ru[(b := e_u32 + sb * 36) + 4 + ((gbg // 2) % 4) * 8 + (gbg & 1) * 4], 4)) + [ru[b + bg].load()]
  if q == Q5_K:
    b = e_u32 + sb * 44
    qh2 = _amd_load(ru[b + 4 + bg * 2], 2)
    return _v4(_amd_load(ru[b + 12 + ((gbg // 2) % 4) * 8 + (gbg & 1) * 4], 4)) + [qh2[0], qh2[1], ru[b + bg].load()]
  if q == Q6_K:
    b, s4 = e_rd + sb * 105, sub // 4
    qh = _ld_ua(rd[b + 64 + s4 * 16 + bg * 4], 2)
    ql = _ld_ua(rd[b + s4 * 32 + (bg & 1) * 16 + (bg // 2) * 8], 4)
    return ql + [qh[0], qh[1], rd[b + 96 + sub].load().cast(dtypes.uint32), rd[b + 104].load().cast(dtypes.uint32)]
  if q == Q3_K:
    b, s4 = e_rd + sb * 55, sub // 4
    hm, qs = _amd_load(rd[b + bg * 4], 4).bitcast(dtypes.uint32), _amd_load(rd[b + 16 + s4 * 16 + bg * 4], 4).bitcast(dtypes.uint32)
    return [hm[0], hm[1], qs[0], qs[1], rd[b + 48 + (sub % 4)].load().cast(dtypes.uint32),
            rd[b + 52 + (sub & 1)].load().cast(dtypes.uint32), rd[b + 54].load().cast(dtypes.uint32)]
  if q == IQ4_XS: return _v4(_amd_load(ru[(b := e_u32 + sb * 34) + 2 + sub * 4], 4)) + [ru[b + (bg & 1)].load()]
  if q == Q2_K:
    b32 = e_u32 + sb * 21
    q2 = _amd_load(ru[b32 + 4 + (sub // 4) * 8 + bg * 2], 2)
    return [q2[0], q2[1], ru[b32 + sub // 2].load(), ru[b32 + 20].load()]
  if q == IQ2_XS:
    b = e_rd + sb * 37
    q01 = _ld_ua(rd[b + 1 + sub * 4], 2)
    return [q01[0], q01[1], rd[b + 33 + sub // 2].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
  if q == IQ2_XXS:
    b = e_rd + sb * 33
    q01 = _ld_ua(rd[b + 1 + sub * 4], 2)
    return [q01[0], q01[1], rd[b].load().cast(dtypes.uint32)]
  if q == IQ3_S:
    b = e_rd + sb * 55
    q01 = _ld_ua(rd[b + 1 + sub * 4], 2)
    return [q01[0], q01[1], _ld_ua(rd[b + 37 + sub * 2], 1)[0],
            rd[b + 33 + sub // 2].load().cast(dtypes.uint32), rd[b + 53 + sub // 4].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
  if q == IQ3_XXS:
    b = e_rd + sb * 49
    q01 = _ld_ua(rd[b + 1 + sub * 4], 2)
    return [q01[0], q01[1], _ld_ua(rd[b + 33 + sub * 2], 1)[0], rd[b].load().cast(dtypes.uint32)]
  if q == NVFP4:
    b = e_u32 + (gn * (in_features // 64) + kt_v * 2 + (bg // 2)) * 9
    return _v4(_amd_load(ru[b + 1 + (bg & 1) * 4], 4)) + [ru[b].load()]
  if q == IQ4_NL:
    b = e_rd + (gn * (in_features // 32) + gbg) * 9
    return _ld_ua(rd[b + 1], 4) + [rd[b].load().cast(dtypes.uint32)]
  if q == IQ1_S:
    b = e_rd + sb * 25
    return [_ld_ua(rd[b + 1 + sub * 2], 1)[0], rd[b + 17 + sub].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
  b = e_rd + sb * 41
  return [_ld_ua(rd[b + 1 + sub * 2], 1)[0], _ld_ua(rd[b + 17 + sub * 2], 1)[0],
          rd[b + 33 + sub // 2].load().cast(dtypes.uint32), rd[b + 37 + sub // 2].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]

def _fp8_dequant_b128(q:int, get_u:Callable[[int|UOp], UOp], grid:UOp, bg:UOp, gbg:UOp, sub:UOp, lane:UOp, base_l:UOp,
                      put_r:Callable, put_r4:Callable, reg_u32:Callable, scale_fn:Callable, mx_fn:Callable, rid:int) -> UOp:
  z_u, z_f = UOp.const(0, dtypes.uint32), UOp.const(0.0, dtypes.float32)
  if q == MXFP4:
    rem = bg.cast(dtypes.uint32)
    w0, w4 = get_u(0), bg.eq(3).where(get_u(4), _lane_bpermute(lane + 1, get_u(0)))
    e = (w0 >> (rem * 8)) & 255
    em = e.maximum(_lane_xor(e, 1, dpp=True))
    em = em.maximum(_lane_xor(em, 2, dpp=True))
    ref_e, meta = mx_fn(em)
    l0, l1 = _mx_fp8_luts(e, ref_e)
    def mx_pair(j:UOp) -> tuple[UOp, UOp]:
      lo, hi = get_u(j), j.eq(3).where(w4, get_u(j + 1))
      pw = rem.eq(3).where(hi, _perm_alignbyte(hi, lo, (rem + 1) & 3))
      return (_amd_byte_perm(l1, l0, pw & 0x07070707) | ((pw & 0x08080808) << 4),
              _amd_byte_perm(l1, l0, (pw >> 4) & 0x07070707) | (pw & 0x80808080))
    return put_r4(mx_pair, meta)
  if q == Q8_0:
    is_e = (bg & 1).eq(0)
    sc = _half(is_e.where(get_u(0) & 0xffff, get_u(8) >> 16))
    sa = _fabs(sc)
    sm = _fast_fmax(sa, _lane_xor(sa, 1, dpp=True))
    sm = _fast_fmax(sm, _lane_xor(sm, 2, dpp=True))
    inv_r, meta = scale_fn(sm)
    sn, c80 = sc * inv_r, UOp.const(0x80808080, dtypes.uint32)
    sel_a = is_e.where(UOp.const(0x05040302, dtypes.uint32), UOp.const(0x03020100, dtypes.uint32))
    return put_r(lambda j: _b4_to_fp8(_amd_byte_perm(get_u(j + 1), get_u(j), sel_a) ^ c80, sn, -8388736.0), meta)
  if q in (Q4_K, Q5_K):
    is_lo = (gbg & 1).eq(0)
    hdr = [_dpp_quad(get_u(4 if q == Q4_K else 6), k) for k in range(4)]
    tsc_need = _fast_fmax(_fabs(_half(hdr[0] & 0xffff)) * UOp.const(4.0 if q == Q4_K else 8.0, dtypes.float32),
                          _fabs(_half(hdr[0] >> 16)) * UOp.const(0.25, dtypes.float32))
    inv_r, meta = scale_fn(tsc_need)
    ds0, dm0, ds1, dm1 = _q4k_pair_scales(hdr, (gbg // 2) % 4)
    ds_m, dm_m = is_lo.where(ds0, ds1) * inv_r, is_lo.where(-dm0, -dm1) * inv_r
    sh = is_lo.where(UOp.const(0, dtypes.uint32), UOp.const(4, dtypes.uint32))
    if q == Q4_K:
      lut = tuple(_pack4_fp8(*(UOp.const(float(i), dtypes.float32) * ds_m + dm_m for i in range(k, k + 4))) for k in (0, 4, 8, 12))
      def q4_pair(j:UOp) -> tuple[UOp, UOp]:
        q_m = get_u(j)
        q_o = _lane_xor(q_m, 1, dpp=True)
        return (_nibble_lut(is_lo.where(q_m, q_o), sh, lut), _nibble_lut(is_lo.where(q_o, q_m), sh, lut))
      return put_r4(q4_pair, meta)
    pa_r = reg_u32(8, lambda j: (q_m := get_u(j % 4), q_o := _lane_xor(q_m, 1, dpp=True),
                   (j < 4).where(is_lo.where(q_m, q_o), is_lo.where(q_o, q_m)))[2], rid + 2)
    qh_r = reg_u32(8, lambda j: _lane_bpermute(base_l + j // 2, get_u(4 + (j % 2))), rid + 3)
    return put_r(lambda j: _b4_to_fp8(((pa_r[j].load() >> sh) & 0x0f0f0f0f) | (((qh_r[j].load() >> _sh(sub)) & 0x01010101) << 4),
                 ds_m, -8388608.0, dm_m), meta)
  if q == Q6_K:
    sc_w, d_f, is_l2 = get_u(6), _half(get_u(7)), bg < 2
    ql_r = reg_u32(8, lambda j: (q_m := get_u(j % 4), q_o := _lane_xor(q_m, 2, dpp=True),
                   (j < 4).where(is_l2.where(q_m, q_o), is_l2.where(q_o, q_m)))[2], rid + 2)
    qh_r = reg_u32(8, lambda j: _lane_bpermute(base_l + j // 2, get_u(4 + (j % 2))), rid + 3)
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(16.0, dtypes.float32))
    d_n = d_f * inv_r
    s0 = (sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_n
    s1 = ((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_n
    ql_sh, qh_sh = _sh((sub % 4 // 2) * 4), _sh((sub % 4) * 2)
    return put_r(lambda j: _b4_to_fp8(((ql_r[j].load() >> ql_sh) & 0x0f0f0f0f) | (((qh_r[j].load() >> qh_sh) & 0x03030303) << 4),
                 (j < 4).where(s0, s1), -8388640.0), meta)
  if q == Q3_K:
    h0, h1, q0, q1 = get_u(0), get_u(1), get_u(2), get_u(3)
    hm_s = UOp.stack(*(_dpp_quad(h0 if (k % 2) == 0 else h1, k // 2) for k in range(8)))
    qs_s = UOp.stack(*(_dpp_quad(q0 if (k % 2) == 0 else q1, k // 2) for k in range(8)))
    hm_r = reg_u32(8, lambda j: hm_s[j], rid + 2)
    qs_r = reg_u32(8, lambda j: qs_s[j], rid + 3)
    sl16, sh16, d_f = get_u(4), get_u(5), _half(get_u(6))
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(0.5, dtypes.float32))
    d_n = d_f * inv_r
    q3_scs = [((((sl16 >> _sh(h * 8 + (sub // 4) * 4)) & 15) |
                (((sh16 >> _sh(h * 8 + (sub // 2) * 2)) & 3) << 4)).cast(dtypes.int32) - 32).float() * d_n for h in (0, 1)]
    luts = [(_pack4_fp8(*(float(v) * sc for v in (-4, -3, -2, -1))), _pack4_fp8(*(float(v) * sc for v in (0, 1, 2, 3)))) for sc in q3_scs]
    qs_sh, hm_sh = _sh((sub % 4) * 2), _sh(sub)
    return put_r(lambda j: _amd_byte_perm((j < 4).where(luts[0][1], luts[1][1]), (j < 4).where(luts[0][0], luts[1][0]),
                 ((qs_r[j].load() >> qs_sh) & 0x03030303) | (((hm_r[j].load() >> hm_sh) & 0x01010101) << 2)), meta)
  if q == IQ4_XS:
    hm, ho = get_u(4), _lane_xor(get_u(4), 1, dpp=True)
    h0, h1 = (bg & 1).eq(0).where(hm, ho), (bg & 1).eq(0).where(ho, hm)
    d_f = _half(h0)
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(32.0 / 3.0, dtypes.float32))
    sc_i = (((h1 >> _sh(4 * sub)) & 15) | (((h0 >> _sh(16 + 2 * sub)) & 3) << 4)).cast(dtypes.int32) - 32
    sc = sc_i.float() * (d_f * inv_r)
    lut = tuple(_pack4_fp8(*(UOp.const(float(v), dtypes.float32) * sc for v in _IQ4NL_VALS[k:k + 4])) for k in (0, 4, 8, 12))
    return put_r(lambda j: _nibble_lut(get_u(j % 4), _sh((j // 4) * 4), lut), meta)
  if q == Q2_K:
    q0, q1, sc_w, dm_w = get_u(0), get_u(1), get_u(2), get_u(3)
    sc16 = (sc_w >> _sh((sub & 1) * 16)) & 0xffff
    dr, dmr = _half(dm_w & 0xffff), _half(dm_w >> 16)
    inv_r, meta = scale_fn(_fast_fmax(_fabs(dr), _fabs(dmr)) * UOp.const(0.25, dtypes.float32))
    drn, dmrn, sh_q2 = dr * inv_r, dmr * inv_r, _sh((sub % 4) * 2)
    l0 = _pack4_fp8(*(float(i) * drn * (sc16 & 15).float() - dmrn * ((sc16 >> 4) & 15).float() for i in range(4)))
    l1 = _pack4_fp8(*(float(i) * drn * ((sc16 >> 8) & 15).float() - dmrn * ((sc16 >> 12) & 15).float() for i in range(4)))
    qs_s = UOp.stack(*(_dpp_quad(q0 if (k % 2) == 0 else q1, k // 2) for k in range(8)))
    return put_r4(lambda j: (_amd_byte_perm(z_u, l0, (qs_s[j] >> sh_q2) & 0x03030303),
                             _amd_byte_perm(z_u, l1, (qs_s[j + 4] >> sh_q2) & 0x03030303)), meta)
  if q == IQ2_XS:
    q0, q1, sc_u, d_f = get_u(0), get_u(1), get_u(2), _half(get_u(3))
    sc_b = (sc_u >> _sh((sub & 1) * 8)) & 255
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(0.5, dtypes.float32))
    luts_xs = [_pack4_fp8(8.0 * sf, 25.0 * sf, 43.0 * sf, z_f)
               for k in (0, 1) for sf in ((((sc_b >> (k * 4)) & 15).float() + 0.5) * UOp.const(0.25, dtypes.float32) * (d_f * inv_r),)]
    def iq2xs_p(p:UOp) -> tuple[UOp, UOp]:
      pk = ((p < 2).where(q0, q1) >> _sh((p & 1) * 16)) & 0xffff
      sgn, lut = _iq_even_signs(pk >> 9), (p < 2).where(luts_xs[0], luts_xs[1])
      idx = (pk & 511) * 2
      return (_amd_byte_perm(z_u, lut, (grid[idx].load() >> 4) & 0x03030303) ^ _iq_sgn(sgn),
              _amd_byte_perm(z_u, lut, (grid[idx + 1].load() >> 4) & 0x03030303) ^ _iq_sgn(sgn >> 4))
    return put_r4(iq2xs_p, meta, stride2=True)
  if q == IQ2_XXS:
    qs_w, sg_w, d_f = get_u(0), get_u(1), _half(get_u(2))
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(0.5, dtypes.float32))
    sf = ((sg_w >> 28).float() + 0.5) * UOp.const(0.25, dtypes.float32) * (d_f * inv_r)
    l0 = _pack4_fp8(8.0 * sf, 25.0 * sf, 43.0 * sf, z_f)
    def iq2xxs_p(p:UOp) -> tuple[UOp, UOp]:
      idx, sgn = ((qs_w >> _sh(p * 8)) & 255) * 2, _iq_even_signs((sg_w >> _sh(7 * p)) & 127)
      return (_amd_byte_perm(z_u, l0, (grid[idx].load() >> 4) & 0x03030303) ^ _iq_sgn(sgn),
              _amd_byte_perm(z_u, l0, (grid[idx + 1].load() >> 4) & 0x03030303) ^ _iq_sgn(sgn >> 4))
    return put_r4(iq2xxs_p, meta, stride2=True)
  if q == IQ3_S:
    q0, q1, s0, d_f = get_u(0), get_u(1), get_u(2), _half(get_u(5))
    qh_s, sc_n = (get_u(3) >> _sh((sub & 1) * 8)) & 255, (get_u(4) >> _sh((sub & 3) * 4)) & 15
    sc_m = sc_n.maximum(_lane_xor(sc_n, 1, dpp=True))
    sc_m = sc_m.maximum(_lane_xor(sc_m, 2, dpp=True))
    inv_r, meta = scale_fn(_fabs(d_f) * (1.0 + 2.0 * sc_m.float()) * UOp.const(15.0 / 448.0, dtypes.float32))
    sn = (1.0 + 2.0 * sc_n.float()) * (d_f * inv_r)
    l0, l1 = _pack4_fp8(*(float(v) * sn for v in (1, 3, 5, 7))), _pack4_fp8(*(float(v) * sn for v in (9, 11, 13, 15)))
    return put_r(lambda i: _amd_byte_perm(l1, l0, (grid[(((i < 4).where(q0, q1) >> _sh((i & 3) * 8)) & 255) |
                 (((qh_s >> _sh(i)) & 1) << 8)].load() >> 1) & 0x07070707) ^ _iq_sgn(s0 >> _sh(i * 4)), meta)
  if q == IQ3_XXS:
    q0, q1, sc_w, d_f = get_u(0), get_u(1), get_u(2), _half(get_u(3))
    inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(1.5, dtypes.float32))
    sn = ((sc_w >> 28).float() + 0.5) * UOp.const(0.5, dtypes.float32) * (d_f * inv_r)
    l0, l1 = _pack4_fp8(*(float(v) * sn for v in (4, 12, 20, 28))), _pack4_fp8(*(float(v) * sn for v in (36, 44, 52, 62)))
    def iq3x_pair(p:UOp) -> tuple[UOp, UOp]:
      qw, sgn = (p < 2).where(q0, q1) >> _sh((p & 1) * 16), _iq_even_signs((sc_w >> _sh(7 * p)) & 127)
      return (_amd_byte_perm(l1, l0, (grid[qw & 255].load() >> 3) & 0x07070707) ^ _iq_sgn(sgn),
              _amd_byte_perm(l1, l0, (grid[(qw >> 8) & 255].load() >> 3) & 0x07070707) ^ _iq_sgn(sgn >> 4))
    return put_r4(iq3x_pair, meta, stride2=True)
  if q == NVFP4:
    h64, sc_w = bg & 1, get_u(4)
    s0, s1 = _ue4m3_halved((sc_w >> _sh(h64 * 16)) & 255), _ue4m3_halved((sc_w >> _sh(h64 * 16 + 8)) & 255)
    sm = _fast_fmax(s0, s1)
    sm = _fast_fmax(sm, _lane_xor(sm, 1, dpp=True))
    sm = _fast_fmax(sm, _lane_xor(sm, 2, dpp=True))
    inv_r, meta = scale_fn(sm * UOp.const(12.0 / 448.0, dtypes.float32))
    def _nv_lut(sv:UOp) -> tuple[UOp, UOp]:
      sn = sv * inv_r
      return _pack4_fp8(z_f, sn, 2.0 * sn, 3.0 * sn), _pack4_fp8(4.0 * sn, 6.0 * sn, 8.0 * sn, 12.0 * sn)
    (l0a, l1a), (l0b, l1b) = _nv_lut(s0), _nv_lut(s1)
    def nv_w(j:UOp) -> UOp:
      pw, is_hi, is_s1 = get_u((j // 4) * 2 + (j & 1)), ((j >> 1) & 1).ne(0), j >= 4
      l0, l1 = is_s1.where(l0b, l0a), is_s1.where(l1b, l1a)
      return is_hi.where(_amd_byte_perm(l1, l0, (pw >> 4) & 0x07070707) | (pw & 0x80808080),
                         _amd_byte_perm(l1, l0, pw & 0x07070707) | ((pw & 0x08080808) << 4))
    return put_r(nv_w, meta)
  if q == IQ4_NL:
    d_f = _half(get_u(4))
    da = _fabs(d_f)
    dm = _fast_fmax(da, _lane_xor(da, 1, dpp=True))
    dm = _fast_fmax(dm, _lane_xor(dm, 2, dpp=True))
    inv_r, meta = scale_fn(dm * UOp.const(128.0 / 448.0, dtypes.float32))
    sc = d_f * inv_r
    lut = tuple(_pack4_fp8(*(UOp.const(float(v), dtypes.float32) * sc for v in _IQ4NL_VALS[k:k + 4])) for k in (0, 4, 8, 12))
    return put_r(lambda j: _nibble_lut(get_u(j % 4), _sh((j // 4) * 4), lut), meta)
  if q == IQ1_S:
    qs_w, qh_u, d_f = get_u(0), get_u(1), _half(get_u(2))
    sc_v = (((qh_u >> 12) & 7) * 2 + 1).float() * d_f
    sa = _fabs(sc_v)
    sm = _fast_fmax(sa, _lane_xor(sa, 1, dpp=True))
    sm = _fast_fmax(sm, _lane_xor(sm, 2, dpp=True))
    inv_r, meta = scale_fn(sm * UOp.const(2.0 / 448.0, dtypes.float32))
    sn, is_p = sc_v * inv_r, (qh_u >> 15).eq(0)
    l0 = _pack4_fp8(is_p.where(UOp.const(0.125, dtypes.float32), UOp.const(-0.125, dtypes.float32)) * sn,
                    is_p.where(UOp.const(1.125, dtypes.float32), UOp.const(0.875, dtypes.float32)) * sn,
                    z_f, is_p.where(UOp.const(-0.875, dtypes.float32), UOp.const(-1.125, dtypes.float32)) * sn)
    return put_r(lambda j: (p := j // 2, k := j % 2, _amd_byte_perm(z_u, l0,
                 grid[(((qs_w >> _sh(p * 8)) & 255) | (((qh_u >> _sh(3 * p)) & 7) << 8)) * 2 + k].load() & 0x03030303))[2], meta)
  q0, s0, bsh, d_f = get_u(0), get_u(1), _sh((sub & 1) * 8), _half(get_u(4))
  qh_2, sc_b = (get_u(2) >> bsh) & 255, (get_u(3) >> bsh) & 255
  inv_r, meta = scale_fn(_fabs(d_f) * UOp.const(0.5, dtypes.float32))
  luts2 = [_pack4_fp8(8.0 * sf, 25.0 * sf, 43.0 * sf, z_f)
           for k in (0, 1) for sf in ((((sc_b >> (k * 4)) & 15).float() + 0.5) * UOp.const(0.25, dtypes.float32) * (d_f * inv_r),)]
  return put_r(lambda j: (p := j // 2, k := j % 2, _amd_byte_perm(z_u, (p < 2).where(luts2[0], luts2[1]),
               (grid[(((q0 >> _sh(8 * p)) & 255) | (((qh_2 >> _sh(2 * p)) & 3) << 8)) * 2 + k].load() >> 4) & 0x03030303) ^
               _iq_sgn(s0 >> _sh(8 * p + 4 * k)))[2], meta)

@functools.cache
def _rdna3_moe_wmma_kernel(out:UOp, raw:UOp, x:UOp, grid:UOp, sel:UOp, tok_idx:UOp, tile_exp:UOp, tile_off:UOp, tile_cnt:UOp, total_tiles:UOp, *,
                           out_features:UOp, in_features:UOp, ggml_type:int|UOp, num_experts:UOp, x_share:int|UOp=1,
                           tm:int|UOp=1, wm:int|UOp=1, wn:int|UOp=4, tn:int|UOp=1, bk:int|UOp=64) -> UOp:
  # RDNA3 routed MoE prefill FP16 WMMA (single-buffered swizzled B_lds + cooperative A_lds, 1-stage b_reg prefetch).
  qts = (ggml_type,) if isinstance(ggml_type, int) else _R3_FAST_B_QUANTS
  bm, bn, waves = wm * tm * 16, wn * tn * 16, wm * wn
  threads = waves * 32
  tok_tot, m_tiles_tot, x_rows = out.shape[0], tile_exp.shape[0], x.shape[0]
  assert isinstance(tok_tot, UOp) and isinstance(m_tiles_tot, UOp) and isinstance(x_rows, UOp)
  n_blks, k_tiles, k_groups, k8_cnt = (out_features + bn - 1) // bn, in_features // bk, bk // 32, bk // 8
  swz_m = (k8_cnt - 1).minimum(7) if isinstance(k8_cnt, UOp) else min(k8_cnt - 1, 7)
  gid = UOp.range(m_tiles_tot * n_blks, 0, AxisType.GLOBAL)
  block_m, block_n = gid // n_blks, gid % n_blks
  lane, wave = UOp.range(32, -1, AxisType.WARP), UOp.range(waves, 2, AxisType.LOCAL)
  wave_m, wave_n, tid, col, lg = wave // wn, wave % wn, wave * 32 + lane, lane % 16, lane // 16
  # Zero out unrouted (sel < 0 or sel >= num_experts) rows when total_valid < tok_tot.
  has_oob = total_tiles[1].load().cast(dtypes.weakint) < tok_tot
  zo_tot = bm * bn
  zo_i = UOp.range((zo_tot + threads - 1) // threads, 89)
  zp = tid + zo_i * threads
  zp_ok, zp_s = zp < zo_tot, zp.minimum(zo_tot - 1)
  zr, zc = block_m * bm + zp_s // bn, block_n * bn + zp_s % bn
  zr_ok = has_oob & zp_ok & (zr < tok_tot) & (zc < out_features)
  ze = zr_ok.where(sel[zr.valid(zr_ok)].load(), UOp.const(0, dtypes.int32))
  z_inv = zr_ok & ((ze < 0) | (ze >= num_experts.cast(dtypes.int32)))
  zo_done = out[zr.valid(z_inv), zc.valid(z_inv)].store(UOp.const(0.0, out.dtype)).end(zo_i)
  guard = _nat("({{ if ((int)({0}) >= (int)({1})) return; 0; }})", dtypes.int32, block_m, total_tiles.after(zo_done)[0].load(), inline=False)
  exp_id = tile_exp.after(guard)[block_m].load().cast(dtypes.weakint)
  cnt_m = tile_cnt.after(guard)[block_m].load().cast(dtypes.weakint)
  off_m = tile_off.after(guard)[block_m].load().cast(dtypes.weakint)
  raw_g, x_g, out_g = raw.after(guard), x.after(guard), out.after(guard)
  src_lds = UOp.alloc((bm,), dtypes.weakint, addrspace=AddrSpace.LOCAL)
  r_sl = UOp.range((tid < bm).cast(dtypes.weakint), 88)
  tid_m = tid.minimum(bm - 1)
  ok_t = tid_m < cnt_m
  sr_t = (ok_t.where(tok_idx.after(guard)[(off_m + tid_m).valid(ok_t)].load(), UOp.const(0, dtypes.int32)).cast(dtypes.weakint) // x_share
          ).maximum(0).minimum(x_rows - 1)
  sl_done = src_lds.after(guard, r_sl)[tid_m.valid(tid < bm)].store(sr_t).end(r_sl).barrier()
  src_r, gdep = src_lds.after(sl_done), (guard, sl_done)
  grid_g = grid.after(guard)
  grid_lds = _load_grid_lds(grid_g, ggml_type, tid, threads, expand_iq3s=True)
  B_lds = UOp.alloc((1, bn, k8_cnt, 8), dtypes.half, addrspace=AddrSpace.LOCAL)
  B_h2 = B_lds.reshape(1, bn, k8_cnt, 4, 2)
  A_lds = UOp.alloc((1, bm, k8_cnt, 8), dtypes.half, addrspace=AddrSpace.LOCAL)
  A_h2 = A_lds.reshape(1, bm, k8_cnt, 4, 2)
  acc = UOp.alloc((tm, tn, 8), dtypes.float32, addrspace=AddrSpace.REG)
  acc = acc.after(acc.after(guard).store(acc.const_like(0.0)))
  b_total = bn * k_groups
  b_iters = (b_total + threads - 1) // threads
  b_reg_m = {q: UOp.alloc((b_iters, _R3_B_STRIDES[q]), dtypes.uint32, addrspace=AddrSpace.REG) for q in qts}

  def load_b_q(q:int, kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    rq = _qraw(raw_g, q)
    e_off = exp_id * ((out_features * in_features * QUANT_SIZES[q] // 256) // rq.dtype.itemsize)
    bi = UOp.range(b_iters, rid)
    bp = (tid + bi * threads).minimum(b_total - 1)
    gn, gbg = (block_n * bn + bp // k_groups).minimum(out_features - 1), kt * k_groups + bp % k_groups
    vs = _r3_load_b_q(q, rq.after(*dep), gn, gbg, in_features, e_off=e_off)
    return UOp.group(*(b_reg_m[q].after(*dep)[bi, j].store(vs[j]) for j in range(_R3_B_STRIDES[q]))).end(bi)

  def store_b(buf_i:UOp, b_dep:UOp, kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    bi = UOp.range(b_iters, rid)
    bp_raw = tid + bi * threads
    ok, bp = bp_raw < b_total, bp_raw.minimum(b_total - 1)
    bn_i, bg = bp // k_groups, bp % k_groups
    bn_v, gn, gbg = bn_i.valid(ok), (block_n * bn + bn_i).minimum(out_features - 1), kt * k_groups + bg
    dst = B_h2.after(*dep)[buf_i]
    tmp_h2 = UOp.alloc((2, 4, 2, 2), dtypes.half, addrspace=AddrSpace.REG)
    td = tmp_h2.after(*dep, bi)
    tr = tmp_h2.after(_qswitch(ggml_type, [
      (q, _r3_dequant_b_q(q, _qraw(raw_g, q), b_reg_m[q].after(b_dep), bi, gn, gbg, in_features, td, rid,
                          grid=grid_lds if q in (IQ3_XXS, IQ3_S) else grid_g, exact_q=UOp.const(False, dtypes.bool), fast_h2=True))
      for q in qts]))
    ki_r, ji_r = UOp.range(2, rid + 4), UOp.range(4, rid + 5)
    is_q4 = (ggml_type in (Q4_K, Q5_K)) if isinstance(ggml_type, int) else (ggml_type.eq(Q4_K) | ggml_type.eq(Q5_K))
    bk_v = ((bg // 2) * 4 + ki_r * 2 + (bg % 2)) if is_q4 is True else ((bg * 2 + ki_r) if is_q4 is False else
            is_q4.where((bg // 2) * 4 + ki_r * 2 + (bg % 2), bg * 2 + ki_r))
    return UOp.group(*(dst[bn_v, (bk_v * 2 + (ji_r // 2)) ^ (bn_i & swz_m), (ji_r % 2) * 2 + p].store(tr[ki_r, ji_r, p])
                       for p in (0, 1))).end(ji_r, ki_r, bi)

  x_f, a_total = x_g.flatten(), bm * k8_cnt
  a_iters = (a_total + threads - 1) // threads
  def store_a(buf_i:UOp, kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    dst, ai = A_h2.after(*dep)[buf_i], UOp.range(a_iters, rid)
    ap_raw = tid + ai * threads
    ok, ap = ap_raw < a_total, ap_raw.minimum(a_total - 1)
    am_i, ak8 = ap // k8_cnt, ap % k8_cnt
    sr, r_ok = src_r[am_i].load(), am_i < cnt_m
    rb, zf = sr * in_features + kt * bk + ak8 * 8, UOp.const(0.0, dtypes.float32)
    f0, f1 = _amd_load(x_f.after(*dep)[rb], 4), _amd_load(x_f.after(*dep)[rb + 4], 4)
    h2s = [UOp.stack(r_ok.where(f0[0], zf).cast(dtypes.half), r_ok.where(f0[1], zf).cast(dtypes.half)),
           UOp.stack(r_ok.where(f0[2], zf).cast(dtypes.half), r_ok.where(f0[3], zf).cast(dtypes.half)),
           UOp.stack(r_ok.where(f1[0], zf).cast(dtypes.half), r_ok.where(f1[1], zf).cast(dtypes.half)),
           UOp.stack(r_ok.where(f1[2], zf).cast(dtypes.half), r_ok.where(f1[3], zf).cast(dtypes.half))]
    return UOp.group(*(dst[am_i.valid(ok), ak8 ^ (am_i & swz_m), p].store(h2s[p]) for p in range(4))).end(ai)

  kt = UOp.range(k_tiles + 1, 10)
  do_ld, do_cmp = kt < k_tiles, kt > 0
  kt_ld, kt_c = kt.minimum(k_tiles - 1), (kt - 1).maximum(0)
  r_st = UOp.range(do_cmp.cast(dtypes.weakint), 11)
  st_all = UOp.group(store_b(UOp.const(0, dtypes.weakint), UOp.group(*gdep, kt, r_st), kt_c, gdep + (kt, r_st), 44),
                     store_a(UOp.const(0, dtypes.weakint), kt_c, gdep + (kt, r_st), 55)).end(r_st).barrier()
  r_ld = UOp.range(do_ld.cast(dtypes.weakint), 12)
  b_ld = _qswitch(ggml_type, [(q, load_b_q(q, kt_ld, gdep + (st_all, kt, r_ld), 30)) for q in qts]).end(r_ld)
  r_cmp = UOp.range(do_cmp.cast(dtypes.weakint), 14)
  B_r, A_r = B_lds.after(st_all, kt, r_cmp)[0], A_lds.after(st_all, kt, r_cmp)[0]
  k_s, tm_r, tn_r = UOp.range(bk // 16, 15), UOp.range(tm, 16), UOp.range(tn, 17)
  nr, mr = (wave_n * tn + tn_r) * 16 + col, (wave_m * tm + tm_r) * 16 + col
  b_f = B_r[nr, (k_s * 2) ^ (nr & swz_m)].cat(B_r[nr, (k_s * 2 + 1) ^ (nr & swz_m)])
  a_f = A_r[mr, (k_s * 2) ^ (mr & swz_m)].cat(A_r[mr, (k_s * 2 + 1) ^ (mr & swz_m)])
  cmp_w = acc[tm_r, tn_r].store(UOp.wmma(b_f, a_f, acc.after(st_all, kt, r_cmp, k_s)[tm_r, tn_r], *WMMA_ARG)).end(tn_r, tm_r, k_s)
  ti_p, tj_p = UOp.range(tm, 18), UOp.range(tn, 19)
  cmp_done = acc[ti_p, tj_p, 7].store(_pin_f32(acc.after(cmp_w)[ti_p, tj_p, 7].load(), cmp_w)).end(tj_p, ti_p, r_cmp)
  lp = UOp.group(cmp_done, b_ld).barrier().end(kt)
  acc_f = acc.after(lp)
  mi_o, tj_o, e_o = UOp.range(tm, 190), UOp.range(tn, 191), UOp.range(8, 192, AxisType.UPCAST)
  on, rp = block_n * bn + (wave_n * tn + tj_o) * 16 + e_o * 2 + lg, (wave_m * tm + mi_o) * 16 + col
  om_ok = rp < cnt_m
  om = om_ok.where(tok_idx.after(guard)[(off_m + rp).valid(om_ok)].load(), UOp.const(0, dtypes.int32)).cast(dtypes.weakint)
  kname = f"linear_{QUANT_NAMES[ggml_type]}_moe_wmma" if isinstance(ggml_type, int) else "linear_quant_moe_wmma"
  return out_g[om.valid(om_ok), on.valid(on < out_features)].store(acc_f[mi_o, tj_o, e_o].load().cast(out.dtype)).end(
    e_o, tj_o, mi_o, wave, lane, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

@functools.cache
def _rdna4_quant_x_uniq_kernel(xt_u:UOp, xsc_u:UOp, x:UOp, total_tiles:UOp|None=None, *, bk:int=128) -> UOp:
  # Quantize unique x_rows ONCE (per-k_tile scale, 8x less work & L2-resident xt_u when x_share=8!).
  x_rows, in_features = x.shape[0], x.shape[1]
  assert isinstance(x_rows, UOp) and isinstance(in_features, UOp)
  k_tiles, kg_n, k_per = in_features // bk, bk // 32, bk // 16
  rows_pw = 32 // kg_n
  r_blks = (x_rows + rows_pw - 1) // rows_pw
  gid, lane = UOp.range(r_blks * k_tiles, 0, AxisType.GLOBAL), UOp.range(32, -1, AxisType.WARP)
  rb, kt = gid // k_tiles, gid % k_tiles
  row_i, kg = rb * rows_pw + lane // kg_n, lane % kg_n
  r_ok, row_s = row_i < x_rows, row_i.minimum(x_rows - 1)
  if total_tiles is not None:
    guard = _nat("({{ if ((int)({0}) <= 0) return; 0; }})", dtypes.int32, total_tiles[0].load(), inline=False)
    x, xt_u, xsc_u = x.after(guard), xt_u.after(guard), xsc_u.after(guard)
  xf, z32 = x.flatten(), UOp.const(0, dtypes.uint32)
  u_buf, c_i = UOp.alloc((16,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(8, 20)
  fv = _amd_load(xf[row_s * in_features + kt * bk + kg * 32 + c_i * 4], 4)
  u_r = u_buf.after(UOp.group(u_buf[2 * c_i].store(_cvt_pk_f16(fv[0], fv[1])),
                              u_buf[2 * c_i + 1].store(_cvt_pk_f16(fv[2], fv[3]))).end(c_i))
  rm_buf, m_i = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(16, 21)
  rm_0 = rm_buf.after(rm_buf.after(u_r)[0].store(z32))
  rm = rm_buf.after(rm_buf[0].store(_pk_max_u16(rm_0.after(m_i)[0].load(), u_r[m_i].load() & 0x7fff7fff)).end(m_i))[0].load()
  rm = _pk_max_u16(rm, _lane_xor(rm, 1, dpp=True))
  if bk == 128: rm = _pk_max_u16(rm, _lane_xor(rm, 2, dpp=True))
  asc = _fast_fmax(_fast_fmax(_half(rm & 0xffff), _half(rm >> 16)) * UOp.const(1.0 / 448.0, dtypes.float32),
                   UOp.const(1.0 / 32768.0, dtypes.float32))
  inv_h2, ks_i, lg_i = _f32_to_h2(_fast_rcp(asc)), UOp.range(2, 22), UOp.range(2, 23)
  b_off = ks_i * 8 + lg_i * 4
  p0 = _h2x2_to_fp8_pk(u_r[b_off].load(), u_r[b_off + 1].load(), inv_h2)
  p1 = _h2x2_to_fp8_pk(u_r[b_off + 2].load(), u_r[b_off + 3].load(), inv_h2)
  st_xt = xt_u[row_s.valid(r_ok), kt * k_per + kg * 2 + ks_i, lg_i].store(UOp.stack(p0, p1)).end(lg_i, ks_i)
  st_sc = xsc_u[row_s.valid(r_ok & kg.eq(0)), kt].store(asc)
  return UOp.group(st_xt, st_sc).end(lane, gid).sink(arg=KernelInfo(name="rdna4_quant_x_uniq", opts_to_apply=()))

@functools.cache
def _rdna4_gemm_fp8_kernel(out:UOp, raw:UOp, xt:UOp, xsc:UOp, grid:UOp, tok_idx:UOp, tile_exp:UOp,
                           tile_off:UOp, tile_cnt:UOp, total_tiles:UOp, *, out_features:UOp,
                           in_features:UOp, ggml_type:int|UOp, x_share:int|UOp=1, tm:int|UOp=1,
                           qtypes:tuple[int, ...]|None=None, bk:int=128) -> UOp:
  # RDNA4 MoE FP8 WMMA kernel: bk=128 uses wm=2, wn=4 (8 waves, BM=32*tm, BN=64); bk=64 uses wm=1, wn=4 (4 waves, BM=16, BN=64).
  qts = qtypes if qtypes is not None else ((ggml_type,) if isinstance(ggml_type, int) else tuple(sorted(OTF_FP8_QUANTS)))
  wm, wn, bn = (2, 4, 64) if bk == 128 else (1, 4, 64)
  waves, threads, k_per, kg_n = wm * wn, wm * wn * 32, bk // 16, bk // 32
  b_iters = (bn * kg_n) // threads
  m_tiles_tot, x_rows = tile_exp.shape[0], xt.shape[0]
  assert isinstance(m_tiles_tot, UOp) and isinstance(x_rows, UOp)
  n_blks, k_tiles, k_sb = (out_features + bn - 1) // bn, in_features // bk, in_features // 256
  gid = UOp.range(m_tiles_tot * n_blks, 0, AxisType.GLOBAL)
  block_m, block_n = gid // n_blks, gid % n_blks
  lane, wave = UOp.range(32, -1, AxisType.WARP), UOp.range(waves, 2, AxisType.LOCAL)
  wave_m, wave_n = (wave // wn, wave % wn) if wm > 1 else (UOp.const(0, dtypes.weakint), wave)
  tid, col, lg = wave * 32 + lane, lane % 16, lane // 16
  guard = _nat("({{ if ((int)({0}) >= (int)({1})) return; 0; }})", dtypes.int32, block_m, total_tiles[0].load(), inline=False)
  exp_id = tile_exp.after(guard)[block_m].load().cast(dtypes.weakint)
  cnt_m = tile_cnt.after(guard)[block_m].load().cast(dtypes.weakint)
  off_m = tile_off.after(guard)[block_m].load().cast(dtypes.weakint)
  raw_g, xt_g, xsc_g, out_g, gdep = raw.after(guard), xt.after(guard), xsc.after(guard), out.after(guard), (guard,)
  raw_u32 = _qraw_u32(raw_g)
  src_rows = UOp.alloc((tm,), dtypes.weakint, addrspace=AddrSpace.REG)
  mi_s = UOp.range(tm, 90)
  rp_s = (wave_m * tm + mi_s) * 16 + col
  ok_s = rp_s < cnt_m
  sr_s = (ok_s.where(tok_idx.after(guard)[(off_m + rp_s).valid(ok_s)].load(), UOp.const(0, dtypes.int32)).cast(dtypes.weakint) // x_share
          ).maximum(0).minimum(x_rows - 1)
  src_r = src_rows.after(src_rows.after(guard)[mi_s].store(sr_s).end(mi_s))
  single_buf = bk >= 128
  w_str_u32 = bk // 4 + 2  # +8B pad -> conflict-free ds_load_b64, single-buf stays <9KB LDS (2x occupancy!)
  B_u32 = UOp.alloc((1 if single_buf else 2, bn, w_str_u32), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  Bsc_lds = UOp.alloc((1 if single_buf else 2, bn), dtypes.float32, addrspace=AddrSpace.LOCAL)
  acc = UOp.alloc((tm, 8), dtypes.float32, addrspace=AddrSpace.REG)
  sub_acc, eps = UOp.alloc((8,), dtypes.float32, addrspace=AddrSpace.REG), UOp.const(1e-30, dtypes.float32)
  acc = acc.after(acc.after(guard).store(acc.const_like(0.0)))
  sink_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  s0_m = sink_r.after(guard)[0].store(UOp.const(0, dtypes.int32))
  wreg_n = {MXFP4: (5, 5), NVFP4: (5, 5), Q8_0: (9, 9), Q4_K: (5, 5), Q5_K: (7, 7), Q6_K: (8, 8), Q3_K: (7, 7),
            IQ4_XS: (5, 5), IQ4_NL: (5, 5), Q2_K: (10, 4), IQ3_S: (6, 6), IQ3_XXS: (4, 4), IQ2_S: (5, 5),
            IQ2_XS: (4, 4), IQ2_XXS: (3, 3), IQ1_S: (3, 3)}
  w_reg_m = {q: UOp.alloc((b_iters, wreg_n[q][0 if bk == 64 else 1]), dtypes.uint32, addrspace=AddrSpace.REG) for q in qts}

  def load_b_reg_q(q:int, kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    rq = _qraw(raw_g, q)
    ru, rd = raw_u32.after(*dep), rq.after(*dep)
    e_u32 = exp_id * ((out_features * in_features * QUANT_SIZES[q] // 256) // 4)
    e_rd = exp_id * ((out_features * in_features * QUANT_SIZES[q] // 256) // rq.dtype.itemsize)
    bi = UOp.range(b_iters, rid)
    bp = tid + bi * threads
    gn, bg_full = (block_n * bn + bp // kg_n).minimum(out_features - 1), bp % kg_n
    if bk == 64:
      assert q == MXFP4
      a32 = (e_rd + (gn * (in_features // 32) + kt * 2) * 17) // 4 + bg_full * 4
      uv = _v4(_amd_load(ru[a32], 4)) + [ru[a32 + 4].load()]
    else:
      uv = _fp8_load_b128(q, ru, rd, gn, bg_full, kt, k_sb, in_features, e_u32, e_rd)
    return UOp.group(*(w_reg_m[q].after(*dep)[bi, j].store(v) for j, v in enumerate(uv))).end(bi)

  def load_b_reg(kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    return _qswitch(ggml_type, [(q, load_b_reg_q(q, kt, dep, rid)) for q in qts])

  def store_b_lds(buf_i:int|UOp, bmap:dict[int, UOp], kt:UOp, dep:tuple[UOp, ...], rid:int) -> UOp:
    dst, sdst = B_u32.after(*dep)[buf_i], Bsc_lds.after(*dep)[buf_i]
    bi = UOp.range(b_iters, rid)
    bp = tid + bi * threads
    bn_i, bg, base_l = bp // kg_n, bp % kg_n, (lane // 4) * 4
    gn = (block_n * bn + bn_i).minimum(out_features - 1)
    gbg, sub = kt * kg_n + bg, (kt * kg_n + bg) % 8
    t8, sc_r, dep_b = UOp.alloc((8,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.alloc((1,), dtypes.float32, addrspace=AddrSpace.REG), (*dep, bi)
    def put_r(fn_w:Callable[[UOp], UOp], sc:UOp) -> UOp:
      jr = UOp.range(8, rid + 1)
      return UOp.group(t8.after(*dep_b)[jr].store(fn_w(jr)).end(jr), sc_r.after(*dep_b)[0].store(sc))
    def put_r4(fn_pair:Callable[[UOp], tuple[UOp, UOp]], sc:UOp, stride2:bool=False) -> UOp:
      jr = UOp.range(4, rid + 1)
      w0, w1 = fn_pair(jr)
      i0, i1 = (2 * jr, 2 * jr + 1) if stride2 else (jr, jr + 4)
      return UOp.group(UOp.group(t8.after(*dep_b)[i0].store(w0), t8.after(*dep_b)[i1].store(w1)).end(jr), sc_r.after(*dep_b)[0].store(sc))
    def reg_u32(n:int, fn:Callable[[UOp], UOp], r_id:int) -> UOp:
      arr, ri = UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(n, r_id)
      return arr.after(arr.after(*dep_b)[ri].store(fn(ri)).end(ri))
    def scale_fn(tsc_need:UOp) -> tuple[UOp, UOp]:
      tsc = _fast_fmax(tsc_need, eps)
      return _fast_rcp(tsc), tsc
    def mx_fn(em:UOp) -> tuple[UOp, UOp]: return em, _e8m0_halved(em) * UOp.const(1.0 / 16.0, dtypes.float32)
    def _deq_q(q:int) -> UOp:
      breg = bmap[q]
      if bk == 64:
        assert q == MXFP4
        e_rd = exp_id * (out_features * in_features * 17 // 32)
        h2 = (((e_rd + (gn * (in_features // 32) + kt * 2) * 17) // 2) & 1).cast(dtypes.uint32)
        rem = h2 * 2 + bg.cast(dtypes.uint32)
        e = (breg[bi, 0].load() >> (rem * 8)) & 255
        em = e.maximum(_lane_xor(e, 1, dpp=True))
        ref_e, meta = mx_fn(em)
        l0, l1 = _mx_fp8_luts(e, ref_e)
        def mx64_pair(j:UOp) -> tuple[UOp, UOp]:
          lo, hi = breg[bi, j].load(), breg[bi, j + 1].load()
          pw = rem.eq(3).where(hi, _perm_alignbyte(hi, lo, (rem + 1) & 3))
          return (_amd_byte_perm(l1, l0, pw & 0x07070707) | ((pw & 0x08080808) << 4),
                  _amd_byte_perm(l1, l0, (pw >> 4) & 0x07070707) | (pw & 0x80808080))
        return put_r4(mx64_pair, meta)
      return _fp8_dequant_b128(q, lambda j: breg[bi, j].load(), grid, bg, gbg, sub, lane, base_l, put_r, put_r4, reg_u32, scale_fn, mx_fn, rid)
    f_done = _qswitch(ggml_type, [(q, _deq_q(q)) for q in qts])
    t8_r, sc_v = t8.after(f_done), sc_r.after(f_done)[0].load()
    k_st = UOp.range(4, rid + 4)
    st_b = _lds_st2(dst[bn_i, bg * 8 + k_st * 2],
                    t8_r[k_st * 2].load(), t8_r[k_st * 2 + 1].load(), sink_r, f_done, k_st).end(k_st)
    r_sc = UOp.range(bg.eq(0).cast(dtypes.weakint), rid + 5)
    st_s = _lds_st1(sdst.after(f_done, r_sc)[bn_i], sc_v, sink_r, f_done, r_sc).end(r_sc)
    return UOp.group(st_b, st_s).end(bi)

  def _wmma_body(kt_cur:UOp, W_r:UOp, Wsc_r:UOp, dep:tuple[UOp, ...]) -> UOp:
    mi_r = UOp.range(tm, 130)
    sr_i = src_r[mi_r].load()
    wsc_v = [Wsc_r[wave_n * 16 + lg * 8 + e].load() for e in range(8)]
    sa_deps = (*dep, mi_r)
    sa = sub_acc.after(sub_acc.after(*sa_deps).store(sub_acc.const_like(0.0)))
    kg_r = UOp.range(k_per, 101)
    bv = _amd_load(xt_g[sr_i, kt_cur * k_per + kg_r, lg, 0], 2).bitcast(dtypes.fp8e4m3)
    w_f8 = UOp.stack(W_r[wave_n * 16 + col, kg_r * 4 + lg * 2].load(),
                     W_r[wave_n * 16 + col, kg_r * 4 + lg * 2 + 1].load()).bitcast(dtypes.fp8e4m3)
    w_op = sub_acc.store(UOp.wmma(w_f8, bv, sa.after(kg_r), *WMMA_ARG)).end(kg_r)
    xs_v = xsc_g[sr_i, kt_cur].load()
    upd = UOp.group(*(acc[mi_r, e].store(acc.after(*sa_deps)[mi_r, e].load() +
                                         sub_acc.after(w_op)[e].load() * (wsc_v[e] * xs_v)) for e in range(8)))
    return upd.end(mi_r)

  if single_buf:
    # Single-buffered pipelined loop (<9KB LDS -> 2x occupancy + 0% bank conflicts!): preload kt=0, then store -> bar -> load(next) + wmma -> bar.
    init_b = load_b_reg(UOp.const(0, dtypes.weakint), gdep + (s0_m,), 33)
    kt1 = UOp.range(k_tiles, 10)
    st_w = store_b_lds(0, {q: w_reg_m[q].after(init_b, kt1) for q in qts}, kt1, gdep + (s0_m, init_b, kt1), 48)
    b1 = _lds_barrier(sink_r, st_w, bid=2)
    r_ld = UOp.range((kt1 + 1 < k_tiles).cast(dtypes.weakint), 11)
    ld_nxt = load_b_reg((kt1 + 1).minimum(k_tiles - 1), gdep + (b1, kt1, r_ld), 34).end(r_ld)
    fl = _wmma_body(kt1, B_u32.after(b1)[0], Bsc_lds.after(b1)[0], (b1, kt1))
    mi_p = UOp.range(tm, 131)
    fl_p = acc[mi_p, 7].store(_pin_f32(acc.after(fl)[mi_p, 7].load(), fl)).end(mi_p)
    lp = _lds_barrier(sink_r, ld_nxt, fl_p, bid=3).end(kt1)
  else:
    kt = UOp.range(k_tiles + 1, 10)
    kt_ld, kt_c, do_cmp, do_st = kt.minimum(k_tiles - 1), (kt - 1).maximum(0), kt > 0, kt < k_tiles
    bc, bn_b = kt_c % 2, kt % 2
    br_v = load_b_reg(kt_ld, gdep + (s0_m, kt), 34)
    r_cmp = UOp.range(do_cmp.cast(dtypes.weakint), 12)
    fl = _wmma_body(kt_c, B_u32.after(*gdep, s0_m, kt, r_cmp, br_v)[bc], Bsc_lds.after(*gdep, s0_m, kt, r_cmp, br_v)[bc],
                    gdep + (s0_m, kt, r_cmp, br_v))
    mi_p = UOp.range(tm, 131)
    cmp_done = acc[mi_p, 7].store(_pin_f32(acc.after(fl)[mi_p, 7].load(), fl)).end(mi_p, r_cmp)
    r_st = UOp.range(do_st.cast(dtypes.weakint), 11)
    st_w = store_b_lds(bn_b, {q: w_reg_m[q].after(br_v) for q in qts}, kt_ld, gdep + (s0_m, kt, r_st, br_v), 48).end(r_st)
    lp = _lds_barrier(sink_r, cmp_done, st_w, bid=2).end(kt)
  acc_f = acc.after(lp)
  kname = f"linear_{QUANT_NAMES[ggml_type]}_fp8_wmma" if isinstance(ggml_type, int) else "linear_quant_fp8_wmma"
  mi_o, e_o = UOp.range(tm, 191), UOp.range(8, 192, AxisType.UPCAST)
  on, rp = block_n * bn + wave_n * 16 + lg * 8 + e_o, (wave_m * tm + mi_o) * 16 + col
  om_ok = rp < cnt_m
  om = om_ok.where(tok_idx.after(guard)[(off_m + rp).valid(om_ok)].load(), UOp.const(0, dtypes.int32)).cast(dtypes.weakint)
  return out_g[om.valid(om_ok), on.valid(on < out_features)].store(acc_f[mi_o, e_o].load().cast(out.dtype)).end(
    e_o, mi_o, wave, lane, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

def _lds_barrier(sink_r:UOp, *deps:UOp, bid:int=0) -> UOp:
  v = (sink_r.after(*deps) if deps else sink_r)[0].load()
  b = _nat(f'({{{{ int _x = ({{0}}); __asm__ volatile("s_wait_dscnt 0" ::: "memory"); '
           f'__builtin_amdgcn_s_barrier(); _x ^ {bid}; }}}})',
           dtypes.int32, v, inline=False)
  return (sink_r.after(*deps) if deps else sink_r)[0].store(b)

def _sched_barrier(sink_r:UOp, *deps:UOp, bid:int=0) -> UOp:
  v = (sink_r.after(*deps) if deps else sink_r)[0].load()
  b = _nat(f"({{{{ int _x = ({{0}}); __builtin_amdgcn_sched_barrier(0); _x ^ {bid}; }}}})", dtypes.int32, v, inline=False)
  return (sink_r.after(*deps) if deps else sink_r)[0].store(b)

def _lds_st1(ptr:UOp, v:UOp, sink_r:UOp, *deps:UOp) -> UOp:
  st = _nat("({{ *({0}) = ({1}); 0; }})", dtypes.int32, ptr, v, inline=False)
  return (sink_r.after(*deps) if deps else sink_r)[0].store(st)

def _lds_st2(ptr:UOp, v0:UOp, v1:UOp, sink_r:UOp, *deps:UOp) -> UOp:
  st = _nat("({{ typedef unsigned int _u2 __attribute__((ext_vector_type(2))); "
            "*((_u2*)(__builtin_assume_aligned(({0}), 8))) = (_u2){{(unsigned int)({1}), (unsigned int)({2})}}; 0; }})",
            dtypes.int32, ptr, v0, v1, inline=False)
  return (sink_r.after(*deps) if deps else sink_r)[0].store(st)

def _rfl(v:UOp) -> UOp: return _nat("__builtin_amdgcn_readfirstlane((int)({0}))", dtypes.int32, v.cast(dtypes.int32), inline=False)

@functools.cache
def _rdna4_quant_x_rm_lg_kernel(xt:UOp, xsc:UOp, x:UOp, *, valid_tokens:UOp|None=None) -> UOp:
  # 1-kernel register-cached row amax + 100% coalesced b128 w_cnt=8 direct f16->f32->fp8 quantizer (for bk=128).
  tok, k_tiles = xt.shape[0], xt.shape[1]
  assert isinstance(tok, UOp) and isinstance(k_tiles, UOp)
  v_tok = valid_tokens.minimum(tok).maximum(1) if valid_tokens is not None else tok
  n_c128, w_cnt = k_tiles * 16, 8
  threads = w_cnt * 32
  iters_c = (n_c128 + threads - 1) // threads
  gid = UOp.range(v_tok, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(w_cnt, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tid = wave * 32 + lane
  x_u32, z32 = x.flatten().bitcast(dtypes.uint32), UOp.const(0, dtypes.uint32)
  xt_v2 = xt.reshape(tok, k_tiles, 2, 4, 2, 2)
  reg = UOp.alloc((iters_c, 4), dtypes.uint32, addrspace=AddrSpace.REG)
  rm_buf = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  rm_0 = rm_buf.after(rm_buf[0].store(z32))
  ci = UOp.range(iters_c, 10)
  c_idx = ci * threads + tid
  c_ok, c_s = c_idx < n_c128, c_idx.minimum(n_c128 - 1)
  v = _amd_load(x_u32[gid * (n_c128 * 4) + c_s * 4], 4, stream=True)
  mt = _pk_max_u16(_pk_max_u16(v[0] & 0x7fff7fff, v[1] & 0x7fff7fff), _pk_max_u16(v[2] & 0x7fff7fff, v[3] & 0x7fff7fff))
  st_reg = UOp.group(*(reg.after(ci)[ci, j].store(v[j]) for j in range(4)),
                     rm_buf[0].store(_pk_max_u16(rm_0.after(ci)[0].load(), c_ok.where(mt, z32)))).end(ci)
  rm = rm_buf.after(st_reg)[0].load()
  for msk in (16, 8, 4, 2, 1): rm = _pk_max_u16(rm, _lane_xor(rm, msk, dpp=True))
  w_lds = UOp.alloc((w_cnt,), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  sink_q = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  s0_q = sink_q[0].store(UOp.const(0, dtypes.int32))
  r_l0 = UOp.range(lane.eq(0).cast(dtypes.weakint), 15)
  st_wl = _lds_st1(w_lds[wave], rm, sink_q, s0_q, st_reg, r_l0).end(r_l0)
  w_r = w_lds.after(_lds_barrier(sink_q, st_wl, bid=1))
  rma_buf = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  rma_0 = rma_buf.after(rma_buf[0].store(z32))
  wi = UOp.range(w_cnt, 12)
  rm_all = rma_buf.after(rma_buf[0].store(_pk_max_u16(rma_0.after(wi)[0].load(), w_r[wi].load())).end(wi))[0].load()
  asc = _fast_fmax(_fast_fmax(_half(rm_all & 0xffff), _half(rm_all >> 16)) * UOp.const(1.0 / 448.0, dtypes.float32),
                   UOp.const(1.0 / 32768.0, dtypes.float32))
  inv_h2, reg_r = _f32_to_h2(_fast_rcp(asc).cast(dtypes.half).float()), reg.after(st_reg)
  co = UOp.range(iters_c, 11)
  co_idx = co * threads + tid
  co_ok = co_idx < n_c128
  kto, p4, sub4 = co_idx // 16, (co_idx // 4) % 4, co_idx % 4
  pk0 = _h2x2_to_fp8_pk(reg_r[co, 0].load(), reg_r[co, 1].load(), inv_h2)
  pk1 = _h2x2_to_fp8_pk(reg_r[co, 2].load(), reg_r[co, 3].load(), inv_h2)
  st_xt = xt_v2[gid, kto.valid(co_ok), sub4 & 1, p4, sub4 >> 1].store(UOp.stack(pk0, pk1)).end(co)
  st_sc = xsc[gid.valid(tid.eq(0))].store(asc)
  return UOp.group(st_xt, st_sc).end(lane, wave, gid).sink(arg=KernelInfo(name="rdna4_quant_x_rm_lg", opts_to_apply=()))

@functools.cache
def _rdna4_row_amax_kernel(xsc:UOp, x:UOp) -> UOp:
  # 1 wave (32 lanes) per row, 100% coalesced b128 (K%256==0) / b64 (K%128==0) / b32 (K%64==0) loads, ZERO LDS, ZERO barriers!
  m_tiles, x_rows, in_features = xsc.shape[0], x.shape[0], x.shape[1]
  assert isinstance(m_tiles, UOp) and isinstance(x_rows, UOp) and isinstance(in_features, UOp)
  use_256, use_128 = (in_features % 256).eq(0), (in_features % 128).eq(0)
  k_chunks = use_256.where(in_features // 256, use_128.where(in_features // 128, in_features // 64))
  gid, lane = UOp.range(m_tiles * 16, 0, AxisType.GLOBAL), UOp.range(32, -1, AxisType.WARP)
  r_ok, src_row = gid < x_rows, gid.minimum(x_rows - 1)
  x_u32, lim = x.flatten().bitcast(dtypes.uint32), x_rows * (in_features // 2)
  rm_buf = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  rm_buf = rm_buf.after(rm_buf[0].store(UOp.const(0, dtypes.uint32)))
  kc = UOp.range(k_chunks, 10)
  v4 = _amd_load(x_u32[(src_row * (in_features // 2) + kc * 128 + lane * 4).minimum(lim - 4)], 4)
  m4 = _pk_max_u16(_pk_max_u16(v4[0] & 0x7fff7fff, v4[1] & 0x7fff7fff), _pk_max_u16(v4[2] & 0x7fff7fff, v4[3] & 0x7fff7fff))
  v2 = _amd_load(x_u32[(src_row * (in_features // 2) + kc * 64 + lane * 2).minimum(lim - 2)], 2)
  m2 = _pk_max_u16(v2[0] & 0x7fff7fff, v2[1] & 0x7fff7fff)
  m1 = x_u32[(src_row * (in_features // 2) + kc * 32 + lane).minimum(lim - 1)].load() & 0x7fff7fff
  rm_d = rm_buf[0].store(_pk_max_u16(rm_buf.after(kc)[0].load(), use_256.where(m4, use_128.where(m2, m1)))).end(kc)
  rm = rm_buf.after(rm_d)[0].load()
  rm = _pk_max_u16(rm, _lane_xor(rm, 1, dpp=True))
  rm = _pk_max_u16(rm, _lane_xor(rm, 2, dpp=True))
  for msk in (4, 8, 16): rm = _pk_max_u16(rm, _lane_bpermute(lane ^ msk, rm))
  asc = _fast_fmax(_fast_fmax(_half(rm & 0xffff), _half(rm >> 16)) * UOp.const(1.0 / 448.0, dtypes.float32),
                   UOp.const(1.0 / 32768.0, dtypes.float32))
  return xsc[gid // 16, (gid % 16).valid(lane.eq(0))].store(r_ok.where(asc, UOp.const(0.0, dtypes.float32))).end(lane, gid).sink(
    arg=KernelInfo(name="rdna4_row_amax", opts_to_apply=()))

@functools.cache
def _rdna4_quant_x_apply_kernel(xt:UOp, xsc:UOp, x:UOp) -> UOp:
  # 1-pass ZERO-LDS ZERO-BARRIER coalesced FP8 fragment quantizer (works for ANY K % 64 == 0!).
  m_tiles, k_steps, x_rows = xt.shape[0], xt.shape[1], x.shape[0]
  assert isinstance(m_tiles, UOp) and isinstance(k_steps, UOp) and isinstance(x_rows, UOp)
  use_128 = (k_steps % 8).eq(0)
  kg_n, w_cnt = use_128.where(8, 4), use_128.where(4, 2)
  k_chunks = k_steps // kg_n
  gid = UOp.range(m_tiles * k_chunks, 0, AxisType.GLOBAL)
  wave, lane = UOp.range(w_cnt, 1, AxisType.LOCAL), UOp.range(32, -1, AxisType.WARP)
  tid, mt, kc = wave * 32 + lane, gid // k_chunks, gid % k_chunks
  row16, kg, z32 = tid // kg_n, tid % kg_n, UOp.const(0, dtypes.uint32)
  r_ok, src_row = (mt * 16 + row16) < x_rows, (mt * 16 + row16).minimum(x_rows - 1)
  asc = _fast_fmax(xsc[mt, row16].load(), UOp.const(1.0 / 32768.0, dtypes.float32))
  inv_h2 = _f32_to_h2(_fast_rcp(asc).cast(dtypes.half).float())
  x_u32 = x.flatten().bitcast(dtypes.uint32)
  ks = kc * kg_n + kg
  base = src_row * (k_steps * 8) + ks * 8
  us = [v for c in range(2) for v in _v4(_amd_load(x_u32[base + c * 4], 4))]
  pks = [r_ok.where(_h2x2_to_fp8_pk(us[2 * i], us[2 * i + 1], inv_h2), z32) for i in range(4)]
  sts = [xt[mt, ks, lg_i * 16 + row16].store(UOp.stack(pks[lg_i * 2], pks[lg_i * 2 + 1])) for lg_i in (0, 1)]
  return UOp.group(*sts).end(lane, wave, gid).sink(arg=KernelInfo(name="rdna4_quant_x_apply", opts_to_apply=()))

@functools.cache
def _rdna4_gemm_fp8_dense_kernel(out:UOp, raw:UOp, xt:UOp, xsc:UOp, grid:UOp, *, out_features:UOp, in_features:UOp,
                                 ggml_type:int|UOp, tm:int|UOp, tn:int|UOp, bk:int, wm:int|UOp=4, wn:int|UOp=2,
                                 wk:int|UOp=1, single_buf:bool|UOp=False, qtypes:tuple[int, ...]|None=None) -> UOp:
  # Double/single-buffered W_lds, 1-2 LDS-only barriers/slab (ZERO s_wait_loadcnt!), online register wRef, per-row xsc, optional in-WG split-K (wk=2).
  # Exact 1:1 thread mapping per wave_k group: (wm * wn * 32) == bn * 4 (16 wts/thr for bk=64, 32 wts/thr for bk=128; ZERO idle waves!).
  qts = qtypes if qtypes is not None else ((ggml_type,) if isinstance(ggml_type, int) else tuple(sorted(OTF_FP8_QUANTS)))
  bm, bn, waves = wm * tm * 16, wn * tn * 16, wm * wn * wk
  threads, ns = waves * 32, bk // 16
  assert bk in (64, 128)
  m_tiles_tot, tok_out = xt.shape[0], out.shape[0]
  assert isinstance(m_tiles_tot, UOp) and isinstance(tok_out, UOp)
  m_blks, n_blks, k_tiles, k_sb = (tok_out + bm - 1) // bm, (out_features + bn - 1) // bn, in_features // bk, in_features // 256
  kt_pw = k_tiles // wk
  gid = UOp.range(m_blks * n_blks, 0, AxisType.GLOBAL)
  swz = (m_blks % 4).eq(0).where(4, (m_blks % 2).eq(0).where(2, 1))
  grp, in_grp = gid // (swz * n_blks), gid % (swz * n_blks)
  block_m, block_n = grp * swz + in_grp % swz, in_grp // swz
  lane, wave = UOp.range(32, -1, AxisType.WARP), UOp.range(waves, 2, AxisType.LOCAL)
  tid, col, lg = wave * 32 + lane, lane % 16, lane // 16
  wave_k, wave_mn = wave % wk, wave // wk
  wave_m, wave_n = wave_mn // wn, wave_mn % wn
  raw_u32 = _qraw_u32(raw)
  g_lds_m = _load_grid_lds(grid, ggml_type, tid, threads, expand_iq3x=False) if bk == 128 else grid
  w_str_u32 = bk // 4 + 2  # +8 byte pad -> conflict-free ds_load_b64
  nbuf = single_buf.where(wk, 2 * wk) if isinstance(single_buf, UOp) else (wk if single_buf else 2 * wk)
  W_lds_u32 = UOp.alloc((nbuf, bn, w_str_u32), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  sRef = UOp.alloc((wk, bn), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  sRatio = UOp.alloc((nbuf, bn), dtypes.float32, addrspace=AddrSpace.LOCAL)
  sRatioTag = UOp.alloc((nbuf, bn), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  sFlag = UOp.alloc((nbuf, wn), dtypes.uint32, addrspace=AddrSpace.LOCAL)
  acc = UOp.alloc((tm, tn, 8), dtypes.float32, addrspace=AddrSpace.REG)
  ref_r = UOp.alloc((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  sink_r = UOp.alloc((1,), dtypes.int32, addrspace=AddrSpace.REG)
  z_u, z_f, one_f, eps = UOp.const(0, dtypes.uint32), UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32), UOp.const(1e-30, dtypes.float32)
  # Init LDS via _nat stores + _lds_barrier (zero Ops.STORE to LOCAL -> zero __syncthreads()!)
  s0_init = UOp.group(sink_r[0].store(UOp.const(0, dtypes.int32)), g_lds_m) if bk == 128 else sink_r[0].store(UOp.const(0, dtypes.int32))
  r_it1 = UOp.range((tid < nbuf * bn).cast(dtypes.weakint), 20)
  p_rt = tid.minimum(nbuf * bn - 1)
  st_rt0 = _lds_st1(sRatioTag[p_rt // bn, p_rt % bn], z_u, sink_r, s0_init, r_it1).end(r_it1)
  r_it2 = UOp.range((tid < nbuf * wn).cast(dtypes.weakint), 21)
  p_fl = tid.minimum(nbuf * wn - 1)
  st_fl0 = _lds_st1(sFlag[p_fl // wn, p_fl % wn], z_u, sink_r, s0_init, r_it2).end(r_it2)
  init_done = _lds_barrier(sink_r, s0_init, acc.store(acc.const_like(0.0)), ref_r[0].store(z_u), st_rt0, st_fl0, bid=1)
  tid_k = wave_mn * 32 + lane
  bn_i, bg = tid_k // 4, tid_k % 4
  qg, hg, base_l = bg // 2, bg & 1, (lane // 4) * 4
  gn = (block_n * bn + bn_i).minimum(out_features - 1)
  xt_u32, ksteps_g = xt.flatten(), in_features // 16
  mt_base = block_m * (wm * tm) + wave_m * tm

  wreg_n = {MXFP4: (3, 5), NVFP4: (3, 5), Q8_0: (5, 9), Q4_K: (3, 5), Q5_K: (5, 7), Q6_K: (8, 8), Q3_K: (7, 7),
            IQ4_XS: (3, 5), IQ4_NL: (3, 5), Q2_K: (6, 4), IQ3_S: (5, 6), IQ3_XXS: (3, 4), IQ2_S: (5, 5),
            IQ2_XS: (4, 4), IQ2_XXS: (3, 3), IQ1_S: (3, 3)}
  w_reg = {q: UOp.alloc((wreg_n[q][0 if bk == 64 else 1],), dtypes.uint32, addrspace=AddrSpace.REG) for q in qts}

  def load_b_reg_q(q:int, kt_v:UOp, dep:tuple[UOp, ...]) -> UOp:
    rq = _qraw(raw, q)
    ru, rd = raw_u32.after(*dep), rq.after(*dep)
    if bk == 64:  # 16 weights/thread (bg=0..3: qg=0..1, hg=0..1)
      gbg = kt_v * 2 + qg
      sub, sb = gbg % 8, gn * k_sb + gbg // 8
      if q == MXFP4:
        a32 = ((gn * (in_features // 32) + kt_v * 2) * 17) // 4 + bg * 2
        v2 = _amd_load(ru[a32], 2)
        uv = [v2[0], v2[1], ru[a32 + 2].load()]
      elif q == Q8_0:
        b32 = (gn * (in_features // 64) + kt_v) * 17
        off = bg.eq(0).where(0, bg.eq(1).where(4, bg.eq(2).where(9, 13)))
        uv = _v4(_amd_load(ru[b32 + off], 4)) + [ru[b32 + bg.eq(0).where(4, 8)].load()]
      elif q == Q4_K:
        b, pair = sb * 36, kt_v % 4
        v2 = _amd_load(ru[b + 4 + pair * 8 + bg * 2], 2)
        uv = [v2[0], v2[1], ru[b + bg].load()]
      elif q == Q5_K:
        b, pair = sb * 44, kt_v % 4
        qs2, qh2 = _amd_load(ru[b + 12 + pair * 8 + bg * 2], 2), _amd_load(ru[b + 4 + bg * 2], 2)
        uv = [qs2[0], qs2[1], qh2[0], qh2[1], ru[b + bg].load()]
      elif q == Q6_K:
        b, s4 = sb * 105, sub // 4
        ql = _v4(_amd_load(rd[b + s4 * 32 + qg * 16 + hg * 8], 8).bitcast(dtypes.uint32))
        qh = _amd_load(rd[b + 64 + s4 * 16 + (hg * 2 + qg) * 4], 4).bitcast(dtypes.uint32)
        uv = ql + [qh[0], qh[1], rd[b + 96 + sub].load().cast(dtypes.uint32), rd[b + 104].load().cast(dtypes.uint32)]
      elif q == Q3_K:
        b, s4, p_idx = sb * 55, sub // 4, hg * 2 + qg
        hm = _amd_load(rd[b + p_idx * 4], 4).bitcast(dtypes.uint32)
        qs = _amd_load(rd[b + 16 + s4 * 16 + p_idx * 4], 4).bitcast(dtypes.uint32)
        uv = [hm[0], hm[1], qs[0], qs[1], rd[b + 48 + (sub % 4)].load().cast(dtypes.uint32),
              rd[b + 52 + (sub & 1)].load().cast(dtypes.uint32), rd[b + 54].load().cast(dtypes.uint32)]
      elif q == IQ4_XS:
        b = sb * 34
        v2 = _amd_load(ru[b + 2 + sub * 4 + hg * 2], 2)
        uv = [v2[0], v2[1], ru[b + hg].load()]
      elif q == Q2_K:
        b32 = sb * 21
        uv = _v4(_amd_load(ru[b32 + 4 + (sub // 4) * 8 + hg * 4], 4)) + [ru[b32 + sub // 2].load(), ru[b32 + 20].load()]
      elif q == IQ3_S:
        b = sb * 55
        uv = [_amd_load(rd[b + 1 + sub * 4 + hg * 2], 2).bitcast(dtypes.uint32)[0], rd[b + 37 + sub * 2 + hg].load().cast(dtypes.uint32),
              rd[b + 33 + sub // 2].load().cast(dtypes.uint32), rd[b + 53 + sub // 4].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
      elif q == IQ3_XXS:
        b = sb * 49
        uv = [_amd_load(rd[b + 1 + sub * 4 + hg * 2], 2).bitcast(dtypes.uint32)[0],
              _amd_load(rd[b + 33 + sub * 2], 2).bitcast(dtypes.uint32)[0], rd[b].load().cast(dtypes.uint32)]
      elif q == NVFP4:
        b = (gn * (in_features // 64) + kt_v) * 9
        v2 = _amd_load(ru[b + 1 + qg * 4 + hg * 2], 2)
        uv = [v2[0], v2[1], ru[b].load()]
      elif q == IQ4_NL:
        b = (gn * (in_features // 32) + gbg) * 9
        v2 = _amd_load(rd[b + 1 + hg * 4], 4).bitcast(dtypes.uint32)
        uv = [v2[0], v2[1], rd[b].load().cast(dtypes.uint32)]
      elif q == IQ1_S:
        b = sb * 25
        uv = [rd[b + 1 + sub * 2 + hg].load().cast(dtypes.uint32),
              rd[b + 17 + sub].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
      else:  # IQ2_S
        b = sb * 41
        uv = [rd[b + 1 + sub * 2 + hg].load().cast(dtypes.uint32), rd[b + 17 + sub * 2 + hg].load().cast(dtypes.uint32),
              rd[b + 33 + sub // 2].load().cast(dtypes.uint32), rd[b + 37 + sub // 2].load().cast(dtypes.uint32), rd[b].load().cast(dtypes.uint32)]
    else: uv = _fp8_load_b128(q, ru, rd, gn, bg, kt_v, k_sb, in_features)
    return UOp.group(*(w_reg[q].after(*dep)[j].store(v) for j, v in enumerate(uv)))

  def load_b_reg(kt_v:UOp, dep:tuple[UOp, ...]) -> UOp:
    return _qswitch(ggml_type, [(q, load_b_reg_q(q, kt_v, dep)) for q in qts])

  def store_b_lds(buf_i:UOp, bmap:dict[int, UOp], kt_v:UOp, dep:tuple[UOp, ...], rid:int, allow_upd:UOp|bool=True, kt_tag:UOp|None=None) -> UOp:
    dst, rat_d, rtag_d, flg_d = W_lds_u32.after(*dep)[buf_i], sRatio.after(*dep)[buf_i], sRatioTag.after(*dep)[buf_i], sFlag.after(*dep)
    tag = ((kt_v if kt_tag is None else kt_tag) + 1).cast(dtypes.uint32)
    t_out = UOp.alloc((4 if bk == 64 else 8,), dtypes.uint32, addrspace=AddrSpace.REG)
    nr_r, rat_r, upd_r = (UOp.alloc((1,), dt, addrspace=AddrSpace.REG) for dt in (dtypes.uint32, dtypes.float32, dtypes.bool))
    def _done(st_t:UOp, new_r_u:UOp, rat_v:UOp, upd:UOp) -> UOp:
      return UOp.group(st_t, nr_r.after(*dep)[0].store(new_r_u), rat_r.after(*dep)[0].store(rat_v), upd_r.after(*dep)[0].store(upd))
    def _upd_ref(tsc_need:UOp) -> tuple[UOp, UOp, UOp, UOp]:
      old_u = (_nat("({{ unsigned int _v = ({0}); __builtin_amdgcn_s_setprio(2); _v; }})", dtypes.uint32, ref_r.after(*dep)[0].load(), inline=False)
               if bk == 64 else ref_r.after(*dep)[0].load())
      old_r = old_u.bitcast(dtypes.float32)
      upd = (tsc_need > old_r) & allow_upd if isinstance(allow_upd, UOp) else (tsc_need > old_r)
      new_r = upd.where(_fast_fmax(tsc_need * UOp.const(8.0, dtypes.float32), eps), old_r)
      inv_r = (new_r > z_f).where(_fast_rcp(new_r), z_f)
      return new_r.bitcast(dtypes.uint32), inv_r, (old_r > z_f).where(old_r * inv_r, z_f), upd
    def _upd_mx_ref(em:UOp) -> tuple[UOp, UOp, UOp]:
      old_r = (_nat("({{ unsigned int _v = ({0}); __builtin_amdgcn_s_setprio(2); _v; }})", dtypes.uint32, ref_r.after(*dep)[0].load(), inline=False)
               if bk == 64 else ref_r.after(*dep)[0].load())
      upd = (em > old_r) & allow_upd if isinstance(allow_upd, UOp) else (em > old_r)
      new_r = upd.where((em + UOp.const(5, dtypes.uint32)).minimum(UOp.const(254, dtypes.uint32)), old_r)
      sh_e = new_r - old_r
      mx_rat = (sh_e >= UOp.const(127, dtypes.uint32)).where(z_f, ((UOp.const(127, dtypes.uint32) - sh_e) << 23).bitcast(dtypes.float32))
      return new_r, mx_rat, upd
    def fill_q(q:int) -> UOp:
      breg = bmap[q]
      def get_u(j:int|UOp) -> UOp: return breg[j].load()
      if bk == 64:  # 16 weights/thread -> 4 fp8 u32s -> 2x ds_store_b64!
        gbg = kt_v * 2 + qg
        sub = gbg % 8
        def put4_r(fn_w:Callable[[UOp], UOp], new_r_u:UOp, rat_v:UOp, upd:UOp) -> UOp:
          jr = UOp.range(4, rid + 1)
          return _done(t_out.after(*dep)[jr].store(fn_w(jr)).end(jr), new_r_u, rat_v, upd)
        def put4_r2(fn_p:Callable[[UOp], tuple[UOp, UOp]], new_r_u:UOp, rat_v:UOp, upd:UOp, stride2:bool=False) -> UOp:
          jr = UOp.range(2, rid + 1)
          w0, w1 = fn_p(jr)
          i0, i1 = (2 * jr, 2 * jr + 1) if stride2 else (jr, jr + 2)
          return _done(UOp.group(t_out.after(*dep)[i0].store(w0), t_out.after(*dep)[i1].store(w1)).end(jr), new_r_u, rat_v, upd)
        if q == MXFP4:
          h2 = (((gn * (in_features // 32) + kt_v * 2) * 17 // 2) & 1).cast(dtypes.uint32)
          rem = h2 * 2 + qg.cast(dtypes.uint32)
          w0, w1, w2 = get_u(0), get_u(1), get_u(2)
          e = (hg.eq(0).where(w0, _lane_xor(w0, 1, dpp=True)) >> (rem * 8)) & 255
          new_r, mx_rat, upd = _upd_mx_ref(e.maximum(_lane_xor(e, 2, dpp=True)))
          l0, l1 = _mx_fp8_luts(e, new_r)
          sh_b = (rem + 1) & 3
          pw0, pw1 = rem.eq(3).where(w1, _perm_alignbyte(w1, w0, sh_b)), rem.eq(3).where(w2, _perm_alignbyte(w2, w1, sh_b))
          ws = (_amd_byte_perm(l1, l0, pw0 & 0x07070707) | ((pw0 & 0x08080808) << 4),
                _amd_byte_perm(l1, l0, pw1 & 0x07070707) | ((pw1 & 0x08080808) << 4),
                _amd_byte_perm(l1, l0, (pw0 >> 4) & 0x07070707) | (pw0 & 0x80808080),
                _amd_byte_perm(l1, l0, (pw1 >> 4) & 0x07070707) | (pw1 & 0x80808080))
          return _done(UOp.group(*(t_out.after(*dep)[i].store(v) for i, v in enumerate(ws))), new_r, mx_rat, upd)
        if q == Q8_0:
          w0, w4 = get_u(0), get_u(4)
          sc = _half(qg.eq(0).where(hg.eq(0).where(w0 & 0xffff, _lane_xor(w0 & 0xffff, 1, dpp=True)), w4 >> 16))
          new_r_u, inv_r, rat_v, upd = _upd_ref(_fast_fmax(sc.abs(), _lane_xor(sc.abs(), 2, dpp=True)))
          sn, c80 = sc * inv_r, UOp.const(0x80808080, dtypes.uint32)
          sel = qg.eq(0).where(UOp.const(0x05040302, dtypes.uint32), UOp.const(0x03020100, dtypes.uint32))
          return put4_r(lambda j: _b4_to_fp8(_amd_byte_perm(get_u(j + 1), get_u(j), sel) ^ c80, sn, -8388736.0), new_r_u, rat_v, upd)
        if q in (Q4_K, Q5_K):
          hdr = [_dpp_quad(get_u(2 if q == Q4_K else 4), k) for k in range(4)]
          tsc_need = _fast_fmax(_half(hdr[0] & 0xffff).abs() * UOp.const(4.0 if q == Q4_K else 8.0, dtypes.float32),
                                _half(hdr[0] >> 16).abs() * UOp.const(0.25, dtypes.float32))
          new_r_u, inv_r, rat_v, upd = _upd_ref(tsc_need)
          ds0, dm0, ds1, dm1 = _q4k_pair_scales(hdr, kt_v % 4)
          is_lo = qg.eq(0)
          ds_m, dm_m = is_lo.where(ds0, ds1) * inv_r, is_lo.where(-dm0, -dm1) * inv_r
          sh = is_lo.where(UOp.const(0, dtypes.uint32), UOp.const(4, dtypes.uint32))
          if q == Q4_K:
            lut = tuple(_pack4_fp8(*(UOp.const(float(i), dtypes.float32) * ds_m + dm_m for i in range(k, k + 4))) for k in (0, 4, 8, 12))
            def q4_w(j:UOp) -> UOp:
              qm = get_u(j % 2)
              qo = _lane_xor(qm, 2, dpp=True)
              return _nibble_lut((j < 2).where(is_lo.where(qm, qo), is_lo.where(qo, qm)), sh, lut)
            return put4_r(q4_w, new_r_u, rat_v, upd)
          def q5_w(j:UOp) -> UOp:
            qm = get_u(j % 2)
            qo = _lane_xor(qm, 2, dpp=True)
            hm = get_u(2 + (j % 2))
            ho = _lane_xor(hm, 2, dpp=True)
            qbits = (((j < 2).where(is_lo.where(qm, qo), is_lo.where(qo, qm)) >> sh) & 0x0f0f0f0f) | (
              ((((j < 2).where(is_lo.where(hm, ho), is_lo.where(ho, hm)) >> _sh(sub)) & 0x01010101) << 4))
            return _b4_to_fp8(qbits, ds_m, -8388608.0, dm_m)
          return put4_r(q5_w, new_r_u, rat_v, upd)
        if q == Q6_K:
          sc_w, d_f = get_u(6), _half(get_u(7))
          new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * UOp.const(16.0, dtypes.float32))
          s_b = ((sc_w >> _sh(hg * 8)) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * (d_f * inv_r)
          is_lo, ql_sh, qh_sh = qg.eq(0), _sh(((sub % 4) // 2) * 4), _sh((sub % 4) * 2)
          def q6_w(j:UOp) -> UOp:
            qhm = get_u(4 + (j % 2))
            qho = _lane_xor(qhm, 2, dpp=True)
            qhv = (j < 2).where(is_lo.where(qhm, qho), is_lo.where(qho, qhm))
            return _b4_to_fp8(((get_u(j) >> ql_sh) & 0x0f0f0f0f) | (((qhv >> qh_sh) & 0x03030303) << 4), s_b, -8388640.0)
          return put4_r(q6_w, new_r_u, rat_v, upd)
        if q == Q3_K:
          sl16, sh16, d_f = get_u(4), get_u(5), _half(get_u(6))
          new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * UOp.const(0.5, dtypes.float32))
          q3_sc = ((((sl16 >> _sh(hg * 8 + (sub // 4) * 4)) & 15) |
                    (((sh16 >> _sh(hg * 8 + (sub // 2) * 2)) & 3) << 4)).cast(dtypes.int32) - 32).float() * (d_f * inv_r)
          l0, l1 = _pack4_fp8(*(float(v) * q3_sc for v in (-4, -3, -2, -1))), _pack4_fp8(*(float(v) * q3_sc for v in (0, 1, 2, 3)))
          is_lo, qs_sh, hm_sh = qg.eq(0), _sh((sub % 4) * 2), _sh(sub)
          def q3_w(j:UOp) -> UOp:
            hmm, qsm = get_u(j % 2), get_u(2 + (j % 2))
            hmo, qso = _lane_xor(hmm, 2, dpp=True), _lane_xor(qsm, 2, dpp=True)
            hmv = (j < 2).where(is_lo.where(hmm, hmo), is_lo.where(hmo, hmm))
            qsv = (j < 2).where(is_lo.where(qsm, qso), is_lo.where(qso, qsm))
            return _amd_byte_perm(l1, l0, ((qsv >> qs_sh) & 0x03030303) | (((hmv >> hm_sh) & 0x01010101) << 2))
          return put4_r(q3_w, new_r_u, rat_v, upd)
        if q == IQ4_XS:
          hm, ho = get_u(2), _lane_xor(get_u(2), 1, dpp=True)
          h0, h1 = hg.eq(0).where(hm, ho), hg.eq(0).where(ho, hm)
          d_f = _half(h0)
          new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * UOp.const(32.0 / 3.0, dtypes.float32))
          sc_i = (((h1 >> _sh(4 * sub)) & 15) | (((h0 >> _sh(16 + 2 * sub)) & 3) << 4)).cast(dtypes.int32) - 32
          sc = sc_i.float() * (d_f * inv_r)
          lut = tuple(_pack4_fp8(*(UOp.const(float(v), dtypes.float32) * sc for v in _IQ4NL_VALS[k:k + 4])) for k in (0, 4, 8, 12))
          return put4_r(lambda j: _nibble_lut(get_u(j % 2), _sh((j // 2) * 4), lut), new_r_u, rat_v, upd)
        if q == Q2_K:
          sc_b, dm_w = (get_u(4) >> _sh((sub & 1) * 16 + hg * 8)) & 255, get_u(5)
          dr, dmr = _half(dm_w & 0xffff), _half(dm_w >> 16)
          new_r_u, inv_r, rat_v, upd = _upd_ref(_fast_fmax(dr.abs(), dmr.abs()) * UOp.const(0.25, dtypes.float32))
          sh = _sh((sub % 4) * 2)
          l0 = _pack4_fp8(*(float(i) * dr * inv_r * (sc_b & 15).float() - dmr * inv_r * (sc_b >> 4).float() for i in range(4)))
          return put4_r(lambda j: _amd_byte_perm(z_u, l0, (get_u(j) >> sh) & 0x03030303), new_r_u, rat_v, upd)
        if q == IQ3_S:
          q_h, s_h, d_f = get_u(0), get_u(1), _half(get_u(4))
          qh_4, sc_n = (get_u(2) >> _sh((sub & 1) * 8 + hg * 4)) & 15, (get_u(3) >> _sh((sub & 3) * 4)) & 15
          sc_m = sc_n.maximum(_lane_xor(sc_n, 2, dpp=True))
          new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * (1.0 + 2.0 * sc_m.float()) * UOp.const(15.0 / 448.0, dtypes.float32))
          sn = (1.0 + 2.0 * sc_n.float()) * (d_f * inv_r)
          l0, l1 = _pack4_fp8(*(float(v) * sn for v in (1, 3, 5, 7))), _pack4_fp8(*(float(v) * sn for v in (9, 11, 13, 15)))
          return put4_r(lambda i: _amd_byte_perm(
            l1, l0, (grid[((q_h >> _sh(i * 8)) & 255) | (((qh_4 >> _sh(i)) & 1) << 8)].load() >> 1) & 0x07070707) ^
            _iq_sgn(s_h >> _sh(i * 4)), new_r_u, rat_v, upd)
        if q == IQ3_XXS:
          q_h, sc_w, d_f = get_u(0), get_u(1), _half(get_u(2))
          new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * UOp.const(1.5, dtypes.float32))
          sn = ((sc_w >> 28).float() + 0.5) * UOp.const(0.5, dtypes.float32) * (d_f * inv_r)
          l0, l1 = _pack4_fp8(*(float(v) * sn for v in (4, 12, 20, 28))), _pack4_fp8(*(float(v) * sn for v in (36, 44, 52, 62)))
          def iq3x64_pair(p_i:UOp) -> tuple[UOp, UOp]:
            qw, sgn = q_h >> _sh(p_i * 16), _iq_even_signs((sc_w >> _sh(7 * (hg * 2 + p_i))) & 127)
            return (_amd_byte_perm(l1, l0, (grid[qw & 255].load() >> 3) & 0x07070707) ^ _iq_sgn(sgn),
                    _amd_byte_perm(l1, l0, (grid[(qw >> 8) & 255].load() >> 3) & 0x07070707) ^ _iq_sgn(sgn >> 4))
          return put4_r2(iq3x64_pair, new_r_u, rat_v, upd, stride2=True)
        if q == NVFP4:
          sc_w = get_u(2)
          s_m = _ue4m3_halved((sc_w >> _sh(qg * 16 + hg * 8)) & 255)
          sm = _fast_fmax(s_m, _lane_xor(s_m, 1, dpp=True))
          sm = _fast_fmax(sm, _lane_xor(sm, 2, dpp=True))
          new_r_u, inv_r, rat_v, upd = _upd_ref(sm * UOp.const(12.0 / 448.0, dtypes.float32))
          sn = s_m * inv_r
          l0, l1 = _pack4_fp8(z_f, sn, 2.0 * sn, 3.0 * sn), _pack4_fp8(4.0 * sn, 6.0 * sn, 8.0 * sn, 12.0 * sn)
          def nv64_w(j:UOp) -> UOp:
            pw = get_u(j & 1)
            return (j >= 2).where(_amd_byte_perm(l1, l0, (pw >> 4) & 0x07070707) | (pw & 0x80808080),
                                  _amd_byte_perm(l1, l0, pw & 0x07070707) | ((pw & 0x08080808) << 4))
          return put4_r(nv64_w, new_r_u, rat_v, upd)
        if q == IQ4_NL:
          d_f = _half(get_u(2))
          dm = _fast_fmax(d_f.abs(), _lane_xor(d_f.abs(), 2, dpp=True))
          new_r_u, inv_r, rat_v, upd = _upd_ref(dm * UOp.const(128.0 / 448.0, dtypes.float32))
          sc = d_f * inv_r
          lut = tuple(_pack4_fp8(*(UOp.const(float(v), dtypes.float32) * sc for v in _IQ4NL_VALS[k:k + 4])) for k in (0, 4, 8, 12))
          return put4_r(lambda j: _nibble_lut(get_u(j % 2), _sh((j // 2) * 4), lut), new_r_u, rat_v, upd)
        if q == IQ1_S:
          qs_h, qh_u, d_f = get_u(0), get_u(1), _half(get_u(2))
          sc_v = (((qh_u >> 12) & 7) * 2 + 1).float() * d_f
          sm = _fast_fmax(sc_v.abs(), _lane_xor(sc_v.abs(), 2, dpp=True))
          new_r_u, inv_r, rat_v, upd = _upd_ref(sm * UOp.const(2.0 / 448.0, dtypes.float32))
          sn, is_p = sc_v * inv_r, (qh_u >> 15).eq(0)
          l0 = _pack4_fp8(is_p.where(UOp.const(0.125, dtypes.float32), UOp.const(-0.125, dtypes.float32)) * sn,
                          is_p.where(UOp.const(1.125, dtypes.float32), UOp.const(0.875, dtypes.float32)) * sn,
                          z_f, is_p.where(UOp.const(-0.875, dtypes.float32), UOp.const(-1.125, dtypes.float32)) * sn)
          return put4_r(lambda j: (p := j // 2, k := j % 2, _amd_byte_perm(z_u, l0,
                        grid[(((qs_h >> _sh(p * 8)) & 255) | (((qh_u >> _sh(3 * (hg * 2 + p))) & 7) << 8)) * 2 + k].load() & 0x03030303))[2],
                        new_r_u, rat_v, upd)
        q_h, s_h, bsh, d_f = get_u(0), get_u(1), _sh((sub & 1) * 8 + hg * 4), _half(get_u(4))
        qh_4, sc_4 = (get_u(2) >> bsh) & 15, (get_u(3) >> bsh) & 15
        new_r_u, inv_r, rat_v, upd = _upd_ref(d_f.abs() * UOp.const(0.5, dtypes.float32))
        sf = (sc_4.float() + 0.5) * UOp.const(0.25, dtypes.float32) * (d_f * inv_r)
        l0 = _pack4_fp8(8.0 * sf, 25.0 * sf, 43.0 * sf, z_f)
        return put4_r(lambda j: (p := j // 2, k := j % 2, _amd_byte_perm(z_u, l0,
                      (grid[(((q_h >> _sh(8 * p)) & 255) | (((qh_4 >> _sh(2 * p)) & 3) << 8)) * 2 + k].load() >> 4) & 0x03030303) ^
                      _iq_sgn(s_h >> _sh(8 * p + 4 * k)))[2], new_r_u, rat_v, upd)

      # bk == 128: 32 weights/thread -> 8 fp8 u32s -> 4x ds_store_b64 (shared with MoE FP8!)
      gbg = kt_v * 4 + bg
      def put_r(fn_w:Callable[[UOp], UOp], meta:tuple[UOp, UOp, UOp]) -> UOp:
        jr = UOp.range(8, rid + 1)
        return _done(t_out.after(*dep)[jr].store(fn_w(jr)).end(jr), *meta)
      def put_r4(fn_pair:Callable[[UOp], tuple[UOp, UOp]], meta:tuple[UOp, UOp, UOp], stride2:bool=False) -> UOp:
        jr = UOp.range(4, rid + 1)
        w0, w1 = fn_pair(jr)
        i0, i1 = (2 * jr, 2 * jr + 1) if stride2 else (jr, jr + 4)
        return _done(UOp.group(t_out.after(*dep)[i0].store(w0), t_out.after(*dep)[i1].store(w1)).end(jr), *meta)
      def _reg_u32(n:int, fn:Callable[[UOp], UOp], r_id:int) -> UOp:
        arr, ri = UOp.alloc((n,), dtypes.uint32, addrspace=AddrSpace.REG), UOp.range(n, r_id)
        return arr.after(arr.after(*dep)[ri].store(fn(ri)).end(ri))
      def scale_fn(tsc_need:UOp) -> tuple[UOp, tuple[UOp, UOp, UOp]]:
        new_r_u, inv_r, rat_v, upd = _upd_ref(tsc_need)
        return inv_r, (new_r_u, rat_v, upd)
      def mx_fn(em:UOp) -> tuple[UOp, tuple[UOp, UOp, UOp]]:
        new_r, mx_rat, upd = _upd_mx_ref(em)
        return new_r, (new_r, mx_rat, upd)
      return _fp8_dequant_b128(q, get_u, grid if q in (IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S) else g_lds_m, bg, gbg, gbg % 8,
                               lane, base_l, put_r, put_r4, _reg_u32, scale_fn, mx_fn, rid)
    f_done = _qswitch(ggml_type, [(q, fill_q(q)) for q in qts])
    tr, new_r_u, rat_v, upd = t_out.after(f_done), nr_r.after(f_done)[0].load(), rat_r.after(f_done)[0].load(), upd_r.after(f_done)[0].load()
    r_u = UOp.range((upd & bg.eq(0)).cast(dtypes.weakint), rid + 4)
    st_u = UOp.group(_lds_st1(rat_d.after(f_done, r_u)[bn_i], rat_v, sink_r, f_done, r_u),
                     _lds_st1(rtag_d.after(f_done, r_u)[bn_i], tag, sink_r, f_done, r_u),
                     _lds_st1(flg_d.after(f_done, r_u)[buf_i, bn_i // (tn * 16)], tag, sink_r, f_done, r_u)).end(r_u)
    ref_st = UOp.group(ref_r.after(f_done)[0].store(new_r_u), st_u)
    if bk == 64:
      is_sp = (ggml_type in (MXFP4, Q4_K, Q5_K, IQ4_XS, IQ4_NL)) if isinstance(ggml_type, int) else (
        ggml_type.eq(MXFP4) | ggml_type.eq(Q4_K) | ggml_type.eq(Q5_K) | ggml_type.eq(IQ4_XS) | ggml_type.eq(IQ4_NL))
      p0 = is_sp.where(qg * 8 + hg * 2, bg * 4) if isinstance(is_sp, UOp) else (qg * 8 + hg * 2 if is_sp else bg * 4)
      p1 = is_sp.where(qg * 8 + hg * 2 + 4, bg * 4 + 2) if isinstance(is_sp, UOp) else (qg * 8 + hg * 2 + 4 if is_sp else bg * 4 + 2)
      return UOp.group(_lds_st2(dst[bn_i, p0], tr[0].load(), tr[1].load(), sink_r, f_done),
                       _lds_st2(dst[bn_i, p1], tr[2].load(), tr[3].load(), sink_r, f_done), ref_st)
    k_st = UOp.range(4, rid + 5)
    return UOp.group(_lds_st2(dst[bn_i, bg * 8 + k_st * 2], tr[k_st * 2].load(), tr[k_st * 2 + 1].load(), sink_r, f_done, k_st).end(k_st), ref_st)

  def _by_tn(fn:Callable[[int], UOp]) -> UOp:
    return UOp(Ops.WHERE, src=(tn.eq(2), fn(2), fn(1))) if isinstance(tn, UOp) else fn(tn)

  def _rescale_block(kt_c:UOp, cur_b:UOp, dep:tuple[UOp, ...]) -> UOp:
    # Rare (<1%) wRef rescale (per-wave_n sFlag) — ZERO xsc rescale in K-loop!
    tag_c = (kt_c + 1).cast(dtypes.uint32)
    flg_v = _rfl(sFlag.after(*dep)[cur_b, wave_n].load())
    r_res = UOp.range(((kt_c > 0) & flg_v.eq((kt_c + 1).cast(dtypes.int32))).cast(dtypes.weakint), 65)
    rat_r, rtag_r = sRatio.after(*dep, r_res)[cur_b], sRatioTag.after(*dep, r_res)[cur_b]
    ri_r, re_r = UOp.range(tm, 66), UOp.range(8, 67, AxisType.UPCAST)
    def _res_tn(tn_c:int) -> UOp:
      r_c = [rtag_r[(wave_n * tn_c + j) * 16 + col].load().eq(tag_c).where(rat_r[(wave_n * tn_c + j) * 16 + col].load(), one_f)
             for j in range(tn_c)]
      return UOp.group(*[acc[ri_r, j, re_r].store(acc.after(*dep, r_res)[ri_r, j, re_r].load() * r_c[j])
                         for j in range(tn_c)])
    return _by_tn(_res_tn).end(re_r, ri_r, r_res)

  if bk == 64:
    # Large-M (WM=8, TN=4, BK=64) or K%128!=0 (WM=2/4, TN=1/2, BK=64): unified single-copy 2-stage pipeline.
    kt = UOp.range(k_tiles + 2, 10)
    kt_c = (kt - 2).maximum(0)
    cur_b, st_b = kt_c % 2, (kt - 1).maximum(0) % 2
    af_buf = UOp.alloc((2, tm, 2), dtypes.uint32, addrspace=AddrSpace.REG)
    r_pre = UOp.range((kt >= 2).cast(dtypes.weakint), 50)
    res_done = _rescale_block(kt_c, cur_b, (init_done, kt, r_pre))
    ia_0 = UOp.range(tm, 55)
    a0_idx = ((mt_base + ia_0).minimum(m_tiles_tot - 1) * ksteps_g + kt_c * ns) * 64 + lane * 2
    av0 = _amd_load(xt_u32.after(res_done, ia_0)[a0_idx], 2)
    pre_done = UOp.group(af_buf.after(res_done)[0, ia_0, 0].store(av0[0]),
                         af_buf.after(res_done)[0, ia_0, 1].store(av0[1])).end(ia_0, r_pre)
    r_st = UOp.range((kt >= 1).cast(dtypes.weakint), 51)
    st_w = store_b_lds(st_b, {q: w_reg[q].after(init_done, kt, pre_done, r_st) for q in qts},
                       (kt - 1).maximum(0).minimum(k_tiles - 1), (init_done, kt, pre_done, r_st), 48, allow_upd=(kt <= k_tiles)).end(r_st)
    r_wl = UOp.range((kt < k_tiles).cast(dtypes.weakint), 52)
    wl_done = load_b_reg(kt.minimum(k_tiles - 1), (init_done, kt, st_w, r_wl)).end(r_wl)
    r_wm = UOp.range((kt >= 2).cast(dtypes.weakint), 53)
    W_r = W_lds_u32.after(init_done, kt, pre_done, r_wm)[cur_b]
    step_r = UOp.range(ns, 100)
    s_cur, s_nxt = step_r % 2, (step_r + 1) % 2
    r_an = UOp.range((step_r + 1 < ns).cast(dtypes.weakint), 102)
    ia_n = UOp.range(tm, 103)
    an_idx = ((mt_base + ia_n).minimum(m_tiles_tot - 1) * ksteps_g + kt_c * ns + (step_r + 1).minimum(ns - 1)) * 64 + lane * 2
    avn = _amd_load(xt_u32.after(pre_done, st_w, wl_done, r_wm, step_r, r_an, ia_n)[an_idx], 2)
    afn_done = UOp.group(af_buf.after(pre_done, st_w, wl_done, r_wm, step_r, r_an)[s_nxt, ia_n, 0].store(avn[0]),
                         af_buf.after(pre_done, st_w, wl_done, r_wm, step_r, r_an)[s_nxt, ia_n, 1].store(avn[1])).end(ia_n, r_an)
    af_cur = af_buf.after(pre_done, st_w, wl_done, afn_done, r_wm, step_r)
    def _wmma_64(tn_c:int) -> UOp:
      wf_lo = [W_r[(wave_n * tn_c + j) * 16 + col, step_r * 4 + lg * 2].load() for j in range(tn_c)]
      wf_hi = [W_r[(wave_n * tn_c + j) * 16 + col, step_r * 4 + lg * 2 + 1].load() for j in range(tn_c)]
      wf_hi[-1] = _nat("({{ unsigned int _v = ({0}); __builtin_amdgcn_sched_barrier(0); if ({1}) __builtin_amdgcn_s_setprio(0); _v; }})",
                       dtypes.uint32, wf_hi[-1], step_r.eq(0), inline=False)
      wm_i = UOp.range(tm, 101)
      a_f8 = UOp.stack(af_cur[s_cur, wm_i, 0].load(), af_cur[s_cur, wm_i, 1].load()).bitcast(dtypes.fp8e4m3)
      return UOp.group(*[acc[wm_i, j].store(UOp.wmma(a_f8, UOp.stack(wf_lo[j], wf_hi[j]).bitcast(dtypes.fp8e4m3),
                         acc.after(init_done, kt, pre_done, afn_done, r_wm, step_r)[wm_i, j], *WMMA_ARG))
                         for j in range(tn_c)]).end(wm_i)
    w_ops = _by_tn(_wmma_64)
    w_ops = acc[0, 0, 7].store(_nat("({{ float _v = ({0}); __builtin_amdgcn_sched_barrier(0); _v; }})",
                                    dtypes.float32, acc.after(w_ops)[0, 0, 7].load(), inline=False))
    cmp_done = w_ops.end(step_r, r_wm)
    b_end = _lds_barrier(sink_r, st_w, wl_done, cmp_done, bid=2).end(kt)
  else:
    # Small/Medium-M (TN=1,2, BK=128): branchless ki double/single-buf + b128 row-major A loads + optional wk=2!
    kt0 = wave_k * kt_pw
    pre_wl = load_b_reg(kt0, (init_done,))
    ki = UOp.range(kt_pw, 10)
    cur_b = single_buf.where(wave_k, wave_k * 2 + (ki % 2)) if isinstance(single_buf, UOp) else (wave_k if single_buf else wave_k * 2 + (ki % 2))
    af_all = UOp.alloc((tm, 4, 4), dtypes.uint32, addrspace=AddrSpace.REG)
    st_w = store_b_lds(cur_b, {q: w_reg[q].after(pre_wl, ki) for q in qts}, kt0 + ki, (pre_wl, ki), 48, kt_tag=ki)
    ia_r, st4 = UOp.range(tm, 55), UOp.range(4, 56)
    mr_i = (block_m * bm + (wave_m * tm + ia_r) * 16 + col).minimum(tok_out - 1)
    av4 = _amd_load(xt_u32.after(pre_wl, ki, ia_r, st4)[((mr_i * k_tiles + (kt0 + ki)) * 2 + lg) * 16 + st4 * 4], 4)
    af_done = UOp.group(*(af_all.after(pre_wl, ki)[ia_r, st4, j].store(av4[j]) for j in range(4))).end(st4, ia_r)
    b_mid = _lds_barrier(sink_r, st_w, bid=3)
    r_wl = UOp.range((ki + 1 < kt_pw).cast(dtypes.weakint), 51)
    wl_done = load_b_reg(kt0 + (ki + 1).minimum(kt_pw - 1), (pre_wl, ki, b_mid, r_wl)).end(r_wl)
    res_done = _rescale_block(ki, cur_b, (pre_wl, ki, b_mid))
    W_r = W_lds_u32.after(b_mid)[cur_b]
    af_r = af_all.after(b_mid, af_done, res_done)
    def _wmma_128(tn_c:int) -> UOp:
      step_r = UOp.range(ns, 100)
      wf_lo = [W_r[(wave_n * tn_c + j) * 16 + col, step_r * 4 + lg * 2].load() for j in range(tn_c)]
      wf_hi = [W_r[(wave_n * tn_c + j) * 16 + col, step_r * 4 + lg * 2 + 1].load() for j in range(tn_c)]
      wm_i = UOp.range(tm, 101)
      a_f8 = UOp.stack(af_r[wm_i, step_r // 2, (step_r % 2) * 2].load(), af_r[wm_i, step_r // 2, (step_r % 2) * 2 + 1].load()).bitcast(dtypes.fp8e4m3)
      return UOp.group(*[acc[wm_i, j].store(UOp.wmma(a_f8, UOp.stack(wf_lo[j], wf_hi[j]).bitcast(dtypes.fp8e4m3),
                         acc.after(pre_wl, ki, res_done, step_r)[wm_i, j], *WMMA_ARG))
                         for j in range(tn_c)]).end(wm_i).end(step_r)
    wm_done = _sched_barrier(sink_r, _by_tn(_wmma_128), wl_done, bid=16)
    if isinstance(single_buf, UOp):
      r_b2 = UOp.range(single_buf.cast(dtypes.weakint), 53)
      b_end = _lds_barrier(sink_r, wl_done, wm_done, r_b2, bid=5).end(r_b2, ki)
    elif single_buf: b_end = _lds_barrier(sink_r, wl_done, wm_done, bid=5).end(ki)
    else: b_end = UOp.group(wl_done, wm_done).end(ki)

  acc_f = acc.after(b_end)
  # Publish final register ref_r -> sRef ONCE for epilogue (via _nat store + _lds_barrier)!
  r_sf = UOp.range(bg.eq(0).cast(dtypes.weakint), 185)
  sRef_done = _lds_barrier(
    sink_r, _lds_st1(sRef.after(b_end, r_sf)[wave_k, bn_i], ref_r.after(b_end, r_sf)[0].load(), sink_r, b_end, r_sf).end(r_sf), bid=4)
  is_mx = UOp.const(ggml_type == MXFP4, dtypes.bool) if isinstance(ggml_type, int) else ggml_type.eq(MXFP4)
  sRef_u_f = sRef.after(sRef_done)
  has_wk = (wk > 1) if isinstance(wk, UOp) else UOp.const(wk > 1, dtypes.bool)
  def _wsc(tn_c:int) -> list[UOp]:
    return [is_mx.where(_e8m0_halved(sRef_u_f[wave_k, (wave_n * tn_c + j) * 16 + col].load()) * UOp.const(1.0 / 16.0, dtypes.float32),
                        sRef_u_f[wave_k, (wave_n * tn_c + j) * 16 + col].load().bitcast(dtypes.float32)) for j in range(tn_c)]
  r_w1, ti_o, e_o = UOp.range(has_wk.logical_not().cast(dtypes.weakint), 188), UOp.range(tm, 190), UOp.range(8, 192, AxisType.UPCAST)
  mt_o = (mt_base + ti_o).minimum(m_tiles_tot - 1)
  om = block_m * bm + (wave_m * tm + ti_o) * 16 + lg * 8 + e_o
  xs_o = xsc[om.minimum(tok_out - 1)].load() if len(xsc.shape) == 1 else xsc[mt_o, lg * 8 + e_o].load()
  def _ep_tn(tn_c:int) -> UOp:
    w_sc = _wsc(tn_c)
    return UOp.group(*[out[om.valid(has_wk.logical_not() & (om < tok_out)), (block_n * bn + (wave_n * tn_c + j) * 16 + col).valid(
      (block_n * bn + (wave_n * tn_c + j) * 16 + col) < out_features)].store(
      (acc_f[ti_o, j, e_o].load() * w_sc[j] * xs_o).cast(out.dtype)) for j in range(tn_c)])
  ep_w1 = _by_tn(_ep_tn).end(e_o, ti_o, r_w1)
  if isinstance(wk, int) and wk == 1:
    ep_group = _sched_barrier(sink_r, ep_w1, bid=12) if bk == 64 else ep_w1
  else:
    r_wk = UOp.range(has_wk.cast(dtypes.weakint), 189)
    # Stage reduction 1 tm-slice at a time -> red_lds is 16KB (fits 2 WGs/CU with W_lds=8.7KB!)
    red_lds = UOp.alloc((has_wk.where(wk, 1), has_wk.where(wm * wn, 1), has_wk.where(tn, 1),
                         has_wk.where(32, 1), has_wk.where(8, 1)), dtypes.float32, addrspace=AddrSpace.LOCAL)
    ti_k, e_s = UOp.range(tm, 180), UOp.range(8, 181, AxisType.UPCAST)
    def _red_st_tn(tn_c:int) -> UOp:
      w_sc = _wsc(tn_c)
      return UOp.group(*[red_lds.after(ti_k)[wave_k.valid(has_wk), wave_mn, j, lane, e_s].store(acc_f[ti_k, j, e_s].load() * w_sc[j])
                         for j in range(tn_c)])
    red_r = red_lds.after(_by_tn(_red_st_tn).end(e_s).barrier())
    e_o2, wk_r = UOp.range(8, 194, AxisType.UPCAST), UOp.range(wk, 195)
    mt_o2 = (mt_base + ti_k).minimum(m_tiles_tot - 1)
    om2 = block_m * bm + (wave_m * tm + ti_k) * 16 + lg * 8 + e_o2
    xs_o2 = xsc[om2.minimum(tok_out - 1)].load() if len(xsc.shape) == 1 else xsc[mt_o2, lg * 8 + e_o2].load()
    def _ep_wk_tn(tn_c:int) -> UOp:
      return UOp.group(*[out[om2.valid(has_wk & wave_k.eq(0) & (om2 < tok_out)), (block_n * bn + (wave_n * tn_c + j) * 16 + col).valid(
        (block_n * bn + (wave_n * tn_c + j) * 16 + col) < out_features)].store(
        (red_r[wk_r, wave_mn, j, lane, e_o2].load().reduce(wk_r, arg=(Ops.ADD, 0)) * xs_o2).cast(out.dtype)) for j in range(tn_c)])
    ep_wk = _by_tn(_ep_wk_tn).end(e_o2).barrier().end(ti_k, r_wk)
    ep_group = UOp.group(ep_w1, ep_wk)
  kname = f"linear_{QUANT_NAMES[ggml_type]}_fp8_wmma" if isinstance(ggml_type, int) else "linear_quant_fp8_wmma"
  return ep_group.end(wave, lane, gid).sink(arg=KernelInfo(name=kname, opts_to_apply=()))

# ******** CDNA MFMA 16x16x16 Routed MoE Prefill ********

_CDNA_MOE_QUANTS = (Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ1_S)

def _ld_u32_a2(rq_u16:UOp, off:UOp) -> UOp:
  return _nat("({{ unsigned int _v; __builtin_memcpy(&_v, (const void*)({0}), 4); _v; }})", dtypes.uint32, rq_u16[off], inline=False)

def _cdna_dequant_sub32(q:int, raw:UOp, e_off:UOp, gn:UOp, grp:UOp, in_features:UOp, lg:UOp, grid:UOp) -> tuple[UOp, UOp]:
  rq, c64, c4b, z32 = _qraw(raw, q), UOp.const(0x64006400, dtypes.uint32), UOp.const(0x4b000000, dtypes.uint32), UOp.const(0, dtypes.uint32)
  slo, shi = UOp.const(0x05010500, dtypes.uint32), UOp.const(0x05030502, dtypes.uint32)
  def _u4_to_h4(q4:UOp, off_u32:int, sc_h:UOp) -> UOp:
    off = UOp.const(off_u32, dtypes.uint32).reshape((1,)).bitcast(dtypes.half)
    f0 = _amd_byte_perm(c64, q4, slo).reshape((1,)).bitcast(dtypes.half) + off
    f1 = _amd_byte_perm(c64, q4, shi).reshape((1,)).bitcast(dtypes.half) + off
    return UOp.stack(f0[0] * sc_h, f0[1] * sc_h, f1[0] * sc_h, f1[1] * sc_h)
  if q == Q8_0:
    base = e_off + (gn * (in_features // 32) + grp) * 17
    sc_h, c80 = rq[base].load().bitcast(dtypes.half), UOp.const(0x80808080, dtypes.uint32)
    return (_u4_to_h4(_ld_u32_a2(rq, base + 1 + lg * 2) ^ c80, 0xe480e480, sc_h),
            _u4_to_h4(_ld_u32_a2(rq, base + 1 + (4 + lg) * 2) ^ c80, 0xe480e480, sc_h))
  base, sub = e_off + (gn * (in_features // 256) + grp // 8) * (QUANT_SIZES[q] // rq.dtype.itemsize), grp % 8
  if q in (Q4_K, Q5_K):
    sh, (d, dmin, sc_q, mn_q) = ((sub & 1) * 4).cast(dtypes.uint32), _q5_scales(rq, base, sub, stream=False)
    ds, ndm, zf0, qs_off = d * sc_q, -(dmin * mn_q), UOp.const(-8388608.0, dtypes.float32), 4 if q == Q4_K else 12
    def _q45_h4(j:UOp) -> UOp:
      q4 = (rq[base + qs_off + (sub // 2) * 8 + j].load() >> sh) & 0x0f0f0f0f
      if q == Q5_K: q4 = q4 | (((rq[base + 4 + j].load() >> sub.cast(dtypes.uint32)) & 0x01010101) << 4)
      return UOp.stack(*(((_amd_byte_perm(c4b, q4, UOp.const(0x07060500 + b, dtypes.uint32)).bitcast(dtypes.float32) + zf0) * ds + ndm).cast(
        dtypes.half) for b in range(4)))
    return _q45_h4(lg), _q45_h4(4 + lg)
  if q == Q6_K:
    ql_b, qh_b = base + (sub // 4) * 32 + (sub % 2) * 16, base + 64 + (sub // 4) * 16
    ql_sh, qh_sh = ((sub % 4 // 2) * 4).cast(dtypes.uint32), ((sub % 4) * 2).cast(dtypes.uint32)
    sc_w, d_sc = rq[base + 96 + sub].load(), _half(rq[base + 104].load())
    s0_h = ((sc_w & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc).cast(dtypes.half)
    s1_h = (((sc_w >> 8) & 255).cast(dtypes.uint8).bitcast(dtypes.int8).float() * d_sc).cast(dtypes.half)
    def _q6_h4(j:UOp, s_h:UOp) -> UOp:
      return _u4_to_h4(((_ld_u32_a2(rq, ql_b + j * 2) >> ql_sh) & 0x0f0f0f0f) |
                       (((_ld_u32_a2(rq, qh_b + j * 2) >> qh_sh) & 0x03030303) << 4), 0xe420e420, s_h)
    return _q6_h4(lg, s0_h), _q6_h4(4 + lg, s1_h)
  if q == IQ1_S:
    qh_u, qs_w = rq[base + 17 + sub].load().cast(dtypes.uint32), _ld_u32_a2(rq, base + 1 + sub * 2)
    sc = (((qh_u >> 12) & 7) * 2 + 1).float() * _half(rq[base].load())
    sc_h, d_sc_h = sc.cast(dtypes.half), ((qh_u >> 15).eq(0).where(0.125, -0.125) * sc).cast(dtypes.half)
    sel01z, sel23z = UOp.const(0x05000400, dtypes.uint32), UOp.const(0x07000600, dtypes.uint32)
    def _iq1_h4(h16:int) -> UOp:
      p, k2 = h16 * 2 + (lg // 2), lg & 1
      th = grid[(((qs_w >> _sh(p * 8)) & 255) | (((qh_u >> _sh(3 * p)) & 7) << 8)) * 2 + k2].load()
      h0 = _amd_byte_perm(th, z32, sel01z).reshape((1,)).bitcast(dtypes.half)
      h1 = _amd_byte_perm(th, z32, sel23z).reshape((1,)).bitcast(dtypes.half)
      return UOp.stack(h0[0] * sc_h + d_sc_h, h0[1] * sc_h + d_sc_h, h1[0] * sc_h + d_sc_h, h1[1] * sc_h + d_sc_h)
    return _iq1_h4(0), _iq1_h4(1)
  qs_w, sg_w = _ld_u32_a2(rq, base + 1 + sub * 4), _ld_u32_a2(rq, base + 3 + sub * 4)
  sc_h = (_half(rq[base].load()) * ((sg_w >> 28).float() + 0.5) * 0.25).cast(dtypes.half)
  def _iq2_h4(h16:int) -> UOp:
    p, k2 = h16 * 2 + (lg // 2), lg & 1
    s4 = _iq_even_signs((sg_w >> _sh(7 * p)) & 127) >> _sh(k2 * 4)
    w2 = _amd_load(grid[(((qs_w >> _sh(p * 8)) & 255) * 2 + k2) * 2], 2)
    h0, h1 = (w2[0] ^ _sign_h2(s4)).reshape((1,)).bitcast(dtypes.half), (w2[1] ^ _sign_h2(s4 >> 2)).reshape((1,)).bitcast(dtypes.half)
    return UOp.stack(h0[0] * sc_h, h0[1] * sc_h, h1[0] * sc_h, h1[1] * sc_h)
  return _iq2_h4(0), _iq2_h4(1)

@functools.cache
def _cdna_moe_mfma_kernel(out:UOp, raw:UOp, x:UOp, grid:UOp, tok_idx:UOp, tile_exp:UOp, tile_off:UOp, tile_cnt:UOp, total_tiles:UOp, *,
                          out_features:UOp, in_features:UOp, ggml_type:UOp, x_share:UOp, tm:int|UOp=1) -> UOp:
  tn, z32 = 4, UOp.const(0, dtypes.uint32)
  bm, bn, bk, max_tiles = tm * 16, 64 * tn, 256 // tm, tile_exp.shape[0]
  n_kb, n_sub, bk4, n_blks = in_features // bk, bk // 32, bk // 4, (out_features + bn - 1) // bn
  gid, wave, lane = UOp.range(max_tiles * n_blks, 0, AxisType.GLOBAL), UOp.range(4, 1, AxisType.LOCAL), UOp.range(64, -1, AxisType.WARP)
  tid, col, lg, tile_id, nb = wave * 64 + lane, lane % 16, lane // 16, gid // n_blks, gid % n_blks
  early = _nat("({{ if (!({0})) return; 0; }})", dtypes.int32, tile_id.cast(dtypes.int32) < total_tiles[0].load(), inline=False)
  raw, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt = (
    u.after(early) for u in (raw, x, grid, tok_idx, out, tile_exp, tile_off, tile_cnt))
  exp_i, t_off, t_cnt = (u[tile_id].load().cast(dtypes.weakint) for u in (tile_exp, tile_off, tile_cnt))
  max_t = tok_idx.shape[0] - 1
  idx_lds = UOp.alloc((bm,), dtypes.int32, addrspace=AddrSpace.LOCAL)
  tok_in_tile = tok_idx[(t_off + tid).minimum(max_t)].load()
  idx_r = idx_lds.after(idx_lds[tid.valid(tid < bm)].store((tid < t_cnt).where(tok_in_tile, UOp.const(0, dtypes.int32))).barrier())
  g_lds1, gi1 = UOp.alloc((4096,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range(16, 4)
  g1_i = tid + gi1 * 256
  grid_lds1 = g_lds1.after(g_lds1[g1_i].store(
    _amd_byte_perm(z32, UOp.const(0xbc003c00, dtypes.uint32), grid[g1_i].load() & 0x03030303)).end(gi1).barrier())
  g_lds2, gi2 = UOp.alloc((1024,), dtypes.uint32, addrspace=AddrSpace.LOCAL), UOp.range(2, 5)
  g2_i = tid + gi2 * 256
  g2_sel = (grid[g2_i].load() >> 4) & 0x03030303
  g2_hi, g2_lo = _amd_byte_perm(z32, UOp.const(0x00514e48, dtypes.uint32), g2_sel), _amd_byte_perm(z32, UOp.const(0x00604000, dtypes.uint32), g2_sel)
  grid_lds2 = g_lds2.after(UOp.group(
    g_lds2[g2_i * 2].store(_amd_byte_perm(g2_hi, g2_lo, UOp.const(0x05010400, dtypes.uint32))),
    g_lds2[g2_i * 2 + 1].store(_amd_byte_perm(g2_hi, g2_lo, UOp.const(0x07030602, dtypes.uint32)))).end(gi2).barrier())
  a_lds, acc = UOp.alloc((bm, bk4 + 1, 4), dtypes.half, addrspace=AddrSpace.LOCAL), _reg((tm, tn, 4), 0.0, idx_r)
  kb, la, z_h = UOp.range(n_kb, 10), UOp.range((bm * bk4) // 256, 11), UOp.const(0.0, dtypes.half)
  ar, ad4 = (tid + la * 256) // bk4, (tid + la * 256) % bk4
  ti_r = idx_r[ar].load().cast(dtypes.weakint).maximum(0).minimum(max_t)
  xv = _amd_load(x[(ti_r // x_share).minimum(x.shape[0] - 1), kb * bk + ad4 * 4], 4)
  a_r = a_lds.after(UOp.group(*(a_lds.after(kb)[ar, ad4, j].store((ar < t_cnt).where(xv[j].cast(dtypes.half), z_h))
                                for j in range(4))).end(la).barrier())
  sub, nj, ti = UOp.range(n_sub, 12), UOp.range(tn, 13), UOp.range(tm, 14)
  gn = (nb * bn + (wave * tn + nj) * 16 + col).minimum(out_features - 1)
  a0 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + lg, j].load() for j in range(4)))
  a1 = UOp.stack(*(a_r[ti * 16 + col, sub * 8 + 4 + lg, j].load() for j in range(4)))
  def _run_q(q:int) -> UOp:
    e_off = exp_i * (out_features * in_features * (QUANT_SIZES[q] // _qraw(raw, q).dtype.itemsize) // 256)
    g_use = grid_lds1 if q == IQ1_S else (grid_lds2 if q == IQ2_XXS else grid)
    b0, b1 = _cdna_dequant_sub32(q, raw, e_off, gn, kb * n_sub + sub, in_features, lg, g_use)
    return acc[ti, nj].store(UOp.wmma(a1, b1, UOp.wmma(a0, b0, acc.after(kb, sub, nj, ti)[ti, nj], *MFMA_ARG), *MFMA_ARG)).end(ti, nj)
  af = acc.after(_qswitch(ggml_type, [(q, _run_q(q)) for q in _CDNA_MOE_QUANTS]).end(sub).barrier().end(kb))
  ti_o, nj_o = UOp.range(tm, 15), UOp.range(tn, 16)
  gn_o = nb * bn + (wave * tn + nj_o) * 16 + col
  st = UOp.group(*(out[idx_r[ti_o * 16 + lg * 4 + r].load().cast(dtypes.weakint).maximum(0).minimum(max_t).valid((ti_o * 16 + lg * 4 + r) < t_cnt),
                       gn_o.minimum(out_features - 1).valid(gn_o < out_features)].store(
    af[ti_o, nj_o, r].load().cast(out.dtype)) for r in range(4))).end(nj_o, ti_o)
  return st.end(lane, wave, gid).sink(arg=KernelInfo(name="linear_quant_moe_mfma", opts_to_apply=()))
