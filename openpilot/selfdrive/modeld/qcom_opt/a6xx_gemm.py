"""General Adreno A6xx (a630) THREAD128 + MERGEDREGS FP16-accumulated GEMM compiler.

Rewrites eligible tinygrad QCOMCL 2D image2d_t reduction kernels (4x8 and 8x8 tiles)
into tight hand-scheduled A6xx ISA using:
  - THREAD128 + MERGEDREGS (unlocks double-rate FP16 ALU on Adreno 630)
  - Vectorized (rpt3)mad.f16 inner loop with alias-free register allocation
    (eff <= 16 -> 3 waves/SP for 8x8; eff <= 12 -> 4 waves/SP for 4x8)
  - General float32 epilogue codegen (pure, bias, residual, scale, GELU, erf-GELU, SiLU)

Falls back cleanly (returns None) whenever a kernel does not strictly match all invariants.
"""

from __future__ import annotations

import ast
import re
import struct
from dataclasses import dataclass
from typing import Any

# Magic tag embedded in unused header padding of patched QCOM libs so QCOMProgramData
# knows to enable THREAD128 + MERGEDREGS when encoding SP_CS_CNTL_0 / SP_CS_WGE_CNTL.
A6XX_T128_MERG_MAGIC = b"TG_A6XX_T128M!"

# ---------------------------------------------------------------------------
# A6xx ISA encoders (verified against Mesa ir3 disas_adreno on Adreno 630)
# ---------------------------------------------------------------------------

def R(n: int, c: int = 0) -> int:
  return (n << 2) | c


def _f32_bits(v: float) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def nop(rpt: int = 0, sy: bool = False, ss: bool = False) -> int:
  return ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (rpt << 40)


def end_op() -> int:
  return 0x03000000_00000000


def br_p0(rel: int) -> int:
  return (0x00800000 << 32) | (rel & 0xFFFFFFFF)


def br_not_p0(rel: int) -> int:
  return (0x00900000 << 32) | (rel & 0xFFFFFFFF)


def mov_imm_s32(dst: int, imm: int, sy: bool = False, ss: bool = False) -> int:
  return (0x20554000 << 32) | ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (dst << 32) | (imm & 0xFFFFFFFF)


def mov_imm_f32(dst: int, val: float, sy: bool = False, ss: bool = False) -> int:
  return (0x20444000 << 32) | ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (dst << 32) | _f32_bits(val)


def mov_f32(dst: int, src: int, rpt: int = 0, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x20044000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | (rpt << 40)
    | (dst << 32)
    | src
  )


def mov_f16_imm0(dst: int) -> int:
  return (0x20400000 << 32) | (dst << 32)


def mov_f16(dst: int, src: int, rpt: int = 0) -> int:
  return (0x20000000 << 32) | (rpt << 40) | (dst << 32) | src


def cov_f16f32(dst: int, src: int, rpt: int = 3, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x20004000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | ((1 << 43) if rpt else 0)
    | (rpt << 40)
    | (dst << 32)
    | src
  )


def add_s_reg(dst: int, s0: int, s1: int, ss: bool = False, sy: bool = False) -> int:
  return (0x42300000 << 32) | ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (dst << 32) | (s1 << 16) | s0


def add_s_imm(dst: int, s0: int, imm: int, ss: bool = False, sy: bool = False) -> int:
  assert -512 <= imm <= 511, f"add_s_imm out of 10-bit signed range: {imm}"
  return (
    (0x42300000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | (dst << 32)
    | (1 << 29)
    | ((imm & 0x7FF) << 16)
    | s0
  )


def add_s_const(dst: int, s0: int, creg: int) -> int:
  return (0x42300000 << 32) | (dst << 32) | (s0 << 16) | (1 << 12) | creg


def mul_u24_reg(dst: int, s0: int, s1: int) -> int:
  return (0x46100000 << 32) | (dst << 32) | (s1 << 16) | s0


def mul_u24_imm(dst: int, s0: int, imm: int) -> int:
  assert -512 <= imm <= 511, f"mul_u24_imm out of range: {imm}"
  return (0x46100000 << 32) | (dst << 32) | (1 << 29) | ((imm & 0x7FF) << 16) | s0


def shl_b_imm(dst: int, s0: int, sh: int, ss: bool = False) -> int:
  return (0x46D00000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | (1 << 29) | ((sh & 0x7FF) << 16) | s0


def shr_b_imm(dst: int, s0: int, sh: int, ss: bool = False) -> int:
  return (0x46F00000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | (1 << 29) | ((sh & 0x7FF) << 16) | s0


def and_b_imm(dst: int, s0: int, imm: int, ss: bool = False) -> int:
  assert 0 <= imm <= 1023
  return (0x43900000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | (1 << 29) | ((imm & 0x7FF) << 16) | s0


def or_b_reg(dst: int, s0: int, s1: int, ss: bool = False) -> int:
  return (0x43B00000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | (s1 << 16) | s0


def or_b_imm(dst: int, s0: int, imm: int, ss: bool = False, sy: bool = False) -> int:
  assert 0 <= imm <= 1023
  return (
    (0x43B00000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | (dst << 32)
    | (1 << 29)
    | ((imm & 0x7FF) << 16)
    | s0
  )


def cmps_eq_imm(s0: int, imm: int) -> int:
  assert -512 <= imm <= 511
  return (0x42B400F8 << 32) | (1 << 29) | ((imm & 0x7FF) << 16) | s0


def cmps_ne_imm(s0: int, imm: int) -> int:
  assert -512 <= imm <= 511
  return (0x42BC00F8 << 32) | (1 << 29) | ((imm & 0x7FF) << 16) | s0


def nop_jp() -> int:
  return 0x08000000_00000000


def bar_jp() -> int:
  return 0xE8980000_00000000


def fence_op() -> int:
  return 0xF0000000_00000000


def stl_u32_4(off_r: int, val_r: int, sy: bool = False) -> int:
  return (0xC1060100 << 32) | ((1 << 60) if sy else 0) | (off_r << 41) | 0x04800000 | (val_r << 1)


def ldl_u32_4(dst_r: int, off_r: int, imm_off: int = 0) -> int:
  return (0xC0460000 << 32) | (dst_r << 32) | 0x04800001 | (off_r << 14) | ((imm_off & 0x1FFF) << 1)


def stl_u32_2(off_r: int, val_r: int, sy: bool = False) -> int:
  return (0xC1060100 << 32) | ((1 << 60) if sy else 0) | (off_r << 41) | 0x02800000 | (val_r << 1)


def ldl_u32_2(dst_r: int, off_r: int, imm_off: int = 0) -> int:
  return (0xC0460000 << 32) | (dst_r << 32) | 0x02800001 | (off_r << 14) | ((imm_off & 0x1FFF) << 1)


def add_f16(dst_hr: int, s0_hr: int, s1_hr: int, sy: bool = False) -> int:
  return (0x40000000 << 32) | ((1 << 60) if sy else 0) | (dst_hr << 32) | (s1_hr << 16) | s0_hr


def add_f16_rpt3(dst_hr: int, s0_hr: int, s1_hr: int, sy: bool = False) -> int:
  return (0x40000B00 << 32) | ((1 << 60) if sy else 0) | (1 << 51) | (dst_hr << 32) | (s1_hr << 16) | s0_hr


def mad_f16_vec4(dst_hr: int, s0_hr: int, s1_hr: int, s2_hr: int, sy: bool = False, ss: bool = False) -> int:
  return mad_f16_rpt3(dst_hr, s0_hr, s1_hr, s2_hr, sy=sy, ss=ss) | (1 << 43)


def isam_f16(dst_hr: int, coord_r: int, tex_idx: int) -> int:
  return (0xA0000F00 << 32) | (dst_hr << 32) | (tex_idx << 25) | (coord_r << 1) | 1


def isam_f32(dst_r: int, coord_r: int, tex_idx: int) -> int:
  return (0xA0001F00 << 32) | (dst_r << 32) | (tex_idx << 25) | (coord_r << 1) | 1


def mad_f16_rpt3(dst_hr: int, s0_hr: int, s1_hr: int, s2_hr: int, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x63000000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | (s1_hr << 47)
    | (3 << 40)
    | (dst_hr << 32)
    | (1 << 29)
    | (s2_hr << 16)
    | (1 << 15)
    | s0_hr
  )


def add_f32(dst: int, s0: int, s1: int, sy: bool = False, ss: bool = False) -> int:
  return (0x40100000 << 32) | ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (dst << 32) | (s1 << 16) | s0


def mul_f32(dst: int, s0: int, s1: int, sy: bool = False, ss: bool = False) -> int:
  return (0x40700000 << 32) | ((1 << 60) if sy else 0) | ((1 << 44) if ss else 0) | (dst << 32) | (s1 << 16) | s0


def mad_f32(dst: int, s0: int, s1: int, s2: int, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x63800000 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | (s1 << 47)
    | (dst << 32)
    | (s2 << 16)
    | s0
  )


def rcp_f32(dst: int, s0: int, ss: bool = False) -> int:
  return (0x80100000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | s0


def exp2_f32(dst: int, s0: int, ss: bool = False) -> int:
  return (0x80700000 << 32) | ((1 << 44) if ss else 0) | (dst << 32) | s0


def cmps_f_lt(dst: int, s0: int, s1: int) -> int:
  return (0x40B00000 << 32) | (dst << 32) | (s1 << 16) | s0


def cmps_f_gt(dst: int, s0: int, s1: int) -> int:
  return (0x40B20000 << 32) | (dst << 32) | (s1 << 16) | s0


def sel_b32(dst: int, s0: int, s1: int, s2: int) -> int:
  return (0x64800000 << 32) | (s1 << 47) | (dst << 32) | (s2 << 16) | s0


def mov_f32_vec4(dst: int, src: int, broadcast: bool = False) -> int:
  return (0x20044300 << 32) | ((1 << 43) if not broadcast else 0) | (dst << 32) | src


def add_f32_vec4(dst: int, s0: int, s1: int, s1_vec: bool = True, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x40100B00 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | ((1 << 51) if s1_vec else 0)
    | (dst << 32)
    | (s1 << 16)
    | s0
  )


def mul_f32_vec4(dst: int, s0: int, s1: int, s1_vec: bool = True, sy: bool = False, ss: bool = False) -> int:
  return (
    (0x40700B00 << 32)
    | ((1 << 60) if sy else 0)
    | ((1 << 44) if ss else 0)
    | ((1 << 51) if s1_vec else 0)
    | (dst << 32)
    | (s1 << 16)
    | s0
  )


def cmps_f_lt_vec4(dst: int, s0: int, s1: int, s1_vec: bool = True) -> int:
  return (0x40B00B00 << 32) | ((1 << 51) if s1_vec else 0) | (dst << 32) | (s1 << 16) | s0


def cmps_f_gt_vec4(dst: int, s0: int, s1: int, s1_vec: bool = True) -> int:
  return (0x40B20B00 << 32) | ((1 << 51) if s1_vec else 0) | (dst << 32) | (s1 << 16) | s0


def mad_f32_vec4(
  dst: int, s0: int, s1: int, s2: int, s0_vec: bool = True, s1_vec: bool = True, s2_vec: bool = True
) -> int:
  return (
    (0x63800300 << 32)
    | ((1 << 43) if s0_vec else 0)
    | (s1 << 47)
    | (dst << 32)
    | ((1 << 29) if s2_vec else 0)
    | (s2 << 16)
    | ((1 << 15) if s1_vec else 0)
    | s0
  )


def sel_b32_vec4(
  dst: int, s0: int, s1: int, s2: int, s0_vec: bool = True, s1_vec: bool = True, s2_vec: bool = True
) -> int:
  return (
    (0x64800300 << 32)
    | ((1 << 43) if s0_vec else 0)
    | (s1 << 47)
    | (dst << 32)
    | ((1 << 29) if s2_vec else 0)
    | (s2 << 16)
    | ((1 << 15) if s1_vec else 0)
    | s0
  )


def stib_f32_4(val_r: int, coord_r: int, ibo_idx: int = 0) -> int:
  return (0xC0220000 << 32) | (val_r << 32) | (coord_r << 24) | 0x00677A00 | ibo_idx


# ---------------------------------------------------------------------------
# OpenCL C expression normalizer & AST parser
# ---------------------------------------------------------------------------

_C_FLOAT_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?f\b")
_C_TERNARY_RE = re.compile(r"\(\(([^()?]+)\)\?([^?:]+):([^?:]+)\)")


def _c_expr_to_py(expr: str) -> str:
  s = expr.strip()
  # Replace *(buf0+N) with __buf0_N
  s = re.sub(r"\*\(buf0\+(\d+)\)", r"__buf0_\1", s)
  # Strip C float suffixes (e.g. 1.0f -> 1.0)
  s = _C_FLOAT_RE.sub(lambda m: m.group(0)[:-1], s)
  # Strip harmless C casts like ((float)(...)) or (half)(...)
  s = re.sub(r"\(\s*(?:float|half|int)\s*\)", "", s)
  # Handle C ternary ((cond)?a:b) -> _tern(cond, a, b) iteratively (innermost first)
  while "?" in s:
    ns = _C_TERNARY_RE.sub(r"_tern(\1, \2, \3)", s)
    if ns == s:
      # Fallback for non-parenthesized ternary: (cond?a:b)
      ns = re.sub(r"\(([^()?]+)\?([^?:]+):([^?:]+)\)", r"_tern(\1, \2, \3)", s)
      if ns == s:
        raise ValueError(f"Unsupported ternary in expression: {expr}")
    s = ns
  return s


def _parse_c_expr(expr: str) -> ast.expr:
  return ast.parse(_c_expr_to_py(expr), mode="eval").body


def _split_top_args(s: str) -> list[str]:
  args: list[str] = []
  depth = 0
  cur: list[str] = []
  for ch in s:
    if ch == "," and depth == 0:
      args.append("".join(cur).strip())
      cur = []
    else:
      if ch in "([":
        depth += 1
      elif ch in ")]":
        depth -= 1
      cur.append(ch)
  if cur:
    args.append("".join(cur).strip())
  return args


def _strip_outer_parens(s: str) -> str:
  s = s.strip()
  while s.startswith("(") and s.endswith(")"):
    depth = 0
    ok = True
    for i, ch in enumerate(s):
      if ch == "(":
        depth += 1
      elif ch == ")":
        depth -= 1
        if depth == 0 and i < len(s) - 1:
          ok = False
          break
    if ok:
      s = s[1:-1].strip()
    else:
      break
  return s


# ---------------------------------------------------------------------------
# Parsed GEMM specification
# ---------------------------------------------------------------------------

@dataclass
class _ImgRead:
  var: str
  tex_idx: int
  x_ast: ast.expr
  y_ast: ast.expr


@dataclass
class _ImgWrite:
  x_ast: ast.expr
  y_ast: ast.expr
  lane_asts: tuple[ast.expr, ast.expr, ast.expr, ast.expr]


@dataclass
class _GemmSpec:
  u_m: int  # 8 or 4
  u_n: int  # 8
  k_iters: int
  dims: dict[str, int]  # e.g. {"gidx0": 12, "lidx0": 16, "lidx1": 8}
  tex_a: int
  tex_b: int
  a_base_x: ast.expr  # affine in gidx/lidx (at Lidx0=0, rr=0)
  a_row_dx: list[int]  # length u_m (relative to a_base_x, a_row_dx[0] == 0)
  a_row_dy: list[int]  # length u_m (relative to a_base_y, a_row_dy[0] == 0)
  a_base_y: ast.expr  # affine in gidx/lidx (at Lidx0=0, rr=0)
  a_dk_x: int  # step per Lidx0 (usually 1)
  b_base_x: list[ast.expr]  # length 2 (lo, hi at Lidx0=0, kk=0)
  b_base_y: list[ast.expr]  # length 2 (lo, hi)
  b_dk_x: int  # step per Lidx0 (usually 4)
  b_kk_dx: tuple[int, int, int, int]  # offsets for kk=0..3 (usually (0,1,2,3))
  # Nested reduce loops ordered innermost FIRST: [(iters, a_dx, a_dy, b_dx), ...] (len 1..3; a_dy==0 for loops[0])
  loops: list[tuple[int, int, int, int]]
  # Maps buf0 index -> (rr, half_n, lane) where rr in 0..u_m-1, half_n in 0..1, lane in 0..3
  buf_map: dict[int, tuple[int, int, int]]
  # Epilogue definitions (in order)
  int_defs: dict[str, ast.expr]
  ep_reads: dict[str, _ImgRead]
  ep_float_defs: dict[str, ast.expr]
  writes: list[_ImgWrite]
  splitk_lidx: str | None = None
  dot_mode: bool = False


def _substitute_int_vars(node: ast.expr, int_defs: dict[str, ast.expr]) -> ast.expr:
  class _Sub(ast.NodeTransformer):
    def visit_Name(self, n: ast.Name) -> ast.AST:
      if n.id in int_defs:
        return self.visit(int_defs[n.id])
      return n

  return _Sub().visit(node)


def _eval_int_ast(node: ast.expr, env: dict[str, int]) -> int:
  if isinstance(node, ast.Constant) and isinstance(node.value, int):
    return int(node.value)
  if isinstance(node, ast.Name):
    return env[node.id]
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
    return -_eval_int_ast(node.operand, env)
  if isinstance(node, ast.BinOp):
    a = _eval_int_ast(node.left, env)
    b = _eval_int_ast(node.right, env)
    if isinstance(node.op, ast.Add):
      return a + b
    if isinstance(node.op, ast.Sub):
      return a - b
    if isinstance(node.op, ast.Mult):
      return a * b
    if isinstance(node.op, ast.LShift):
      return a << b
    if isinstance(node.op, ast.RShift):
      return a >> b
    if isinstance(node.op, ast.BitAnd):
      return a & b
    if isinstance(node.op, ast.BitOr):
      return a | b
    if isinstance(node.op, ast.FloorDiv):
      return a // b
    if isinstance(node.op, ast.Mod):
      return a % b
  raise ValueError(f"Unsupported int AST node: {ast.dump(node)}")


def _extract_loops_coeffs(
  node: ast.expr, dims: dict[str, int], loop_vars: list[str]
) -> tuple[ast.expr, list[int]]:
  """Split an integer expr `f(ids, L0, L1, ...)` into `(f(ids, 0, ...), [d_L0, d_L1, ...])` with exact linearity check."""
  pts = [
    dict.fromkeys(dims, 0),
    {k: max(0, v - 1) for k, v in dims.items()},
    {k: v // 2 for k, v in dims.items()},
  ]
  zeros = dict.fromkeys(loop_vars, 0)
  dks: list[int] = []
  for lv in loop_vars:
    dk_seen: int | None = None
    for pt in pts:
      v0 = _eval_int_ast(node, pt | zeros)
      v1 = _eval_int_ast(node, pt | zeros | {lv: 1})
      v2 = _eval_int_ast(node, pt | zeros | {lv: 2})
      dk = v1 - v0
      if v2 - v1 != dk:
        raise ValueError(f"Non-linear in {lv}")
      if dk_seen is None:
        dk_seen = dk
      elif dk != dk_seen:
        raise ValueError(f"{lv} stride depends on thread ID")
    assert dk_seen is not None
    dks.append(dk_seen)
  # Check separability across pairs of loop vars
  for i in range(len(loop_vars)):
    for j in range(i + 1, len(loop_vars)):
      pt = pts[1]
      v00 = _eval_int_ast(node, pt | zeros)
      v11 = _eval_int_ast(node, pt | zeros | {loop_vars[i]: 1, loop_vars[j]: 1})
      if v11 != v00 + dks[i] + dks[j]:
        raise ValueError("Non-separable loop vars")

  lv_set = set(loop_vars)

  class _ZeroL(ast.NodeTransformer):
    def visit_Name(self, n: ast.Name) -> ast.AST:
      if n.id in lv_set:
        return ast.Constant(value=0)
      return n

  base = _ZeroL().visit(ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval").body))
  return base, dks


def _const_diff(a: ast.expr, b: ast.expr, dims: dict[str, int]) -> int | None:
  """Return constant integer (a - b) if identical across all thread IDs, else None."""
  pts = [
    dict.fromkeys(dims, 0),
    {k: max(0, v - 1) for k, v in dims.items()},
    {k: v // 2 for k, v in dims.items()},
  ]
  for k, v in dims.items():
    if v > 1:
      p = dict.fromkeys(dims, 0)
      p[k] = 1
      pts.append(p)
  d0 = _eval_int_ast(a, pts[0]) - _eval_int_ast(b, pts[0])
  for p in pts[1:]:
    if _eval_int_ast(a, p) - _eval_int_ast(b, p) != d0:
      return None
  return d0


def _parse_kernel(src: str) -> _GemmSpec | None:
  """Parse a tinygrad QCOMCL 4x8 or 8x8 image2d_t GEMM kernel."""
  lines = src.splitlines()
  hdr = next((l for l in lines if "__kernel void " in l), None)
  if hdr is None:
    return None

  # Must only have image2d_t params (1 write_only data0 + N read_only texs); no __global pointers
  m_params = re.search(r"__kernel void \w+\(([^)]+)\)", hdr)
  if not m_params:
    return None
  params = [p.strip() for p in m_params.group(1).split(",")]
  tex_map: dict[str, int] = {}
  ibo_name: str | None = None
  tex_idx = 0
  for p in params:
    toks = p.split()
    if len(toks) == 3 and toks[0] == "write_only" and toks[1] == "image2d_t":
      if ibo_name is not None:
        return None
      ibo_name = toks[2]
    elif len(toks) == 3 and toks[0] == "read_only" and toks[1] == "image2d_t":
      tex_map[toks[2]] = tex_idx
      tex_idx += 1
    else:
      return None
  if ibo_name is None or tex_idx < 2:
    return None

  # Check accumulator buffer size: 4 (1x4), 8 (1x8), 16 (4x4), 32 (4x8), or 64 (8x8)
  # Also detect Split-K local-memory reduction (`float buf1[N]` + `__local float` + `barrier(CLK_LOCAL_MEM_FENCE)`)!
  m_buf0 = re.search(r"float buf0\[(\d+)\];", src)
  if not m_buf0:
    return None
  buf_sz = int(m_buf0.group(1))
  is_splitk = "__local float" in src and "barrier(CLK_LOCAL_MEM_FENCE);" in src
  if is_splitk:
    m_buf1 = re.search(r"float buf1\[(\d+)\];", src)
    if not m_buf1 or int(m_buf1.group(1)) != buf_sz or re.search(r"(?<!__local )float buf2\[", src):
      return None
    acc_buf_name = "buf1"
  else:
    if "__local" in src or "barrier(" in src or "float buf1[" in src:
      return None
    acc_buf_name = "buf0"

  if buf_sz == 4:
    u_m, u_n = 1, 4
  elif buf_sz == 8:
    u_m, u_n = 1, 8
  elif buf_sz == 16:
    u_m, u_n = 4, 4
  elif buf_sz == 24:
    u_m, u_n = 3, 8
  elif buf_sz == 32:
    u_m, u_n = 4, 8
  elif buf_sz == 64:
    u_m, u_n = 8, 8
  else:
    return None
  if is_splitk and u_m in (3, 8):
    return None
  if u_m == 1 and not is_splitk:
    return None
  n_bgroups = u_n // 4  # 1 for 1x4/4x4, 2 for 1x8/4x8/8x8

  # For Split-K, locate `barrier(CLK_LOCAL_MEM_FENCE);` so we separate the MAC loop nest from the local-reduce loop
  barrier_line = -1
  if is_splitk:
    barrier_line = next((i for i, l in enumerate(lines) if "barrier(CLK_LOCAL_MEM_FENCE);" in l), -1)
    if barrier_line < 0:
      return None

  # Extract 1..3 perfectly nested reduction loops (before barrier_line if Split-K)
  scan_end = barrier_line if is_splitk else len(lines)
  loop_hdrs: list[tuple[int, str, int]] = []
  for i in range(scan_end):
    l = lines[i]
    if "for (" in l:
      m_l = re.match(r"\s*for \(int (Lidx\d+) = 0; \1 < (\d+); \1\+\+\) \{", l)
      if not m_l:
        return None
      loop_hdrs.append((i, m_l.group(1), int(m_l.group(2))))
  if not (1 <= len(loop_hdrs) <= 3):
    return None
  if is_splitk and len(loop_hdrs) != 1:
    return None
  loop_start_line = loop_hdrs[0][0]
  loop_vars = [lv for _, lv, _ in loop_hdrs]
  loop_counts = [cnt for _, _, cnt in loop_hdrs]
  tot_k = 1
  for cnt in loop_counts:
    tot_k *= cnt
  min_k = 2 if (is_splitk and u_m == 1) else (4 if is_splitk else 8)
  if tot_k < min_k or tot_k > 1024 or any(c < 2 for c in loop_counts):
    return None
  # Find matching outer closing brace by brace depth from outer loop header
  depth = 0
  loop_end_line: int | None = None
  for i in range(loop_start_line, scan_end):
    depth += lines[i].count("{") - lines[i].count("}")
    if depth == 0:
      loop_end_line = i
      break
  if loop_end_line is None:
    return None
  inner_hdr_lines = {idx for idx, _, _ in loop_hdrs}
  closing_braces = 0
  for i in range(loop_end_line, loop_start_line, -1):
    if lines[i].strip() == "}":
      closing_braces += 1
    else:
      break
  if closing_braces < len(loop_hdrs):
    return None
  body_end_line = loop_end_line - len(loop_hdrs) + 1

  # Parse prologue IDs and int defs
  dims: dict[str, int] = {}
  int_defs: dict[str, ast.expr] = {}
  for l in lines[:loop_start_line]:
    s = l.strip()
    m_id = re.match(r"int (gidx[012]|lidx[012]) = get_(?:group|local)_id\((\d)\);\s*/\*\s*(\d+)\s*\*/", s)
    if m_id:
      dims[m_id.group(1)] = int(m_id.group(3))
      continue
    m_int = re.match(r"int (alu\d+) = (.+);", s)
    if m_int:
      int_defs[m_int.group(1)] = _substitute_int_vars(_parse_c_expr(m_int.group(2)), int_defs)
      continue
    if s.startswith(f"*({acc_buf_name}+") and s.endswith("= 0.0f;"):
      continue
  if not dims:
    return None

  # Total packed lidx bits must fit in 8 bits (lidx0*lidx1*lidx2 <= 256)
  lidx_bits = sum((dims[k] - 1).bit_length() for k in ("lidx0", "lidx1", "lidx2") if k in dims)
  if lidx_bits > 8:
    return None

  # Parse loop body: int alus, read_imagef, and MAC updates
  loop_int_defs = dict(int_defs)
  loop_reads: dict[str, _ImgRead] = {}
  mac_terms: dict[int, list[tuple[str, int, str, int]]] = {}
  lane_idx = {"x": 0, "y": 1, "z": 2, "w": 3}

  mac_re = re.compile(rf"\*\({acc_buf_name}\+(\d+)\) = \(\(\*\({acc_buf_name}\+(\d+)\)\)\+(.+)\);")
  for li_idx in range(loop_start_line + 1, body_end_line):
    if li_idx in inner_hdr_lines:
      continue
    s = lines[li_idx].strip()
    if not s:
      continue
    m_int = re.match(r"int (alu\d+) = (.+);", s)
    if m_int:
      loop_int_defs[m_int.group(1)] = _substitute_int_vars(_parse_c_expr(m_int.group(2)), loop_int_defs)
      continue
    m_rd = re.match(r"float4 (val\d+) = read_imagef\((\w+), smp, \(int2\)\((.+)\)\);", s)
    if m_rd:
      var, tname, coord_s = m_rd.group(1), m_rd.group(2), m_rd.group(3)
      if tname not in tex_map:
        return None
      xy = _split_top_args(coord_s)
      if len(xy) != 2:
        return None
      x_ast = _substitute_int_vars(_parse_c_expr(xy[0]), loop_int_defs)
      y_ast = _substitute_int_vars(_parse_c_expr(xy[1]), loop_int_defs)
      loop_reads[var] = _ImgRead(var, tex_map[tname], x_ast, y_ast)
      continue
    m_mac = mac_re.match(s)
    if m_mac:
      bidx = int(m_mac.group(1))
      if bidx != int(m_mac.group(2)):
        return None
      prods = re.findall(r"\((val\d+)\.([xyzw])\*(val\d+)\.([xyzw])\)", m_mac.group(3))
      if len(prods) != 4:
        return None
      mac_terms[bidx] = [(a, lane_idx[ac], b, lane_idx[bc]) for a, ac, b, bc in prods]
      continue
    return None

  if len(mac_terms) != buf_sz or len(loop_reads) != u_m + u_n:
    return None

  # Identify A vs B: supports both outer-product GEMM (a.k * b_k.lane) and dot-product B=1 GEMV (a.k * b_lane.k)!
  a_vals_set: set[str] = set()
  b_groups: dict[tuple[str, str, str, str], int] = {}
  raw_buf_map: dict[int, tuple[str, tuple[str, str, str, str], int]] = {}
  dot_mode = False

  if u_m == 1 and all(
    len({p[0] for p in prods}) == 1
    and len({p[2] for p in prods}) == 1
    and all(p[1] == p[3] for p in prods)
    and sorted(p[1] for p in prods) == [0, 1, 2, 3]
    for prods in mac_terms.values()
  ):
    var_cnt: dict[str, int] = {}
    for prods in mac_terms.values():
      v0, v1 = prods[0][0], prods[0][2]
      var_cnt[v0] = var_cnt.get(v0, 0) + 1
      var_cnt[v1] = var_cnt.get(v1, 0) + 1
    a_cands = [v for v, c in var_cnt.items() if c == u_n]
    if len(a_cands) != 1:
      return None
    a_var = a_cands[0]
    b_by_bidx: dict[int, str] = {}
    for bidx, prods in mac_terms.items():
      v0, v1 = prods[0][0], prods[0][2]
      b_by_bidx[bidx] = v1 if v0 == a_var else v0
    if len(set(b_by_bidx.values())) != u_n or any(i not in b_by_bidx for i in range(u_n)):
      return None
    a_vals_set.add(a_var)
    for g in range(n_bgroups):
      bt = (b_by_bidx[g * 4 + 0], b_by_bidx[g * 4 + 1], b_by_bidx[g * 4 + 2], b_by_bidx[g * 4 + 3])
      b_groups[bt] = g
      for lane in range(4):
        raw_buf_map[g * 4 + lane] = (a_var, bt, lane)
    dot_mode = True
  else:
    for bidx, prods in mac_terms.items():
      # Determine whether first factor is constant var (A) with distinct lanes 0..3
      v0s = [p[0] for p in prods]
      c0s = [p[1] for p in prods]
      v1s = [p[2] for p in prods]
      c1s = [p[3] for p in prods]
      if len(set(v0s)) == 1 and sorted(c0s) == [0, 1, 2, 3] and len(set(c1s)) == 1 and len(set(v1s)) == 4:
        a_var = v0s[0]
        # Order B vars by k = 0,1,2,3
        b_by_k = {c0: v1 for _, c0, v1, _ in prods}
        b_tup = (b_by_k[0], b_by_k[1], b_by_k[2], b_by_k[3])
        out_lane = c1s[0]
      elif len(set(v1s)) == 1 and sorted(c1s) == [0, 1, 2, 3] and len(set(c0s)) == 1 and len(set(v0s)) == 4:
        a_var = v1s[0]
        b_by_k = {c1: v0 for v0, _, _, c1 in prods}
        b_tup = (b_by_k[0], b_by_k[1], b_by_k[2], b_by_k[3])
        out_lane = c0s[0]
      else:
        return None
      a_vals_set.add(a_var)
      if b_tup not in b_groups:
        b_groups[b_tup] = len(b_groups)
      raw_buf_map[bidx] = (a_var, b_tup, out_lane)

  if len(a_vals_set) != u_m or len(b_groups) != n_bgroups:
    return None

  # Verify all A loads come from same texture and are linear in all loop_vars
  a_texs = {loop_reads[v].tex_idx for v in a_vals_set}
  if len(a_texs) != 1:
    return None
  tex_a = next(iter(a_texs))

  a_info: list[tuple[str, ast.expr, ast.expr, tuple[int, ...], tuple[int, ...]]] = []
  for v in a_vals_set:
    rd = loop_reads[v]
    try:
      x0, dkxs = _extract_loops_coeffs(rd.x_ast, dims, loop_vars)
      y0, dkys = _extract_loops_coeffs(rd.y_ast, dims, loop_vars)
    except ValueError:
      return None
    if any(not (-512 <= d <= 511) for d in dkxs + dkys):
      return None
    a_info.append((v, x0, y0, tuple(dkxs), tuple(dkys)))
  if len({(x[3], x[4]) for x in a_info}) != 1:
    return None
  a_dxs_raw, a_dys_raw = a_info[0][3], a_info[0][4]

  # Verify all A rows have constant (dy, dx) offsets relative to each other, and sort by (dy, dx).
  ref_x0, ref_y0 = a_info[0][1], a_info[0][2]
  a_rel: list[tuple[int, int, str, ast.expr, ast.expr]] = []
  for v, x0, y0, _, _ in a_info:
    dx = _const_diff(x0, ref_x0, dims)
    dy = _const_diff(y0, ref_y0, dims)
    if dx is None or dy is None:
      return None
    a_rel.append((dy, dx, v, x0, y0))
  a_rel.sort(key=lambda t: (t[0], t[1]))
  a_base_x, a_base_y = a_rel[0][3], a_rel[0][4]
  dy0, dx0 = a_rel[0][0], a_rel[0][1]
  ordered_a_vars = [t[2] for t in a_rel]
  a_row_dx = [t[1] - dx0 for t in a_rel]
  a_row_dy = [t[0] - dy0 for t in a_rel]
  if any(not (-512 <= d <= 511) for d in a_row_dy):
    return None
  a_var_to_rr = {v: i for i, v in enumerate(ordered_a_vars)}

  # Verify all B loads (4 for 4x4, 8 for 4x8/8x8) come from same texture, linear in all loop_vars (b_dy == 0)
  b_tups = list(b_groups.keys())
  b_all_vars = [v for tup in b_tups for v in tup]
  if len(set(b_all_vars)) != u_n:
    return None
  b_texs = {loop_reads[v].tex_idx for v in b_all_vars}
  if len(b_texs) != 1:
    return None
  tex_b = next(iter(b_texs))

  b_base_x: list[ast.expr] = []
  b_base_y: list[ast.expr] = []
  b_dxs_raw: tuple[int, ...] | None = None
  b_kk_dx: tuple[int, int, int, int] | None = None
  for tup in b_tups:
    k_xs: list[ast.expr] = []
    k_ys: list[ast.expr] = []
    for v in tup:
      rd = loop_reads[v]
      try:
        x0, dkxs = _extract_loops_coeffs(rd.x_ast, dims, loop_vars)
        y0, dkys = _extract_loops_coeffs(rd.y_ast, dims, loop_vars)
      except ValueError:
        return None
      if any(d != 0 for d in dkys) or any(not (-512 <= d <= 511) for d in dkxs):
        return None
      dkxs_t = tuple(dkxs)
      if b_dxs_raw is None:
        b_dxs_raw = dkxs_t
      elif dkxs_t != b_dxs_raw:
        return None
      k_xs.append(x0)
      k_ys.append(y0)
    # All 4 kk in a B half must share the same y
    for kk in range(1, 4):
      if _const_diff(k_ys[kk], k_ys[0], dims) != 0:
        return None
    dxs = tuple(_const_diff(k_xs[kk], k_xs[0], dims) for kk in range(4))
    if any(d is None or not (-512 <= d <= 511) for d in dxs):
      return None
    dxs_i = (int(dxs[0]), int(dxs[1]), int(dxs[2]), int(dxs[3]))  # type: ignore[arg-type]
    if b_kk_dx is None:
      b_kk_dx = dxs_i
    elif dxs_i != b_kk_dx:
      return None
    b_base_x.append(k_xs[0])
    b_base_y.append(k_ys[0])
  assert b_dxs_raw is not None and b_kk_dx is not None

  # Order loops so the largest a_dy==0 loop is innermost (loops[0]); outer loops can step a_dy too!
  raw_loops = [(loop_counts[i], a_dxs_raw[i], a_dys_raw[i], b_dxs_raw[i]) for i in range(len(loop_vars))]
  raw_loops.sort(key=lambda t: (t[2] != 0, -t[0]))
  if raw_loops[0][2] != 0:
    return None
  # For multi-loop kernels, r1.z/r1.w hold outer counters so require a_row_dx within +/-511
  if len(raw_loops) > 1 and any(abs(d) > 511 for d in a_row_dx):
    return None
  k_iters = raw_loops[0][0]
  a_dk_x = raw_loops[0][1]
  b_dk_x = raw_loops[0][3]

  if len(b_base_x) == 1:
    b_base_x.append(b_base_x[0])
    b_base_y.append(b_base_y[0])

  # Verify b_base_y[0] and b_base_y[1] differ by a constant (so we only pack b_base_y[0] into r0.z!)
  by_diff = _const_diff(b_base_y[1], b_base_y[0], dims)
  if by_diff is None or not (-512 <= by_diff <= 511):
    return None
  # Check max value of b_base_y[0] fits in 14 bits (0..16383)
  max_env = {k: v - 1 for k, v in dims.items()}
  min_env = dict.fromkeys(dims, 0)
  if not (0 <= _eval_int_ast(b_base_y[0], min_env) and _eval_int_ast(b_base_y[0], max_env) < 16384):
    return None

  buf_map: dict[int, tuple[int, int, int]] = {}
  for bidx, (a_var, b_tup, out_lane) in raw_buf_map.items():
    buf_map[bidx] = (a_var_to_rr[a_var], b_groups[b_tup], out_lane)

  # Parse epilogue (after loop_end_line, or after Split-K's local-reduction loop!)
  ep_int_defs = dict(int_defs)
  ep_reads: dict[str, _ImgRead] = {}
  ep_float_defs: dict[str, ast.expr] = {}
  writes: list[_ImgWrite] = []
  splitk_lidx: str | None = None
  ep_start = loop_end_line + 1

  if is_splitk:
    # Find the local-reduction loop after barrier_line and harvest any outer `int aluN` defs before it
    red_start = -1
    for i in range(loop_end_line + 1, len(lines)):
      s = lines[i].strip()
      if i > barrier_line and s.startswith("for ("):
        red_start = i
        break
      m_int = re.match(r"int (alu\d+) = (.+);", s)
      if m_int:
        try:
          ep_int_defs[m_int.group(1)] = _substitute_int_vars(_parse_c_expr(m_int.group(2)), ep_int_defs)
        except ValueError:
          pass
    if red_start < 0:
      return None
    m_rl = re.match(r"\s*for \(int (Lidx\d+) = 0; \1 < (\d+); \1\+\+\) \{", lines[red_start])
    if not m_rl:
      return None
    red_cnt = int(m_rl.group(2))
    depth = 0
    red_end = -1
    for i in range(red_start, len(lines)):
      depth += lines[i].count("{") - lines[i].count("}")
      if depth == 0:
        red_end = i
        break
    if red_end < 0:
      return None
    ep_start = red_end + 1

  guard_bool: str | None = None
  for l in lines[ep_start:]:
    s = l.strip()
    if not s or s == "}":
      continue
    if is_splitk:
      m_b = re.match(r"bool (alu\d+) = \((lidx[012])==0\);", s)
      if m_b:
        guard_bool = m_b.group(1)
        splitk_lidx = m_b.group(2)
        continue
      if guard_bool is not None and s == f"if ({guard_bool}) {{":
        continue
      m_if0 = re.match(r"if \(\((lidx[012])==0\)\) \{", s)
      if m_if0:
        splitk_lidx = m_if0.group(1)
        continue
    m_int = re.match(r"int (alu\d+) = (.+);", s)
    if m_int:
      ep_int_defs[m_int.group(1)] = _substitute_int_vars(_parse_c_expr(m_int.group(2)), ep_int_defs)
      continue
    m_rd = re.match(r"float4 (val\d+) = read_imagef\((\w+), smp, \(int2\)\((.+)\)\);", s)
    if m_rd:
      var, tname, coord_s = m_rd.group(1), m_rd.group(2), m_rd.group(3)
      if tname not in tex_map:
        return None
      xy = _split_top_args(coord_s)
      if len(xy) != 2:
        return None
      ep_reads[var] = _ImgRead(
        var,
        tex_map[tname],
        _substitute_int_vars(_parse_c_expr(xy[0]), ep_int_defs),
        _substitute_int_vars(_parse_c_expr(xy[1]), ep_int_defs),
      )
      continue
    m_fl = re.match(r"float (alu\d+) = (.+);", s)
    if m_fl:
      try:
        ep_float_defs[m_fl.group(1)] = _parse_c_expr(m_fl.group(2))
      except ValueError:
        return None
      continue
    m_wr = re.match(r"write_imagef\((\w+), \(int2\)\((.+)\), \(float4\)\((.+)\)\);", s)
    if m_wr:
      if m_wr.group(1) != ibo_name:
        return None
      inner = s[len("write_imagef(") : -2]
      wargs = _split_top_args(inner)
      if len(wargs) != 3 or wargs[0] != ibo_name:
        return None
      c_s = wargs[1].strip()
      v_s = wargs[2].strip()
      if not c_s.startswith("(int2)") or not v_s.startswith("(float4)"):
        return None
      xy = _split_top_args(_strip_outer_parens(c_s[len("(int2)") :]))
      lanes = _split_top_args(_strip_outer_parens(v_s[len("(float4)") :]))
      if len(xy) != 2 or len(lanes) != 4:
        return None
      try:
        writes.append(
          _ImgWrite(
            _substitute_int_vars(_parse_c_expr(xy[0]), ep_int_defs),
            _substitute_int_vars(_parse_c_expr(xy[1]), ep_int_defs),
            (
              _parse_c_expr(lanes[0]),
              _parse_c_expr(lanes[1]),
              _parse_c_expr(lanes[2]),
              _parse_c_expr(lanes[3]),
            ),
          )
        )
      except ValueError:
        return None
      continue
    return None

  if len(writes) != u_m * n_bgroups:
    return None
  if is_splitk:
    if splitk_lidx is None or splitk_lidx not in dims or dims[splitk_lidx] != red_cnt:
      return None
    if u_m == 1:
      n_xy = 1
      for ln in ("lidx0", "lidx1", "lidx2"):
        if ln in dims and ln != splitk_lidx:
          n_xy *= dims[ln]
      if n_xy < 4 or n_xy * red_cnt < 64:
        return None

  return _GemmSpec(
    u_m=u_m,
    u_n=u_n,
    k_iters=k_iters,
    dims=dims,
    tex_a=tex_a,
    tex_b=tex_b,
    a_base_x=a_base_x,
    a_row_dx=a_row_dx,
    a_row_dy=a_row_dy,
    a_base_y=a_base_y,
    a_dk_x=a_dk_x,
    b_base_x=b_base_x,
    b_base_y=b_base_y,
    b_dk_x=b_dk_x,
    b_kk_dx=b_kk_dx,
    loops=raw_loops,
    buf_map=buf_map,
    int_defs=ep_int_defs,
    ep_reads=ep_reads,
    ep_float_defs=ep_float_defs,
    writes=writes,
    splitk_lidx=splitk_lidx,
    dot_mode=dot_mode,
  )


# ---------------------------------------------------------------------------
# A6xx Code Generator (Prologue + 8x8/4x8 Inner Loop + General Float32 Epilogue)
# ---------------------------------------------------------------------------

class _A6xxAsm:
  def __init__(self) -> None:
    self.code: list[int] = []

  def emit(self, *insns: int) -> None:
    self.code.extend(insns)

  def add_imm(self, dst: int, src: int, imm: int, tmp: int | None = None, ss: bool = False) -> None:
    if imm == 0:
      if dst != src or ss:
        self.emit(mov_f32(dst, src, ss=ss))
      return
    if -512 <= imm <= 511:
      self.emit(add_s_imm(dst, src, imm, ss=ss))
      return
    # Split into 2 chunks if within [-1024, 1022], else mov_imm + add_s_reg
    if -1024 <= imm <= 1022:
      c1 = 511 if imm > 0 else -512
      c2 = imm - c1
      self.emit(add_s_imm(dst, src, c1, ss=ss), nop(3), add_s_imm(dst, dst, c2))
      return
    assert tmp is not None and tmp != src
    self.emit(mov_imm_s32(tmp, imm, ss=ss), nop(5), add_s_reg(dst, src, tmp))

  def eval_int(self, node: ast.expr, dst: int, id_regs: dict[str, int], temps: list[int]) -> None:
    """Evaluate an integer AST into `dst` using `temps` (conservative nops; runs only in prologue/epilogue)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
      self.emit(mov_imm_s32(dst, int(node.value)))
      return
    if isinstance(node, ast.Name):
      r = id_regs[node.id]
      if r != dst:
        self.emit(mov_f32(dst, r))
      return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
      if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
        self.emit(mov_imm_s32(dst, -int(node.operand.value)))
        return
      raise ValueError("Unsupported non-const unary minus in int expr")
    if isinstance(node, ast.BinOp):
      # Constant right-hand side fast paths
      if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
        rv = int(node.right.value)
        self.eval_int(node.left, dst, id_regs, temps)
        self.emit(nop(5))
        if isinstance(node.op, ast.Add):
          self.add_imm(dst, dst, rv, tmp=temps[0])
          return
        if isinstance(node.op, ast.Sub):
          self.add_imm(dst, dst, -rv, tmp=temps[0])
          return
        if isinstance(node.op, ast.LShift):
          self.emit(shl_b_imm(dst, dst, rv))
          return
        if isinstance(node.op, ast.RShift):
          self.emit(shr_b_imm(dst, dst, rv))
          return
        if isinstance(node.op, ast.BitAnd) and 0 <= rv <= 1023:
          self.emit(and_b_imm(dst, dst, rv))
          return
        if isinstance(node.op, ast.BitOr) and 0 <= rv <= 1023:
          self.emit(or_b_imm(dst, dst, rv))
          return
        if isinstance(node.op, ast.Mult):
          if rv == 0:
            self.emit(mov_imm_s32(dst, 0))
            return
          if rv == 1:
            return
          if rv > 0 and (rv & (rv - 1)) == 0:
            self.emit(shl_b_imm(dst, dst, rv.bit_length() - 1))
            return
          if -512 <= rv <= 511:
            self.emit(mul_u24_imm(dst, dst, rv))
            return
          t = temps[0]
          self.emit(mov_imm_s32(t, rv), nop(5), mul_u24_reg(dst, dst, t))
          return
        if isinstance(node.op, ast.FloorDiv) and rv > 0 and (rv & (rv - 1)) == 0:
          self.emit(shr_b_imm(dst, dst, rv.bit_length() - 1))
          return
        if isinstance(node.op, ast.Mod) and rv > 0 and (rv & (rv - 1)) == 0 and rv <= 1024:
          self.emit(and_b_imm(dst, dst, rv - 1))
          return
      # General binary op (evaluate left with full `temps`, right with `temps[1:]`)
      t = temps[0]
      self.eval_int(node.left, dst, id_regs, temps)
      self.eval_int(node.right, t, id_regs, temps[1:])
      self.emit(nop(5))
      if isinstance(node.op, ast.Add):
        self.emit(add_s_reg(dst, dst, t))
      elif isinstance(node.op, ast.Mult):
        self.emit(mul_u24_reg(dst, dst, t))
      elif isinstance(node.op, ast.BitOr):
        self.emit(or_b_reg(dst, dst, t))
      else:
        raise ValueError(f"Unsupported int BinOp: {ast.dump(node)}")
      return
    raise ValueError(f"Unsupported int AST: {ast.dump(node)}")

  def eval_f32(
    self,
    node: ast.expr,
    dst: int,
    acc_regs: dict[int, int],  # buf0_idx -> full reg holding converted f32 scalar
    rd_regs: dict[str, int],  # val_name -> base scalar reg (x,y,z,w)
    fdefs: dict[str, ast.expr],
    temps: list[int],
    cse: dict[str, int] | None = None,
  ) -> None:
    """Evaluate a float32 epilogue AST into `dst` (full scalar reg) using `temps`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
      self.emit(mov_imm_f32(dst, float(node.value)))
      return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
      if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
        self.emit(mov_imm_f32(dst, -float(node.operand.value)))
        return
      t = temps[0]
      self.eval_f32(node.operand, dst, acc_regs, rd_regs, fdefs, temps[1:], cse)
      self.emit(mov_imm_f32(t, -1.0), nop(5), mul_f32(dst, dst, t))
      return
    if isinstance(node, ast.Name):
      if node.id.startswith("__buf0_"):
        r = acc_regs[int(node.id[7:])]
        if r != dst:
          self.emit(mov_f32(dst, r))
        return
      if cse is not None and node.id in cse:
        r = cse[node.id]
        if r != dst:
          self.emit(mov_f32(dst, r))
        return
      if node.id in fdefs:
        self.eval_f32(fdefs[node.id], dst, acc_regs, rd_regs, fdefs, temps, cse)
        return
      raise ValueError(f"Unknown float name: {node.id}")
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
      lane = {"x": 0, "y": 1, "z": 2, "w": 3}[node.attr]
      r = rd_regs[node.value.id] + lane
      if r != dst:
        self.emit(mov_f32(dst, r))
      return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
      fn = node.func.id
      if fn == "exp2" and len(node.args) == 1:
        self.eval_f32(node.args[0], dst, acc_regs, rd_regs, fdefs, temps, cse)
        self.emit(nop(5), exp2_f32(dst, dst), nop(0, ss=True))
        return
      if fn == "_tern" and len(node.args) == 3:
        cond, tv, fv = node.args
        if not (isinstance(cond, ast.Compare) and len(cond.ops) == 1 and len(cond.comparators) == 1):
          raise ValueError(f"Unsupported ternary cond: {ast.dump(cond)}")
        t_c, t_a, t_b = temps[0], temps[1], temps[2]
        self.eval_f32(cond.left, t_c, acc_regs, rd_regs, fdefs, temps[3:], cse)
        self.eval_f32(cond.comparators[0], t_a, acc_regs, rd_regs, fdefs, temps[3:], cse)
        self.emit(nop(5))
        op = cond.ops[0]
        if isinstance(op, ast.Lt):
          self.emit(cmps_f_lt(t_c, t_c, t_a))
        elif isinstance(op, ast.Gt):
          self.emit(cmps_f_gt(t_c, t_c, t_a))
        else:
          raise ValueError(f"Unsupported Compare op: {ast.dump(op)}")
        self.eval_f32(tv, t_a, acc_regs, rd_regs, fdefs, temps[3:], cse)
        self.eval_f32(fv, t_b, acc_regs, rd_regs, fdefs, temps[3:], cse)
        self.emit(nop(5), sel_b32(dst, t_a, t_c, t_b))
        return
      raise ValueError(f"Unsupported float Call: {fn}")
    if isinstance(node, ast.BinOp):
      if isinstance(node.op, ast.Div) and isinstance(node.left, ast.Constant) and float(node.left.value) == 1.0:
        self.eval_f32(node.right, dst, acc_regs, rd_regs, fdefs, temps, cse)
        self.emit(nop(5), rcp_f32(dst, dst), nop(0, ss=True))
        return
      left, right = node.left, node.right
      # Sethi-Ullman ordering for commutative ops: evaluate deeper subtree first with full `temps`!
      if isinstance(node.op, (ast.Add, ast.Mult)):
        def _depth(n: ast.expr) -> int:
          if isinstance(n, (ast.Constant, ast.Attribute)):
            return 0
          if isinstance(n, ast.Name):
            if n.id.startswith("__buf0_") or (cse is not None and n.id in cse):
              return 0
            return 1 + _depth(fdefs[n.id]) if n.id in fdefs else 0
          if isinstance(n, ast.UnaryOp):
            return 1 + _depth(n.operand)
          if isinstance(n, ast.BinOp):
            return 1 + max(_depth(n.left), _depth(n.right))
          if isinstance(n, ast.Call):
            return 2 + max((_depth(a) for a in n.args), default=0)
          return 1
        if _depth(right) > _depth(left):
          left, right = right, left
      t = temps[0]
      self.eval_f32(left, dst, acc_regs, rd_regs, fdefs, temps, cse)
      self.eval_f32(right, t, acc_regs, rd_regs, fdefs, temps[1:], cse)
      self.emit(nop(5))
      if isinstance(node.op, ast.Add):
        self.emit(add_f32(dst, dst, t))
      elif isinstance(node.op, ast.Sub):
        t2 = temps[1]
        self.emit(mov_imm_f32(t2, -1.0), nop(5), mad_f32(dst, t2, t, dst))
      elif isinstance(node.op, ast.Mult):
        self.emit(mul_f32(dst, dst, t))
      elif isinstance(node.op, ast.Div):
        self.emit(rcp_f32(t, t), nop(0, ss=True), mul_f32(dst, dst, t))
      else:
        raise ValueError(f"Unsupported float BinOp: {ast.dump(node)}")
      return
    raise ValueError(f"Unsupported float AST: {ast.dump(node)}")


def _count_fdef_uses(node: ast.expr, fdefs: dict[str, ast.expr], counts: dict[str, int]) -> None:
  if isinstance(node, ast.Name) and node.id in fdefs:
    counts[node.id] = counts.get(node.id, 0) + 1
    if counts[node.id] == 1:
      _count_fdef_uses(fdefs[node.id], fdefs, counts)
  else:
    for ch in ast.iter_child_nodes(node):
      if isinstance(ch, ast.expr):
        _count_fdef_uses(ch, fdefs, counts)


def _fdef_topo_order(root: ast.expr, fdefs: dict[str, ast.expr]) -> list[str]:
  order: list[str] = []
  visited: set[str] = set()

  def dfs(n: ast.expr) -> None:
    if isinstance(n, ast.Name) and n.id in fdefs:
      if n.id not in visited:
        visited.add(n.id)
        dfs(fdefs[n.id])
        order.append(n.id)
    else:
      for ch in ast.iter_child_nodes(n):
        if isinstance(ch, ast.expr):
          dfs(ch)

  dfs(root)
  return order


def _collect_refs(node: ast.expr, fdefs: dict[str, ast.expr], bufs: set[int], reads: set[str]) -> None:
  if isinstance(node, ast.Name):
    if node.id.startswith("__buf0_"):
      bufs.add(int(node.id[7:]))
    elif node.id in fdefs:
      _collect_refs(fdefs[node.id], fdefs, bufs, reads)
  elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
    reads.add(node.value.id)
  else:
    for ch in ast.iter_child_nodes(node):
      if isinstance(ch, ast.expr):
        _collect_refs(ch, fdefs, bufs, reads)


# ---------------------------------------------------------------------------
# Symmetric 4-lane (vec4) epilogue DAG matcher & (rpt3) codegen
# ---------------------------------------------------------------------------

class _VNode:
  __slots__ = ("args", "op", "uid")

  def __init__(self, op: str, args: tuple[Any, ...], uid: int) -> None:
    self.op = op
    self.args = args
    self.uid = uid


def _match_vec4_write(
  lanes: tuple[ast.expr, ast.expr, ast.expr, ast.expr],
  fdefs: dict[str, ast.expr],
  buf_map: dict[int, tuple[int, int, int]],
) -> tuple[_VNode, tuple[int, int]] | None:
  """Match 4 structurally identical lane ASTs into a single vec4 DAG + `(rr, hn)` acc identity."""
  memo: dict[tuple[int, int, int, int], _VNode] = {}
  acc_id: list[tuple[int, int] | None] = [None]
  next_uid = [0]

  def mk(op: str, *args: Any) -> _VNode:
    u = next_uid[0]
    next_uid[0] = u + 1
    return _VNode(op, args, u)

  def _resolve(n: ast.expr) -> ast.expr:
    while isinstance(n, ast.Name) and n.id in fdefs:
      n = fdefs[n.id]
    return n

  def _const_val(n: ast.expr) -> float | None:
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
      return float(n.value)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
      v = _const_val(n.operand)
      return -v if v is not None else None
    return None

  def walk(n0: ast.expr, n1: ast.expr, n2: ast.expr, n3: ast.expr) -> _VNode | None:
    key = (id(n0), id(n1), id(n2), id(n3))
    if key in memo:
      return memo[key]

    # Expand fdefs if all 4 are Names in fdefs
    if all(isinstance(n, ast.Name) and n.id in fdefs for n in (n0, n1, n2, n3)):
      res = walk(fdefs[n0.id], fdefs[n1.id], fdefs[n2.id], fdefs[n3.id])  # type: ignore[union-attr]
      if res is not None:
        memo[key] = res
      return res

    r0, r1, r2, r3 = _resolve(n0), _resolve(n1), _resolve(n2), _resolve(n3)
    # 1) Same float constant across all 4 lanes
    c0 = _const_val(r0)
    if c0 is not None:
      c1, c2, c3 = _const_val(r1), _const_val(r2), _const_val(r3)
      if c1 == c0 and c2 == c0 and c3 == c0:
        v = mk("const", c0)
        memo[key] = v
        return v
      return None

    # 2) Accumulator vec4 (__buf0_* mapping to same (rr, hn) with lanes 0,1,2,3)
    if all(isinstance(r, ast.Name) and r.id.startswith("__buf0_") for r in (r0, r1, r2, r3)):
      infos = [buf_map[int(r.id[7:])] for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
      if len({(rr, hn) for rr, hn, _ in infos}) == 1 and [ln for _, _, ln in infos] == [0, 1, 2, 3]:
        aid = (infos[0][0], infos[0][1])
        if acc_id[0] is None:
          acc_id[0] = aid
        elif acc_id[0] != aid:
          return None
        v = mk("acc")
        memo[key] = v
        return v
      return None

    # 3) Image read vec4: normal (rname.x, rname.y, rname.z, rname.w)
    #    OR transposed gather (r0.k, r1.k, r2.k, r3.k) across 4 reads at the same lane k (e.g. FastViT fc2 residual!)
    if all(isinstance(r, ast.Attribute) and isinstance(r.value, ast.Name) for r in (r0, r1, r2, r3)):
      names = [r.value.id for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
      attrs = [r.attr for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
      if len(set(names)) == 1 and attrs == ["x", "y", "z", "w"]:
        v = mk("rd", names[0])
        memo[key] = v
        return v
      if len(set(attrs)) == 1 and attrs[0] in ("x", "y", "z", "w"):
        v = mk("rd_gather", tuple(names), {"x": 0, "y": 1, "z": 2, "w": 3}[attrs[0]])
        memo[key] = v
        return v
      return None

    # 4) Unary minus
    if all(isinstance(r, ast.UnaryOp) and isinstance(r.op, ast.USub) for r in (r0, r1, r2, r3)):
      ch = walk(r0.operand, r1.operand, r2.operand, r3.operand)  # type: ignore[union-attr]
      if ch is None:
        return None
      v = mk("neg", ch)
      memo[key] = v
      return v

    # 5) Calls: exp2 / _tern
    if all(isinstance(r, ast.Call) and isinstance(r.func, ast.Name) for r in (r0, r1, r2, r3)):
      fns = [r.func.id for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
      if len(set(fns)) != 1:
        return None
      fn = fns[0]
      if fn == "exp2" and all(len(r.args) == 1 for r in (r0, r1, r2, r3)):  # type: ignore[union-attr]
        ch = walk(r0.args[0], r1.args[0], r2.args[0], r3.args[0])  # type: ignore[union-attr]
        if ch is None:
          return None
        v = mk("exp2", ch)
        memo[key] = v
        return v
      if fn == "_tern" and all(len(r.args) == 3 for r in (r0, r1, r2, r3)):  # type: ignore[union-attr]
        cs = [r.args[0] for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
        if not all(isinstance(c, ast.Compare) and len(c.ops) == 1 and len(c.comparators) == 1 for c in cs):
          return None
        ops = [type(c.ops[0]) for c in cs]  # type: ignore[union-attr]
        if len(set(ops)) != 1 or ops[0] not in (ast.Lt, ast.Gt):
          return None
        cl = walk(*(c.left for c in cs))  # type: ignore[union-attr]
        cr = walk(*(c.comparators[0] for c in cs))  # type: ignore[union-attr]
        tv = walk(*(r.args[1] for r in (r0, r1, r2, r3)))  # type: ignore[union-attr]
        fv = walk(*(r.args[2] for r in (r0, r1, r2, r3)))  # type: ignore[union-attr]
        if cl is None or cr is None or tv is None or fv is None:
          return None
        v = mk("tern", "lt" if ops[0] is ast.Lt else "gt", cl, cr, tv, fv)
        memo[key] = v
        return v
      return None

    # 6) Binary ops
    if all(isinstance(r, ast.BinOp) for r in (r0, r1, r2, r3)):
      ops = [type(r.op) for r in (r0, r1, r2, r3)]  # type: ignore[union-attr]
      if len(set(ops)) != 1:
        return None
      op_t = ops[0]
      if op_t not in (ast.Add, ast.Sub, ast.Mult, ast.Div):
        return None
      lv = walk(*(r.left for r in (r0, r1, r2, r3)))  # type: ignore[union-attr]
      rv = walk(*(r.right for r in (r0, r1, r2, r3)))  # type: ignore[union-attr]
      if lv is None or rv is None:
        return None
      if op_t is ast.Div and lv.op == "const" and lv.args[0] == 1.0:
        v = mk("rcp", rv)
      else:
        op_s = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div"}[op_t]
        v = mk("bin", op_s, lv, rv)
      memo[key] = v
      return v

    return None

  root = walk(*lanes)
  if root is None or acc_id[0] is None:
    return None
  return root, acc_id[0]


def _collect_vnode_reads(root: _VNode) -> tuple[set[str], list[tuple[tuple[str, ...], int]]]:
  """Return `(normal_read_names, list_of_(names_tuple, lane_idx)_gathers)` used in a vec4 DAG."""
  normal: set[str] = set()
  gathers: list[tuple[tuple[str, ...], int]] = []
  seen: set[int] = set()
  seen_g: set[tuple[tuple[str, ...], int]] = set()

  def dfs(n: _VNode) -> None:
    if n.uid in seen:
      return
    seen.add(n.uid)
    if n.op == "rd":
      normal.add(n.args[0])
    elif n.op == "rd_gather":
      gk = (n.args[0], n.args[1])
      if gk not in seen_g:
        seen_g.add(gk)
        gathers.append(gk)
    elif n.op in ("neg", "exp2", "rcp"):
      dfs(n.args[0])
    elif n.op == "bin":
      dfs(n.args[1])
      dfs(n.args[2])
    elif n.op == "tern":
      for ch in n.args[1:]:
        dfs(ch)

  dfs(root)
  return normal, gathers


def _emit_vec4_dag(
  asm: _A6xxAsm,
  root: _VNode,
  out_r: int,
  acc_r: int,
  rd_vregs: dict[Any, int],
  free_vregs: list[int],
  preserve_vregs: set[int],
) -> bool:
  """Compile a symmetric vec4 DAG into `R(out_r, 0)` using `(rpt3)` vector ALU + fused FMA + pipelined scalar consts.

  Uses scalar scratch regs `R(0, 2)` and `R(1, 3)` (alternating S0/S1 with 1-step lookahead -> zero nop(3) stalls!).
  Returns True on success, False if register pressure exceeds available vec4 regs (caller falls back cleanly).
  """
  S0, S1 = R(0, 2), R(1, 3)

  def _children(n: _VNode) -> list[_VNode]:
    if n.op in ("const", "acc", "rd", "rd_gather"):
      return []
    if n.op in ("neg", "exp2", "rcp"):
      return [n.args[0]]
    if n.op == "bin":
      return [n.args[1], n.args[2]]
    if n.op == "tern":
      return [n.args[1], n.args[2], n.args[3], n.args[4]]
    return []

  # Count node uses so single-use `mul` children of `add`/`sub` can fuse cleanly into `mad_f32_vec4`!
  use_cnt: dict[int, int] = {}
  visited_u: set[int] = set()

  def count_uses(n: _VNode) -> None:
    for ch in _children(n):
      if ch.op != "const":
        use_cnt[ch.uid] = use_cnt.get(ch.uid, 0) + 1
    if n.uid in visited_u:
      return
    visited_u.add(n.uid)
    for ch in _children(n):
      if ch.op != "const":
        count_uses(ch)

  count_uses(root)

  # Identify fusable FMA nodes: `add(mul(a, b), c)` or `add(c, mul(a, b))` when `mul` has use_cnt == 1
  fma_map: dict[int, tuple[_VNode, _VNode, _VNode]] = {}  # add_uid -> (a, b, c)
  fused_muls: set[int] = set()

  def find_fmas(n: _VNode, seen_f: set[int]) -> None:
    if n.uid in seen_f:
      return
    seen_f.add(n.uid)
    if n.op == "bin" and n.args[0] == "add":
      lv, rv = n.args[1], n.args[2]
      for m, c in ((lv, rv), (rv, lv)):
        if m.op == "bin" and m.args[0] == "mul" and use_cnt.get(m.uid, 0) == 1:
          ma, mb = m.args[1], m.args[2]
          # mad_f32_vec4 needs at most 1 scalar const per operand slot (ok if >=1 operand is vec)
          if not (ma.op == "const" and mb.op == "const"):
            # Order so any const in (ma, mb) goes to s0 (ma) or s1 (mb); avoid 2 scalar regs if c is also const
            n_consts = int(ma.op == "const") + int(mb.op == "const") + int(c.op == "const")
            if n_consts <= 2:
              fma_map[n.uid] = (ma, mb, c)
              fused_muls.add(m.uid)
              break
    for ch in _children(n):
      if ch.op != "const":
        find_fmas(ch, seen_f)

  find_fmas(root, set())

  def _eff_children(n: _VNode) -> list[_VNode]:
    if n.uid in fma_map:
      return [x for x in fma_map[n.uid] if x.op != "const"]
    return [x for x in _children(n) if x.op != "const"]

  # Topologically order non-const, non-fused nodes
  order: list[_VNode] = []
  seen: set[int] = set()

  def dfs(n: _VNode) -> None:
    if n.uid in seen or n.op == "const":
      return
    seen.add(n.uid)
    for ch in _eff_children(n):
      dfs(ch)
    order.append(n)

  dfs(root)

  # Group independent SFU nodes (e.g. `rcp` and `exp2` in erf-GELU) adjacent in `order` when possible
  # so both share ONE single `nop(0, ss=True)` barrier!
  sfu_idxs = [i for i, n in enumerate(order) if n.op in ("rcp", "exp2")]
  if len(sfu_idxs) == 2:
    i0, i1 = sfu_idxs
    n0, n1 = order[i0], order[i1]
    # Check if n1 does not depend on anything between i0 and i1 (only needs nodes < i0)
    def _deps(n: _VNode, out_s: set[int]) -> None:
      for ch in _eff_children(n):
        if ch.uid not in out_s:
          out_s.add(ch.uid)
          _deps(ch, out_s)
    d1: set[int] = set()
    _deps(n1, d1)
    if n0.uid not in d1:
      # Move n1's intermediate prerequisites before i0 if they don't depend on n0!
      movers = [order[j] for j in range(i0 + 1, i1 + 1) if order[j].uid in d1 or j == i1]
      if all(n0.uid not in (lambda m: (s := set(), _deps(m, s), s)[2])(mv) for mv in movers):
        mover_uids = {mv.uid for mv in movers}
        new_order = list(order[:i0]) + [mv for mv in movers if mv.uid != n1.uid] + [n0, n1]
        new_order.extend(n for n in order[i0 + 1 :] if n.uid not in mover_uids)
        order = new_order

  # Compute exact last step index where each node's value is consumed
  last_use: dict[int, int] = {}
  for step, n in enumerate(order):
    for ch in _eff_children(n):
      last_use[ch.uid] = step
  last_use[root.uid] = len(order)

  # Assign vec4 registers dynamically with dead-reg recycling!
  val_reg: dict[int, int] = {}
  avail: list[int] = list(free_vregs)
  in_use: dict[int, int] = {}

  for n in order:
    if n.op == "acc":
      val_reg[n.uid] = acc_r
      in_use[acc_r] = n.uid
    elif n.op == "rd":
      vr = rd_vregs[n.args[0]]
      val_reg[n.uid] = vr
      in_use[vr] = n.uid
    elif n.op == "rd_gather":
      vr = rd_vregs[(n.args[0], n.args[1])]
      val_reg[n.uid] = vr
      in_use[vr] = n.uid

  buf = _A6xxAsm()
  cyc = [0]
  # Track exact write cycle & producer category per vec4 reg (`v_wcyc`/`v_wcat`) and scalar const reg (`s_wcyc`):
  # Adreno 630 RAW latencies (Mesa ir3): cat2->cat2 = 3 cyc; cross-cat (cat1/cat2<->cat3, *->cat4 SFU) = 6 cyc!
  v_wcyc: dict[int, int] = {}
  v_wcat: dict[int, str] = {}
  s_val: dict[int, float | None] = {S0: None, S1: None}
  s_wcyc: dict[int, int] = {S0: -100, S1: -100}

  def _emit_alu(insn: int, dst_v: int, cat: str, dur: int = 4) -> None:
    v_wcyc[dst_v] = cyc[0]
    v_wcat[dst_v] = cat
    buf.emit(insn)
    cyc[0] += dur

  def _pad_to(min_cyc: int) -> None:
    need = min_cyc - cyc[0]
    if need > 0:
      buf.emit(nop(need - 1))
      cyc[0] += need

  def _load_const(val: float, avoid: int | None = None) -> int:
    # Already resident in S0 or S1?
    for sr in (S0, S1):
      if sr != avoid and s_val[sr] == val:
        return sr
    # Pick register that is NOT `avoid` and oldest written
    cands = [sr for sr in (S0, S1) if sr != avoid]
    sr = min(cands, key=lambda r: s_wcyc[r])
    buf.emit(mov_imm_f32(sr, val))
    s_val[sr] = val
    s_wcyc[sr] = cyc[0]
    cyc[0] += 1
    return sr

  def _ensure_ready(use_cat: str, vregs: list[int], sregs: list[int]) -> None:
    need = 0
    for vr in vregs:
      wcat = v_wcat.get(vr, "ready")
      if wcat not in ("ready", "sfu"):
        # Adreno 630 (Mesa ir3): cat2->cat2 needs 3 intervening cycles (t+4 -> 0 nops after rpt3);
        # cross-cat (cat1/2<->cat3, cat3->cat3, *->cat4 SFU) needs 6 intervening cycles (t+7 -> nop(2) after rpt3).
        lat = 4 if (wcat == "cat2" and use_cat == "cat2") else 7
        need = max(need, v_wcyc[vr] + lat)
    for sr in sregs:
      # mov_imm_f32 is cat1; on Adreno 630 cat1 -> cat2/cat3/cat4 ALL need 6 intervening cycles (t+7)!
      need = max(need, s_wcyc[sr] + 7)
    _pad_to(need)

  def _peek_next_const(step: int) -> float | None:
    if step + 1 >= len(order):
      return None
    nn = order[step + 1]
    if nn.uid in fma_map:
      for x in fma_map[nn.uid]:
        if x.op == "const":
          return x.args[0]
      return None
    if nn.op == "neg":
      return -1.0
    if nn.op == "bin":
      op_s, lv, rv = nn.args
      if op_s in ("add", "mul"):
        if lv.op == "const":
          return lv.args[0]
        if rv.op == "const":
          return rv.args[0]
      elif op_s == "sub":
        if rv.op == "const":
          return -rv.args[0]
        return -1.0
      elif op_s == "div" and rv.op == "const":
        return 1.0 / rv.args[0]
    elif nn.op == "tern":
      _, cl, cr, _tv, _fv = nn.args
      if cl.op == "const":
        return cl.args[0]
      if cr.op == "const":
        return cr.args[0]
    return None

  def _preload_next(step: int, busy: set[int]) -> None:
    nv = _peek_next_const(step)
    if nv is None or nv in (s_val[S0], s_val[S1]):
      return
    for sr in (S0, S1):
      if sr not in busy:
        buf.emit(mov_imm_f32(sr, nv))
        s_val[sr] = nv
        s_wcyc[sr] = cyc[0]
        cyc[0] += 1
        return

  def _recycle_dead(step: int) -> None:
    for uid, lu in list(last_use.items()):
      if lu < step and uid in val_reg:
        vr = val_reg[uid]
        if in_use.get(vr) == uid and vr not in preserve_vregs:
          del in_use[vr]
          if vr not in avail:
            avail.append(vr)

  def _alloc(step: int, is_root: bool, prefer_dead_of: list[_VNode]) -> int | None:
    if is_root:
      if out_r in avail:
        avail.remove(out_r)
      return out_r
    for ch in prefer_dead_of:
      if ch.op != "const" and last_use.get(ch.uid, -1) <= step and ch.uid in val_reg:
        vr = val_reg[ch.uid]
        if vr not in preserve_vregs and vr != out_r:
          return vr
    _recycle_dead(step)
    for vr in avail:
      if vr != out_r:
        avail.remove(vr)
        return vr
    if avail:
      return avail.pop(0)
    return None

  def _const_to_vec(dst_v: int, val: float) -> None:
    sr = _load_const(val)
    _ensure_ready("cat1", [], [sr])
    _emit_alu(mov_f32_vec4(R(dst_v, 0), sr, broadcast=True), dst_v, "cat1")

  step = 0
  while step < len(order):
    n = order[step]
    is_root = n.uid == root.uid
    if n.op in ("acc", "rd", "rd_gather"):
      if is_root:
        src_v = val_reg[n.uid]
        if src_v != out_r:
          _ensure_ready("cat1", [src_v], [])
          _emit_alu(mov_f32_vec4(R(out_r, 0), R(src_v, 0), broadcast=False), out_r, "cat1")
      step += 1
      continue

    if n.uid in fma_map:
      ma, mb, mc = fma_map[n.uid]
      dst_v = _alloc(step, is_root, [ma, mb, mc])
      if dst_v is None:
        return False
      busy_s: set[int] = set()
      used_s: list[int] = []
      src_vs: list[int] = []
      def _op_arg(
        x: _VNode, _busy: set[int] = busy_s, _used: list[int] = used_s, _svs: list[int] = src_vs
      ) -> tuple[int, bool]:
        if x.op == "const":
          avoid = next(iter(_busy)) if len(_busy) == 1 else None
          sr = _load_const(x.args[0], avoid=avoid)
          _busy.add(sr)
          _used.append(sr)
          return sr, False
        vr = val_reg[x.uid]
        _svs.append(vr)
        return R(vr, 0), True
      a_r, a_v = _op_arg(ma)
      b_r, b_v = _op_arg(mb)
      c_r, c_v = _op_arg(mc)
      _preload_next(step, busy_s)
      _ensure_ready("cat3", src_vs, used_s)
      _emit_alu(mad_f32_vec4(R(dst_v, 0), a_r, b_r, c_r, s0_vec=a_v, s1_vec=b_v, s2_vec=c_v), dst_v, "cat3")
      val_reg[n.uid] = dst_v
      in_use[dst_v] = n.uid

    elif n.op == "neg":
      ch = n.args[0]
      src_v = val_reg[ch.uid]
      dst_v = _alloc(step, is_root, [ch])
      if dst_v is None:
        return False
      sr = _load_const(-1.0)
      _preload_next(step, {sr})
      _ensure_ready("cat2", [src_v], [sr])
      _emit_alu(mul_f32_vec4(R(dst_v, 0), R(src_v, 0), sr, s1_vec=False), dst_v, "cat2")
      val_reg[n.uid] = dst_v
      in_use[dst_v] = n.uid

    elif n.op in ("exp2", "rcp"):
      # Check if next step is ALSO an independent SFU op so both share ONE single `nop(0, ss=True)`!
      ch0 = n.args[0]
      src0_v = val_reg[ch0.uid]
      dst0_v = _alloc(step, is_root, [ch0])
      if dst0_v is None:
        return False
      paired = False
      if step + 1 < len(order) and order[step + 1].op in ("exp2", "rcp"):
        n1 = order[step + 1]
        ch1 = n1.args[0]
        if ch1.uid != n.uid and ch1.uid in val_reg:
          src1_v = val_reg[ch1.uid]
          val_reg[n.uid] = dst0_v
          in_use[dst0_v] = n.uid
          dst1_v = _alloc(step + 1, n1.uid == root.uid, [ch1])
          if dst1_v is not None and dst1_v != dst0_v and dst1_v != src0_v:
            _preload_next(step + 1, set())
            _ensure_ready("cat4", [src0_v, src1_v], [])
            fn0 = exp2_f32 if n.op == "exp2" else rcp_f32
            fn1 = exp2_f32 if n1.op == "exp2" else rcp_f32
            for lane in range(4):
              buf.emit(fn0(R(dst0_v, lane), R(src0_v, lane)))
            for lane in range(4):
              buf.emit(fn1(R(dst1_v, lane), R(src1_v, lane)))
            buf.emit(nop(0, ss=True))
            cyc[0] += 9
            v_wcat[dst0_v] = "sfu"
            v_wcat[dst1_v] = "sfu"
            val_reg[n1.uid] = dst1_v
            in_use[dst1_v] = n1.uid
            _recycle_dead(step + 2)
            step += 2
            paired = True
      if paired:
        continue
      _preload_next(step, set())
      _ensure_ready("cat4", [src0_v], [])
      fn0 = exp2_f32 if n.op == "exp2" else rcp_f32
      for lane in range(4):
        buf.emit(fn0(R(dst0_v, lane), R(src0_v, lane)))
      buf.emit(nop(0, ss=True))
      cyc[0] += 5
      v_wcat[dst0_v] = "sfu"
      val_reg[n.uid] = dst0_v
      in_use[dst0_v] = n.uid

    elif n.op == "bin":
      op_s, lv, rv = n.args
      dst_v = _alloc(step, is_root, [lv, rv])
      if dst_v is None:
        return False
      if op_s in ("add", "mul"):
        if lv.op == "const" and rv.op != "const":
          lv, rv = rv, lv
        if rv.op == "const":
          src_v = val_reg[lv.uid]
          sr = _load_const(rv.args[0])
          _preload_next(step, {sr})
          _ensure_ready("cat2", [src_v], [sr])
          op_fn = add_f32_vec4 if op_s == "add" else mul_f32_vec4
          _emit_alu(op_fn(R(dst_v, 0), R(src_v, 0), sr, s1_vec=False), dst_v, "cat2")
        else:
          lv_v, rv_v = val_reg[lv.uid], val_reg[rv.uid]
          _preload_next(step, set())
          _ensure_ready("cat2", [lv_v, rv_v], [])
          op_fn = add_f32_vec4 if op_s == "add" else mul_f32_vec4
          _emit_alu(op_fn(R(dst_v, 0), R(lv_v, 0), R(rv_v, 0), s1_vec=True), dst_v, "cat2")
      elif op_s == "sub":
        if rv.op == "const":
          src_v = val_reg[lv.uid]
          sr = _load_const(-rv.args[0])
          _preload_next(step, {sr})
          _ensure_ready("cat2", [src_v], [sr])
          _emit_alu(add_f32_vec4(R(dst_v, 0), R(src_v, 0), sr, s1_vec=False), dst_v, "cat2")
        elif lv.op == "const":
          src_v = val_reg[rv.uid]
          sr0 = _load_const(-1.0)
          sr1 = _load_const(lv.args[0], avoid=sr0)
          _ensure_ready("cat3", [src_v], [sr0, sr1])
          _emit_alu(mad_f32_vec4(R(dst_v, 0), sr0, R(src_v, 0), sr1, s0_vec=False, s1_vec=True, s2_vec=False), dst_v, "cat3")
        else:
          lv_v, rv_v = val_reg[lv.uid], val_reg[rv.uid]
          sr = _load_const(-1.0)
          _preload_next(step, {sr})
          _ensure_ready("cat3", [lv_v, rv_v], [sr])
          _emit_alu(
            mad_f32_vec4(R(dst_v, 0), sr, R(rv_v, 0), R(lv_v, 0), s0_vec=False, s1_vec=True, s2_vec=True), dst_v, "cat3"
          )
      elif op_s == "div":
        if rv.op == "const":
          src_v = val_reg[lv.uid]
          sr = _load_const(1.0 / rv.args[0])
          _preload_next(step, {sr})
          _ensure_ready("cat2", [src_v], [sr])
          _emit_alu(mul_f32_vec4(R(dst_v, 0), R(src_v, 0), sr, s1_vec=False), dst_v, "cat2")
        else:
          lv_v = val_reg[lv.uid] if lv.op != "const" else -1
          rv_v = val_reg[rv.uid]
          if dst_v == lv_v:
            return False
          _ensure_ready("cat4", [rv_v], [])
          for lane in range(4):
            buf.emit(rcp_f32(R(dst_v, lane), R(rv_v, lane)))
          buf.emit(nop(0, ss=True))
          cyc[0] += 5
          v_wcat[dst_v] = "sfu"
          if lv.op == "const":
            sr = _load_const(lv.args[0])
            _ensure_ready("cat2", [dst_v], [sr])
            _emit_alu(mul_f32_vec4(R(dst_v, 0), R(dst_v, 0), sr, s1_vec=False), dst_v, "cat2")
          else:
            _ensure_ready("cat2", [lv_v, dst_v], [])
            _emit_alu(mul_f32_vec4(R(dst_v, 0), R(lv_v, 0), R(dst_v, 0), s1_vec=True), dst_v, "cat2")
      val_reg[n.uid] = dst_v
      in_use[dst_v] = n.uid

    elif n.op == "tern":
      cmp_op, cl, cr, tv, fv = n.args
      dst_v = _alloc(step, is_root, [cl, cr, tv, fv])
      if dst_v is None:
        return False
      if (tv.op != "const" and val_reg[tv.uid] == dst_v) or (fv.op != "const" and val_reg[fv.uid] == dst_v):
        return False
      cmp_fn = cmps_f_lt_vec4 if cmp_op == "lt" else cmps_f_gt_vec4
      if cl.op == "const":
        cmp_fn = cmps_f_gt_vec4 if cmp_op == "lt" else cmps_f_lt_vec4
        cl, cr = cr, cl
      if cr.op == "const":
        sr_c = _load_const(cr.args[0])
        if tv.op == "const":
          _load_const(tv.args[0], avoid=sr_c)
        _ensure_ready("cat2", [val_reg[cl.uid]], [sr_c])
        _emit_alu(cmp_fn(R(dst_v, 0), R(val_reg[cl.uid], 0), sr_c, s1_vec=False), dst_v, "cat2")
      else:
        if tv.op == "const":
          _load_const(tv.args[0])
        _ensure_ready("cat2", [val_reg[cl.uid], val_reg[cr.uid]], [])
        _emit_alu(cmp_fn(R(dst_v, 0), R(val_reg[cl.uid], 0), R(val_reg[cr.uid], 0), s1_vec=True), dst_v, "cat2")
      if tv.op == "const" and fv.op == "const":
        sr0 = _load_const(tv.args[0])
        sr1 = _load_const(fv.args[0], avoid=sr0)
        _ensure_ready("cat3", [dst_v], [sr0, sr1])
        _emit_alu(sel_b32_vec4(R(dst_v, 0), sr0, R(dst_v, 0), sr1, s0_vec=False, s1_vec=True, s2_vec=False), dst_v, "cat3")
      elif tv.op == "const":
        sr0 = _load_const(tv.args[0])
        _preload_next(step, {sr0})
        _ensure_ready("cat3", [dst_v, val_reg[fv.uid]], [sr0])
        _emit_alu(sel_b32_vec4(R(dst_v, 0), sr0, R(dst_v, 0), R(val_reg[fv.uid], 0), s0_vec=False, s1_vec=True, s2_vec=True), dst_v, "cat3")
      elif fv.op == "const":
        sr0 = _load_const(fv.args[0])
        _preload_next(step, {sr0})
        _ensure_ready("cat3", [dst_v, val_reg[tv.uid]], [sr0])
        _emit_alu(sel_b32_vec4(R(dst_v, 0), R(val_reg[tv.uid], 0), R(dst_v, 0), sr0, s0_vec=True, s1_vec=True, s2_vec=False), dst_v, "cat3")
      else:
        _preload_next(step, set())
        _ensure_ready("cat3", [dst_v, val_reg[tv.uid], val_reg[fv.uid]], [])
        _emit_alu(
          sel_b32_vec4(
            R(dst_v, 0), R(val_reg[tv.uid], 0), R(dst_v, 0), R(val_reg[fv.uid], 0), s0_vec=True, s1_vec=True, s2_vec=True
          ),
          dst_v,
          "cat3",
        )
      val_reg[n.uid] = dst_v
      in_use[dst_v] = n.uid

    _recycle_dead(step + 1)
    step += 1

  if val_reg.get(root.uid) != out_r and root.op != "const":
    _ensure_ready("cat1", [val_reg[root.uid]], [])
    _emit_alu(mov_f32_vec4(R(out_r, 0), R(val_reg[root.uid], 0), broadcast=False), out_r, "cat1")
  elif root.op == "const":
    _const_to_vec(out_r, root.args[0])
  asm.code.extend(buf.code)
  return True


def _emit_hr_gather_dag(
  asm: _A6xxAsm,
  root: _VNode,
  acc_r: int,
  tmp_r: int,
  hr_rds: dict[str, int],
  gather_hrs: dict[tuple[tuple[str, ...], int], tuple[int, int, int, int]],
) -> bool:
  """Evaluate a linear/affine epilogue DAG (acc + bias, * scale, + gather_res) using ONLY `acc_r` and `tmp_r`!
  Reads `hr` (packed fp16) normal/gather operands on-the-fly via `cov_f16f32` into `tmp_r`."""
  def _is_leaf(n: _VNode) -> bool:
    return n.op in ("const", "rd", "rd_gather")

  def _load_leaf_into_tmp(n: _VNode, buf: _A6xxAsm) -> bool:
    if n.op == "rd" and n.args[0] in hr_rds:
      buf.emit(cov_f16f32(R(tmp_r, 0), R(hr_rds[n.args[0]], 0), rpt=3), nop(3))
      return True
    if n.op == "rd_gather":
      gk = (n.args[0], n.args[1])
      if gk not in gather_hrs:
        return False
      h0, h1, h2, h3 = gather_hrs[gk]
      ln = gk[1]
      buf.emit(
        cov_f16f32(R(tmp_r, 0), R(h0, ln), rpt=0),
        cov_f16f32(R(tmp_r, 1), R(h1, ln), rpt=0),
        cov_f16f32(R(tmp_r, 2), R(h2, ln), rpt=0),
        cov_f16f32(R(tmp_r, 3), R(h3, ln), rpt=0),
        nop(3),
      )
      return True
    return False

  buf = _A6xxAsm()

  def walk(n: _VNode) -> bool:
    if n.op == "acc":
      return True
    if n.op == "bin" and n.args[0] in ("add", "mul", "sub"):
      op_s, lv, rv = n.args
      # One child must be the acc-subtree, the other a leaf (rd, rd_gather, or const)
      if _is_leaf(rv) and not _is_leaf(lv):
        if not walk(lv):
          return False
        if rv.op == "const":
          val = -rv.args[0] if op_s == "sub" else rv.args[0]
          buf.emit(mov_imm_f32(R(0, 2), val), nop(5))
          fn = mul_f32_vec4 if op_s == "mul" else add_f32_vec4
          buf.emit(fn(R(acc_r, 0), R(acc_r, 0), R(0, 2), s1_vec=False))
          return True
        if not _load_leaf_into_tmp(rv, buf):
          return False
        if op_s == "sub":
          buf.emit(mov_imm_f32(R(0, 2), -1.0), nop(5))
          buf.emit(mad_f32_vec4(R(acc_r, 0), R(0, 2), R(tmp_r, 0), R(acc_r, 0), s0_vec=False, s1_vec=True, s2_vec=True))
        else:
          fn = mul_f32_vec4 if op_s == "mul" else add_f32_vec4
          buf.emit(fn(R(acc_r, 0), R(acc_r, 0), R(tmp_r, 0), s1_vec=True))
        return True
      if op_s in ("add", "mul") and _is_leaf(lv) and not _is_leaf(rv):
        if not walk(rv):
          return False
        if lv.op == "const":
          buf.emit(mov_imm_f32(R(0, 2), lv.args[0]), nop(5))
          fn = mul_f32_vec4 if op_s == "mul" else add_f32_vec4
          buf.emit(fn(R(acc_r, 0), R(acc_r, 0), R(0, 2), s1_vec=False))
          return True
        if not _load_leaf_into_tmp(lv, buf):
          return False
        fn = mul_f32_vec4 if op_s == "mul" else add_f32_vec4
        buf.emit(fn(R(acc_r, 0), R(acc_r, 0), R(tmp_r, 0), s1_vec=True))
        return True
    return False

  if not walk(root):
    return False
  asm.code.extend(buf.code)
  return True


def _assemble_gemm(spec: _GemmSpec) -> tuple[list[int], int, int, int]:
  """Assemble A6xx machine code for `spec`. Returns `(insns, fregs, hregs, shmem_bytes)`."""
  asm = _A6xxAsm()
  u_m, u_n = spec.u_m, spec.u_n
  is_8x8 = u_m == 8 and u_n == 8
  is_3x8 = u_m == 3 and u_n == 8
  is_4x4 = u_m == 4 and u_n == 4
  is_1x4 = u_m == 1 and u_n == 4
  is_1x8 = u_m == 1 and u_n == 8
  is_gemv = is_1x4 or is_1x8

  # Register footprints under MERGEDREGS:
  #   8x8: fregs=16, hregs=32 (eff=16 -> 3 waves/SP!)
  #        r0..r1 loop state, hr4..hr19 (r2..r9) = 16 accs, hr20..hr27 (r10..r13) = 8 B, hr28..hr31 (r14..r15) = 4 A
  #   4x8: fregs=12, hregs=24 (eff=12 -> 4 waves/SP!!)
  #        r0..r1 loop state, hr4..hr11 (r2..r5) = 8 accs,  hr12..hr19 (r6..r9)   = 8 B, hr20..hr23 (r10..r11) = 4 A
  #   4x4: fregs=10, hregs=20 (eff=10 -> 4 waves/SP, 8 isams/iter, 6 epilogue vec4 regs!)
  #        r0..r1 loop state, hr4..hr7  (r2..r3) = 4 accs,  hr8..hr11  (r4..r5)   = 4 B, hr12..hr15 (r6..r7)   = 4 A
  #   1x8: fregs=10, hregs=20 (eff=10 -> 4 waves/SP, B=1 GEMV, 9 isams/iter, r3..r8 = 6 epilogue vec4 regs!)
  #        r0..r1 loop state, hr4..hr5  (r2)     = 2 accs,  hr8..hr15  (r4..r7)   = 8 B, hr16       (r8.xy)    = 1 A
  #   1x4: fregs=10, hregs=20 (eff=10 -> 4 waves/SP, B=1 GEMV, 2x K-unroll 10 isams/iter, r3..r8 = 6 epilogue vec4 regs!)
  #        r0..r1 loop state, hr4       (r2.xy)  = 1 acc,   hr8..hr15  (r4..r7)   = 8 B, hr16..hr17 (r8)       = 2 A
  if is_8x8:
    fregs, hregs = 16, 32
    acc_lo_hr, acc_hi_hr = 4, 12  # hr4..hr11 (lo), hr12..hr19 (hi)
    b_lo_hr, b_hi_hr = 20, 24     # hr20..hr23 (r10..11), hr24..hr27 (r12..13)
    a_hr = 28                     # hr28..hr31 (r14..15)
    ep_base_r = 10                # r10..r15 free in epilogue (6 vec4 = 24 scalars!)
  elif is_4x4:
    fregs, hregs = 10, 20
    acc_lo_hr, acc_hi_hr = 4, 4   # hr4..hr7 (4 accs only!)
    b_lo_hr, b_hi_hr = 8, 8       # hr8..hr11 (r4..5)
    a_hr = 12                     # hr12..hr15 (r6..7)
    ep_base_r = 4                 # r4..r9 free in epilogue (6 vec4 = 24 scalars!)
  elif is_1x4:
    fregs, hregs = 10, 20
    acc_lo_hr, acc_hi_hr = 4, 4   # hr4 (1 acc; in dot_mode hr4..hr7 -> h-reduced to hr4!)
    b_lo_hr, b_hi_hr = 8, 12      # hr8..hr11 (r4..5) + hr12..hr15 (r6..7) for 2x K-unroll!
    a_hr = 16                     # hr16..hr17 (r8)
    ep_base_r = 4 if spec.dot_mode else 3  # r4..r9 (dot) or r3..r8 (outer) = 6 vec4 regs!
  elif is_1x8:
    if spec.dot_mode:
      fregs, hregs = 12, 24
      acc_lo_hr, acc_hi_hr = 4, 5  # hr4..hr11 during K loop -> h-reduced to hr4 (lo), hr5 (hi)!
      b_lo_hr, b_hi_hr = 12, 16    # hr12..hr15 (r6..7), hr16..hr19 (r8..9)
      a_hr = 20                    # hr20 (r10.xy)
      ep_base_r = 6                # r6..r11 = 6 vec4 regs!
    else:
      fregs, hregs = 10, 20
      acc_lo_hr, acc_hi_hr = 4, 5  # hr4 (lo), hr5 (hi)
      b_lo_hr, b_hi_hr = 8, 12     # hr8..hr11 (r4..5), hr12..hr15 (r6..7)
      a_hr = 16                    # hr16 (r8.xy)
      ep_base_r = 3                # r3..r8 = 6 vec4 regs!
  elif is_3x8:
    fregs, hregs = 12, 24
    acc_lo_hr, acc_hi_hr = 4, 7   # hr4..hr6 (lo), hr7..hr9 (hi)
    b_lo_hr, b_hi_hr = 12, 16     # hr12..hr15 (r6..r7), hr16..hr19 (r8..r9)
    a_hr = 20                     # hr20..hr22 (r10.xy, r10.zw, r11.xy)
    ep_base_r = 6                 # r6..r11 free in epilogue (6 vec4 = 24 scalars!)
  else:
    fregs, hregs = 12, 24
    acc_lo_hr, acc_hi_hr = 4, 8   # hr4..hr7 (lo), hr8..hr11 (hi)
    b_lo_hr, b_hi_hr = 12, 16     # hr12..hr15 (r6..7), hr16..hr19 (r8..9)
    a_hr = 20                     # hr20..hr23 (r10..11)
    ep_base_r = 6                 # r6..r11 free in epilogue (6 vec4 = 24 scalars!)

  # ---- PROLOGUE: read hardware IDs into r2..r3 (before zeroing accs hr4..!) ----
  # lidx0=r0.x, lidx1=r0.y, lidx2=r0.z; gidx0=r51.w+c7.x, gidx1=r52.x+c7.y, gidx2=r52.y+c7.z
  # Save lidx0..2 into r2.x, r2.y, r2.z; compute gidx0..2 into r3.x, r3.y, r3.z.
  asm.emit(
    mov_f32(R(2, 0), R(0, 0), sy=True) if "lidx0" in spec.dims else mov_imm_s32(R(2, 0), 0, sy=True),
    mov_f32(R(2, 1), R(0, 1)) if "lidx1" in spec.dims else mov_imm_s32(R(2, 1), 0),
    mov_f32(R(2, 2), R(0, 2)) if "lidx2" in spec.dims else mov_imm_s32(R(2, 2), 0),
    mov_f32(R(3, 0), 0xCF) if "gidx0" in spec.dims else mov_imm_s32(R(3, 0), 0),
    mov_f32(R(3, 1), 0xD0) if "gidx1" in spec.dims else mov_imm_s32(R(3, 1), 0),
    mov_f32(R(3, 2), 0xD1) if "gidx2" in spec.dims else mov_imm_s32(R(3, 2), 0),
    nop(5),
  )
  if "gidx0" in spec.dims:
    asm.emit(add_s_const(R(3, 0), R(3, 0), 0x1C))
  if "gidx1" in spec.dims:
    asm.emit(add_s_const(R(3, 1), R(3, 1), 0x1D))
  if "gidx2" in spec.dims:
    asm.emit(add_s_const(R(3, 2), R(3, 2), 0x1E))
  asm.emit(nop(5))
  id_regs = {
    "lidx0": R(2, 0),
    "lidx1": R(2, 1),
    "lidx2": R(2, 2),
    "gidx0": R(3, 0),
    "gidx1": R(3, 1),
    "gidx2": R(3, 2),
  }
  # Temps available in prologue: r4..(fregs-1) (all dead before acc zeroing!)
  p_temps = [R(r, c) for r in range(4, fregs) for c in range(4)]

  # Pack lidx bits into r0.z[17:10], k_rem=(k_iters-1) into r0.z[9:0], b_base_y[0] into r0.z[31:18]!
  lidx_layout: list[tuple[str, int, int]] = []  # (name, shift, mask)
  bit_pos = 10
  for lname in ("lidx0", "lidx1", "lidx2"):
    if lname in spec.dims and spec.dims[lname] > 1:
      nb = (spec.dims[lname] - 1).bit_length()
      lidx_layout.append((lname, bit_pos, (1 << nb) - 1))
      bit_pos += nb
  assert bit_pos <= 18

  # Check if we can use the zero-bubble Software-Pipelined (SWP) loop (1-loop 8x8 or 128-thread 4x8, K4 >= 32)!
  by_diff = _const_diff(spec.b_base_y[1], spec.b_base_y[0], spec.dims)
  assert by_diff is not None
  kdx = spec.b_kk_dx
  wg_sz = spec.dims.get("lidx0", 1) * spec.dims.get("lidx1", 1) * spec.dims.get("lidx2", 1)
  g_tot = spec.dims.get("gidx0", 1) * spec.dims.get("gidx1", 1) * spec.dims.get("gidx2", 1)
  a_unif_s: int | None = None
  if u_m >= 2:
    _d0 = spec.a_row_dx[1] - spec.a_row_dx[0]
    if spec.a_row_dx[0] == 0 and all(spec.a_row_dx[i] == i * _d0 for i in range(u_m)):
      a_unif_s = _d0

  swp_mode: str | None = None
  if (
    not is_gemv
    and len(spec.loops) == 1
    and spec.k_iters >= 16
    and (is_8x8 or (not is_4x4 and wg_sz in (60, 96, 104, 120, 128)))
    and not (wg_sz > 128 and g_tot <= 4)
    and spec.dims.get("lidx0", 1) != 32
  ):
    if all(-512 <= d <= 511 for d in spec.a_row_dx):
      swp_mode = "imm"
    elif by_diff == 0 and a_unif_s is not None:
      swp_mode = "lin_r1w"
    elif all(-512 <= d <= 511 for d in spec.a_row_dx[: min(4, u_m)]) and (
      not is_8x8 or all(-512 <= spec.a_row_dx[rr] - spec.a_row_dx[4] <= 511 for rr in range(4, 8))
    ):
      swp_mode = "hi_base"

  # 1x4 2x K-unroll eligibility (10 isam_f16 per (sy) for high DRAM bandwidth on B=1 GEMV!)
  unroll_1x4 = (
    is_1x4
    and len(spec.loops) == 1
    and spec.k_iters >= 2
    and spec.k_iters % 2 == 0
    and abs(spec.a_dk_x) <= 255
    and abs(spec.b_dk_x) <= 255
    and all(-512 <= d + spec.b_dk_x <= 511 for d in kdx)
  )

  # Evaluate loop state into r0.x (a_x), r0.y (b_x_lo), r0.w (b_x_hi), r1.y (a_y0), and r0.z (packed)!
  asm.eval_int(spec.a_base_x, R(0, 0), id_regs, p_temps)
  asm.eval_int(spec.b_base_x[0], R(0, 1), id_regs, p_temps)
  asm.eval_int(spec.b_base_x[1], R(0, 3), id_regs, p_temps)
  asm.eval_int(spec.a_base_y, R(1, 1), id_regs, p_temps)

  a_lin_stride: int | None = None
  loop_iters_packed = (spec.k_iters // 2) if unroll_1x4 else spec.k_iters
  if swp_mode is not None:
    # SWP: keep b_y0 in r1.z, and b_y1 (or uniform A row stride S when by_diff==0) in r1.w!
    asm.eval_int(spec.b_base_y[0], R(1, 2), id_regs, p_temps)
    asm.emit(nop(5))
    if swp_mode == "lin_r1w":
      assert a_unif_s is not None
      asm.emit(mov_imm_s32(R(1, 3), a_unif_s))
    else:
      asm.emit(mov_f32(R(1, 3), R(1, 2)) if by_diff == 0 else add_s_imm(R(1, 3), R(1, 2), by_diff))
    asm.emit(mov_imm_s32(R(0, 2), loop_iters_packed - 1), nop(5))
    for lname, sh, _ in lidx_layout:
      asm.emit(shl_b_imm(p_temps[0], id_regs[lname], sh), nop(4), or_b_reg(R(0, 2), R(0, 2), p_temps[0]), nop(4))
  else:
    asm.eval_int(spec.b_base_y[0], p_temps[0], id_regs, p_temps[1:])
    asm.emit(nop(5))
    dy01 = (spec.a_row_dy[1] - spec.a_row_dy[0]) if u_m >= 2 else 0
    asm.emit(mov_f32(R(1, 3), R(1, 1)) if dy01 == 0 else add_s_imm(R(1, 3), R(1, 1), dy01))  # r1.w = a_y1
    # Assemble packed r0.z = (loop_iters - 1) | sum(lidx << sh) | (b_y0 << 18)
    asm.emit(mov_imm_s32(R(0, 2), loop_iters_packed - 1), nop(5))
    asm.emit(shl_b_imm(p_temps[0], p_temps[0], 18), nop(4), or_b_reg(R(0, 2), R(0, 2), p_temps[0]), nop(4))
    for lname, sh, _ in lidx_layout:
      asm.emit(shl_b_imm(p_temps[1], id_regs[lname], sh), nop(4), or_b_reg(R(0, 2), R(0, 2), p_temps[1]), nop(4))

    # If multi-loop (2 or 3 nested conv loops), stash outer loop counters in r1.z and r1.w!
    # Otherwise, if A rows have a large uniform x-stride (e.g. Attn@V), stash S in r1.z and 2*S in r1.w!
    if len(spec.loops) >= 2:
      asm.emit(mov_imm_s32(R(1, 2), spec.loops[1][0]))
      if len(spec.loops) >= 3:
        asm.emit(mov_imm_s32(R(1, 3), spec.loops[2][0]))
    elif any(abs(d) > 511 for d in spec.a_row_dx) and a_unif_s is not None:
      a_lin_stride = a_unif_s
      asm.emit(mov_imm_s32(R(1, 2), a_unif_s), mov_imm_s32(R(1, 3), 2 * a_unif_s))

  # Zero all accumulators
  n_zero_acc = (u_n if spec.dot_mode else (2 if unroll_1x4 else (u_m * (u_n // 4))))
  asm.emit(mov_f16_imm0(R(acc_lo_hr, 0)), nop(4))
  for hi in range(acc_lo_hr, acc_lo_hr + n_zero_acc):
    asm.emit(mov_f16(R(hi, 0), R(acc_lo_hr, 0), rpt=3))
  asm.emit(nop(4))

  # ---- INNER LOOP ----
  # Helper for B x-coord + kk offset (add_s_imm works for any alignment at 1-cycle latency)
  def _b_x_op(dst: int, base: int, dx: int) -> int:
    return mov_f32(dst, base) if dx == 0 else add_s_imm(dst, base, dx)

  # Helper for A coord (x, y) into arbitrary destination vec4 regs (self-destructive isam, ZERO (ss) stalls!).
  # Tracks exact ALU cycle count per dst register so multi-step adds NEVER violate Adreno 630's 4-cycle RAW hazard.
  def _emit_a_coords_into(base_x_reg: int, base_x_off: int, targets: list[tuple[int, int]]) -> list[int]:
    """Compute (x, y) coords for `targets = [(rr, dst_pair_reg), ...]` where dst_pair_reg is R(r, 0) or R(r, 2).
    `base_x_reg` holds `a_x + base_x_off`; `R(1, 1)` holds constant `a_base_y`."""
    # Fast path for large uniform linear stride (r1.z = S, r1.w = 2*S, base_x_reg = a_x + base_x_off):
    if a_lin_stride is not None:
      S = a_lin_stride
      if all((spec.a_row_dx[rr] - base_x_off) in (0, S, 2 * S, 3 * S) for rr, _ in targets):
        out: list[int] = []
        r_s1: int | None = None
        for rr, dreg in targets:
          off = spec.a_row_dx[rr] - base_x_off
          if off == 0:
            out.append(mov_f32(dreg, base_x_reg))
          elif off == S:
            out.append(add_s_reg(dreg, base_x_reg, R(1, 2)))
            r_s1 = dreg
          elif off == 2 * S:
            out.append(add_s_reg(dreg, base_x_reg, R(1, 3)))
          elif off == 3 * S:
            # Emit y-coords first to naturally cover the 4-cycle latency from r_s1 = base + S!
            assert r_s1 is not None
        # Emit y coords (fills >= 2-4 cycles before computing any 3*S target!)
        for rr, dreg in targets:
          dy = spec.a_row_dy[rr]
          out.append(mov_f32(dreg + 1, R(1, 1)) if dy == 0 else add_s_imm(dreg + 1, R(1, 1), dy))
        for rr, dreg in targets:
          if spec.a_row_dx[rr] - base_x_off == 3 * S:
            assert r_s1 is not None
            out.append(nop(1))  # conservative pad so >= 5 cycles since r_s1 write
            out.append(add_s_reg(dreg, r_s1, R(1, 3)))
        return out

    def _steps(val: int) -> list[int]:
      if val == 0:
        return []
      st: list[int] = []
      rem = val
      while abs(rem) > 511:
        c = 511 if rem > 0 else -512
        st.append(c)
        rem -= c
      st.append(rem)
      return st

    step_lists = [_steps(spec.a_row_dx[rr] - base_x_off) for rr, _ in targets]
    max_s = max((len(s) for s in step_lists), default=1)
    out = []
    cyc = 0
    last_w: dict[int, int] = {}
    for si in range(max(1, max_s)):
      for (_, dreg), sl in zip(targets, step_lists, strict=True):
        if si == 0:
          out.append(mov_f32(dreg, base_x_reg) if not sl else add_s_imm(dreg, base_x_reg, sl[0]))
          last_w[dreg] = cyc
          cyc += 1
        elif si < len(sl):
          # Require 4 intervening cycles (cyc - last_w >= 5) before reading back `dreg`
          need = 5 - (cyc - last_w[dreg])
          if need > 0:
            out.append(nop(need - 1))
            cyc += need
          out.append(add_s_imm(dreg, dreg, sl[si]))
          last_w[dreg] = cyc
          cyc += 1
    # Emit y coords (from constant r1.y = a_base_y + a_row_dy[rr])
    for rr, dreg in targets:
      dy = spec.a_row_dy[rr]
      out.append(mov_f32(dreg + 1, R(1, 1)) if dy == 0 else add_s_imm(dreg + 1, R(1, 1), dy))
    return out

  def _emit_b_coords_into(b0_r: int, b1_r: int) -> list[int]:
    """Compute B0..B3 coords into b0_r..b0_r+1 and B4..B7 coords into b1_r..b1_r+1 (self-destructive isam!)."""
    out = [
      shr_b_imm(R(b0_r, 1), R(0, 2), 18),  # b_y0 (cat2 -> cat1 mov_f32 needs >=6 intervening cycles on a630)
      _b_x_op(R(b0_r, 0), R(0, 1), kdx[0]),
      _b_x_op(R(b0_r, 2), R(0, 1), kdx[1]),
      _b_x_op(R(b0_r + 1, 0), R(0, 1), kdx[2]),
      _b_x_op(R(b0_r + 1, 2), R(0, 1), kdx[3]),
      nop(1),
    ]
    if by_diff == 0:
      out.extend([
        mov_f32(R(b0_r, 3), R(b0_r, 1)), _b_x_op(R(b1_r, 0), R(0, 3), kdx[0]),
        mov_f32(R(b0_r + 1, 1), R(b0_r, 1)), _b_x_op(R(b1_r, 2), R(0, 3), kdx[1]),
        mov_f32(R(b0_r + 1, 3), R(b0_r, 1)), _b_x_op(R(b1_r + 1, 0), R(0, 3), kdx[2]),
        mov_f32(R(b1_r, 1), R(b0_r, 1)), _b_x_op(R(b1_r + 1, 2), R(0, 3), kdx[3]),
        mov_f32(R(b1_r, 3), R(b0_r, 1)),
        mov_f32(R(b1_r + 1, 1), R(b0_r, 1)),
        mov_f32(R(b1_r + 1, 3), R(b0_r, 1)),
      ])
    else:
      out.extend([
        add_s_imm(R(b1_r, 1), R(b0_r, 1), by_diff), _b_x_op(R(b1_r, 0), R(0, 3), kdx[0]),
        mov_f32(R(b0_r, 3), R(b0_r, 1)), _b_x_op(R(b1_r, 2), R(0, 3), kdx[1]),
        mov_f32(R(b0_r + 1, 1), R(b0_r, 1)), _b_x_op(R(b1_r + 1, 0), R(0, 3), kdx[2]),
        mov_f32(R(b0_r + 1, 3), R(b0_r, 1)), _b_x_op(R(b1_r + 1, 2), R(0, 3), kdx[3]),
        mov_f32(R(b1_r, 3), R(b1_r, 1)),
        mov_f32(R(b1_r + 1, 1), R(b1_r, 1)),
        mov_f32(R(b1_r + 1, 3), R(b1_r, 1)),
      ])
    return out

  if swp_mode is not None:
    # === SOFTWARE-PIPELINED 8x8 / 4x8 INNER LOOP (zero (ss), overlapped isam + MADs, 288 GF!) ===
    b0_r, b1_r, a_r = (10, 12, 14) if is_8x8 else (6, 8, 10)
    by1_reg = R(1, 2) if swp_mode == "lin_r1w" else R(1, 3)

    def _ay(dreg: int, rr: int) -> int:
      dy = spec.a_row_dy[rr]
      return mov_f32(dreg, R(1, 1)) if dy == 0 else add_s_imm(dreg, R(1, 1), dy)

    def _ac_imm(dreg: int, rr: int, base_reg: int = R(0, 0), base_off: int = 0) -> list[int]:
      dx = spec.a_row_dx[rr] - base_off
      return [mov_f32(dreg, base_reg) if dx == 0 else add_s_imm(dreg, base_reg, dx), _ay(dreg + 1, rr)]

    # Prologue prime for k = 0: B0..7 into b0_r..b1_r+1, A0..min(4,u_m)-1 into a_r..a_r+1
    n_prime_a = min(4, u_m)
    for kk in range(4):
      br_lo = R(b0_r + (kk // 2), (kk % 2) * 2)
      br_hi = R(b1_r + (kk // 2), (kk % 2) * 2)
      asm.emit(_b_x_op(br_lo, R(0, 1), kdx[kk]), mov_f32(br_lo + 1, R(1, 2)))
      asm.emit(_b_x_op(br_hi, R(0, 3), kdx[kk]), mov_f32(br_hi + 1, by1_reg))
    if swp_mode == "lin_r1w":
      asm.emit(
        mov_f32(R(a_r, 0), R(0, 0)),
        _ay(R(a_r, 1), 0),
        add_s_reg(R(a_r, 2), R(0, 0), R(1, 3)),
        _ay(R(a_r, 3), 1),
        nop(3),
        add_s_reg(R(a_r + 1, 0), R(a_r, 2), R(1, 3)),
        _ay(R(a_r + 1, 1), 2),
      )
      if n_prime_a == 4:
        asm.emit(nop(3), add_s_reg(R(a_r + 1, 2), R(a_r + 1, 0), R(1, 3)), _ay(R(a_r + 1, 3), 3))
    else:
      for dr in range(n_prime_a):
        asm.emit(*_ac_imm(R(a_r + (dr // 2), (dr % 2) * 2), dr))
    asm.emit(nop(3))
    for kk in range(4):
      asm.emit(isam_f16(R(b_lo_hr + kk, 0), R(b0_r + (kk // 2), (kk % 2) * 2), spec.tex_b))
      asm.emit(isam_f16(R(b_hi_hr + kk, 0), R(b1_r + (kk // 2), (kk % 2) * 2), spec.tex_b))
    for dr in range(n_prime_a):
      asm.emit(isam_f16(R(a_hr + dr, 0), R(a_r + (dr // 2), (dr % 2) * 2), spec.tex_a))
    asm.emit(add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x), add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x))
    if not is_8x8:
      asm.emit(add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x))
    asm.emit(nop(3))

    loop_start = len(asm.code)
    if is_8x8:
      # Phase 1: rows 0..3 (dr outer, kk inner) -> pipeline A4, A5, A6, A7!
      hi_prep: list[int] = []
      if swp_mode == "hi_base":
        rem = spec.a_row_dx[4]
        first_st = True
        while abs(rem) > 511:
          c = 511 if rem > 0 else -512
          hi_prep.append(add_s_imm(R(1, 0), R(0, 0) if first_st else R(1, 0), c))
          hi_prep.append(nop(3))
          rem -= c
          first_st = False
        hi_prep.append(add_s_imm(R(1, 0), R(0, 0) if first_st else R(1, 0), rem))

      first = True
      for dr in range(4):
        for kk in range(4):
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
          first = False
          if swp_mode == "lin_r1w" and dr == 0:
            # Step r1.x = r0.x + S -> 2*S -> 3*S -> 4*S cleanly with 8-cycle spacing (ZERO nops!)
            asm.emit(add_s_reg(R(1, 0), R(0, 0) if kk == 0 else R(1, 0), R(1, 3)))
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + dr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + dr, 0)))
          if swp_mode == "hi_base" and dr == 0 and kk == 1:
            asm.emit(*hi_prep)
          if dr >= 1 and kk == 0:
            prev = dr - 1
            asm.emit(isam_f16(R(a_hr + prev, 0), R(a_r + (prev // 2), (prev % 2) * 2), spec.tex_a))
        adst = R(a_r + (dr // 2), (dr % 2) * 2)
        if swp_mode == "lin_r1w":
          asm.emit(mov_f32(adst, R(1, 0)), _ay(adst + 1, 4 + dr))
          if dr < 3:
            asm.emit(add_s_reg(R(1, 0), R(1, 0), R(1, 3)))
        elif swp_mode == "hi_base":
          asm.emit(*_ac_imm(adst, 4 + dr, R(1, 0), spec.a_row_dx[4]))
        else:
          asm.emit(*_ac_imm(adst, 4 + dr))
      asm.emit(
        add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
        nop(4),
        isam_f16(R(a_hr + 3, 0), R(a_r + 1, 2), spec.tex_a),
      )

      # Phase 2: rows 4..7 (kk outer, dr inner) -> pipeline B0..7(k+1) and A0..3(k+1)!
      first = True
      for kk in range(4):
        for dr in range(4):
          rr = 4 + dr
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + rr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + rr, 0), sy=first))
          first = False
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + rr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + rr, 0)))
          if kk >= 1 and dr == 0:
            pk = kk - 1
            asm.emit(
              isam_f16(R(b_lo_hr + pk, 0), R(b0_r + (pk // 2), (pk % 2) * 2), spec.tex_b),
              isam_f16(R(b_hi_hr + pk, 0), R(b1_r + (pk // 2), (pk % 2) * 2), spec.tex_b),
            )
          if kk == 3:
            if swp_mode == "lin_r1w":
              if dr == 0:
                asm.emit(mov_f32(R(a_r, 0), R(0, 0)), _ay(R(a_r, 1), 0), cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
              elif dr == 1:
                asm.emit(
                  isam_f16(R(a_hr + 0, 0), R(a_r, 0), spec.tex_a),
                  add_s_reg(R(a_r, 2), R(0, 0), R(1, 3)),
                  _ay(R(a_r, 3), 1),
                )
              elif dr == 2:
                # Read r14.z BEFORE isam A1 overwrites r14.zw!
                asm.emit(
                  add_s_reg(R(a_r + 1, 0), R(a_r, 2), R(1, 3)),
                  _ay(R(a_r + 1, 1), 2),
                  isam_f16(R(a_hr + 1, 0), R(a_r, 2), spec.tex_a),
                )
              else:
                # Read r15.x BEFORE isam A2 overwrites r15.xy!
                asm.emit(
                  add_s_reg(R(a_r + 1, 2), R(a_r + 1, 0), R(1, 3)),
                  _ay(R(a_r + 1, 3), 3),
                  isam_f16(R(a_hr + 2, 0), R(a_r + 1, 0), spec.tex_a),
                )
            else:
              if dr >= 1:
                pa = dr - 1
                asm.emit(isam_f16(R(a_hr + pa, 0), R(a_r + (pa // 2), (pa % 2) * 2), spec.tex_a))
              if dr < 3:
                asm.emit(*_ac_imm(R(a_r + (dr // 2), (dr % 2) * 2), dr))
              if dr == 0:
                asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
        if kk < 3:
          br_lo = R(b0_r + (kk // 2), (kk % 2) * 2)
          br_hi = R(b1_r + (kk // 2), (kk % 2) * 2)
          asm.emit(_b_x_op(br_lo, R(0, 1), kdx[kk]), mov_f32(br_lo + 1, R(1, 2)))
          asm.emit(_b_x_op(br_hi, R(0, 3), kdx[kk]), mov_f32(br_hi + 1, by1_reg))
          if kk == 2:
            asm.emit(and_b_imm(R(1, 0), R(0, 2), 0x3FF))
      asm.emit(
        _b_x_op(R(b0_r + 1, 2), R(0, 1), kdx[3]), mov_f32(R(b0_r + 1, 3), R(1, 2)),
        _b_x_op(R(b1_r + 1, 2), R(0, 3), kdx[3]), mov_f32(R(b1_r + 1, 3), by1_reg),
      )
      if swp_mode != "lin_r1w":
        asm.emit(*_ac_imm(R(a_r + 1, 2), 3))
      asm.emit(
        add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
        add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
        nop(2),
        isam_f16(R(b_lo_hr + 3, 0), R(b0_r + 1, 2), spec.tex_b),
        isam_f16(R(b_hi_hr + 3, 0), R(b1_r + 1, 2), spec.tex_b),
        isam_f16(R(a_hr + 3, 0), R(a_r + 1, 2), spec.tex_a),
      )
      asm.emit(br_not_p0(loop_start - len(asm.code)))
    else:
      # 4x8 / 3x8 SWP: 1 phase (kk outer, dr inner) -> pipeline B0..7(k+1) and A0..u_m-1(k+1)!
      first = True
      last_dr = u_m - 1
      for kk in range(4):
        for dr in range(u_m):
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
          first = False
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + dr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + dr, 0)))
          if kk >= 1 and dr == 0:
            pk = kk - 1
            asm.emit(
              isam_f16(R(b_lo_hr + pk, 0), R(b0_r + (pk // 2), (pk % 2) * 2), spec.tex_b),
              isam_f16(R(b_hi_hr + pk, 0), R(b1_r + (pk // 2), (pk % 2) * 2), spec.tex_b),
            )
          if kk == 3:
            if swp_mode == "lin_r1w":
              if dr == 0:
                asm.emit(mov_f32(R(a_r, 0), R(0, 0)), _ay(R(a_r, 1), 0), cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
              elif dr == 1:
                asm.emit(
                  isam_f16(R(a_hr + 0, 0), R(a_r, 0), spec.tex_a),
                  add_s_reg(R(a_r, 2), R(0, 0), R(1, 3)),
                  _ay(R(a_r, 3), 1),
                )
              elif dr == 2:
                asm.emit(
                  add_s_reg(R(a_r + 1, 0), R(a_r, 2), R(1, 3)),
                  _ay(R(a_r + 1, 1), 2),
                  isam_f16(R(a_hr + 1, 0), R(a_r, 2), spec.tex_a),
                )
              else:
                asm.emit(
                  add_s_reg(R(a_r + 1, 2), R(a_r + 1, 0), R(1, 3)),
                  _ay(R(a_r + 1, 3), 3),
                  isam_f16(R(a_hr + 2, 0), R(a_r + 1, 0), spec.tex_a),
                )
            else:
              if dr >= 1:
                pa = dr - 1
                asm.emit(isam_f16(R(a_hr + pa, 0), R(a_r + (pa // 2), (pa % 2) * 2), spec.tex_a))
              if dr < last_dr:
                asm.emit(*_ac_imm(R(a_r + (dr // 2), (dr % 2) * 2), dr))
              if dr == 0:
                asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
        if kk < 3:
          br_lo = R(b0_r + (kk // 2), (kk % 2) * 2)
          br_hi = R(b1_r + (kk // 2), (kk % 2) * 2)
          asm.emit(_b_x_op(br_lo, R(0, 1), kdx[kk]), mov_f32(br_lo + 1, R(1, 2)))
          asm.emit(_b_x_op(br_hi, R(0, 3), kdx[kk]), mov_f32(br_hi + 1, by1_reg))
          if kk == 2:
            asm.emit(and_b_imm(R(1, 0), R(0, 2), 0x3FF))
      asm.emit(
        _b_x_op(R(b0_r + 1, 2), R(0, 1), kdx[3]), mov_f32(R(b0_r + 1, 3), R(1, 2)),
        _b_x_op(R(b1_r + 1, 2), R(0, 3), kdx[3]), mov_f32(R(b1_r + 1, 3), by1_reg),
      )
      last_a_crd = R(a_r + (last_dr // 2), (last_dr % 2) * 2)
      if swp_mode != "lin_r1w":
        asm.emit(*_ac_imm(last_a_crd, last_dr))
      asm.emit(
        add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
        add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
        add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
        nop(2),
        isam_f16(R(b_lo_hr + 3, 0), R(b0_r + 1, 2), spec.tex_b),
        isam_f16(R(b_hi_hr + 3, 0), R(b1_r + 1, 2), spec.tex_b),
        isam_f16(R(a_hr + last_dr, 0), last_a_crd, spec.tex_a),
      )
      asm.emit(br_not_p0(loop_start - len(asm.code)))
    # Drain last-iter clamped prefetches before epilogue touches b0_r..a_r+1
    asm.emit(nop(0, sy=True))
  elif is_8x8:
    loop_start = len(asm.code)
    # === 8x8 ZERO-(ss) SELF-DESTRUCTIVE BURST (eff=16, fregs=16, hregs=32, 3 waves/SP, 2 (sy)) ===
    # Self-destructive isam: r10..11 -> B0..B3 (hr20..23), r12..13 -> B4..B7 (hr24..27), r14..15 -> A0..A3 (hr28..31)
    # ZERO (ss) stalls in the entire loop!
    asm.emit(*_emit_b_coords_into(10, 12))
    asm.emit(*_emit_a_coords_into(R(0, 0), 0, [(0, R(14, 0)), (1, R(14, 2)), (2, R(15, 0)), (3, R(15, 2))]))
    asm.emit(
      # All 12 isams in one unbroken burst (ZERO (ss) stalls! >=8 insns already separate B/A coord writes from isam)
      isam_f16(R(b_lo_hr + 0, 0), R(10, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 1, 0), R(10, 2), spec.tex_b),
      isam_f16(R(b_lo_hr + 2, 0), R(11, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 3, 0), R(11, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 0, 0), R(12, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 1, 0), R(12, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 2, 0), R(13, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 3, 0), R(13, 2), spec.tex_b),
      isam_f16(R(a_hr + 0, 0), R(14, 0), spec.tex_a),
      isam_f16(R(a_hr + 1, 0), R(14, 2), spec.tex_a),
      isam_f16(R(a_hr + 2, 0), R(15, 0), spec.tex_a),
      isam_f16(R(a_hr + 3, 0), R(15, 2), spec.tex_a),
    )

    # Pre-check if rows 4..7 have dx > 511: if so, precompute r1.x = r0.x + dx[4] during rows (0,1)
    # so A4..A7 are single-cycle adds from r1.x!
    use_hi_base = (a_lin_stride is not None) or (
      any(abs(spec.a_row_dx[rr]) > 511 for rr in range(4, 8))
      and all(-512 <= spec.a_row_dx[rr] - spec.a_row_dx[4] <= 511 for rr in range(4, 8))
    )
    hi_base_prep: list[int] = []
    if a_lin_stride is not None:
      # r1.w holds 2*S -> r1.x = r0.x + 4*S in just 2 adds!
      hi_base_prep = [add_s_reg(R(1, 0), R(0, 0), R(1, 3)), nop(3), add_s_reg(R(1, 0), R(1, 0), R(1, 3))]
    elif use_hi_base:
      rem = spec.a_row_dx[4]
      first_st = True
      while abs(rem) > 511:
        c = 511 if rem > 0 else -512
        hi_base_prep.append(add_s_imm(R(1, 0), R(0, 0) if first_st else R(1, 0), c))
        hi_base_prep.append(nop(3))
        rem -= c
        first_st = False
      hi_base_prep.append(add_s_imm(R(1, 0), R(0, 0) if first_st else R(1, 0), rem))

    a_hi_reg = R(1, 0) if use_hi_base else R(0, 0)
    a_hi_off = spec.a_row_dx[4] if use_hi_base else 0
    a45_insns = _emit_a_coords_into(a_hi_reg, a_hi_off, [(4, R(14, 0)), (5, R(14, 2))])
    a67_off = (6 * a_lin_stride) if a_lin_stride is not None else a_hi_off
    a67_insns = _emit_a_coords_into(a_hi_reg, a67_off, [(6, R(15, 0)), (7, R(15, 2))])

    # 32 (rpt3)mad.f16 for rows 0..3 with ONE (sy):
    #   - Rows (0,1) first -> r14 (A0, A1) dies after pair 0 -> compute & issue A4, A5 into r14 during rows (2,3)!
    #   - Rows (2,3) finish -> r15 (A2, A3) dies -> compute & issue A6, A7 into r15!
    first = True
    for pair in (0, 2):
      for kk in range(4):
        for dr in (pair, pair + 1):
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
          first = False
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + dr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + dr, 0)))
          if use_hi_base and pair == 0 and kk == 1 and dr == 0:
            asm.emit(*hi_base_prep)
          elif pair == 2 and kk == 0 and dr == 2:
            # r14 (A0, A1) is 100% dead -> compute A4, A5 coords directly into r14!
            asm.emit(*a45_insns)
          elif a_lin_stride is not None and pair == 2 and kk == 1 and dr == 2:
            # Advance r1.x from r0.x + 4*S to r0.x + 6*S for A6, A7!
            asm.emit(add_s_reg(R(1, 0), R(1, 0), R(1, 3)))
          elif pair == 2 and kk == 2 and dr == 2:
            # >= 8 ALU cycles since a45_insns -> issue A4, A5 into r14 (hr28..29) overlapped with remaining rows 2..3!
            asm.emit(isam_f16(R(a_hr + 0, 0), R(14, 0), spec.tex_a), isam_f16(R(a_hr + 1, 0), R(14, 2), spec.tex_a))
    # r15 (A2, A3) is now 100% dead -> compute A6, A7 coords directly into r15 and issue!
    asm.emit(*a67_insns)
    asm.emit(
      nop(5),
      isam_f16(R(a_hr + 2, 0), R(15, 0), spec.tex_a),
      isam_f16(R(a_hr + 3, 0), R(15, 2), spec.tex_a),
    )

    # 32 (rpt3)mad.f16 for rows 4..7 with ONE (sy) + loop counter update!
    first = True
    for pair in (0, 2):
      for kk in range(4):
        for dr in (pair, pair + 1):
          rr = 4 + dr
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + rr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + rr, 0), sy=first))
          first = False
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + rr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + rr, 0)))
          if pair == 2 and kk == 0 and dr == 2:
            asm.emit(
              and_b_imm(R(1, 0), R(0, 2), 0x3FF),
              add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
              add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
              add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
            )
          elif pair == 2 and kk == 2 and dr == 2:
            asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
    asm.emit(br_not_p0(loop_start - len(asm.code)))

  elif is_4x4:
    loop_start = len(asm.code)
    # === 4x4 ZERO-(ss) SELF-DESTRUCTIVE BURST (eff=10, 4 WAVES/SP, 8 ISAMS/ITER, 1 SINGLE (sy)!) ===
    # r4..5 -> B0..B3 (hr8..11), r6..7 -> A0..A3 (hr12..15)
    asm.emit(
      shr_b_imm(R(4, 1), R(0, 2), 18),  # b_y0 (cat2 -> cat1 mov_f32 needs >=6 intervening cycles on a630)
      _b_x_op(R(4, 0), R(0, 1), kdx[0]),
      _b_x_op(R(4, 2), R(0, 1), kdx[1]),
      _b_x_op(R(5, 0), R(0, 1), kdx[2]),
      _b_x_op(R(5, 2), R(0, 1), kdx[3]),
      nop(1),
      mov_f32(R(4, 3), R(4, 1)),
      mov_f32(R(5, 1), R(4, 1)),
      mov_f32(R(5, 3), R(4, 1)),
    )
    asm.emit(*_emit_a_coords_into(R(0, 0), 0, [(0, R(6, 0)), (1, R(6, 2)), (2, R(7, 0)), (3, R(7, 2))]))
    asm.emit(
      nop(3),
      isam_f16(R(b_lo_hr + 0, 0), R(4, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 1, 0), R(4, 2), spec.tex_b),
      isam_f16(R(b_lo_hr + 2, 0), R(5, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 3, 0), R(5, 2), spec.tex_b),
      isam_f16(R(a_hr + 0, 0), R(6, 0), spec.tex_a),
      isam_f16(R(a_hr + 1, 0), R(6, 2), spec.tex_a),
      isam_f16(R(a_hr + 2, 0), R(7, 0), spec.tex_a),
      isam_f16(R(a_hr + 3, 0), R(7, 2), spec.tex_a),
    )
    # 16 (rpt3)mad.f16 with ONE SINGLE (sy)!
    first = True
    for kk in range(4):
      for dr in range(4):
        asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
        first = False
        if kk == 1 and dr == 3:
          asm.emit(
            and_b_imm(R(1, 0), R(0, 2), 0x3FF),
            add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
            add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
          )
        elif kk == 2 and dr == 3:
          asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
    asm.emit(br_not_p0(loop_start - len(asm.code)))

  elif is_1x4:
    loop_start = len(asm.code)
    if unroll_1x4:
      # === 1x4 2x K-UNROLLED B=1 GEMV (10 isam_f16 in 1 burst -> 1 (sy) -> 8 (rpt3)mad.f16!) ===
      asm.emit(
        shr_b_imm(R(4, 1), R(0, 2), 18),  # b_y0
        _b_x_op(R(4, 0), R(0, 1), kdx[0]),
        _b_x_op(R(4, 2), R(0, 1), kdx[1]),
        _b_x_op(R(5, 0), R(0, 1), kdx[2]),
        _b_x_op(R(5, 2), R(0, 1), kdx[3]),
        _b_x_op(R(6, 0), R(0, 1), kdx[0] + spec.b_dk_x),
        _b_x_op(R(6, 2), R(0, 1), kdx[1] + spec.b_dk_x),
        _b_x_op(R(7, 0), R(0, 1), kdx[2] + spec.b_dk_x),
        _b_x_op(R(7, 2), R(0, 1), kdx[3] + spec.b_dk_x),
        mov_f32(R(4, 3), R(4, 1)),
        mov_f32(R(5, 1), R(4, 1)),
        mov_f32(R(5, 3), R(4, 1)),
        mov_f32(R(6, 1), R(4, 1)),
        mov_f32(R(6, 3), R(4, 1)),
        mov_f32(R(7, 1), R(4, 1)),
        mov_f32(R(7, 3), R(4, 1)),
        mov_f32(R(8, 0), R(0, 0)),
        mov_f32(R(8, 1), R(1, 1)),
        add_s_imm(R(8, 2), R(0, 0), spec.a_dk_x),
        mov_f32(R(8, 3), R(1, 1)),
        nop(3),
        isam_f16(R(b_lo_hr + 0, 0), R(4, 0), spec.tex_b),
        isam_f16(R(b_lo_hr + 1, 0), R(4, 2), spec.tex_b),
        isam_f16(R(b_lo_hr + 2, 0), R(5, 0), spec.tex_b),
        isam_f16(R(b_lo_hr + 3, 0), R(5, 2), spec.tex_b),
        isam_f16(R(b_hi_hr + 0, 0), R(6, 0), spec.tex_b),
        isam_f16(R(b_hi_hr + 1, 0), R(6, 2), spec.tex_b),
        isam_f16(R(b_hi_hr + 2, 0), R(7, 0), spec.tex_b),
        isam_f16(R(b_hi_hr + 3, 0), R(7, 2), spec.tex_b),
        isam_f16(R(a_hr + 0, 0), R(8, 0), spec.tex_a),
        isam_f16(R(a_hr + 1, 0), R(8, 2), spec.tex_a),
        and_b_imm(R(1, 0), R(0, 2), 0x3FF),
        add_s_imm(R(0, 0), R(0, 0), 2 * spec.a_dk_x),
        add_s_imm(R(0, 1), R(0, 1), 2 * spec.b_dk_x),
      )
      if spec.dot_mode:
        # 1x4 dot-product 2x K-unroll: 4 distinct half4 partial dots hr4..hr7 (ZERO nops between MADs!)
        for j in range(4):
          asm.emit(mad_f16_vec4(R(acc_lo_hr + j, 0), R(a_hr + 0, 0), R(b_lo_hr + j, 0), R(acc_lo_hr + j, 0), sy=(j == 0)))
        for j in range(4):
          asm.emit(mad_f16_vec4(R(acc_lo_hr + j, 0), R(a_hr + 1, 0), R(b_hi_hr + j, 0), R(acc_lo_hr + j, 0)))
        asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
        asm.emit(br_not_p0(loop_start - len(asm.code)))
        # Horizontal sum hr4..hr7 -> hr4.xyzw!
        asm.emit(nop(3))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 1)))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 3)))
        asm.emit(nop(3))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr, j), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 2)))
        asm.emit(nop(3))
      else:
        # Dual-accumulator 2x K-unroll: a0*b_lo -> hr4, a1*b_hi -> hr5 (ZERO nops between MADs!)
        for kk in range(4):
          asm.emit(
            mad_f16_rpt3(R(acc_lo_hr, 0), R(a_hr + 0, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr, 0), sy=(kk == 0)),
            mad_f16_rpt3(R(acc_lo_hr + 1, 0), R(a_hr + 1, kk), R(b_hi_hr + kk, 0), R(acc_lo_hr + 1, 0)),
          )
        asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
        asm.emit(br_not_p0(loop_start - len(asm.code)))
        asm.emit(nop(3), add_f16_rpt3(R(acc_lo_hr, 0), R(acc_lo_hr, 0), R(acc_lo_hr + 1, 0)), nop(3))
    else:
      asm.emit(
        shr_b_imm(R(4, 1), R(0, 2), 18),  # cat2 -> cat1 mov_f32 needs >=6 intervening cycles on a630
        _b_x_op(R(4, 0), R(0, 1), kdx[0]),
        _b_x_op(R(4, 2), R(0, 1), kdx[1]),
        _b_x_op(R(5, 0), R(0, 1), kdx[2]),
        _b_x_op(R(5, 2), R(0, 1), kdx[3]),
        mov_f32(R(8, 0), R(0, 0)),
        mov_f32(R(8, 1), R(1, 1)),
        mov_f32(R(4, 3), R(4, 1)),
        mov_f32(R(5, 1), R(4, 1)),
        mov_f32(R(5, 3), R(4, 1)),
        nop(3),
        isam_f16(R(b_lo_hr + 0, 0), R(4, 0), spec.tex_b),
        isam_f16(R(b_lo_hr + 1, 0), R(4, 2), spec.tex_b),
        isam_f16(R(b_lo_hr + 2, 0), R(5, 0), spec.tex_b),
        isam_f16(R(b_lo_hr + 3, 0), R(5, 2), spec.tex_b),
        isam_f16(R(a_hr + 0, 0), R(8, 0), spec.tex_a),
        and_b_imm(R(1, 0), R(0, 2), 0x3FF),
        add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
        add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
      )
      if spec.dot_mode:
        for j in range(4):
          asm.emit(mad_f16_vec4(R(acc_lo_hr + j, 0), R(a_hr + 0, 0), R(b_lo_hr + j, 0), R(acc_lo_hr + j, 0), sy=(j == 0)))
        asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
        asm.emit(br_not_p0(loop_start - len(asm.code)))
        asm.emit(nop(3))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 1)))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 3)))
        asm.emit(nop(3))
        for j in range(4):
          asm.emit(add_f16(R(acc_lo_hr, j), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 2)))
        asm.emit(nop(3))
      else:
        for kk in range(4):
          asm.emit(
            mad_f16_rpt3(R(acc_lo_hr, 0), R(a_hr + 0, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr, 0), sy=(kk == 0)),
            nop(2) if kk < 3 else cmps_eq_imm(R(1, 0), 0),
          )
        asm.emit(add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
        asm.emit(br_not_p0(loop_start - len(asm.code)))

  elif is_1x8:
    loop_start = len(asm.code)
    # === 1x8 B=1 GEMV (9 isam_f16 in 1 burst -> 1 (sy) -> 8 (rpt3)mad.f16, A reused 2x!) ===
    b0_r, b1_r, a_r = (6, 8, 10) if spec.dot_mode else (4, 6, 8)
    asm.emit(*_emit_b_coords_into(b0_r, b1_r))
    asm.emit(
      mov_f32(R(a_r, 0), R(0, 0)),
      mov_f32(R(a_r, 1), R(1, 1)),
      nop(3),
      isam_f16(R(b_lo_hr + 0, 0), R(b0_r, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 1, 0), R(b0_r, 2), spec.tex_b),
      isam_f16(R(b_lo_hr + 2, 0), R(b0_r + 1, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 3, 0), R(b0_r + 1, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 0, 0), R(b1_r, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 1, 0), R(b1_r, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 2, 0), R(b1_r + 1, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 3, 0), R(b1_r + 1, 2), spec.tex_b),
      isam_f16(R(a_hr + 0, 0), R(a_r, 0), spec.tex_a),
      and_b_imm(R(1, 0), R(0, 2), 0x3FF),
      add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
      add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
      add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
    )
    if spec.dot_mode:
      for j in range(4):
        asm.emit(mad_f16_vec4(R(acc_lo_hr + j, 0), R(a_hr + 0, 0), R(b_lo_hr + j, 0), R(acc_lo_hr + j, 0), sy=(j == 0)))
      for j in range(4):
        asm.emit(mad_f16_vec4(R(acc_lo_hr + 4 + j, 0), R(a_hr + 0, 0), R(b_hi_hr + j, 0), R(acc_lo_hr + 4 + j, 0)))
      asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
      asm.emit(br_not_p0(loop_start - len(asm.code)))
      # Horizontal sum hr4..hr7 -> hr4.xyzw, hr8..hr11 -> hr5.xyzw!
      asm.emit(nop(3))
      for j in range(8):
        asm.emit(add_f16(R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 1)))
      for j in range(8):
        asm.emit(add_f16(R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 2), R(acc_lo_hr + j, 3)))
      asm.emit(nop(3))
      for j in range(4):
        asm.emit(add_f16(R(acc_lo_hr, j), R(acc_lo_hr + j, 0), R(acc_lo_hr + j, 2)))
      for j in range(4):
        asm.emit(add_f16(R(acc_hi_hr, j), R(acc_lo_hr + 4 + j, 0), R(acc_lo_hr + 4 + j, 2)))
      asm.emit(nop(3))
    else:
      for kk in range(4):
        asm.emit(
          mad_f16_rpt3(R(acc_lo_hr, 0), R(a_hr + 0, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr, 0), sy=(kk == 0)),
          mad_f16_rpt3(R(acc_hi_hr, 0), R(a_hr + 0, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr, 0)),
        )
      asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1), nop(3))
      asm.emit(br_not_p0(loop_start - len(asm.code)))

  else:
    loop_start = len(asm.code)
    # === 4x8 / 3x8 ZERO-(ss) SELF-DESTRUCTIVE BURST (eff=12, fregs=12, hregs=24, 4 WAVES/SP, 1 SINGLE (sy)!) ===
    # r6..7 -> B0..B3 (hr12..15), r8..9 -> B4..B7 (hr16..19), r10..11 -> A0..u_m-1 (hr20..23)
    asm.emit(*_emit_b_coords_into(6, 8))
    asm.emit(*_emit_a_coords_into(R(0, 0), 0, [(rr, R(10 + (rr // 2), (rr % 2) * 2)) for rr in range(u_m)]))
    asm.emit(
      # All B + A isams in one unbroken burst (ZERO (ss) stalls! >=6 insns already separate B/A coord writes from isam)
      isam_f16(R(b_lo_hr + 0, 0), R(6, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 1, 0), R(6, 2), spec.tex_b),
      isam_f16(R(b_lo_hr + 2, 0), R(7, 0), spec.tex_b),
      isam_f16(R(b_lo_hr + 3, 0), R(7, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 0, 0), R(8, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 1, 0), R(8, 2), spec.tex_b),
      isam_f16(R(b_hi_hr + 2, 0), R(9, 0), spec.tex_b),
      isam_f16(R(b_hi_hr + 3, 0), R(9, 2), spec.tex_b),
    )
    for dr in range(u_m):
      asm.emit(isam_f16(R(a_hr + dr, 0), R(10 + (dr // 2), (dr % 2) * 2), spec.tex_a))
    # 32 (4x8) or 24 (3x8) (rpt3)mad.f16 with ONE SINGLE (sy)!!
    first = True
    if is_3x8:
      for kk in range(4):
        for dr in range(3):
          asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
          first = False
          asm.emit(mad_f16_rpt3(R(acc_hi_hr + dr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + dr, 0)))
          if kk == 2 and dr == 1:
            asm.emit(
              and_b_imm(R(1, 0), R(0, 2), 0x3FF),
              add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
              add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
              add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
            )
          elif kk == 3 and dr == 1:
            asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
    else:
      for pair in (0, 2):
        for kk in range(4):
          for dr in (pair, pair + 1):
            asm.emit(mad_f16_rpt3(R(acc_lo_hr + dr, 0), R(a_hr + dr, kk), R(b_lo_hr + kk, 0), R(acc_lo_hr + dr, 0), sy=first))
            first = False
            asm.emit(mad_f16_rpt3(R(acc_hi_hr + dr, 0), R(a_hr + dr, kk), R(b_hi_hr + kk, 0), R(acc_hi_hr + dr, 0)))
            if pair == 2 and kk == 0 and dr == 2:
              asm.emit(
                and_b_imm(R(1, 0), R(0, 2), 0x3FF),
                add_s_imm(R(0, 0), R(0, 0), spec.a_dk_x),
                add_s_imm(R(0, 1), R(0, 1), spec.b_dk_x),
                add_s_imm(R(0, 3), R(0, 3), spec.b_dk_x),
              )
            elif pair == 2 and kk == 2 and dr == 2:
              asm.emit(cmps_eq_imm(R(1, 0), 0), add_s_imm(R(0, 2), R(0, 2), -1))
    asm.emit(br_not_p0(loop_start - len(asm.code)))

  # ---- OUTER LOOPS (for 2/3-loop convs) + EPILOGUE ----
  if len(spec.loops) == 1:
    # After 1-loop exits, r0.z had -1 subtracted on last iter -> 0 - 1 borrowed from bit 10!
    # Add +1 back to r0.z to restore exact packed bits [31:10].
    asm.emit(add_s_imm(R(0, 2), R(0, 2), 1), nop(4))
  else:
    k0, ax0, _, bx0 = spec.loops[0]
    k1, ax1, ay1, bx1 = spec.loops[1]
    # Restore r0.z to (k0 - 1) + exact packed bits [31:10] and advance pointers by (mid_step - k0*inner_step)
    asm.add_imm(R(0, 2), R(0, 2), k0, tmp=R(1, 0))
    asm.add_imm(R(0, 0), R(0, 0), ax1 - k0 * ax0, tmp=R(1, 0))
    asm.add_imm(R(0, 1), R(0, 1), bx1 - k0 * bx0, tmp=R(1, 0))
    if not is_4x4:
      asm.add_imm(R(0, 3), R(0, 3), bx1 - k0 * bx0, tmp=R(1, 0))
    if ay1 != 0:
      asm.add_imm(R(1, 1), R(1, 1), ay1, tmp=R(1, 0))
    asm.emit(add_s_imm(R(1, 2), R(1, 2), -1), nop(4), cmps_eq_imm(R(1, 2), 0), nop(4))
    asm.emit(br_not_p0(loop_start - len(asm.code)))
    if len(spec.loops) >= 3:
      _k2, ax2, ay2, bx2 = spec.loops[2]
      asm.emit(mov_imm_s32(R(1, 2), k1))
      asm.add_imm(R(0, 0), R(0, 0), ax2 - k1 * ax1, tmp=R(1, 0))
      asm.add_imm(R(0, 1), R(0, 1), bx2 - k1 * bx1, tmp=R(1, 0))
      if not is_4x4:
        asm.add_imm(R(0, 3), R(0, 3), bx2 - k1 * bx1, tmp=R(1, 0))
      if ay2 - k1 * ay1 != 0:
        asm.add_imm(R(1, 1), R(1, 1), ay2 - k1 * ay1, tmp=R(1, 0))
      asm.emit(add_s_imm(R(1, 3), R(1, 3), -1), nop(4), cmps_eq_imm(R(1, 3), 0), nop(4))
      asm.emit(br_not_p0(loop_start - len(asm.code)))
    asm.emit(nop(4))

  # Reconstruct all 6 IDs in r0.x, r0.y, r0.w (lidx0..2) and r1.x, r1.y, r1.z (gidx0..2)!
  # (r0.z stays packed while we unpack lidx0..2, then r0.z is free!)
  ep_id_regs: dict[str, int] = {
    "lidx0": R(0, 0),
    "lidx1": R(0, 1),
    "lidx2": R(0, 3),
    "gidx0": R(1, 0),
    "gidx1": R(1, 1),
    "gidx2": R(1, 2),
  }
  asm.emit(
    mov_imm_s32(R(0, 0), 0),
    mov_imm_s32(R(0, 1), 0),
    mov_imm_s32(R(0, 3), 0),
    mov_f32(R(1, 0), 0xCF) if "gidx0" in spec.dims else mov_imm_s32(R(1, 0), 0),
    mov_f32(R(1, 1), 0xD0) if "gidx1" in spec.dims else mov_imm_s32(R(1, 1), 0),
    mov_f32(R(1, 2), 0xD1) if "gidx2" in spec.dims else mov_imm_s32(R(1, 2), 0),
    nop(5),
  )
  if "gidx0" in spec.dims:
    asm.emit(add_s_const(R(1, 0), R(1, 0), 0x1C))
  if "gidx1" in spec.dims:
    asm.emit(add_s_const(R(1, 1), R(1, 1), 0x1D))
  if "gidx2" in spec.dims:
    asm.emit(add_s_const(R(1, 2), R(1, 2), 0x1E))
  for lname, sh, mask in lidx_layout:
    dst = ep_id_regs[lname]
    asm.emit(shr_b_imm(dst, R(0, 2), sh), nop(4), and_b_imm(dst, dst, mask))
  asm.emit(nop(4))

  # Free full regs in epilogue: r(ep_base_r) .. r(ep_base_r + 5) = 6 full vec4 regs = 24 scalars!
  # Layout per write_imagef:
  #   r(B+0) = stib output float4 (4 scalars)
  #   r(B+1).xy = stib (ox, oy) coord (stepped incrementally across writes!); r(B+1).zw = temp coord for ep_reads
  #   r(B+2) = converted acc float4
  #   r(B+3), r(B+4), r(B+5) = loaded/cached ep_reads + vec4/scalar scratch temps!
  B = ep_base_r
  out_r = B + 0
  crd_r = B + 1
  acc_f32_r = B + 2

  # ---- SPLIT-K LOCAL-MEMORY REDUCTION (when spec.splitk_lidx is set!) ----
  # Only lk != 0 writes its FP16 accumulators to __local memory -> (jp)bar + fence -> only lk == 0 reduces & writes output!
  shmem_bytes = 0
  br_skip_ep_idx: int | None = None
  if spec.splitk_lidx is not None:
    gk = spec.dims[spec.splitk_lidx]
    lk_reg = ep_id_regs[spec.splitk_lidx]
    other_l = [ln for ln in ("lidx0", "lidx1", "lidx2") if ln in spec.dims and ln != spec.splitk_lidx]
    n_xy = 1
    for ln in other_l:
      n_xy *= spec.dims[ln]
    n_acc = u_m * (u_n // 4)  # 1 (1x4), 2 (1x8), 4 (4x4), 8 (4x8)
    stride_b = n_acc * 8      # 8, 16, 32, 64 bytes per thread!
    stride_sh = stride_b.bit_length() - 1
    slot_stride = max(32, n_xy * stride_b)
    shmem_bytes = max(1024, (gk - 1) * slot_stride)

    # Compute tid_xy in R(B, 0)
    if not other_l:
      asm.emit(mov_imm_s32(R(B, 0), 0))
    else:
      asm.emit(mov_f32(R(B, 0), ep_id_regs[other_l[-1]]))
      for ln in reversed(other_l[:-1]):
        sz_ln = spec.dims[ln]
        asm.emit(nop(5))
        if (sz_ln & (sz_ln - 1)) == 0:
          asm.emit(shl_b_imm(R(B, 0), R(B, 0), sz_ln.bit_length() - 1))
        else:
          asm.emit(mul_u24_imm(R(B, 0), R(B, 0), sz_ln))
        asm.emit(nop(3), add_s_reg(R(B, 0), R(B, 0), ep_id_regs[ln]))
    asm.emit(nop(5))

    # Branch 1: if lk == 0 (p0 == 1), skip local store straight to (jp)bar!
    asm.emit(cmps_eq_imm(lk_reg, 0), nop(4))
    br_skip_st_idx = len(asm.code)
    asm.emit(0)  # placeholder br_p0
    # Compute store byte offset: (lk - 1) * slot_stride + (tid_xy << stride_sh) into R(B, 1)
    # Note: Adreno 630 cat2 -> cat6 (stl/ldl) needs 6 intervening cycles (nop(5))!
    asm.emit(add_s_imm(R(B, 1), lk_reg, -1), nop(3))
    if slot_stride == n_xy * stride_b:
      if n_xy > 1:
        if (n_xy & (n_xy - 1)) == 0:
          asm.emit(shl_b_imm(R(B, 1), R(B, 1), n_xy.bit_length() - 1), nop(3))
        else:
          asm.emit(mul_u24_imm(R(B, 1), R(B, 1), n_xy), nop(3))
      asm.emit(add_s_reg(R(B, 1), R(B, 1), R(B, 0)), nop(3), shl_b_imm(R(B, 1), R(B, 1), stride_sh), nop(5))
    else:
      if (slot_stride & (slot_stride - 1)) == 0:
        asm.emit(shl_b_imm(R(B, 1), R(B, 1), slot_stride.bit_length() - 1), nop(3))
      else:
        asm.emit(mul_u24_imm(R(B, 1), R(B, 1), slot_stride), nop(3))
      asm.emit(shl_b_imm(R(B, 2), R(B, 0), stride_sh), nop(3), add_s_reg(R(B, 1), R(B, 1), R(B, 2)), nop(5))
    if n_acc == 1:
      asm.emit(stl_u32_2(R(B, 1), R(2, 0)))
    else:
      for vi in range(n_acc // 2):
        asm.emit(stl_u32_4(R(B, 1), R(2 + vi, 0)))
        if vi < (n_acc // 2) - 1:
          asm.emit(add_s_imm(R(B, 1), R(B, 1), 16, ss=True), nop(5))
    # Reconverge at (jp)bar + fence! (p0 is still (lk == 0)!)
    asm.code[br_skip_st_idx] = br_p0(len(asm.code) - br_skip_st_idx)
    asm.emit(bar_jp(), nop(0, ss=True), fence_op(), nop(0, ss=True))

    # Branch 2: if lk != 0 (p0 == 0), skip reduction + epilogue straight to (jp)nop + end!
    br_skip_ep_idx = len(asm.code)
    asm.emit(0)  # placeholder br_not_p0

    # lk == 0 reduces k_idx = 1 .. gk - 1 from __local memory directly into hr4..hr(4 + n_acc - 1)!
    asm.emit(shl_b_imm(R(B, 1), R(B, 0), stride_sh), nop(5))
    if n_acc == 1:
      # 1x4: burst up to 8 ldl_u32_2 into r(B+2)..r(B+5) -> 1 (ss) -> pairwise tree add into hr4!
      rem_k = gk - 1
      while rem_k > 0:
        chunk = min(8, rem_k)
        for ci in range(chunk):
          dst_r = R(B + 2 + (ci // 2), (ci % 2) * 2)
          asm.emit(ldl_u32_2(dst_r, R(B, 1)))
          if ci < chunk - 1 or rem_k > chunk:
            asm.add_imm(R(B, 1), R(B, 1), slot_stride, tmp=R(B, 2), ss=True)
            asm.emit(nop(5))
        asm.emit(nop(0, ss=True))
        # Pairwise reduce loaded half4s (hr_base .. hr_base + chunk - 1) into hr4 with >=8-cycle spacing!
        hrs = [2 * (B + 2) + ci for ci in range(chunk)]
        while len(hrs) > 1:
          nxt: list[int] = []
          for pi in range(0, len(hrs) - 1, 2):
            asm.emit(add_f16_rpt3(R(hrs[pi], 0), R(hrs[pi], 0), R(hrs[pi + 1], 0)))
            nxt.append(hrs[pi])
          if len(hrs) % 2 == 1:
            nxt.append(hrs[-1])
          if len(nxt) <= 3:
            asm.emit(nop(3))
          hrs = nxt
        asm.emit(add_f16_rpt3(R(acc_lo_hr, 0), R(acc_lo_hr, 0), R(hrs[0], 0)), nop(5))
        rem_k -= chunk
    elif n_acc == 2:
      # 1x8: burst up to 4 ldl_u32_4 into r(B+2)..r(B+5) -> 1 (ss) -> add into hr4, hr5!
      rem_k = gk - 1
      while rem_k > 0:
        chunk = min(4, rem_k)
        for ci in range(chunk):
          asm.emit(ldl_u32_4(R(B + 2 + ci, 0), R(B, 1)))
          if ci < chunk - 1 or rem_k > chunk:
            asm.add_imm(R(B, 1), R(B, 1), slot_stride, tmp=R(B, 2), ss=True)
            asm.emit(nop(5))
        asm.emit(nop(0, ss=True))
        for ci in range(chunk):
          h0 = 2 * (B + 2 + ci)
          asm.emit(
            add_f16_rpt3(R(acc_lo_hr, 0), R(acc_lo_hr, 0), R(h0, 0)),
            add_f16_rpt3(R(acc_hi_hr, 0), R(acc_hi_hr, 0), R(h0 + 1, 0)),
            nop(2),
          )
        rem_k -= chunk
      asm.emit(nop(5))
    else:
      # 4x4 (2 vec4s) or 4x8 (4 vec4s): burst all ldl_u32_4 with immediate byte offsets -> ONE (ss) -> add!
      n_vec4 = n_acc // 2
      for ki in range(gk - 1):
        for vi in range(n_vec4):
          asm.emit(ldl_u32_4(R(B + 2 + vi, 0), R(B, 1), vi * 16))
        asm.emit(nop(0, ss=True))
        h_base = 2 * (B + 2)
        for ai in range(n_acc):
          asm.emit(add_f16_rpt3(R(acc_lo_hr + ai, 0), R(acc_lo_hr + ai, 0), R(h_base + ai, 0)))
        if ki < gk - 2:
          asm.add_imm(R(B, 1), R(B, 1), slot_stride, tmp=R(B, 2))
          asm.emit(nop(5))
      asm.emit(nop(5))

  # Pre-analyze all writes: collect referenced reads, count read reuse across writes,
  # and group writes by their reusable read tuple (e.g. all lo rows sharing bias_lo, then all hi rows sharing bias_hi!)
  wr_meta: list[
    tuple[
      _ImgWrite,
      set[int],
      set[str],
      list[tuple[tuple[str, ...], int]],
      tuple[_VNode, tuple[int, int]] | None,
    ]
  ] = []
  rd_use_count: dict[str, int] = {}
  for wr in spec.writes:
    needed_bufs: set[int] = set()
    needed_reads: set[str] = set()
    for lane_ast in wr.lane_asts:
      _collect_refs(lane_ast, spec.ep_float_defs, needed_bufs, needed_reads)
    vmatch = _match_vec4_write(wr.lane_asts, spec.ep_float_defs, spec.buf_map)
    if vmatch is not None:
      v_normal_rds, v_gathers = _collect_vnode_reads(vmatch[0])
      if len(v_normal_rds) + len(v_gathers) > 3:
        raise ValueError(f"Too many epilogue vec4 read slots per write: {len(v_normal_rds)}+{len(v_gathers)}")
      normal_rds = v_normal_rds
    else:
      v_gathers = []
      if len(needed_reads) > 3:
        raise ValueError(f"Too many epilogue reads per write: {len(needed_reads)}")
      normal_rds = needed_reads
    for rn in normal_rds:
      rd_use_count[rn] = rd_use_count.get(rn, 0) + 1
    wr_meta.append((wr, needed_bufs, normal_rds, v_gathers, vmatch))

  # Sort writes by (shared normal reads, gather read tuple, gather lane, row) so BOTH bias/scale AND
  # 4-row transposed residual gathers stay cached across consecutive writes!
  def _wr_sort_key(
    item: tuple[_ImgWrite, set[int], set[str], list[tuple[tuple[str, ...], int]], Any],
  ) -> tuple[tuple[str, ...], tuple[str, ...], int, int]:
    _, _, rds, vg, vm = item
    shared = tuple(sorted(rn for rn in rds if rd_use_count.get(rn, 0) > 1))
    g_names = vg[0][0] if len(vg) == 1 else ()
    g_lane = vg[0][1] if len(vg) == 1 else 0
    rr_ord = vm[1][0] if vm is not None else 0
    return (shared, g_names, g_lane, rr_ord)

  wr_meta.sort(key=_wr_sort_key)

  def _step_wr_coord(wr: _ImgWrite, prev: _ImgWrite | None, live_vregs: set[int]) -> None:
    ox_dx = _const_diff(wr.x_ast, prev.x_ast, spec.dims) if prev is not None else None
    oy_dy = _const_diff(wr.y_ast, prev.y_ast, spec.dims) if prev is not None else None
    if ox_dx is not None and oy_dy is not None:
      if ox_dx != 0:
        asm.add_imm(R(crd_r, 0), R(crd_r, 0), ox_dx, tmp=R(0, 2))
      if oy_dy != 0:
        asm.add_imm(R(crd_r, 1), R(crd_r, 1), oy_dy, tmp=R(1, 3))
    else:
      free_int_v = [r for r in (B + 0, B + 2, B + 3, B + 4, B + 5) if r not in live_vregs]
      int_temps = [R(0, 2), R(1, 3), R(crd_r, 2), R(crd_r, 3)] + [R(r, c) for r in free_int_v for c in range(4)]
      asm.eval_int(wr.x_ast, R(crd_r, 0), ep_id_regs, int_temps)
      asm.eval_int(wr.y_ast, R(crd_r, 1), ep_id_regs, int_temps)

  def _emit_4_img_coords(rds: list[_ImgRead], live_vregs: set[int]) -> None:
    """Compute up to 4 image read (x, y) coords into B+0.xy, B+0.zw, B+2.xy, B+2.zw incrementally (zero (ss)!)."""
    dsts = [R(B + 0, 0), R(B + 0, 2), R(B + 2, 0), R(B + 2, 2)]
    base_rd = rds[0]
    free_int_v = [r for r in (B + 3, B + 4, B + 5) if r not in live_vregs]
    t0 = [R(0, 2), R(1, 3), R(crd_r, 2), R(crd_r, 3)] + [R(r, c) for r in free_int_v for c in range(4)] + [
      R(B + 2, c) for c in range(4)
    ]
    asm.eval_int(base_rd.x_ast, dsts[0], ep_id_regs, t0)
    asm.eval_int(base_rd.y_ast, dsts[0] + 1, ep_id_regs, t0)
    asm.emit(nop(5))
    for idx in range(1, len(rds)):
      rd = rds[idx]
      dx = _const_diff(rd.x_ast, base_rd.x_ast, spec.dims)
      dy = _const_diff(rd.y_ast, base_rd.y_ast, spec.dims)
      if dx is not None and dy is not None:
        asm.add_imm(dsts[idx], dsts[0], dx, tmp=R(0, 2))
        asm.add_imm(dsts[idx] + 1, dsts[0] + 1, dy, tmp=R(1, 3))
      else:
        ti = [R(0, 2), R(1, 3), R(crd_r, 2), R(crd_r, 3)] + [R(r, c) for r in free_int_v for c in range(4)]
        asm.eval_int(rd.x_ast, dsts[idx], ep_id_regs, ti)
        asm.eval_int(rd.y_ast, dsts[idx] + 1, ep_id_regs, ti)
    asm.emit(nop(5))

  # Fast path A: cached `isam_f16` `rd_gather` epilogue (e.g. FastViT fc2: cuts 32 (sy) -> 4 (sy), 1781 -> ~480 insns!)
  hr_gather_done = False
  if any(vg for _, _, _, vg, _ in wr_meta) and all(
    vm is not None and len(vg) == 1 and len(rds) <= 2 for _, _, rds, vg, vm in wr_meta
  ):
    ep_start_len = len(asm.code)
    cached_hr: dict[str, int] = {}  # rname -> hr index in [2*(B+3), 2*(B+3)+1]
    loaded_g: tuple[str, ...] | None = None
    g_hrs = (2 * (B + 4), 2 * (B + 4) + 1, 2 * (B + 5), 2 * (B + 5) + 1)
    prev_wr_g: _ImgWrite | None = None
    ok_g = True
    for wr, _, needed_reads, v_gathers, vmatch in wr_meta:
      assert vmatch is not None
      vroot, (rr, hn) = vmatch
      g_names, g_lane = v_gathers[0]
      live_v = {B + 3} if cached_hr else set()
      if loaded_g is not None:
        live_v |= {B + 4, B + 5}
      _step_wr_coord(wr, prev_wr_g, live_v)
      prev_wr_g = wr

      # Evict stale cached shared reads (bias/scale) and load new ones via isam_f16 into B+3 (2 half4 slots)
      for rn in list(cached_hr):
        if rn not in needed_reads:
          del cached_hr[rn]
      to_load = [rn for rn in sorted(needed_reads) if rn not in cached_hr]
      if to_load:
        used_hrs = set(cached_hr.values())
        free_hrs = [h for h in (2 * (B + 3), 2 * (B + 3) + 1) if h not in used_hrs]
        rds_obj = [spec.ep_reads[rn] for rn in to_load]
        _emit_4_img_coords(rds_obj, {B + 3, B + 4, B + 5})
        cdsts = [R(B + 0, 0), R(B + 0, 2)]
        for ci, (rn, rd_o) in enumerate(zip(to_load, rds_obj, strict=True)):
          hslot = free_hrs[ci]
          asm.emit(isam_f16(R(hslot, 0), cdsts[ci], rd_o.tex_idx))
          cached_hr[rn] = hslot
        asm.emit(nop(0, sy=True))

      # Load 4-read transposed gather tuple ONCE per 4 rows into B+4, B+5 via 1 burst of 4 isam_f16 -> 1 (sy)!
      if g_names != loaded_g:
        g_objs = [spec.ep_reads[gn] for gn in g_names]
        _emit_4_img_coords(g_objs, {B + 3})
        cdsts = [R(B + 0, 0), R(B + 0, 2), R(B + 2, 0), R(B + 2, 2)]
        for gi, g_o in enumerate(g_objs):
          asm.emit(isam_f16(R(g_hrs[gi], 0), cdsts[gi], g_o.tex_idx))
        asm.emit(nop(0, sy=True))
        loaded_g = g_names

      src_hr = (acc_lo_hr if hn == 0 else acc_hi_hr) + rr
      asm.emit(cov_f16f32(R(acc_f32_r, 0), R(src_hr, 0), rpt=3), nop(3))
      if not _emit_hr_gather_dag(asm, vroot, acc_f32_r, out_r, cached_hr, {(g_names, g_lane): g_hrs}):
        ok_g = False
        break
      asm.emit(nop(5, ss=True), stib_f32_4(R(acc_f32_r, 0), R(crd_r, 0), 0), nop(0, ss=True))
    if ok_g:
      hr_gather_done = True
    else:
      del asm.code[ep_start_len:]

  # Cache of currently loaded reusable ep_reads: rname -> vec4_reg_idx (in B+3..B+5)
  cached_rds: dict[str, int] = {}
  prev_wr: _ImgWrite | None = None

  wi = 0
  while not hr_gather_done and wi < len(wr_meta):
    # Fast path B: batch 4 consecutive simple `acc + unique_bias` writes (e.g. Q@K^T mask add: 4x fewer (sy) stalls!)
    if not cached_rds and wi + 4 <= len(wr_meta):
      grp = wr_meta[wi : wi + 4]
      def _is_simple_add_rd(item: tuple[_ImgWrite, set[int], set[str], Any, Any]) -> str | None:
        _, _, rds, vg, vm = item
        if vg or len(rds) != 1 or vm is None:
          return None
        rn = next(iter(rds))
        if rd_use_count.get(rn, 0) != 1:
          return None
        vr = vm[0]
        if vr.op == "bin" and vr.args[0] == "add":
          lv, rv = vr.args[1], vr.args[2]
          if (lv.op == "acc" and rv.op == "rd") or (lv.op == "rd" and rv.op == "acc"):
            return rn
        return None
      rns = [_is_simple_add_rd(it) for it in grp]
      if all(rn is not None for rn in rns):
        b_hrs = (2 * (B + 4), 2 * (B + 4) + 1, 2 * (B + 5), 2 * (B + 5) + 1)
        g_objs = [spec.ep_reads[rn] for rn in rns]  # type: ignore[index]
        _emit_4_img_coords(g_objs, set())
        cdsts = [R(B + 0, 0), R(B + 0, 2), R(B + 2, 0), R(B + 2, 2)]
        for gi, g_o in enumerate(g_objs):
          asm.emit(isam_f16(R(b_hrs[gi], 0), cdsts[gi], g_o.tex_idx))
        asm.emit(nop(0, sy=True))
        for gi, (wr_g, _, _, _, vm_g) in enumerate(grp):
          assert vm_g is not None
          rr_g, hn_g = vm_g[1]
          _step_wr_coord(wr_g, prev_wr, {B + 4, B + 5})
          prev_wr = wr_g
          src_hr = (acc_lo_hr if hn_g == 0 else acc_hi_hr) + rr_g
          asm.emit(
            cov_f16f32(R(acc_f32_r, 0), R(src_hr, 0), rpt=3),
            cov_f16f32(R(out_r, 0), R(b_hrs[gi], 0), rpt=3),
            nop(3),
            add_f32_vec4(R(acc_f32_r, 0), R(acc_f32_r, 0), R(out_r, 0), s1_vec=True),
            nop(5, ss=True),
            stib_f32_4(R(acc_f32_r, 0), R(crd_r, 0), 0),
            nop(0, ss=True),
          )
        wi += 4
        continue

    wr, needed_bufs, needed_reads, v_gathers, vmatch = wr_meta[wi]
    wi += 1
    _step_wr_coord(wr, prev_wr, set(cached_rds.values()))
    prev_wr = wr

    # Evict cached reads no longer needed by this write (or any future write)
    for rn in list(cached_rds):
      if rn not in needed_reads:
        del cached_rds[rn]

    # Allocate vec4 slots (B+3..B+5) for any needed_reads not yet cached
    rd_list = sorted(needed_reads)
    rd_vregs: dict[Any, int] = {}
    used_slots = set(cached_rds.values())
    issued_any = False
    for rname in rd_list:
      if rname in cached_rds:
        rd_vregs[rname] = cached_rds[rname]
        continue
      dst_v = next(s for s in (B + 3, B + 4, B + 5) if s not in used_slots)
      used_slots.add(dst_v)
      rd_vregs[rname] = dst_v
      rd = spec.ep_reads[rname]
      c_temps = [R(0, 2), R(1, 3)] + [
        R(r, c) for r in (B + 0, B + 2, B + 3, B + 4, B + 5) if r not in used_slots or r == dst_v for c in range(4)
      ]
      asm.eval_int(rd.x_ast, R(crd_r, 2), ep_id_regs, c_temps)
      asm.eval_int(rd.y_ast, R(crd_r, 3), ep_id_regs, c_temps)
      asm.emit(nop(5), isam_f32(R(dst_v, 0), R(crd_r, 2), rd.tex_idx), nop(0, ss=True))
      issued_any = True
      if rd_use_count.get(rname, 0) > 1:
        cached_rds[rname] = dst_v
    if issued_any:
      asm.emit(nop(0, sy=True))

    # Materialize any transposed 4-read gathers `(r0.k, r1.k, r2.k, r3.k)` into 1 vec4 slot using free B+0, B+2!
    for gk in v_gathers:
      g_names, g_lane = gk
      dst_v = next(s for s in (B + 3, B + 4, B + 5) if s not in used_slots)
      used_slots.add(dst_v)
      rd_vregs[gk] = dst_v
      for pair_i in (0, 2):
        rd0 = spec.ep_reads[g_names[pair_i]]
        rd1 = spec.ep_reads[g_names[pair_i + 1]]
        t0 = [R(0, 2), R(1, 3)] + [R(r, c) for r in (B + 0, B + 2) for c in range(4)]
        asm.eval_int(rd0.x_ast, R(crd_r, 2), ep_id_regs, t0)
        asm.eval_int(rd0.y_ast, R(crd_r, 3), ep_id_regs, t0)
        asm.emit(nop(5), isam_f32(R(B + 0, 0), R(crd_r, 2), rd0.tex_idx), nop(0, ss=True))
        t1 = [R(0, 2), R(1, 3)] + [R(B + 2, c) for c in range(4)]
        asm.eval_int(rd1.x_ast, R(crd_r, 2), ep_id_regs, t1)
        asm.eval_int(rd1.y_ast, R(crd_r, 3), ep_id_regs, t1)
        asm.emit(
          nop(5),
          isam_f32(R(B + 2, 0), R(crd_r, 2), rd1.tex_idx),
          nop(0, sy=True, ss=True),
          mov_f32(R(dst_v, pair_i), R(B + 0, g_lane)),
          mov_f32(R(dst_v, pair_i + 1), R(B + 2, g_lane)),
        )
      asm.emit(nop(3))

    # Fast path: vectorized (rpt3) epilogue!
    vec_ok = False
    clobbered_crd = False
    if vmatch is not None:
      vroot, (rr, hn) = vmatch
      src_hr = (acc_lo_hr if hn == 0 else acc_hi_hr) + rr
      asm.emit(cov_f16f32(R(acc_f32_r, 0), R(src_hr, 0), rpt=3), nop(3))
      # First try keeping reusable cached_rds preserved across writes!
      preserve = set(cached_rds.values())
      free_v = [r for r in (B + 0, B + 3, B + 4, B + 5) if r not in used_slots]
      if B + 0 not in free_v:
        free_v.insert(0, B + 0)
      vec_ok = _emit_vec4_dag(asm, vroot, out_r, acc_f32_r, rd_vregs, free_v, preserve)
      if not vec_ok and preserve:
        # Complex epilogue (e.g. erf-GELU) needs more vec4 regs: allow recycling cached_rds after use!
        vec_ok = _emit_vec4_dag(asm, vroot, out_r, acc_f32_r, rd_vregs, free_v, set())
        if vec_ok:
          cached_rds.clear()
      if not vec_ok:
        # Still tight (6 live vec4s): also lend `crd_r` (B+1) and recompute (ox, oy) right before stib!
        vec_ok = _emit_vec4_dag(asm, vroot, out_r, acc_f32_r, rd_vregs, free_v + [crd_r], set())
        if vec_ok:
          cached_rds.clear()
          clobbered_crd = True
      if vec_ok:
        if clobbered_crd:
          # Recompute (ox, oy) into r(crd_r).xy without clobbering r(out_r)
          c_temps = [R(0, 2), R(1, 3), R(crd_r, 2), R(crd_r, 3)] + [
            R(r, c) for r in (B + 2, B + 3, B + 4, B + 5) for c in range(4)
          ]
          asm.eval_int(wr.x_ast, R(crd_r, 0), ep_id_regs, c_temps)
          asm.eval_int(wr.y_ast, R(crd_r, 1), ep_id_regs, c_temps)
        asm.emit(nop(5, ss=True), stib_f32_4(R(out_r, 0), R(crd_r, 0), 0), nop(0, ss=True))

    if not vec_ok:
      # Fallback: general scalar epilogue (evicts cache because scalar f_temps may reuse B+3..B+5)
      cached_rds.clear()
      hr_groups = {(spec.buf_map[bi][0], spec.buf_map[bi][1]) for bi in needed_bufs}
      acc_regs: dict[int, int] = {}
      if len(hr_groups) == 1:
        rr, hn = next(iter(hr_groups))
        src_hr = (acc_lo_hr if hn == 0 else acc_hi_hr) + rr
        asm.emit(cov_f16f32(R(acc_f32_r, 0), R(src_hr, 0), rpt=3), nop(4))
        for bi in needed_bufs:
          acc_regs[bi] = R(acc_f32_r, spec.buf_map[bi][2])
      else:
        if len(needed_bufs) > 4:
          raise ValueError("Write references >4 distinct accumulators across multiple half4s")
        for si, bi in enumerate(sorted(needed_bufs)):
          rr, hn, ln = spec.buf_map[bi]
          src_hr = (acc_lo_hr if hn == 0 else acc_hi_hr) + rr
          asm.emit(cov_f16f32(R(acc_f32_r, si), R(src_hr, ln), rpt=0))
          acc_regs[bi] = R(acc_f32_r, si)
        asm.emit(nop(4))

      rd_regs = {rn: R(vr, 0) for rn, vr in rd_vregs.items()}
      free_r = [r for r in (B + 3, B + 4, B + 5) if r not in rd_vregs.values()]
      f_temps = [R(r, c) for r in free_r for c in range(4)] + [R(crd_r, 2), R(crd_r, 3), R(0, 2), R(1, 3)]
      for li, lane_ast in enumerate(wr.lane_asts):
        counts: dict[str, int] = {}
        _count_fdef_uses(lane_ast, spec.ep_float_defs, counts)
        topo = [nm for nm in _fdef_topo_order(lane_ast, spec.ep_float_defs) if counts.get(nm, 0) > 1]
        cse: dict[str, int] = {}
        rem_temps = list(f_temps)
        for nm in topo:
          if len(rem_temps) <= 5:
            break
          t_reg = rem_temps.pop(0)
          asm.eval_f32(spec.ep_float_defs[nm], t_reg, acc_regs, rd_regs, spec.ep_float_defs, rem_temps, cse)
          asm.emit(nop(3))
          cse[nm] = t_reg
        asm.eval_f32(lane_ast, R(out_r, li), acc_regs, rd_regs, spec.ep_float_defs, rem_temps, cse)
      asm.emit(nop(5, ss=True), stib_f32_4(R(out_r, 0), R(crd_r, 0), 0), nop(0, ss=True))

  asm.emit(nop(0, sy=True))
  if br_skip_ep_idx is not None:
    asm.code[br_skip_ep_idx] = br_not_p0(len(asm.code) - br_skip_ep_idx)
    asm.emit(nop_jp())
  asm.emit(end_op())
  return asm.code, fregs, hregs, shmem_bytes


# ---------------------------------------------------------------------------
# Binary patching entry point
# ---------------------------------------------------------------------------

def _read_u32(lib: bytes | bytearray, off: int) -> int:
  return struct.unpack_from("<I", lib, off)[0]


def try_compile_a6xx_gemm(src: str, lib: bytes) -> bytes | None:
  """Attempt to replace `lib`'s shader code with our THREAD128+MERGEDREGS A6xx GEMM binary.

  Returns patched `bytes` (tagged with `A6XX_T128_MERG_MAGIC`), or `None` to keep `libCB` output.
  """
  spec = _parse_kernel(src)
  if spec is None:
    return None
  try:
    insns, fregs, hregs, shmem_bytes = _assemble_gemm(spec)
  except Exception:
    return None

  ofs = _read_u32(lib, 0xC0)
  sz = _read_u32(lib, 0x100)
  rdo = _read_u32(lib, 0x34)
  ido = _read_u32(lib, 0x110)

  code_bytes = struct.pack(f"<{len(insns)}Q", *insns)
  b = bytearray(lib)
  if len(code_bytes) <= sz:
    pad_n = (sz - len(code_bytes)) // 8
    b[ofs : ofs + sz] = code_bytes + struct.pack(f"<{pad_n}Q", *([end_op()] * pad_n))
  else:
    # Splice in-place at `ofs` (keeping 0xC0 image_offset identical so cdoff constant scan stays valid!)
    # and shift `ido` (0x110, which sits right after ofs+sz) by `new_sz - sz`.
    new_sz = (len(code_bytes) + 127) & ~127
    pad_n = (new_sz - len(code_bytes)) // 8
    padded = code_bytes + struct.pack(f"<{pad_n}Q", *([end_op()] * pad_n))
    b[ofs : ofs + sz] = padded
    delta = new_sz - sz
    struct.pack_into("<I", b, 0x100, new_sz)
    ido += delta
    struct.pack_into("<I", b, 0x110, ido)

  # Update register footprints, shmem size, reset prg_offset=0, ensure branchstack >= 4 (word is 2*brnchstck)
  struct.pack_into("<I", b, rdo + 0x14, fregs)
  struct.pack_into("<I", b, rdo + 0x18, hregs)
  struct.pack_into("<I", b, ido + 0xC4, 0)
  if shmem_bytes > 0:
    struct.pack_into("<I", b, ido + 0xD8, shmem_bytes)
  min_bs = 8 if spec.splitk_lidx is not None else 4
  if _read_u32(b, ido + 0x108) < min_bs:
    struct.pack_into("<I", b, ido + 0x108, min_bs)

  # Append magic trailer so QCOMProgramData._parse_lib activates THREAD128 + MERGEDREGS
  # (never overlaps code section because QCOMProgramData slices lib[ofs : ofs + sz]!)
  b.extend(A6XX_T128_MERG_MAGIC)
  return bytes(b)
