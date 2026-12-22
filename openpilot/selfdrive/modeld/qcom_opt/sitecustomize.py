import os
import re
from typing import Any, cast

if os.environ.get("OPENPILOT_QCOM_OPT") == "1":
  import tinygrad.codegen.late.coalesce as coal
  import tinygrad.codegen.opt.heuristic as heur
  import tinygrad.runtime.ops_qcom as ops_qcom
  import tinygrad.runtime.support.compiler_qcom as compiler_qcom
  from tinygrad.codegen.opt import KernelOptError, Opt, OptOps
  from tinygrad.codegen.opt.postrange import Scheduler
  from tinygrad.helpers import IMAGE, prod
  from tinygrad.uop.ops import AxisType, Ops, UOp

  from a6xx_gemm import A6XX_T128_MERG_MAGIC, try_compile_a6xx_gemm

  _orig_heur = heur.hand_coded_optimizations

  def _strip_locals(k: Scheduler, res: Scheduler) -> Scheduler:
    kt = k.copy()
    for opt in res.applied_opts:
      if opt.op is OptOps.SPLIT and isinstance(opt.arg, tuple) and opt.arg[1] is AxisType.LOCAL:
        continue
      kt.apply_opt(opt)
    return kt

  def _const_gaxes(kt: Scheduler) -> list[int]:
    return [a for a in kt.axes_of(AxisType.GLOBAL, AxisType.WEAK, reduce=False) if kt.rngs[a].src[0].op is Ops.CONST]

  def _unwrap_index(u: UOp) -> UOp | None:
    while True:
      if u.op in (Ops.CAST, Ops.LOAD, Ops.BITCAST):
        u = u.src[0]
      elif u.op is Ops.WHERE and len(u.src) == 3:
        if u.src[2].op is Ops.CONST and u.src[2].val == 0:
          u = u.src[1]
        elif u.src[1].op is Ops.CONST and u.src[1].val == 0:
          u = u.src[2]
        else:
          return None
      else:
        break
    return u if u.op is Ops.INDEX else None

  def _split_into_factors(target: int, szs: list[int]) -> list[int] | None:
    """Factor `target` greedily across `szs` (innermost first), returning per-axis local factors."""
    from math import gcd

    rem = target
    out = [1] * len(szs)
    for i in range(len(szs) - 1, -1, -1):
      g = gcd(rem, szs[i])
      if g > 1:
        out[i] = g
        rem //= g
    return out if rem == 1 else None

  def _pick_gemm_locals(
    m_szs: list[int],
    n_szs: list[int],
    cand_pairs: list[tuple[int, int]],
    single_n_dim: bool = False,
    single_m_dim: bool = False,
  ) -> tuple[list[int], list[int]] | None:
    """Pick per-axis local splits for M axes (`m_szs`, innermost last) and N axes (`n_szs`, innermost last)
    matching the first feasible `(ln, lm)` in `cand_pairs` whose packed lidx bit width fits in 8 bits
    (max 3 local dims total, never splitting batch axes into LOCAL)."""
    for ln, lm in cand_pairs:
      if single_n_dim:
        if n_szs[-1] % ln != 0:
          continue
        n_fac = [1] * (len(n_szs) - 1) + [ln]
      else:
        n_fac = _split_into_factors(ln, n_szs)
        if n_fac is None:
          continue
      if single_m_dim:
        if m_szs[-1] % lm != 0:
          continue
        m_fac = [1] * (len(m_szs) - 1) + [lm]
      else:
        m_fac = _split_into_factors(lm, m_szs)
        if m_fac is None:
          continue
      all_l = [f for f in n_fac + m_fac if f > 1]
      if len(all_l) > 3:
        continue
      if sum((f - 1).bit_length() for f in all_l) > 8:
        continue
      return m_fac, n_fac
    return None

  def _inner_div_factor(rng: UOp, idx_uop: UOp) -> int | None:
    """If every occurrence of `rng` inside `idx_uop` is directly under `DIV(rng, const_D)` or `SHR(rng, const_S)`
    (same D >= 4), return D (meaning the inner D values of `rng` do not affect this index, e.g. merged `head*N4`)."""
    divs: set[int] = set()
    for u in idx_uop.toposort():
      if rng in u.src:
        if u.op in (Ops.DIV, Ops.TRUNCDIV) and u.src[0] is rng and u.src[1].op is Ops.CONST and isinstance(u.src[1].val, int):
          divs.add(int(u.src[1].val))
        elif u.op is Ops.SHR and u.src[0] is rng and u.src[1].op is Ops.CONST and isinstance(u.src[1].val, int):
          divs.add(1 << int(u.src[1].val))
        else:
          return None
    if len(divs) == 1:
      d = next(iter(divs))
      if d >= 4 and d % 2 == 0:
        return d
    return None

  def _try_a6xx_gemm_tile(k: Scheduler) -> Scheduler | None:
    """Detect outer-product 2D image2d_t GEMM / 1x1-Conv / Attn@V kernels and tile for A6xx T128+MERGEDREGS."""
    if os.environ.get("OPENPILOT_A6XX_GEMM", "1") == "0" or not IMAGE:
      return None
    if k.reduceop is None or k.reduceop.arg[0] is not Ops.ADD:
      return None
    # All buffers must be valid 2D images (no __global pointer args)
    if not all(coal.image_valid_dims(b.src[0].dtype, b.src[0].max_numel(), k.ren.target.arch) for b in k.bufs):
      return None

    # Identify A and B operands of the reduce MUL BEFORE applying IMAGE float4 upcasts,
    # so transposed epilogue/residual buffers (e.g. FastViT fc2's (C,H,W) residual) don't upcast M!
    red_in0 = k.reduceop.src[0]
    while red_in0.op is Ops.CAST:
      red_in0 = red_in0.src[0]
    if red_in0.op is not Ops.MUL:
      return None
    i0_pre, i1_pre = _unwrap_index(red_in0.src[0]), _unwrap_index(red_in0.src[1])
    if i0_pre is None or i1_pre is None:
      return None
    core_bufs = {k.bufs[0].src[0], i0_pre.src[0], i1_pre.src[0]}

    # Apply standard IMAGE float4 upcasts: only skip non-core transposed residuals when K4 will be >= 64
    # (for K4 < 64, 4-read transposed epilogue gather overhead outweighs GEMM savings!).
    kt = k.copy()
    for bi, buf in enumerate(kt.bufs):
      if buf.src[0] not in core_bufs:
        continue
      idx = kt.bufs[bi].src[1]
      u4 = [
        kt.rngs.index(c)
        for c in idx.get_idx().split_uop(Ops.ADD)
        if c.op is Ops.RANGE and (c.vmax + 1) % 4 == 0 and c not in idx.get_valid().backward_slice
      ]
      if u4 and (ax := u4[0]) in kt.upcastable_dims(reduce=None):
        try:
          kt.apply_opt(Opt(OptOps.SPLIT, ax, (4, AxisType.UPCAST)))
        except KernelOptError:
          return None

    # Must have 1..3 remaining reduce axes (16 <= K4_tot <= 1024), 1 reduce upcast (size 4), and 1 output upcast (size 4)
    rdims = kt.axes_of(AxisType.WEAK, reduce=True)
    rup = kt.axes_of(AxisType.UPCAST, reduce=True)
    oup = kt.axes_of(AxisType.UPCAST, reduce=False)
    if not (1 <= len(rdims) <= 3) or len(rup) != 1 or len(oup) != 1:
      return None
    if int(kt.full_shape[rup[0]]) != 4 or int(kt.full_shape[oup[0]]) != 4:
      return None
    k4 = prod(int(kt.full_shape[r]) for r in rdims)
    if not (16 <= k4 <= 1024):
      return None

    # Identify A and B operands of the reduce MUL
    red_in = kt.reduceop.src[0]
    while red_in.op is Ops.CAST:
      red_in = red_in.src[0]
    if red_in.op is not Ops.MUL:
      return None
    idx0, idx1 = _unwrap_index(red_in.src[0]), _unwrap_index(red_in.src[1])
    if idx0 is None or idx1 is None:
      return None

    # Reject gated/masked 1-loop GEMMs (multi-loop padded 3x3 convs fold image bounds into CLK_ADDRESS_CLAMP)
    if len(rdims) == 1:
      if any(r in idx0.src[1].get_valid().backward_slice for r in kt.rngs):
        return None
      if any(r in idx1.src[1].get_valid().backward_slice for r in kt.rngs):
        return None

    r_rngs = [kt.rngs[r] for r in rdims]
    k_up_rng = kt.rngs[rup[0]]
    n_up_rng = kt.rngs[oup[0]]
    a_idx_uop, b_idx_uop = idx0.src[1].get_idx(), idx1.src[1].get_idx()
    s0, s1 = a_idx_uop.backward_slice, b_idx_uop.backward_slice

    # Outer product: A has (all r_rngs, k_up_rng) and NOT n_up_rng; B has (all r_rngs, k_up_rng, n_up_rng)
    if not all(rr in s0 and rr in s1 for rr in r_rngs) or k_up_rng not in s0 or k_up_rng not in s1:
      return None
    if n_up_rng in s1 and n_up_rng not in s0:
      a_slice, b_slice = s0, s1
    elif n_up_rng in s0 and n_up_rng not in s1:
      a_idx_uop, b_idx_uop = b_idx_uop, a_idx_uop
      a_slice, b_slice = s1, s0
    else:
      return None

    ga = _const_gaxes(kt)
    m_cands = [a for a in ga if kt.rngs[a] in a_slice and kt.rngs[a] not in b_slice]
    n_cands = [a for a in ga if kt.rngs[a] in b_slice and kt.rngs[a] not in a_slice]

    # Handle merged (batch * N4) axes like Attn@V where A only uses `g // D` while B uses `g`
    n_cap: int | None = None
    if not n_cands:
      for a in reversed(ga):
        if kt.rngs[a] in b_slice and kt.rngs[a] in a_slice:
          d = _inner_div_factor(kt.rngs[a], a_idx_uop)
          if d is not None and int(kt.full_shape[a]) % d == 0:
            n_cands = [a]
            n_cap = d
            break

    if not m_cands or not n_cands:
      return None

    # Pick innermost N axis divisible by 2 (for 8-wide output tile = 2 * float4)
    n_ax = next((a for a in reversed(n_cands) if int(kt.full_shape[a]) % 2 == 0), None)
    if n_ax is None:
      return None

    # Pick innermost M axis divisible by 8 (or 4, or 3 for non-4-aligned spatial convs like 15/45 in DM)
    m_ax = next((a for a in reversed(m_cands) if int(kt.full_shape[a]) % 8 == 0), None)
    if m_ax is None:
      m_ax = next((a for a in reversed(m_cands) if int(kt.full_shape[a]) % 4 == 0), None)
    if m_ax is None:
      m_ax = next((a for a in reversed(m_cands) if int(kt.full_shape[a]) % 3 == 0), None)
    if m_ax is None:
      return None

    batch_axes = [a for a in ga if a not in m_cands and a not in n_cands]
    batch_tot = prod(int(kt.full_shape[a]) for a in batch_axes) if batch_axes else 1
    if n_cap is not None:
      batch_tot *= int(kt.full_shape[n_ax]) // n_cap

    # Put m_ax last in m_axes and n_ax last in n_axes (innermost first for local splitting)
    m_axes = [a for a in m_cands if a != m_ax] + [m_ax]
    n_axes = [a for a in n_cands if a != n_ax] + [n_ax]
    m_sz = int(kt.full_shape[m_ax])
    n4 = n_cap if n_cap is not None else int(kt.full_shape[n_ax])

    # Balanced 2D local tile preference (verified on Adreno 630 silicon):
    #   - NEVER use l_n >= 64 (L1 texture thrashing) and avoid (32, 4) when (16, 6)/(8, 12)/4x8(16, 8) fit
    #   - Prefer (8, 9) (72t = 1 wave/WG) before (16, 9) (144t = 2 waves with 16-lane tail!)
    #   - Require >= 6 waves for 8x8 (>=3 waves/SP) and >= 8 waves for 4x8 / 3x8 / 4x4 (>=4 waves/SP)!
    balanced_2d = [
      (16, 8), (8, 16), (4, 32),
      (16, 13), (8, 13), (8, 9), (16, 9),
      (16, 6), (16, 12), (8, 12), (4, 26),
      (8, 15), (4, 30), (4, 24), (4, 20), (4, 15),
      (6, 15), (12, 5),
    ]
    fallback_2d = [(32, 4)]

    force_um = int(os.environ.get("OPENPILOT_A6XX_FORCE_UM", "0"))
    chosen: tuple[int, int, list[int], list[int], int] | None = None

    def _try_tile(
      u_m: int, u_n_vec: int, min_waves: int, cands: list[tuple[int, int]], single_n: bool = True
    ) -> tuple[int, int, list[int], list[int], int] | None:
      if m_sz % u_m != 0 or n4 % u_n_vec != 0:
        return None
      m_szs = [int(kt.full_shape[a]) for a in m_axes[:-1]] + [m_sz // u_m]
      n_szs = [int(kt.full_shape[a]) for a in n_axes[:-1]] + [n4 // u_n_vec]
      picked = _pick_gemm_locals(m_szs, n_szs, cands, single_n_dim=single_n, single_m_dim=len(rdims) >= 2)
      if picked is None:
        return None
      m_fac, n_fac = picked
      wg = prod(m_fac) * prod(n_fac)
      total_tiles = batch_tot * prod(m_szs) * prod(n_szs)
      num_wgs = total_tiles // wg
      waves_per_wg = (wg + 127) // 128
      if num_wgs * waves_per_wg < min_waves:
        return None
      return u_m, u_n_vec, m_fac, n_fac, 1

    def _try_splitk_4x8() -> tuple[int, int, list[int], list[int], int] | None:
      """Split-K 4x8 for small-M GEMMs (e.g. 32x512xK, 36x256xK) that would otherwise fall back to 4x4."""
      if len(rdims) != 1 or k4 < 64 or m_sz % 4 != 0 or n4 % 2 != 0:
        return None
      m_szs = [int(kt.full_shape[a]) for a in m_axes[:-1]] + [m_sz // 4]
      n_szs = [int(kt.full_shape[a]) for a in n_axes[:-1]] + [n4 // 2]
      for ln, lm, gk in ((8, 8, 2), (4, 9, 3), (4, 9, 2), (4, 8, 4), (4, 8, 2), (8, 9, 2), (8, 6, 2), (4, 12, 2), (4, 2, 8)):
        if k4 % gk != 0 or k4 // gk < 16 or ln * lm * gk > 128:
          continue
        if (gk - 1) * ln * lm * 64 > 8192:
          continue
        if n_szs[-1] % ln != 0:
          continue
        m_fac = _split_into_factors(lm, m_szs)
        if m_fac is None:
          continue
        n_fac = [1] * (len(n_szs) - 1) + [ln]
        all_l = [f for f in n_fac + m_fac if f > 1] + [gk]
        if len(all_l) > 3 or sum((f - 1).bit_length() for f in all_l) > 8:
          continue
        num_wgs = (batch_tot * prod(m_szs) * prod(n_szs)) // (ln * lm)
        if num_wgs >= 8:
          return 4, 2, m_fac, n_fac, gk
      return None

    if force_um == 8:
      chosen = _try_tile(8, 2, 1, balanced_2d + fallback_2d, True) or _try_tile(8, 2, 1, balanced_2d + fallback_2d, False)
    elif force_um == 4:
      chosen = _try_tile(4, 2, 1, balanced_2d, True) or _try_tile(4, 2, 1, balanced_2d, False)
    elif force_um == 3:
      chosen = _try_tile(3, 2, 1, balanced_2d, True) or _try_tile(3, 2, 1, balanced_2d, False)
    elif force_um == 44:
      chosen = _try_tile(4, 1, 1, balanced_2d, True) or _try_tile(4, 1, 1, balanced_2d, False)
    else:
      min_w8 = 8 if k4 <= 16 else 6
      chosen8 = _try_tile(8, 2, min_w8, balanced_2d, True) or _try_tile(8, 2, min_w8, balanced_2d, False)
      # Silicon-verified on Adreno 630 (104x1024x512): when 8x8 has wg > 128 and <=4 WGs with large K4>=192,
      # 4x8 (8,13) (104t, 16 WGs, 4 waves/SP + SWP) beats 8x8 (16,13) (208t, 4 WGs, no SWP) by ~9%!
      if chosen8 is not None and k4 >= 192:
        wg8 = prod(chosen8[2]) * prod(chosen8[3])
        tot8 = batch_tot * prod([int(kt.full_shape[a]) for a in m_axes[:-1]] + [m_sz // 8]) * prod(
          [int(kt.full_shape[a]) for a in n_axes[:-1]] + [n4 // 2]
        )
        if wg8 > 128 and tot8 // wg8 <= 4:
          c4_1w = _try_tile(4, 2, 8, [p for p in balanced_2d if p[0] * p[1] <= 128], True)
          if c4_1w is not None:
            chosen8 = c4_1w
      chosen4 = _try_tile(4, 2, 8, balanced_2d, True) or _try_tile(4, 2, 8, balanced_2d, False)
      if chosen4 is not None and len(rdims) >= 2 and prod(chosen4[2]) * prod(chosen4[3]) <= 64:
        chosen4 = None
      chosen = (
        chosen8
        or chosen4
        or _try_tile(3, 2, 8, balanced_2d, True)
        or _try_tile(3, 2, 8, balanced_2d, False)
        or _try_tile(8, 2, min_w8, fallback_2d, True)
        or _try_tile(8, 2, min_w8, fallback_2d, False)
        or _try_splitk_4x8()
      )
      if chosen is None and k4 >= 48:
        chosen = _try_tile(4, 1, 8, balanced_2d, True) or _try_tile(4, 1, 8, balanced_2d, False)

    if chosen is None:
      return None

    u_m, u_n_vec, m_fac, n_fac, gk = chosen
    m_rngs = [kt.rngs[a] for a in m_axes]
    n_rngs = [kt.rngs[a] for a in n_axes]

    try:
      if u_n_vec > 1:
        n_rngs[-1] = kt.apply_opt(Opt(OptOps.SPLIT, kt.rngs.index(n_rngs[-1]), (u_n_vec, AxisType.UPCAST)))[0]
      m_rngs[-1] = kt.apply_opt(Opt(OptOps.SPLIT, kt.rngs.index(m_rngs[-1]), (u_m, AxisType.UPCAST)))[0]
      # Apply N locals first (innermost -> lidx0), then M locals (-> lidx1), then Split-K (-> lidx2)
      for rng, fac in reversed(list(zip(n_rngs, n_fac, strict=True))):
        if fac > 1:
          kt.apply_opt(Opt(OptOps.SPLIT, kt.rngs.index(rng), (fac, AxisType.LOCAL)))
      for rng, fac in reversed(list(zip(m_rngs, m_fac, strict=True))):
        if fac > 1:
          kt.apply_opt(Opt(OptOps.SPLIT, kt.rngs.index(rng), (fac, AxisType.LOCAL)))
      if gk > 1:
        r0 = kt.axes_of(AxisType.WEAK, reduce=True)[0]
        kt.apply_opt(Opt(OptOps.SPLIT, r0, (gk, AxisType.LOCAL, True)))
      return kt
    except KernelOptError:
      return None

  def _try_a6xx_gemv_tile(k: Scheduler) -> Scheduler | None:
    """Detect B=1 image2d_t GEMV kernels (1xK @ KxN) and tile K-first for A6xx T128+MERGEDREGS 1x4 dot-product."""
    if os.environ.get("OPENPILOT_A6XX_GEMM", "1") == "0" or not IMAGE:
      return None
    if k.reduceop is None or k.reduceop.arg[0] is not Ops.ADD:
      return None
    if not all(coal.image_valid_dims(b.src[0].dtype, b.src[0].max_numel(), k.ren.target.arch) for b in k.bufs):
      return None
    red_in0 = k.reduceop.src[0]
    while red_in0.op is Ops.CAST:
      red_in0 = red_in0.src[0]
    if red_in0.op is not Ops.MUL:
      return None
    i0_pre, i1_pre = _unwrap_index(red_in0.src[0]), _unwrap_index(red_in0.src[1])
    if i0_pre is None or i1_pre is None:
      return None
    core_bufs = {k.bufs[0].src[0], i0_pre.src[0], i1_pre.src[0]}

    kt = k.copy()
    for bi, buf in enumerate(kt.bufs):
      if buf.src[0] not in core_bufs:
        continue
      idx = kt.bufs[bi].src[1]
      u4 = [
        kt.rngs.index(c)
        for c in idx.get_idx().split_uop(Ops.ADD)
        if c.op is Ops.RANGE and (c.vmax + 1) % 4 == 0 and c not in idx.get_valid().backward_slice
      ]
      if u4 and (ax := u4[0]) in kt.upcastable_dims(reduce=None):
        try:
          kt.apply_opt(Opt(OptOps.SPLIT, ax, (4, AxisType.UPCAST)))
        except KernelOptError:
          return None

    rdims = kt.axes_of(AxisType.WEAK, reduce=True)
    rup = kt.axes_of(AxisType.UPCAST, reduce=True)
    oup = kt.axes_of(AxisType.UPCAST, reduce=False)
    ga = _const_gaxes(kt)
    if len(rdims) != 1 or len(rup) != 1 or len(oup) != 1 or len(ga) not in (1, 2):
      return None
    if int(kt.full_shape[rup[0]]) != 4 or int(kt.full_shape[oup[0]]) != 4:
      return None

    red_in = kt.reduceop.src[0]
    while red_in.op is Ops.CAST:
      red_in = red_in.src[0]
    if red_in.op is not Ops.MUL:
      return None
    idx0, idx1 = _unwrap_index(red_in.src[0]), _unwrap_index(red_in.src[1])
    if idx0 is None or idx1 is None:
      return None
    if any(r in idx0.src[1].get_valid().backward_slice for r in kt.rngs) or any(
      r in idx1.src[1].get_valid().backward_slice for r in kt.rngs
    ):
      return None
    s0, s1 = idx0.src[1].get_idx().backward_slice, idx1.src[1].get_idx().backward_slice
    rax = rdims[0]
    r_rng, k_up, o_up = kt.rngs[rax], kt.rngs[rup[0]], kt.rngs[oup[0]]
    if not (r_rng in s0 and r_rng in s1 and k_up in s0 and k_up in s1):
      return None
    if (o_up in s0) == (o_up in s1):
      return None
    b_slice, a_slice = (s0, s1) if o_up in s0 else (s1, s0)
    if len(ga) == 1:
      oax = ga[0]
    else:
      # Also allow tiny M=2 GEMVs (e.g. 2x512 @ 512x512): M axis stays global (only in A), N4 axis tiled with K-coalesced 1x4
      n_cands = [a for a in ga if kt.rngs[a] in b_slice and kt.rngs[a] not in a_slice]
      m_cands = [a for a in ga if kt.rngs[a] in a_slice and kt.rngs[a] not in b_slice]
      if len(n_cands) != 1 or len(m_cands) != 1 or int(kt.full_shape[m_cands[0]]) != 2:
        return None
      oax = n_cands[0]

    osz, k4 = int(kt.full_shape[oax]), int(kt.full_shape[rax])
    if osz < 64 or osz > 512 or osz % 16 != 0 or k4 < 64 or k4 % 16 != 0:
      return None
    o_rng = kt.rngs[oax]
    if not (o_rng in b_slice and o_rng not in a_slice):
      return None

    # Silicon-verified winners on Adreno 630 (cos=0.999999-1.000000):
    #   K4 >= 192 or K4 % 32 != 0: prefer gk=16 when k4//16 is even (enables 2x K-unroll); else pick an even-unroll gk in (30, 24, 20, 16)
    #   K4 == 128 (K==512):        (gk=32, ln=4) -> 77.1us vs 96us, 44.9us vs 56us (-20%)
    if k4 >= 192 or k4 % 32 != 0:
      if k4 % 16 == 0 and (k4 // 16) % 2 == 0:
        gk = 16
      else:
        gk = next((g for g in (30, 24, 20, 16) if k4 % g == 0 and (k4 // g) >= 2 and (k4 // g) % 2 == 0), 16)
    else:
      gk = 32
    ln = 4
    if k4 % gk != 0 or (k4 // gk) < 2 or osz % ln != 0:
      return None
    try:
      kt.apply_opt(Opt(OptOps.SPLIT, rax, (gk, AxisType.LOCAL, True)))
      kt.apply_opt(Opt(OptOps.SPLIT, oax, (ln, AxisType.LOCAL)))
      return kt
    except KernelOptError:
      return None

  def _qcom_hand_coded_optimizations(k: Scheduler) -> Scheduler:
    if k.ren.target.device != "QCOM":
      return _orig_heur(k)

    # 0) Outer-product 2D image2d_t GEMM / 1x1-Conv / Attn@V -> A6xx THREAD128 + MERGEDREGS 8x8 or 4x8!
    gemm_kt = _try_a6xx_gemm_tile(k)
    if gemm_kt is not None:
      return gemm_kt

    # 0b) B=1 image2d_t GEMV (1xK @ KxN) -> A6xx THREAD128 + MERGEDREGS K-coalesced 1x4 dot-product!
    gemv_kt = _try_a6xx_gemv_tile(k)
    if gemv_kt is not None:
      return gemv_kt

    res = _orig_heur(k.copy())

    # 1) B=1 GEMV (group_for_reduces): fill 128t/256t waves with N on lidx0 and groupK=8 on lidx1.
    if res.group_for_reduces:
      kt = k.copy()
      if IMAGE:
        for bi, buf in enumerate(kt.bufs):
          if coal.image_valid_dims(buf.src[0].dtype, buf.src[0].max_numel(), kt.ren.target.arch):
            idx = kt.bufs[bi].src[1]
            u4 = [kt.rngs.index(c) for c in idx.get_idx().split_uop(Ops.ADD)
                  if c.op is Ops.RANGE and (c.vmax + 1) % 4 == 0 and c not in idx.get_valid().backward_slice]
            if u4 and (ax := u4[0]) in kt.upcastable_dims(reduce=None):
              kt.apply_opt(Opt(OptOps.SPLIT, ax, (4, AxisType.UPCAST)))
      udims = kt.upcastable_dims()
      rdims = kt.axes_of(AxisType.WEAK, reduce=True)
      if len(udims) == 1 and len(rdims) >= 1:
        oax, rax = udims[0], rdims[0]
        osz, rsz = int(kt.full_shape[oax]), int(kt.full_shape[rax])
        is_gemv = any(kt.rngs[oax] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
        if is_gemv and osz >= 32 and osz % 32 == 0 and rsz >= 64 and rsz % 32 == 0:
          try:
            kt.apply_opt(Opt(OptOps.SPLIT, oax, (2, AxisType.UPCAST)))
            rax = kt.axes_of(AxisType.WEAK, reduce=True)[0]
            kt.apply_opt(Opt(OptOps.SPLIT, rax, (4, AxisType.UPCAST)))
            oax = kt.upcastable_dims()[0]
            osz2 = int(kt.full_shape[oax])
            l_n = 32 if (osz2 % 32 == 0 and osz2 >= 64) else (16 if osz2 % 16 == 0 else 8)
            kt.apply_opt(Opt(OptOps.SPLIT, oax, (l_n, AxisType.LOCAL)))
            rax = kt.axes_of(AxisType.WEAK, reduce=True)[0]
            kt.apply_opt(Opt(OptOps.SPLIT, rax, (8, AxisType.LOCAL, True)))
            return kt
          except KernelOptError:
            pass
      # 1b) Row-packed & small-grid reductions (all silicon-verified on Adreno 630):
      #     - Q/K LN (r_sz==16, g_tot>=128): pack 8 rows x grp_k=8 (45.6 -> 24.3us!)
      #     - Fused conv+avgpool (len(rdims)>=2, g_tot>=64, r_sz>=64): pack 8 channels x grp_k=16 (1090 -> 473us, 2.3x!)
      #     - YUV channel mean/var (g_tot<=16, r_sz>=256): grp_k=64 (2x faster)
      #     - Hidden LN 104x512 (g_tot<=128, !=64, r_sz==128): grp_k=32 (11% faster)
      if len(udims) >= 1 and len(rdims) >= 1:
        g_tot = prod(int(kt.full_shape[a]) for a in udims)
        r_big = max(rdims, key=lambda a: int(kt.full_shape[a]))
        r_sz = int(kt.full_shape[r_big])
        pack_pair: tuple[int, int] | None = None
        if len(rdims) == 1 and r_sz == 16 and g_tot >= 128:
          pack_pair = (8, 8)
        elif len(rdims) >= 2 and g_tot >= 64 and g_tot % 8 == 0 and r_sz >= 64 and r_sz % 16 == 0:
          pack_pair = (8, 16)
        elif g_tot <= 16 and r_sz >= 256 and r_sz % 64 == 0:
          pack_pair = (1, 64)
        elif g_tot <= 128 and g_tot != 64 and r_sz == 128 and len(rdims) == 1:
          pack_pair = (1, 32)
        if pack_pair is not None:
          l_out, grp_k = pack_pair
          if r_sz % grp_k == 0:
            try:
              kt2 = _strip_locals(k, res)
              rdims2 = kt2.axes_of(AxisType.WEAK, reduce=True)
              ga2 = _const_gaxes(kt2)
              if rdims2 and ga2:
                rb2 = max(rdims2, key=lambda a: int(kt2.full_shape[a]))
                if int(kt2.full_shape[rb2]) % grp_k == 0:
                  kt2.apply_opt(Opt(OptOps.SPLIT, rb2, (grp_k, AxisType.LOCAL, True)))
                  if l_out > 1:
                    l_facs = _split_into_factors(l_out, [int(kt2.full_shape[a]) for a in ga2])
                    if l_facs is None:
                      raise KernelOptError("cannot factor l_out")
                    for a, f in reversed(list(zip(ga2, l_facs, strict=True))):
                      if f > 1:
                        kt2.apply_opt(Opt(OptOps.SPLIT, a, (f, AxisType.LOCAL)))
                  return kt2
            except KernelOptError:
              pass
      return res

    lcl = [int(res.full_shape[a]) for a in res.axes_of(AxisType.LOCAL)]

    # 2) Non-coalesced uint8->fp16 and KV-slot elementwise kernels.
    if res.reduceop is None:
      # 2a) Byte-wise uint8 queue shift (e.g. img_q (2, 4, 196608)): upcast contiguous axis by 4 (uchar4)!
      if (
        len(k.full_shape) == 3
        and all(b.src[0].dtype.itemsize == 1 for b in k.bufs)
        and int(k.full_shape[2]) >= 16384
        and int(k.full_shape[2]) % 256 == 0
      ):
        try:
          kt = k.copy()
          kt.apply_opt(Opt(OptOps.SPLIT, 2, (4, AxisType.UPCAST)))
          kt.apply_opt(Opt(OptOps.SPLIT, 2, (64, AxisType.LOCAL)))
          if int(kt.full_shape[0]) == 2:
            kt.apply_opt(Opt(OptOps.SPLIT, 0, (2, AxisType.LOCAL)))
          return kt
        except KernelOptError:
          pass
      # 2b) KV cache slot update (e.g. (64/96/8, 8, 2048)): coalesce 64 contiguous X threads/wave!
      if len(k.full_shape) == 3 and int(k.full_shape[2]) == 2048 and int(k.full_shape[1]) == 8:
        try:
          kt = k.copy()
          kt.apply_opt(Opt(OptOps.SPLIT, 2, (4, AxisType.UPCAST)))
          kt.apply_opt(Opt(OptOps.SPLIT, 1, (4, AxisType.UPCAST)))
          kt.apply_opt(Opt(OptOps.SPLIT, 2, (64, AxisType.LOCAL)))
          kt.apply_opt(Opt(OptOps.SPLIT, 1, (2, AxisType.LOCAL)))
          return kt
        except KernelOptError:
          pass
      # 2c) 2D uint8 perspective warp (e.g. dm_warp 960x1440): upcast X by 4 (uchar4 store) instead of 3!
      if (
        len(k.full_shape) == 2
        and k.bufs[0].src[0].dtype.itemsize == 1
        and lcl == [8, 16]
        and int(k.full_shape[0]) % 16 == 0
        and int(k.full_shape[1]) % 32 == 0
        and [int(res.full_shape[a]) for a in res.axes_of(AxisType.UPCAST)] == [3]
      ):
        try:
          kt = k.copy()
          kt.apply_opt(Opt(OptOps.SPLIT, 1, (4, AxisType.UPCAST)))
          kt.apply_opt(Opt(OptOps.SPLIT, 1, (8, AxisType.LOCAL)))
          kt.apply_opt(Opt(OptOps.SPLIT, 0, (16, AxisType.LOCAL)))
          return kt
        except KernelOptError:
          pass
      if lcl == [4, 30]:
        kt = _strip_locals(k, res)
        ga = _const_gaxes(kt)
        if len(ga) == 3 and int(kt.full_shape[ga[1]]) % 8 == 0 and int(kt.full_shape[ga[2]]) % 4 == 0 and int(kt.full_shape[ga[0]]) % 4 == 0:
          try:
            kt.apply_opt(Opt(OptOps.SPLIT, ga[1], (8, AxisType.LOCAL)))
            kt.apply_opt(Opt(OptOps.SPLIT, ga[2], (4, AxisType.LOCAL)))
            kt.apply_opt(Opt(OptOps.SPLIT, ga[0], (4, AxisType.LOCAL)))
            return kt
          except KernelOptError:
            pass
      elif lcl in ([8, 6, 2], [6, 2, 8]):
        kt = _strip_locals(k, res)
        ga = _const_gaxes(kt)
        if len(ga) == 3:
          big = max(ga, key=lambda a: int(kt.full_shape[a]))
          if int(kt.full_shape[big]) >= 4096 and int(kt.full_shape[big]) % 64 == 0:
            try:
              kt.apply_opt(Opt(OptOps.SPLIT, big, (64, AxisType.LOCAL)))
              return kt
            except KernelOptError:
              pass
      return res

    # 3) 3D Conv (n_red >= 4): compact 2D spatial patch for Adreno texture cache reuse.
    kt = _strip_locals(k, res)
    ga = _const_gaxes(kt)
    if len(ga) == 3 and len(kt.axes_of(reduce=True)) >= 4:
      a2, a1, a0 = ga[0], ga[1], ga[2]
      s2, s1, s0 = int(kt.full_shape[a2]), int(kt.full_shape[a1]), int(kt.full_shape[a0])
      for l0, l1, l2 in ((4, 8, 4), (8, 3, 4)):
        if s0 % l0 == 0 and s1 % l1 == 0 and s2 % l2 == 0:
          try:
            kt2 = kt.copy()
            kt2.apply_opt(Opt(OptOps.SPLIT, a0, (l0, AxisType.LOCAL)))
            kt2.apply_opt(Opt(OptOps.SPLIT, a1, (l1, AxisType.LOCAL)))
            kt2.apply_opt(Opt(OptOps.SPLIT, a2, (l2, AxisType.LOCAL)))
            return kt2
          except KernelOptError:
            pass

    # 4) Non-64-wave reductions -> higher Adreno THREAD64 wave utilization.
    wg = prod(lcl) if lcl else 1
    if wg <= 32 and len(lcl) == 1 and len(ga) == 1 and int(kt.full_shape[ga[0]]) == wg:
      rdims_s = kt.axes_of(AxisType.WEAK, reduce=True)
      if len(rdims_s) == 1 and int(kt.full_shape[rdims_s[0]]) >= 96 and int(kt.full_shape[rdims_s[0]]) % 3 == 0:
        try:
          kt.apply_opt(Opt(OptOps.SPLIT, rdims_s[0], (3, AxisType.LOCAL, True)))
          kt.apply_opt(Opt(OptOps.SPLIT, ga[0], (wg, AxisType.LOCAL)))
          return kt
        except KernelOptError:
          pass
    if wg == 32 and len(lcl) == 2 and len(ga) == 3 and int(kt.full_shape[ga[0]]) <= 16:
      rdims_s = kt.axes_of(AxisType.WEAK, reduce=True)
      if len(rdims_s) == 1 and int(kt.full_shape[rdims_s[0]]) >= 64 and int(kt.full_shape[rdims_s[0]]) % 8 == 0:
        if int(kt.full_shape[ga[1]]) * int(kt.full_shape[ga[2]]) == 32:
          try:
            kt.apply_opt(Opt(OptOps.SPLIT, rdims_s[0], (8, AxisType.LOCAL, True)))
            kt.apply_opt(Opt(OptOps.SPLIT, ga[2], (int(kt.full_shape[ga[2]]), AxisType.LOCAL)))
            kt.apply_opt(Opt(OptOps.SPLIT, ga[1], (int(kt.full_shape[ga[1]]), AxisType.LOCAL)))
            return kt
          except KernelOptError:
            pass
    if wg % 64 != 0 and len(lcl) == 2:
      if lcl == [8, 5] and len(ga) == 3 and int(kt.full_shape[ga[-1]]) % 12 == 0 and int(kt.full_shape[ga[0]]) % 5 == 0:
        try:
          kt.apply_opt(Opt(OptOps.SPLIT, ga[-1], (12, AxisType.LOCAL)))
          kt.apply_opt(Opt(OptOps.SPLIT, ga[0], (5, AxisType.LOCAL)))
          return kt
        except KernelOptError:
          pass
      if lcl[0] == 8 and lcl[1] in (13, 14):
        if len(ga) == 2:
          a0, a1 = ga[-1], ga[-2]
          s0, s1 = int(kt.full_shape[a0]), int(kt.full_shape[a1])
          a0_i = any(kt.rngs[a0] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
          a1_i = any(kt.rngs[a1] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
          if a0_i and a1_i and s0 % 32 == 0 and s1 % 2 == 0:
            try:
              kt.apply_opt(Opt(OptOps.SPLIT, a0, (32, AxisType.LOCAL)))
              kt.apply_opt(Opt(OptOps.SPLIT, a1, (2, AxisType.LOCAL)))
              return kt
            except KernelOptError:
              pass
        elif len(ga) == 3:
          a2, a1, a0 = ga[0], ga[1], ga[2]
          s2, s1, s0 = int(kt.full_shape[a2]), int(kt.full_shape[a1]), int(kt.full_shape[a0])
          a0_i = any(kt.rngs[a0] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
          a1_i = any(kt.rngs[a1] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
          a2_i = any(kt.rngs[a2] not in b.src[1].get_idx().backward_slice for b in kt.bufs)
          if a0_i and a1_i and a2_i and s0 == 16 and s1 % 2 == 0 and s2 % 2 == 0:
            try:
              kt.apply_opt(Opt(OptOps.SPLIT, a0, (16, AxisType.LOCAL)))
              kt.apply_opt(Opt(OptOps.SPLIT, a2, (2, AxisType.LOCAL)))
              kt.apply_opt(Opt(OptOps.SPLIT, a1, (2, AxisType.LOCAL)))
              return kt
            except KernelOptError:
              pass
          if a0_i and a1_i and s0 % 32 == 0 and s1 % 2 == 0 and s2 % 2 == 0:
            try:
              kt.apply_opt(Opt(OptOps.SPLIT, a0, (16, AxisType.LOCAL)))
              kt.apply_opt(Opt(OptOps.SPLIT, a1, (2, AxisType.LOCAL)))
              kt.apply_opt(Opt(OptOps.SPLIT, a2, (2, AxisType.LOCAL)))
              return kt
            except KernelOptError:
              pass
    return res

  cast(Any, heur).hand_coded_optimizations = _qcom_hand_coded_optimizations

  # Hook QCOMCompiler.compile_cached to rewrite software round-to-even -> 1-cycle hardware rint()
  # and eligible GEMM kernels to A6xx THREAD128+MERGEDREGS ISA
  _ROUND_EVEN_RE = re.compile(
    "\n".join([
      r"  float (alu\d+) = \((alu\d+)\+-0\.5f\);",
      r"  float (alu\d+) = trunc\(\1\);",
      r"  float (alu\d+) = \(\2\+0\.5f\);",
      r"  float (alu\d+) = trunc\(\4\);",
      r"  float (alu\d+) = \(trunc\(\2\)\*0\.5f\);",
      r"  float (alu\d+) = \(\(\3<\1\)\?\(\3\+1\.0f\):\3\);",
      r"  float (alu\d+) = \(\(\4<\5\)\?\(\5\+-1\.0f\):\5\);",
      r"  float (alu\d+) = \(\(\(0\.0f<\2\)==\(trunc\(\6\)==\6\)\)\?\7:\8\);",
    ])
  )

  _orig_compile_cached = compiler_qcom.QCOMCompiler.compile_cached

  def _qcom_compile_cached(self: Any, src: str) -> bytes:
    if "trunc(" in src:
      src = _ROUND_EVEN_RE.sub(lambda m: f"  float {m.group(9)} = rint({m.group(2)});", src)
    lib = _orig_compile_cached(self, src)
    if os.environ.get("OPENPILOT_A6XX_GEMM", "1") != "0":
      patched = try_compile_a6xx_gemm(src, lib)
      if patched is not None:
        return patched
    return lib

  cast(Any, compiler_qcom.QCOMCompiler).compile_cached = _qcom_compile_cached

  # Hook QCOMProgramData.__init__ so max_threads accounts for MERGEDREGS aliasing
  _orig_pd_init = ops_qcom.QCOMProgramData.__init__

  def _qcom_pd_init(self: Any, dev: str, obj: Any) -> None:
    is_t128m = (
      not isinstance(ops_qcom.Device.renderer_for(dev), ops_qcom.IR3Renderer)
      and isinstance(obj.lib, (bytes, bytearray))
      and obj.lib.endswith(A6XX_T128_MERG_MAGIC)
    )
    self._a6xx_t128_merg = is_t128m
    _orig_pd_init(self, dev, obj)
    if is_t128m:
      eff = max(1, self.fregs, (self.hregs + 1) // 2)
      self.max_threads = min(1024, ((384 * 32) // (eff * 128)) * 128)

  cast(Any, ops_qcom.QCOMProgramData).__init__ = _qcom_pd_init

  # Hook QCOM command-buffer emission (CPRenderer in tinygrad hcq2, or QCOMComputeQueue in older tinygrad) so patched
  # binaries emit THREAD128 + MERGEDREGS and track exact per-buffer (base_uop, byte_lo, byte_hi) hazards to elide
  # redundant WFI / cache / static regs.
  _orig_cntl0 = ops_qcom.qreg.a6xx_sp_cs_cntl_0
  _orig_wge = ops_qcom.qreg.a6xx_sp_cs_wge_cntl

  _STATIC_CS_REGS = {
    ops_qcom.mesa.REG_A6XX_SP_CS_TSIZE,
    ops_qcom.mesa.REG_A6XX_SP_CS_USIZE,
    ops_qcom.mesa.REG_A6XX_SP_MODE_CNTL,
    ops_qcom.mesa.REG_A6XX_SP_PERFCTR_SHADER_MASK,
    ops_qcom.mesa.REG_A6XX_TPL1_MODE_CNTL,
    ops_qcom.mesa.REG_A6XX_TPL1_DBG_ECO_CNTL,
    ops_qcom.mesa.REG_A6XX_SP_REG_PROG_ID_0,
  }

  def _dt_interval(addr_uop: Any, sig: Any) -> tuple[Any, int, int] | None:
    if addr_uop.op is not Ops.GETADDR or not addr_uop.src:
      return None
    try:
      base, off = ops_qcom.unwrap_view(addr_uop.src[0]) if hasattr(ops_qcom, "unwrap_view") else addr_uop.src[0].buffer_view
    except RuntimeError:
      return None
    _, _, dt, shape = sig
    if isinstance(off, int) and all(isinstance(d, int) for d in shape):
      if ops_qcom.is_image_shape(shape):
        sz = shape[0] * ((shape[1] * 4 * dt.itemsize + 63) & ~63)
      else:
        sz = prod(shape) * dt.itemsize
      return (base, off, off + sz)
    return (base, 0, 1 << 60)

  def _dt_overlaps(a_list: list[tuple[Any, int, int] | None], b_list: list[tuple[Any, int, int] | None]) -> bool:
    if not a_list or not b_list:
      return False
    for a in a_list:
      if a is None:
        return True
      ab, alo, ahi = a
      for b in b_list:
        if b is None:
          return True
        if ab is b[0] and alo < b[2] and b[1] < ahi:
          return True
    return False

  def _dt_rw_slots(prg: Any, n_kargs: int) -> tuple[set[int], set[int]]:
    outs = getattr(prg.arg, "outs", None)
    ins = getattr(prg.arg, "ins", None)
    if outs and ins is not None:
      return set(ins), set(outs)
    if not prg.src or prg.src[0].op is not Ops.SINK:
      all_s = set(range(n_kargs))
      return all_s, all_s
    w_slots: set[int] = set()
    r_slots: set[int] = set()
    for u in prg.src[0].toposort():
      if u.op is Ops.STORE and u.src:
        idx = _unwrap_index(u.src[0])
        if idx is not None and idx.src and idx.src[0].op is Ops.PARAM:
          pa = idx.src[0].arg
          slot = pa.slot if hasattr(pa, "slot") else pa
          if isinstance(slot, int):
            w_slots.add(slot)
      elif u.op is Ops.LOAD and u.src:
        idx = _unwrap_index(u.src[0])
        if idx is not None and idx.src and idx.src[0].op is Ops.PARAM:
          pa = idx.src[0].arg
          slot = pa.slot if hasattr(pa, "slot") else pa
          if isinstance(slot, int):
            r_slots.add(slot)
    if not w_slots:
      all_s = set(range(n_kargs))
      return all_s, all_s
    # Any slot not seen in STORE is conservatively a read
    for i in range(n_kargs):
      if i not in w_slots:
        r_slots.add(i)
    return r_slots, w_slots

  if hasattr(ops_qcom, "CPRenderer"):
    _orig_cp_select_line = ops_qcom.CPRenderer.select_line
    _orig_pkt4 = ops_qcom.pkt4
    _orig_pkt7 = ops_qcom.pkt7
    _orig_qcf = ops_qcom.qcom_cache_flush

    def _qcom_cp_select(self: Any, q: Any, lines: tuple[Any, ...]) -> list[Any]:
      ctx = self.ctx(q)
      dep_mode = int(os.environ.get("OPENPILOT_QCOM_DEP_TRACK", "1"))
      w_uav: list[tuple[Any, int, int] | None] = []
      w_glob: list[tuple[Any, int, int] | None] = []
      reads: list[tuple[Any, int, int] | None] = []
      inited_nir: bool | None = None
      border_set = False
      out: list[Any] = []

      def _reset() -> None:
        nonlocal inited_nir, border_set
        w_uav.clear()
        w_glob.clear()
        reads.clear()
        inited_nir = None
        border_set = False

      for u in (q, *lines):
        if u.op is Ops.CALL and u.src and u.src[0].op is Ops.PROGRAM:
          call, prg = u, u.src[0]
          is_t128m = (
            len(prg.src) > 3
            and isinstance(prg.src[3].arg, (bytes, bytearray))
            and prg.src[3].arg.endswith(A6XX_T128_MERG_MAGIC)
          )
          if not is_t128m and dep_mode == 0:
            out.extend(_orig_cp_select_line(self, u, ctx))
            continue

          r_ivs: list[tuple[Any, int, int] | None] = []
          w_ivs: list[tuple[Any, int, int] | None] = []
          w_has_glob = False
          if dep_mode > 0:
            data, _ = ops_qcom.qcom_build_program(prg, ctx)
            kargs = ops_qcom.get_call_kernel_args(call, prg, ctx)
            r_slots, w_slots = _dt_rw_slots(prg, len(kargs))
            r_ivs = [_dt_interval(kargs[i], data.signature[i]) for i in r_slots if i < len(kargs)]
            w_ivs = [_dt_interval(kargs[i], data.signature[i]) for i in w_slots if i < len(kargs)]
            w_has_glob = any(not ops_qcom.is_image_shape(data.signature[i][3]) for i in w_slots if i < len(kargs))

            raw_uav = _dt_overlaps(r_ivs, w_uav)
            raw_glob = _dt_overlaps(r_ivs, w_glob)
            waw_uav = _dt_overlaps(w_ivs, w_uav)
            waw_glob = _dt_overlaps(w_ivs, w_glob)
            war_any = _dt_overlaps(w_ivs, reads)

            need_init = inited_nir != data.NIR
            # Adreno 630: naked CACHE_INVALIDATE can discard dirty UCHE lines from stib; always use CACHE_FLUSH_TS + WFI
            # on true RAW / global-WAW / start-of-queue boundaries, and elide barriers entirely on independent dispatches.
            need_flush = need_init or raw_uav or raw_glob or waw_glob
            need_wfi = need_flush or waw_uav or war_any
            elide_upd = dep_mode >= 2 and not need_init

            def _filt_pkt4(
              reg: int,
              *vals: Any,
              _need_init: bool = need_init,
              _elide_upd: bool = elide_upd,
            ) -> list[Any]:
              nonlocal border_set
              if not _need_init and reg in _STATIC_CS_REGS:
                return []
              if _elide_upd and reg == ops_qcom.mesa.REG_A6XX_SP_UPDATE_CNTL:
                return []
              if reg == ops_qcom.mesa.REG_A6XX_TPL1_CS_BORDER_COLOR_BASE:
                if border_set:
                  return []
                border_set = True
              return _orig_pkt4(reg, *vals)

            def _filt_pkt7(
              opcode: int,
              *vals: Any,
              _need_init: bool = need_init,
              _need_wfi: bool = need_wfi,
              _need_flush: bool = need_flush,
            ) -> list[Any]:
              if not _need_init and opcode == ops_qcom.mesa.CP_SET_MARKER:
                return []
              if opcode == ops_qcom.mesa.CP_WAIT_FOR_IDLE:
                if not _need_wfi:
                  return []
                w_uav.clear()
                w_glob.clear()
                reads.clear()
                if _need_flush:
                  return _orig_qcf(ctx) + _orig_pkt7(ops_qcom.mesa.CP_WAIT_FOR_IDLE)
                return _orig_pkt7(ops_qcom.mesa.CP_WAIT_FOR_IDLE)
              return _orig_pkt7(opcode, *vals)

            ops_qcom.pkt4 = _filt_pkt4
            ops_qcom.pkt7 = _filt_pkt7
            ops_qcom.qcom_cache_flush = lambda _devs: []
            inited_nir = data.NIR

          if is_t128m:
            ops_qcom.qreg.a6xx_sp_cs_cntl_0 = (
              lambda *a, **kw: _orig_cntl0(*a, **(kw | {"threadsize": ops_qcom.mesa.THREAD128}))
              | ops_qcom.mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS
            )
            ops_qcom.qreg.a6xx_sp_cs_wge_cntl = lambda *a, **kw: _orig_wge(*a, **(kw | {"threadsize": ops_qcom.mesa.THREAD128}))
          try:
            out.extend(ops_qcom.qcom_exec(ctx, call, prg))
            if dep_mode > 0:
              if w_has_glob:
                w_glob.extend(w_ivs)
              else:
                w_uav.extend(w_ivs)
              reads.extend(r_ivs)
          finally:
            if dep_mode > 0:
              ops_qcom.pkt4 = _orig_pkt4
              ops_qcom.pkt7 = _orig_pkt7
              ops_qcom.qcom_cache_flush = _orig_qcf
            if is_t128m:
              ops_qcom.qreg.a6xx_sp_cs_cntl_0 = _orig_cntl0
              ops_qcom.qreg.a6xx_sp_cs_wge_cntl = _orig_wge
        else:
          if dep_mode > 0 and u.op is not Ops.PARAM:
            is_wait_or_ts = u.op is Ops.BACKEDGE or (
              u.op is Ops.CALL and u.src and u.src[0].op is Ops.NATIVE and u.src[0].arg.code == "timestamp"
            )
            if is_wait_or_ts and (w_glob or w_uav):
              out.extend(_orig_qcf(ctx) + _orig_pkt7(ops_qcom.mesa.CP_WAIT_FOR_IDLE))
            if u.op is not Ops.BARRIER or u.arg == "system":
              _reset()
          out.extend(_orig_cp_select_line(self, u, ctx))
      return out

    cast(Any, ops_qcom.CPRenderer).select = _qcom_cp_select
  else:
    _orig_exec = ops_qcom.QCOMComputeQueue.exec
    _orig_signal = ops_qcom.QCOMComputeQueue.signal
    _orig_wait = ops_qcom.QCOMComputeQueue.wait
    _orig_timestamp = ops_qcom.QCOMComputeQueue.timestamp
    _orig_membar = ops_qcom.QCOMComputeQueue.memory_barrier

    def _dt_reset(q: Any) -> None:
      q._dt_w_uav = []
      q._dt_w_glob = []
      q._dt_reads = []
      q._dt_inited_nir = None
      q._dt_border_set = False

    def _qcom_signal(self: Any, signal: Any, value: Any) -> Any:
      _dt_reset(self)
      return _orig_signal(self, signal, value)

    def _qcom_wait(self: Any, signal: Any, value: Any) -> Any:
      if getattr(self, "_dt_w_glob", None) or getattr(self, "_dt_w_uav", None):
        self._cache_flush(write_back=True, invalidate=False, sync=True, memsync=False)
      _dt_reset(self)
      return _orig_wait(self, signal, value)

    def _qcom_timestamp(self: Any, signal: Any) -> Any:
      if getattr(self, "_dt_w_glob", None) or getattr(self, "_dt_w_uav", None):
        self._cache_flush(write_back=True, invalidate=False, sync=True, memsync=False)
      _dt_reset(self)
      return _orig_timestamp(self, signal)

    def _qcom_membar(self: Any) -> Any:
      _dt_reset(self)
      return _orig_membar(self)

    def _qcom_exec(self: Any, call: Any, prg: Any) -> None:
      is_t128m = (
        len(prg.src) > 3
        and isinstance(prg.src[3].arg, (bytes, bytearray))
        and prg.src[3].arg.endswith(A6XX_T128_MERG_MAGIC)
      )
      dep_mode = int(os.environ.get("OPENPILOT_QCOM_DEP_TRACK", "1"))
      if not is_t128m and dep_mode == 0:
        return _orig_exec(self, call, prg)

      orig_cf = self._cache_flush
      orig_cmd = self.cmd
      orig_reg = self.reg

      if dep_mode > 0:
        if not hasattr(self, "_dt_w_uav"):
          _dt_reset(self)
        data, _ = ops_qcom.qcom_build_program(prg, self.devs)
        kargs = ops_qcom.get_call_kernel_args(call, prg, self.devs)
        r_slots, w_slots = _dt_rw_slots(prg, len(kargs))
        r_ivs = [_dt_interval(kargs[i], data.signature[i]) for i in r_slots if i < len(kargs)]
        w_ivs = [_dt_interval(kargs[i], data.signature[i]) for i in w_slots if i < len(kargs)]
        w_has_glob = any(not ops_qcom.is_image_shape(data.signature[i][3]) for i in w_slots if i < len(kargs))

        raw_uav = _dt_overlaps(r_ivs, self._dt_w_uav)
        raw_glob = _dt_overlaps(r_ivs, self._dt_w_glob)
        waw_uav = _dt_overlaps(w_ivs, self._dt_w_uav)
        waw_glob = _dt_overlaps(w_ivs, self._dt_w_glob)
        war_any = _dt_overlaps(w_ivs, self._dt_reads)

        need_init = self._dt_inited_nir != data.NIR
        need_flush = need_init or raw_uav or raw_glob or waw_glob
        need_wfi = need_flush or waw_uav or war_any
        elide_upd = dep_mode >= 2 and not need_init

        def _filt_reg(reg: int, *vals: Any) -> Any:
          if not need_init and reg in _STATIC_CS_REGS:
            return None
          if elide_upd and reg == ops_qcom.mesa.REG_A6XX_SP_UPDATE_CNTL:
            return None
          if reg == ops_qcom.mesa.REG_A6XX_TPL1_CS_BORDER_COLOR_BASE:
            if self._dt_border_set:
              return None
            self._dt_border_set = True
          return orig_reg(reg, *vals)

        def _filt_cmd(opcode: int, *vals: Any) -> Any:
          if not need_init and opcode == ops_qcom.mesa.CP_SET_MARKER:
            return None
          if opcode == ops_qcom.mesa.CP_WAIT_FOR_IDLE:
            if not need_wfi:
              if os.environ.get("OPENPILOT_QCOM_DEP_LOG") == "1":
                self._dt_elided = getattr(self, "_dt_elided", 0) + 1
              return None
            if need_flush:
              dummy = ops_qcom.UOp.extern((0x1000,), ops_qcom.dtypes.uint8, self.devs[0], "dummy")
              orig_cmd(ops_qcom.mesa.CP_EVENT_WRITE, ops_qcom.mesa.CACHE_FLUSH_TS, dummy.getaddr(self.devs), 0)
              orig_cmd(ops_qcom.mesa.CP_WAIT_FOR_IDLE)
            else:
              orig_cmd(ops_qcom.mesa.CP_WAIT_FOR_IDLE)
            self._dt_w_uav.clear()
            self._dt_w_glob.clear()
            self._dt_reads.clear()
            return None
          return orig_cmd(opcode, *vals)

        if os.environ.get("OPENPILOT_QCOM_DEP_LOG") == "1":
          self._dt_total = getattr(self, "_dt_total", 0) + 1

        self.reg = _filt_reg
        self.cmd = _filt_cmd
        self._cache_flush = lambda *a, **kw: None
        self._dt_inited_nir = data.NIR
      if is_t128m:
        ops_qcom.qreg.a6xx_sp_cs_cntl_0 = (
          lambda *a, **kw: _orig_cntl0(*a, **(kw | {"threadsize": ops_qcom.mesa.THREAD128}))
          | ops_qcom.mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS
        )
        ops_qcom.qreg.a6xx_sp_cs_wge_cntl = lambda *a, **kw: _orig_wge(*a, **(kw | {"threadsize": ops_qcom.mesa.THREAD128}))
      try:
        ret = _orig_exec(self, call, prg)
        if dep_mode > 0:
          if w_has_glob:
            self._dt_w_glob.extend(w_ivs)
          else:
            self._dt_w_uav.extend(w_ivs)
          self._dt_reads.extend(r_ivs)
        return ret
      finally:
        self.reg = orig_reg
        self.cmd = orig_cmd
        self._cache_flush = orig_cf
        if is_t128m:
          ops_qcom.qreg.a6xx_sp_cs_cntl_0 = _orig_cntl0
          ops_qcom.qreg.a6xx_sp_cs_wge_cntl = _orig_wge

    cast(Any, ops_qcom.QCOMComputeQueue).exec = _qcom_exec
    cast(Any, ops_qcom.QCOMComputeQueue).signal = _qcom_signal
    cast(Any, ops_qcom.QCOMComputeQueue).wait = _qcom_wait
    cast(Any, ops_qcom.QCOMComputeQueue).timestamp = _qcom_timestamp
    cast(Any, ops_qcom.QCOMComputeQueue).memory_barrier = _qcom_membar
