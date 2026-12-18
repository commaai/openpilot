#!/usr/bin/env python3
"""
Host-side mathematical & structural verification for the Zero-Copy Adreno 630
GLES 3.1 Compute GPU ISP (gpu_isp.h / gpu_isp.cc) vs the CPU NEON reference
(debayer_os04c10_neon_impl in camera_camss.cc), plus mainline governor checks.
"""
import os
import re
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

CAMERAD_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CAMERAD_DIR.parents[2]
GPU_ISP_H = CAMERAD_DIR / "cameras" / "gpu_isp.h"
GPU_ISP_CC = CAMERAD_DIR / "cameras" / "gpu_isp.cc"
OS04C10_CC = CAMERAD_DIR / "sensors" / "os04c10.cc"

# Exact OS04C10 RGB-order Q7 signed 12-bit CCM from camera_camss.cc:172-182
OS04C10_CCM_RGB = np.array([
    [199, -54, -17],
    [-34, 194, -32],
    [0, -89, 217],
], dtype=np.int32)
OS04C10_BLACK_LEVEL = 48


def parse_vig_lut_from_header(path: Path) -> np.ndarray:
  text = path.read_text(encoding="utf-8")
  m = re.search(r"kOs04c10VigLut\s*\[\s*13\s*\*\s*17\s*\]\s*=\s*\{([^}]+)\}", text)
  assert m is not None, f"kOs04c10VigLut not found in {path}"
  vals = [int(tok, 16) for tok in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
  assert len(vals) == 13 * 17, f"expected 221 entries, got {len(vals)}"
  return np.array(vals, dtype=np.uint32)


def extract_glsl_shader(path: Path) -> str:
  text = path.read_text(encoding="utf-8")
  m = re.search(r'R"GLSL\((.*?)\)GLSL"', text, re.DOTALL)
  assert m is not None, f"GLSL raw literal not found in {path}"
  return m.group(1)


def pack_sbggr12p(b: np.ndarray, gb: np.ndarray, gr: np.ndarray, r: np.ndarray,
                  raw_stride: int | None = None) -> np.ndarray:
  """Pack half-res (out_h, out_w) 12-bit B/Gb/Gr/R arrays into MIPI SBGGR12P bytes."""
  out_h, out_w = b.shape
  min_stride = out_w * 3
  if raw_stride is None:
    raw_stride = ((min_stride + 63) // 64) * 64
  assert raw_stride >= min_stride and raw_stride % 4 == 0

  raw = np.zeros((out_h * 2, raw_stride), dtype=np.uint8)
  # Even rows: (B, Gb)
  raw[0::2, 0:min_stride:3] = (b >> 4) & 0xFF
  raw[0::2, 1:min_stride:3] = (gb >> 4) & 0xFF
  raw[0::2, 2:min_stride:3] = (b & 0x0F) | ((gb & 0x0F) << 4)
  # Odd rows: (Gr, R)
  raw[1::2, 0:min_stride:3] = (gr >> 4) & 0xFF
  raw[1::2, 1:min_stride:3] = (r >> 4) & 0xFF
  raw[1::2, 2:min_stride:3] = (gr & 0x0F) | ((r & 0x0F) << 4)
  return raw


def _rhadd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  return (a + b + 1) >> 1


def _blend_3_1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  return _rhadd(a, _rhadd(a, b))


def _build_gamma64_luts() -> tuple[np.ndarray, np.ndarray]:
  k = np.arange(64, dtype=np.float32)
  f0 = k / np.float32(64.0)
  f1 = (k + np.float32(1.0)) / np.float32(64.0)
  y0 = np.clip((((10.0 * f0) / (1.0 + 9.0 * f0)) * 255.0 + 0.5).astype(np.int32), 0, 255)
  y1 = np.clip((((10.0 * f1) / (1.0 + 9.0 * f1)) * 255.0 + 0.5).astype(np.int32), 0, 255)
  return y0.astype(np.uint16), np.maximum(0, y1 - y0).astype(np.uint16)


def _build_vig_table_cpu(vig_lut_u32: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
  """Exact match to build_vignetting_table() in camera_camss.cc:453-479."""
  lut_f = (vig_lut_u32 & 0x1FFF).astype(np.float32).reshape(13, 17)
  y = np.arange(out_h, dtype=np.float32)[:, None]
  x = np.arange(out_w, dtype=np.float32)[None, :]
  fy = np.minimum(y / np.float32(104.0), np.float32(12.0))
  r0 = np.minimum(11, fy.astype(np.int32))
  wy = fy - r0.astype(np.float32)
  fx = np.minimum(x / np.float32(104.0), np.float32(16.0))
  c0 = np.minimum(15, fx.astype(np.int32))
  wx = fx - c0.astype(np.float32)

  g00 = lut_f[r0, c0]
  g01 = lut_f[r0, c0 + 1]
  g10 = lut_f[r0 + 1, c0]
  g11 = lut_f[r0 + 1, c0 + 1]
  g = (g00 * (np.float32(1.0) - wx) + g01 * wx) * (np.float32(1.0) - wy) + \
      (g10 * (np.float32(1.0) - wx) + g11 * wx) * wy
  return np.clip((g + np.float32(0.5)).astype(np.int32), 0, 8191).astype(np.int32)


def _eval_core_bayer_and_ccm(
    b_pad: np.ndarray, gb_pad: np.ndarray, gr_pad: np.ndarray, r_pad: np.ndarray,
    vig_q10: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  # b_pad / gb_pad / gr_pad / r_pad have shape (out_h + 2, out_w + 2) with 1-cell clamped border.
  b00 = b_pad[1:-1, 1:-1]
  b10 = b_pad[1:-1, 2:]
  b01 = b_pad[2:, 1:-1]
  b11 = b_pad[2:, 2:]
  b00 = np.minimum(b00, np.maximum(np.maximum(b10, b01), b11) + 512)
  bu = _blend_3_1(_blend_3_1(b00, b10), _blend_3_1(b01, b11))
  b = np.maximum(bu - OS04C10_BLACK_LEVEL, 0)

  r00 = r_pad[1:-1, 1:-1]
  r10 = r_pad[1:-1, :-2]
  r01 = r_pad[:-2, 1:-1]
  r11 = r_pad[:-2, :-2]
  r00 = np.minimum(r00, np.maximum(np.maximum(r10, r01), r11) + 512)
  ru = _blend_3_1(_blend_3_1(r00, r10), _blend_3_1(r01, r11))
  r = np.maximum(ru - OS04C10_BLACK_LEVEL, 0)

  gb00 = gb_pad[1:-1, 1:-1]
  gb_l = gb_pad[1:-1, :-2]
  gb_d = gb_pad[2:, 1:-1]
  gr00 = gr_pad[1:-1, 1:-1]
  gr_r = gr_pad[1:-1, 2:]
  gr_u = gr_pad[:-2, 1:-1]
  ud = np.maximum(gr_u, gb_d)
  gb00 = np.minimum(gb00, np.maximum(np.maximum(gr00, gb_l), ud) + 384)
  gr00 = np.minimum(gr00, np.maximum(np.maximum(gb00, gr_r), ud) + 384)
  g_mid = _rhadd(gb00, gr00)
  g_ring = _rhadd(_rhadd(gb_l, gr_r), _rhadd(gr_u, gb_d))
  gu = _blend_3_1(g_mid, g_ring)
  g = np.maximum(gu - OS04C10_BLACK_LEVEL, 0)

  if vig_q10 is not None:
    r = np.minimum((r * vig_q10 + 512) >> 10, 4095)
    g = np.minimum((g * vig_q10 + 512) >> 10, 4095)
    b = np.minimum((b * vig_q10 + 512) >> 10, 4095)

  ccm = OS04C10_CCM_RGB
  rc = np.clip((ccm[0, 0] * r + ccm[0, 1] * g + ccm[0, 2] * b + 64) >> 7, 0, 4095)
  gc = np.clip((ccm[1, 0] * r + ccm[1, 1] * g + ccm[1, 2] * b + 64) >> 7, 0, 4095)
  bc = np.clip((ccm[2, 0] * r + ccm[2, 1] * g + ccm[2, 2] * b + 64) >> 7, 0, 4095)
  return rc, gc, bc


def cpu_neon_reference(
    raw: np.ndarray, out_w: int, out_h: int,
    vig_lut_u32: np.ndarray | None,
    ae_xywh: tuple[int, int, int, int],
    use_gamma64: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
  """Bit-exact reference model of debayer_os04c10_neon_impl() in camera_camss.cc."""
  min_stride = out_w * 3
  even_rows = raw[0:out_h * 2:2, :min_stride].astype(np.int32)
  odd_rows = raw[1:out_h * 2:2, :min_stride].astype(np.int32)

  b = (even_rows[:, 0::3] << 4) | (even_rows[:, 2::3] & 0x0F)
  gb = (even_rows[:, 1::3] << 4) | (even_rows[:, 2::3] >> 4)
  gr = (odd_rows[:, 0::3] << 4) | (odd_rows[:, 2::3] & 0x0F)
  r = (odd_rows[:, 1::3] << 4) | (odd_rows[:, 2::3] >> 4)

  b_pad = np.pad(b, 1, mode="edge")
  gb_pad = np.pad(gb, 1, mode="edge")
  gr_pad = np.pad(gr, 1, mode="edge")
  r_pad = np.pad(r, 1, mode="edge")

  vig_q10 = _build_vig_table_cpu(vig_lut_u32, out_w, out_h) if vig_lut_u32 is not None else None
  rc, gc, bc = _eval_core_bayer_and_ccm(b_pad, gb_pad, gr_pad, r_pad, vig_q10)

  if use_gamma64:
    t_base, t_diff = _build_gamma64_luts()
    def apply_gamma(v: np.ndarray) -> np.ndarray:
      idx = v >> 6
      frac = v & 63
      return (((t_base[idx].astype(np.int32) << 6) + t_diff[idx].astype(np.int32) * frac + 32) >> 6).astype(np.int32)
  else:
    def apply_gamma(v: np.ndarray) -> np.ndarray:
      fx = v.astype(np.float32) / np.float32(4095.0)
      fy = (np.float32(10.0) * fx) / (np.float32(1.0) + np.float32(9.0) * fx)
      return np.clip((fy * np.float32(255.0) + np.float32(0.5)).astype(np.int32), 0, 255)

  r8, g8, b8 = apply_gamma(rc), apply_gamma(gc), apply_gamma(bc)
  y_plane = (16 + ((66 * r8 + 130 * g8 + 26 * b8 + 128) >> 8)).astype(np.uint8)

  ra = (r8[0::2, 0::2] + r8[0::2, 1::2] + r8[1::2, 0::2] + r8[1::2, 1::2] + 2) >> 2
  ga = (g8[0::2, 0::2] + g8[0::2, 1::2] + g8[1::2, 0::2] + g8[1::2, 1::2] + 2) >> 2
  ba = (b8[0::2, 0::2] + b8[0::2, 1::2] + b8[1::2, 0::2] + b8[1::2, 1::2] + 2) >> 2
  du = -38 * ra - 74 * ga + 112 * ba
  dv = 112 * ra - 94 * ga - 18 * ba
  u8 = ((32768 + du + 128) >> 8).astype(np.uint8)
  v8 = ((32768 + dv + 128) >> 8).astype(np.uint8)
  uv_plane = np.empty((out_h // 2, out_w), dtype=np.uint8)
  uv_plane[:, 0::2] = u8
  uv_plane[:, 1::2] = v8

  ae_x0 = max(0, ae_xywh[0])
  ae_y0 = max(0, ae_xywh[1])
  ae_x1 = min(ae_xywh[0] + ae_xywh[2], out_w)
  ae_y1 = min(ae_xywh[1] + ae_xywh[3], out_h)
  hist = np.zeros(256, dtype=np.uint32)
  total = 0
  if ae_x0 < ae_x1 and ae_y0 < ae_y1:
    samples = y_plane[ae_y0:ae_y1:4, ae_x0:ae_x1:4].ravel()
    hist = np.bincount(samples, minlength=256).astype(np.uint32)
    total = int(samples.size)
  return y_plane, uv_plane, hist, total


def gpu_shader_unpack_r32ui(raw_bytes: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Exact model of unpack_raw12_pair() reading DRM_FORMAT_ABGR8888 as GL_R32UI words."""
  raw_h, raw_stride = raw_bytes.shape
  assert raw_stride % 4 == 0 and raw_h == out_h * 2
  raw_u32 = np.ascontiguousarray(raw_bytes).view(np.uint32).reshape(raw_h, raw_stride // 4)
  raw_words = raw_u32.shape[1]

  cx = np.arange(out_w, dtype=np.int32)
  byte_off = cx * 3
  word_x = byte_off >> 2
  rem = (byte_off & 3).astype(np.uint32)
  shift = rem * np.uint32(8)
  next_word_x = np.minimum(word_x + 1, raw_words - 1)
  need_w1 = rem >= 2

  def unpack_rows(row_slice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w0 = row_slice[:, word_x]
    packed24 = w0 >> shift[None, :]
    w1 = row_slice[:, next_word_x]
    hi_shift = np.where(need_w1, np.uint32(32) - shift, np.uint32(0))
    packed24 = np.where(need_w1[None, :], packed24 | (w1 << hi_shift[None, :]), packed24)
    p0 = packed24 & np.uint32(0xFF)
    p1 = (packed24 >> np.uint32(8)) & np.uint32(0xFF)
    p2 = (packed24 >> np.uint32(16)) & np.uint32(0xFF)
    even_px = ((p0 << np.uint32(4)) | (p2 & np.uint32(0x0F))).astype(np.int32)
    odd_px = ((p1 << np.uint32(4)) | (p2 >> np.uint32(4))).astype(np.int32)
    return even_px, odd_px

  b, gb = unpack_rows(raw_u32[0::2])
  gr, r = unpack_rows(raw_u32[1::2])
  return b, gb, gr, r


def gpu_shader_model(
    raw: np.ndarray, out_w: int, out_h: int,
    vig_lut_u32: np.ndarray | None,
    ae_xywh: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
  """Exact model of kOs04c10IspShaderSrc in gpu_isp.cc (R32UI in/out + float32 vig/gamma + fused SSBO hist)."""
  assert out_w % 4 == 0 and out_h % 2 == 0
  b, gb, gr, r = gpu_shader_unpack_r32ui(raw, out_w, out_h)

  # Mirror workgroup 18x66 halo clamping: clamp(wg_ox0 + sx - 1, 0, out_w - 1)
  b_pad = np.pad(b, 1, mode="edge")
  gb_pad = np.pad(gb, 1, mode="edge")
  gr_pad = np.pad(gr, 1, mode="edge")
  r_pad = np.pad(r, 1, mode="edge")

  vig_q10 = None
  if vig_lut_u32 is not None:
    # Exact GLSL: fy = min(float(oy) / 104.0, 12.0), mix(mix(...))
    lut_f = (vig_lut_u32 & 0x1FFF).astype(np.float32).reshape(13, 17)
    oy = np.arange(out_h, dtype=np.float32)[:, None]
    ox = np.arange(out_w, dtype=np.float32)[None, :]
    fy = np.minimum(oy / np.float32(104.0), np.float32(12.0))
    r0 = np.minimum(11, fy.astype(np.int32))
    wy = fy - r0.astype(np.float32)
    fx = np.minimum(ox / np.float32(104.0), np.float32(16.0))
    c0 = np.minimum(15, fx.astype(np.int32))
    wx = fx - c0.astype(np.float32)
    g00 = lut_f[r0, c0]
    g01 = lut_f[r0, c0 + 1]
    g10 = lut_f[r0 + 1, c0]
    g11 = lut_f[r0 + 1, c0 + 1]
    top = g00 * (np.float32(1.0) - wx) + g01 * wx
    bot = g10 * (np.float32(1.0) - wx) + g11 * wx
    gf = top * (np.float32(1.0) - wy) + bot * wy
    vig_q10 = np.clip((gf + np.float32(0.5)).astype(np.int32), 0, 8191)

  rc, gc, bc = _eval_core_bayer_and_ccm(b_pad, gb_pad, gr_pad, r_pad, vig_q10)

  # Exact GLSL eval_gamma(): (10.0 * fx) / (1.0 + 9.0 * fx) in float32
  def eval_gamma_glsl(v: np.ndarray) -> np.ndarray:
    fx = v.astype(np.float32) / np.float32(4095.0)
    fy = (np.float32(10.0) * fx) / (np.float32(1.0) + np.float32(9.0) * fx)
    return np.clip((fy * np.float32(255.0) + np.float32(0.5)).astype(np.int32), 0, 255)

  r8, g8, b8 = eval_gamma_glsl(rc), eval_gamma_glsl(gc), eval_gamma_glsl(bc)
  y8 = (16 + ((66 * r8 + 130 * g8 + 26 * b8 + 128) >> 8)).astype(np.uint32)

  # Pack 4x2 thread outputs into R32UI words (matching imageStore(u_y_out/u_uv_out))
  y_words = np.ascontiguousarray(
      (y8[:, 0::4] | (y8[:, 1::4] << 8) | (y8[:, 2::4] << 16) | (y8[:, 3::4] << 24)).astype(np.uint32)
  )
  y_plane = y_words.view(np.uint8).reshape(out_h, out_w)

  ra = (r8[0::2, 0::2] + r8[0::2, 1::2] + r8[1::2, 0::2] + r8[1::2, 1::2] + 2) >> 2
  ga = (g8[0::2, 0::2] + g8[0::2, 1::2] + g8[1::2, 0::2] + g8[1::2, 1::2] + 2) >> 2
  ba = (b8[0::2, 0::2] + b8[0::2, 1::2] + b8[1::2, 0::2] + b8[1::2, 1::2] + 2) >> 2
  du = -38 * ra - 74 * ga + 112 * ba
  dv = 112 * ra - 94 * ga - 18 * ba
  u8 = ((32768 + du + 128) >> 8).astype(np.uint32)
  v8 = ((32768 + dv + 128) >> 8).astype(np.uint32)
  uv_words = np.ascontiguousarray(
      (u8[:, 0::2] | (v8[:, 0::2] << 8) | (u8[:, 1::2] << 16) | (v8[:, 1::2] << 24)).astype(np.uint32)
  )
  uv_plane = uv_words.view(np.uint8).reshape(out_h // 2, out_w)

  # Fused per-thread 4x2 AE histogram logic matching GLSL shader exactly
  ae_x0 = max(0, ae_xywh[0])
  ae_y0 = max(0, ae_xywh[1])
  ae_x1 = min(ae_xywh[0] + ae_xywh[2], out_w)
  ae_y1 = min(ae_xywh[1] + ae_xywh[3], out_h)
  g_hist = np.zeros(256, dtype=np.uint32)
  if ae_x0 < ae_x1 and ae_y0 < ae_y1:
    ae_k = ae_x0 & 3
    tx = np.arange(out_w // 4, dtype=np.int32)
    ax = tx * 4 + ae_k
    x_mask = (ax >= ae_x0) & (ax < ae_x1)
    valid_ax = ax[x_mask]

    ty = np.arange(out_h // 2, dtype=np.int32)
    for row_off in (0, 1):
      oy = ty * 2 + row_off
      y_mask = (oy >= ae_y0) & (oy < ae_y1) & (((oy - ae_y0) & 3) == 0)
      valid_oy = oy[y_mask]
      if valid_oy.size > 0 and valid_ax.size > 0:
        sampled = y_plane[np.ix_(valid_oy, valid_ax)].ravel()
        g_hist += np.bincount(sampled, minlength=256).astype(np.uint32)

  return y_plane, uv_plane, g_hist, int(g_hist.sum())


def grey_fraction_from_hist(hist: np.ndarray, total: int, max_bin: int = 255) -> float:
  if total == 0:
    return 0.125
  eff_total = total
  if max_bin < 255:
    non_sat = int(hist[:max_bin + 1].sum())
    if non_sat >= total * 35 // 100:
      eff_total = non_sat
    else:
      max_bin = 255
  half = eff_total // 2
  acc = 0
  med = 0
  for med in range(max_bin, -1, -1):
    acc += int(hist[med])
    if acc >= half:
      break
  return med / 256.0


def supports_geometry_py(raw_w: int, raw_h: int, raw_stride: int,
                         out_w: int, out_h: int, y_stride: int, uv_offset: int) -> bool:
  if out_w == 0 or out_h == 0:
    return False
  if raw_w != out_w * 2 or raw_h != out_h * 2:
    return False
  if (out_w % 4) != 0 or (out_h % 2) != 0:
    return False
  if (raw_stride % 64) != 0 or raw_stride < (raw_w * 3) // 2:
    return False
  if (y_stride % 64) != 0 or y_stride < out_w:
    return False
  if (uv_offset % 64) != 0:
    return False
  return True


class TestGpuIspMath(unittest.TestCase):
  @classmethod
  def setUpClass(cls) -> None:
    cls.vig_lut = parse_vig_lut_from_header(GPU_ISP_H)
    cls.shader_src = extract_glsl_shader(GPU_ISP_CC)

  def test_vig_lut_matches_os04c10_sensor_source(self) -> None:
    sensor_text = OS04C10_CC.read_text(encoding="utf-8")
    m = re.search(r"vignetting_lut\s*=\s*\{([^}]+)\}", sensor_text)
    self.assertIsNotNone(m)
    sensor_vals = np.array([int(t, 16) for t in re.findall(r"0x[0-9a-fA-F]+", m.group(1))], dtype=np.uint32)
    self.assertTrue(np.array_equal(self.vig_lut, sensor_vals))

  def test_shader_structure_invariants(self) -> None:
    self.assertIn("#version 310 es", self.shader_src)
    self.assertIn("local_size_x = 16, local_size_y = 8", self.shader_src)
    self.assertIn("layout(r32ui, binding = 0)", self.shader_src)
    self.assertIn("layout(r32ui, binding = 1)", self.shader_src)
    self.assertIn("layout(r32ui, binding = 2)", self.shader_src)
    self.assertIn("shared uint s_gamma[64];", self.shader_src)
    self.assertIn("shared uint s_hist[256];", self.shader_src)
    self.assertIn("eval_row4", self.shader_src)
    self.assertIn("highp uint y0, y1, y2, y3;", self.shader_src)

  def test_raw12p_r32ui_unpack_exact(self) -> None:
    rng = np.random.default_rng(12345)
    out_w, out_h = 1344, 32
    b = rng.integers(0, 4096, size=(out_h, out_w), dtype=np.int32)
    gb = rng.integers(0, 4096, size=(out_h, out_w), dtype=np.int32)
    gr = rng.integers(0, 4096, size=(out_h, out_w), dtype=np.int32)
    r = rng.integers(0, 4096, size=(out_h, out_w), dtype=np.int32)
    raw = pack_sbggr12p(b, gb, gr, r, raw_stride=4032)

    ub, ugb, ugr, ur = gpu_shader_unpack_r32ui(raw, out_w, out_h)
    self.assertTrue(np.array_equal(ub, b))
    self.assertTrue(np.array_equal(ugb, gb))
    self.assertTrue(np.array_equal(ugr, gr))
    self.assertTrue(np.array_equal(ur, r))

  def test_gradients_no_vignetting_matches_neon(self) -> None:
    out_w, out_h = 256, 128
    xs = np.linspace(0, 4095, out_w, dtype=np.int32)[None, :]
    ys = np.linspace(0, 4095, out_h, dtype=np.int32)[:, None]
    b = np.clip((xs + ys // 3) % 4096, 0, 4095).astype(np.int32)
    gb = np.clip((xs // 2 + ys) % 4096, 0, 4095).astype(np.int32)
    gr = np.clip((gb + 12) % 4096, 0, 4095).astype(np.int32)
    r = np.clip((4095 - xs + ys // 2) % 4096, 0, 4095).astype(np.int32)
    raw = pack_sbggr12p(b, gb, gr, r)
    ae_rect = (17, 13, 200, 96)

    y_gpu, uv_gpu, h_gpu, t_gpu = gpu_shader_model(raw, out_w, out_h, None, ae_rect)
    y_exact, uv_exact, h_exact, t_exact = cpu_neon_reference(raw, out_w, out_h, None, ae_rect, use_gamma64=False)
    y_neon, uv_neon, h_neon, t_neon = cpu_neon_reference(raw, out_w, out_h, None, ae_rect, use_gamma64=True)

    self.assertEqual(int(np.max(np.abs(y_gpu.astype(int) - y_exact.astype(int)))), 0)
    self.assertEqual(int(np.max(np.abs(uv_gpu.astype(int) - uv_exact.astype(int)))), 0)
    self.assertTrue(np.array_equal(h_gpu, h_exact))
    self.assertEqual(t_gpu, t_exact)

    self.assertLessEqual(int(np.max(np.abs(y_gpu.astype(int) - y_neon.astype(int)))), 1)
    self.assertLessEqual(int(np.max(np.abs(uv_gpu.astype(int) - uv_neon.astype(int)))), 1)
    self.assertEqual(t_gpu, t_neon)
    self.assertLessEqual(abs(grey_fraction_from_hist(h_gpu, t_gpu, 210) - grey_fraction_from_hist(h_neon, t_neon, 210)), 1.0 / 256.0)

  def test_hot_pixel_clamping_all_bayer_channels(self) -> None:
    out_w, out_h = 128, 64
    base = np.full((out_h, out_w), 600, dtype=np.int32)
    b, gb, gr, r = base.copy(), base.copy(), base.copy(), base.copy()

    # Inject extreme hot pixels across interior, edges, and corners on every channel
    for (py, px) in [(0, 0), (0, out_w - 1), (out_h - 1, 0), (out_h - 1, out_w - 1), (10, 10), (31, 63), (32, 64)]:
      b[py, px] = 4095
      r[py, px] = 4095
    for (py, px) in [(5, 5), (20, 40), (45, 90)]:
      gb[py, px] = 4095
    for (py, px) in [(6, 7), (21, 41), (46, 91)]:
      gr[py, px] = 4095
    # Simultaneous Gb + Gr spike at same cell to verify sequential gb00 -> gr00 clamp ordering
    gb[16, 16] = 4095
    gr[16, 16] = 4095

    raw = pack_sbggr12p(b, gb, gr, r)
    ae_rect = (0, 0, out_w, out_h)

    y_gpu, uv_gpu, h_gpu, t_gpu = gpu_shader_model(raw, out_w, out_h, None, ae_rect)
    y_exact, uv_exact, h_exact, t_exact = cpu_neon_reference(raw, out_w, out_h, None, ae_rect, use_gamma64=False)
    y_neon, uv_neon, _, _ = cpu_neon_reference(raw, out_w, out_h, None, ae_rect, use_gamma64=True)

    self.assertEqual(int(np.max(np.abs(y_gpu.astype(int) - y_exact.astype(int)))), 0)
    self.assertEqual(int(np.max(np.abs(uv_gpu.astype(int) - uv_exact.astype(int)))), 0)
    self.assertTrue(np.array_equal(h_gpu, h_exact))
    self.assertEqual(t_gpu, t_exact)
    self.assertLessEqual(int(np.max(np.abs(y_gpu.astype(int) - y_neon.astype(int)))), 1)
    self.assertLessEqual(int(np.max(np.abs(uv_gpu.astype(int) - uv_neon.astype(int)))), 1)
    # Verify hot pixel at (10, 10) was actually clamped well below saturated white (237)
    self.assertLess(int(y_gpu[10, 10]), 210)

  def test_full_os04c10_frame_with_cam1_vignetting_and_partial_workgroup(self) -> None:
    """Tests exact OS04C10 1344x760 (21x48 workgroups, 48*8=384 > 380) with Cam 1 vignetting."""
    out_w, out_h = 1344, 760
    rng = np.random.default_rng(2026)
    # Smooth sky-to-road scene with realistic texture + noise spanning full 12-bit dynamic range
    row_ramp = np.linspace(2200, 350, out_h, dtype=np.int32)[:, None]
    col_wave = (300.0 * np.sin(np.linspace(0, 4.0 * np.pi, out_w))).astype(np.int32)[None, :]
    base = np.clip(row_ramp + col_wave, 120, 3600)
    b = np.clip(base + rng.integers(-80, 81, size=(out_h, out_w)), 0, 4095).astype(np.int32)
    gb = np.clip(base + rng.integers(-60, 61, size=(out_h, out_w)), 0, 4095).astype(np.int32)
    gr = np.clip(base + rng.integers(-60, 61, size=(out_h, out_w)), 0, 4095).astype(np.int32)
    r = np.clip(base + rng.integers(-80, 81, size=(out_h, out_w)), 0, 4095).astype(np.int32)

    raw = pack_sbggr12p(b, gb, gr, r, raw_stride=4032)
    self.assertEqual(raw.shape, (1520, 4032))

    # Cam 1 narrow AE rect (unaligned coordinates)
    ae_rect = (113, 97, 1118, 566)
    y_gpu, uv_gpu, h_gpu, t_gpu = gpu_shader_model(raw, out_w, out_h, self.vig_lut, ae_rect)
    y_exact, uv_exact, h_exact, t_exact = cpu_neon_reference(raw, out_w, out_h, self.vig_lut, ae_rect, use_gamma64=False)
    y_neon, uv_neon, h_neon, t_neon = cpu_neon_reference(raw, out_w, out_h, self.vig_lut, ae_rect, use_gamma64=True)

    self.assertEqual(int(np.max(np.abs(y_gpu.astype(int) - y_exact.astype(int)))), 0)
    self.assertEqual(int(np.max(np.abs(uv_gpu.astype(int) - uv_exact.astype(int)))), 0)
    self.assertTrue(np.array_equal(h_gpu, h_exact))
    self.assertEqual(t_gpu, t_exact)

    # Against NEON 64-segment piecewise-linear gamma LUT: exact analytic curve is within <= 1
    # on >= 99.99% of pixels (the sole 2-LSB case in [0..4095] is code i=30 where NEON's chord
    # under-estimates 17.53 as 16 vs true 18).
    y_diff_neon = np.abs(y_gpu.astype(int) - y_neon.astype(int))
    uv_diff_neon = np.abs(uv_gpu.astype(int) - uv_neon.astype(int))
    self.assertLessEqual(int(np.percentile(y_diff_neon, 99.99)), 1)
    self.assertLessEqual(int(np.max(uv_diff_neon)), 1)
    self.assertEqual(t_gpu, t_neon)
    self.assertLessEqual(abs(grey_fraction_from_hist(h_gpu, t_gpu) - grey_fraction_from_hist(h_neon, t_neon)), 1.0 / 256.0)

    # Confirm vignetting boosted corners relative to non-vignetted output
    y_novig, _, _, _ = gpu_shader_model(raw, out_w, out_h, None, ae_rect)
    self.assertGreater(int(y_gpu[out_h - 1, out_w - 1]), int(y_novig[out_h - 1, out_w - 1]))

  def test_gamma_analytic_vs_neon64_full_domain(self) -> None:
    t_base, t_diff = _build_gamma64_luts()
    codes = np.arange(4096, dtype=np.int32)
    neon64 = (((t_base[codes >> 6].astype(np.int32) << 6) + t_diff[codes >> 6].astype(np.int32) * (codes & 63) + 32) >> 6)
    fx = codes.astype(np.float32) / np.float32(4095.0)
    analytic = np.clip((((10.0 * fx) / (1.0 + 9.0 * fx)) * 255.0 + 0.5).astype(np.int32), 0, 255)
    diff = np.abs(analytic - neon64)
    # 4095/4096 codes have abs_diff <= 1; only code 30 hits 64-seg chord sag (16 vs exact 17.53 -> 18)
    self.assertEqual(np.where(diff > 1)[0].tolist(), [30])
    self.assertEqual(int(diff[30]), 2)

  def test_ae_histogram_all_phase_alignments(self) -> None:
    out_w, out_h = 96, 48
    rng = np.random.default_rng(77)
    b = rng.integers(100, 3900, size=(out_h, out_w), dtype=np.int32)
    gb = rng.integers(100, 3900, size=(out_h, out_w), dtype=np.int32)
    gr = rng.integers(100, 3900, size=(out_h, out_w), dtype=np.int32)
    r = rng.integers(100, 3900, size=(out_h, out_w), dtype=np.int32)
    raw = pack_sbggr12p(b, gb, gr, r)

    for x0 in range(4):
      for y0 in range(4):
        ae_rect = (x0 + 4, y0 + 2, 73, 35)
        _, _, h_gpu, t_gpu = gpu_shader_model(raw, out_w, out_h, None, ae_rect)
        _, _, h_exact, t_exact = cpu_neon_reference(raw, out_w, out_h, None, ae_rect, use_gamma64=False)
        self.assertEqual(t_gpu, t_exact, f"AE total mismatch at phase ({x0},{y0})")
        self.assertTrue(np.array_equal(h_gpu, h_exact), f"AE hist mismatch at phase ({x0},{y0})")

  def test_geometry_alignment_guard(self) -> None:
    # OS04C10 on mici: accepted
    self.assertTrue(supports_geometry_py(2688, 1520, 4032, 1344, 760, 1408, 1081344))
    # OX03C10 on tizi: raw_stride=2896 (not 64B aligned) and 1:1 scale -> cleanly rejected for CPU fallback
    self.assertFalse(supports_geometry_py(1928, 1224, 2896, 1928, 1208, 2048, 2490368))
    self.assertFalse(supports_geometry_py(2688, 1520, 4048, 1344, 760, 1408, 1081344))


class TestHardwareMainlineGovernors(unittest.TestCase):
  def test_hardware_py_syntax_and_governor_logic(self) -> None:
    hw_path = REPO_ROOT / "openpilot" / "common" / "hardware" / "comma" / "hardware.py"
    source = hw_path.read_text(encoding="utf-8")
    compile(source, str(hw_path), "exec")
    self.assertIn("QCOM_GPU_GOV", source)
    self.assertIn("QCOM_GPU_MAX_FREQ", source)
    self.assertIn("QCOM_CPU_GOV", source)
    self.assertIn("rate_limit_us", source)
    self.assertIn("simple_ondemand", source)
    self.assertIn("schedutil", source)

    # Extract and exercise _configure_mainline_gpu_devfreq in isolation with mocked sysfs
    m = re.search(r"def _configure_mainline_gpu_devfreq\(.*?(?=\n\nclass |\n\ndef )", source, re.DOTALL)
    self.assertIsNotNone(m)
    writes: list[tuple[str, str]] = []
    fake_files = {
      "/sys/class/devfreq/5000000.gpu/governor": "performance\n",
      "/sys/class/devfreq/5000000.gpu/available_governors": "simple_ondemand performance powersave\n",
      "/sys/class/devfreq/5000000.gpu/max_freq": "710000000\n",
      "/sys/class/devfreq/5000000.gpu/available_frequencies": "257000000 342000000 596000000 675000000 710000000\n",
    }

    class FakePath:
      def __init__(self, p: str):
        self.p = p
      def read_text(self) -> str:
        return fake_files[self.p]

    ns = {
      "os": os,
      "Path": FakePath,
      "_write_if_exists": lambda val, p: writes.append((val, p)) if p in fake_files else None,
    }
    exec(m.group(0), ns)
    fn = ns["_configure_mainline_gpu_devfreq"]

    with mock.patch("os.path.exists", side_effect=lambda p: p in fake_files):
      with mock.patch.dict(os.environ, {}, clear=True):
        writes.clear()
        fn(False)
        self.assertIn(("simple_ondemand", "/sys/class/devfreq/5000000.gpu/governor"), writes)
        self.assertIn(("710000000", "/sys/class/devfreq/5000000.gpu/max_freq"), writes)

      with mock.patch.dict(os.environ, {"QCOM_GPU_GOV": "performance", "QCOM_GPU_MAX_FREQ": "596000000"}, clear=True):
        writes.clear()
        fn(False)
        self.assertIn(("performance", "/sys/class/devfreq/5000000.gpu/governor"), writes)
        self.assertIn(("596000000", "/sys/class/devfreq/5000000.gpu/max_freq"), writes)

      with mock.patch.dict(os.environ, {"QCOM_GPU_GOV": "performance", "QCOM_GPU_MAX_FREQ": "675"}, clear=True):
        writes.clear()
        fn(True)
        # Powersave always forces simple_ondemand
        self.assertIn(("simple_ondemand", "/sys/class/devfreq/5000000.gpu/governor"), writes)
        self.assertIn(("675000000", "/sys/class/devfreq/5000000.gpu/max_freq"), writes)


if __name__ == "__main__":
  unittest.main()
