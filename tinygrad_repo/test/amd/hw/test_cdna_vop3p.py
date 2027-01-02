#!/usr/bin/env python3
import unittest
import tinygrad.runtime.autogen.amd.cdna.ins as cdna
from test.amd.hw.helpers import f2i
from test.amd.hw.test_cdna_vop3 import run_cdna_lanes

class TestCDNAMFMA(unittest.TestCase):
  def test_mfma_f32_32x32x8_f16_layout(self):
    # A[i][0] = i, B[0][j] = 1, other k = 0 -> D[i][j] = i, in register (i//8)*4 + i%4 of lane j + 32*((i//4)%2)
    code = [
      cdna.v_cvt_f32_u32_e32(cdna.v[10], cdna.v[255]),
      cdna.v_cvt_f16_f32_e32(cdna.v[10], cdna.v[10]),
      cdna.v_mov_b32_e32(cdna.v[12], 0x3c00),
      cdna.v_cmp_gt_u32_e32(32, cdna.v[255]),
      cdna.s_nop(1),
      cdna.v_cndmask_b32_e32(cdna.v[10], 0, cdna.v[10]),
      cdna.v_cndmask_b32_e32(cdna.v[12], 0, cdna.v[12]),
      cdna.v_mov_b32_e32(cdna.v[11], 0),
      cdna.v_mov_b32_e32(cdna.v[13], 0),
      cdna.s_nop(4),
      cdna.v_mfma_f32_32x32x8_f16(cdna.v[16:31], cdna.v[10:11], cdna.v[12:13], 0),
      *[cdna.s_nop(7)] * 4,
    ]
    for r in (0, 7, 9, 14):
      out = run_cdna_lanes(code, out_reg=16 + r)
      self.assertEqual(out, [f2i(r//4*8 + l//32*4 + r%4) for l in range(64)], f"v[{16 + r}]")

if __name__ == "__main__":
  unittest.main()
