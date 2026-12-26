"""CDNA VOP3 instruction coverage.

Exercises generated CDNA pcode end-to-end in the emulator and compares against
gfx942/gfx950 hardware when USE_HW=1.
"""
import ctypes, struct, unittest
import tinygrad.runtime.autogen.amd.cdna.ins as cdna
from tinygrad.renderer.amd.dsl import NULL
from test.amd.hw.helpers import USE_HW, assemble
from test.mockgpu.amd.emu import run_asm
from test.helpers import run_schedule

def _code(instructions: list, out_reg: int = 2) -> list:
  return [
    cdna.s_mov_b32(cdna.s[80], cdna.s[0]),
    cdna.s_mov_b32(cdna.s[81], cdna.s[1]),
    cdna.v_mov_b32_e32(cdna.v[255], cdna.v[0]),
    *instructions,
    cdna.s_load_dwordx2(cdna.s[92:93], cdna.s[80:81], 0, soffset=NULL, imm=1),
    cdna.s_waitcnt(0),
    cdna.v_lshlrev_b32_e32(cdna.v[240], 2, cdna.v[255]),
    cdna.global_store_dword(addr=cdna.v[240], data=cdna.v[out_reg], saddr=cdna.s[92:93], offset=0),
    cdna.s_endpgm(),
  ]

def _hw_dev(arch: str = "cdna4"):
  from tinygrad.device import Device
  dev = Device["AMD"]
  if dev.arch != (hw_arch := {"cdna3": "gfx942", "cdna4": "gfx950"}[arch]): raise unittest.SkipTest(f"requires {hw_arch} hardware")
  return dev

def _run_emu(instructions: list, out_reg: int = 2, lanes: int = 1, arch: str = "cdna4") -> list[int]:
  out_buf = (ctypes.c_uint32 * lanes)(*([0] * lanes))
  args = (ctypes.c_uint64 * 1)(ctypes.addressof(out_buf))
  code = assemble(_code(instructions, out_reg))
  kernel_buf = (ctypes.c_char * len(code)).from_buffer_copy(code)
  result = run_asm(ctypes.addressof(kernel_buf), len(code), 1, 1, 1, lanes, 1, 1, ctypes.addressof(args),
                   0x19c | (128 << 15), 0x10000, arch=arch)
  assert result == 0, f"run_asm failed with {result}"
  return list(out_buf)

def _run_hw(instructions: list, out_reg: int = 2, lanes: int = 1, arch: str = "cdna4") -> list[int]:
  from tinygrad.device import Buffer
  from tinygrad.dtype import dtypes, AddrSpace
  from tinygrad.uop.ops import UOp, Ops, KernelInfo

  dev = _hw_dev(arch)
  out_gpu = Buffer(dev.device, lanes * 4, preallocate=True)
  lds = UOp.placeholder((65536,), dtypes.uint8, 0, AddrSpace.LOCAL)
  sink = UOp.sink(UOp.param(0, dtypes.uint32, (lanes,)), UOp.special(lanes, "lidx0"), lds, arg=KernelInfo("test"))
  body = UOp(Ops.LINEAR, src=tuple(UOp.native(x).call() for x in _code(instructions, out_reg)))
  prg = UOp(Ops.PROGRAM, src=(sink, body))
  run_schedule(UOp(Ops.LINEAR, src=(prg.call(UOp.from_buffer(out_gpu, dtypes.uint32)),)), wait=True)
  out = out_gpu.as_memoryview()
  return list(struct.unpack(f"<{lanes}I", out))

def run_cdna_lanes(instructions: list, out_reg: int = 2, lanes: int = 64, arch: str = "cdna4") -> list[int]:
  if USE_HW: _hw_dev(arch)
  emu = _run_emu(instructions, out_reg, lanes, arch)
  if not USE_HW: return emu
  hw = _run_hw(instructions, out_reg, lanes, arch)
  if emu != hw: raise AssertionError(f"Emulator vs Hardware mismatch: emu={[hex(x) for x in emu]} hw={[hex(x) for x in hw]}")
  return hw

def run_cdna(instructions: list, out_reg: int = 2, arch: str = "cdna4") -> int: return run_cdna_lanes(instructions, out_reg, 1, arch)[0]

class TestCDNAVOP3(unittest.TestCase):
  arch = "cdna4"
  def setUp(self):
    if USE_HW: _hw_dev(self.arch)
  def test_cvt_pk_fp8_f32_preserves_upper_half(self):
    """V_CVT_PK_FP8_F32 with OPSEL[3]=0 writes only D[15:0]."""
    out = run_cdna([
      cdna.s_mov_b32(cdna.s[0], 0xdeadbeef),
      cdna.v_mov_b32_e32(cdna.v[2], cdna.s[0]),
      cdna.v_mov_b32_e32(cdna.v[0], 1.0),
      cdna.v_mov_b32_e32(cdna.v[1], 2.0),
      cdna.v_cvt_pk_fp8_f32(cdna.v[2], cdna.v[0], cdna.v[1]),
    ], arch=self.arch)
    self.assertEqual(out, 0xdead4840 if self.arch == "cdna3" else 0xdead4038)

  def test_cvt_pk_bf8_f32_overflow_and_inf(self):
    """V_CVT_PK_BF8_F32 converts finite overflow and infinities to E5M2 infinities (NaN for gfx942 FNUZ)."""
    for name, bits, expected in [
      ("finite_overflow", 0x47700000, 0x7c),
      ("pos_inf", 0x7f800000, 0x7c),
      ("neg_inf", 0xff800000, 0xfc),
    ]:
      with self.subTest(name=name):
        out = run_cdna([
          cdna.s_mov_b32(cdna.s[0], 0xdeadbeef),
          cdna.v_mov_b32_e32(cdna.v[2], cdna.s[0]),
          cdna.s_mov_b32(cdna.s[0], bits),
          cdna.v_mov_b32_e32(cdna.v[0], cdna.s[0]),
          cdna.v_mov_b32_e32(cdna.v[1], 1.0),
          cdna.v_cvt_pk_bf8_f32(cdna.v[2], cdna.v[0], cdna.v[1]),
        ], arch=self.arch)
        self.assertEqual(out, 0xdead4080 if self.arch == "cdna3" else 0xdead3c00 | expected)

  def test_cvt_f32_fp8_bf8_0x80(self):
    """0x80 is -0 in OCP fp8/bf8 and NaN in gfx942 FNUZ, which converts to -NaN."""
    for op in (cdna.v_cvt_f32_fp8_e32, cdna.v_cvt_f32_bf8_e32):
      with self.subTest(op=op.args[0].name):
        out = run_cdna([cdna.v_mov_b32_e32(cdna.v[0], 0x80), op(cdna.v[2], cdna.v[0])], arch=self.arch)
        self.assertEqual(out, 0xffc00000 if self.arch == "cdna3" else 0x80000000)

  def test_cvt_fp8_bf8_neg_zero_and_subnormal(self):
    """-0.0 and negative underflow become +0 (0x00) in FNUZ vs -0 (0x80) in OCP; subnormals round-trip with arch bias."""
    for to_f32, to_pk, f32_cdna3, f32_cdna4 in [
      (cdna.v_cvt_f32_fp8_e32, cdna.v_cvt_pk_fp8_f32, 0xba800000, 0xbb000000),  # -2^-10 vs -2^-9
      (cdna.v_cvt_f32_bf8_e32, cdna.v_cvt_pk_bf8_f32, 0xb7000000, 0xb7800000),  # -2^-17 vs -2^-16
    ]:
      with self.subTest(op=to_pk.args[0].name):
        neg_zero_pk = run_cdna([
          cdna.v_mov_b32_e32(cdna.v[2], 0),
          cdna.s_mov_b32(cdna.s[0], 0x80000000), cdna.v_mov_b32_e32(cdna.v[0], cdna.s[0]),  # -0.0
          cdna.s_mov_b32(cdna.s[0], 0xaf5be6ff), cdna.v_mov_b32_e32(cdna.v[1], cdna.s[0]),  # -1e-10 (underflows to 0)
          to_pk(cdna.v[2], cdna.v[0], cdna.v[1]),
        ], arch=self.arch)
        self.assertEqual(neg_zero_pk, 0x0000 if self.arch == "cdna3" else 0x8080)
        sub_f32 = run_cdna([cdna.v_mov_b32_e32(cdna.v[0], 0x81), to_f32(cdna.v[2], cdna.v[0])], arch=self.arch)
        expected_f32 = f32_cdna3 if self.arch == "cdna3" else f32_cdna4
        self.assertEqual(sub_f32, expected_f32)
        sub_pk = run_cdna([
          cdna.v_mov_b32_e32(cdna.v[2], 0),
          cdna.s_mov_b32(cdna.s[0], expected_f32), cdna.v_mov_b32_e32(cdna.v[0], cdna.s[0]),
          cdna.s_mov_b32(cdna.s[0], expected_f32 & 0x7fffffff), cdna.v_mov_b32_e32(cdna.v[1], cdna.s[0]),
          to_pk(cdna.v[2], cdna.v[0], cdna.v[1]),
        ], arch=self.arch)
        self.assertEqual(sub_pk, 0x0181)

class TestCDNA3VOP3(TestCDNAVOP3): arch = "cdna3"

# CDNA has no RDNA true16: v128+ in a 16-bit e32 operand is that register, not the hi half of v[n-128]
class TestCDNATrue16(unittest.TestCase):
  def test_v_add_f16_e32(self):
    out = run_cdna([
      cdna.v_mov_b32_e32(cdna.v[130], 0x4000),  # 2.0
      cdna.v_mov_b32_e32(cdna.v[131], 0x4200),  # 3.0
      cdna.v_add_f16_e32(cdna.v[132], cdna.v[130], cdna.v[131]),
      cdna.v_mov_b32_e32(cdna.v[2], cdna.v[132]),
    ])
    self.assertEqual(out & 0xffff, 0x4500)  # 5.0

  def test_v_cmp_lt_f16_e32(self):
    out = run_cdna([
      cdna.v_mov_b32_e32(cdna.v[130], 0x4000),  # 2.0
      cdna.v_mov_b32_e32(cdna.v[131], 0x4200),  # 3.0
      cdna.v_cmp_lt_f16_e32(cdna.v[130], cdna.v[131]),
      cdna.s_nop(1),
      cdna.v_mov_b32_e32(cdna.v[2], cdna.VCC_LO),
    ])
    self.assertEqual(out & 1, 1)

if __name__ == "__main__":
  unittest.main()
