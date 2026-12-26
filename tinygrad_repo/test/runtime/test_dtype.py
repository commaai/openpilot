import unittest, math
import numpy as np
import torch
from typing import Any, List
from tinygrad.helpers import getenv, DEBUG, EMULATED_DTYPES, DEV
from tinygrad.dtype import DType, DTYPES_DICT, least_upper_dtype, fp8_to_float, float_to_fp8, _to_np_dtype, _to_torch_dtype, truncate
from tinygrad.renderer.ptx import PTXRenderer
from tinygrad.renderer.nir import NIRRenderer
from tinygrad import Context, Device, Tensor, dtypes
from hypothesis import given, settings, strategies as strat
from test.helpers import rand_for_dtype, min_normal
from test.runtime.test_dtype_spec import _assert_eq, core_dtypes, FP8E4M3_MAX, FP8E5M2_MAX, FP8E4M3FNUZ_MAX, FP8E5M2FNUZ_MAX
import pytest
pytestmark = pytest.mark.filterwarnings("ignore")

settings.register_profile("my_profile", max_examples=getenv("TEST_MAX_EXAMPLES", 50), deadline=None, derandomize=getenv("DERANDOMIZE_CI", False))
settings.load_profile("my_profile")

supported_dtypes = Device[Device.DEFAULT].renderer.supported_dtypes()

def get_available_cast_dtypes(dtype: DType) -> List[DType]:
  emulatable = dtypes.fp8s+(dtypes.half,dtypes.bfloat16,dtypes.long)
  dts = [v for v in dict.fromkeys(DTYPES_DICT.values()) if v != dtype and (v in supported_dtypes or v in emulatable)]
  if dtype in (dtypes.long, dtypes.ulong) and (dtype not in supported_dtypes or dtypes.long in EMULATED_DTYPES.tolist(dtypes)):
    return [dt for dt in dts if dt != dtypes.double] # can't bitcast with no 64-bit support
  if dtype not in supported_dtypes and dtype not in dtypes.fp8s+(dtypes.half,dtypes.bfloat16): return []
  return dts

def _to_torch_storage(a:Tensor) -> torch.Tensor:
  # tolist() of an fp8 Tensor gives floats, so convert and store in uint8
  if a.dtype in dtypes.fp8s: return torch.tensor([float_to_fp8(x, a.dtype) for x in a.flatten().tolist()], dtype=torch.uint8).reshape(a.shape)
  return torch.tensor(a.tolist(), dtype=_to_torch_dtype(a.dtype))

def _test_to_np(a:Tensor, np_dtype, target):
  if DEBUG >= 2: print(a)
  na = a.numpy()
  if DEBUG >= 2: print(na, na.dtype, a.uop.base.realized)
  try:
    assert na.dtype == np_dtype
    np.testing.assert_allclose(na, target)
  except AssertionError as e:
    raise AssertionError(f"\ntensor {a.numpy()} does not match target {target} with np_dtype {np_dtype}") from e

def _test_op(fxn, target_dtype:DType, target):
  _assert_eq(fxn(), target_dtype, target)
def _test_cast(a:Tensor, target_dtype:DType):
  if a.is_floating_point() and dtypes.is_unsigned(target_dtype):
    # converting negative float to unsigned integer is undefined
    a = a.abs()
  if a.is_floating_point() and dtypes.is_float(target_dtype) and (mn:=min_normal(target_dtype)) >= min_normal(a.dtype):
    # subnormals are zero, so an input below the target's min normal casts to 0
    a = (a.abs() < mn).where(0, a)

  expected = list(a.numpy().astype(_to_np_dtype(target_dtype)))
  if target_dtype in dtypes.fp8s: expected = [truncate[target_dtype](x) for x in expected]
  _test_op(lambda: a.cast(target_dtype), target_dtype, expected)
def _test_bitcast(a:Tensor, target_dtype:DType):
  expected = _to_torch_storage(a).view(_to_torch_dtype(target_dtype)).tolist()
  if target_dtype in dtypes.fp8s: expected = [fp8_to_float(x, target_dtype) for x in expected]
  _test_op(lambda: a.bitcast(target_dtype), target_dtype, expected)

class TestDType(unittest.TestCase):
  DTYPE: Any = None
  DATA: Any = None
  @classmethod
  def setUpClass(cls):
    if cls.DTYPE is None: raise unittest.SkipTest("base class")
    cls.DATA = rand_for_dtype(cls.DTYPE, 0x10, allow_subnormal=cls.DTYPE in supported_dtypes and cls.DTYPE not in dtypes.fp8s)

  def test_to_np(self):
    a = Tensor(self.DATA, dtype=self.DTYPE)
    self.assertEqual(a.dtype, self.DTYPE)
    _test_to_np(a, _to_np_dtype(self.DTYPE), np.array(self.DATA, dtype=_to_np_dtype(self.DTYPE)))

  def test_const_kernel(self):
    if not get_available_cast_dtypes(self.DTYPE): raise unittest.SkipTest("dtype does not run here")
    for value in ([1, 1e-5] if dtypes.is_float(self.DTYPE) else [1]):
      _assert_eq(Tensor.full((4,4), value, dtype=self.DTYPE).clone(), self.DTYPE, np.full((4,4), truncate[self.DTYPE](value)))

  def test_max_reduce(self):
    # NOOPT keeps the reduce a loop with an accumulator; the rows are nondecreasing, so the max of each is its last element
    with Context(NOOPT=1):
      t = Tensor(list(range(8))).cast(self.DTYPE).reshape(2, 4).contiguous()
      self.assertEqual(t.max(axis=1).tolist(), t[:, -1].tolist())

  def test_pad_vector_rows(self):
    self.assertEqual(Tensor([1]*8, dtype=self.DTYPE).reshape(2, 4).pad(((1, 0), (0, 0))).contiguous().tolist(), [[0]*4, [1]*4, [1]*4])

  @unittest.skipIf(Device.DEFAULT == "PYTHON", "skip for now")
  @unittest.skipIf(isinstance(Device[Device.DEFAULT].renderer, (PTXRenderer, NIRRenderer)), "skip for now")
  def test_uint_overflow(self):
    if not dtypes.is_unsigned(self.DTYPE): raise unittest.SkipTest("only for unsigned")
    v = self.DTYPE.max
    _test_to_np(Tensor(v, dtype=self.DTYPE)+2, _to_np_dtype(self.DTYPE), np.array(v, dtype=_to_np_dtype(self.DTYPE))+2)
    _test_to_np(Tensor(v, dtype=self.DTYPE)*2, _to_np_dtype(self.DTYPE), np.array(v, dtype=_to_np_dtype(self.DTYPE))*2)

class _DTypePairs:
  def test_casts_from(self):
    for dtype in get_available_cast_dtypes(self.DTYPE):
      _test_cast(Tensor(self.DATA, dtype=self.DTYPE), dtype)

  def test_bitcast(self):
    if self.DTYPE == dtypes.bool: raise unittest.SkipTest("no bools in bitcast")
    for dtype in get_available_cast_dtypes(self.DTYPE):
      if dtype != dtypes.bool:
        _test_bitcast(Tensor(self.DATA[:8], dtype=self.DTYPE), dtype)

  def test_same_size_ops(self):
    for dtype in get_available_cast_dtypes(self.DTYPE):
      if dtype.itemsize == self.DTYPE.itemsize:
        _test_ops(a_dtype=self.DTYPE, b_dtype=dtype)

  def test_upcast_ops(self):
    for dtype in get_available_cast_dtypes(self.DTYPE):
      if dtype.itemsize > self.DTYPE.itemsize:
        _test_ops(a_dtype=self.DTYPE, b_dtype=dtype)

def _test_ops(a_dtype:DType, b_dtype:DType):
  target_dtype = least_upper_dtype(a_dtype, b_dtype)
  if a_dtype == dtypes.bool or b_dtype == dtypes.bool: return
  _assert_eq(Tensor([1,2,3,4], dtype=a_dtype)+Tensor([1,2,3,4], dtype=b_dtype), target_dtype, [2,4,6,8])
  _assert_eq(Tensor([[1,2],[3,4]], dtype=a_dtype)@Tensor.eye(2, dtype=b_dtype), target_dtype, [[1,2],[3,4]])

class TestFp8sConversions(unittest.TestCase):
  def test_native_fp8_conversions(self):
    for dt in (d for d in dtypes.fp8s if d in supported_dtypes):
      with self.subTest(dtype=dt):
        values = np.array([fp8_to_float(x, dt) for x in range(256)], dtype=np.float32)
        np.testing.assert_equal(Tensor(np.arange(256, dtype=np.uint8)).bitcast(dt).float().numpy(), values)
        finite = np.unique(values[np.isfinite(values)])
        midpoints = (finite[:-1] + finite[1:]) / 2
        samples = np.concatenate((finite, [-0.0], midpoints, np.nextafter(midpoints, -np.inf), np.nextafter(midpoints, np.inf))).astype(np.float32)
        expected = np.array([float_to_fp8(float(x), dt) for x in samples], dtype=np.uint8)
        np.testing.assert_equal(Tensor(samples).cast(dt).bitcast(dtypes.uint8).numpy(), expected)

  def test_min_max_representable(self):
    # e4m3 and the fnuz fp8s have no inf, so their extremes (the MAX/MIN reduce identities) are finite values that round trip
    for dt in dtypes.fp8s: self.assertEqual(Tensor([dt.min, dt.max], dtype=dt).float().tolist(), [dt.min, dt.max])

  def test_cast_rounds(self):
    for dt in dtypes.fp8s: self.assertEqual(Tensor([1.0625]).cast(dt).float().tolist(), [1.0])

  @Context(EMULATED_DTYPES="fp8e4m3,fp8e5m2,fp8e4m3fnuz,fp8e5m2fnuz")
  def test_cast_nonfinite(self):
    x = [math.inf, -math.inf, math.nan]
    for dt in dtypes.fp8s: self.assertEqual(Tensor(x).cast(dt).bitcast(dtypes.uint8).tolist(), [float_to_fp8(v, dt) for v in x])

  def test_nan_compare(self):
    for dt in dtypes.fp8s:
      self.assertEqual((Tensor([math.nan]).cast(dt).float() < 1e6).tolist(), [False])
      self.assertEqual((Tensor([math.nan]).cast(dt).realize().float() < 1e6).tolist(), [False])
      x = Tensor([True, False]).where(-math.inf, 0.).cast(dt)
      fused = (x.float() < 1).tolist()
      self.assertEqual(fused, (x.realize().float() < 1).tolist())

  @given(strat.floats(width=32, allow_subnormal=True, allow_nan=False, allow_infinity=False, min_value=-FP8E4M3_MAX, max_value=FP8E4M3_MAX))
  def test_float_to_fp8e4m3(self, x):
    np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e4m3), torch.tensor(x, dtype=torch.float8_e4m3fn).view(torch.uint8).item())

  @unittest.skip("fp8 overflow semantics are inconsistent")
  def test_float_to_fp8e4m3_extreme_values(self):
    for x in [FP8E4M3_MAX, FP8E4M3_MAX*1.01, -FP8E4M3_MAX, -FP8E4M3_MAX*1.01, math.inf, -math.inf, math.nan, -math.nan]:
      np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e4m3), torch.tensor(x, dtype=torch.float8_e4m3fn).view(torch.uint8).item())

  @given(strat.floats(width=32, allow_subnormal=True, allow_nan=False, allow_infinity=False, min_value=-FP8E5M2_MAX, max_value=FP8E5M2_MAX))
  def test_float_to_fp8e5m2(self, x):
    np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e5m2), torch.tensor(x, dtype=torch.float8_e5m2).view(torch.uint8).item())

  def test_float_to_fp8e5m2_extreme_values(self):
    for x in [FP8E5M2_MAX, FP8E5M2_MAX*1.01, -FP8E5M2_MAX, -FP8E5M2_MAX*1.01, math.inf, -math.inf, math.nan, -math.nan]:
      np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e5m2), torch.tensor(x, dtype=torch.float8_e5m2).view(torch.uint8).item())

  @given(strat.integers(min_value=0, max_value=255))
  def test_fp8e4m3_to_float(self, x):
    np.testing.assert_equal(fp8_to_float(x, dtypes.fp8e4m3), torch.tensor(x, dtype=torch.uint8).view(torch.float8_e4m3fn).float().item())

  @given(strat.integers(min_value=0, max_value=255))
  def test_fp8e5m2_to_float(self, x):
    np.testing.assert_equal(fp8_to_float(x, dtypes.fp8e5m2), torch.tensor(x, dtype=torch.uint8).view(torch.float8_e5m2).float().item())

  @given(strat.floats(width=32, allow_subnormal=True, allow_nan=False, allow_infinity=False, min_value=-FP8E4M3FNUZ_MAX, max_value=FP8E4M3FNUZ_MAX))
  def test_float_to_fp8e4m3fnuz(self, x):
    np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e4m3fnuz), torch.tensor(x, dtype=torch.float8_e4m3fnuz).view(torch.uint8).item())

  def test_float_to_fp8e4m3fnuz_extreme_values(self):
    for x in [FP8E4M3FNUZ_MAX, FP8E4M3FNUZ_MAX*1.01, -FP8E4M3FNUZ_MAX, -FP8E4M3FNUZ_MAX*1.01, math.inf, -math.inf, math.nan, 0.0, -0.0]:
      np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e4m3fnuz), torch.tensor(x, dtype=torch.float8_e4m3fnuz).view(torch.uint8).item())

  @given(strat.floats(width=32, allow_subnormal=True, allow_nan=False, allow_infinity=False, min_value=-FP8E5M2FNUZ_MAX, max_value=FP8E5M2FNUZ_MAX))
  def test_float_to_fp8e5m2fnuz(self, x):
    np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e5m2fnuz), torch.tensor(x, dtype=torch.float8_e5m2fnuz).view(torch.uint8).item())

  def test_float_to_fp8e5m2fnuz_extreme_values(self):
    for x in [FP8E5M2FNUZ_MAX, FP8E5M2FNUZ_MAX*1.01, -FP8E5M2FNUZ_MAX, -FP8E5M2FNUZ_MAX*1.01, math.inf, -math.inf, math.nan, 0.0, -0.0]:
      np.testing.assert_equal(float_to_fp8(x, dtypes.fp8e5m2fnuz), torch.tensor(x, dtype=torch.float8_e5m2fnuz).view(torch.uint8).item())

  @given(strat.integers(min_value=0, max_value=255))
  def test_fp8e4m3fnuz_to_float(self, x):
    np.testing.assert_equal(fp8_to_float(x, dtypes.fp8e4m3fnuz), torch.tensor(x, dtype=torch.uint8).view(torch.float8_e4m3fnuz).float().item())

  @given(strat.integers(min_value=0, max_value=255))
  def test_fp8e5m2fnuz_to_float(self, x):
    np.testing.assert_equal(fp8_to_float(x, dtypes.fp8e5m2fnuz), torch.tensor(x, dtype=torch.uint8).view(torch.float8_e5m2fnuz).float().item())

  def test_smallest_normals(self):
    for dt in dtypes.fp8s:
      exp1 = [(1 << dtypes.finfo(dt)[1]) + m for m in range(1 << dtypes.finfo(dt)[1])]
      self.assertEqual(Tensor(exp1, dtype=dtypes.uint8).bitcast(dt).float().tolist(), [fp8_to_float(x, dt) for x in exp1])

  def test_cast_of_zero(self):
    for dt in dtypes.fp8s:
      self.assertEqual(Tensor([0.0, -0.0]).cast(dt).bitcast(dtypes.uint8).tolist(), [0, 0 if dt in dtypes.fp8_fnuz else 0x80])

class TestBFloat16DType(unittest.TestCase):
  def test_bf16_to_float(self):
    _test_cast(Tensor([100000], dtype=dtypes.bfloat16), dtypes.float32)

  def test_float_to_bf16(self):
    _test_cast(Tensor([100000], dtype=dtypes.float32), dtypes.bfloat16)

  def test_bf16(self):
    t = Tensor([10000, -1, -1000, -10000, 20]).cast(dtypes.bfloat16)
    t.realize()
    back = t.cast(dtypes.float32)
    assert tuple(back.numpy().tolist()) == (9984., -1, -1000, -9984, 20)

  def test_bf16_floor(self): self.assertEqual(Tensor([-1.5, 2.5], dtype=dtypes.bfloat16).floor().tolist(), [-2., 2.])

class TestBFloat16DTypeCast(unittest.TestCase):
  @Context(EMULATED_DTYPES="bf16")
  def test_cast_denormal_flushes(self):
    self.assertEqual(Tensor([0x7f8000], dtype=dtypes.uint32).bitcast(dtypes.float32).cast(dtypes.bfloat16).bitcast(dtypes.uint16).tolist(), [0])

  def test_f16_to_bf16_edge_cases(self):
    edge_cases = Tensor([0.0, -0.0, float('inf'), float('-inf'), float('nan')], dtype=dtypes.float16)
    converted = edge_cases.cast(dtypes.bfloat16).cast(dtypes.float32)
    np.testing.assert_equal(converted.numpy(), edge_cases.cast(dtypes.float32).numpy())

  def test_f16_to_bf16_range_precision(self):
    large_value = Tensor([65504.0], dtype=dtypes.float16)  # Max representable in float16
    small_value = Tensor([6.1035e-5], dtype=dtypes.float16)  # Smallest positive normal float16
    large_converted = large_value.cast(dtypes.bfloat16).cast(dtypes.float32)
    small_converted = small_value.cast(dtypes.bfloat16).cast(dtypes.float32)
    np.testing.assert_allclose(large_converted.numpy(), large_value.cast(dtypes.float32).numpy(), rtol=1e-2, atol=1e-3)
    np.testing.assert_equal(small_converted.numpy(), small_value.cast(dtypes.float32).numpy())

  def test_f16_to_bf16_randomized(self):
    np.random.seed(42)  # For reproducibility
    random_values = Tensor(np.random.uniform(-65504, 65504, 1000), dtype=dtypes.float16)
    converted = random_values.cast(dtypes.bfloat16).cast(dtypes.float32)
    np.testing.assert_allclose(converted.numpy(), random_values.cast(dtypes.float32).numpy(), rtol=1e-2, atol=1e-3)

class TestHalfDType(TestDType): DTYPE = dtypes.half

class TestEmulatedHalf(TestHalfDType):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="half"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

  def test_cast_overflow(self): self.assertEqual(Tensor([65519., 65520.]).cast(dtypes.half).float().tolist(), [65504., math.inf])
  def test_cast_underflow(self):
    self.assertEqual(Tensor([2**-14 - 2**-25, 2**-14 - 2**-25 - 2**-38]).cast(dtypes.half).float().tolist(), [2**-14, 0.])
  def test_cast_nan_payload(self):
    self.assertEqual(Tensor([0x7f800001], dtype=dtypes.uint32).bitcast(dtypes.float32).cast(dtypes.half).bitcast(dtypes.uint16).tolist(), [0x7e00])


class TestFloatDType(_DTypePairs, TestDType):
  DTYPE = dtypes.float

  def test_float_to_uint(self):
    _test_op(lambda: Tensor([-0.9, -0.3, 1.2], dtype=dtypes.float32).cast(dtypes.uint32), dtypes.uint32,
             [0, 0, 1])
  def test_float_to_uint_upper_half(self):
    self.assertEqual(Tensor([3e9]).cast(dtypes.uint32).tolist(), [3000000000])

@unittest.skipUnless(dtypes.double in supported_dtypes, f"no double on {Device.DEFAULT}")
class TestDoubleDType(TestDType):
  DTYPE = dtypes.double
  @unittest.skipIf((DEV.interface.startswith("MOCK") and Device.DEFAULT in {"CUDA", "NV"}) or \
   isinstance(Device[Device.DEFAULT].renderer, (PTXRenderer, NIRRenderer)), "conversion not supported on CI CUDA, PTX, and NIR")  # TODO: why not?
  def test_float64_increased_precision(self):
    for func in [
      lambda t: t.exp(),
      lambda t: t.exp2(),
      lambda t: t.log(),
      lambda t: t.log2(),
      lambda t: t.sqrt(),
      lambda t: t.rsqrt(),
      lambda t: t.sin(),
      lambda t: t.cos(),
      lambda t: t.tan(),
      lambda t: t.sigmoid(),
    ]:
      a = [2, 3, 4]
      np.testing.assert_allclose(func(Tensor(a, dtype=self.DTYPE)).numpy(), func(torch.tensor(a, dtype=torch.float64)), rtol=1e-12, atol=1e-12)

  def test_float32_compare_selecting_float64(self):
    a = Tensor([1.0, 2.0, 5.0, 9.0], dtype=dtypes.float32)
    p, q = Tensor([10., 20., 30., 40.], dtype=self.DTYPE), Tensor([50., 60., 70., 80.], dtype=self.DTYPE)
    _test_op(lambda: (a < 3.0).where(p, q), self.DTYPE, [10., 20., 70., 80.])

  def test_float64_to_float32_cast_inf(self):
    _test_op(lambda: Tensor([3.4e40, 3.4e38, 1, 0], dtype=dtypes.float64).cast(dtypes.float32),
             dtypes.float32, [float('inf'), 3.4e38, 1, 0])


class TestIntegerCast(unittest.TestCase):
  def test_narrow_then_widen(self):
    values = [0, 127, 128, 255, 256, 32767, 32768, 65535, 65536, 0x040302, 0x12345678]
    a = Tensor(values, dtype=dtypes.uint32).realize()
    for dtype in (dtypes.uint8, dtypes.int8, dtypes.uint16, dtypes.int16):
      with self.subTest(dtype=dtype):
        bits = 8*dtype.itemsize
        expected = [v & ((1 << bits)-1) for v in values]
        if dtypes.is_int(dtype) and not dtypes.is_unsigned(dtype): expected = [v-(1 << bits) if v >= 1 << (bits-1) else v for v in expected]
        self.assertEqual(a.cast(dtype).cast(dtypes.int32).tolist(), expected)

class TestInt8DType(TestDType):
  DTYPE = dtypes.int8
  @unittest.skipIf(Device.DEFAULT == "CUDA" or isinstance(Device[Device.DEFAULT].renderer, PTXRenderer), "cuda saturation works differently")
  def test_int8_to_uint8_negative(self):
    _test_op(lambda: Tensor([-1, -2, -3, -4], dtype=dtypes.int8).cast(dtypes.uint8), dtypes.uint8, [255, 254, 253, 252])

  def test_int8_to_uint16_negative(self):
    _test_op(lambda: Tensor([-1, -2, -3, -4], dtype=dtypes.int8).cast(dtypes.uint16), dtypes.uint16, [2**16-1, 2**16-2, 2**16-3, 2**16-4])

  def test_bitcast_alt(self):
    a = Tensor([72, -90, 27, 40, -53, 70, 96, 51], dtype=dtypes.int8).bitcast(dtypes.short)
    self.assertListEqual(a.tolist(), [-22968, 10267, 18123, 13152])

class TestUint8DType(_DTypePairs, TestDType):
  DTYPE = dtypes.uint8
  @unittest.skipIf(Device.DEFAULT == "CUDA" or isinstance(Device[Device.DEFAULT].renderer, PTXRenderer), "cuda saturation works differently")
  def test_uint8_to_int8_overflow(self):
    _test_op(lambda: Tensor([255, 254, 253, 252], dtype=dtypes.uint8).cast(dtypes.int8), dtypes.int8, [-1, -2, -3, -4])
  @unittest.skipIf(Device.DEFAULT == "CUDA" or isinstance(Device[Device.DEFAULT].renderer, PTXRenderer), "cuda saturation works differently")
  def test_uint8_to_int8_overflow_compare(self):
    self.assertEqual((Tensor([128, 5], dtype=dtypes.uint8).cast(dtypes.int8) < 0).tolist(), [True, False])

class TestBitCast(unittest.TestCase):
  def test_subword_slice(self):
    for dtype, values in ((dtypes.uint16, [0x0201, 0x0403, 0x0605, 0x0807]), (dtypes.uint32, [0x04030201, 0x08070605])):
      a = Tensor(values, dtype=dtype).realize()
      for start, end in ((0, 1), (1, 3), (2, 3), (1, 5), (2, 6), (0, 8)):
        with self.subTest(dtype=dtype, start=start, end=end):
          out = a.bitcast(dtypes.uint8)[start:end].contiguous()
          self.assertEqual(out.shape, (end-start,))
          self.assertEqual(out.tolist(), list(range(1, 9))[start:end])

  def test_subword_slice_bitcast(self):
    a = Tensor([0x04030201, 0x08070605], dtype=dtypes.uint32).realize()
    self.assertEqual(a.bitcast(dtypes.uint8)[1:3].bitcast(dtypes.uint16).contiguous().tolist(), [0x0302])

  def test_shape_change_bitcast(self):
    for dt1, dt2 in [(dtypes.uint8, dtypes.int64), (dtypes.int64, dtypes.uint8)]:
      a = Tensor(rand_for_dtype(dt1, 32).reshape(2, 2, 8), dtype=dt1)
      _test_op(lambda: a.bitcast(dt2), dt2, _to_torch_storage(a).view(_to_torch_dtype(dt2)).tolist())

  def test_bitcast_float_to_int32(self):
    a = Tensor([1.,2,3])
    b = a.bitcast(dtypes.int32)
    assert b.numpy()[0] == 0x3f800000

  def test_bitcast_int8_to_bool(self):
    # a bool is x != 0, so 2 is True
    a = Tensor([0, 2, -1], dtype=dtypes.int8).bitcast(dtypes.bool)
    self.assertEqual(a.logical_not().bitcast(dtypes.uint8).tolist(), [1, 0, 0])
    self.assertEqual(Tensor(2, dtype=dtypes.uint8).bitcast(dtypes.bool).where(1, 0).item(), 1)

  def test_bool_storage_any_byte(self):
    # bool storage can hold any byte, a bool is x != 0
    m = Tensor(bytes([0, 1, 2, 255]), dtype=dtypes.bool)
    self.assertEqual((m.int().tolist(), list(m.logical_not().data().cast("B"))), ([0, 1, 1, 1], [1, 0, 0, 0]))

  def test_bitcast_upcasted(self):
    a = Tensor.zeros(100, 4, dtype=dtypes.int32).contiguous() + 0x3f800000
    b = a.bitcast(dtypes.float32)
    assert b.numpy()[0,0] == 1.

  def test_bitcast_bf16_from_cast(self):
    # a bfloat16 from a cast holds bfloat16 bits. 1.0 is 0x3f80 in bfloat16, which is 1.875 in half
    a = Tensor([1.0], dtype=dtypes.float32).cast(dtypes.bfloat16)
    assert a.bitcast(dtypes.half).numpy()[0] == 1.875

class TestInt16DType(TestDType): DTYPE = dtypes.int16

class TestUint16DType(TestDType):
  DTYPE = dtypes.uint16

  def test_uint16_to_int8_overflow(self):
    _test_op(lambda: Tensor([2**16-1, 2**16-2, 1, 0], dtype=dtypes.uint16).cast(dtypes.int8), dtypes.int8, [-1, -2, 1, 0])

class TestInt32DType(_DTypePairs, TestDType): DTYPE = dtypes.int32
class TestUint32DType(TestDType): DTYPE = dtypes.uint32

class TestInt64DType(TestDType):
  DTYPE = dtypes.int64
  def test_int64_to_uint32_to_int64(self):
    _test_op(lambda: Tensor([0x12345678ABCDEF01], dtype=dtypes.int64).cast(dtypes.uint32).cast(dtypes.int64), dtypes.int64, [2882400001])
  def test_float_cast_int64(self):
    self.assertEqual(Tensor([-5.5, 2.**33+2.**12, -2.**40, -2.**63]).cast(dtypes.int64).tolist(), [-5, 2**33+2**12, -2**40, -2**63])

@unittest.skipIf(isinstance(Device[Device.DEFAULT].renderer, PTXRenderer), "PTX does indexing math with longs")
class TestEmulatedInt64DType(TestInt64DType):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="long"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

class TestUint64DType(TestDType):
  DTYPE = dtypes.uint64
  def test_uint64_load(self):
    assert Tensor(2**64 - 1, dtype=dtypes.uint64).numpy() == 2**64 - 1
  @unittest.skipIf(dtypes.double not in supported_dtypes, "needs float64")
  def test_uint64_cast_double(self):
    assert Tensor([2**32 + 1], dtype=dtypes.uint64).cast(dtypes.double).numpy() == 2**32 + 1
  def test_float_cast_uint64(self):
    self.assertEqual(Tensor([2.**40, 2.**63+2.**40]).cast(dtypes.uint64).tolist(), [2**40, 2**63+2**40])
  def test_uint64_cast_float_rounds_once(self):
    self.assertEqual(Tensor([2**25+3], dtype=dtypes.uint64).cast(dtypes.float32).tolist(), [2**25+4])
  @unittest.skipIf(dtypes.double not in supported_dtypes, "needs float64")
  def test_uint64_cast_double_rounds_once(self):
    self.assertEqual(Tensor([2**63+2**10+1], dtype=dtypes.uint64).cast(dtypes.double).tolist(), [2**63+2**11])

@unittest.skipIf(isinstance(Device[Device.DEFAULT].renderer, PTXRenderer), "PTX does indexing math with longs")
class TestEmulatedUInt64DType(_DTypePairs, TestUint64DType):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="long"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

class TestBoolDType(TestDType): DTYPE = dtypes.bool

class TestBFloat16Type(TestDType): DTYPE = dtypes.bfloat16

class TestEmulatedBFloat16Type(_DTypePairs, TestBFloat16Type):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="bfloat16"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

class TestFp8e4m3(_DTypePairs, TestDType): DTYPE = dtypes.fp8e4m3

@unittest.skipUnless(dtypes.fp8e4m3 in supported_dtypes, f"no native fp8e4m3 on {Device.DEFAULT}, TestFp8e4m3 is emulated")
class TestEmulatedFp8e4m3(TestFp8e4m3):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="fp8e4m3"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

class TestFp8e5m2(TestDType): DTYPE = dtypes.fp8e5m2

@unittest.skipUnless(dtypes.fp8e5m2 in supported_dtypes, f"no native fp8e5m2 on {Device.DEFAULT}, TestFp8e5m2 is emulated")
class TestEmulatedFp8e5m2(TestFp8e5m2):
  @classmethod
  def setUpClass(cls):
    cls.enterClassContext(Context(EMULATED_DTYPES="fp8e5m2"))
    cls.DATA = rand_for_dtype(cls.DTYPE, 10, allow_subnormal=False)

class TestFp8e4m3fnuz(TestDType): DTYPE = dtypes.fp8e4m3fnuz
class TestFp8e5m2fnuz(TestDType): DTYPE = dtypes.fp8e5m2fnuz

class TestImplicitFunctionTypeChange(unittest.TestCase):
  def test_functions(self):
    result = []
    for func in [
      lambda t: t.exp(),
      lambda t: t.exp2(),
      lambda t: t.log(),
      lambda t: t.log2(),
      lambda t: t.sqrt(),
      lambda t: t.sin(),
    ]:
      t = func(Tensor([4.0, 3.0])).max() == func(Tensor([4.0, 3.0]))
      result.append(t.numpy().sum())
    assert all(result)

class TestTensorMethod(unittest.TestCase):
  @given(strat.sampled_from(core_dtypes))
  def test_abs_diff(self, dt):
    if dt == dtypes.bool or dt not in supported_dtypes: return
    a, b = Tensor([2], dtype=dt), Tensor([1], dtype=dt)
    ret = (a - b).abs()
    np.testing.assert_allclose(ret.numpy(), np.abs(a.numpy()-b.numpy()))

class TestDtypeUsage(unittest.TestCase):
  def test_where_float16_compare_to_const(self):
    # t > 0 is CMPLT(0, t): the float16 operand is on the right
    t = Tensor([-1.0, 1.0], dtype=dtypes.float16)
    np.testing.assert_equal((t > 0).where(Tensor.ones(2, dtype=dtypes.float16), Tensor.zeros(2, dtype=dtypes.float16)).numpy(), [0.0, 1.0])

@unittest.skipUnless(dtypes.bfloat16 in supported_dtypes, f"no bfloat16 on {Device.DEFAULT}")
class TestOpsBFloat16(unittest.TestCase):
  def test_cast(self):
    # TODO: helper_test_op breaks in unrelated part
    data = [60000.0, 70000.0, 80000.0]
    np.testing.assert_allclose(Tensor(data).cast("bfloat16").numpy(), torch.tensor(data).type(torch.bfloat16).float().numpy())

  # some CPUs there is no native bfloat16 sqrt
  @unittest.skipIf(Device.DEFAULT == "CPU", "no approximation")
  def test_no_approximation(self):
    data = [326.0, 339.0, 10603200512.0]
    expected = torch.tensor(data, dtype=torch.bfloat16).sqrt().float().numpy()
    np.testing.assert_allclose(Tensor(data, dtype=dtypes.bfloat16).sqrt().numpy(), expected)

if __name__ == '__main__':
  unittest.main()
