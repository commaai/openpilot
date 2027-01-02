import unittest
from tinygrad import Tensor
from tinygrad.device import Buffer
from tinygrad.dtype import Invalid, dtypes
from test.helpers import run_schedule

class TestInvalidTensor(unittest.TestCase):
  def _invalid_test_helper(self, out, expected):
    linear, externs = out.linear_with_externs()
    buf = out.uop.buffer
    buf.allocate()
    buf.copy_from(Buffer("PYTHON", buf.nbytes, initial_value=b'\x42' * buf.nbytes))
    before = buf.as_memoryview().cast(out.dtype.fmt).tolist()
    run_schedule(linear, externs)
    ret = buf.as_memoryview().cast(out.dtype.fmt).tolist()

    for i,v in enumerate(expected): self.assertEqual(ret[i], before[i] if v is None else v)

  def test_where_x_invalid(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Invalid)
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_where_padded_invalid_cast(self):
    # a padded Invalid is not Invalid: its zeros take the cast
    a, b = Tensor.full((1,), Invalid).pad((1,1)), Tensor.full((1,), Invalid).pad((2,0))
    out = Tensor([True, False, True]).where(a, b).cast(dtypes.float) + Tensor([1., 2., 3.])
    self.assertEqual((out.dtype, out.tolist()), (dtypes.float, [1.0, 2.0, 3.0]))

  def test_where_invalid_x(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Invalid, Tensor([1.0, 2.0, 3.0, 4.0]))
    self._invalid_test_helper(out, [None, None, 3.0, 4.0])

  def test_where_invalid_int(self):
    mask = Tensor.arange(3) < 2
    out = mask.where(Tensor([10, 20, 30]), Invalid)
    self._invalid_test_helper(out, [10, 20, None])

  def test_where_invalid_add(self):
    mask = Tensor.arange(3) < 2
    mixed = mask.where(Tensor([10.0, 20.0, 30.0]), Invalid)
    out = mixed + Tensor([1.0, 2.0, 3.0])
    self._invalid_test_helper(out, [11.0, 22.0, None])

  def test_where_always_true(self):
    mask = Tensor.arange(3) < 10
    out = mask.where(Tensor([10.0, 20.0, 30.0]), Invalid)
    self._invalid_test_helper(out, [10.0, 20.0, 30.0])

  def test_where_cast(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Invalid).cast(dtypes.int)
    self._invalid_test_helper(out, [1, 2, None, None])

  def test_where_compare(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Invalid) > 1
    self._invalid_test_helper(out, [False, True, None, None])

  def test_where_invalid_condition(self):
    a, x = Tensor.arange(4), Tensor([0, 1, 2, 3])
    bad = (a < 2).where(a, Invalid)
    out = (bad < 1).logical_not().where(x + 10, x + 20)
    self._invalid_test_helper(out, [20, 11, None, None])

  def test_where_invalid_compare_bare(self):
    bad = Tensor.full((2,), Invalid, dtype=dtypes.int, buffer=False) < Tensor([3, 4]).realize()
    out = Tensor([True, False]).where(bad.where(1, 0), 0).int()
    self._invalid_test_helper(out, [None, 0])

  def test_where_invalid_condition_bare(self):
    cond = Tensor.full((4,), Invalid, dtype=dtypes.bool, buffer=False)
    out = cond.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor([10.0, 20.0, 30.0, 40.0]))
    self._invalid_test_helper(out, [None, None, None, None])

  def test_where_unary(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 4.0, 9.0, 16.0]), Invalid).sqrt()
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_where_reduce_always_true(self):
    mask = Tensor.arange(4) < 9
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Invalid).sum()
    self._invalid_test_helper(out, [10.0])

  def test_where_reduce_identity(self):
    out = (Tensor.arange(4) < 2).where(Tensor([-1.0, -2.0, -3.0, -4.0]), Invalid)
    self.assertEqual([out.sum().item(), out.prod().item(), out.max().item()], [-3.0, 2.0, -1.0])

  def test_where_reduce_no_valid_lane(self):
    # a reduce with no valid lane is its identity, however the mask is spelled
    i, j, x = Tensor.arange(3).reshape(3,1), Tensor.arange(4).reshape(1,4), Tensor.ones(3,4).contiguous().realize()
    for mask in ((i<1)&(j<1), (i+j<1)&(j<1)): self._invalid_test_helper(mask.where(x, Invalid).sum(1), [1.0, 0.0, 0.0])

  def test_where_reduce_split(self):
    # the split partials with no valid lane are stored as the identity for the final reduce
    x = Tensor.full((256,128), -2.0).contiguous().realize()
    self.assertEqual((Tensor.arange(256).reshape(256,1) < 1).where(x, Invalid).max().item(), -2.0)

  def test_where_reduce_next_kernel(self):
    # a reduce output read by the next kernel is the identity where no lane is valid
    x, w = Tensor.full((3,4), -2.0).contiguous().realize(), Tensor.ones(3,5).contiguous().realize()
    out = (Tensor.arange(3).reshape(3,1) < 1).where(x, Invalid).max(1, keepdim=True).expand(3,5).mul(w).max(1)
    self.assertEqual(out.tolist(), [-2.0, -float("inf"), -float("inf")])

  def test_invalid_unary(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor.full((4,), Invalid, dtype=dtypes.float, buffer=False).sqrt())
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_invalid_binary(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor.full((4,), Invalid, dtype=dtypes.float, buffer=False) + 2)
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_invalid_binary_left(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), 2 + Tensor.full((4,), Invalid, dtype=dtypes.float, buffer=False))
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_invalid_reshape(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Invalid).reshape(2,2)
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_invalid_cast(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor.full((4,), Invalid, dtype=dtypes.int, buffer=False).cast(dtypes.float))
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_invalid_bitcast(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor.full((4,), Invalid, dtype=dtypes.int, buffer=False).bitcast(dtypes.float))
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

  def test_where_bitcast(self):
    mask = Tensor.arange(4) < 2
    out = mask.where(Tensor([1.0, 2.0, 3.0, 4.0]), Tensor.full((4,), Invalid, dtype=dtypes.int, buffer=False)).bitcast(dtypes.int)
    self._invalid_test_helper(out, [0x3f800000, 0x40000000, None, None])

  def test_tensor_index(self):
    idx = (Tensor.arange(4) < 2).where(Tensor([0, 1, 2, 3]), Invalid)
    out = Tensor([1.0, 2.0, 3.0, 4.0])[idx]
    self._invalid_test_helper(out, [1.0, 2.0, None, None])

if __name__ == '__main__':
  unittest.main()
