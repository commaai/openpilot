import unittest
from tinygrad import Tensor, dtypes, Variable
from tinygrad.helpers import Context, DEBUG
from tinygrad.uop.ops import UOp

class TestDoubleMatmul(unittest.TestCase):
  def test_double_matmul(self):
    with Context(DEBUG=0):
      a, b, c = [Tensor.randn(16, 16).contiguous().realize() for _ in range(3)]
      ref = a.numpy() @ b.numpy() @ c.numpy()
    with Context(DEBUG=max(2, DEBUG.value)):
      out = (a @ b @ c).numpy()
    self.assertLess(abs(out-ref).max(), 1e-3)

class TestRangeifyAssign(unittest.TestCase):
  def test_assign_permuted(self):
    A = Tensor.empty(4, 4, dtype='int')
    B = Tensor.arange(16).reshape(4,4)
    ret = A.permute(1,0).assign(B)
    lst = ret.tolist()
    lst2 = A.tolist()
    lst3 = B.tolist()
    print(lst)
    print(lst2)
    print(lst3)
    self.assertListEqual(lst, lst3)
    self.assertListEqual(lst2, B.permute(1, 0).tolist())

class TestRangeifyEdgeCase(unittest.TestCase):
  def test_variable_stack_data(self):
    # a bound-Variable STACK used as data gets ranges from its graph position
    v = Variable("v", 0, 10).bind(3)
    t = Tensor(UOp.stack(v, v+1).cast(dtypes.int)) + Tensor.arange(2)
    self.assertListEqual(t.tolist(), [3, 5])

  def test_value_index_variable(self):
    v = Variable("v", 0, 2).bind(1)
    self.assertEqual(Tensor(UOp.stack(*[UOp.const(x, dtypes.int) for x in (42, 43, 44)]).index(v)).item(), 43)
    self.assertEqual(Tensor((Tensor([1, 2, 3]).realize().uop + 1).index(v)).item(), 3)
    self.assertEqual(Tensor(Tensor([1, 2, 3]).realize().uop.index(v)).item(), 2)
    self.assertEqual(Tensor(Tensor([1, 2, 3]).realize().uop.index(Tensor([2]).realize()[0].uop % 3)).item(), 3)
    self.assertEqual([Tensor((Tensor([1, 2, 3]).realize().uop + 1).pad(((1, 1),)).index(Variable("p", 0, 4).bind(i))).item() for i in range(5)],
                     [0, 2, 3, 4, 0])
    stack = UOp.stack(UOp.const(42, dtypes.int)).pad(((1, 1),))
    self.assertEqual([Tensor(stack.index(Variable("q", 0, 2).bind(i))).item() for i in range(3)], [0, 42, 0])
    self.assertEqual(Tensor(Tensor([[1, 2, 3]]).realize().expand(4, 3).uop.index(Variable("r", 0, 3).bind(2))).tolist(), [1, 2, 3])
    self.assertEqual(Tensor((Tensor([[1, 2, 3], [4, 5, 6]]).realize().uop + 1).index(Variable("w", 0, 1).bind(1))).tolist(), [5, 6, 7])
    self.assertEqual(Tensor(Tensor([7]).realize().expand(3).uop.index(Tensor([2, 0]).realize().uop)).tolist(), [7, 7])

  def test_reshape_keeps_nested_index_gate(self):
    # a reshape drops clauses only from its own index's gate, a read inside the index keeps its gate
    x = Tensor([7, 8, 9, 10, 11, 12]).realize().reshape(3, 2)
    a = Tensor([0, 1]).realize() + 1
    v = Variable("v", 0, 3).bind(2)
    self.assertEqual(Tensor(x.uop.index(a.uop.index(v.valid(v<2)), 1)).item(), 8)

  def test_reshape_index_gate_in_index_math(self):
    # a gate inside the index math gates the value through a reshape, also when the index needs it to stay in bounds
    b = Tensor([1, 2, 3, 4]).realize()
    w, v = Variable("w", 0, 1).bind(1), Variable("v", 0, 3).bind(2)
    self.assertEqual(Tensor(b.reshape(2, 2).uop.index(UOp.const(1).valid(w<1)+0, 1)).item(), 0)
    self.assertEqual(Tensor((b*3+1).reshape(2, 2).uop.index(v.valid(v<2)+0, 1)).item(), 0)

  def test_pad_inlined_stage(self):
    # a padded lane reads 0 from an inlined stage that uses its range as data and loads at it
    with Context(NOOPT=1):
      x = ((Tensor([5, 6]) + Tensor.arange(2)) == 7).where(0, 1).pad((1, 0)).expand(2, 3)
      self.assertListEqual(Tensor.full((2, 3), 42).contiguous().realize().assign(x).tolist(), [[0, 1, 0]]*2)

  def test_variable_data_and_shape(self):
    # the same Variable has a data edge through CAST and a structural edge through SHRINK
    v = Variable("shared_v", 1, 10).bind(3)
    t = Tensor.ones(10)[:v] * Tensor(v.cast(dtypes.float))
    self.assertEqual(t.sum().item(), 9)

  def test_variable_data_and_shape_one_arg(self):
    v = Variable("v", 1, 10).bind(5)
    call, = (Tensor.empty(10)[:v] + v).schedule_linear().src
    self.assertEqual(sum(s.is_variable for s in call.src[1:]), 1)

  def test_variable_nested_range_bound(self):
    # a range bound by another range is kernel-local, it is not an arg
    i = UOp.range(Variable("v", 1, 8).bind(3), 0)
    j = UOp.range(i+1, 1)
    x = Tensor.zeros(64, dtype=dtypes.int).contiguous().realize().uop
    out = Tensor(x.after(x.index(i*8+j).store((i*8+j+1).cast(dtypes.int)).end(i, j)))
    self.assertListEqual(out.tolist(), [k+1 if k%8 <= k//8 < 3 else 0 for k in range(64)])

  def test_matmul_relu_cat(self):
    a = Tensor.ones(100, 512).contiguous().realize()
    c = Tensor.ones(1, 512).contiguous().realize()
    cm = Tensor.ones(512, 512)
    c = c @ cm
    c = c.relu()

    res = Tensor.cat(a, c, dim=0)
    self.assertEqual(res.numpy()[-1, :16].tolist(), [512] * 16)

  def test_multi_gather(self):
    # regression test: local STAGE must have device set for const_like to work
    # NOTE: with uint type, this will become a long and fail on WEBGPU
    forest = Tensor(list(range(8)), dtype='int')
    idx = Tensor([0, 0], dtype='int')
    node_val = forest.gather(0, idx)
    idx2 = idx * 2 + 1
    node_val2 = forest.gather(0, idx2)
    result = (node_val + node_val2).numpy()
    self.assertEqual(result.tolist(), [1, 1])

# contiguous + reduce can support ranges?

if __name__ == '__main__':
  unittest.main()
