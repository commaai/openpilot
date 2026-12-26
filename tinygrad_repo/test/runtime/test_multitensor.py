import unittest
import numpy as np
from tinygrad import Tensor, Device, nn, GlobalCounters, TinyJit, dtypes, Variable, function, getenv
from tinygrad.uop.ops import Ops, UOp, AxisType, graph_rewrite
from tinygrad.helpers import Context
from tinygrad.engine.jit import JitError
from tinygrad.nn.state import get_parameters, get_state_dict
from tinygrad.codegen.compile import lower_and_compile, pm_beam
from test.helpers import needs_devices, check_schedule, assert_kernel_count, KernelCountException, run_schedule
from hypothesis import given, strategies as strat, settings

settings.register_profile("my_profile", max_examples=getenv("TEST_MAX_EXAMPLES", 50), deadline=None, derandomize=getenv("DERANDOMIZE_CI", False))
settings.load_profile("my_profile")

def helper_test_shard_op(shps, fxn, atol=1e-6, rtol=1e-3):
  for shp in shps:
    single_in = Tensor.randn(shp)
    multi_in  = single_in.shard(devices_2, axis=0)

    single_out = fxn(single_in).numpy()
    multi_out  = fxn(multi_in).numpy()

    try:
      assert single_out.shape == multi_out.shape, f"shape mismatch: single={single_out.shape} | multi={multi_out.shape}"
      assert single_out.dtype == multi_out.dtype, f"dtype mismatch: single={single_out.dtype} | multi={multi_out.dtype}"
      np.testing.assert_allclose(single_out, multi_out, atol=atol, rtol=rtol)
    except Exception as e:
      raise Exception(f"Failed shape {single_out.shape}: {e}")

d0 = Device.DEFAULT
d1 = f"{Device.DEFAULT}:1"
d2 = f"{Device.DEFAULT}:2"
d3 = f"{Device.DEFAULT}:3"
d4 = f"{Device.DEFAULT}:4"
devices_2 = (d0, d1)
devices_3 = (d0, d1, d2)
devices_4 = (d0, d1, d2, d3)
N = 64

# shard_x is "data parallel"
# shard_w is "model parallel"

def _test_allreduce(t:Tensor):
  aa = (t[0:64] + t[64:128] + t[128:192] + t[192:256]).repeat([4,1]).realize()
  ts = t.shard(devices_4, 0).realize()
  b = Tensor(UOp.allreduce(ts.uop, Ops.ADD, ts.device))
  b.realize()
  return aa, b

class TestCPUShard(unittest.TestCase):
  def test_shard_beam(self):
    cpu_2 = ("CPU:1", "CPU:2")
    src = Tensor.ones(16).shard(cpu_2, 0).realize()
    lin = UOp(Ops.LINEAR, src=(src.to(cpu_2[::-1]).schedule_linear().src[0],))
    with Context(BEAM=1, IGNORE_BEAM_CACHE=1): call = lower_and_compile(graph_rewrite(lin, pm_beam, ctx=1, walk=True)).src[0]
    self.assertNotEqual(call.src[0].src[0].arg.applied_opts, ())

@needs_devices(2)
class TestMultiTensor(unittest.TestCase):
  def test_device_num_stack_arg(self):
    # out, 4 xs, a, then _device_num as the 7th arg: past the 6 register args of the x86 abi
    xs, a = [np.random.rand(4, 8).astype(np.float32) for _ in range(4)], np.random.rand(4).astype(np.float32)
    out = sum(Tensor(x).shard(devices_2, 0) for x in xs) * Tensor(a).to(devices_2).reshape(4, 1)
    np.testing.assert_allclose(out.numpy(), sum(xs) * a.reshape(4, 1), rtol=1e-6)

  def test_empty_axis(self):
    GlobalCounters.reset()
    x = Tensor.empty(4, 6, device=devices_2, axis=1).realize()
    assert_kernel_count(0)
    self.assertEqual((x.shape, x.uop.axis), ((4, 6), 1))
    self.assertEqual(x.uop.base.buffer.nbytes, 12 * x.dtype.itemsize)
    x.assign(Tensor.arange(24).float().reshape(4, 6).shard(devices_2, axis=1)).realize()
    np.testing.assert_equal(x.numpy(), np.arange(24).reshape(4, 6))
    scalar = Tensor.empty((), device=devices_2, axis=0).realize()
    self.assertEqual(scalar.shape, ())
    self.assertEqual(scalar.uop.base.buffer.nbytes, scalar.dtype.itemsize)

  def test_full_axis(self):
    x = Tensor.full((4, 6), 7, device=devices_2, axis=-1).realize()
    self.assertEqual((x.shape, x.uop.axis), ((4, 6), 1))
    self.assertEqual(x.uop.base.buffer.nbytes, 12 * x.dtype.itemsize)
    np.testing.assert_equal(x.numpy(), np.full((4, 6), 7))
    z = Tensor.zeros(4, 6, device=devices_2, axis=0).realize()
    self.assertEqual((z.uop.axis, z.uop.base.buffer.nbytes), (0, 12 * z.dtype.itemsize))
    np.testing.assert_equal(z.numpy(), np.zeros((4, 6)))

  @unittest.expectedFailure # TODO: fix
  def test_shard_empty(self):
    GlobalCounters.reset()
    X = Tensor.empty(256).shard(devices_2, 0).realize()
    assert_kernel_count(0)
    (X + X).realize()

  # TODO: fix this to not copy on the src device
  @unittest.expectedFailure
  def test_shard_no_recompile(self):
    X = Tensor.ones(256).contiguous().realize()
    X.shard_(devices_2, 0)
    out = (X + X)
    linear = lower_and_compile(out.schedule_linear())
    uops = [call.src[0].src[0] for call in linear.src if call.src[0].op is Ops.PROGRAM]
    run_schedule(linear)
    self.assertEqual(len(set(uops)), 1, "function was relinearized")

  def test_shard_same_device(self):
    X = Tensor.ones(256).contiguous().realize()
    X.shard_((d1, X.device), 0)
    (X + X).realize()
  @needs_devices(4)
  def test_elementwise_dtype(self):
    Tensor.manual_seed(0)
    X = Tensor.randn(8, 8).realize()
    W = Tensor.randn(8, 8).realize()
    X.shard_(devices_4, 0)
    W.shard_(devices_4, 0)
    O = X.shrink(((0, 2), None)) * W.shrink(((0, 2), None)) < 2
    np.testing.assert_allclose(O.numpy(), X.numpy()[0:2]*W.numpy()[0:2] < 2)

  def test_shrink_on_shard_axis(self):
    X = Tensor.arange(4*4).reshape(4,4).clone().realize()
    X_np = X.numpy()
    X.shard_(devices_2, 0)
    # only shrink on the device that owns the shard, this is enabled by the mselect simplifier
    for i in range(2):
      xt = X[i*2:i*2+2].contiguous()
      linear, externs = xt.linear_with_externs()
      #kernels = [call for call in linear.src if call.src[0].op is Ops.SINK]
      #self.assertEqual(len(kernels), 1)
      #self.assertEqual(kernels[0].src[1].buffer.device, devices_2[i])
      run_schedule(linear, externs)
      np.testing.assert_equal(xt.numpy(), X_np[i*2:i*2+2])

  @needs_devices(3)
  def test_simple_reduce(self):
    for devices, rop, shard_axis, reduce_axis in [
      (devices_2, Ops.ADD, 0, 0), (devices_2, Ops.ADD, 1, 1),
      (devices_2, Ops.MUL, 0, 1), (devices_3, Ops.MUL, 0, 0),
      (devices_2, Ops.MAX, 0, 1), (devices_3, Ops.MAX, 1, 0)]:
      with self.subTest(devices=len(devices), op=rop.name, shard_axis=shard_axis, reduce_axis=reduce_axis):
        N = 4 * len(devices)
        X = (Tensor.rand(N*N)-1).reshape(N, N).shard_(devices, shard_axis)
        n = X.numpy()
        f = {Ops.ADD: lambda x: x.sum(reduce_axis), Ops.MUL: lambda x: x.prod(reduce_axis), Ops.MAX: lambda x: x.max(reduce_axis)}[rop]
        fX = f(X)
        fn = f(n)
        np.testing.assert_allclose(fX.numpy(), fn, rtol=1e-6, atol=1e-6)

  def test_stack(self):
    X = Tensor.rand(4, 4).shard_(devices_2, 0)
    Y = Tensor.rand(4, 4).shard_(devices_2, 0)
    Z = Tensor.rand(4, 4).shard_(devices_2, 1)  # mismatched shard axis gets resharded
    for dim in (0, 1):
      np.testing.assert_allclose(Tensor.stack(X, Y, Z, dim=dim).numpy(), np.stack([X.numpy(), Y.numpy(), Z.numpy()], axis=dim))
    grad = Tensor.stack(X, Y).sum().gradient(X)[0]
    np.testing.assert_allclose(grad.numpy(), 1)

  def test_stack_sharded_with_replicated(self):
    X = Tensor([[1, 2], [3, 4]]).shard(devices_2, 0)
    Y = Tensor([[5, 6], [7, 8]]).shard(devices_2)
    self.assertEqual(X.stack(Y).tolist(), [[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    self.assertEqual(Y.stack(X).tolist(), [[[5, 6], [7, 8]], [[1, 2], [3, 4]]])
    self.assertEqual(X.cat(Y, dim=1).tolist(), [[1, 2, 5, 6], [3, 4, 7, 8]])

  def test_copy_jit(self):
    @TinyJit
    def copy_tensor(x:Tensor): return (x.to(f"{x.device.split(':')[0]}:1") + 1)
    for _ in range(5):
      t = Tensor.rand(256).realize()
      x = copy_tensor(t)
      np.testing.assert_equal((t+1).numpy(), x.numpy())

  @needs_devices(4)
  def test_allreduce_naive_jit(self):
    with Context(RING=0):
      jit_allreduce = TinyJit(_test_allreduce)
      for _ in range(3):
        a,b = jit_allreduce(Tensor.rand(256, 16))
        np.testing.assert_almost_equal(a.numpy(), b.numpy(), decimal=5)

  @needs_devices(4)
  def test_allreduce_ring_jit(self):
    with Context(RING=2):
      jit_allreduce = TinyJit(_test_allreduce)
      for _ in range(3):
        a,b = jit_allreduce(Tensor.rand(256, 16))
        np.testing.assert_almost_equal(a.numpy(), b.numpy(), decimal=5)

  @needs_devices(4)
  def test_allreduce_all2all_jit(self):
    with Context(ALL2ALL=2):
      jit_allreduce = TinyJit(_test_allreduce)
      for _ in range(3):
        a,b = jit_allreduce(Tensor.rand(256, 16))
        np.testing.assert_almost_equal(a.numpy(), b.numpy(), decimal=5)

  def test_multitensor_jit_input(self):
    @TinyJit
    def f(x): return (x+1).contiguous().sum()
    for _ in range(5):
      tt = Tensor.arange(0, 4).clone().realize().shard(devices_2, 0).realize()
      out = f(tt)
      assert out.item() == 1+2+3+4

  def test_multitensor_inside_jit(self):
    @TinyJit
    def f(x): return (x.shard(devices_2, 0)+1).contiguous().sum()
    for _ in range(5):
      tt = Tensor.arange(0, 4).clone().realize()
      out = f(tt)
      assert out.item() == 1+2+3+4

  def test_data_parallel_simple_train_step(self):
    from tinygrad.nn.optim import LARS
    fake_image = Tensor.rand(2, 4)
    labels = Tensor.randint(2, high=4)
    m = nn.Linear(4, 4)
    optimizer = LARS(get_parameters(m), 0.1)

    optimizer.zero_grad()
    output = m(fake_image).sparse_categorical_crossentropy(labels, label_smoothing=0.1)
    output.backward()
    grad = m.weight.grad.numpy()

    fake_image_sharded = fake_image.shard(devices_2, axis=0)
    labels_sharded = labels.shard(devices_2, axis=0)
    for p in get_parameters(m): p.shard_(devices_2).realize()
    GlobalCounters.reset()
    optimizer.zero_grad()
    shard_output = m(fake_image_sharded).sparse_categorical_crossentropy(labels_sharded, label_smoothing=0.1)
    shard_output.backward()
    shard_grad = m.weight.grad.numpy()
    # sometimes there is zeros in these grads... why?
    np.testing.assert_allclose(grad, shard_grad, atol=1e-5, rtol=1e-5)

  def test_assign_kv_cache_multi(self):
    bsz, max_context = 2, 8

    class Attn:
      @TinyJit
      def __call__(self, xk:Tensor, start_pos:UOp):
        seqlen = xk.shape[1]
        if not hasattr(self, "cache_k"):
          self.cache_k = Tensor.zeros(bsz, max_context, 1, 1).shard(devices_2).contiguous().realize()
        keys = self.cache_k.shrink((None, (0, start_pos), None, None)).cat(xk, dim=1).contiguous() if start_pos > 0 else xk
        self.cache_k.assign(keys.pad((None,(0,max_context-start_pos-seqlen),None,None)).contiguous()).realize()

    attn = Attn()
    xk = Tensor.ones(bsz, 3, 1, 1).shard(devices_2).contiguous()
    attn(xk, 0)
    for i in range(3,6):
      # copied from LLaMA
      start_pos = Variable("start_pos", 1, max_context).bind(i)
      xk = Tensor.ones(bsz, 1, 1, 1).shard(devices_2).contiguous()
      attn(xk, start_pos)

    out = attn.cache_k.flatten().numpy()
    np.testing.assert_allclose(out, [1.,1.,1.,1.,1.,1.,0.,0.,1.,1.,1.,1.,1.,1.,0.,0.])

  def test_assign_shard_reads_flipped_self(self):
    a = Tensor([[0, 1, 2, 3], [4, 5, 6, 7]]).shard(devices_2, axis=0).contiguous().realize()
    a.assign(a.flip(1) + 1)
    self.assertEqual(a.tolist(), [[4, 3, 2, 1], [8, 7, 6, 5]])  # each shard reads its old row reversed before it is overwritten

  def test_multi_tensor_jit_graph_assign_updates_each_shard(self):
    @TinyJit
    def jf(out: Tensor) -> Tensor:
      tmp = (Tensor.arange(4, dtype=dtypes.float).clone().shard(devices_2, 0) + 1).contiguous().realize()
      out.assign((tmp + 1).contiguous()).realize()
      return out

    out = Tensor.full((4,), -1.0).shard(devices_2, 0).contiguous().realize()
    expected = np.arange(4, dtype=np.float32) + 2
    for _ in range(5):
      out.assign(Tensor.full((4,), -1.0).shard(devices_2, 0).contiguous()).realize()
      jf(out)
      np.testing.assert_allclose(out.numpy(), expected, atol=1e-4, rtol=1e-5)
    assert jf.captured is not None

  def test_rand_on_multiple_devices(self):
    # different devices generate different rand
    d0_rand = Tensor.rand(256, device=d0).realize()
    d1_rand = Tensor.rand(256, device=d1).realize()
    assert not np.allclose(d0_rand.numpy(), d1_rand.numpy())

  def test_rand_on_multiple_devices_manual_seed(self):
    Tensor.manual_seed(123)
    d0_rand = Tensor.rand(2, device=d0).tolist()
    d1_rand = Tensor.rand(2, device=d1).tolist()

    # manual_seed again gives the same values
    Tensor.manual_seed(123)
    d0_rand2 = Tensor.rand(2, device=d0).tolist()
    d1_rand2 = Tensor.rand(2, device=d1).tolist()
    self.assertEqual(d0_rand, d0_rand2)
    self.assertEqual(d1_rand, d1_rand2)

    # device seed is only determined by init order, so flipping init order flips rands
    Tensor.manual_seed(123)
    d1_rand_flip = Tensor.rand(2, device=d1).tolist()
    d0_rand_flip = Tensor.rand(2, device=d0).tolist()
    self.assertEqual(d0_rand, d1_rand_flip)
    self.assertEqual(d1_rand, d0_rand_flip)

  def test_const_like_shrink_on_shard_axis(self):
    t = Tensor.ones(16, 16, dtype=dtypes.int).shard(devices_2, axis=0)
    out = t.const_like(2)[:, :8]
    linear, externs = check_schedule(out, 0)
    run_schedule(linear, externs)
    self.assertEqual(out.tolist(), [[2]*8]*16)

  def test_arange_shrink(self):
    x = Tensor.arange(4)
    self.assertEqual(x.shard(devices_2, 0).realize().shrink(((2, 4),)).tolist(), [2, 3])
    self.assertEqual(x.shard(devices_2, 0).realize().shrink(((0, 2),)).tolist(), [0, 1])

  def _test_shard_op(self, op, out, n=4):
    t = Tensor.ones(n).contiguous().realize().shard(devices_2, 0)
    r = op(t).realize()
    #assert t.uop.is_realized, "shard didn't realize"
    self.assertEqual(r.tolist(), out)
  def test_shard_reshape(self): self._test_shard_op(lambda t:t.reshape(2, 2), [[1.,1.],[1.,1.]])
  def test_shard_elementwise(self): self._test_shard_op(lambda t:(t+t).reshape(2, 2), [[2.,2.],[2.,2.]])
  def test_alu_deviceless_const(self):
    s = Tensor([1.0, 2, 3, 4]).shard((f"{Device.DEFAULT}:0", f"{Device.DEFAULT}:1"), axis=0)
    np.testing.assert_equal((s + Tensor(UOp.const(1.0).cast(dtypes.float))).numpy(), [2, 3, 4, 5])
    np.testing.assert_equal((s + Tensor(UOp.const(1.0).cast(dtypes.float)).reshape((1,)).expand((4,))).numpy(), [2, 3, 4, 5])
  def test_copy_deviceless_value(self):
    # a*0 simplifies to a deviceless value
    a = Tensor([1, 2, 3, 4, 5, 6, 7, 8]).realize()
    self.assertEqual((a*0).to(devices_2).tolist(), [0]*8)
    self.assertEqual((a*0+1).shard(devices_2, axis=0).sum().item(), 8)
    # copied on to one device, it is computed there
    check_schedule((a*0).to(devices_2).to(d1), 1, filter_sink=False)

  def test_add_rank_expand_shard(self):
    # a sharded src keeps its own rank under implicit broadcast, its shard axis right-aligns into the output
    a = Tensor([1.,2.,3.,4.]).shard(devices_2, 0)
    b = Tensor([[10.,20.,30.,40.]]).shard(devices_2, None)
    self.assertEqual((a+b).uop.axis, 1)
    np.testing.assert_equal((a+b).numpy(), [[11.,22.,33.,44.]])

  def test_add_shards_of_different_ranks(self):
    v = Tensor([10, 20, 30, 40]).shard(devices_2, 0)
    m = Tensor([[1, 2, 3, 4], [5, 6, 7, 8]]).shard(devices_2, 0)
    self.assertEqual((v+m).tolist(), [[11, 22, 33, 44], [15, 26, 37, 48]])

  def test_add_reversed_shard_coordinate(self):
    rng = 1 - UOp.range(2, 0, AxisType.DEVICE)
    a = Tensor([1, 2, 3, 4]).shard(devices_2, 0)
    b = Tensor(Tensor([10, 20, 30, 40]).uop.copy_to_device(devices_2)._shard(0, rng).unshard(0, rng))
    self.assertEqual((a+b).tolist(), [11, 22, 33, 44])
    self.assertEqual((b+a).tolist(), [11, 22, 33, 44])
    # mixed axes: the first sharded src's coordinate is on a different axis than the output's
    x, y = a.reshape(2, 2), b.reshape(2, 2).T
    self.assertEqual((y+x).tolist(), [[11, 32], [23, 44]])
    self.assertEqual(Tensor.stack(y, x).tolist(), [[[10, 30], [20, 40]], [[1, 2], [3, 4]]])

  def test_assign_reversed_shard_coordinate(self):
    rng = 1 - UOp.range(2, 0, AxisType.DEVICE)
    dst = Tensor(Tensor.empty(2, device=devices_2, dtype=dtypes.int).uop.unshard(0, rng))
    src = Tensor(Tensor([1, 2, 3, 4]).uop.copy_to_device(devices_2)._shard(0, rng).unshard(0, rng))
    self.assertEqual(dst.assign(src).tolist(), [1, 2, 3, 4])

  def test_shard_reduce(self):
    self._test_shard_op(lambda t:t.reshape(2, 3).sum(axis=1), [3.,3.], n=6)
    self._test_shard_op(lambda t:t.reshape(2, 3).sum(axis=0), [2.,2.,2.], n=6)

  def test_tensor_from_multi(self):
    X = Tensor([1, 2], dtype=dtypes.int).shard_(devices_2, 0)
    Y = Tensor(X.uop)
    self.assertEqual(Y.device, devices_2)
    np.testing.assert_equal(X.numpy(), Y.numpy())

    Z = Tensor(X.uop, dtype=dtypes.float)
    self.assertEqual(Z.dtype, dtypes.float)
    np.testing.assert_equal(Z.numpy(), [1.0, 2.0])

  def test_sharded_arange(self):
    sharded_arange = Tensor.arange(1000).clone().shard(devices_2, 0)
    sharded_arange.realize()
    np.testing.assert_equal(sharded_arange.numpy(), np.arange(1000))

  @needs_devices(3)
  def test_shard_plus_one_sum(self):
    X = Tensor.ones(256).contiguous().realize()
    X.shard_((d1, d2), 0)
    (X + 1).sum().realize()

  def _test_simple_add_axis(self, shard_x, shard_w):
    X = Tensor.ones(256).contiguous().realize()
    W = Tensor.ones(256).contiguous().realize()
    X.shard_(devices_2, shard_x)
    W.shard_(devices_2, shard_w)
    O = X + W
    np.testing.assert_allclose(O.numpy(), 2)

  def test_simple_add(self): return self._test_simple_add_axis(None, None)
  def test_simple_add_X(self): return self._test_simple_add_axis(0, None)
  def test_simple_add_XW(self): return self._test_simple_add_axis(0, 0)

  @given(strat.sampled_from((0, 1, None)), strat.sampled_from((0, 2)))
  def test_allreduce_shard_ring_sum(self, axis, use_ring):
    t = Tensor([1, 2, 3, 4]).reshape(2, 2)
    with Context(RING=use_ring):
      np.testing.assert_equal(t.shard(devices_2, axis=axis).sum().item(), 10)

  def test_allreduce_cast_half(self, assign=False, kernel_count=8):
    devices = tuple(f"{Device.DEFAULT}:{i}" for i in range(2))
    a_src = Tensor.arange(2*3, dtype=dtypes.half).reshape(2, 3).clone().realize()
    b_src = Tensor.arange(2*3, dtype=dtypes.half).reshape(2, 3).clone().realize()
    a = a_src.shard(devices, axis=0).realize()
    b = b_src.shard(devices, axis=0).realize()
    # assigning creates a copy of the output before allreduce
    if assign:
      tst = Tensor.empty_like(b)
      tst.assign(a + b)
    else:
      tst = a + b
    tst = tst.float().sum(0)
    GlobalCounters.reset()
    with Context(ALLREDUCE_CAST=1, RING=0, ALL2ALL=0):
      tst.realize()
    assert_kernel_count(kernel_count)
    np.testing.assert_allclose(tst.numpy(), (a_src.numpy()+b_src.numpy()).sum(0))

  def test_allreduce_cast_half_assign(self): self.test_allreduce_cast_half(assign=True, kernel_count=10)
  @needs_devices(5)
  def test_to_single_device_gather_memory(self):
    nrows, ncols = 64, 1024
    nbytes = nrows*ncols*4
    for devs in ((d1, d2), (d1, d2, d3, d4)):
      ndev = len(devs)
      for axis in (0, 1):
        sh = Tensor.arange(nrows*ncols).reshape(nrows, ncols).clone().shard(devs, axis).realize()
        kernels, mem = {}, {}
        for ring in (0, 2):
          GlobalCounters.reset()
          with Context(RING=ring, SCACHE=0):
            t = sh.to(Device.DEFAULT)
            t.realize()
          kernels[ring], mem[ring] = GlobalCounters.kernel_count, GlobalCounters.global_mem
          self.assertEqual(t.device, Device.DEFAULT)
          np.testing.assert_equal(t.numpy(), np.arange(nrows*ncols).reshape(nrows, ncols))
        self.assertEqual(kernels[0], kernels[2])
        self.assertEqual(mem[0], mem[2])
        self.assertLess(kernels[0], 2*ndev)
        self.assertLessEqual(mem[0], 4*nbytes)

  def test_multitensor_jit_input_reduce_shard_axis(self):
    @TinyJit
    def f(x): return x.sum(0).realize()
    for _ in range(5):
      tt = Tensor.ones(2, 64).contiguous().realize().shard(devices_2, 0).realize()
      out = f(tt)
      np.testing.assert_allclose(out.numpy(), np.full(64, 2.0))
    # the same local shards in another layout are another input
    with self.assertRaises(JitError): f(Tensor.ones(1, 128).contiguous().realize().shard(devices_2, 1).realize())

  def _test_matmul_shard_axis(self, shard_x, shard_w, device):
    X = Tensor.kaiming_uniform(N, N).realize()
    W = Tensor.kaiming_uniform(N, N).realize()
    Xs = X.shard(device, shard_x)
    Ws = W.shard(device, shard_w)
    O = (Xs@Ws)
    with np.errstate(all='ignore'):
      np.testing.assert_allclose(X.numpy() @ W.numpy(), O.to(Device.DEFAULT).numpy(), atol=1e-5)

  def _test_double_matmul_shard_axis(self, shard_x, shard_w, device):
    X = Tensor.kaiming_uniform(N, N).realize()
    W1 = Tensor.kaiming_uniform(N, N).realize()
    W2 = Tensor.kaiming_uniform(N, N).realize()
    Xs = X.shard(device, shard_x)
    W1s = W1.shard(device, shard_w)
    W2s = W2.shard(device, shard_w)
    O = (Xs@W1s)@W2s
    with np.errstate(all='ignore'):
      np.testing.assert_allclose((X.numpy() @ W1.numpy()) @ W2.numpy(), O.to(Device.DEFAULT).numpy(), atol=1e-5)

  def test_matmul_shard_none(self): return self._test_matmul_shard_axis(None, None, devices_2)
  def test_matmul_shard_0_0(self): return self._test_matmul_shard_axis(0, 0, devices_2)
  def test_matmul_shard_0_1(self): return self._test_matmul_shard_axis(0, 1, devices_2)
  def test_matmul_shard_1_0(self): return self._test_matmul_shard_axis(1, 0, devices_2)
  def test_matmul_shard_1_1(self): return self._test_matmul_shard_axis(1, 1, devices_2)

  def test_double_matmul_shard_X_0(self): return self._test_double_matmul_shard_axis(0, None, devices_2)
  def test_double_matmul_shard_X_1(self): return self._test_double_matmul_shard_axis(1, None, devices_2)
  def test_double_matmul_shard_W_0(self): return self._test_double_matmul_shard_axis(None, 0, devices_2)
  def test_double_matmul_shard_W_1(self): return self._test_double_matmul_shard_axis(None, 1, devices_2)

  def test_backprop_conv(self):
    with Context(TRAINING=1):
      conv = nn.Conv2d(3, 8, 3)
      for p in get_parameters(conv): p.shard_(devices_2)
      optim = nn.optim.Adam(get_parameters(conv))
      fake_image = Tensor.rand((2, 3, 8, 8)).shard(devices_2, axis=0)
      out = conv(fake_image)
      optim.zero_grad()
      out.mean().backward()
      #for p in get_parameters(conv): p.grad.realize()
      optim.step()
      out.numpy()

  def test_backprop_conv_wino(self):
    with Context(WINO=1): self.test_backprop_conv()

  def test_backward_sum(self):
    x = Tensor([[1.,2,3,4], [5,6,7,8]]).shard(devices_2, axis=0)
    w = Tensor([1.,2,3,4]).shard(devices_2)
    out = x * w
    out.mean().backward()
    tst = w.grad.numpy()
    np.testing.assert_allclose(tst, [0.75, 1., 1.25, 1.5])

  def test_embedding(self):
    B, T, embed_size, vocab_size = 4, 10, 20, 28

    layer = nn.Embedding(vocab_size, embed_size)
    x = Tensor(np.random.randint(0, vocab_size, (B, T), dtype=np.int32))
    z = layer(x)

    layer_sharded = nn.Embedding(vocab_size, embed_size)
    layer_sharded.weight.replace(layer.weight.shard(devices_2, axis=1)).realize()
    x_sharded = x.shard(devices_2, axis=None)
    z_shard = layer_sharded(x_sharded)

    np.testing.assert_allclose(z.numpy(), z_shard.numpy(), atol=1e-6, rtol=1e-6)

  def test_embedding_backward(self, shard_weight_axis=None):
    B, T, embed_size, vocab_size = 2, 4, 6, 8

    layer = nn.Embedding(vocab_size, embed_size)
    x = Tensor(np.random.randint(0, vocab_size, (B, T), dtype=np.int32))
    z = layer(x)
    z.sum().backward()
    grad = layer.weight.grad.numpy()

    layer_sharded = nn.Embedding(vocab_size, embed_size)
    layer_sharded.weight.replace(layer.weight.shard(devices_2, axis=shard_weight_axis)).realize()
    x_sharded = x.shard(devices_2, axis=None)
    z_shard = layer_sharded(x_sharded)
    z_shard.sum().backward()
    grad_shard = layer_sharded.weight.grad.numpy()

    np.testing.assert_allclose(grad, grad_shard, atol=1e-6, rtol=1e-6)

  def test_embedding_backward_shard_weight(self): self.test_embedding_backward(shard_weight_axis=1)

  def test_rmsnorm(self):
    B, T, embed_size = 2, 3, 8

    norm = nn.RMSNorm(embed_size)
    x = Tensor.rand((B, T, embed_size)).contiguous().realize()
    y = norm(x)

    # for norm layers, the correct way to shard weights is duplication
    norm_sharded = nn.RMSNorm(embed_size)
    norm_sharded.weight.shard_(devices_2, axis=None).realize()

    # if x is being sharded, then all-reduce is involved
    x_sharded = x.shard(devices_2, axis=2).realize()
    y_shard = norm_sharded(x_sharded).realize()
    np.testing.assert_allclose(y.numpy(), y_shard.numpy(), atol=1e-6, rtol=1e-6)

    # if x is being duplicated, then the operations remain inside each GPU
    # which is the common case
    x_sharded = x.shard(devices_2, axis=None).realize()
    y_shard = norm_sharded(x_sharded).realize()
    np.testing.assert_allclose(y.numpy(), y_shard.numpy(), atol=1e-6, rtol=1e-6)

  def test_sdpa_causal_shard_batch(self):
    B, H, T, D = 4, 2, 5, 8
    q = Tensor.rand(B, H, T, D)
    k = Tensor.rand(B, H, T, D)
    v = Tensor.rand(B, H, T, D)
    q_shard = q.shard(devices_2, axis=0)
    k_shard = k.shard(devices_2, axis=0)
    v_shard = v.shard(devices_2, axis=0)
    Tensor.realize(q, k, v, q_shard, k_shard, v_shard)
    y = Tensor.scaled_dot_product_attention(q, k, v, is_causal=True).realize()
    y_shard = Tensor.scaled_dot_product_attention(q_shard, k_shard, v_shard, is_causal=True).realize()
    np.testing.assert_allclose(y_shard.numpy(), y.numpy(), atol=1e-6, rtol=1e-6)

  def test_multi_tensor_jit_param(self):
    @TinyJit
    def jf(a, b) -> Tensor:
      return (a + b).realize()

    for _ in range(5):
      a = Tensor.ones(256).contiguous().realize()
      b = Tensor.ones(256).contiguous().realize()
      a.shard_(devices_2)
      b.shard_(devices_2)
      c = jf(a, b)
      np.testing.assert_allclose(c.numpy(), a.numpy()+b.numpy(), atol=1e-4, rtol=1e-5)
    assert jf.captured is not None

  def test_precompiled_symbolic_allreduce(self):
    @function(precompile=True)
    def f(x:Tensor): return x.sum(0)
    t = Tensor.ones(4, 4).contiguous().shard(devices_2, axis=0).realize()
    v = Variable("cols", 1, 4).bind(2)
    self.assertEqual(f(t[:, :v])[:2].tolist(), [4.0, 4.0])

  def test_symbolic_broadcast_consumed(self):
    rows = Variable("rows", 1, 4).bind(3)
    out = (Tensor.ones(rows).to(devices_2) + 1).realize()
    self.assertEqual(out.shape, (rows,))
    np.testing.assert_equal(out[:3].to(Device.DEFAULT).numpy(), np.full(3, 2))

  def test_from_multibuffer(self):
    buf = UOp.mstack(*(Tensor([i, i+1], device=d).realize().uop for i,d in enumerate((d0, d1)))).buffer
    u = UOp.from_buffer(buf, dtypes.int32)
    self.assertEqual((u.device, u.shape, u.buffer), (buf.device, (2,), buf))
    self.assertEqual(Tensor(u.unshard(0)).to(Device.DEFAULT).tolist(), [0, 1, 1, 2])

  def test_broadcast_symbolic(self):
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = Tensor(data)[:, :Variable('rows', 1, 3).bind(2)].contiguous().realize()
    np.testing.assert_equal(x.to((d0, d1)).sum(1).to(Device.DEFAULT).numpy(), data[:, :2].sum(1))

  def test_broadcast_expand(self):
    x = Tensor(np.arange(6, dtype=np.float32).reshape(2, 3, 1)).realize()
    np.testing.assert_equal(x.expand(2, 3, 4).to((d0, d1)).sum(1).to(Device.DEFAULT).numpy(), [[3]*4, [12]*4])

  def test_multitensor_jit_in_list(self):
    # test MULTI tensor inside a list container - exercises the container unpacking + MULTI unpacking
    @TinyJit
    def f(a, arr): return (a + arr[0]).realize()
    for i in range(5):
      a = Tensor.full((4,), i).contiguous().realize().shard(devices_2, 0).realize()
      b = Tensor.ones(4).contiguous().realize().shard(devices_2, 0).realize()
      out = f(a, [b])
      np.testing.assert_allclose(out.numpy(), np.full(4, i) + np.ones(4), atol=1e-4, rtol=1e-5)

  def test_multitensor_jit_different_sharding(self):
    # test MULTI tensors with different sharding - one sharded on axis 0, one broadcast (axis=None)
    @TinyJit
    def f(a, b): return (a + b).realize()
    for i in range(5):
      a = Tensor.full((4, 4), i).contiguous().realize().shard(devices_2, 0).realize()
      b = Tensor.full((4, 4), i*2).contiguous().realize().shard(devices_2, None).realize()
      out = f(a, b)
      np.testing.assert_allclose(out.numpy(), np.full((4, 4), i) + np.full((4, 4), i*2), atol=1e-4, rtol=1e-5)

  def test_multitensor_jit_input_view(self):
    @TinyJit
    def f(a): return (a+1).realize()
    for i in range(3):
      a = Tensor([[i, 2], [3, i]]).realize().shard(devices_2, 0).realize()
      np.testing.assert_equal(f(a.T).numpy(), [[i+1, 4], [3, i+1]])
  def test_rand_like_on_shard(self, axis=None):
    t = Tensor.empty((16, 16)).shard(devices_2, axis=axis)
    t2 = Tensor.rand_like(t)
    self.assertEqual(t.shape, t2.shape)
    self.assertEqual(t.device, t2.device)
    self.assertEqual(t.dtype, t2.dtype)
    self.assertEqual(t.uop.axis, t2.uop.axis)
    t2.realize()
  def test_rand_like_on_shard_axis(self): self.test_rand_like_on_shard(0)

  def test_full_like_on_shard(self, axis=None):
    t = Tensor.empty((16, 16)).shard(devices_2, axis=axis)
    t2 = Tensor.full_like(t, 1.0)
    self.assertEqual(t.shape, t2.shape)
    self.assertEqual(t.device, t2.device)
    self.assertEqual(t.dtype, t2.dtype)
    self.assertEqual(t.uop.axis, t2.uop.axis)
    self.assertEqual(t2.tolist(), [[1.0]*16]*16)
    check_schedule(Tensor.full_like(t, 1.0), 2)  # one fill per device, no copy
  def test_full_like_on_shard_axis(self): self.test_full_like_on_shard(0)
  def test_full_like_on_shard_no_buffer(self):
    self.assertEqual(Tensor.ones(8, device=devices_2, axis=0).full_like(7, buffer=False).tolist(), [7]*8)

  def test_dropout_on_shard(self):
    with Context(TRAINING=1):
      X = Tensor.ones(256).to(devices_2)
      output = X.dropout(0.5).numpy()
      unique, counts = np.unique(output, return_counts=True)
      assert set(unique) == {0, 2}, unique
      assert 96 < counts[0] < 160, counts[0]

  def test_dropout_on_shard_axis(self):
    with Context(TRAINING=1):
      X = Tensor.ones(512).shard(devices_2, axis=0)
      output = X.dropout(0.5).numpy()
      unique, counts = np.unique(output, return_counts=True)
      assert set(unique) == {0, 2}, unique
      assert 192 < counts[0] < 320, counts[0]

  @unittest.skip("TODO: this requires forced_realize to be deleted.")
  def test_shard_memory(self):
    devices = (d0, d1, d2, d3)
    t = Tensor.zeros(16, 16).contiguous()
    t.shard_(devices, axis=0).realize()
    assert all([lb is lb.base and lb.realized.base.nbytes == 4 * 16 * lb.dtype.itemsize for lb in t.uop.src])

  def test_clone(self):
    for axis in (None, 0):
      t = Tensor.arange(16).reshape(4, 4).clone().shard(devices_2, axis=axis).contiguous().realize()
      t_clone = t.clone().realize()
      self.assertEqual(t_clone.device, t.device)
      self.assertEqual(t_clone.uop.axis, axis)
      self.assertEqual(t_clone.tolist(), t.tolist())
      t_clone += 1
      self.assertNotEqual(t_clone.tolist(), t.tolist())

@needs_devices(5)
class TestHandleData(unittest.TestCase):
  def test_copied_to_device(self):
    device = (d0, d1, d2, d3)
    t = Tensor([1, 2, 3, 4]).shard(device).realize()
    not_covered = t.to(d4)
    sched = not_covered.schedule_linear().src
    assert len(sched) == 1
    # setup again because create_schedule has side effect
    t = Tensor([1, 2, 3, 4]).shard(device).realize()
    not_covered = t.to(d4)
    assert not_covered.realize().tolist() == [1, 2, 3, 4]

    for d in device:
      t = Tensor([1, 2, 3, 4]).shard(device).realize()
      covered = t.to(d)
      sched = covered.schedule_linear().src
      # TODO: this isn't optimized out anymore
      #assert len(sched) == 0
      # setup again because create_schedule has side effect
      t = Tensor([1, 2, 3, 4]).shard(device).realize()
      covered = t.to(d)
      assert covered.realize().tolist() == [1, 2, 3, 4]

@needs_devices(2)
class TestMultiBufferView(unittest.TestCase):
  def _check(self, a_ref:Tensor, a_multi:Tensor, view_fn):
    b_ref = view_fn(a_ref)
    b_multi = view_fn(a_multi).contiguous()
    linear, externs = b_multi.linear_with_externs()
    if all(not d.startswith(("WEBGPU", "CL")) for d in b_multi.device):
      compiled = [call for call in linear.src if call.src[0].op is Ops.SINK]
      if len(compiled) != 0: raise KernelCountException(0, len(compiled))
    run_schedule(linear, externs)
    np.testing.assert_equal(b_multi.numpy(), b_ref.numpy())

  def test_shrink_2d(self):
    ref = Tensor.arange(6*4).reshape(6, 4).clone().realize()
    a = Tensor.arange(6*4).reshape(6, 4).clone().shard(devices_2, axis=1).realize()
    self._check(ref, a, lambda t: t.shrink(((1, 4), None)))

  def test_reshape_then_shrink(self):
    ref = Tensor.arange(8*6).reshape(8, 6).clone().realize()
    a = Tensor.arange(8*6).reshape(8, 6).clone().shard(devices_2, axis=1).realize()
    self._check(ref, a, lambda t: t.reshape(4, 2, 6)[1])

  def test_chained_shrink(self):
    ref = Tensor.arange(10*8).reshape(10, 8).clone().realize()
    a = Tensor.arange(10*8).reshape(10, 8).clone().shard(devices_2, axis=1).realize()
    self._check(ref, a, lambda t: t.shrink(((2, 8), None)).shrink(((1, 4), None)))

  @needs_devices(4)
  def test_4_devices(self):
    ref = Tensor.arange(8*12).reshape(8, 12).clone().realize()
    a = Tensor.arange(8*12).reshape(8, 12).clone().shard(devices_4, axis=1).realize()
    out = a[5].contiguous()
    linear, externs = out.linear_with_externs()
    if all(not d.startswith(("WEBGPU", "CL")) for d in out.device):
      compiled = [call for call in linear.src if call.src[0].op is Ops.SINK]
      self.assertEqual(len(compiled), 0)
    run_schedule(linear, externs)
    np.testing.assert_equal(out.numpy(), ref[5].numpy())

@needs_devices(4)
class Test2DShard(unittest.TestCase):
  def setUp(self):
    self.devices_4 = tuple(f"{Device.DEFAULT}:{i}" for i in range(4))
    self.rng = UOp.range(4, 0, AxisType.DEVICE)
    self.rng0, self.rng1 = self.rng // 2, self.rng % 2

  def _shard_2d(self, t:Tensor) -> Tensor:
    u = t.uop.copy_to_device(self.devices_4)._shard(0, self.rng0)._shard(1, self.rng1).unshard((0, 1), (self.rng0, self.rng1))
    return Tensor(u)

  def test_2d_shard_copy_to_one(self):
    ref = Tensor.arange(8*6).reshape(8, 6).contiguous().realize()
    np.testing.assert_equal(self._shard_2d(ref).to(Device.DEFAULT).numpy(), ref.numpy())

  def test_2d_shard_clone(self):
    ref = Tensor.arange(16).reshape(4, 4).realize()
    t = self._shard_2d(ref)
    out = t.clone().realize()
    np.testing.assert_equal(out.numpy(), ref.numpy())
    out.assign(out + 1).realize()
    np.testing.assert_equal(out.numpy(), ref.numpy() + 1)
    np.testing.assert_equal(t.numpy(), ref.numpy())
  def test_2d_shard_elementwise_movement(self):
    # the canonical device tuple keeps the 2-axis UNSHARD in the Tensor (no COPY to a replicated value)
    ref = Tensor.arange(16).reshape(4, 4).contiguous().realize()
    t = Tensor(ref.uop.copy_to_device(devices_4)._shard(0, self.rng0)._shard(1, self.rng1).unshard((0, 1), (self.rng0, self.rng1)))
    self.assertIs(t.uop.op, Ops.UNSHARD)
    out = ((t + 1).permute(1, 0).reshape(2, 2, 4) * t.permute(1, 0).reshape(2, 2, 4)).numpy()
    np.testing.assert_equal(out, ((ref.numpy() + 1) * ref.numpy()).T.reshape(2, 2, 4))

  def test_2d_shard_sum_all(self):
    ref = Tensor.arange(16).reshape(4, 4).contiguous().realize()
    t = self._shard_2d(ref)
    out = t.sum().contiguous().realize()
    np.testing.assert_equal(out.numpy(), np.array(ref.numpy().sum()))

  def test_2d_shard_sum_non_sharded_axis(self):
    ref = Tensor.arange(4*4*2).reshape(4, 4, 2).contiguous().realize()
    t = self._shard_2d(ref)
    out = t.sum(axis=2).contiguous().realize()
    np.testing.assert_equal(out.numpy(), ref.numpy().sum(axis=2))

  def test_2d_shard_matmul(self):
    a = Tensor.arange(16).reshape(4, 4).contiguous().realize()
    b = Tensor.arange(16).reshape(4, 4).contiguous().realize()
    a_s = self._shard_2d(a)
    b_s = self._shard_2d(b)
    out = (a_s @ b_s).contiguous().realize()
    np.testing.assert_equal(out.numpy(), a.numpy() @ b.numpy())

class TestMultiTransformer(unittest.TestCase):
  @unittest.skip("super slow")
  def test_llama1b_full(self):
    from tinygrad.helpers import fetch
    fetch("https://huggingface.co/bofenghuang/Meta-Llama-3-8B/resolve/main/original/tokenizer.model", "tokenizer.model", subdir="llama3-1b-instruct")
    model = fetch("https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q6_K.gguf",
                  "Llama-3.2-1B-Instruct-Q6_K.gguf", subdir="llama3-1b-instruct")

    device = tuple(f"{Device.DEFAULT}:{i}" for i in range(2))
    from examples.llama3 import build_transformer
    real_model = build_transformer(model, model_size="1B", device=Device.DEFAULT)
    shard_model = build_transformer(model, model_size="1B", device=device)

    last_tok = 0
    real_tok = real_model(Tensor([[last_tok]], device=Device.DEFAULT), 0)
    shard_tok = shard_model(Tensor([[last_tok]], device=device), 0)
    self.assertEqual(real_tok.item(), shard_tok.item())

@needs_devices(4)
class TestShrinkMultiTensorShardedAxis(unittest.TestCase):
  # shrink a multitensor on sharded axis
  def test_shrink_bad_args(self):
    t = Tensor.arange(64).reshape(8, 8).clone().realize()
    t.shard_([f"{Device.DEFAULT}:{i}" for i in range(4)], axis=0)

    with self.assertRaises(RuntimeError):
      # sharded axis shrink on non-device boundry is not allowed
      a = t.shrink(((0, 3), (0, 8))).contiguous()
      a.schedule_linear()
    a = t.shrink(((0, 2), (2, 4)))
    assert a.shape == (2, 2)
    ref = Tensor.arange(64).reshape(8, 8).shrink(((0, 2), (2, 4)))
    np.testing.assert_equal(a.numpy(), ref.numpy())

    a = t.shrink(((0, 2), (0, 8))).contiguous()
    a.schedule_linear()
    assert a.shape == (2, 8)

    p = a.pad(((0, 6), (0, 0))).contiguous()
    p.schedule_linear()
    assert p.shape == (8, 8)

  def test_ops(self):
    t = Tensor.arange(64).reshape(8, 8).clone().realize()
    t.shard_([f"{Device.DEFAULT}:{i}" for i in range(4)], axis=0)
    for i in range(2):
      print(f"{i=}")
      a = t.shrink(((0+2*i,2+2*i),None))
      b = Tensor(t.numpy()[0+2*i:2+2*i])
      assert a.shape == b.shape == (2, 8)
      np.testing.assert_allclose(a.numpy(), b.numpy())
      # cast
      np.testing.assert_allclose(a.float().numpy(), b.float().numpy())

      # elementwise
      np.testing.assert_allclose(a.exp().numpy(), b.exp().numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose((a+a).numpy(), (b+b).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_equal((a+1).numpy(), (b+1).numpy())
      np.testing.assert_equal((1+a).numpy(), (1+b).numpy())
      np.testing.assert_allclose((a.bool().where(a+a, a)).numpy(), (b.bool().where(b+b, b)).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose((a.bool().where(1, 0)).numpy(), (b.bool().where(1, 0)).numpy(), rtol=1e-7, atol=1e-3)

      # reduce
      np.testing.assert_allclose(a.max().numpy(), b.max().numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.sum().numpy(), b.sum().numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.max(0).numpy(), b.max(0).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.sum(0).numpy(), b.sum(0).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.max(1).numpy(), b.max(1).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.sum(1).numpy(), b.sum(1).numpy(), rtol=1e-7, atol=1e-3)

      # pad it back
      np.testing.assert_allclose(a.pad(((2*i, 2*(4-i-1)), None)).numpy(), b.pad(((2*i, 2*(4-i-1)), None)).numpy(), rtol=1e-7, atol=1e-3)

      # other movement
      np.testing.assert_allclose(a.pad((None, (1, 1))).numpy(), b.pad((None, (1, 1))).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.shrink((None, (1, 3))).numpy(), b.shrink((None, (1, 3))).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.permute((1, 0)).numpy(), b.permute((1, 0)).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.reshape((2, 2, 4)).numpy(), b.reshape((2, 2, 4)).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.reshape((2, 1, 8)).expand((2, 5, 8)).numpy(), b.reshape((2, 1, 8)).expand((2, 5, 8)).numpy(), rtol=1e-7, atol=1e-3)
      np.testing.assert_allclose(a.flip(-1).numpy(), b.flip(-1).numpy(), rtol=1e-7, atol=1e-3)

  def test_add_two_partitions(self):
    t = Tensor.arange(64).reshape(8, 8).clone().realize()
    t.shard_([f"{Device.DEFAULT}:{i}" for i in range(4)], axis=0)

    a = t.shrink(((2, 4), None))
    b = t.shrink(((6, 8), None))
    na = t.numpy()[2:4]
    nb = t.numpy()[6:8]
    np.testing.assert_equal(a.numpy(), na)
    np.testing.assert_equal(b.numpy(), nb)
    np.testing.assert_equal((a+b).numpy(), na+nb)
    c = a.pad(((2, 4), None)) + b.pad(((6, 0), None))
    c.realize()
    expected = np.concatenate([np.zeros_like(t.numpy()[0:2]), na, np.zeros_like(t.numpy()[4:6]), nb])
    np.testing.assert_equal(c.numpy(), expected)

  def test_add_different_tensors(self):
    devices = [f"{Device.DEFAULT}:{i}" for i in range(4)]
    x = Tensor.arange(64).reshape(8, 8).clone().realize().shard(devices, axis=0)

    to_add = []
    for i in range(len(devices)):
      to_add.append((Tensor.ones(2, 8) * i).shard(devices))

    added:list[Tensor] = []
    for i, a in enumerate(to_add):
      added.append(x[2*i:2*i+2] + a)

    output = added[0].cat(*added[1:])
    expected = np.arange(64).reshape((8,8)) + np.array([[0,0,1,1,2,2,3,3] for _ in range(8)]).T
    np.testing.assert_allclose(output.numpy(), expected)

@needs_devices(2)
class TestBatchNorm(unittest.TestCase):
  def test_unsynced_backprop_sync_weights(self):
    from extra.lr_scheduler import OneCycleLR
    from examples.hlb_cifar10 import UnsyncedBatchNorm
    GPUS = devices_2

    with Context(TRAINING=1):
      conv = nn.Conv2d(3, 16, 3)
      bn = UnsyncedBatchNorm(16, num_devices=len(GPUS))

      for k, p in get_state_dict([conv, bn]).items():
        if 'running_mean' in k or 'running_var' in k:
          p.shard_(GPUS, axis=0)
        else:
          p.to_(GPUS)
      optim = nn.optim.Adam(get_parameters([conv, bn]))
      lr_sched = OneCycleLR(optim, max_lr=0.1, pct_start=0.1, div_factor=100, final_div_factor=0.1, total_steps=10)
      lr_sched.step()

      fake_image = Tensor.rand((4, 3, 8, 8)).shard(GPUS, axis=0)

      out = bn(conv(fake_image))
      optim.zero_grad()
      out.mean().backward()
      optim.step()

@needs_devices(2)
class TestMultiFromUnrenderable(unittest.TestCase):
  def test_from_npy(self):
    t = Tensor(np.arange(100, dtype=np.uint32))
    ll = t.shard((d0, d1), axis=0) + 1
    np.testing.assert_equal(ll.numpy(), np.arange(100)+1)

@needs_devices(4)
class TestMultiSetitem(unittest.TestCase):
  device = tuple(f"{Device.DEFAULT}:{i}" for i in range(4))

  def _t(self, axis): return Tensor.arange(16).clone().realize().shard(self.device, axis=axis)

  def test_setitem_scalar_axis0(self):
    t = self._t(0)
    t[1] = 99
    self.assertListEqual(t.tolist(), [0,99,2,3,4,5,6,7,8,9,10,11,12,13,14,15])

  def test_setitem_scalar_axis_none(self):
    t = self._t(None)
    t[1] = 99
    self.assertListEqual(t.tolist(), [0,99,2,3,4,5,6,7,8,9,10,11,12,13,14,15])

  def test_setitem_slice_cross_shard(self):
    t = self._t(0)
    t[2:6] = 99
    self.assertListEqual(t.tolist(), [0,1,99,99,99,99,6,7,8,9,10,11,12,13,14,15])

  def test_setitem_full_slice(self):
    t = self._t(0)
    t[:] = 42
    self.assertListEqual(t.tolist(), [42]*16)

  def test_setitem_stride(self):
    t = self._t(0)
    t[::4] = 0
    self.assertListEqual(t.tolist(), [0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15])

  def test_setitem_single_shard(self):
    t = self._t(0)
    t[13] = 99
    self.assertListEqual(t.tolist(), [0,1,2,3,4,5,6,7,8,9,10,11,12,99,14,15])

  def test_setitem_tensor_value_replicated(self):
    t = self._t(0)
    t[2:6] = Tensor([90, 91, 92, 93]).shard(self.device)
    self.assertListEqual(t.tolist(), [0,1,90,91,92,93,6,7,8,9,10,11,12,13,14,15])

  def test_setitem_tensor_value_sharded_aligned(self):
    t = self._t(0)
    t[::4] = Tensor([90, 91, 92, 93]).shard(self.device, axis=0)
    self.assertListEqual(t.tolist(), [90,1,2,3,91,5,6,7,92,9,10,11,93,13,14,15])

@needs_devices(2)
class TestTensorOps(unittest.TestCase):
  def test_interpolate(self):
    helper_test_shard_op([(4,3,3)], lambda x: Tensor.interpolate(x, (5,5)))

  def test_bitcast(self):
    helper_test_shard_op([(256,)], lambda x: x.bitcast(dtypes.int))

  @unittest.skipIf(Device.DEFAULT == "CL", "no views")
  def test_bitcast_assign(self):
    t = Tensor([0, 0, 0, 0], dtype=dtypes.int32).shard(devices_2, axis=0).contiguous().realize()
    t.bitcast(dtypes.uint32).assign(Tensor([1, 2, 3, 4], dtype=dtypes.uint32).shard(devices_2, axis=0))
    self.assertEqual(t.tolist(), [1, 2, 3, 4])

  @needs_devices(4)
  def test_reshape_copy(self):
    t = Tensor([1, 2, 3, 4]).shard(devices_2, axis=0).contiguous().realize()
    self.assertEqual(t.reshape(2, 2).to((d2, d3)).realize().tolist(), [[1, 2], [3, 4]])

if __name__ == '__main__':
  unittest.main()
