import os, pathlib, tempfile, unittest
import multiprocessing.shared_memory as shared_memory
import numpy as np
from tinygrad import Tensor, Device, dtypes
from tinygrad.dtype import DType, DTYPES_DICT
from tinygrad.nn.state import safe_load, safe_save, get_state_dict, torch_load
from tinygrad.function import function
from tinygrad.helpers import Timing, fetch, OSX, dedup, Context, GlobalCounters

class TempDirTestCase(unittest.TestCase):
  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
  def tearDown(self):
    self.temp_dir.cleanup()
  def tmp(self, name:str) -> str:
    return (pathlib.Path(self.temp_dir.name) / name).as_posix()

def compare_weights_both(url):
  import torch
  fn = fetch(url)
  tg_weights = get_state_dict(torch_load(fn))
  torch_weights = get_state_dict(torch.load(fn, map_location=torch.device('cpu'), weights_only=False), tensor_type=torch.Tensor)
  assert list(tg_weights.keys()) == list(torch_weights.keys())
  for k in tg_weights:
    if tg_weights[k].dtype == dtypes.bfloat16: tg_weights[k] = torch_weights[k].float() # numpy doesn't support bfloat16
    if torch_weights[k].dtype == torch.bfloat16: torch_weights[k] = torch_weights[k].float() # numpy doesn't support bfloat16
    if torch_weights[k].requires_grad: torch_weights[k] = torch_weights[k].detach()
    np.testing.assert_equal(tg_weights[k].numpy(), torch_weights[k].numpy(), err_msg=f"mismatch at {k}, {tg_weights[k].shape}")
  print(f"compared {len(tg_weights)} weights")

class TestTorchLoad(TempDirTestCase):
  def test_load_expanded(self):
    import torch
    torch.save({"w": torch.tensor([1.]).expand(2)}, self.tmp("expanded.pt"))
    self.assertEqual(torch_load(self.tmp("expanded.pt"))["w"].tolist(), [1., 1.])

  def test_load_strided(self):
    import torch
    t = torch.arange(1., 13.).reshape(3, 4)
    torch.save({"col": t[:, 1], "step": t[::2], "block": t[:, 1:3], "empty": t[:, 1:1]}, self.tmp("strided.pt"))
    ret = torch_load(self.tmp("strided.pt"))
    self.assertEqual(ret["col"].tolist(), [2., 6., 10.])
    self.assertEqual(ret["step"].tolist(), [[1., 2., 3., 4.], [9., 10., 11., 12.]])
    self.assertEqual(ret["block"].tolist(), [[2., 3.], [6., 7.], [10., 11.]])
    self.assertEqual(ret["empty"].shape, (3, 0))
    torch.save({"empty": t.to(torch.bfloat16)[:, 1:1]}, self.tmp("strided_bf16.pt"))
    self.assertEqual(torch_load(self.tmp("strided_bf16.pt"))["empty"].shape, (3, 0))

  @unittest.skipUnless(dtypes.bfloat16 in Device[Device.DEFAULT].renderer.supported_dtypes(), f"no bfloat16 on {Device.DEFAULT}")
  def test_load_strided_bf16(self):
    import torch
    torch.save({"col": torch.arange(1., 13.).reshape(3, 4).to(torch.bfloat16)[:, 1]}, self.tmp("strided_bf16.pt"))
    self.assertEqual(torch_load(self.tmp("strided_bf16.pt"))["col"].float().tolist(), [2., 6., 10.])

  def test_load_llama2bfloat(self): compare_weights_both("https://huggingface.co/qazalin/bf16-lightweight/resolve/main/consolidated.00.pth?download=true")

  # pytorch tar format
  def test_load_resnet(self): compare_weights_both('https://download.pytorch.org/models/resnet50-19c8e357.pth')

  # shared storage (mixtral-8x7b-32kseqlen)
  def test_shared_storage(self):
    import torch
    fn = self.tmp("shared_storage.pth")
    torch.save({"a": (a := torch.randn(100)), "b": a[5:]}, fn, _use_new_zipfile_serialization=False)
    compare_weights_both(fn)

test_fn = pathlib.Path(__file__).parents[2] / "weights/LLaMA/7B/consolidated.00.pth"
#test_size = test_fn.stat().st_size
test_size = 1024*1024*1024*2

def _test_bitcasted(t: Tensor, dt: DType, expected):
  np.testing.assert_allclose(t.bitcast(dt).numpy(), expected)

# sudo su -c 'sync; echo 1 > /proc/sys/vm/drop_caches' && python3 test/runtime/test_disk_tensor.py TestRawDiskBuffer.test_readinto_read_speed
class TestRawDiskBuffer(unittest.TestCase):
  @unittest.skipIf(not test_fn.exists(), "download LLaMA weights for read in speed tests")
  def test_readinto_read_speed(self):
    tst = np.empty(test_size, np.uint8)
    with open(test_fn, "rb") as f:
      with Timing("copy in ", lambda et_ns: f" {test_size/et_ns:.2f} GB/s"):
        f.readinto(tst)
  def test_bitcasts_on_disk(self):
    _, tmp = tempfile.mkstemp()
    # ground truth = https://evanw.github.io/float-toy/
    t = Tensor.empty((3, 16), dtype=dtypes.uint8, device=f"disk:{tmp}") # uint8
    # all zeroes
    _test_bitcasted(t, dtypes.float16, 0.0)
    _test_bitcasted(t, dtypes.uint16, 0)
    _test_bitcasted(t, dtypes.float32, 0.0)
    _test_bitcasted(t, dtypes.uint32, 0)
    # pi in float16 stored via int16
    t.bitcast(dtypes.uint16).assign(Tensor.full((3, 8), 0x4248, dtype=dtypes.uint16)).realize()
    _test_bitcasted(t, dtypes.float16, 3.140625)
    _test_bitcasted(t, dtypes.float32, 50.064727)
    _test_bitcasted(t, dtypes.uint16, 0x4248)
    _test_bitcasted(t, dtypes.uint32, 0x42484248)
    # pi in float32 stored via float32
    t.bitcast(dtypes.float32).assign(Tensor.full((3, 4), 3.1415927, dtype=dtypes.float32)).realize()
    _test_bitcasted(t, dtypes.float32, 3.1415927)
    _test_bitcasted(t, dtypes.uint32, 0x40490FDB)
    # doesn't suport normal cast
    with self.assertRaisesRegex(RuntimeError, "DISK has no renderers"):
      Tensor.empty((4,), dtype=dtypes.int16, device=f"disk:{tmp}").cast(dtypes.float16).to(None).realize()

    # Those two should be moved to test_dtype.py:test_shape_change_bitcast after bitcast works on non-disk
    with self.assertRaises(RuntimeError):
      # should fail because 3 int8 is 3 bytes but float16 is two and 3 isn't a multiple of 2
      Tensor.empty((3,), dtype=dtypes.int8, device=f"DISK:{tmp}").bitcast(dtypes.float16).shape

    pathlib.Path(tmp).unlink()

class TestSafetensors(TempDirTestCase):
  def test_column_to_cpu(self):
    path = self.tmp("column.safetensors")
    safe_save({"w": Tensor.arange(12).float().reshape(3, 4)}, path)
    column = safe_load(path)["w"][:, 1]
    self.assertEqual(column.to("CPU").tolist(), [1.0, 5.0, 9.0])

  def test_bitcast_contiguous_to_cpu(self):
    path = self.tmp("column_contiguous.safetensors")
    safe_save({"w": Tensor.ones(2, 2)}, path)
    column = safe_load(path)["w"][:, :1].bitcast(dtypes.int32)
    self.assertEqual(column.contiguous().to("CPU").tolist(), [[1065353216], [1065353216]])

  def test_real_safetensors(self):
    import torch
    from safetensors.torch import save_file
    torch.manual_seed(1337)
    tensors = {
      "weight1": torch.randn((16, 16)),
      "weight2": torch.arange(0, 17, dtype=torch.uint8),
      "weight3": torch.arange(0, 17, dtype=torch.int32).reshape(17,1,1),
      "weight4": torch.arange(0, 2, dtype=torch.uint8),
    }
    save_file(tensors, self.tmp("real.safetensors"))

    ret = safe_load(self.tmp("real.safetensors"))
    for k,v in tensors.items(): np.testing.assert_array_equal(ret[k].numpy(), v.numpy())
    safe_save(ret, self.tmp("real.safetensors_alt"))
    with open(self.tmp("real.safetensors"), "rb") as f:
      with open(self.tmp("real.safetensors_alt"), "rb") as g:
        assert f.read() == g.read()
    ret2 = safe_load(self.tmp("real.safetensors_alt"))
    for k,v in tensors.items(): np.testing.assert_array_equal(ret2[k].numpy(), v.numpy())

  def test_real_safetensors_open(self):
    fn = self.tmp("real_safe")
    state_dict = {"tmp": Tensor.rand(10,10)}
    safe_save(state_dict, fn)
    import os
    assert os.path.getsize(fn) == 8+0x40+(10*10*4)
    from safetensors import safe_open
    with safe_open(fn, framework="pt", device="cpu") as f:
      assert sorted(f.keys()) == sorted(state_dict.keys())
      for k in f.keys():
        np.testing.assert_array_equal(f.get_tensor(k).numpy(), state_dict[k].numpy())

  @unittest.skip("this test takes 7 seconds. TODO: make disk assign lazy")
  def test_efficientnet_safetensors(self):
    from extra.models.efficientnet import EfficientNet
    model = EfficientNet(0)
    state_dict = get_state_dict(model)
    safe_save(state_dict, self.tmp("eff0"))
    state_dict_loaded = safe_load(self.tmp("eff0"))
    assert sorted(state_dict_loaded.keys()) == sorted(state_dict.keys())
    for k,v in state_dict.items():
      np.testing.assert_array_equal(v.numpy(), state_dict_loaded[k].numpy())

    # load with the real safetensors
    from safetensors import safe_open
    with safe_open(self.tmp("eff0"), framework="pt", device="cpu") as f:
      assert sorted(f.keys()) == sorted(state_dict.keys())
      for k in f.keys():
        np.testing.assert_array_equal(f.get_tensor(k).numpy(), state_dict[k].numpy())

  def _test_huggingface_enet_safetensors(self, fn):
    state_dict = safe_load(fn)
    assert len(state_dict.keys()) == 244
    assert 'blocks.2.2.se.conv_reduce.weight' in state_dict
    assert state_dict['blocks.0.0.bn1.num_batches_tracked'].numpy() == 276570
    assert state_dict['blocks.2.0.bn2.num_batches_tracked'].numpy() == 276570

  def test_huggingface_enet_safetensors(self):
    # test a real file
    fn = fetch("https://huggingface.co/timm/mobilenetv3_small_075.lamb_in1k/resolve/main/model.safetensors")
    self._test_huggingface_enet_safetensors(fn)

  def test_huggingface_enet_safetensors_fromurl(self):
    # test tensor input
    t = Tensor.from_url("https://huggingface.co/timm/mobilenetv3_small_075.lamb_in1k/resolve/main/model.safetensors")
    self._test_huggingface_enet_safetensors(t)

  def test_metadata(self):
    metadata = {"hello": "world"}
    safe_save({}, self.tmp('metadata.safetensors'), metadata)
    import struct
    with open(self.tmp('metadata.safetensors'), 'rb') as f:
      dat = f.read()
    sz = struct.unpack(">Q", dat[0:8])[0]
    import json
    assert json.loads(dat[8:8+sz])['__metadata__']['hello'] == 'world'

  def test_safe_save_only_copy(self):
    from tinygrad.helpers import GlobalCounters
    t = Tensor.rand(10, 10).realize()
    GlobalCounters.reset()
    safe_save({"t": t}, self.tmp("test_copy.safetensors"))
    assert GlobalCounters.global_ops == 0, f"safe_save should have no compute, got {GlobalCounters.global_ops} ops"

  def test_save_all_dtypes(self):
    for dtype in dedup(DTYPES_DICT.values()):
      if dtype in dtypes.fp8_fnuz: continue # not supported by safetensors
      path = self.tmp(f"ones.{dtype}.safetensors")
      ones = Tensor(np.random.rand(10,10), dtype=dtype)
      safe_save(get_state_dict(ones), path)
      loaded = list(safe_load(path).values())[0]
      # numpy has no fp8 or bfloat16, compare the stored bytes
      if dtype == dtypes.bfloat16 or dtype in dtypes.fp8s:
        np.testing.assert_equal(ones.bitcast(dtypes.uint8).numpy(), loaded.bitcast(dtypes.uint8).numpy())
      else: np.testing.assert_equal(ones.numpy(), loaded.numpy())

  def test_load_supported_types(self):
    import torch
    from safetensors.torch import save_file
    from safetensors.numpy import save_file as np_save_file
    torch.manual_seed(1337)
    tensors = {
      "weight_F16": torch.randn((2, 2), dtype=torch.float16),
      "weight_F32": torch.randn((2, 2), dtype=torch.float32),
      "weight_U8": torch.tensor([1, 2, 3], dtype=torch.uint8),
      "weight_I8": torch.tensor([-1, 2, 3], dtype=torch.int8),
      "weight_I32": torch.tensor([-1, 2, 3], dtype=torch.int32),
      "weight_I64": torch.tensor([-1, 2, 3], dtype=torch.int64),
      "weight_F64": torch.randn((2, 2), dtype=torch.double),
      "weight_BOOL": torch.tensor([True, False], dtype=torch.bool),
      "weight_I16": torch.tensor([127, 64], dtype=torch.short),
      "weight_BF16": torch.randn((2, 2), dtype=torch.bfloat16),
    }
    save_file(tensors, self.tmp("dtypes_torch.safetensors"))

    loaded = safe_load(self.tmp("dtypes_torch.safetensors"))
    for k,v in loaded.items():
      if v.dtype != dtypes.bfloat16:
        assert v.numpy().dtype == tensors[k].numpy().dtype
        np.testing.assert_allclose(v.numpy(), tensors[k].numpy())

    # pytorch does not support U16, U32, and U64 dtypes.
    tensors = {
      "weight_U16": np.array([1, 2, 3], dtype=np.uint16),
      "weight_U32": np.array([1, 2, 3], dtype=np.uint32),
      "weight_U64": np.array([1, 2, 3], dtype=np.uint64),
    }
    np_save_file(tensors, self.tmp("dtypes_numpy.safetensors"))

    loaded = safe_load(self.tmp("dtypes_numpy.safetensors"))
    for k,v in loaded.items():
      assert v.numpy().dtype == tensors[k].dtype
      np.testing.assert_allclose(v.numpy(), tensors[k])

class TestDiskTensor(TempDirTestCase):
  def test_simple_read_bitcast(self):
    fn = pathlib.Path(self.tmp("dt_simple_read_bitcast"))
    fn.write_bytes(bytes(range(256))*2)
    t = Tensor.empty(16, 16*2, device=f"disk:{self.tmp('dt_simple_read_bitcast')}", dtype=dtypes.uint8)
    out = t[1].bitcast(dtypes.uint16).to(Device.DEFAULT).tolist()
    tout = [(x//256, x%256) for x in out]
    assert tout == list([(x+1,x) for x in range(32,64,2)])

  def test_strided_read(self):
    # test non-contiguous (strided) read raises
    dt = Tensor([0, 1, 2, 3, 4, 5]).to(f"disk:{self.tmp('dt_strided_read')}")
    with self.assertRaisesRegex(RuntimeError, "non-contiguous view is not supported"):
      dt[::2].tolist()

  def test_permuted_read(self):
    # test non-contiguous (permuted) read raises
    dt = Tensor([[0, 1, 2], [3, 4, 5]]).to(f"disk:{self.tmp('dt_permuted_read')}")
    with self.assertRaisesRegex(RuntimeError, "non-contiguous view is not supported"):
      dt.T.tolist()

  def test_simple_setitem(self):
    data = [[1],[2]]
    src = Tensor(data)
    dt = src.to(f"disk:{self.tmp('dt_simple_setitem')}")
    dt[1] = [3]
    self.assertEqual(dt.tolist(), [[1], [3]])

  def test_simple_setitem_float(self):
    dt = Tensor.empty(4, device=f"disk:{self.tmp('dt_simple_setitem_float')}")
    dt[1] = 3.0
    self.assertEqual(dt.tolist(), [0.0, 3.0, 0.0, 0.0])

  def test_strided_setitem(self):
    # test non-contiguous (strided) setitem raises
    dt = Tensor([1, 2, 3, 4, 5, 6]).to(f"disk:{self.tmp('dt_strided_setitem')}")
    with self.assertRaisesRegex(RuntimeError, "non-contiguous view is not supported"):
      dt[::2] = Tensor([10, 20, 30])

  def test_advanced_setitem_not_supported(self):
    dt = Tensor.arange(12).reshape(3, 4).clone().to(f"disk:{self.tmp('dt_advanced_setitem')}")
    with self.assertRaises(RuntimeError, msg="advanced setitem is not supported for DISK tensors"):
      dt[Tensor([0, 2]), Tensor([1, 3])] = 99

  def test_assign_const_to_disk(self):
    # assign from CONST (Tensor.full) to disk - source has no buffer, needs contiguous first
    dt = Tensor.empty(4, device=f"disk:{self.tmp('dt_assign_const')}", dtype=dtypes.int32)
    dt.assign(Tensor.full((4,), 42, dtype=dtypes.int32)).realize()
    np.testing.assert_array_equal(dt.numpy(), [42, 42, 42, 42])

  def test_assign_slice_from_const(self):
    # slice assign from CONST to disk - tests size calculation when no RANGE ops
    dt = Tensor([0, 1, 2, 3], dtype=dtypes.int32).to(f"disk:{self.tmp('dt_slice_const')}")
    dt[1:3].assign(Tensor.full((2,), 99, dtype=dtypes.int32)).realize()
    np.testing.assert_array_equal(dt.numpy(), [0, 99, 99, 3])

  def test_disk_to_disk_copy(self):
    # disk-to-disk copy needs to go through CPU
    src = Tensor([1, 2, 3, 4], dtype=dtypes.int32).to(f"disk:{self.tmp('dt_d2d_src')}")
    dst = Tensor.empty(4, device=f"disk:{self.tmp('dt_d2d_dst')}", dtype=dtypes.int32)
    dst.assign(src.to("CPU")).realize()
    np.testing.assert_array_equal(dst.numpy(), [1, 2, 3, 4])

  def test_assign_to_different_dtype(self):
    # NOTE: this is similar to Y_train in fetch_cifar
    t = Tensor.empty(10, device=f'disk:{self.tmp("dt_assign_to_different_dtype")}', dtype=dtypes.int64)

    for i in range(5):
      data = np.array([3, 3])
      idx = 2 * i
      t[idx:idx+2].assign(data)

    np.testing.assert_array_equal(t.numpy(), np.array([3] * 10))

  def test_assign_with_bitcast(self):
    # bitcast assign is used in safe_save for writing header length
    t = Tensor.empty(16, device=f"disk:{self.tmp('dt_assign_bitcast')}", dtype=dtypes.uint8)
    t[0:8].bitcast(dtypes.int64).assign([12345])
    val = int.from_bytes(t[0:8].data(), 'little')
    self.assertEqual(val, 12345)

  def test_assign_to_bitcast_view(self):
    # assign float values to a float32 view of a uint8 disk buffer (used by safe_save)
    t = Tensor.empty(32, device=f"disk:{self.tmp('dt_bitcast_view_assign')}", dtype=dtypes.uint8)
    # create float32 view of bytes 8-24 (4 floats)
    float_view = t[8:24].bitcast(dtypes.float32)
    float_view.assign(Tensor([1.0, 2.0, 3.0, 4.0], dtype=dtypes.float32, device="CPU"))
    np.testing.assert_array_equal(float_view.numpy(), [1.0, 2.0, 3.0, 4.0])

  def test_assign_cross_device(self):
    # disk assign allows cross-device (source on GPU/CPU, target on disk)
    t = Tensor.empty(4, device=f"disk:{self.tmp('dt_assign_cross')}", dtype=dtypes.float32)
    src = Tensor([1.0, 2.0, 3.0, 4.0])  # on default device
    t.assign(src)
    np.testing.assert_array_equal(t.numpy(), [1.0, 2.0, 3.0, 4.0])

  def test_bitcast_view(self):
    with open(self.tmp('dt_bitcast_view'), "wb") as f: f.write(bytes(range(10, 24)))
    t = Tensor.empty(3, dtype=dtypes.uint, device=f"disk:{self.tmp('dt_bitcast_view')}").shrink([(0, 2)])
    ret = t.bitcast(dtypes.uint16).to("CPU") + 1
    assert ret.tolist() == [2827, 3341, 3855, 4369]

  def test_assign_from_bitcast_view(self):
    with open(self.tmp('dt_assign_from_bitcast_view'), "wb") as f: f.write(bytes(range(10, 24)))
    t = Tensor.empty(14, dtype=dtypes.uint8, device=f"disk:{self.tmp('dt_assign_from_bitcast_view')}")
    ret = Tensor.zeros(2, dtype=dtypes.uint16).contiguous().realize()
    GlobalCounters.reset()
    ret.assign(t[2:6].bitcast(dtypes.uint16)).realize()
    self.assertEqual(GlobalCounters.kernel_count, 1)  # one copy straight into ret
    assert ret.tolist() == [3340, 3854]

  @unittest.skipIf(OSX or Device.DEFAULT == "CL", "new LLVM has an issue on OSX, DEV=CL gives the wrong output")
  def test_bf16_disk_write_read(self):
    t = Tensor([10000, -1, -1000, -10000, 20], dtype=dtypes.float32)
    t.to(f"disk:{self.tmp('dt_bf16_disk_write_read_f32')}").realize()

    # hack to "cast" f32 -> bf16
    with open(self.tmp('dt_bf16_disk_write_read_f32'), "rb") as f: dat = f.read()
    adat = b''.join([dat[i+2:i+4] for i in range(0, len(dat), 4)])
    with open(self.tmp('dt_bf16_disk_write_read_bf16'), "wb") as f: f.write(adat)

    t = Tensor.empty(5, dtype=dtypes.bfloat16, device=f"disk:{self.tmp('dt_bf16_disk_write_read_bf16')}")
    ct = t.to(Device.DEFAULT).cast(dtypes.float)
    assert ct.numpy().tolist() == [9984., -1, -1000, -9984, 20]

  def test_copy_from_disk(self):
    fn = pathlib.Path(self.tmp("dt_copy_from_disk"))
    fn.write_bytes(bytes(range(256))*1024)

    t = Tensor.empty(256*1024, device=f"disk:{self.tmp('dt_copy_from_disk')}", dtype=dtypes.uint8)
    on_dev = t.to(Device.DEFAULT).realize()
    np.testing.assert_equal(on_dev.numpy(), t.numpy())

  def test_copy_from_disk_offset(self):
    fn = pathlib.Path(self.tmp("dt_copy_from_disk_offset"))
    fn.write_bytes(bytes(range(256))*1024)

    for off in [314, 991, 2048, 4096]:
      t = Tensor.empty(256*1024, device=f"disk:{self.tmp('dt_copy_from_disk_offset')}", dtype=dtypes.uint8)[off:]
      on_dev = t.to(Device.DEFAULT).realize()
      np.testing.assert_equal(on_dev.numpy(), t.numpy())
      np.testing.assert_equal(t.detach().to(Device.DEFAULT).numpy(), t.numpy())

  def test_shard_copy_from_disk_slice(self):
    fn = pathlib.Path(self.tmp("dt_shard_copy_from_disk_slice"))
    fn.write_bytes(bytes(range(32)))
    with Context(CACHELEVEL=0):
      t = Tensor.empty(8, 4, device=f"disk:{fn}", dtype=dtypes.uint8)[0:4].shard(("CPU:0", "CPU:1"), axis=0).realize()
      np.testing.assert_equal(t.to("CPU").numpy(), np.arange(16, dtype=np.uint8).reshape(4, 4))

  def test_backward_through_disk(self):
    fn = pathlib.Path(self.tmp("dt_backward_through_disk"))
    fn.write_bytes(np.ones(4, dtype=np.float32).tobytes())
    t = Tensor.empty(4, device=f"disk:{fn}", dtype=dtypes.float32)
    w = t.to(Device.DEFAULT)
    (w * 2).sum().backward()
    np.testing.assert_equal(w.grad.numpy(), [2, 2, 2, 2])

  def test_copy_from_disk_huge(self):
    fn = pathlib.Path(self.tmp("dt_copy_from_disk_huge"))
    size = (1 << 20) + 4096  # more than one io_uring read, even after slicing at an unaligned offset
    fn.write_bytes(np.random.bytes(size))

    for off in [0, 551]:
      t = Tensor.empty(size, device=f"disk:{self.tmp('dt_copy_from_disk_huge')}", dtype=dtypes.uint8)[off:]
      on_dev = t.to(Device.DEFAULT).realize()
      np.testing.assert_equal(on_dev.numpy(), t.numpy())

  @unittest.skip("this allocates a lot of RAM")
  @unittest.skipUnless(OSX, "seems to only be an issue on macOS with file size >2 GiB")
  def test_copy_to_cpu_not_truncated(self):
    fn = self.tmp("dt_copy_to_cpu_not_truncated")
    with open(fn, "wb") as f: f.write(b'\x01' * (size := int(2 * 1024**3)) + (test := b"test"))
    x = Tensor.empty(size + len(test), dtype=dtypes.uint8, device=f"disk:{fn}").to("CPU").realize()
    assert x[size:].data().tobytes() == test

  def test_disk_device_reuse(self):
    from tinygrad.runtime.ops_disk import DiskDevice
    fn = pathlib.Path(self.tmp("dt_device_reuse"))
    fn.write_bytes(bytes(range(256)))
    # create first tensor and realize it
    t1 = Tensor.empty(128, device=f"disk:{fn}", dtype=dtypes.uint8)
    t1.to("CPU").realize()
    # get the DiskDevice and check internal state
    disk_device = Device[f"DISK:{fn}"]
    assert isinstance(disk_device, DiskDevice)
    assert disk_device.refcount == 1
    assert hasattr(disk_device, "mem")
    first_fd = disk_device.fd
    # create second tensor on same file - should reuse the device, not re-open
    t2 = Tensor.empty(64, device=f"disk:{fn}", dtype=dtypes.uint8)
    t2.to("CPU").realize()
    assert disk_device.refcount == 2
    assert disk_device.fd == first_fd, "file descriptor changed - file was unnecessarily re-opened"
    # verify data is correct
    np.testing.assert_equal(t1.numpy(), np.arange(128, dtype=np.uint8))
    np.testing.assert_equal(t2.numpy(), np.arange(64, dtype=np.uint8))

  @unittest.skip("fails with setup_python_cap run")
  def test_disk_open_failure_state(self):
    from tinygrad.runtime.ops_disk import DiskDevice
    fn = pathlib.Path(self.tmp("dt_open_failure"))
    fn.write_bytes(bytes(range(256)))
    os.chmod(fn, 0o000)
    try:
      t = Tensor.empty(100, device=f"disk:{fn}", dtype=dtypes.uint8)
      t.numpy()
    except PermissionError: pass
    # device state should be clean after failed open
    disk_device = Device[f"DISK:{fn}"]
    assert isinstance(disk_device, DiskDevice)
    assert disk_device.size is None, "size should be None after failed open"
    assert not hasattr(disk_device, "mem"), "mem should not exist after failed open"
    # should be able to open with any size after failure
    os.chmod(fn, 0o644)
    t2 = Tensor.empty(200, device=f"disk:{fn}", dtype=dtypes.uint8)
    t2.to("CPU").realize()
    assert disk_device.size == 200

  @unittest.skip("fails with setup_python_cap run")
  def test_disk_permission_error(self):
    fn = pathlib.Path(self.tmp("dt_permission"))
    fn.write_bytes(bytes(range(256)))
    os.chmod(fn, 0o000)
    try:
      with self.assertRaises(PermissionError):
        Tensor.empty(100, device=f"disk:{fn}", dtype=dtypes.uint8).numpy()
    finally:
      os.chmod(fn, 0o644)

class TestPathTensor(TempDirTestCase):
  def setUp(self):
    super().setUp()
    self.test_file = pathlib.Path(self.temp_dir.name) / "test_file.bin"
    self.test_data = np.arange(100, dtype=np.uint8).tobytes()
    with open(self.test_file, "wb") as f:
      f.write(self.test_data)

  def test_path_tensor_with_device(self):
    t = Tensor(self.test_file, device="CPU")
    self.assertEqual(t.shape, (100,))
    self.assertEqual(t.dtype, dtypes.uint8)
    self.assertEqual(t.device, "CPU")
    np.testing.assert_array_equal(t.numpy(), np.frombuffer(self.test_data, dtype=np.uint8))

  def test_path_tensor_empty_file(self):
    empty_file = pathlib.Path(self.temp_dir.name) / "empty_file.bin"
    empty_file.touch()
    t = Tensor(empty_file)
    self.assertEqual(t.shape, (0,))
    self.assertEqual(t.dtype, dtypes.uint8)
    self.assertTrue(t.device.startswith("DISK:"))

  def test_path_tensor_non_existent_file(self):
    non_existent_file = pathlib.Path(self.temp_dir.name) / "non_existent.bin"
    with self.assertRaises(FileNotFoundError):
      Tensor(non_existent_file)

  def test_path_tensor_with_dtype(self):
    t = Tensor(self.test_file, dtype=dtypes.int16)
    self.assertEqual(t.shape, (50,))
    self.assertEqual(t.dtype, dtypes.int16)
    self.assertTrue(t.device.startswith("DISK:"))
    np.testing.assert_array_equal(t.numpy(), np.frombuffer(self.test_data, dtype=np.int16))

  @unittest.skip("permission checks don't work in all environments")
  def test_path_tensor_disk_device_bug(self):
    test_file = pathlib.Path(self.temp_dir.name) / "disk_device_bug"
    with open(test_file, "wb") as f: f.write(bytes(range(10)))
    os.chmod(test_file, 0o000)
    with self.assertRaises(PermissionError):
      Tensor(pathlib.Path(test_file)).tolist()
    os.chmod(test_file, 0o644)
    assert Tensor(pathlib.Path(test_file)).tolist(), list(range(10))

class TestDiskTensorMovement(TempDirTestCase):
  def setUp(self):
    super().setUp()
    self.fn = pathlib.Path(self.tmp("custom_disk_range"))
    Tensor.arange(100, dtype=dtypes.uint8).clone().to(f"disk:{str(self.fn)}").realize()

  def test_simple_read(self):
    t = Tensor(self.fn)
    self.assertTrue(Tensor.all(t.to(None) == Tensor.arange(100, dtype=dtypes.uint8)).item())

  def test_permuted_copy(self):
    t = Tensor(self.fn).reshape(10, 10).T.to("CPU")
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_permuted_copy_multi(self):
    t = Tensor(self.fn).reshape(10, 10).T.to(("CPU:0", "CPU:1"))
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_permuted_copy_multi_in_function(self):
    t = function(lambda x: x.to(("CPU:0", "CPU:1")))(Tensor(self.fn).reshape(10, 10).T)
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_permuted_shard(self):
    t = Tensor(self.fn).reshape(10, 10).T.shard(("CPU:0", "CPU:1"), axis=1)
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_permuted_assign(self):
    t = Tensor.zeros(10, 10, dtype=dtypes.uint8, device="CPU").contiguous().realize().assign(Tensor(self.fn).reshape(10, 10).T)
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_assign_slice_keeps_file(self):
    t = Tensor(self.fn)
    t.realize().tolist()
    for device in ["CPU", ("CPU:1", "CPU:2")]: Tensor.empty(8, dtype=dtypes.uint8, device=device).realize().assign(t[4:12]).realize()
    self.assertEqual(self.fn.read_bytes(), bytes(range(100)))

  def test_assign_to_permuted_view(self):
    t = Tensor.zeros(10, 10, dtype=dtypes.uint8, device="CPU").contiguous().realize()
    t.T.assign(Tensor(self.fn).reshape(10, 10)).realize()
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_contiguous_permuted_copy(self):
    t = Tensor(self.fn).reshape(10, 10).T.contiguous().to("CPU")
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_contiguous_permuted_copy_multi(self):
    t = Tensor(self.fn).reshape(10, 10).T.contiguous().to(("CPU:0", "CPU:1"))
    np.testing.assert_array_equal(t.numpy(), np.arange(100, dtype=np.uint8).reshape(10, 10).T)

  def test_permuted_copy_after_shrink(self):
    for offset in (0, 1):
      for contiguous in (False, True):
        with self.subTest(offset=offset, contiguous=contiguous):
          t = Tensor(self.fn)[offset:offset+4].reshape(2, 2).T
          if contiguous: t = t.contiguous()
          np.testing.assert_array_equal(t.to("CPU").numpy(), np.arange(offset, offset+4, dtype=np.uint8).reshape(2, 2).T)
          self.assertEqual(self.fn.read_bytes(), bytes(range(100)))

  def test_slice_read(self):
    t = Tensor(self.fn)
    self.assertListEqual(t[16:18].tolist(), [16,17])

  def test_slice_read_cat(self):
    t = Tensor(self.fn)
    with self.assertRaises(AssertionError):
      self.assertListEqual(Tensor.cat(t[16:18], t[20:22]).tolist(), [16,17,20,21])

  def test_slice_sum(self):
    t = Tensor(self.fn)
    with self.assertRaises(AssertionError):
      self.assertListEqual((t[16:18]+t[20:22]).tolist(), [16+20,17+21])

class TestRawShmBuffer(unittest.TestCase):
  def test_e2e(self):
    t = Tensor.randn(2, 2, 2).realize()

    # copy to shm
    shm_name = (s := shared_memory.SharedMemory(create=True, size=t.nbytes())).name
    s.close()
    t_shm = t.to(f"disk:shm:{shm_name}").realize()

    # copy from shm
    t2 = t_shm.to(Device.DEFAULT).realize()

    assert np.allclose(t.numpy(), t2.numpy())
    s.unlink()

if __name__ == "__main__":
  unittest.main()
