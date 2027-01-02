import unittest
from unittest.mock import patch
from tinygrad import Device, dtypes, Tensor
from tinygrad.device import Buffer
from tinygrad.helpers import Context, DEV
from test.helpers import needs_devices

class TestBuffer(unittest.TestCase):
  def test_host_view(self):
    b = Buffer("CPU", 16)
    v = b.view(4, 4)
    host = v.host
    host.view(fmt='H')[0] = 0x1234
    self.assertEqual(b.host.view(fmt='H')[2], 0x1234)
    self.assertEqual(v._buf, b._buf + 4)
    self.assertIs(v.host, host)
    self.assertIs(v.meta, b.meta)

  def test_mapping(self):
    b = Buffer("CPU", 8, initial_value=b"abcdefgh")
    self.assertEqual(b.get_buf("PYTHON"), b._buf)
    v = b.view(4, 2)
    mapped = v.get_storage("PYTHON")
    self.assertEqual(mapped.buf, b._buf + 2)
    self.assertEqual(bytes(mapped.host.mv), b"cdef")
    self.assertIs(mapped.host, v.host)
    self.assertIsNone(mapped.meta)
    self.assertIs(v.get_storage("PYTHON"), mapped)

  def test_view_reallocation(self):
    b = Buffer("CPU", 8)
    v = b.view(4, 2)
    old = v.get_storage("PYTHON")
    b.deallocate()
    b.allocate()
    self.assertFalse(v.is_allocated())
    v.host[:] = b"test"
    self.assertIsNot(v.get_storage("PYTHON"), old)
    self.assertEqual(bytes(v.get_storage("PYTHON").host.mv), b"test")

  def test_cache_owned_storage_only(self):
    for opaque in (None, memoryview(bytearray(8))):
      with self.subTest(imported=opaque is not None), Context(LRU=1):
        b = Buffer("PYTHON", 8, opaque=opaque, allocator=type(Device["PYTHON"].allocator)(Device["PYTHON"]))
        buf = b._buf
        self.assertFalse(b.allocator.cache)
        b.deallocate()
        self.assertEqual(b._buf is buf, opaque is None)

  def test_free_cache_reentrant(self):
    with Context(LRU=1):
      alloc = type(Device["PYTHON"].allocator)(Device["PYTHON"])
      b1, b2 = Buffer("PYTHON", 8, allocator=alloc).allocate(), Buffer("PYTHON", 16, allocator=alloc).allocate()
      b1.deallocate()
      with patch.object(alloc, "_free", side_effect=lambda *_: b2.deallocate() if b2.is_allocated() else None) as free:
        alloc.free_cache()
      self.assertEqual(free.call_count, 2)
      self.assertFalse(alloc.cache)

@unittest.skipIf(Device.DEFAULT in {"WEBGPU", "CL"}, "subbuffer not supported")
class TestSubBuffer(unittest.TestCase):
  def setUp(self):
    self.buf = Buffer(Device.DEFAULT, 10, initial_value=bytes(range(10)))
    self.buf_unalloc = Buffer(Device.DEFAULT, 10)

  def test_subbuffer(self):
    vbuf = self.buf.view(2, offset=3).ensure_allocated()
    tst = vbuf.as_memoryview().tolist()
    assert tst == [3, 4]

  def test_subbuffer_cast(self):
    # NOTE: bitcast depends on endianness
    vbuf = self.buf.view(4, offset=3).ensure_allocated()
    tst = vbuf.as_memoryview().cast("H").tolist()
    assert tst == [3|(4<<8), 5|(6<<8)]

  def test_subbuffer_double(self):
    vbuf = self.buf.view(4, offset=3).ensure_allocated()
    vvbuf = vbuf.view(2, offset=1).ensure_allocated()
    tst = vvbuf.as_memoryview().tolist()
    assert tst == [4, 5]

  def test_subbuffer_len(self):
    vbuf = self.buf.view(5, 2).ensure_allocated()
    mv = vbuf.as_memoryview()
    assert len(mv) == 5
    mv = vbuf.as_memoryview(allow_zero_copy=True)
    assert len(mv) == 5

  def test_subbuffer_detach(self):
    t = Tensor.arange(0, 10, dtype=dtypes.uint8).clone().realize()
    vbuf = t.uop[4:8][1:3].buffer.ensure_allocated()
    dbuf = t.uop[4:8].detach()[1:3].buffer.ensure_allocated()
    assert dbuf.as_memoryview().tolist() == vbuf.as_memoryview().tolist() == [5, 6]

  def test_subbuffer_bitcast(self):
    t = Tensor.arange(0, 10, dtype=dtypes.uint8).clone().realize()
    self.assertIs(t.uop.bitcast(dtypes.int8).buffer, t.uop.buffer)

  @needs_devices(2)
  @unittest.skipIf(Device.DEFAULT not in {"CUDA", "NV", "AMD"} or DEV.interface.startswith("MOCK"), "only NV, AMD, CUDA")
  def test_subbuffer_transfer(self):
    t = Tensor.arange(0, 10, dtype=dtypes.uint8).clone().realize()
    vt = t[2:5].contiguous().realize()
    out = vt.to(f"{Device.DEFAULT}:1").realize().tolist()
    assert out == [2, 3, 4]

  def test_subbuffer_deallocate(self):
    with Context(LRU=0):
      vbuf = self.buf.view(2, offset=3).ensure_allocated()
      self.buf.deallocate()
      vbuf.deallocate()

      # Allocate a fake one on the same place
      _ = Buffer(Device.DEFAULT, 10).ensure_allocated()

      self.buf.ensure_allocated()
      self.buf.copy_from(Buffer("PYTHON", 10, initial_value=bytes(range(10, 20))))

      vbuf.ensure_allocated()

      tst = vbuf.as_memoryview().tolist()
      assert tst == [13, 14]

  def test_subbuffer_is_allocated(self):
    buf = self.buf_unalloc
    sub_buf = buf.view(3, offset=4)
    self.assertFalse(buf.is_allocated())
    self.assertFalse(sub_buf.is_allocated())

    # base buffer alloc
    buf.allocate()
    self.assertTrue(buf.is_allocated())
    self.assertFalse(sub_buf.is_allocated())
    sub_buf.ensure_allocated()
    self.assertTrue(sub_buf.is_allocated())
    sub_buf.deallocate()
    self.assertTrue(buf.is_allocated())
    self.assertFalse(sub_buf.is_allocated())

    # base buffer dealloc
    buf.deallocate()
    self.assertFalse(buf.is_allocated())
    self.assertFalse(sub_buf.is_allocated())

    # sub buffer alloc allocates the base
    sub_buf.ensure_allocated()
    self.assertTrue(buf.is_allocated())
    self.assertTrue(sub_buf.is_allocated())

  def test_subbuffer_copy_in_out(self):
    sub_buf = self.buf.view(3, offset=3).ensure_allocated() # [3:6]
    data_out_sub = bytearray([0]*3)
    data_out_sub[:] = sub_buf.as_memoryview()
    assert data_out_sub == bytearray(range(3, 6))
    sub_buf.copy_from(Buffer("PYTHON", 3, initial_value=bytes(range(3))))
    assert sub_buf.as_memoryview().tolist() == list(range(3))
    assert self.buf.as_memoryview().tolist()[3:6] == list(range(3))
    data_out_sub[:] = sub_buf.as_memoryview()
    assert data_out_sub == bytearray(range(3))
    data_out_base = bytearray([0]*10)
    data_out_base[:] = self.buf.as_memoryview()
    assert data_out_base[0:3] == bytearray(range(0, 3))
    assert data_out_base[3:6] == data_out_sub
    assert data_out_base[6:10] == bytearray(range(6, 10))

  def test_subbuffer_copy_in_out_view_of_view(self):
    view1 = self.buf.view(7, offset=2).ensure_allocated() # [2:9]
    view2 = view1.view(3, offset=2).ensure_allocated()   # [4:7]
    self.assertTrue(view1.is_allocated())
    self.assertTrue(view2.is_allocated())

    data_in = bytearray([7, 8, 9])
    view2.copy_from(Buffer("PYTHON", 3, initial_value=bytes(data_in)))
    data_out_v2 = bytearray([0]*3)
    data_out_v2[:] = view2.as_memoryview()
    assert data_in == data_out_v2

    expected_base_data = memoryview(bytearray(range(10)))
    expected_base_data[4:7] = data_in

    data_out_base = bytearray([0]*10)
    data_out_base[:] = self.buf.as_memoryview()
    assert expected_base_data == data_out_base

  def test_subbuffer_double_dealloc(self):
    sub_buf = self.buf.view(3, offset=4).ensure_allocated()
    self.buf.deallocate()
    with self.assertRaises(AssertionError):
      self.buf.deallocate()
    sub_buf.deallocate()
    with self.assertRaises(AssertionError):
      sub_buf.deallocate()

  def test_subbuffer_uaf(self):
    sub_buf = self.buf.view(4, offset=3).ensure_allocated()
    assert self.buf.as_memoryview().tolist() == list(range(10))
    sub_buf.deallocate()
    with self.assertRaises(AssertionError):
      sub_buf.as_memoryview().tolist()
    assert self.buf.as_memoryview().tolist() == list(range(10))

    sub_buf = self.buf.view(4, offset=3).ensure_allocated()
    assert sub_buf.as_memoryview().tolist(), list(range(3, 7))
    self.buf.deallocate()
    with self.assertRaises(AssertionError):
      sub_buf.as_memoryview().tolist()

if __name__ == "__main__": unittest.main()
