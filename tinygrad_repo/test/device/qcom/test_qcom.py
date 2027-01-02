import ctypes, platform, unittest
from unittest.mock import patch
from tinygrad import Device
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program
from tinygrad.renderer.cstyle import ClangRenderer

# although part of the QCOM runtime, this tests flushing the CPU's dcache
@unittest.skipUnless(isinstance(Device["CPU"].renderer, ClangRenderer) and platform.machine().lower() in {"arm64", "aarch64"},
                     "dcache_flush's inline asm needs ClangRenderer, and runs on arm64")
class TestQCOM(unittest.TestCase):
  def test_dcache_flush(self):
    from tinygrad.runtime.ops_qcom import dcache_flush
    buf = (ctypes.c_uint8 * 64)()
    dcache_flush()(ctypes.addressof(buf), 0)

  def test_dcache_flush_offset_fits(self):
    from tinygrad.runtime.ops_qcom import dcache_flush
    with patch("tinygrad.codegen.to_program", wraps=to_program) as spy: dcache_flush.__wrapped__()
    for u in to_program(*spy.call_args.args).toposort():  # n lines of 64 bytes can be past 2 GiB
      if u.op is Ops.INDEX: self.assertLessEqual(u.src[1].vmax, u.src[1].dtype.max)

if __name__ == '__main__':
  unittest.main()
