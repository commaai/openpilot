import os
import subprocess
import sys
import unittest

SCRIPT = """
import ctypes, os
from openpilot.common.proctitle import getproctitle, setproctitle

getenv = ctypes.CDLL(None).getenv
getenv.restype = ctypes.c_char_p

assert "-c" in getproctitle()
with open("/proc/self/cmdline", "rb") as f:
  argv_len = len(f.read())

# around the size of argv, spilling into the environment, then shorter again
for title in [*("a" * (argv_len + i) for i in (-2, -1, 0, 1, 500)), "openpilot.system.updated.updated", "short"]:
  setproctitle(title)
  assert getproctitle() == title
  with open("/proc/self/cmdline", "rb") as f:
    assert f.read().rstrip(b"\\0") == title.encode()
  with open("/proc/self/comm", "rb") as f:
    assert f.read().rstrip(b"\\n") == title.encode()[:15]
  for k, v in os.environb.items():
    assert getenv(k) == v, k
"""


@unittest.skipUnless(sys.platform == "linux", "requires /proc")
class TestProctitle(unittest.TestCase):
  def test_setproctitle(self):
    # run in a subprocess since this overwrites the process's memory
    subprocess.run([sys.executable, "-c", SCRIPT], env=os.environ | {"PADDING": "x" * 1000}, check=True)
