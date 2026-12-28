import subprocess
import sys

from openpilot.common.test import OpenpilotTestCase

# Every process imports these, so each module costs start-up time (a few ms on a comma device for one like subprocess).
# Add to this only after measuring. Import what's rarely needed inside of functions instead.
ALLOWED = {
  "openpilot", "openpilot.cereal", "openpilot.cereal.messaging", "openpilot.cereal.services",
  "openpilot.common", "openpilot.common.moving_average",
  "opendbc", "msgq", "msgq._ipc",
  "fastcapnp", "fastcapnp._core", "fastcapnp.lib", "fastcapnp.lib.capnp",
}

# What the standard library imports itself depends on the Python version, so these are loaded before counting.
IMPORT = """
import atexit, binascii, contextlib, enum, os, sys, time, typing
before = set(sys.modules)
import openpilot.cereal.messaging
print(*set(sys.modules) - before)
"""


class TestImports(OpenpilotTestCase):
  def test_messaging_imports_little(self):
    out = subprocess.run([sys.executable, "-c", IMPORT], check=True, capture_output=True, text=True).stdout
    assert not set(out.split()) - ALLOWED, "messaging imports more modules than before, see ALLOWED"
