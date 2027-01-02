import os

import fastcapnp as capnp
from openpilot.cereal import CEREAL_PATH, opendbc_import_path
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase

SCHEMAS = [os.path.join(d, f) for d in (CEREAL_PATH, opendbc_import_path) for f in sorted(os.listdir(d)) if f.endswith(".capnp")]


class TestSchemas(OpenpilotTestCase):
  @parameterized.expand(SCHEMAS)
  def test_schema(self, path):
    # structs are normally compiled when they're first used, so an error in one wouldn't show until then
    capnp.load(path, imports=[opendbc_import_path], check=True)
