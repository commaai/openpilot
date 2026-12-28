from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from openpilot.selfdrive.modeld import helpers


class TestChestnutCompiled(TestCase):
  def test_complete_artifact_set(self):
    pointer = b'version https://git-lfs.github.com/spec/v1\noid sha256:' + b'0'*64 + b'\nsize 2048\n'
    with TemporaryDirectory() as tmp, patch.object(helpers, 'MODELS_DIR', Path(tmp)):
      paths = [helpers.model_path(name, chestnut=True) for name in ('driving', 'driving_warp_1344x760', 'driving_warp_1928x1208')]
      for path in paths:
        path.write_bytes(b'x'*2048)
      self.assertTrue(helpers.chestnut_compiled())
      for path in paths:
        with self.subTest(name=path.name):
          path.unlink()
          self.assertFalse(helpers.chestnut_compiled())
          path.mkdir()
          self.assertFalse(helpers.chestnut_compiled())
          path.rmdir()
          path.write_bytes(pointer)
          self.assertFalse(helpers.chestnut_compiled())
        path.write_bytes(b'x'*2048)
