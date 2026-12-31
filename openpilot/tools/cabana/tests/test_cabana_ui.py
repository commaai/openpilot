import subprocess
import tempfile
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase

CABANA_DIR = Path(__file__).parent.parent


class TestCabanaUi(OpenpilotTestCase):
  def test_help(self):
    result = subprocess.run(["./cabana", "-h"], cwd=CABANA_DIR, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stderr

  def plots(self, *args, success=True):
    result = subprocess.run([CABANA_DIR / "cabana", "--plots", *args], capture_output=True, text=True, timeout=30)
    assert (result.returncode == 0) == success, result.stderr
    return result

  def test_log_layouts(self):
    for path in sorted((CABANA_DIR.parent / "jotpluggler/layouts").glob("*.json")):
      with self.subTest(layout=path.stem):
        result = self.plots("--layout", path.stem, "--check-layout")
        assert "curves" in result.stdout
    tuning = self.plots("--can", "--layout=layouts/tuning.xml", "--check-layout")
    assert "14 plots, 30 curves" in tuning.stdout
    assert "0/8 derived" in tuning.stdout

  def test_invalid_plot_options(self):
    for args in [("--layout", "unknown-layout", "--check-layout"), ("--stream", "--demo"),
                 ("--check-layout",), ("--buffer-seconds", "nan"), ("--time", "-1"),
                 ("--dbc", "missing-dbc", "--check-layout", "--layout", "gps")]:
      with self.subTest(args=args):
        result = self.plots(*args, success=False)
        assert result.returncode in (1, 2)
        assert result.stderr

  def test_external_layout(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "external.json"
      layouts = CABANA_DIR.parent / "jotpluggler/layouts"
      path.write_bytes((layouts / "gps.json").read_bytes())
      self.plots("--layout", path, "--check-layout")
      path.write_bytes((layouts / "tuning.json").read_bytes())
      result = self.plots("--layout", path, "--check-layout", success=False)
      assert "cannot run Python" in result.stderr
