from unittest.mock import mock_open, patch

from openpilot.common.hardware.base import ThermalZone


def _zone() -> ThermalZone:
  z = ThermalZone("test")
  z.zone_number = 0  # skip sysfs discovery
  return z


class TestThermalZone:
  def test_read(self):
    with patch("builtins.open", mock_open(read_data="42500\n")):
      assert _zone().read() == 42.5

  def test_missing_zone(self):
    with patch("builtins.open", side_effect=FileNotFoundError):
      assert _zone().read() == 0

  def test_transient_failure_keeps_last_reading(self):
    z = _zone()
    with patch("builtins.open", mock_open(read_data="42500")):
      assert z.read() == 42.5

    # e.g. SPMI transaction failure surfaces as EIO
    with patch("builtins.open", side_effect=OSError(5, "Input/output error")):
      assert z.read() == 42.5

    with patch("builtins.open", mock_open(read_data="")):
      assert z.read() == 42.5

    with patch("builtins.open", mock_open(read_data="43000")):
      assert z.read() == 43.0

  def test_failure_without_prior_reading(self):
    with patch("builtins.open", side_effect=OSError(5, "Input/output error")):
      assert _zone().read() == 0
