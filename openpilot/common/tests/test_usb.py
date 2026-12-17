import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openpilot.common.hardware.usb import (
  CHESTNUT_ROM_USB_IDS,
  CHESTNUT_USB_IDS,
  PRIMARY_USB_CONTROLLER,
  other_usb_device_connected,
)
from openpilot.selfdrive.modeld.helpers import chestnut_connected, use_chestnut_model


def _device(port: Path, name: str, vendor: int, product: int) -> None:
  dev = port / name
  dev.mkdir(parents=True)
  (dev / "idVendor").write_text(f"{vendor:04x}\n")
  (dev / "idProduct").write_text(f"{product:04x}\n")


class TestChestnutExpected(unittest.TestCase):
  def test_enumerated_chestnut(self):
    self.assertTrue(chestnut_connected(True, False, False, False))

  def test_bare_cable_is_a_chestnut_still_enumerating(self):
    # ASM2464 can take up to 10s after the cable is detected.
    self.assertTrue(chestnut_connected(False, True, False, False))

  def test_keyboard_controller_or_drive_is_not_a_chestnut(self):
    self.assertFalse(chestnut_connected(False, True, False, True))

  def test_usb_host_is_not_a_chestnut(self):
    self.assertFalse(chestnut_connected(False, True, True, False))

  def test_nothing_connected(self):
    self.assertFalse(chestnut_connected(False, False, False, False))

  def test_present_chestnut_is_kept(self):
    self.assertTrue(chestnut_connected(True, True, True, True))


class TestUseChestnutModel(unittest.TestCase):
  def _select(self, compiled: bool, present: bool, cable: bool, host: bool, other: bool) -> bool:
    with (
      mock.patch("openpilot.selfdrive.modeld.helpers.chestnut_compiled", return_value=compiled),
      mock.patch("openpilot.selfdrive.modeld.helpers.chestnut_present", return_value=present),
      mock.patch("openpilot.selfdrive.modeld.helpers.cable_connected", return_value=cable),
      mock.patch("openpilot.selfdrive.modeld.helpers.usb_host_connected", return_value=host),
      mock.patch("openpilot.selfdrive.modeld.helpers.other_usb_device_connected", return_value=other),
    ):
      return use_chestnut_model()

  def test_release_build_does_not_wait_on_a_keyboard(self):
    self.assertFalse(self._select(True, False, True, False, True))

  def test_release_build_still_waits_on_a_bare_cable(self):
    self.assertTrue(self._select(True, False, True, False, False))

  def test_dev_checkout_never_selects_the_big_model(self):
    self.assertFalse(self._select(False, True, True, False, False))


class TestOtherUsbDevice(unittest.TestCase):
  def _connected(self, port: Path) -> bool:
    with mock.patch("openpilot.common.hardware.usb.USB_DEVICES_PATH", port):
      return other_usb_device_connected()

  def test_keyboard_on_the_chestnut_port(self):
    with tempfile.TemporaryDirectory() as td:
      port = Path(td) / PRIMARY_USB_CONTROLLER / "devices"
      _device(port, "usb4", 0x1d6b, 0x0003)
      _device(port, "4-1", 0x046d, 0xc52b)
      self.assertTrue(self._connected(port))

  def test_root_hub_is_not_a_device(self):
    with tempfile.TemporaryDirectory() as td:
      port = Path(td) / PRIMARY_USB_CONTROLLER / "devices"
      _device(port, "usb4", 0x1d6b, 0x0003)
      self.assertFalse(self._connected(port))

  def test_chestnut_and_its_bootloader_are_not_other_devices(self):
    with tempfile.TemporaryDirectory() as td:
      port = Path(td) / PRIMARY_USB_CONTROLLER / "devices"
      vendor, product = CHESTNUT_USB_IDS[0]
      _device(port, "4-1", vendor, product)
      self.assertFalse(self._connected(port))
      rom_vendor, rom_product = CHESTNUT_ROM_USB_IDS[0]
      _device(port, "4-2", rom_vendor, rom_product)
      self.assertFalse(self._connected(port))

  def test_keyboard_on_another_controller_is_ignored(self):
    with tempfile.TemporaryDirectory() as td:
      port = Path(td) / "a800000.ssusb" / "devices"
      _device(port, "2-1", 0x046d, 0xc52b)
      self.assertFalse(self._connected(port))

  def test_missing_sysfs(self):
    with tempfile.TemporaryDirectory() as td:
      self.assertFalse(self._connected(Path(td) / "missing"))


class TestCallSites(unittest.TestCase):
  def test_modeld_and_the_ui_share_the_rule(self):
    root = Path(__file__).resolve().parents[2]
    modeld = (root / "selfdrive/modeld/modeld.py").read_text()
    ui = (root / "selfdrive/ui/ui_state.py").read_text()
    self.assertIn("CHESTNUT = use_chestnut_model()", modeld)
    self.assertIn("chestnut_connected(", ui)
