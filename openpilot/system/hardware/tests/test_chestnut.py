from unittest.mock import patch

from openpilot.system.hardware.chestnut import flash, standby


def test_power_down_pcie():
  with patch.object(flash, "find_chestnut", return_value=("/sys/test", flash.VID_PIDS[0], flash.CHESTNUT_USB_PRODUCT)), \
       patch.object(flash, "open_device", return_value=42), \
       patch.object(flash.fcntl, "ioctl") as ioctl, \
       patch.object(flash.os, "close") as close:
    assert flash.power_down_pcie()
    ioctl.assert_called_once()
    fd, request, ctrl = ioctl.call_args.args
    assert (fd, request) == (42, flash.USBDEVFS_CONTROL)
    assert (ctrl.request_type, ctrl.request, ctrl.value) == (0x40, 0xF3, 0)
    close.assert_called_once_with(42)


def test_power_down_pcie_closes_on_failure():
  with patch.object(flash, "find_chestnut", return_value=("/sys/test", flash.VID_PIDS[0], flash.CHESTNUT_USB_PRODUCT)), \
       patch.object(flash, "open_device", return_value=42), \
       patch.object(flash.fcntl, "ioctl", side_effect=OSError), \
       patch.object(flash.os, "close") as close:
    assert not flash.power_down_pcie()
    close.assert_called_once_with(42)


def test_power_down_pcie_skips_missing_and_incompatible_devices():
  for device in ((None, None, None),
                 ("/sys/test", flash.ROM_VID_PIDS[0], flash.CHESTNUT_USB_PRODUCT),
                 ("/sys/test", flash.VID_PIDS[0], flash.ROM_PRODUCT)):
    with patch.object(flash, "find_chestnut", return_value=device), patch.object(flash, "open_device") as open_device:
      assert not flash.power_down_pcie()
      open_device.assert_not_called()


def test_standby_requires_previous_onroad_and_waits_for_model_exit():
  gpu = standby.ChestnutStandby()
  with patch.object(standby, "power_down_pcie", return_value=True) as power_down, patch.object(standby.cloudlog, "event"):
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    gpu.update(started=True, present=True, ignition_off=False, model_running=True)
    gpu.update(started=False, present=True, ignition_off=True, model_running=True)
    gpu.update(started=False, present=True, ignition_off=False, model_running=False)
    gpu.update(started=False, present=False, ignition_off=True, model_running=False)
    power_down.assert_not_called()

    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    power_down.assert_called_once()


def test_standby_rate_limits_retry_and_rearms_next_drive():
  gpu = standby.ChestnutStandby()
  with patch.object(standby, "power_down_pcie", side_effect=[False, True, True]) as power_down, \
       patch.object(standby.time, "monotonic", side_effect=[0, 1, 5, 6]), patch.object(standby.cloudlog, "event"):
    gpu.update(started=True, present=True, ignition_off=False, model_running=True)
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    power_down.assert_called_once()
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    assert power_down.call_count == 2
    gpu.update(started=True, present=True, ignition_off=False, model_running=True)
    gpu.update(started=False, present=True, ignition_off=True, model_running=False)
    assert power_down.call_count == 3
