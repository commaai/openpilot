import time

from openpilot.common.swaglog import cloudlog
from openpilot.system.hardware.chestnut.flash import power_down_pcie


class ChestnutStandby:
  RETRY_INTERVAL = 5.

  def __init__(self):
    self.pending = False
    self.last_attempt = float('-inf')

  def update(self, *, started: bool, present: bool, ignition_off: bool, model_running: bool) -> None:
    if started:
      self.pending |= present
      self.last_attempt = float('-inf')
      return

    # Wait for normal modeld shutdown. Never interfere with ignition-on restarts.
    if not (self.pending and present and ignition_off and not model_running):
      return

    now = time.monotonic()
    if now - self.last_attempt < self.RETRY_INTERVAL:
      return

    self.last_attempt = now
    success = power_down_pcie()
    self.pending = not success
    cloudlog.event("chestnut PCIe power down", success=success)
