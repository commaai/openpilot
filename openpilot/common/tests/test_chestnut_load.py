import unittest
from pathlib import Path

from openpilot.selfdrive.modeld.helpers import chestnut_after_load


class TestChestnutAfterLoad(unittest.TestCase):
  def test_loaded_model_is_active_and_does_not_cycle(self):
    self.assertEqual(chestnut_after_load(True, False), (True, False))
    self.assertEqual(chestnut_after_load(True, True), (True, False))

  def test_first_failure_is_inactive_and_cycles_once(self):
    # ChestnutActive false is what raises bigModelFailed. The first drive used
    # to cycle without setting it, so mtbf counted the miss against the four.
    self.assertEqual(chestnut_after_load(False, False), (False, True))

  def test_retry_failure_is_inactive_and_does_not_cycle_again(self):
    self.assertEqual(chestnut_after_load(False, True), (False, False))


class TestModeldPublishesTheFailure(unittest.TestCase):
  def test_active_is_set_before_the_onroad_cycle(self):
    modeld = (Path(__file__).resolve().parents[2] / "selfdrive/modeld/modeld.py").read_text()
    active_at = modeld.index('params.put_bool("ChestnutActive", active)')
    cycle_at = modeld.index('params.put_bool("OnroadCycleRequested", True)')
    self.assertLess(active_at, cycle_at)
    self.assertIn("chestnut_after_load(", modeld)
