import unittest
from pathlib import Path

from openpilot.selfdrive.selfdrived.controls_mismatch import RX_CHECKS_INVALID_GRACE_S, controls_mismatch


class TestControlsMismatch(unittest.TestCase):
  def test_rx_checks_are_invalid_for_the_first_second(self):
    # panda's safety tick is 1 Hz, so this is true right after the safety mode is set
    self.assertFalse(controls_mismatch(False, True, 0, 0.))
    self.assertFalse(controls_mismatch(False, True, 0, 1.))

  def test_rx_checks_alert_after_the_grace(self):
    self.assertFalse(controls_mismatch(False, True, 0, RX_CHECKS_INVALID_GRACE_S))
    self.assertTrue(controls_mismatch(False, True, 0, RX_CHECKS_INVALID_GRACE_S + 0.01))

  def test_safety_model_mismatch_keeps_its_ten_second_grace(self):
    self.assertFalse(controls_mismatch(True, False, 0, 1.))
    self.assertFalse(controls_mismatch(True, False, 0, 10.))
    self.assertTrue(controls_mismatch(True, False, 0, 10.01))

  def test_actuator_mismatch_counter_still_alerts_immediately(self):
    self.assertFalse(controls_mismatch(False, False, 199, 0.))
    self.assertTrue(controls_mismatch(False, False, 200, 0.))

  def test_valid_rx_does_not_alert(self):
    self.assertFalse(controls_mismatch(False, False, 0, 30.))


class TestSelfdrivedUsesTheGrace(unittest.TestCase):
  def test_rx_checks_go_through_the_grace(self):
    selfdrived = (Path(__file__).resolve().parents[2] / "selfdrive/selfdrived/selfdrived.py").read_text()
    call = "controls_mismatch(safety_mismatch, pandaState.safetyRxChecksInvalid, self.mismatch_counter"
    self.assertTrue(call in selfdrived)
    self.assertTrue("or pandaState.safetyRxChecksInvalid" not in selfdrived)
