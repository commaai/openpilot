import contextlib
import unittest
from typing import Any
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.mici.layouts import onboarding
from openpilot.selfdrive.ui.mici.layouts.onboarding import can_skip_dm_setup


class FakeStep:
  def __init__(self, continue_callback):
    self.continue_callback = continue_callback
    self.enabled = True
    self.is_dismissing = False

  def set_enabled(self, *_):
    pass


class TestSkipDmSetup(OpenpilotTestCase):
  def test_can_skip(self):
    assert can_skip_dm_setup(is_pc=True, dm_received=False)
    assert not can_skip_dm_setup(is_pc=True, dm_received=True)  # replay with --dcam
    assert not can_skip_dm_setup(is_pc=False, dm_received=False)  # real device must do the setup
    assert not can_skip_dm_setup(is_pc=False, dm_received=True)

  def _walk(self, is_pc, dm_received):
    """Click through every step of the guide, returns (steps shown, guide completed)"""
    shown, done = [], []
    step_names = ("AttentionNotice", "Engage", "MaxSpeed", "LaneChange", "PreDMTutorial", "DMTutorial", "RecordFront")
    patches: list[Any] = [mock.patch.object(onboarding, f"TrainingGuide{n}", FakeStep) for n in step_names]
    patches += [
      mock.patch.object(onboarding, "PC", is_pc),
      mock.patch.object(onboarding.ui_state, "received_since_started", return_value=dm_received),
      mock.patch.object(onboarding.gui_app, "push_widget", side_effect=shown.append),
      mock.patch.object(onboarding.NavWidget, "__init__", lambda self: None),
      mock.patch.object(onboarding.TrainingGuide, "_child", lambda self, w: None),
      mock.patch.object(onboarding.TrainingGuide, "enabled", True, create=True),
      mock.patch.object(onboarding.TrainingGuide, "is_dismissing", False, create=True),
    ]
    with contextlib_stack(patches):
      guide = onboarding.TrainingGuide(completed_callback=lambda: done.append(True))
      step: Any = guide.first_step
      while True:
        before = len(shown)
        step.continue_callback()
        if len(shown) == before:
          break
        step = shown[-1]
    return len(guide._steps), len(shown), bool(done)

  def test_pc_without_dcam_skips_dm(self):
    total, shown, done = self._walk(is_pc=True, dm_received=False)
    assert total == 7
    assert shown == 3  # steps 2-4, then straight to completion
    assert done

  def test_pc_with_dcam_keeps_dm(self):
    total, shown, done = self._walk(is_pc=True, dm_received=True)
    assert shown == total - 1
    assert done

  def test_device_keeps_dm(self):
    total, shown, done = self._walk(is_pc=False, dm_received=False)
    assert shown == total - 1
    assert done


def contextlib_stack(patches):
  stack = contextlib.ExitStack()
  for p in patches:
    stack.enter_context(p)
  return stack


if __name__ == "__main__":
  unittest.main()
