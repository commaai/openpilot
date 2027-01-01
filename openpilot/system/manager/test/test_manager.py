#!/usr/bin/env python3

import os
import unittest
from unittest.mock import Mock, patch

from openpilot.common.test import OpenpilotTestCase
from openpilot.common.params import Params
import openpilot.system.manager.manager as manager
from openpilot.system.manager.process_config import managed_processes, procs
from openpilot.common.hardware import HARDWARE

os.environ['FAKEUPLOAD'] = "1"


class TestManager(OpenpilotTestCase):
  def setup_method(self):
    HARDWARE.set_power_save(False)

    # ensure clean CarParams
    params = Params()
    params.clear_all()

  def teardown_method(self):
    manager.manager_cleanup()

  def test_duplicate_procs(self):
    assert len(procs) == len(managed_processes), "Duplicate process names"

  def test_ui_error(self):
    params, CP = Params(), Mock()
    ui = managed_processes["ui"]
    should_run = managed_processes["ui_error"].should_run
    with patch.object(ui, "proc", None), patch.object(ui, "shutting_down", False):
      assert not should_run(False, params, CP)
      proc = Mock(exitcode=None)
      ui.proc = proc
      assert not should_run(True, params, CP)
      for code in (0, 1, -11):
        proc.exitcode = code
        assert should_run(False, params, CP)
        assert should_run(True, params, CP)
      ui.shutting_down = True
      assert not should_run(True, params, CP)

  def test_set_params_with_default_value(self):
    params = Params()
    params.clear_all()

    os.environ['PREPAREONLY'] = '1'
    manager.main()
    for k in params.all_keys():
      default_value = params.get_default_value(k)
      if default_value is not None:
        assert params.get(k) == default_value
    assert params.get("OpenpilotEnabledToggle")
    assert params.get("RouteCount") == 0


if __name__ == "__main__":
  unittest.main()
