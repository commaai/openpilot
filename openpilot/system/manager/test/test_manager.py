#!/usr/bin/env python3

import os
import signal
import unittest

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

  def test_dmonitoringd_restarts_onroad(self, mocker):
    dmonitoringd = managed_processes["dmonitoringd"]
    mocker.patch.object(dmonitoringd, "launcher", lambda *_: signal.pause())
    mocker.patch.object(manager, "ensure_running", lambda *_, **__: dmonitoringd.start())
    mocker.patch.object(manager, "messaging").SubMaster.return_value["deviceState"].started = True
    Params().put_bool("DoShutdown", True, block=True)  # stop after one loop

    dmonitoringd.start()
    preview_proc = dmonitoringd.proc
    manager.manager_thread()
    assert dmonitoringd.proc not in (None, preview_proc)


if __name__ == "__main__":
  unittest.main()
