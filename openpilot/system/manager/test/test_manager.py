#!/usr/bin/env python3

import os
import signal
import unittest
from unittest import mock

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

  def test_exit_signals_run_cleanup(self):
    for sig in (signal.SIGTERM, signal.SIGHUP):
      with self.subTest(sig=sig):
        prev_handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP)}

        def send_signal(s: signal.Signals = sig) -> None:
          assert callable(signal.getsignal(s))
          os.kill(os.getpid(), s)

        try:
          with (
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(manager, "manager_init"),
            mock.patch.object(manager, "manager_thread", side_effect=send_signal),
            mock.patch.object(manager, "manager_cleanup") as cleanup,
            mock.patch.object(manager.cloudlog, "exception") as log_exception,
          ):
            os.environ.pop("PREPAREONLY", None)
            with self.assertRaises(SystemExit) as cm:
              manager.main()
        finally:
          for s, h in prev_handlers.items():
            signal.signal(s, h)

        assert cm.exception.code == 1
        cleanup.assert_called_once()
        log_exception.assert_not_called()


if __name__ == "__main__":
  unittest.main()
