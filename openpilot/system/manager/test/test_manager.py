#!/usr/bin/env python3

import os
import signal
import subprocess
import sys
import unittest
from unittest import mock

from openpilot.common.basedir import BASEDIR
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

  def test_main_returns_nonzero_on_crash(self):
    with mock.patch.dict(os.environ):
      os.environ.pop("PREPAREONLY", None)
      with mock.patch.object(manager, "manager_init"), \
           mock.patch.object(manager, "manager_thread", side_effect=RuntimeError("crash")), \
           mock.patch.object(manager, "manager_cleanup"), \
           mock.patch.object(manager, "traceback"), \
           mock.patch.object(manager.signal, "signal"):
        assert manager.main() == 1

  def test_main_returns_zero_on_requested_shutdown(self):
    for param, method in (("DoUninstall", "uninstall"), ("DoReboot", "reboot"), ("DoShutdown", "shutdown")):
      with self.subTest(param=param), mock.patch.dict(os.environ):
        os.environ.pop("PREPAREONLY", None)
        params = Params()
        params.clear_all()
        params.put_bool(param, True, block=True)
        hw = mock.MagicMock()
        with mock.patch.object(manager, "manager_init"), \
             mock.patch.object(manager, "manager_thread"), \
             mock.patch.object(manager, "manager_cleanup"), \
             mock.patch.object(manager, "HARDWARE", hw), \
             mock.patch.object(manager.signal, "signal"):
          assert manager.main() == 0
        getattr(hw, method).assert_called_once()

  def test_unblock_stdout_propagates_signal_exit(self):
    code = "\n".join([
      "import os, signal",
      "from openpilot.system.manager.helpers import unblock_stdout",
      "unblock_stdout()",
      "os.kill(os.getpid(), signal.SIGTERM)",
    ])
    p = subprocess.run([sys.executable, "-c", code], cwd=BASEDIR)
    assert p.returncode == 128 + signal.SIGTERM


if __name__ == "__main__":
  unittest.main()
