import os
import signal
import unittest
from unittest.mock import patch

from openpilot.system.manager import manager


class TestManagerSignals(unittest.TestCase):
  def check_shutdown_signal(self, sig):
    with (patch.dict(os.environ),
          patch.object(manager, "manager_init"),
          patch.object(manager, "manager_cleanup") as cleanup,
          patch.object(manager, "manager_thread") as thread,
          patch.object(manager, "Params") as params,
          patch.object(manager, "HARDWARE"),
          patch.object(manager.signal, "signal") as register):
      os.environ.pop("PREPAREONLY", None)
      params.return_value.get_bool.return_value = False

      def interrupt():
        handlers = dict(call.args for call in register.call_args_list)
        if sig in handlers:
          handlers[sig](sig, None)

      thread.side_effect = interrupt
      with self.assertRaises(SystemExit) as exc:
        manager.main()
      self.assertEqual(exc.exception.code, 1)
      cleanup.assert_called_once_with()

  def test_sighup_runs_cleanup(self):
    self.check_shutdown_signal(signal.SIGHUP)

  def test_sigterm_runs_cleanup(self):
    self.check_shutdown_signal(signal.SIGTERM)
