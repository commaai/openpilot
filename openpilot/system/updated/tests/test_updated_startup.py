import os
import subprocess
import sys
import textwrap
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase


REPO_ROOT = Path(__file__).resolve().parents[4]


class TestUpdatedStartup(OpenpilotTestCase):
  @staticmethod
  def _run_child(code: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env, timeout=10)

  def test_sighup_during_startup_does_not_kill_process(self):
    # settings sends SIGHUP to updated while it may still be starting up
    proc = self._run_child("""
      import os
      import signal
      import openpilot.system.updated.updated as updated

      class StopStartup(Exception):
        pass

      def interrupting_params(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGHUP)
        raise StopStartup

      updated.Params = interrupting_params
      updated.cloudlog.info = lambda *args, **kwargs: None
      try:
        updated.main()
      except StopStartup:
        print("survived", flush=True)
    """)
    assert proc.returncode == 0, f"updated died during startup: returncode={proc.returncode}, stderr={proc.stderr}"
    assert "survived" in proc.stdout

  def test_early_sighup_fetches_without_first_run_delay(self):
    # a request delivered during startup should not wait behind the first-run sleep
    proc = self._run_child("""
      import datetime
      import os
      import signal
      import tempfile
      from pathlib import Path
      import openpilot.system.updated.updated as updated

      class StopLoop(Exception):
        pass

      events = []

      class FakeParams:
        request_sent = False

        def __init__(self):
          if not FakeParams.request_sent:
            FakeParams.request_sent = True
            os.kill(os.getpid(), signal.SIGHUP)

        def get_bool(self, key, *args, **kwargs):
          return key == "NetworkMetered"

        def get(self, key, *args, **kwargs):
          if key in ("InstallDate", "UpdaterLastFetchTime"):
            return datetime.datetime.now(datetime.UTC).replace(tzinfo=None)
          return None

        def put(self, *args, **kwargs):
          pass

        def put_bool(self, *args, **kwargs):
          pass

      class FakeUpdater:
        def __init__(self):
          self.fetched = False
          updaters.append(self)

        def set_params(self, *args, **kwargs):
          pass

        def check_for_update(self):
          events.append("check")

        def fetch_update(self):
          self.fetched = True
          events.append("fetch")

      class StopAfterSleep(updated.WaitTimeHelper):
        def sleep(self, t):
          events.append(f"sleep:{int(t)}")
          raise StopLoop

      updaters = []
      tmp = tempfile.TemporaryDirectory()
      updated.LOCK_FILE = os.path.join(tmp.name, "lock")
      updated.STAGING_ROOT = tmp.name
      updated.OVERLAY_INIT = Path(tmp.name) / ".overlay_init"
      updated.Params = FakeParams
      updated.Updater = FakeUpdater
      updated.WaitTimeHelper = StopAfterSleep
      updated.init_overlay = lambda: None
      updated.system_time_valid = lambda: True
      updated.set_consistent_flag = lambda *args: None
      updated.write_time_to_param = lambda *args: None
      updated.cloudlog.info = lambda *args, **kwargs: None
      updated.cloudlog.event = lambda *args, **kwargs: None
      updated.cloudlog.exception = lambda *args, **kwargs: None

      try:
        updated.main()
      except StopLoop:
        pass
      print("fetched" if updaters and updaters[0].fetched else "not_fetched", events, flush=True)
      tmp.cleanup()
    """)
    assert proc.returncode == 0, f"updated startup check failed: returncode={proc.returncode}, stderr={proc.stderr}"
    assert proc.stdout.startswith("fetched "), f"early SIGHUP request was deferred or dropped: {proc.stdout!r}"
