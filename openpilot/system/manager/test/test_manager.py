#!/usr/bin/env python3

import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from openpilot.common.test import OpenpilotTestCase
from openpilot.common.params import Params
import openpilot.system.manager.manager as manager
from openpilot.system.manager.process import NativeProcess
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

  def test_manager_cleanup_on_signals(self):
    script = """
import pathlib, signal, sys, time
import openpilot.system.manager.manager as m

signal.signal(signal.SIGHUP, signal.SIG_DFL)
marker = pathlib.Path(sys.argv[1])
m.manager_init = lambda: None

def fake_thread():
  print("READY", flush=True)
  time.sleep(30)

def fake_cleanup():
  marker.write_text("cleaned")

m.manager_thread = fake_thread
m.manager_cleanup = fake_cleanup
m.main()
"""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
      with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as tmpdir:
        marker = os.path.join(tmpdir, "cleaned")
        with subprocess.Popen(
          [sys.executable, "-c", script, marker],
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          text=True,
        ) as proc:
          try:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "READY"
            proc.send_signal(sig)
            proc.wait(timeout=5)
          finally:
            if proc.poll() is None:
              proc.kill()
              proc.wait()
        assert os.path.exists(marker), f"manager_cleanup did not run on {sig.name} (returncode={proc.returncode})"

  def test_unblock_stdout_forwards_signals(self):
    script = """
import pathlib, signal, sys, time
from openpilot.system.manager.helpers import unblock_stdout

signal.signal(signal.SIGHUP, signal.SIG_DFL)
ready = pathlib.Path(sys.argv[1])
marker = pathlib.Path(sys.argv[2])
unblock_stdout()

def handler(signum, frame):
  time.sleep(0.1)
  marker.write_text(str(signum))
  sys.exit(0)

for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
  signal.signal(s, handler)

ready.write_text("ready")
time.sleep(30)
"""
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
      with self.subTest(sig=sig.name), tempfile.TemporaryDirectory() as tmpdir:
        ready = os.path.join(tmpdir, "ready")
        marker = os.path.join(tmpdir, "forwarded")
        with subprocess.Popen(
          [sys.executable, "-c", script, ready, marker],
          stdout=subprocess.DEVNULL,
          stderr=subprocess.PIPE,
          text=True,
        ) as proc:
          try:
            deadline = time.monotonic() + 5
            while not os.path.exists(ready) and time.monotonic() < deadline:
              time.sleep(0.01)
            assert os.path.exists(ready), f"child failed to start: {proc.stderr.read() if proc.stderr else ''}"
            proc.send_signal(sig)
            proc.wait(timeout=5)
          finally:
            if proc.poll() is None:
              proc.kill()
              proc.wait()
        assert proc.returncode == 0, f"wrapper died with {proc.returncode} on {sig.name}"
        assert os.path.exists(marker), f"wrapper exited before child handled {sig.name}"
        assert pathlib.Path(marker).read_text() == str(int(sig))

  def _spawn_process_with_grandchild(self, tmpdir: str, grandchild_ignore_sigint: bool = False) -> tuple[NativeProcess, int]:
    pid_file = os.path.join(tmpdir, "grandchild.pid")
    ignore_line = "signal.signal(signal.SIGINT, signal.SIG_IGN)\n" if grandchild_ignore_sigint else ""
    grandchild_code = f"""
import os, pathlib, signal, time
{ignore_line}pathlib.Path({pid_file!r}).write_text(str(os.getpid()))
time.sleep(30)
"""
    leader_code = f"""
import subprocess, sys, time
subprocess.Popen([sys.executable, "-c", {grandchild_code!r}])
try:
  time.sleep(30)
except KeyboardInterrupt:
  sys.exit(0)
"""
    proc = NativeProcess("test_pg", tmpdir, [sys.executable, "-c", leader_code], lambda *args: True)
    proc.start()
    deadline = time.monotonic() + 5
    while not os.path.exists(pid_file) and time.monotonic() < deadline:
      time.sleep(0.01)
    assert os.path.exists(pid_file), "grandchild pid file was not created"
    return proc, int(pathlib.Path(pid_file).read_text())

  @staticmethod
  def _pid_alive(pid: int) -> bool:
    try:
      os.kill(pid, 0)
    except ProcessLookupError:
      return False
    stat_path = f"/proc/{pid}/stat"
    if os.path.exists(stat_path):
      try:
        state = pathlib.Path(stat_path).read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
      except (FileNotFoundError, IndexError):
        return False
    return True

  @staticmethod
  def _cleanup_pid(pid: int) -> None:
    try:
      os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
      pass

  def test_process_stop_kills_children(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      proc, grandchild_pid = self._spawn_process_with_grandchild(tmpdir)
      try:
        assert proc.proc is not None and proc.proc.pid is not None
        assert os.getpgid(proc.proc.pid) == proc.proc.pid
        assert os.getpgid(proc.proc.pid) != os.getpgrp()
        proc.stop()
        assert not self._pid_alive(grandchild_pid), f"grandchild {grandchild_pid} survived stop()"
      finally:
        proc.stop()
        self._cleanup_pid(grandchild_pid)

  def test_process_stop_sigkills_child_ignoring_sigint(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      proc, grandchild_pid = self._spawn_process_with_grandchild(tmpdir, grandchild_ignore_sigint=True)
      try:
        proc.stop()
        assert not self._pid_alive(grandchild_pid), f"grandchild {grandchild_pid} ignoring SIGINT survived stop()"
      finally:
        proc.stop()
        self._cleanup_pid(grandchild_pid)

  def test_process_stop_kills_children_after_leader_sigkill(self):
    with tempfile.TemporaryDirectory() as tmpdir:
      proc, grandchild_pid = self._spawn_process_with_grandchild(tmpdir)
      try:
        assert proc.proc is not None and proc.proc.pid is not None
        os.kill(proc.proc.pid, signal.SIGKILL)
        proc.proc.join(timeout=5)
        assert proc.proc.exitcode == -signal.SIGKILL
        assert self._pid_alive(grandchild_pid)
        proc.stop()
        assert not self._pid_alive(grandchild_pid), f"grandchild {grandchild_pid} survived stop() after leader SIGKILL"
      finally:
        proc.stop()
        self._cleanup_pid(grandchild_pid)


if __name__ == "__main__":
  unittest.main()
