import os
import signal
import subprocess
import sys
import time
import unittest
from multiprocessing import Process, Queue

from openpilot.system.manager.process import ManagerProcess


def group_leader(q: Queue) -> None:
  os.setpgrp()
  # child stays in our process group and ignores SIGINT, like a stuck git
  child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"])
  time.sleep(0.5)
  q.put(child.pid)
  try:
    time.sleep(60)
  except KeyboardInterrupt:
    pass


def short_lived_group_leader(q: Queue) -> None:
  os.setpgrp()
  # child stays in our process group, ignores SIGINT, and exits on its own within stop()'s group wait window
  child = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(4)"])
  time.sleep(0.5)
  q.put(child.pid)
  try:
    time.sleep(60)
  except KeyboardInterrupt:
    pass


def pid_running(pid: int) -> bool:
  try:
    with open(f"/proc/{pid}/stat") as f:
      return f.read().rsplit(")", 1)[1].split()[0] != "Z"
  except FileNotFoundError:
    return False


class GroupLeaderProcess(ManagerProcess):
  name = "group_leader"

  target = staticmethod(group_leader)

  def __init__(self):
    self.q: Queue = Queue()

  def start(self) -> None:
    self.proc = Process(name=self.name, target=self.target, args=(self.q,))
    self.proc.start()


class ShortLivedGroupLeaderProcess(GroupLeaderProcess):
  target = staticmethod(short_lived_group_leader)


class TestManagerProcess(unittest.TestCase):
  def test_stop_kills_process_group(self):
    p = GroupLeaderProcess()
    p.start()
    child_pid = p.q.get(timeout=10)
    try:
      p.stop()
      t = time.monotonic()
      while pid_running(child_pid) and time.monotonic() - t < 2:
        time.sleep(0.01)
      assert not pid_running(child_pid), "child in the stopped process group is still running"
    finally:
      if pid_running(child_pid):
        os.kill(child_pid, signal.SIGKILL)

  def test_stop_group_exits_during_wait(self):
    # the group dies while stop() waits on it, so the SIGKILL must not hit an empty group (ESRCH)
    p = ShortLivedGroupLeaderProcess()
    p.start()
    child_pid = p.q.get(timeout=10)
    try:
      p.stop()
      t = time.monotonic()
      while pid_running(child_pid) and time.monotonic() - t < 2:
        time.sleep(0.01)
      assert not pid_running(child_pid), "child in the stopped process group is still running"
    finally:
      if pid_running(child_pid):
        os.kill(child_pid, signal.SIGKILL)


  def test_nonblocking_stop_polls_share_group_deadline(self):
    # ensure_running() polls stop(block=False) after the leader exits; the group must still be
    # force-killed within the 5s budget, not left alive by polls that never reach the deadline
    p = GroupLeaderProcess()
    p.start()
    child_pid = p.q.get(timeout=10)
    try:
      t = time.monotonic()
      while pid_running(child_pid) and time.monotonic() - t < 10:
        p.stop(block=False)
        time.sleep(0.05)
      assert not pid_running(child_pid), "non-blocking stop polls never cleared the process group"
      assert time.monotonic() - t < 8, "group should clear within the shared 5s budget"
    finally:
      if pid_running(child_pid):
        os.kill(child_pid, signal.SIGKILL)

if __name__ == "__main__":
  unittest.main()
