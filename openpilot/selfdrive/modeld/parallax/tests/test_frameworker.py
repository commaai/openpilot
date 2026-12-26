"""The process a net of the car runs in beside modeld (vision/frameworker.py): each answer belongs to its frame, a late answer costs only
its own frame, a dead or hung process is an error, and the process never outlives modeld."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from openpilot.selfdrive.modeld.parallax.vision import frameworker
from openpilot.selfdrive.modeld.parallax.vision.frameworker import FrameWorker, FrameWorkerError

FAKE = 'openpilot.selfdrive.modeld.parallax.tests.fake_encoder:FakeEncoder'
PLANES, ANSWER, CORES = (2, 6, 128, 256), (160, 256), (0, 1)


def worker(path):
  return FrameWorker(path, '', FAKE, PLANES, ANSWER, CORES)


def exited(pid):
  """the process is gone (or a zombie nobody has reaped yet)"""
  try:
    return Path(f'/proc/{pid}/status').read_text().split('State:')[1].split()[0] == 'Z'
  except FileNotFoundError:
    return True


def test_worker_round_trip_and_death():
  """answers carry the frame id they were made from; at most SLOTS frames at a time; a dead process is an error, not a hang"""
  w = worker(Path('0'))
  try:
    if os.cpu_count() > max(CORES):
      assert os.sched_getaffinity(w.pid) == set(CORES)
    for f in (10, 11, 12):
      assert w.free()
      w.enqueue(np.full(PLANES, f, np.uint8), f)
      frame, answer = w.collect(timeout=5.)
      assert frame == f and answer.shape == ANSWER and (answer == f).all()
    assert w.collect() is None   # nothing sent
    w.enqueue(np.full(PLANES, 13, np.uint8), 13)
    assert w.free()   # a second frame before the first is answered: the other slot
    w.enqueue(np.full(PLANES, 14, np.uint8), 14)
    assert not w.free()
    with pytest.raises(FrameWorkerError):   # a third
      w.enqueue(np.zeros(PLANES, np.uint8), 15)
    frame, answer = w.collect(timeout=5.)   # the newest answer; the older one is read and dropped
    assert frame == 14 and answer[0, 0] == 14 and w.free() and w.collect() is None
    pid = w.pid
    os.kill(pid, signal.SIGKILL)
    with pytest.raises(FrameWorkerError):
      for f in range(16, 19):
        w.enqueue(np.zeros(PLANES, np.uint8), f)
        w.collect(timeout=1.)
  finally:
    w.close()
  assert exited(pid)


def test_worker_late_then_hung():
  """a late answer is no answer for that frame, and the next frame goes into the other slot: the process starts it when the late one is
  done; no answer for HUNG_TIMEOUT is an error"""
  slow = worker(Path('0.3'))
  pids = [slow.pid]
  try:
    slow.enqueue(np.full(PLANES, 1, np.uint8), 1)
    assert slow.collect(timeout=.02) is None and slow.free()
    slow.enqueue(np.full(PLANES, 2, np.uint8), 2)
    assert not slow.free()
    time.sleep(.35)
    assert slow.collect()[0] == 1   # the late one is there, the next one is not yet
    time.sleep(.3)
    frame, answer = slow.collect()
    assert frame == 2 and answer[0, 0] == 2 and slow.free()
  finally:
    slow.close()
  hung = worker(Path('5'))
  pids.append(hung.pid)
  try:
    hung.enqueue(np.zeros(PLANES, np.uint8), 1)
    time.sleep(frameworker.HUNG_TIMEOUT + .1)
    with pytest.raises(FrameWorkerError):
      hung.free()
  finally:
    hung.close()
  assert all(exited(pid) for pid in pids)
  with pytest.raises(FrameWorkerError):   # the net does not load
    worker(Path('fail'))


def test_worker_run_error_is_a_death():
  """an error of the net in the process ends it with status 1: modeld sees a dead process"""
  w = worker(Path('runfail'))
  try:
    w.enqueue(np.zeros(PLANES, np.uint8), 1)
    with pytest.raises(FrameWorkerError, match='exit status 1'):
      w.collect(timeout=5.)
  finally:
    w.close()


def test_worker_exits_with_modeld():
  """modeld killed (SIGKILL: no clean up in modeld): its frame process exits"""
  script = "; ".join(("import time", "from pathlib import Path", "from openpilot.selfdrive.modeld.parallax.vision.frameworker import FrameWorker",
                       f"w = FrameWorker(Path('0'), '', {FAKE!r}, {PLANES}, {ANSWER}, {CORES})", "print(w.pid, flush=True)", "time.sleep(60)"))
  parent = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.PIPE, text=True)
  try:
    child = int(parent.stdout.readline())
    assert not exited(child)
    parent.kill()
    parent.wait(5.)
    deadline = time.monotonic() + 5.
    while not exited(child) and time.monotonic() < deadline:
      time.sleep(.05)
    assert exited(child)
  finally:
    parent.kill()
