#!/usr/bin/env python3
"""Draws the street around the car for the screen (README.md). It must never take time from driving: ordinary scheduling, the small cores, and the
last place in the graphics chip's queue. When something fails or the memory gets short it ends, and the screen shows the camera until the next drive."""
import multiprocessing
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from . import programs
from .memory import Features, Pictures
from .pose import swung, wrap

CORES = (0, 1, 2, 3)
LAST_IN_LINE = 15   # priority of our work on the graphics chip, 0 to 15: the screen and the driving nets have 8
# s between two moments that go into the memory. While the view turns the new picture comes first
LOOK_PERIOD, LOOK_PERIOD_TURNING, LOOK_PERIOD_UNSEEN = .2, 4., 2.
WORK, END, SLOWER = 8., 28., 2.5   # ms, ms, times
NEW_ANGLE, NEW_HEIGHT = np.radians(.5), .01   # what makes a new picture without a new moment
FEATURES_LATE = 5.   # s without new features: modeld drives with another net and has the chip for itself
MOST_KILLED = 3   # times that the system may kill the maker of the programs before we give up
MEMORY_LEFT = 200.   # MB that must stay free for all others


class Motion:
  """how the car moved between two frames, from modeld's cameraOdometry of each frame"""
  def __init__(self, sock=None):
    self.sock = messaging.sub_sock('cameraOdometry', conflate=False) if sock is None else sock
    self.steps = []

  def until(self, frame_id):
    """[m ahead, m to the left, radians to the left] since the last call, up to this frame"""
    for m in messaging.drain_sock(self.sock):
      o = m.cameraOdometry
      if len(o.trans) == 3 and len(o.rot) == 3:
        self.steps.append((o.frameId, o.trans[0] / 20., -o.trans[1] / 20., -o.rot[2] / 20.))
    x, y, a = 0., 0., 0.
    for frame, ahead, left, turn in self.steps:
      if frame <= frame_id:
        x, y, a = x + np.cos(a) * ahead - np.sin(a) * left, y + np.sin(a) * ahead + np.cos(a) * left, a + turn
    self.steps = [s for s in self.steps if s[0] > frame_id]
    return np.array([x, y, a])


class Turns:
  """the view's programs one after the other, in the time where they cost the driving nets least: up to WORK ms of them for each of modeld's frames, and
  with what others do meanwhile (SLOWER) they end within END ms after the frame, before modeld needs the chip for the next one.
  ms: how long each program takes when it has the chip for itself"""
  def __init__(self, ms, synchronize):
    self.sock, self.poller, self.synchronize = messaging.sub_sock('cameraOdometry', conflate=True), messaging.Poller(), synchronize
    self.poller.registerSocket(self.sock)
    self.ms = ms
    self.work, self.frame = np.inf, 0.   # ms since modeld's last frame, s when that was

  def wait(self):
    """for modeld's next frame"""
    messaging.recv_one_or_none(self.sock)
    if self.poller.poll(200):   # else modeld stands still: nobody to wait for
      messaging.recv_one_or_none(self.sock)
    self.work, self.frame = 0., time.monotonic()

  @contextmanager
  def __call__(self, program):
    need = self.ms.get(program, 1.)
    if self.work + need > WORK or (time.monotonic() - self.frame) * 1e3 + SLOWER * need > END:
      self.wait()
    yield
    self.synchronize()
    self.work += need


def last_in_line(qcom):
  """our programs on the graphics chip wait for all others. tinygrad has no setting for it"""
  flag = qcom.flag
  qcom.flag = lambda name, value: flag(name, LAST_IN_LINE if name == 'KGSL_CONTEXT_PRIORITY' else value)


def load_net():
  """tinygrad reads its settings (programs.GPU_ENV) when it is imported, so only here"""
  from . import net
  if not PC:
    from tinygrad.runtime import ops_qcom
    last_in_line(ops_qcom)
  return net


def make():
  net = load_net()
  from tinygrad import Device
  programs.make(lambda: net.View(programs.WEIGHTS), Device[Device.DEFAULT].synchronize)


def make_while_off():
  """makes the programs in a process of its own. That takes a lot of memory, so it is gone at once when the car goes on, and begins again when it is off"""
  params, killed = Params(), 0
  while not programs.file().exists():
    while not params.get_bool("IsOffroad"):
      time.sleep(1.)
    maker = multiprocessing.get_context('spawn').Process(target=make, daemon=True)
    maker.start()
    try:
      while maker.is_alive() and params.get_bool("IsOffroad"):
        maker.join(.2)
    finally:
      by_itself = not maker.is_alive()   # else the car goes on
      maker.kill()
      maker.join()
    killed += by_itself and maker.exitcode < 0   # the memory was full
    if maker.exitcode > 0 or killed == MOST_KILLED:
      raise RuntimeError(f"the programs were not made: {maker.exitcode}")
    if killed and by_itself:
      cloudlog.error(f"reality view: the maker of its programs was killed, {killed} of {MOST_KILLED}")


def check_memory():
  with open('/proc/meminfo') as f:
    free = next(int(line.split()[1]) for line in f if line.startswith('MemAvailable')) / 1e3
  if free < MEMORY_LEFT:
    raise MemoryError(f"only {free:.0f} MB left for all others")


def calibrate(view, message):
  if message is not None:
    c = message.extrinsicsCalibration
    if c.calStatus == log.ExtrinsicsCalibration.Status.calibrated and len(c.rpyCalib) == 3:
      view.calibrate(np.array(c.rpyCalib))


def differs(wish, drawn):
  return abs(wrap(wish.angle - drawn.angle)) > NEW_ANGLE or abs(wish.height / drawn.height - 1) > NEW_HEIGHT or wish[2:5] != drawn[2:5]


def run():
  pictures = Pictures()
  pictures.clear()
  if not programs.file().exists():
    make_while_off()
  load_net()
  from tinygrad import Device
  view = programs.load()
  programs.in_turns(view, Turns(view.ms, Device[Device.DEFAULT].synchronize))
  features, motion, calibration = Features(), Motion(), messaging.sub_sock('extrinsicsCalibration', conflate=True)
  view.warm_up(1)   # what memory it takes it takes now
  check_memory()
  cloudlog.event("reality view ready")
  looked, frame, drawn = 0., features.frame(), None   # a frame from before we started is old
  newest, came = frame, 0.   # modeld's newest frame, s when it came
  while True:
    now, new = time.monotonic(), False
    wish = pictures.wished()
    other = wish is not None and drawn is not None and differs(wish, drawn)
    if features.frame() != newest:
      newest, came = features.frame(), now
    elif came and now - came > FEATURES_LATE:
      cloudlog.event("reality view ends: no more features")
      return
    period = LOOK_PERIOD_UNSEEN if wish is None else LOOK_PERIOD_TURNING if other or wish.touched else LOOK_PERIOD
    if now - looked >= period and features.frame() != frame:
      frame, seen = features.newest()
      if seen is not None:
        looked, new = now, True
        calibrate(view, messaging.recv_one_or_none(calibration))
        view.move(motion.until(frame))
        view.look(*seen)
        check_memory()
        wish = pictures.wished()   # the newest one
    if looked and wish is not None and (new or drawn is None or differs(wish, drawn)):
      view.move(motion.until(features.frame()))   # the street as it is around the car now
      pictures.write(view.draw(*swung(wish.angle, wish.height), wish[2:5]), wish)
      drawn = wish
    else:
      time.sleep(.005)


def main():
  os.environ.update(programs.GPU_ENV)
  try:
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.sched_setaffinity(0, CORES)
    os.nice(15)
    Path('/proc/self/oom_score_adj').write_text('1000')   # when the memory is full, this is what goes
  except OSError:
    cloudlog.exception("reality view keeps its scheduling")
  try:
    run()
  except Exception:
    cloudlog.exception("reality view failed")
  finally:
    Pictures().clear()


if __name__ == '__main__':
  main()
