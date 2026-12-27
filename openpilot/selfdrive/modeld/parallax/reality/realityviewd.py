#!/usr/bin/env python3
"""Draws the street around the car for the screen (README.md). It must never take time from driving: ordinary scheduling, the small cores, and the
last place in the graphics chip's queue. When something fails or the memory gets short it ends, and the screen shows the camera until the next drive."""
import multiprocessing
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.hardware import PC
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from . import programs
from .memory import BEHIND, Features, Pictures, enlarged
from .night import Night, needed
from .pose import swung

CORES = (0, 1, 2, 3)
LAST_IN_LINE = 15   # priority of our work on the graphics chip, 0 to 15: the screen and the driving nets have 8
# s: the work of a look is spread over so long, and pictures are drawn in between | from look to look when no screen shows the view. On a comma four with the
# car's load that gives 4.2 pictures a second: a look takes 181 ms of the chip, a picture 74. A longer span gives more pictures, but less sharp ones:
# computed over the same streets they are off by 5.6 of 255 with 1.2 s and by 7.2 with 2.4 s
LOOK_SPAN, LOOK_PERIOD_UNSEEN = 1.2, 2.
PICTURE_PERIOD = .2   # s from picture to picture, when the chip has the time
# The first BUSY ms of each of modeld's frames are not for us. There its forecast runs on the processor, and work on this chip takes memory bandwidth from
# it. With the big model in one launch on the Chestnut the forecast runs 7 ms earlier, and our work slows it much less. Measured on a comma four with the car's
# load, BUSY: modeld's worst 1 %, new pictures a second. 20: 29.1 ms, .73. 16: 29.4 ms, .93. 12: 30.2 ms, 1.11. 8: 30.9 ms, 1.26. 4: 30.1 ms, 1.36. With one
# launch for each part of the big model it was 37.6 ms, .87 at 20 and 42.4 ms, 1.19 at 12: without the one launch BUSY goes back to 20
# ms: a frame | from the end of a picture to modeld's start on it | BUSY
FRAME, PICTURE_TO_START, BUSY = 50., 24.3, 4.
# times: a program begins only when so many times what it takes alone fit into the frame. Beside the car's load, SLOWER: new pictures a second still and under a
# finger, modeld's worst 1 %. 2: 4.02, 3.59, 28.1 ms. 1: 4.16, 3.72, 28.2 ms. 0: 4.23, 3.87, 28.1 ms, but driver monitoring gave 19.9 answers a second, not 20
SLOWER = 1.
LATE = 3.   # ms after BUSY in which every program may begin, also one that is too long for what is left
MODELD_STANDS = .2   # s without an answer of modeld: nobody to wait for
FEATURES_LATE = 5.   # s without new features: modeld drives with another net and has the chip for itself
MOST_KILLED = 3   # times that the system may kill the maker of the programs before we give up
MEMORY_LEFT = 200.   # MB that must stay free for all others
REPORT_PERIOD = 60.   # s


class Motion:
  """how the car moved between two frames, from modeld's cameraOdometry of each frame"""
  def __init__(self, sock=None):
    self.sock = messaging.sub_sock('cameraOdometry', conflate=False) if sock is None else sock
    self.steps = []
    self.done = deque(maxlen=round(5 * BEHIND / (FRAME / 1e3)))   # those that the calls of until had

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
    self.done.extend(s for s in self.steps if s[0] <= frame_id)
    self.steps = [s for s in self.steps if s[0] > frame_id]
    return np.array([x, y, a])

  def back(self, frame_id):
    """the way from where until has brought the car back to where it was at this frame"""
    x, y, a = 0., 0., 0.
    for frame, ahead, left, turn in self.done:
      if frame > frame_id:
        x, y, a = x + np.cos(a) * ahead - np.sin(a) * left, y + np.sin(a) * ahead + np.cos(a) * left, a + turn
    s, k = np.sin(a), np.cos(a)
    return np.array([-(k * x + s * y), s * x - k * y, -a])


class Turns:
  """the view's programs one after the other, each only where it costs the driving nets least: after the first BUSY ms of modeld's frame, and over before
  the next frame begins. ms: how long each program takes when it has the chip for itself"""
  def __init__(self, ms, synchronize):
    self.sock, self.synchronize, self.ms = messaging.sub_sock('cameraOdometry', conflate=True), synchronize, ms
    self.start, self.answered = 0., -np.inf   # s: when one of modeld's frames began, when its last answer came
    self.all_work = 0.   # ms since the start

  def left(self, need, now):
    """s to wait before a program of this many ms"""
    if now - self.answered > MODELD_STANDS:
      return 0.
    phase = (now - self.start) * 1e3 % FRAME
    if phase < BUSY:
      return (BUSY - phase) / 1e3
    if phase > BUSY + LATE and phase + SLOWER * need > FRAME:
      return (FRAME - phase + BUSY) / 1e3
    return 0.

  @contextmanager
  def __call__(self, program):
    need = self.ms.get(program, 1.)
    self.synchronize()   # here and not at the end: while the chip works on the last one, the processor gets the next one ready, about 2 ms
    while True:
      done, now = messaging.recv_one_or_none(self.sock), time.clock_gettime(time.CLOCK_BOOTTIME)   # the clock of the messages
      if done is not None:   # its frames begin with the camera's, however long it takes for them
        self.answered, self.start = done.logMonoTime / 1e9, done.cameraOdometry.timestampEof / 1e9 + PICTURE_TO_START / 1e3
      wait = self.left(need, now)
      if wait <= 0.:
        break
      time.sleep(min(wait, .02))   # not in one go: an answer may come
    yield
    self.all_work += need


class Order:
  """what comes next: a new moment, the next part of the moment in work, or a picture. Times in s, work in ms"""
  def __init__(self):
    self.looked, self.begun = -np.inf, -np.inf   # when the last moment and the last picture were begun
    self.seen = 0.   # when the last whole moment was begun
    self.moment = 0.   # work of it
    self.done = 0.   # work of the moment in work
    self.owed = 0.   # work that the moment must get before the next picture
    self.at_work = False   # on a moment

  def next(self, now, fresh, wanted, first):
    """fresh: there is a frame that we did not look at. wanted: a screen shows the view. first: the memory still has no whole moment"""
    if not self.at_work and fresh and now - self.looked >= (LOOK_SPAN if wanted else LOOK_PERIOD_UNSEEN):
      return 'moment'
    if wanted and not first and now - self.begun >= PICTURE_PERIOD and not (self.at_work and self.owed > 0):
      return 'picture'
    return 'part' if self.at_work else 'wait'

  def moment_begins(self, now):
    self.looked, self.at_work, self.done, self.owed = now, True, 0., 0.

  def part_done(self, work, last):
    self.done += work
    self.owed -= work   # a part that was longer counts for the next pictures
    if last:
      self.moment, self.at_work, self.seen = self.done, False, self.looked

  def picture_begins(self, now):
    # as much of the moment as the time since the last picture is of LOOK_SPAN. So it is ready in time however fast the chip is, and the pictures come evenly
    self.owed += self.moment * min(1., (now - self.begun) / LOOK_SPAN)
    self.begun = now


class Report:
  """into the log every minute: how many new pictures a second, how old the street in them is, and how much of the graphics chip that took"""
  def __init__(self):
    self.start, self.work, self.ages, self.moments = time.monotonic(), 0., [], 0

  def picture(self, now, seen):
    self.ages.append(now - seen)

  def send(self, now, all_work):
    if now - self.start < REPORT_PERIOD:
      return
    if self.ages:
      seconds, ages = now - self.start, np.array(self.ages)
      cloudlog.event("reality view pictures", pictures_per_second=round(len(ages) / seconds, 2), looks_per_second=round(self.moments / seconds, 2),
                     street_seen_seconds_ago=round(float(np.median(ages)), 2), street_seen_seconds_ago_most=round(float(ages.max()), 2),
                     chip_ms_per_second=round((all_work - self.work) / seconds))
    self.start, self.work, self.ages, self.moments = now, all_work, [], 0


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
  """makes the programs in a process of its own. That takes a lot of memory, so it is gone at once when the car goes on, and begins again when it is off.
  The programs may also come from elsewhere meanwhile: then they are taken at once, also while the car is on"""
  params, killed = Params(), 0
  while programs.file() is None:
    if not params.get_bool("IsOffroad"):
      time.sleep(1.)
      continue
    maker = multiprocessing.get_context('spawn').Process(target=make, daemon=True)
    maker.start()
    try:
      while maker.is_alive() and params.get_bool("IsOffroad") and programs.file() is None:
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


class Finish:
  """what a picture still needs from the processor, 14 ms on a small core. It runs beside the next work of the chip, which would wait for it"""
  def __init__(self, pictures):
    self.pictures, self.night = pictures, Night() if needed(programs.WEIGHTS) else None
    self.thread, self.last = ThreadPoolExecutor(1), None

  def __call__(self, picture, wish, frame, now):
    if self.last is not None:
      self.last.result()   # one after the other, and an error of the last one ends the view
    self.last = self.thread.submit(self.finish, picture, wish, frame, now)

  def finish(self, picture, wish, frame, now):
    if self.night is not None:
      picture = self.night(picture, now)
    self.pictures.write(enlarged(picture), wish, frame)


def run():
  pictures = Pictures()
  pictures.clear()
  if programs.file() is None:
    make_while_off()
  load_net()
  from tinygrad import Device
  view = programs.load()
  turns = Turns(view.ms, Device[Device.DEFAULT].synchronize)
  programs.in_turns(view, turns)
  features, motion, calibration = Features(), Motion(), messaging.sub_sock('extrinsicsCalibration', conflate=True)
  view.warm_up(1)   # what memory it takes it takes now
  check_memory()
  cloudlog.event("reality view ready")
  frame = features.frame()   # a frame from before we started is old
  newest, came = frame, 0.   # modeld's newest frame, s when it came
  order, parts, report, finish = Order(), None, Report(), Finish(pictures)   # parts: of the moment in work
  while True:
    now = time.monotonic()
    wish = pictures.wished()
    if features.frame() != newest:
      newest, came = features.frame(), now
    elif came and now - came > FEATURES_LATE:
      cloudlog.event("reality view ends: no more features")
      return
    report.send(now, turns.all_work)
    work = turns.all_work
    todo = order.next(now, features.frame() != frame, wish is not None, view.block_now is None)
    if todo == 'moment':
      frame, seen = features.newest()
      if seen is not None:
        order.moment_begins(now)
        calibrate(view, messaging.recv_one_or_none(calibration))
        view.move(motion.until(frame))
        parts = view.look_in_parts(*seen)
        check_memory()
    elif todo == 'part':
      last = next(parts, 'done') == 'done'
      order.part_done(turns.all_work - work, last)
      report.moments += last
    elif todo == 'picture':
      order.picture_begins(now)
      view.move(motion.until(features.frame()))   # the street as it is around the car now
      then = features.frame() - round(BEHIND / (FRAME / 1e3))
      picture = view.draw(*swung(wish.angle, wish.height), wish[2:5], motion.back(then))
      finish(picture, wish, then, now)
      report.picture(time.monotonic(), order.seen)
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
