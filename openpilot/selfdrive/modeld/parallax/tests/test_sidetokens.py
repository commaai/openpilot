"""The side view's small encoder in a process of its own: the same tokens for the same frames, whatever the process does"""
import time

import numpy as np
import pytest

from ..context.runtime import Context
from ..heads import v4
from ..runner import ParallaxRunner
from ..vision import sidetokens

FAKE = 'openpilot.selfdrive.modeld.parallax.tests.fake_side_tokens:FakeSideTokens'


def wait(what, seconds=60.):
  end = time.monotonic() + seconds
  while not what():
    assert time.monotonic() < end
    time.sleep(.02)


def runner():
  head = v4.V4Head()
  if head.side is None:
    pytest.skip('the shipped weights have no side view')
  return ParallaxRunner(context=Context(), heads=head)


def drive(process, frames, skip=(), atol=0.):
  """the tokens of both runners after every frame: without and with the process. atol: another number of BLAS threads rounds differently"""
  here, there = runner(), runner()
  there.side_process = process
  r = np.random.default_rng(4)
  for f in frames:
    cut = r.integers(0, 256, (2, 80, 80), np.uint8)
    if f in skip:
      continue
    here.prepare_side(f, cut)
    there.prepare_side(f, cut)
    a, b = here.context.side_tokens, there.context.side_tokens
    assert list(a) == list(b) and all(np.abs(a[k] - b[k]).max() <= atol for k in a)
    yield f, there


class Answers:
  """gives the tokens of the frames in late one frame too late, those in lost never"""
  def __init__(self, late=(), lost=()):
    self.encoder, self.late, self.lost, self.sent = runner().heads.side, late, lost, []

  def enqueue(self, pair, frame_id):
    self.sent.append((frame_id, self.encoder.tokens(pair)))

  def collect(self):
    done = [x for x in self.sent if x[0] not in self.lost and not (x[0] in self.late and x is self.sent[-1])]
    self.sent = [x for x in self.sent if x not in done and x[0] not in self.lost] if done else self.sent
    return done[-1] if done else None


def test_late_lost_and_skipped_frames_change_nothing():
  for process, skip in ((Answers(), ()), (Answers(late=(205, 206)), ()), (Answers(lost=range(207, 212)), ()), (Answers(), (208, 211, 212))):
    assert len(list(drive(process, range(200, 225), skip))) == 25 - len(skip)


def test_the_real_process():
  p = sidetokens.SideProcess()
  try:
    made = []
    for f, there in drive(p, range(300, 340), atol=1e-5):
      if f == 300:
        wait(lambda: p.worker is not None)   # up to here the runner made the tokens itself
        own = there.heads.side.tokens

        def counted(pair, own=own):
          made.append(1)
          return own(pair)
        there.heads.side.tokens = counted
      if f == 320:
        p.worker.proc.kill()
        p.worker.proc.wait()
      time.sleep(.05)
    assert 0 < len(made) < 39   # by the process, but for the frames without it
  finally:
    p.close()


def test_process_that_fails_or_hangs():
  p = sidetokens.SideProcess(FAKE, 'fail')
  p.thread.join(60.)
  p.enqueue(np.zeros(sidetokens.PAIR, np.uint8), 0)
  assert p.worker is None and p.collect() is None
  p.close()
  p = sidetokens.SideProcess(FAKE, '30')
  try:
    wait(lambda: p.worker is not None)
    first = p.worker
    p.enqueue(np.zeros(sidetokens.PAIR, np.uint8), 0)
    t = time.monotonic()
    assert p.collect() is None and time.monotonic() - t < .05   # modeld never waits
    time.sleep(.6)
    p.enqueue(np.zeros(sidetokens.PAIR, np.uint8), 1)
    assert p.worker is not first
  finally:
    p.close()
