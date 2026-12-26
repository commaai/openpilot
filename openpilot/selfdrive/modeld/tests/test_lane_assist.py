import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld import lane_assist as la, modeld
from openpilot.selfdrive.modeld.constants import ModelConstants

X = np.array([0., 6.75, 18.75, 36.75, 60.75])
V = 30.


def lines(offset=0., width=3.5, heading=0., curvature=0.):
  # offset: car position right of the lane center (m). heading: car heading right of the road (rad). curvature: road, + = right
  center = -offset - heading * X + curvature * X ** 2 / 2.
  return X, center - width / 2., center + width / 2.


def run(n, offset=0., v=V, probs=(0.95, 0.95), blinker=False, lane_change=False, active=True, assist=None, **kw):
  assist = assist or la.LaneAssist()
  out = 0.
  for _ in range(n):
    out = assist.update(v, *lines(offset, **kw), *probs, blinker, lane_change, active)
  return out, assist


def test_sign():
  # car left of the center: steer right (+). car right of the center: steer left (-)
  assert run(100, offset=-0.5)[0] > 0.
  assert run(100, offset=0.5)[0] < 0.
  # car points left of the road: steer right
  assert run(100, heading=-0.01)[0] > 0.


def test_zero_when_centered():
  assert abs(run(100)[0]) < 1e-9
  # a centered car on a curved road gets no correction: the road curve is not part of the error
  assert abs(run(100, curvature=1e-3)[0]) < 1e-6


def test_bound():
  for offset in (-1.4, 1.4):
    out, _ = run(200, offset=offset)
    assert abs(out) * V ** 2 <= la.MAX_LAT_ACCEL + 1e-6
    assert abs(out) * V ** 2 > 0.9 * la.MAX_LAT_ACCEL


def test_gates():
  assert run(100, offset=0.5, v=15.)[0] == 0.
  assert run(100, offset=0.5, probs=(0.3, 0.4))[0] == 0.
  assert run(100, offset=0.5, width=2.5)[0] == 0.
  assert run(100, offset=0.5, width=5.)[0] == 0.
  assert run(100, offset=0.5, blinker=True)[0] == 0.
  assert run(100, offset=0.5, lane_change=True)[0] == 0.
  assert run(100, offset=0.5, active=False)[0] == 0.
  assert run(100, offset=2.0)[0] == 0.
  # one line weak near the car (the car is close to it) keeps the assist on
  assert run(100, offset=0.7, probs=(0.95, 0.2))[0] < 0.


def test_blinker_hold():
  _, a = run(10, offset=0.5, blinker=True)
  out, a = run(round(la.BLINKER_HOLD_T / DT_MDL) - 5, offset=0.5, assist=a)
  assert out == 0.
  out, _ = run(round(la.FADE_IN_T / DT_MDL) + 20, offset=0.5, assist=a)
  assert out < 0.


def test_fade_no_step():
  a = la.LaneAssist()
  seq = [a.update(V, *lines(0.5), 0.95, 0.95, False, False, True) for _ in range(100)]
  seq += [a.update(V, *lines(0.5), 0.95, 0.95, True, False, True) for _ in range(40)]
  steps = np.abs(np.diff(np.r_[0., seq])) * V ** 2
  # the largest change in one frame is a small part of the bound, on the way in and on the way out
  assert steps.max() < 0.1 * la.MAX_LAT_ACCEL
  assert seq[-1] == 0.
  # it takes about FADE_IN_T to reach the full correction
  full = np.flatnonzero(np.abs(seq[:100]) >= 0.95 * np.abs(seq[99]))[0]
  assert la.FADE_IN_T - 0.5 < full * DT_MDL < la.FADE_IN_T + 1.0


def test_disabled():
  enabled = la.ENABLED
  try:
    la.ENABLED = False
    assert run(100, offset=0.5)[0] == 0.
  finally:
    la.ENABLED = enabled


class FakeParams:
  def __init__(self, value=None):
    self.value = value
    self.reads = 0

  def get(self, key, return_default=False):
    assert key == la.PARAM and return_default
    self.reads += 1
    return True if self.value is None else self.value


def test_switch_reads_once_a_second():
  params = FakeParams()
  switch = la.Switch(params)
  # on by default, read at the first frame
  assert switch.update(0.) and params.reads == 1
  params.value = False
  # 20 frames in one second: no new read before READ_PERIOD_S
  for k in range(1, 20):
    assert switch.update(k * DT_MDL)
  assert params.reads == 1
  assert not switch.update(la.READ_PERIOD_S) and params.reads == 2


def test_off_gives_the_head_command_unchanged():
  # the switch goes to the assist as its active flag (modeld: latActive and the switch)
  out, assist = run(100, offset=0.5)
  assert out < 0.
  seq = [assist.update(V, *lines(0.5), 0.95, 0.95, False, False, False) for _ in range(round(2 * la.FADE_OUT_T / DT_MDL))]
  # off fades out without a step, then the correction is exactly zero: the head's command goes out unchanged
  assert np.abs(np.diff(np.r_[out, seq])).max() * V ** 2 <= 0.1 * la.MAX_LAT_ACCEL
  head = 1.2345e-4
  assert all(head + assist.update(V, *lines(0.5), 0.95, 0.95, False, False, False) == head for _ in range(50))


def test_acts_on_the_heads_command():
  """the lane centering assist acts on the driving head's command: on, a car left of the lane center gets a push to the right; off, or while
  no head drives, the head's command goes out unchanged"""
  x = np.array(ModelConstants.X_IDXS)
  lines = np.zeros((1, ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH), np.float32)
  lines[0, 1, :, 0], lines[0, 2, :, 0] = .5 - 1.75, .5 + 1.75   # the car 0.5 m left of the lane center
  output = {'lane_lines': lines, 'lane_lines_prob': np.full((1, 2 * ModelConstants.NUM_LANE_LINES), .95, np.float32)}

  def final(switch_on, drives):
    assist = modeld.LaneAssist()
    for _ in range(100):
      action = modeld.lane_assist_step(log.ModelDataV2.Action(desiredCurvature=.001), assist, switch_on, drives, output, 30., x,
                                       False, False, True)
    return action

  on, off, idle = final(True, True), final(False, True), final(True, False)
  assert on.laneAssistOn and on.headCurvature == np.float32(.001) and on.desiredCurvature > on.headCurvature
  assert not off.laneAssistOn and off.desiredCurvature == off.headCurvature == np.float32(.001)
  assert idle.desiredCurvature == idle.headCurvature
