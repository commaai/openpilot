"""Real modeld parsing and action publication, in memory only."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.parallax.context.runtime import Context
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.taps import WIDTH
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

SLICES = {'lane_lines': (0, 528), 'lane_lines_prob': (528, 536), 'road_edges': (536, 800), 'meta': (800, 855),
          'desire_pred': (855, 887), 'pose': (887, 899), 'wide_from_device_euler': (899, 905), 'road_transform': (905, 917),
          'plan': (917, 1907), 'lead': (1907, 2051), 'lead_prob': (2051, 2054), 'desire_state': (2054, 2062),
          'action': (2062, 2066), 'hidden_state': (2066, 18450), 'off_policy_action': (18450, 18454), 'pad': (18454, 18456)}


def model_state(parallax=True):
  state = modeld.ModelState.__new__(modeld.ModelState)
  state.output_slices = {key: slice(*bounds) for key, bounds in SLICES.items()}
  state.parser = Parser()
  state.parallax_runner = ParallaxRunner(context=Context(max_bridge=modeld.PARALLAX_MAX_BRIDGE)) if parallax else None
  return state


def frame_events(state, publish, row, index, speed, curvature, left=False, right=False, valid=True, blindspot=(False, False)):
  outputs = state._decode_output(row.copy())
  model = log.Event.new_message()
  model.init('modelV2')
  driving = log.Event.new_message()
  driving.init('drivingModelData')
  fallback = log.ModelDataV2.Action(desiredAcceleration=0., desiredCurvature=0., shouldStop=False, actionAcceleration=0.)
  t = index * 50_000_000
  model.logMonoTime = driving.logMonoTime = t
  modeld.fill_model_msg(model, outputs, fallback, publish, index, index, index, 0., t, 0., valid)
  model.modelV2.big = True
  car = SimpleNamespace(vEgo=speed, leftBlinker=left, rightBlinker=right, leftBlindspot=blindspot[0], rightBlindspot=blindspot[1])
  model.modelV2.action = modeld.parallax_action(state.parallax_runner, model.modelV2, state.parallax_row, car, curvature, fallback, valid)
  modeld.fill_driving_model_data(driving, model)
  return model, driving


def simulated_messages(parallax=True):
  state, publish = model_state(parallax), modeld.PublishState()
  row = np.zeros(WIDTH, np.float32)
  plan = row[917:917 + ModelConstants.IDX_N * ModelConstants.PLAN_WIDTH].reshape(ModelConstants.IDX_N, -1)
  plan[:, Plan.POSITION.start] = np.array(ModelConstants.T_IDXS) * 8.5
  plan[:, Plan.VELOCITY.start] = 8.5
  for i in range(40):
    yield frame_events(state, publish, row, i, 8.5, 0., right=i >= 20)


def test_modeld_selects_both_actions():
  actions = list(simulated_messages())
  for i, (model, driving) in enumerate(actions):
    output = model.modelV2.action
    assert output.to_dict() == driving.drivingModelData.action.to_dict()
    assert (output.desiredAcceleration != 0.) == (i >= 30)
    assert (output.desiredCurvature != 0.) == (i >= 30)
  assert all(event.modelV2.action.desiredAcceleration == 0. for event, _ in simulated_messages(False))


def test_modeld_interrupted_history():
  state, publish = model_state(), modeld.PublishState()
  row = np.zeros(WIDTH, np.float32)
  for i in range(31):
    model, _ = frame_events(state, publish, row, i, 0., 0.)
  assert model.modelV2.action.shouldStop
  # one invalid frame: v3's last command is held, then v3 continues with its history
  invalid, _ = frame_events(state, publish, row, 31, 0., 0., valid=False)
  assert invalid.modelV2.action.to_dict() == model.modelV2.action.to_dict()
  assert state.parallax_runner.context.last_frame_id == 30
  after, _ = frame_events(state, publish, row, 32, 0., 0.)
  assert after.modelV2.action.shouldStop
  # three invalid frames in a row: held for two, then the old action, and the warm-up restarts
  held = [frame_events(state, publish, row, i, 0., 0., valid=False)[0].modelV2.action.shouldStop for i in (33, 34, 35)]
  assert held == [True, True, False]
  restarted, _ = frame_events(state, publish, row, 36, 0., 0.)
  assert not restarted.modelV2.action.shouldStop
  assert state.parallax_runner.context.last_frame_id == 36


def test_missing_graph_falls_back(monkeypatch):
  monkeypatch.setenv('PARALLAX_V3_MODEL', 'not-a-graph')
  monkeypatch.setattr(modeld.cloudlog, 'exception', lambda *_: None)
  assert modeld.replay_graph(True) is None
  assert modeld.replay_graph(False) is None


def test_bad_graph_falls_back(monkeypatch, tmp_path):
  path = tmp_path / 'not-a-model.pkl'
  path.write_bytes(b'bad graph')
  monkeypatch.setenv('PARALLAX_V3_MODEL', str(path))
  monkeypatch.setattr(modeld.cloudlog, 'exception', lambda *_: None)
  assert modeld.replay_graph(True) is None


def big_model(monkeypatch, bad_runs, window, one=False):
  """A ModelState whose graph adds 1 to its queue on each run and gives a non-finite plan on its first bad_runs runs. window: only the part of the
  pictures that the warp reads goes to the Chestnut, else the whole ones. one: upload, warp and model are one launch"""
  state, runs = modeld.ModelState.__new__(modeld.ModelState), []
  state.chestnut, state.vision_input_names, state.frame_copy_size = True, (), 0
  state.npy = {'desire': np.zeros(8), 'traffic_convention': np.zeros((1, 2)), 'action_t': np.zeros((1, 2))}
  state.prev_desire = np.zeros(8)
  state.output_slices, state.state_pairs = {'plan': slice(0, 2), 'lead': slice(2, 4)}, {'state_q': 'next_state_q'}
  state.input_queues, state.outputs = {'state_q': np.zeros(1)}, {'next_state_q': np.zeros(1), 'outputs': SimpleNamespace(device='chestnut')}
  warp, other = (lambda: None), MagicMock(side_effect=AssertionError('the other warp ran'))
  state.warp_inputs, state.window_inputs, state.copy_inputs, state.cut_windows = {}, {}, lambda: None, lambda bufs: True
  state.run_warp, state.run_window = (other, warp) if window else (warp, None)

  def run_model(output_buffers, state_q, new_img):
    runs.append(float(state_q[0]))
    output_buffers['next_state_q'][0] = state_q[0] + 1
  state.run_model, state.launch, state.next_launch = run_model, None, None
  if one:
    # each of the two launches has its own order of the state buffers for good
    now, after_now = state.input_queues['state_q'], state.outputs['next_state_q']
    state.launch, state.next_launch = lambda: run_model({'next_state_q': after_now}, now, None), lambda: run_model({'next_state_q': now}, after_now, None)
    state.run_model = state.run_window = state.copy_inputs = other
  state.copy_outputs = lambda: SimpleNamespace(numpy=lambda: np.array([[np.nan if len(runs) <= bad_runs else 0., 0., 0., 0.]]))
  state._decode_output = lambda output: output
  device = MagicMock()
  device.__getitem__.return_value.error_state.host.view.return_value = [0]
  monkeypatch.setattr(modeld, 'Device', device)
  errors, after = [], MagicMock()
  monkeypatch.setattr(modeld.cloudlog, 'error', errors.append)
  inputs = {'desire_pulse': np.zeros(8), 'traffic_convention': np.zeros((1, 2)), 'action_t': np.zeros((1, 2))}
  return state, runs, errors, after, lambda: state.run({}, {}, inputs, after)


@pytest.mark.parametrize('window,one', [(False, False), (True, False), (True, True)])
def test_not_finite_output_runs_again_from_the_same_queues(monkeypatch, window, one):
  state, runs, errors, after, run = big_model(monkeypatch, 1, window, one)
  assert np.isfinite(run()).all()
  assert runs == [0., 0.] and state.input_queues['state_q'][0] == 1.
  assert errors == ["big model output not finite, attempt 1: ['plan']"]
  after.assert_called_once()
  run()
  run()
  assert runs == [0., 0., 1., 2.] and len(errors) == 1


def test_whole_pictures_with_one_launch(monkeypatch):
  # a transform that does not fit the window goes the separate way, from the states of the launch before, and the next launch from its states
  state, runs, _, _, run = big_model(monkeypatch, 0, True, True)
  run()

  def run_model(output_buffers, state_q, new_img):
    runs.append(float(state_q[0]))
    output_buffers['next_state_q'][0] = state_q[0] + 1
  state.whole_pictures, state.run_model = 0, run_model
  state.copy_inputs = state.copy_frames = state.run_warp = lambda: None
  state.cut_windows = lambda bufs: False
  run()
  state.cut_windows = lambda bufs: True
  run()
  assert runs == [0., 1., 2.]


@pytest.mark.parametrize('window', [False, True])
def test_not_finite_twice_falls_back(monkeypatch, window):
  state, runs, errors, _, run = big_model(monkeypatch, 2, window)
  with pytest.raises(RuntimeError, match='not finite'):
    run()
  assert runs == [0., 0.] and len(errors) == 2 and state.input_queues['state_q'][0] == 0.


def test_blind_spot_reaches_the_context():
  """modeld's path (parallax_action) hands carState's blind-spot bits to the head's context before the step, as the lamp ring
  reads them"""
  state, publish = model_state(), modeld.PublishState()
  row = np.zeros(WIDTH, np.float32)
  for index, spot in enumerate([(False, False), (True, False), (False, True)]):
    frame_events(state, publish, row, index, 8.5, 0., blindspot=spot)
    assert state.parallax_runner.context.blindspot == spot
