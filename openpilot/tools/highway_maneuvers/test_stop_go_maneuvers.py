import unittest

import numpy as np

from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.tools.highway_maneuvers import stop_go_maneuversd as sg

CTRL_PER_MDL = int(round(DT_MDL / DT_CTRL))


class StopPlant:
  """Speed follows the command, never below 0. shouldStop holds the car at the stopping accel."""
  def __init__(self, v=0.):
    self.v = v

  def step(self, accel, should_stop):
    a = -2.0 if should_stop else accel
    self.v = max(self.v + a * DT_MDL, 0.)

  @property
  def standstill(self):
    return self.v < 1e-3


def drive(launches, disturbances=None, max_time=1800.):
  """Returns per frame (accel, should_stop, text1, text2, v) and runs started per description"""
  disturbances = disturbances or {}
  runner = sg.LaunchRunner(launches)
  plant = StopPlant(v=5.)
  frames, started = [], {}
  active_prev = False
  disengaged_until = gas_until = -1.
  t = run_t = 0.
  while t < max_time:
    m = runner.maneuver
    if m is not None and m.active:
      if not active_prev:
        started[m.description] = started.get(m.description, 0) + 1
        run_t = 0.
      key = (m.description, started[m.description] - 1)
      if key in disturbances and abs(run_t - disturbances[key][0]) < DT_MDL / 2:
        _, kind, duration = disturbances[key]
        if kind == 'disengage':
          disengaged_until = t + duration
        else:
          gas_until = t + duration
      run_t += DT_MDL
    active_prev = m is not None and m.active
    gas = t < gas_until
    long_active = t >= disengaged_until and not gas
    accel, should_stop, text1, text2 = runner.update(plant.v, plant.standstill, long_active, gas, False)
    frames.append((accel, should_stop, text1, text2, plant.v))
    if long_active:
      plant.step(accel, should_stop)
    if text1 == 'Maneuvers Finished':
      break
    t += DT_MDL
  return frames, started


def toyota_chain(launch, seconds_after=2.9):
  """openpilot's LongControl and the Toyota CarController at standstill, fed one launch: accel sent to the car each 10 ms,
  with the time of the aTarget step"""
  from opendbc.car import gen_empty_fingerprint, structs
  from opendbc.car.toyota.interface import CarInterface
  from opendbc.car.toyota.values import CAR
  from openpilot.selfdrive.controls.lib.longcontrol import LongControl

  CP = CarInterface.get_params(CAR.TOYOTA_COROLLA_TSS2, gen_empty_fingerprint(), [], alpha_long=False, is_release=False, docs=False)
  CP.openpilotLongitudinalControl = True
  CI = CarInterface(CP)
  CI.update([])
  LoC = LongControl(CP)
  runner = sg.LaunchRunner([launch])
  limits = CI.get_pid_accel_limits(CP, 0., 0.)

  sent, t_step, frame = [], None, 0
  CS = structs.CarState.new_message(vEgo=0., vEgoRaw=0., aEgo=0., standstill=True).as_reader()
  while t_step is None or frame * DT_CTRL < t_step + seconds_after:
    if frame % CTRL_PER_MDL == 0:
      accel_target, should_stop, text1, _ = runner.update(0., True, True, False, False)
      if t_step is None and text1.startswith('Active go'):
        t_step = frame * DT_CTRL
    CC = structs.CarControl.new_message(enabled=True, longActive=True)
    CC.actuators.accel = float(LoC.update(True, CS, accel_target, should_stop, limits))
    CC.actuators.longControlState = LoC.long_control_state
    CI.CS.out = CS
    actuators, _ = CI.apply(CC.as_reader(), frame * int(DT_CTRL * 1e9))
    sent.append((frame * DT_CTRL, CC.actuators.accel, actuators.accel))
    frame += 1
  return np.array(sent), t_step


def launch_log(launches, pcm_standstill=False):
  """A log of the launches against a car that responds 0.3 s after the accel sent to it, which is -2 when stopping
  and controls' output clipped to [-3.5, 2] otherwise"""
  from openpilot.cereal import log
  frames, _ = drive(launches)
  msgs, out_hist = [], []
  v = 0.
  for k, (accel, should_stop, text1, text2, _) in enumerate(frames):
    t = k * DT_MDL
    output = -2.0 if should_stop else float(np.clip(accel, -3.5, 2.0))
    out_hist.append(output)
    a = out_hist[max(k - 6, 0)] if v > 0 or out_hist[max(k - 6, 0)] > 0.05 else 0.
    v = max(v + a * DT_MDL, 0.)
    def ev(which, offset, t=t):
      e = log.Event.new_message(logMonoTime=int((t + offset) * 1e9) + 1_000_000_000)
      e.init(which)
      msgs.append(e)
      return e
    e = ev('alertDebug', 0)
    e.alertDebug.alertText1, e.alertDebug.alertText2 = text1, text2
    plan = ev('longitudinalPlan', 1e-6).longitudinalPlan
    plan.aTarget, plan.shouldStop = accel, should_stop
    cc = ev('carControl', 2e-6).carControl
    cc.longActive, cc.actuators.accel = True, output
    ev('carOutput', 3e-6).carOutput.actuatorsOutput.accel = output
    cs = ev('carState', 4e-6).carState
    cs.vEgo, cs.aEgo, cs.standstill = v, a if v > 0 else 0., v < 1e-3
    cs.cruiseState.standstill = pcm_standstill
    ev('deviceMotion', 5e-6).deviceMotion.accelerationDevice.x = a
  return msgs


def skips_standstill_windup():
  """Whether this opendbc's Toyota CarController leaves a stop without ramping up from the hold: master's PID ramps (and
  winds up); the skip-brake-windup build and toyota-long-tune's model-based controller (no PID on this path) don't"""
  import inspect
  from opendbc.car.toyota import carcontroller
  src = inspect.getsource(carcontroller)
  return 'self.prev_accel = max(self.prev_accel, 0.0)' in src or 'PIDController(' not in src or 'self.pcm_model' in src


def first_positive(t, out, t_step):
  pos = t[(t >= t_step) & (out > 0)]
  return pos[0] - t_step if len(pos) else np.inf


class TestStopGoManeuvers(unittest.TestCase):
  def test_report(self):
    import tempfile
    from pathlib import Path
    from unittest import mock
    from opendbc.car.structs import CarParams
    from openpilot.cereal import log
    from openpilot.tools.highway_maneuvers import generate_report as gr
    for pcm_standstill in (False, True):
      # fresh launches each time, a finished one doesn't run again
      launches = [sg.Launch('stopped', 0.), sg.Launch('stopped', 1.0), sg.Launch('max_brake', 2.0)]
      msgs = launch_log(launches, pcm_standstill)
      with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gr, '__file__', str(Path(tmp) / 'generate_report.py')):
        fn, results = gr.report('TEST', 'test/route', None, CarParams.new_message(), log.InitData.new_message(),
                                gr.split_maneuvers(msgs), open_browser=False)
        html = fn.read_text()
      assert 'Stop and go launches' in html
      zero, one, brake = (results[m.description] for m in launches)
      assert len(zero) == 1 and not zero[0]['moved'] and abs(zero[0]['hold_output'] + 2.0) < 0.01
      assert len(one) == 1 and one[0]['moved'] and one[0]['t_output'] < 0.06 and 0.2 < one[0]['t_move'] < 0.6
      if pcm_standstill:
        # with the PCM in standstill a max brake hold can't be trusted: invalid, left out of the summary
        assert brake == [] and 'invalid: hold was not at max brake (PCM in standstill)' in html
      else:
        assert len(brake) == 1 and abs(brake[0]['hold_output'] + 3.5) < 0.01 and brake[0]['moved']
  def test_launch_list(self):
    descriptions = [m.description for m in sg.launches()]
    assert len(descriptions) == 2 * (len(sg.STOPPED_TARGETS) + len(sg.MAX_BRAKE_TARGETS))
    # every launch twice, in two passes
    assert descriptions[:len(descriptions) // 2] == descriptions[len(descriptions) // 2:]
    from openpilot.tools.highway_maneuvers import generate_report as gr
    for d in descriptions:
      assert gr.LAUNCH_RE.match(d), d

  def test_sequence(self):
    frames, started = drive(sg.launches())
    accel = np.array([f[0] for f in frames])
    stop = np.array([f[1] for f in frames])
    text = [f[2] for f in frames]
    desc = [f[3] for f in frames]
    v = np.array([f[4] for f in frames])
    assert text[-1] == 'Maneuvers Finished'
    assert all(n == 2 for n in started.values()) and len(started) == len(sg.STOPPED_TARGETS) + len(sg.MAX_BRAKE_TARGETS)

    go_starts = [i for i in range(1, len(text)) if text[i].startswith('Active go') and not text[i - 1].startswith('Active go')]
    assert len(go_starts) == len(sg.launches())
    hold = int(sg.HOLD_TIME / DT_MDL)
    for i in go_starts:
      target = float(desc[i].split('go +')[1].split('m/s')[0])
      # held stopped for HOLD_TIME at the hold command, then an instant step to the target
      assert np.all(v[i - hold:i + 1] == 0.)
      if 'max brake' in desc[i]:
        assert np.all(accel[i - hold:i] == sg.MAX_BRAKE) and not np.any(stop[i - hold:i])
      else:
        assert np.all(stop[i - hold:i])
      assert accel[i] == target and not stop[i]
      go = int(sg.GO_TIME / DT_MDL)
      assert np.all(accel[i:i + go] == target) and not np.any(stop[i:i + go])
    # max brake is only ever sent at standstill
    assert np.all(v[accel == sg.MAX_BRAKE] == 0.)

  def test_abort_repeats(self):
    launches = [sg.Launch('stopped', 1.0), sg.Launch('max_brake', 2.0)]
    disturbances = {(launches[0].description, 0): (1.5, 'disengage', 2.0),  # during the hold
                    (launches[1].description, 0): (3.5, 'gas', 0.5)}  # during the launch
    frames, started = drive(launches, disturbances)
    assert started == {launches[0].description: 2, launches[1].description: 2}
    assert frames[-1][2] == 'Maneuvers Finished'
    assert sum(f[2].startswith('Aborted') for f in frames) > 0

  def test_toyota_chain_stopped(self):
    for target in (0., 0.12, 2.0):
      sent, t_step = toyota_chain(sg.Launch('stopped', target))
      t, _, out = sent.T
      before = (t > t_step - 0.5) & (t < t_step - 0.05)
      # a firm, steady hold while stopped: -2.0 on master-style controllers, ACCEL_MIN (-3.5) on the all-TSS2 controller
      assert np.ptp(out[before]) < 0.01 and out[before].max() <= -2.0 + 0.01, (target, out[before])
      after = t >= t_step
      if target > 0:
        t_pos = first_positive(t, out, t_step)
        if skips_standstill_windup():
          # positive within the first Toyota frame (30 ms) after controls ask for it
          assert t_pos <= 0.05, (target, t_pos)
          assert out[after][-1] >= target - 0.05, (target, out[after][-1])
        else:
          # ramps up from the -2 hold at the 4 m/s^3 rate limit, which winds the Toyota PID integrator negative: small
          # launches take seconds to come back from that
          assert 0.4 < t_pos < 2.5, (target, t_pos)
      elif skips_standstill_windup():
        # a 0 request at a standstill isn't a launch: the car stays held (at -2, or ACCEL_MIN on the all-TSS2 controller)
        assert np.allclose(out[after], out[before][-1], atol=0.01), out[after].max()  # keeps holding at the same level
      else:
        # a 0 launch never asks for positive accel, so it isn't skipped: the 4 m/s^3 rate limit ramps it up from -2. That
        # ramp is negative error for the Toyota PID, whose integrator winds to about -0.2 and then only unwinds slowly
        t_ramp = t[after & (out > -0.25)][0] - t_step
        assert 0.4 < t_ramp < 0.7, t_ramp
        assert -0.25 < out[-1] < -0.1, out[-1]

  def test_toyota_chain_max_brake(self):
    for target in (0.12, 2.0):
      sent, t_step = toyota_chain(sg.Launch('max_brake', target))
      t, ctrl, out = sent.T
      before = (t > t_step - 1.0) & (t < t_step - 0.05)
      # max brake goes to the car as -3.5, and nothing winds up while holding there
      assert np.allclose(ctrl[before], -3.5) and np.allclose(out[before], -3.5, atol=0.01), out[before]
      after = t >= t_step
      t_pos = first_positive(t, out, t_step)
      if skips_standstill_windup():
        assert t_pos <= 0.05, (target, t_pos)
        assert out[after][-1] >= target - 0.05, (target, out[after][-1])
      elif target >= 1.0:
        # -3.5 takes ~0.9 s to ramp out, then the integrator it wound up holds the output negative longer
        assert 0.9 < t_pos < 2.5, (target, t_pos)
      else:
        # a small launch never gets positive within the launch
        assert np.all(out[after] <= 0.), (target, out[after].max())


if __name__ == '__main__':
  unittest.main()


class TestStopGoVariants(unittest.TestCase):
  def _config(self, cfg):
    import json
    import tempfile
    import os
    d = tempfile.mkdtemp()
    p = os.path.join(d, 'cfg.json')
    with open(p, 'w') as f:
      json.dump(cfg, f)
    return p

  def test_no_config_is_default(self):
    maneuvers, err = sg.load_config('/nonexistent/stop_go_variants.json')
    assert err == '' and [m.description for m in maneuvers] == [m.description for m in sg.launches()]

  def test_config_interleaves_variants(self):
    from openpilot.tools.highway_maneuvers import generate_report as gr
    variants = [{'name': 'current'}, {'name': 'no_boost'}, {'name': 'big'}]
    maneuvers, err = sg.load_config(self._config({'variants': variants, 'holds': ['max_brake'], 'targets': [0.5, 1.0], 'passes': 2}))
    assert err == '', err
    assert len(maneuvers) == 2 * 1 * 2 * 3
    # interleaved: consecutive launches cycle through the variants at the same hold and target
    assert [m.variant['name'] for m in maneuvers[:3]] == ['current', 'no_boost', 'big']
    assert len({(m.hold, m.target) for m in maneuvers[:3]}) == 1
    for m in maneuvers:
      match = gr.LAUNCH_RE.match(m.description)
      assert match and float(match['target']) == m.target, m.description
    assert maneuvers[1].description.endswith('[no_boost]')

  def test_config_errors_fall_back(self):
    for cfg in ({'variants': [{'name': 'x', 'boost_fixed': 9.0}]},          # out of range
                {'variants': [{'name': 'x', 'not_a_field': 1}]},              # unknown key
                {'variants': [{'name': 'x'}, {'name': 'x'}]},                 # duplicate names
                {'variants': [{'name': 'x'}], 'targets': [3.0]}):             # target out of range
      maneuvers, err = sg.load_config(self._config(cfg))
      assert err.startswith('Config error') and [m.description for m in maneuvers] == [m.description for m in sg.launches()], cfg

  def test_variant_writer(self):
    import json
    import os
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), 'v.json')
    w = sg.VariantWriter(p)
    w.update({'name': 'a'})
    with open(p) as f:
      assert json.load(f) == {'name': 'a'}
    for _ in range(sg.VARIANT_WRITE_FRAMES):
      w.update({'name': 'b'})
    with open(p) as f:
      assert json.load(f) == {'name': 'b'}
    w.update(None)
    assert not os.path.exists(p)

  def test_next_variant_sent_when_go_ends(self):
    a, b = {'name': 'a'}, {'name': 'b', 'boost_fixed': 0.0}
    runner = sg.LaunchRunner([sg.Launch('stopped', 0.5, a), sg.Launch('stopped', 0.5, b)])
    sent, phases = [], []
    v = 0.
    for _ in range(int(30 / DT_MDL)):
      accel, should_stop, _, _ = runner.update(v, v == 0., True, False, False)
      phase = runner.maneuver.phase if runner.maneuver else 'finished'
      sent.append((runner.variant_to_send or {}).get('name'))
      phases.append(phase)
      v = max(0., v + accel * DT_MDL) if not (should_stop and v < 0.3) else 0.
      if runner.maneuver is None:
        break
    # the first launch's done phase (coast, then braking to the next stop) already sends the next variant
    first_done = phases.index('done')
    assert sent[first_done - 1] == 'a' and sent[first_done] == 'b'
    # coasting right after go: accel 0 for COAST_TIME
    assert 'finished' in phases

  def test_writer_writes_changes_at_once(self):
    import json
    import os
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), 'v.json')
    w = sg.VariantWriter(p)
    w.update({'name': 'a'})
    w.update({'name': 'b'})            # a change is written immediately, not after VARIANT_WRITE_FRAMES
    with open(p) as f:
      assert json.load(f) == {'name': 'b'}
