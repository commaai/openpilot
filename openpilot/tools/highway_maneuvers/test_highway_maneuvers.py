import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.tools.highway_maneuvers import highway_maneuversd as hm
from openpilot.tools.highway_maneuvers import generate_report as gr
from openpilot.tools.highway_maneuvers import powertrain

DELAY = 0.2  # s, plant: pure delay, then first order lag
TAU = 0.3  # s
CTRL_PER_MDL = int(round(DT_MDL / DT_CTRL))


class Plant:
  """Car accel follows the held command after a delay and a first order lag, simulated at 100 Hz"""
  def __init__(self, v):
    self.v = v
    self.a = 0.
    self.buf = [0.] * int(round(DELAY / DT_CTRL))

  def step(self, accel_cmd, dt=DT_CTRL):
    self.buf.append(accel_cmd)
    delayed = self.buf.pop(0)
    self.a += (delayed - self.a) * (1 - math.exp(-dt / TAU))
    self.v += self.a * dt


def toyota_can(t, rpm, running=True, gear=None, turbine=0.):
  """A can event with ENGINE_RPM, and ECT1F03 when a gear is given"""
  from opendbc.can import CANPacker
  frames = [CANPacker('toyota_nodsu_pt_generated').make_can_msg('ENGINE_RPM', 0, {'RPM': rpm, 'ENGINE_RUNNING': int(running)})]
  if gear is not None:
    frames.append(CANPacker(powertrain.TOYOTA_TRANSMISSION_DBC).make_can_msg('ECT1F03', 0, {'NT': turbine, 'SFTOUT': gear - 1}))
  e = log.Event.new_message(logMonoTime=int(t * 1e9) + 1_000_000_000)
  e.init('can', len(frames))
  for i, (addr, dat, bus) in enumerate(frames):
    e.can[i].address, e.can[i].dat, e.can[i].src = addr, dat, bus
  return e


def toyota_cp(hybrid=False):
  from opendbc.car.structs import CarParams
  return CarParams.new_message(brand='toyota', carFingerprint='TOYOTA_RAV4_TSS2_2022' if hybrid else 'TOYOTA_RAV4_TSS2_2023')


def drive(maneuvers, disturbances=None, time_scale=1., max_time=3600., toyota_gears=False):
  """Run the maneuver runner against the plant, logging car signals at 100 Hz and the plan at 20 Hz.

  disturbances: {(description, run_index): (seconds_into_run, 'disengage' | 'gas', duration)}
  time_scale: wall time per model frame relative to DT_MDL, > 1 emulates late model frames"""
  disturbances = disturbances or {}
  runner = hm.ManeuverRunner(maneuvers)
  plant = Plant(hm.TARGET_SPEED)
  msgs = []
  runs_started: dict[str, int] = {}
  active_prev = False
  run_t = 0.
  disengaged_until = gas_until = -1.
  t = 0.
  dt_ctrl = DT_CTRL * time_scale

  def ev(which, t_ev):
    e = log.Event.new_message(logMonoTime=int(t_ev * 1e9) + 1_000_000_000)
    e.init(which)
    msgs.append(e)
    return e

  while t < max_time:
    m = runner.maneuver
    if m is not None and m.active:
      if not active_prev:
        runs_started[m.description] = runs_started.get(m.description, 0) + 1
        run_t = 0.
      key = (m.description, runs_started[m.description] - 1)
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
    accel, text1, text2 = runner.update(plant.v, long_active, gas, False)

    e = ev('alertDebug', t)
    e.alertDebug.alertText1, e.alertDebug.alertText2 = text1, text2
    ev('longitudinalPlan', t + 1e-6).longitudinalPlan.aTarget = accel
    ev('deviceMotion', t + 2e-6).deviceMotion.accelerationDevice.x = plant.a
    if toyota_gears:
      # an 8 speed at 65 mph: kicks down to 7th past 0.4 m/s^2, 6th past 0.8
      gear = 8 - int(plant.a > 0.4) - int(plant.a > 0.8)
      turbine = plant.v * {8: 58.4, 7: 70.2, 6: 86.9}[gear]
      msgs.append(toyota_can(t + 4e-6, turbine + 30 * max(plant.a, 0), gear=gear, turbine=turbine))

    cmd = accel if long_active else 0.
    for i in range(CTRL_PER_MDL):
      t_ctrl = t + i * dt_ctrl + 3e-6
      cc = ev('carControl', t_ctrl).carControl
      cc.longActive = long_active
      cc.actuators.accel = cmd
      cc.orientationNED = [0., 0., 0.]
      ev('carOutput', t_ctrl).carOutput.actuatorsOutput.accel = cmd
      cs = ev('carState', t_ctrl).carState
      cs.vEgo, cs.aEgo, cs.gasPressed = plant.v, plant.a, gas
      plant.step(cmd, dt_ctrl)

    if text1 == 'Maneuvers Finished':
      break
    t += DT_MDL * time_scale
  msgs.sort(key=lambda m: m.logMonoTime)
  return msgs, runs_started


def expected(period):
  """Fundamental gain and lag of the plant"""
  w = 2 * np.pi / period
  return 1 / math.sqrt(1 + (w * TAU) ** 2), DELAY + math.atan(w * TAU) / w


def make_report(msgs, CP=None, html=None):
  from opendbc.car.structs import CarParams
  CP = CP if CP is not None else CarParams.new_message()
  with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gr, '__file__', str(Path(tmp) / 'generate_report.py')):
    output_fn, results = gr.report('TEST', 'test/route', None, CP, log.InitData.new_message(),
                                   gr.split_maneuvers(msgs), open_browser=False)
    assert output_fn.exists()
    if html is not None:
      html.append(output_fn.read_text())
  return results


class TestHighwayManeuvers(unittest.TestCase):
  def test_profiles_within_limits(self):
    descriptions = [m.description for m in hm.MANEUVERS]
    assert len(descriptions) == len(set(descriptions))
    for m in hm.MANEUVERS:
      a = np.array(m.actions[0].accel_bp)
      assert len(m.actions) == 1
      assert np.abs(a).max() <= hm.MAX_ACCEL + 1e-6
      # every run starts and ends at the target speed, at 0 accel unless it's a square wave's first edge
      v = hm.speed_change(a)
      assert m.initial_speed == hm.TARGET_SPEED and abs(v[-1]) < 0.05 and np.abs(v).max() <= hm.MAX_SPEED_DEV + 0.01
      assert a[-1] == 0. and (a[0] == 0. or m.kind == 'square')
      assert gr.PERIODIC_RE.match(m.description) or gr.NOISE_RE.match(m.description)

  def test_measured_noise_spectrum(self):
    m = next(m for m in hm.MANEUVERS if 'measured aTarget spectrum' in m.description)
    measured = gr.band_rms(np.array(m.actions[0].accel_bp), DT_MDL)
    for (lo, hi, rms), got in zip(hm.ATARGET_NOISE_BANDS, measured, strict=True):
      # a 40 s band estimate spreads by ~10-15%
      assert abs(got - rms) < 0.2 * rms, (lo, hi, got, rms)
    assert [(lo, hi) for lo, hi, _ in hm.ATARGET_NOISE_BANDS] == list(gr.NOISE_BANDS)

  def test_full_suite_sequencing(self):
    # every maneuver completes exactly once without driver input, and speed stays near the target
    runner = hm.ManeuverRunner(hm.MANEUVERS)
    plant = Plant(hm.TARGET_SPEED)
    completes, speeds, accels, starts, setup = [], [], [], [], []
    active_prev = False
    for _ in range(int(3600 / DT_MDL)):
      accel, text1, text2 = runner.update(plant.v, True, False, False)
      for _ in range(CTRL_PER_MDL):
        plant.step(accel)
      active = text1.startswith('Active')
      if active and not active_prev:
        starts.append(len(accels))
      setup.append(not active and text1 != 'Complete')
      active_prev = active
      speeds.append(plant.v)
      accels.append(accel)
      if text1 == 'Complete' and (not completes or completes[-1] != text2):
        completes.append(text2)
      if text1 == 'Maneuvers Finished':
        break
    assert completes == [m.description for m in hm.MANEUVERS]
    # the plant's lag adds a little to the profile's own swing
    assert max(abs(np.array(speeds) - hm.TARGET_SPEED)) < hm.MAX_SPEED_DEV + 0.2

    # every run starts after READY_TIME of exactly 0 accel, and setup accel ramps instead of stepping
    hold = int(hm.READY_TIME / DT_MDL)
    for start in starts:
      assert all(a == 0. for a in accels[start - hold:start]), start
    setup_steps = [abs(b - a) for a, b, is_setup in zip(accels, accels[1:], setup[1:], strict=False) if is_setup]
    assert max(setup_steps) <= hm.SETUP_JERK * DT_MDL + 1e-9

  def test_abort_resume_and_report(self):
    maneuvers = [hm.periodic('sine', 1.0, 5.), hm.periodic('square', 1.0, 4.), hm.periodic('triangle', 1.0, 8.),
                 hm.noise(0., None, 0), hm.noise(0.225, None, 2), hm.noise(0.15, 1., 10), hm.measured_noise(20)]
    disturbances = {(maneuvers[0].description, 0): (6.0, 'disengage', 2.0),
                    (maneuvers[4].description, 0): (3.0, 'gas', 1.0)}
    msgs, runs_started = drive(maneuvers, disturbances)
    assert runs_started[maneuvers[0].description] == 2
    assert runs_started[maneuvers[4].description] == 2

    split = dict(gr.split_maneuvers(msgs))
    assert list(split) == [m.description for m in maneuvers]
    assert [gr.run_completed(r) for r in split[maneuvers[0].description]] == [False, True]
    assert [gr.run_completed(r) for r in split[maneuvers[4].description]] == [False, True]

    results = make_report(msgs)
    assert {m.description: len(results[m.description]) for m in maneuvers} == {m.description: 1 for m in maneuvers}

    for m in maneuvers[:3]:
      r = results[m.description][0]
      out = r['signals']['actuatorsOutput.accel']
      assert abs(out['gain'] - 1) < 0.01 and abs(out['lag']) < 0.01, out
      if m.kind == 'sine':
        gain, lag = expected(5.)
        a_ego = r['signals']['aEgo']
        assert abs(a_ego['gain'] - gain) < 0.01 and abs(a_ego['lag'] - lag) < 0.015, (a_ego, gain, lag)
        assert r['rms_error_no_lag'] < r['rms_error']
      if m.kind == 'square':
        # first order 10-90% rise is 2.2 tau, the delay doesn't count
        assert abs(r['edges']['rise_time'] - 2.197 * TAU) < 0.05, r['edges']
        assert r['edges']['overshoot'] < 0.01

    for m in maneuvers[4:6]:
      r = results[m.description][0]
      out, a_ego = r['signals']['actuatorsOutput.accel'], r['signals']['aEgo']
      # the 100 Hz output holds each 20 Hz target: a perfect pass-through reads exactly that
      assert out['corr'] > 0.99 and abs(out['gain'] - 1) < 0.02 and out['lag'] < 0.015, out
      assert a_ego['lag'] >= DELAY - 0.02 and a_ego['corr'] > 0.5, a_ego
    assert results[maneuvers[3].description][0]['target_std'] == 0.

    # the report measures the injected spectrum back, and the output passes it through
    r = results[maneuvers[6].description][0]
    profile = gr.band_rms(np.array(maneuvers[6].actions[0].accel_bp), DT_MDL)
    for want, target, out in zip(profile, r['target_band_rms'], r['signals']['actuatorsOutput.accel']['band_rms'], strict=True):
      assert abs(target - want) < 0.2 * want and abs(out - target) < 0.05 * target + 1e-4, (want, target, out)

  def test_toyota_gears_and_rpm(self):
    t = np.arange(0, 10, 0.02)
    gears = np.where((t > 3) & (t < 6), 6, 7)
    msgs = [toyota_can(ti, 1800 + 300 * (g == 6), gear=int(g), turbine=1700.) for ti, g in zip(t, gears, strict=True)]
    pt = powertrain.decode(msgs, toyota_cp(), 1_000_000_000)
    assert pt.has_gear and not pt.has_engine_stops
    np.testing.assert_array_equal(pt.gear, gears)
    m = powertrain.metrics(pt, 0., 10.)
    assert (m['downshifts'], m['upshifts'], m['gears']) == (1, 1, [6, 7])
    assert abs(m['rpm_peak_to_peak'] - 300) < 1

    # a brand that isn't decoded
    from opendbc.car.structs import CarParams
    assert powertrain.decode(msgs, CarParams.new_message(brand='honda'), 0) is None

  def test_hybrid_engine_starts_not_counted(self):
    t = np.arange(0, 10, 0.02)
    running = (t > 2) & (t < 8)
    # engine flares 0 -> 1200 rpm at its start, then revs up slowly at 100 rpm/s
    rpm = np.where(running, 1200 + 100 * np.clip(t - 4, 0, None), 0.)
    msgs = [toyota_can(ti, r, running=bool(on)) for ti, r, on in zip(t, rpm, running, strict=True)]
    pt = powertrain.decode(msgs, toyota_cp(hybrid=True), 1_000_000_000)
    assert pt.has_engine_stops and not pt.has_gear
    m = powertrain.metrics(pt, 0., 10.)
    assert m['engine_starts'] == 1 and abs(m['engine_on'] - 0.6) < 0.02
    assert m['rpm_max_rise'] < 150, m  # the 0 -> 1200 flare and the stop are left out
    assert m['rpm_max_fall'] < 50, m

  def test_report_with_toyota_powertrain(self):
    maneuvers = [hm.periodic('sine', 1.0, 6.), hm.noise(0.225, None, 2)]
    msgs, _ = drive(maneuvers, toyota_gears=True)
    html: list[str] = []
    results = make_report(msgs, toyota_cp(), html)
    r = results[maneuvers[0].description][0]['powertrain']
    # each cycle peaks past 0.8 m/s^2: 7th then 6th on the way up, back to 8th on the way down
    assert r['gears'] == [6, 7, 8] and r['downshifts'] >= 6 and r['downshifts'] == r['upshifts'], r
    assert 'downshifts' in html[0] and 'gears used' in html[0] and 'engine rpm peak to peak' in html[0]

  def test_late_model_frames(self):
    # 3% slow model frames stretch the profile in wall time: the report follows the real period
    msgs, _ = drive([hm.periodic('sine', 1.0, 5.)], time_scale=1.03)
    r = make_report(msgs)['sine: +-1m/s^2, 5s period'][0]
    assert abs(r['period'] - 5.15) < 0.01, r['period']
    gain, lag = expected(5.15)
    a_ego = r['signals']['aEgo']
    assert abs(a_ego['gain'] - gain) < 0.01 and abs(a_ego['lag'] - lag) < 0.015, (a_ego, gain, lag)


if __name__ == '__main__':
  unittest.main()
