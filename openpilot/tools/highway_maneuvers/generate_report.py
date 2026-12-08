#!/usr/bin/env python3
import argparse
import base64
import io
import math
import os
import re
import webbrowser
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from openpilot.common.hardware.hw import Paths
from openpilot.common.realtime import DT_MDL
from openpilot.common.utils import tabulate
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.highway_maneuvers import powertrain
from openpilot.tools.longitudinal_maneuvers.generate_report import format_car_params

# matches highway_maneuversd descriptions
PERIODIC_RE = re.compile(r"^(?P<kind>sine|triangle|square): \+-(?P<amplitude>[\d.]+)m/s\^2, (?P<period>[\d.]+)s period")
NOISE_RE = re.compile(r"^noise: ")
# matches stop_go_maneuversd.description
LAUNCH_RE = re.compile(r"^launch: hold (?P<hold>-?[\d.]+) \((?P<kind>stopped|max brake)\), go \+(?P<target>[\d.]+)m/s\^2")
LAUNCH_GO_TIME = 3.0  # s, matches stop_go_maneuversd.GO_TIME
LAUNCH_MOVE_V = 0.1  # m/s, the car is moving
LAUNCH_MOVE_A = 0.2  # m/s^2, IMU (deviceMotion) acceleration marking the start of motion: wheel speed reads 0 below ~0.07 m/s
MAX_BRAKE_HOLD = -3.0  # m/s^2, a max brake hold must have sent at least this much braking to the car

# (label, message type, value getter, is a held command). commands hold each value until the next message, so they're
# resampled by holding; measurements are continuous and interpolated
SIGNALS = [
  ('actuators.accel', 'carControl', lambda m: m.actuators.accel, True),
  ('actuatorsOutput.accel', 'carOutput', lambda m: m.actuatorsOutput.accel, True),
  ('aEgo', 'carState', lambda m: m.aEgo, False),
  ('deviceMotion.x', 'deviceMotion', lambda m: m.accelerationDevice.x, False),
]
SMOOTH_TIME = 0.2  # s, aEgo is smoothed this much before differentiating it or finding square wave overshoot
MIN_NOISE_LAG_CORR = 0.3  # below this correlation the best lag is chance, so it isn't reported
SUMMARY_SIGNALS = ('actuatorsOutput.accel', 'aEgo', 'deviceMotion.x')
MAX_NOISE_LAG = 1.5  # s, cross-correlation search window
# bands of periods (s) for noise rms, matching highway_maneuversd.ATARGET_NOISE_BANDS
NOISE_BANDS = ((4., 20.), (2., 4.), (1., 2.), (0.5, 1.), (0.25, 0.5), (0., 0.25))
MIN_EDGE_HALF_PERIOD = 2.0  # s, shorter square halves don't settle, so rise time and overshoot aren't measured


class Run:
  """One run's signals on a shared time base: seconds since its first longitudinalPlan. t_end is where the profile
  ended ('Complete' shows), so the 0 accel held while it shows stays out of the metrics"""
  def __init__(self, msgs):
    self.msgs = msgs
    self.t0 = next(m.logMonoTime for m in msgs if m.which() == 'longitudinalPlan')
    complete = [m.logMonoTime for m in msgs if m.which() == 'alertDebug' and m.alertDebug.alertText1 == 'Complete']
    self.t_end = ((complete[0] if complete else msgs[-1].logMonoTime) - self.t0) / 1e9
    self.powertrain: powertrain.Powertrain | None = None  # engine rpm and gear from CAN, where the car is supported

  def powertrain_metrics(self):
    """Over the whole run: shifts often come on the first cycle"""
    return powertrain.metrics(self.powertrain, 0., self.t_end) if self.powertrain is not None else {}

  def series(self, which, getter):
    data = [(m.logMonoTime, getter(getattr(m, which))) for m in self.msgs if m.which() == which]
    if not data:
      return np.array([]), np.array([])
    t, y = zip(*data, strict=True)
    return (np.array(t, dtype=np.int64) - self.t0) / 1e9, np.array(y, dtype=float)

  def target(self):
    return self.series('longitudinalPlan', lambda m: m.aTarget)


def held(t_src, y_src, t):
  """Sample and hold: the car keeps each 20 Hz plan value until the next one arrives, so don't interpolate between them"""
  return y_src[np.clip(np.searchsorted(t_src, t, side='right') - 1, 0, len(y_src) - 1)]


def resample(t, y, grid, is_held):
  return held(t, y, grid) if is_held else np.interp(grid, t, y)


def smooth(t, y, width=SMOOTH_TIME):
  """Centered moving average over width seconds"""
  if len(t) < 3:
    return y
  n = min(max(int(round(width / float(np.median(np.diff(t))))), 1), len(y))  # a longer kernel would lengthen the output
  return np.convolve(y, np.ones(n) / n, mode='same')


def time_grid(t_start, t_end):
  """10 ms grid, offset half a step so it never lands exactly on a 20 Hz plan update"""
  return np.arange(t_start + 0.005, t_end, 0.01)


def window(t, y, t_start, t_end):
  mask = (t >= t_start) & (t <= t_end)
  return t[mask], y[mask]


def fit_sine(t, y, w):
  """Least squares y = a*sin(wt) + b*cos(wt) + c. Returns (amplitude, phase, offset, residual rms)"""
  A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
  coef, *_ = np.linalg.lstsq(A, y, rcond=None)
  a, b, c = coef
  return float(np.hypot(a, b)), float(np.arctan2(b, a)), float(c), float(np.sqrt(np.mean((A @ coef - y) ** 2)))


def frame_stretch(t_plan):
  """The profile advances DT_MDL per plan message, so late or dropped model frames stretch it in time"""
  if len(t_plan) < 2:
    return 1.
  return float((t_plan[-1] - t_plan[0]) / ((len(t_plan) - 1) * DT_MDL))


def periodic_metrics(run, period, kind):
  """Fundamental gain/lag of each signal vs aTarget over all but the first cycle, so the car has settled into the
  oscillation, plus tracking error, speed drift and square edges"""
  t_plan, a_target = window(*run.target(), 0., run.t_end)
  if len(t_plan) < 20:
    return None
  period = period * frame_stretch(t_plan)
  t_start, t_end = period, run.t_end
  if t_end - t_start < 0.9 * period:
    return None
  w = 2 * np.pi / period
  grid = time_grid(t_start, t_end)
  ref_amp, ref_phase, _, _ = fit_sine(grid, held(t_plan, a_target, grid), w)

  metrics = {'kind': kind, 'period': 2 * np.pi / w, 'signals': {}}
  for label, which, getter, is_held in SIGNALS:
    t, y = run.series(which, getter)
    if len(window(t, y, t_start, t_end)[0]) < 20:
      continue
    amp, phase, offset, _ = fit_sine(grid, resample(t, y, grid, is_held), w)
    lag_rad = (ref_phase - phase + np.pi / 2) % (2 * np.pi) - np.pi / 2  # lags up to 3/4 of a period read as lags
    metrics['signals'][label] = {'gain': amp / ref_amp, 'lag': lag_rad / w, 'phase_deg': math.degrees(lag_rad), 'offset': offset}

  t, a_ego = window(*run.series('carState', lambda m: m.aEgo), t_start, t_end)
  metrics['rms_error'] = float(np.sqrt(np.mean((a_ego - held(t_plan, a_target, t)) ** 2)))
  if 'aEgo' in metrics['signals']:
    # shape error once the delay is taken out
    lag = metrics['signals']['aEgo']['lag']
    metrics['rms_error_no_lag'] = float(np.sqrt(np.mean((a_ego - held(t_plan, a_target, t - lag)) ** 2)))

  t, v = run.series('carState', lambda m: m.vEgo)
  metrics['speed_drift'] = float(v[-1] - v[0]) if len(v) else float('nan')

  if kind == 'square':
    metrics['edges'] = square_edges(run, t_plan, a_target, period, period / 2, t_end)
  metrics['powertrain'] = run.powertrain_metrics()
  return metrics


def square_edges(run, t_plan, a_target, period, t_start, t_end):
  """aEgo 10-90% rise time and overshoot for every edge whose half cycle fits in [t_start, t_end]"""
  half = period / 2
  rise, overshoot = [], []
  if half < MIN_EDGE_HALF_PERIOD - 0.05:  # frame timing jitter stretches the measured period slightly
    return {'rise_time': float('nan'), 'overshoot': float('nan'), 'edges': 0}
  t, a_ego = run.series('carState', lambda m: m.aEgo)
  a_ego = smooth(t, a_ego)  # so sensor noise doesn't read as overshoot
  steps = np.flatnonzero(np.abs(np.diff(a_target)) > 1e-3)
  for i in steps:
    t_edge = t_plan[i + 1]
    if t_edge < t_start - 1e-3 or t_edge + half > t_end + 1e-3:
      continue
    before = a_ego[(t > t_edge - 0.25 * half) & (t <= t_edge)]
    tw, after = window(t, a_ego, t_edge, t_edge + half)
    settled = after[tw > t_edge + 0.75 * half]
    if len(before) == 0 or len(settled) == 0:
      continue
    start, end = before.mean(), settled.mean()
    step = end - start
    if abs(step) < 0.1 * abs(a_target[i + 1] - a_target[i]):
      continue  # car didn't respond to this edge
    progress = (after - start) / step
    i10, i90 = np.argmax(progress >= 0.1), np.argmax(progress >= 0.9)
    if progress[i90] >= 0.9:
      rise.append(tw[i90] - tw[i10])
    overshoot.append(max(progress.max() - 1., 0.))
  return {'rise_time': float(np.mean(rise)) if rise else float('nan'),
          'overshoot': float(np.mean(overshoot)) if overshoot else float('nan'), 'edges': len(overshoot)}


def launch_metrics(run, target, kind, pcm_standstill_ok=False):
  """Each link from the aTarget step to the car moving: controls output, output to the car, first motion. Not moving
  within the launch is a result, kept as moved=False"""
  go = [(m.logMonoTime - run.t0) / 1e9 for m in run.msgs if m.which() == 'alertDebug' and m.alertDebug.alertText1.startswith('Active go')]
  if not go:
    return None
  t_go = go[0]
  t_cc, ctrl = run.series('carControl', lambda m: m.actuators.accel)
  t_co, out = run.series('carOutput', lambda m: m.actuatorsOutput.accel)
  t_cs, v = run.series('carState', lambda m: m.vEgo)
  _, a_ego = run.series('carState', lambda m: m.aEgo)
  _, pcm_standstill = run.series('carState', lambda m: m.cruiseState.standstill)
  t_dm, a_dm = run.series('deviceMotion', lambda m: m.accelerationDevice.x)

  def first(t, y, cond, t_max=np.inf):
    idx = np.flatnonzero((t >= t_go) & (t <= t_go + t_max) & cond(y))
    return float(t[idx[0]] - t_go) if len(idx) else None

  hold = (t_co >= t_go - 1.) & (t_co < t_go)
  hold_cc = (t_cc >= t_go - 1.) & (t_cc < t_go)
  # a 0 launch never asks for positive accel: time how long the output takes to come back to about 0
  reached = (lambda y: y > 0.) if target > 0 else (lambda y: y >= -0.05)
  w = (t_cs >= t_go) & (t_cs <= t_go + LAUNCH_GO_TIME)
  a_s = smooth(t_cs[w], a_ego[w])
  jerk = np.gradient(a_s, t_cs[w]) if w.sum() > 3 else np.array([np.nan])
  # the IMU sees the car move before the wheel-speed sensors do, and aEgo spikes when they first register
  wd = (t_dm >= t_go) & (t_dm <= t_go + LAUNCH_GO_TIME)
  a_d = smooth(t_dm[wd], a_dm[wd]) if wd.any() else np.array([])
  jerk_d = np.gradient(a_d, t_dm[wd]) if wd.sum() > 3 else np.array([np.nan])
  m = {
    'target': target, 'kind': kind,
    'hold_ctrl': float(ctrl[hold_cc].mean()) if hold_cc.any() else float('nan'),
    'hold_output': float(out[hold].mean()) if hold.any() else float('nan'),
    'pcm_standstill': bool(np.any(pcm_standstill[(t_cs >= t_go - 1.) & (t_cs <= t_go)] > 0.5)),
    't_ctrl': first(t_cc, ctrl, reached), 't_output': first(t_co, out, reached),
    't_move': first(t_cs, v, lambda y: y > LAUNCH_MOVE_V, LAUNCH_GO_TIME),
    'v_end': float(np.interp(t_go + LAUNCH_GO_TIME, t_cs, v)), 'v_ideal': target * LAUNCH_GO_TIME,
    'a_peak': float(a_s.max()) if len(a_s) else float('nan'), 'jerk_peak': float(np.nanmax(jerk)),
    'a_peak_imu': float(a_d.max()) if len(a_d) else float('nan'), 'jerk_peak_imu': float(np.nanmax(jerk_d)),
  }
  m['moved'] = m['t_move'] is not None
  # start of motion from the IMU, only for launches the wheels confirm
  m['t_accel'] = first(t_dm, a_dm, lambda y: y > LAUNCH_MOVE_A, LAUNCH_GO_TIME) if m['moved'] and len(t_dm) else None
  # what was actually sent (Toyota ACC_CONTROL 0x343): RELEASE_STANDSTILL over the last second of the hold, command and
  # PERMIT_BRAKING over the first 0.1 s after the step, and whether the PCM was in its standstill at the step
  acc = [((msg.logMonoTime - run.t0) / 1e9, c.dat) for msg in run.msgs if msg.which() == 'sendcan' for c in msg.sendcan if c.address == 0x343]
  if acc:
    t_acc = np.array([a[0] for a in acc])
    cmd = np.array([int.from_bytes(a[1][0:2], 'big', signed=True) * 0.001 for a in acc])
    pb = np.array([(a[1][3] >> 6) & 1 for a in acc])
    rs = np.array([(a[1][3] >> 7) & 1 for a in acc])
    h, g = (t_acc >= t_go - 1.) & (t_acc < t_go), (t_acc >= t_go) & (t_acc < t_go + 0.1)
    m['rs0_hold'] = float(np.mean(rs[h] == 0)) if h.any() else float('nan')
    m['cmd_go'] = float(cmd[g].mean()) if g.any() else float('nan')
    m['pb_go'] = float(pb[g].mean()) if g.any() else float('nan')
  m['pcm_standstill_at_go'] = bool(np.interp(t_go, t_cs, pcm_standstill.astype(float)) > 0.5)
  # a variant that holds in the PCM's own standstill (stop_go_maneuversd PCM_STANDSTILL_TAG) is meant to be there
  if pcm_standstill_ok and m.get('rs0_hold', 1.) < 0.8:
    m['invalid'] = 'variant not applied (RELEASE_STANDSTILL was not 0 in the hold)'
  elif kind == 'max brake' and ((m['pcm_standstill'] and not pcm_standstill_ok) or not m['hold_output'] < MAX_BRAKE_HOLD):
    m['invalid'] = 'hold was not at max brake' + (' (PCM in standstill)' if m['pcm_standstill'] else '')
  m['powertrain'] = run.powertrain_metrics()
  return m


def launch_html(m):
  def ms(x):
    return 'never' if x is None else f'+{x * 1000:.0f} ms'
  hold = f'hold: controls {m["hold_ctrl"]:+.2f}, output to the car {m["hold_output"]:+.2f} m/s^2' + (', PCM in standstill' if m['pcm_standstill'] else '')
  reach = 'positive' if m['target'] > 0 else 'back to 0'
  move = (f'accelerating (IMU) at <strong>+{m["t_accel"]:.2f} s</strong>, wheels moving at +{m["t_move"]:.2f} s' if m.get('t_accel') is not None
          else f'wheels moving at <strong>+{m["t_move"]:.2f} s</strong>') if m['moved'] else '<strong style="color: red">did not move</strong>'
  html = f'<h3 style="font-weight: normal">{hold}</h3>\n'
  html += f'<h3 style="font-weight: normal">after the step: controls {reach} {ms(m["t_ctrl"])}, output {reach} {ms(m["t_output"])}, {move}; ' + \
          f'speed after {LAUNCH_GO_TIME:g} s {m["v_end"]:.2f} m/s (ideal {m["v_ideal"]:.2f}), ' + \
          f'peak accel (IMU) {m["a_peak_imu"]:.2f} m/s^2, peak jerk (IMU) {m["jerk_peak_imu"]:.1f} m/s^3, ' + \
          f'peak aEgo (wheel speed, spikes when the wheels first register) {m["a_peak"]:.2f}</h3>\n'
  if 'cmd_go' in m:
    html += f'<h3 style="font-weight: normal">sent: RELEASE_STANDSTILL 0 for {m["rs0_hold"]:.0%} of the last second of the hold; ' + \
            f'first 0.1 s after the step: command {m["cmd_go"]:+.2f}, PERMIT_BRAKING {m["pb_go"]:.0%}' + \
            (', PCM in standstill at the step' if m['pcm_standstill_at_go'] else '') + '</h3>\n'
  if m.get('powertrain'):
    html += f'<h3 style="font-weight: normal">Powertrain: {powertrain.describe(m["powertrain"])}</h3>\n'
  return html


def band_rms(x, dt):
  """rms of x in each of NOISE_BANDS, from its Hann windowed spectrum (a plain window leaks the strong slow band into its neighbors)"""
  x = np.asarray(x, dtype=float) - np.mean(x)
  w = np.hanning(len(x))
  power = np.abs(np.fft.rfft(x * w)) ** 2 * 2 / (len(x) ** 2 * np.mean(w ** 2))
  freqs = np.fft.rfftfreq(len(x), dt)
  return [float(np.sqrt(power[(freqs >= 1 / hi) & (freqs < (1 / lo if lo > 0 else np.inf))].sum())) for lo, hi in NOISE_BANDS]


def to_plan_rate(y):
  """10 ms grid -> 50 ms (the plan's rate) by block means, so faster content doesn't alias into the bands"""
  n = len(y) // 5 * 5
  return np.asarray(y[:n]).reshape(-1, 5).mean(axis=1)


def band_label(lo, hi):
  return f'under {hi:g} s' if lo == 0 else f'{lo:g}-{hi:g} s'


def noise_metrics(run):
  """How much of the injected noise each signal follows (cross-correlation lag, gain and r^2), plus ride roughness"""
  t_plan, a_target = run.target()
  t_end = run.t_end
  dt = 0.01
  grid = time_grid(1.0, t_end)  # skip the first second
  x = held(t_plan, a_target, grid)
  x = x - x.mean()
  metrics = {'target_std': float(x.std()), 'target_band_rms': band_rms(to_plan_rate(x), 0.05), 'signals': {}}

  for label, which, getter, is_held in SIGNALS:
    t, y = run.series(which, getter)
    if len(t) < 20:
      continue
    yi = resample(t, y, grid, is_held)  # interpolating a held command would smear every 20 Hz step
    yi = yi - yi.mean()
    # interpolating halfway between samples averages away part of a measurement's noise, so take its std from the samples
    std = yi.std() if is_held else window(t, y, grid[0], grid[-1])[1].std()
    sig = {'std': float(std), 'band_rms': band_rms(to_plan_rate(yi), 0.05)}
    if metrics['target_std'] > 1e-4:
      lags = np.arange(int(MAX_NOISE_LAG / dt) + 1)
      corr = [np.corrcoef(x[:len(x) - k], yi[k:])[0, 1] for k in lags]
      k = int(np.nanargmax(corr))
      xs, ys = x[:len(x) - k], yi[k:]
      sig.update({'lag': k * dt if corr[k] >= MIN_NOISE_LAG_CORR else None, 'corr': float(corr[k]),
                  'gain': float(np.dot(xs, ys) / np.dot(xs, xs)), 'std_ratio': sig['std'] / metrics['target_std']})
    metrics['signals'][label] = sig

  t, a_ego = window(*run.series('carState', lambda m: m.aEgo), 1.0, t_end)
  if len(t) > 2:
    metrics['jerk_rms'] = float(np.sqrt(np.mean(np.gradient(smooth(t, a_ego), t) ** 2)))
  t, v = window(*run.series('carState', lambda m: m.vEgo), 1.0, t_end)
  metrics['speed_std'] = float(v.std()) if len(v) else float('nan')
  metrics['powertrain'] = run.powertrain_metrics()
  return metrics



def fmt(x, digits=2, scale=1.):
  if x is None or (isinstance(x, float) and math.isnan(x)):
    return ''
  return round(float(x) * scale, digits) if digits else int(round(float(x) * scale))


def run_html(metrics, noise):
  if noise:
    jerk = metrics.get("jerk_rms", float("nan"))
    html = f'<h3 style="font-weight: normal">aTarget std {metrics["target_std"]:.3f} m/s^2, aEgo jerk RMS {jerk:.2f} m/s^3, ' + \
           f'vEgo std {metrics["speed_std"]:.2f} m/s</h3>\n'
    rows = [[label, f"{s['std']:.3f}", fmt(s.get('std_ratio')), fmt(s.get('gain')), fmt(s.get('corr')), fmt(s.get('lag'), 0, 1000)]
            for label, s in metrics['signals'].items()]
    headers = ['signal', 'std (m/s^2)', 'std / aTarget std', 'gain', 'correlation', 'lag (ms)']
    band_rows = [['longitudinalPlan.aTarget'] + [f'{r:.4f}' for r in metrics['target_band_rms']]]
    band_rows += [[label] + [f'{r:.4f}' for r in s['band_rms']] for label, s in metrics['signals'].items()]
    band_html = '<h3 style="font-weight: normal">rms by band of periods (m/s^2)</h3>\n' + \
                tabulate(band_rows, headers=['signal'] + [band_label(*b) for b in NOISE_BANDS], tablefmt='html', numalign='left') + '\n'
  else:
    html = f'<h3 style="font-weight: normal">aEgo RMS error {metrics["rms_error"]:.2f} m/s^2 ' + \
           f'({metrics.get("rms_error_no_lag", float("nan")):.2f} with the lag removed), speed drift {metrics["speed_drift"]:+.2f} m/s'
    if 'edges' in metrics:
      e = metrics['edges']
      if e['edges']:
        html += f', aEgo rise time (10-90%) {e["rise_time"]:.2f}s, overshoot {e["overshoot"] * 100:.0f}% over {e["edges"]} edges'
    html += '</h3>\n'
    rows = [[label, f"{s['gain']:.2f}", fmt(s['lag'], 0, 1000), fmt(s['phase_deg'], 0), f"{s['offset']:+.2f}"] for label, s in metrics['signals'].items()]
    headers = ['signal vs aTarget (fundamental)', 'gain', 'lag (ms)', 'phase (deg)', 'offset (m/s^2)']
  html += tabulate(rows, headers=headers, tablefmt='html', numalign='left') + '\n'
  if noise:
    html += band_html
  if metrics.get('powertrain'):
    html += f'<h3 style="font-weight: normal">Powertrain: {powertrain.describe(metrics["powertrain"])}</h3>\n'
  return html


def plot_run(run, CP):
  t_cc, cc = run.series('carControl', lambda m: m.actuators.accel)
  t_co, co = run.series('carOutput', lambda m: m.actuatorsOutput.accel)
  t_lp, lp = run.target()
  t_cs, a_ego = run.series('carState', lambda m: m.aEgo)
  t_dm, dm = run.series('deviceMotion', lambda m: m.accelerationDevice.x)
  _, v_ego = run.series('carState', lambda m: m.vEgo)
  _, long_active = run.series('carControl', lambda m: m.longActive)
  _, should_stop = run.series('longitudinalPlan', lambda m: m.shouldStop)
  _, gas = run.series('carState', lambda m: m.gasPressed)
  _, brake = run.series('carState', lambda m: m.brakePressed)
  pt = run.powertrain
  show_rpm = pt is not None and len(pt.engine_rpm) > 0
  # gear on cars with a stepped transmission, else whether the engine runs on hybrids
  show_gear = pt is not None and pt.has_gear
  show_engine_on = pt is not None and not show_gear and pt.has_engine_stops
  ratios = [5, 3, 1, 1] + ([3] if show_rpm else []) + ([2] if show_gear or show_engine_on else [])

  plt.rcParams['font.size'] = 40
  fig = plt.figure(figsize=(30, 26 + 6 * (len(ratios) - 4)))
  ax = fig.subplots(len(ratios), 1, sharex=True, gridspec_kw={'height_ratios': ratios})
  ax[0].grid(linewidth=4)
  ax[0].plot(t_cc, cc, label='carControl.actuators.accel', linewidth=6)
  ax[0].plot(t_co, co, label='carOutput.actuatorsOutput.accel', linewidth=6)
  ax[0].plot(t_lp, lp, label='longitudinalPlan.aTarget', linewidth=6)
  ax[0].plot(t_cs, a_ego, label='carState.aEgo', linewidth=6)
  ax[0].plot(t_dm, dm, label='deviceMotion.accelerationDevice.x', linewidth=6)
  ax[0].set_ylabel('Acceleration (m/s^2)')
  ax[0].legend(prop={'size': 30})
  ax[1].grid(linewidth=4)
  ax[1].plot(t_cs, v_ego, 'g', label='vEgo', linewidth=6)
  ax[1].set_ylabel('Velocity (m/s)')
  ax[1].legend()
  ax[2].plot(t_cc, long_active, label='longActive', linewidth=6)
  ax[2].plot(t_lp, should_stop, label='shouldStop', linewidth=6)
  ax[3].plot(t_cs, gas, label='gasPressed', linewidth=6)
  ax[3].plot(t_cs, brake, label='brakePressed', linewidth=6)
  for i in (2, 3):
    ax[i].set_yticks([0, 1], minor=False)
    ax[i].set_ylim(-1, 2)
    ax[i].legend()
  i = 4
  if show_rpm:
    ax[i].grid(linewidth=4)
    ax[i].plot(pt.t_engine, pt.engine_rpm, 'r', label='engine rpm', linewidth=6)
    if len(pt.turbine_rpm):
      ax[i].plot(pt.t_transmission, pt.turbine_rpm, color='tab:purple', label='turbine rpm', linewidth=6)
    ax[i].set_ylabel('rpm')
    ax[i].legend()
    i += 1
  if show_gear:
    ax[i].grid(linewidth=4)
    ax[i].step(pt.t_transmission, pt.gear, where='post', color='k', label='gear', linewidth=6)
    ax[i].set_yticks(range(int(pt.gear.min()), int(pt.gear.max()) + 1))
    ax[i].set_ylim(pt.gear.min() - 0.5, pt.gear.max() + 0.5)
    ax[i].set_ylabel('gear')
    ax[i].legend()
  elif show_engine_on:
    ax[i].step(pt.t_engine, pt.engine_running, where='post', color='k', label='engine running', linewidth=6)
    ax[i].set_yticks([0, 1], minor=False)
    ax[i].set_ylim(-1, 2)
    ax[i].legend()
  ax[-1].set_xlabel('Time (s)')
  fig.tight_layout()
  buffer = io.BytesIO()
  fig.savefig(buffer, format='webp')
  plt.close(fig)
  return f"<img src='data:image/webp;base64,{base64.b64encode(buffer.getvalue()).decode()}' style='width:100%; max-width:800px;'>\n"


def mean_of(results, *path):
  """Mean of results[i][path[0]][path[1]]..., skipping results without it"""
  vals = []
  for r in results:
    try:
      v = r
      for key in path:
        v = v[key]
    except KeyError:
      continue
    if v is not None and not (isinstance(v, float) and math.isnan(v)):
      vals.append(v)
  return float(np.mean(vals)) if vals else None


POWERTRAIN_COLUMNS = (
  # (header, metric, digits, scale)
  ('engine rpm peak to peak', 'rpm_peak_to_peak', 0, 1.),
  ('max rpm rise (rpm/s)', 'rpm_max_rise', 0, 1.),
  ('downshifts', 'downshifts', 1, 1.),
  ('upshifts', 'upshifts', 1, 1.),
  ('engine on (%)', 'engine_on', 0, 100.),
)


def powertrain_columns(rows_results):
  """Headers and a function giving each row's cells, for the powertrain metrics any of these results have"""
  present = [c for c in POWERTRAIN_COLUMNS if any(c[1] in r.get('powertrain', {}) for rs in rows_results for r in rs)]
  has_gears = any('gears' in r.get('powertrain', {}) for rs in rows_results for r in rs)

  def cells(rs):
    row = [fmt(mean_of(rs, 'powertrain', key), digits, scale) for _, key, digits, scale in present]
    if has_gears:
      row.append(', '.join(str(g) for g in sorted({g for r in rs for g in r.get('powertrain', {}).get('gears', [])})))
    return row
  return [c[0] for c in present] + (['gears used'] if has_gears else []), cells


def summary_tables(maneuvers, results):
  html = ["<h2>Summary</h2>\n",
          "<p>Only completed runs count. Periodic runs are fitted at their fundamental over all but the first cycle: gain is signal / aTarget " +
          "amplitude, lag is how far the signal trails aTarget, a negative offset or speed drift means the car couldn't produce the positive half. " +
          "Noise runs compare each signal to the injected noise: gain and correlation at the best lag, and the noise baseline run shows the " +
          "sensor noise floor with nothing injected.</p>\n"]

  periodic = [(d, runs) for d, runs in maneuvers if PERIODIC_RE.match(d)]
  if periodic:
    cols = ['maneuver', 'runs']
    for label in SUMMARY_SIGNALS:
      cols += [f'{label} gain', f'{label} lag (ms)']
    cols += ['aEgo offset', 'aEgo RMS error', 'RMS error, lag removed', 'speed drift (m/s)', 'rise time (s)', 'overshoot (%)']
    pt_cols, pt_cells = powertrain_columns([results[d] for d, _ in periodic])
    cols += pt_cols
    table = []
    for d, runs in periodic:
      rs = results[d]
      row = [d, f'{len(rs)}/{len(runs)}']
      for label in SUMMARY_SIGNALS:
        row += [fmt(mean_of(rs, 'signals', label, 'gain')), fmt(mean_of(rs, 'signals', label, 'lag'), 0, 1000)]
      row += [fmt(mean_of(rs, 'signals', 'aEgo', 'offset')), fmt(mean_of(rs, 'rms_error')),
              fmt(mean_of(rs, 'rms_error_no_lag')), fmt(mean_of(rs, 'speed_drift')),
              fmt(mean_of(rs, 'edges', 'rise_time')), fmt(mean_of(rs, 'edges', 'overshoot'), 0, 100)]
      table.append(row + pt_cells(rs))
    html.append("<h3>Sine, triangle and square waves</h3>\n" + tabulate(table, headers=cols, tablefmt='html', numalign='left') + '\n')

  noise = [(d, runs) for d, runs in maneuvers if NOISE_RE.match(d)]
  if noise:
    cols = ['maneuver', 'runs', 'aTarget std']
    for label in SUMMARY_SIGNALS:
      cols += [f'{label} std', f'{label} gain', f'{label} corr', f'{label} lag (ms)']
    cols += ['aEgo jerk RMS (m/s^3)', 'vEgo std (m/s)']
    pt_cols, pt_cells = powertrain_columns([results[d] for d, _ in noise])
    cols += pt_cols
    table = []
    for d, runs in noise:
      rs = results[d]
      row = [d, f'{len(rs)}/{len(runs)}', fmt(mean_of(rs, 'target_std'), 3)]
      for label in SUMMARY_SIGNALS:
        row += [fmt(mean_of(rs, 'signals', label, 'std'), 3), fmt(mean_of(rs, 'signals', label, 'gain')),
                fmt(mean_of(rs, 'signals', label, 'corr')), fmt(mean_of(rs, 'signals', label, 'lag'), 0, 1000)]
      row += [fmt(mean_of(rs, 'jerk_rms')), fmt(mean_of(rs, 'speed_std'))]
      table.append(row + pt_cells(rs))
    html.append("<h3>Random noise</h3>\n" + tabulate(table, headers=cols, tablefmt='html', numalign='left') + '\n')

  launches = [(d, runs) for d, runs in maneuvers if LAUNCH_RE.match(d)]
  if launches:
    cols = ['maneuver', 'valid runs', 'did not move', 'hold output (m/s^2)', 'controls reach (ms)', 'output reach (ms)',
            'accelerating, IMU (s)', 'wheels moving (s)', 'speed after 3 s', 'ideal', 'peak accel, IMU', 'peak jerk, IMU', 'peak aEgo', 'peak jerk, aEgo',
            'sent: RS=0 in hold', 'sent: cmd at go', 'sent: PB at go']
    pt_cols, pt_cells = powertrain_columns([results[d] for d, _ in launches])
    cols += pt_cols
    table = []
    for d, runs in launches:
      rs = results[d]
      stuck = sum(not r['moved'] for r in rs)
      row = [d, f'{len(rs)}/{len(runs)}', f'<strong style="color: red">{stuck}</strong>' if stuck and float(LAUNCH_RE.match(d)['target']) > 0 else stuck,
             fmt(mean_of(rs, 'hold_output')), fmt(mean_of(rs, 't_ctrl'), 0, 1000), fmt(mean_of(rs, 't_output'), 0, 1000),
             fmt(mean_of(rs, 't_accel')), fmt(mean_of(rs, 't_move')), fmt(mean_of(rs, 'v_end')), fmt(mean_of(rs, 'v_ideal')),
             fmt(mean_of(rs, 'a_peak_imu')), fmt(mean_of(rs, 'jerk_peak_imu'), 1), fmt(mean_of(rs, 'a_peak')), fmt(mean_of(rs, 'jerk_peak'), 1),
             fmt(mean_of(rs, 'rs0_hold')), fmt(mean_of(rs, 'cmd_go')), fmt(mean_of(rs, 'pb_go'))]
      table.append(row + pt_cells(rs))
    html.append("<h3>Stop and go launches</h3>\n<p>Controls / output reach: time from the aTarget step until the accel controls send, and " +
                "the accel sent to the car, turns positive (or back to 0 for a 0 launch). Accelerating, IMU: until deviceMotion acceleration " +
                f"passes {LAUNCH_MOVE_A:g} m/s^2 (the wheel-speed sensors read 0 below ~0.07 m/s, and aEgo spikes when they first register, so " +
                "peak accel and jerk are also from the IMU; the aEgo columns are kept for comparison). " +
                "Wheels moving: until vEgo passes 0.1 m/s; a launch that " +
                f"doesn't move within {LAUNCH_GO_TIME:g} s counts under 'did not move'. Max brake runs where the PCM was in standstill, or the " +
                "car wasn't sent max braking, are invalid.</p>\n" + tabulate(table, headers=cols, tablefmt='html', numalign='left') + '\n')
  return html


def run_completed(msgs):
  return any(m.alertDebug.alertText1 == 'Complete' for m in msgs if m.which() == 'alertDebug')


def report(platform, route, _description, CP, ID, maneuvers, open_browser=True):
  output_path = Path(__file__).resolve().parent / "highway_reports"
  output_fn = output_path / f"{platform}_{route.replace('/', '_')}.html"
  output_path.mkdir(exist_ok=True)
  results = defaultdict(list)

  builder = [
    "<style>summary { cursor: pointer; }\n td, th { padding: 8px; } </style>\n",
    "<h1>Highway maneuver report</h1>\n",
    f"<h3>{platform}</h3>\n",
    f"<h3>{route}</h3>\n",
    f"<h3>{ID.gitCommit}, {ID.gitBranch}, {ID.gitRemote}</h3>\n",
  ]
  if _description is not None:
    builder.append(f"<h3>Description: {_description}</h3>\n")
  builder.append(f"<details><summary><h3 style='display: inline-block;'>CarParams</h3></summary><pre>{format_car_params(CP)}</pre></details>\n")
  builder.append('{ summary }')

  for description, runs in maneuvers:
    print(f'plotting maneuver: {description}, runs: {len(runs)}')
    builder.append("<div style='border-top: 1px solid #000; margin: 20px 0;'></div>\n")
    builder.append(f"<h2>{description}</h2>\n")
    periodic, noise, launch = PERIODIC_RE.match(description), NOISE_RE.match(description), LAUNCH_RE.match(description)
    for i, msgs in enumerate(runs):
      completed = run_completed(msgs)
      run = Run(msgs)
      run.powertrain = powertrain.decode(msgs, CP, run.t0)
      _, long_active = run.series('carControl', lambda m: m.longActive)

      if periodic:
        metrics = periodic_metrics(run, float(periodic['period']), periodic['kind'])
      elif noise:
        metrics = noise_metrics(run)
      elif launch:
        metrics = launch_metrics(run, float(launch['target']), launch['kind'], pcm_standstill_ok='(pcm standstill)' in description)
      else:
        metrics = None

      invalid = 'disengaged' if not np.all(long_active) else (metrics or {}).get('invalid')
      valid = completed and not invalid
      title = f'Run #{i + 1}' + ('' if valid else ' <span style="color: red">(aborted, repeated later)</span>' if not completed
                                 else f' <span style="color: red">(invalid: {invalid})</span>')
      builder.append(f"<details {'open' if valid else ''}><summary><h3 style='display: inline-block;'>{title}</h3></summary>\n")
      if metrics is not None:
        builder.append(launch_html(metrics) if launch else run_html(metrics, noise is not None))
        if valid:
          results[description].append(metrics)

      pitches = [math.degrees(m.carControl.orientationNED[1]) for m in msgs if m.which() == 'carControl' and len(m.carControl.orientationNED) == 3]
      if pitches:
        builder.append(f'<h3 style="font-weight: normal">Average pitch: <strong>{sum(pitches) / len(pitches):0.2f} degrees</strong></h3>')
      builder.append(plot_run(run, CP))
      builder.append("</details>\n")

  idx = builder.index('{ summary }')
  builder[idx:idx + 1] = summary_tables(maneuvers, results)

  with open(output_fn, "w") as f:
    f.write(''.join(builder))
  print(f"\nOpening report: {output_fn}\n")
  if open_browser:
    webbrowser.open_new_tab(str(output_fn))
  return output_fn, results


def split_maneuvers(lr) -> list[tuple[str, list[list]]]:
  """Group messages into runs: a run starts at the first 'Active' alert and ends after 'Complete', or where it was aborted"""
  maneuvers: list[tuple[str, list[list]]] = []
  index: dict[str, int] = {}
  active_prev = False
  text1_prev, description_prev = '', None
  for msg in lr:
    if msg.which() == 'alertDebug':
      text1, description = msg.alertDebug.alertText1, msg.alertDebug.alertText2
      active = text1.startswith('Active') or text1 == 'Complete'
      # a run can follow the last one's 'Complete' directly (a stop and go launch that starts stopped)
      new_run = active and (not active_prev or description != description_prev or (text1_prev == 'Complete' and text1.startswith('Active')))
      text1_prev, description_prev = text1, description
      if new_run:
        if description not in index:
          index[description] = len(maneuvers)
          maneuvers.append((description, []))
        maneuvers[index[description]][1].append([])
        current = maneuvers[index[description]][1][-1]
      active_prev = active
    if active_prev:
      current.append(msg)
  return maneuvers


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='Generate highway maneuver report from route')
  parser.add_argument('route', type=str, help='Route name (e.g. 00000000--5f742174be)')
  parser.add_argument('description', type=str, nargs='?')
  args = parser.parse_args()

  if '/' in args.route or '|' in args.route:
    lr = LogReader(args.route, only_union_types=True)
  else:
    segs = [seg for seg in os.listdir(Paths.log_root()) if args.route in seg]
    lr = LogReader([os.path.join(Paths.log_root(), seg, 'rlog.zst') for seg in segs], only_union_types=True)

  CP = lr.first('carParams')
  ID = lr.first('initData')
  print('processing report for', CP.carFingerprint)
  report(CP.carFingerprint, args.route, args.description, CP, ID, split_maneuvers(lr))
