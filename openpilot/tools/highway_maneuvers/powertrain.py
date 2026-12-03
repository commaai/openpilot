"""Engine rpm, gear and turbine speed decoded from the raw CAN in a log, for cars where carState doesn't carry them.

Toyota:
  ENGINE_RPM (0x1c4): engine rpm, and whether the engine runs (hybrids switch it off). Every Toyota sends it.
  ECT1F03 (0x1d0, transmission): turbine (input shaft) rpm and the commanded gear, SFTOUT + 1. Non-hybrids only.
    Checked on a 2023 RAV4 and a 2021 Camry, where every gear's turbine rpm / speed matches the 8 speed's ratios.
"""
from dataclasses import dataclass, field

import numpy as np

from opendbc.can import CANParser

TOYOTA_TRANSMISSION_DBC = 'toyota_2017_ref_pt'
ENGINE_RPM_ADDR = 0x1c4
TRANSMISSION_ADDR = 0x1d0
RPM_RATE_SMOOTH = 0.25  # s, rpm steps are coarse, smooth before differentiating
ENGINE_START_GRACE = 1.5  # s, a hybrid's engine flaring from 0 to idle isn't counted as an rpm swing
ENGINE_STOP_GRACE = 1.0  # s, nor is it spinning down to stop


@dataclass
class Powertrain:
  """Series on the run's time base (seconds). Missing signals are empty arrays."""
  t_engine: np.ndarray = field(default_factory=lambda: np.array([]))
  engine_rpm: np.ndarray = field(default_factory=lambda: np.array([]))
  engine_running: np.ndarray = field(default_factory=lambda: np.array([]))
  t_transmission: np.ndarray = field(default_factory=lambda: np.array([]))
  turbine_rpm: np.ndarray = field(default_factory=lambda: np.array([]))
  gear: np.ndarray = field(default_factory=lambda: np.array([]))

  @property
  def has_gear(self) -> bool:
    return len(self.gear) > 0

  @property
  def has_engine_stops(self) -> bool:
    return len(self.engine_running) > 0 and not np.all(self.engine_running)


def _toyota_pt_dbc(CP) -> str | None:
  from opendbc.car import Bus
  from opendbc.car.toyota.values import DBC
  try:
    return DBC[CP.carFingerprint][Bus.pt]
  except KeyError:
    return None


def decode(msgs, CP, t0: int) -> Powertrain | None:
  """t0: logMonoTime the run's times are relative to. None if the brand isn't supported or nothing was decoded"""
  if CP.brand != 'toyota':
    return None
  pt_dbc = _toyota_pt_dbc(CP)
  if pt_dbc is None:
    return None

  # nan frequency: don't check liveness, a car that doesn't send a message just leaves it out
  engine = CANParser(pt_dbc, [('ENGINE_RPM', float('nan'))], 0)
  transmission = CANParser(TOYOTA_TRANSMISSION_DBC, [('ECT1F03', float('nan'))], 0)
  t_eng, rpm, running, t_tr, turbine, gear = [], [], [], [], [], []
  for m in msgs:
    if m.which() != 'can':
      continue
    frames = [(c.address, c.dat, c.src) for c in m.can]
    addrs = {a for a, _, src in frames if src == 0}
    t = (m.logMonoTime - t0) / 1e9
    if ENGINE_RPM_ADDR in addrs:
      engine.update([(m.logMonoTime, frames)])
      t_eng.append(t)
      rpm.append(engine.vl['ENGINE_RPM']['RPM'])
      running.append(bool(engine.vl['ENGINE_RPM']['ENGINE_RUNNING']))
    if TRANSMISSION_ADDR in addrs:
      transmission.update([(m.logMonoTime, frames)])
      t_tr.append(t)
      turbine.append(transmission.vl['ECT1F03']['NT'])
      gear.append(transmission.vl['ECT1F03']['SFTOUT'] + 1)

  if not t_eng and not t_tr:
    return None
  return Powertrain(np.array(t_eng), np.array(rpm), np.array(running, dtype=bool), np.array(t_tr), np.array(turbine), np.array(gear))


def _window(t, y, t_start, t_end):
  mask = (t >= t_start) & (t <= t_end)
  return t[mask], y[mask]


def metrics(pt: Powertrain, t_start: float, t_end: float) -> dict:
  out: dict = {}
  t, rpm = _window(pt.t_engine, pt.engine_rpm, t_start, t_end)
  if len(t) > 3:
    n = max(int(round(RPM_RATE_SMOOTH / float(np.median(np.diff(t))))), 1)
    rate = np.convolve(np.gradient(rpm, t), np.ones(n) / n, mode='same')
    counted = np.ones(len(t), dtype=bool)
    if pt.has_engine_stops:
      _, running = _window(pt.t_engine, pt.engine_running, t_start, t_end)
      starts = t[1:][running[1:] & ~running[:-1]]
      stops = t[1:][~running[1:] & running[:-1]]
      out['engine_on'] = float(np.mean(running))
      out['engine_starts'] = len(starts)
      # only while the engine runs, and not while it flares up after a start or spins down to stop
      since_start = t[:, None] - starts[None, :]
      until_stop = stops[None, :] - t[:, None]
      counted = running & ~np.any((since_start >= -RPM_RATE_SMOOTH) & (since_start < ENGINE_START_GRACE), axis=1) & \
                ~np.any((until_stop >= -RPM_RATE_SMOOTH) & (until_stop < ENGINE_STOP_GRACE), axis=1)
    if counted.any():
      out['rpm_peak_to_peak'] = float(np.ptp(rpm[counted]))
      out['rpm_max_rise'] = float(rate[counted].max())
      out['rpm_max_fall'] = float(-rate[counted].min())
  _, gear = _window(pt.t_transmission, pt.gear, t_start, t_end)
  if len(gear) > 1:
    steps = np.diff(gear)
    out['downshifts'] = int(np.sum(steps < 0))
    out['upshifts'] = int(np.sum(steps > 0))
    out['gears'] = sorted({int(g) for g in gear})
  return out


def describe(m: dict) -> str:
  parts = []
  if 'rpm_peak_to_peak' in m:
    parts.append(f"engine {m['rpm_peak_to_peak']:.0f} rpm peak to peak, max rise {m['rpm_max_rise']:.0f} rpm/s, max fall {m['rpm_max_fall']:.0f} rpm/s")
  if 'gears' in m:
    gears = ', '.join(str(g) for g in m['gears'])
    parts.append(f"{m['downshifts']} downshifts and {m['upshifts']} upshifts, gears used: {gears}")
  if 'engine_on' in m:
    parts.append(f"engine on {m['engine_on'] * 100:.0f}% of the run, {m['engine_starts']} starts")
  return '; '.join(parts)
