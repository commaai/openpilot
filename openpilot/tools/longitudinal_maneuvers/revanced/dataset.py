"""Synchronize by monotonic publication time. Only the supervision/filtering side uses future data."""
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_MDL


def clean_window(stream, bad, times, before, after, max_gap):
  clock = stream[:, 0]
  if not np.all(np.diff(clock) > 0):
    raise ValueError("Nonmonotonic log")
  start = clock.searchsorted(times - before, side='right') - 1
  end = clock.searchsorted(times + after)
  covered = (start >= 0) & (end < len(clock))
  invalid = np.r_[0, np.cumsum(bad | (np.diff(clock, prepend=clock[0]) > max_gap))]
  return covered & (invalid[end.clip(max=len(clock)-1) + 1] == invalid[start.clip(min=0)])


def load(directory, signal=None):
  paths = sorted(Path(directory).glob('[0-9][0-9][0-9][0-9].npz'))
  if [int(p.stem) for p in paths] != list(range(len(paths))):
    raise ValueError("Missing segments")
  streams = {}
  delays, commits = set(), set()
  for path in paths:
    with np.load(path) as data:
      for key in ('model', 'car', 'control', 'state', 'motion', 'inputs'):
        streams.setdefault(key, []).append(data[key])
      if np.isfinite(data['delay']):
        delays.add(float(data['delay']))
      commits.add(str(data['commit']))
  if len(delays) != 1 or len(commits) != 1:
    raise ValueError((delays, commits))
  delay = delays.pop()
  print(len(paths), 'segments', commits.pop(), 'actuator delay', delay)
  model, car, control, state, motion, inputs = (np.vstack(group) for group in streams.values())
  times = model[:, 0]
  manual = np.ones(len(times), dtype=bool)
  for stream in (control, state):
    manual &= clean_window(stream, stream[:, 1].astype(bool), times, 2., 2., 0.05)
  usable = manual & clean_window(car, car[:, 4] == 0, times, 1.1, 2., 0.05)
  valid = (model[:, 1] == 1) & (model[:, 2] == 0) & np.isfinite(inputs).all(axis=1)
  usable &= clean_window(model, ~valid, times, 1.15, 0., 1.7 * DT_MDL)
  usable &= clean_window(motion, motion[:, 2] == 0, times, 1., 2., 0.1)

  # Exclude unobserved intent based on lateral mismatch, never on longitudinal prediction error.
  heading = np.cumsum(np.diff(motion[:, 0], prepend=motion[0, 0]) * motion[:, 1])
  captured = model[:, 7]
  actual = np.interp(captured + 1.5, motion[:, 0], heading) - np.interp(captured, motion[:, 0], heading)
  mismatch = np.abs(actual - model[:, 4]) > np.deg2rad(4.)
  aligned = usable & clean_window(car, car[:, 3] == 1, times, 2., 3., 0.05)
  aligned &= clean_window(model, mismatch | (model[:, 3] != 0), times, 1.5, 0.5, 1.7 * DT_MDL)
  print('frames total / manual / usable / aligned', len(times), manual.sum(), usable.sum(), aligned.sum(),
        'heading correlation', np.corrcoef(actual[usable], model[usable, 4])[0, 1])
  horizons = np.array([delay, 0.35, 0.55, 1.0])
  shared = {
    "time": times - car[0, 0], "action": inputs[:, 0], "actual_yaw": actual, "captured": captured,
    "lead": model[:, 5], "distance": model[:, 6], "horizons": horizons,
  }
  if signal is not None:
    clock, velocity, acceleration = signal
    usable &= (times >= clock[0]) & (times + horizons.max() <= clock[-1])
    aligned &= usable
    return inputs, {
      **shared, "clock": times, "segment": np.repeat(np.arange(len(paths)), [len(group) for group in streams["model"]]),
      "targets": np.interp(times[:, None] + horizons, clock, acceleration), "speed": np.interp(times + delay, clock, velocity),
      "ego_speed": np.interp(times, clock, velocity), "logged_speed": np.interp(times, car[:, 0], car[:, 2]),
      "present": np.interp(times, clock, acceleration),
      "aligned": aligned, "usable": usable,
    }
  if not np.isfinite(car[:, 1]).all():
    raise ValueError('Missing legacy targets. Use train_wheel.py with the wheel archive.')
  targets = np.interp(times[:, None] + horizons, car[:, 0], car[:, 1])
  speed = np.interp(times + delay, car[:, 0], car[:, 2])
  present = car[car[:, 0].searchsorted(times, side='right') - 1, 1]
  return inputs, {
    **shared, "targets": targets, "speed": speed, "ego_speed": np.interp(times, car[:, 0], car[:, 2]),
    "present": present,
    "aligned": aligned, "usable": usable,
  }
