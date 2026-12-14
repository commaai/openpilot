"""Event-balanced evaluation. Event definitions never enter the predictor."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.common.realtime import DT_MDL


def runs(mask):
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return edges.reshape(-1, 2)


def events(data):
  target = data['targets'][:, 0]
  speed = data['speed']
  lead = data['lead']
  folds = data['folds']

  def valid(start, end):
    return start >= 0 and end <= len(speed) and folds[start] >= 0 and np.all(folds[start:end] == folds[start])

  def blocks(mask, seconds):
    for start, end in runs(mask):
      if end - start >= round(seconds / DT_MDL):
        yield start, end

  for start, end in blocks(speed < 0.12, 0.5):
    if valid(start-80, start+4) and speed[start-80] > 2.:
      yield 'stop with lead' if np.median(lead[start-40:start]) > 0.5 else 'stop without lead', start-80, start
      yield 'final second', start-20, start
    if valid(end-10, end+40) and speed[end+39] > 1.:
      yield 'launch', end, end+40
    if valid(start, end) and end-start > 60:
      yield 'stationary', start+10, end-10

  # Smooth the label only for detecting events. Scores use the original target.
  accel = np.convolve(target, np.ones(7)/7, mode='same')
  for direction, name in [(-1, 'brake onset'), (1, 'gas onset')]:
    for start, _ in blocks(direction * accel > 0.4, 0.5):
      if valid(start-40, start+40) and np.max(direction * accel[start-30:start-10]) < 0.4:
        yield name, start-10, start+20
        if direction == 1 and np.min(accel[start-40:start]) < -0.4:
          yield 'brake to gas', start-10, start+20
        if direction == -1 and np.median(lead[start:start+20]) > 0.5:
          yield 'lead brake onset', start-10, start+20
  for start, end in blocks(accel < -0.7, 0.8):
    if valid(start, end+20):
      yield 'strong braking', start, end
      yield 'brake release', end-5, end+20
  for start, end in blocks((abs(accel) < 0.15) & (speed > 2), 1.):
    if valid(start, end):
      yield 'near-zero accel', start, end
  for start, end in blocks(speed < 2.5, 0.5):
    if valid(start-40, end+40) and speed[start-40] > 3. and speed[end+39] > 3. and np.min(speed[start:end]) > 0.12:
      yield 'rolling slowdown', start-40, end+40


def report(data, signals):
  target = data['targets'][:, 0]
  aligned = data['aligned']
  errors = abs(np.column_stack(list(signals.values())) - target[:, None])
  print('m/s²', *signals)
  for name, metric in [('mean', np.mean), ('median', np.median), ('p95', lambda x, axis: np.quantile(x, 0.95, axis=axis))]:
    print(name, metric(errors[aligned], axis=0).round(3))
  if 'raw' in data:
    print('fraction beyond acceleration bounds', np.mean(data['raw'][aligned, 0] != data['predictions'][aligned, 0]))
  print('per-horizon mean absolute error', np.mean(abs(data['predictions'][aligned] - data['targets'][aligned]), axis=0))
  for fold in np.unique(data['folds'][aligned]):
    print('fold', fold, errors[data['folds'] == fold].mean(axis=0).round(3))
  if 'desire' in data:
    mask = data['desire'] > 0
    if mask.any():
      print('replayed frames', mask.sum(), 'logged action, injected action and fit mean absolute error',
            np.mean(abs(np.column_stack((data['action'], data['injected_action'], signals['fit']))[mask] - target[mask, None]), axis=0))
  groups = {}
  for name, start, end in events(data):
    groups.setdefault(name, []).append(np.median(errors[start:end], axis=0))
  for name, group in groups.items():
    print(name, len(group), np.median(group, axis=0).round(3))

  # Integrated acceleration error on uninterrupted windows, with the human's observations held fixed.
  for span in (1., 3., 5.):
    count = round(span / DT_MDL)
    starts = np.arange(0, len(target) - count, count)
    windows = starts[:, None] + np.arange(count)
    valid = aligned[windows].all(axis=1) & (data['folds'][starts] == data['folds'][starts+count-1])
    residual = np.column_stack(list(signals.values())) - target[:, None]
    drift = residual[windows[valid]].sum(axis=1) * DT_MDL
    print(span, 's median absolute speed error (m/s)', np.median(abs(drift), axis=0).round(3))

  for name, signal in signals.items():
    same = aligned[1:] & (np.diff(data['folds']) == 0)
    jerk = abs(np.diff(signal)[same]) / DT_MDL
    print(name, 'mean/p99 |jerk|', np.round([jerk.mean(), np.quantile(jerk, 0.99)], 3))
    for label, mask in [('gas while braking', (target < -0.4) & (signal > 0.2)),
                        ('braking while accelerating', (target > 0.4) & (signal < -0.2)),
                        ('gas at rest', (data['speed'] < 0.1) & (signal > 0.2))]:
      intervals = runs(aligned & mask)
      longest = sorted(intervals, key=lambda pair: pair[0]-pair[1])[:3]
      print(label, int((aligned & mask).sum()), 'frames, longest (time, duration)',
            [(round(float(data['time'][start]), 2), round((int(end)-int(start))*DT_MDL, 2)) for start, end in longest])
    for label, sign in [('brake onset', -1), ('gas onset', 1)]:
      offsets = []
      misses = 0
      for event, start, _ in events(data):
        if event == label:
          center = start + 10
          window = sign * signal[center-30:center+31] > 0.4
          crossings = [left-30 for left, right in runs(window) if right-left >= 4 and left > 0]
          if crossings:
            offsets.append(min(crossings, key=abs) * DT_MDL)
          else:
            misses += 1
      if offsets:
        print(label, len(offsets), 'matched,', misses, 'unmatched, signed/absolute median seconds',
              np.round([np.median(offsets), np.median(np.abs(offsets))], 3))


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('file', type=Path)
  args = parser.parse_args()
  with np.load(args.file) as archive:
    data = dict(archive)
  report(data, {'present': data['present'], 'action': data['action'], 'plan-long': data['baseline'], 'fit': data['predictions'][:, 0]})
