"""Fit the Model Y steering correction with held-out contiguous sections and paired camera replays."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import get_lane_center_curvature
from openpilot.selfdrive.modeld.constants import ModelConstants as MC
from openpilot.tools.longitudinal_maneuvers.revanced.lateral import EDGE_END, LEAD_END, NOMINAL, design, normalize, predict, scale
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import splits

TARGET_DELAY = .2
REGULARIZATION = (.007, .005, 20., 200.)
CHANGE_WEIGHT = 2.


def fit(parts, target, consecutive):
  # Center only the reflection-invariant features so left and right remain exact mirrors.
  matrix = np.column_stack(parts)
  center = np.zeros(matrix.shape[1], np.float32)
  center[-parts[-1].shape[1]:] = parts[-1].mean(axis=0, dtype=np.float64)
  spread = np.maximum(np.sqrt(np.mean((matrix - center)**2, axis=0, dtype=np.float64)), 1.e-4).astype(np.float32)
  x = normalize(parts, center, spread)
  penalty = np.repeat(REGULARIZATION, [p.shape[1] for p in parts])
  penalty[:18] *= .1  # Give the action and near-term plan the most freedom.
  residual = target.astype(np.float32) - parts[0][:, NOMINAL]
  # Match changes as well as levels. Never difference across a gap, held-out block or replay boundary.
  delta = np.diff(x, axis=0)[consecutive]
  lhs = np.diag(penalty * len(x)) + CHANGE_WEIGHT * (delta.T @ delta)
  rhs = CHANGE_WEIGHT * (delta.T @ np.diff(residual)[consecutive])
  weight = np.ones(len(x), np.float32)
  for _ in range(3):
    weighted = x * weight[:, None]
    coeff = np.linalg.solve(x.T @ weighted + lhs, weighted.T @ residual + rhs).astype(np.float32)
    error = np.abs(x @ coeff - residual)
    weight = np.minimum(1., .18 / np.maximum(error, 1.e-4))
  return {'center': center, 'spread': spread, 'coeff': coeff}


def lane_correction(inputs, speeds, commands):
  # Use each replay's own history, including its warm-up, for the branch lane offset.
  lane = FirstOrderFilter(0., .5, DT_MDL)
  knots = MC.IDX_N
  left, right = LEAD_END + 2 * knots, LEAD_END + 4 * knots
  result = np.empty(len(inputs))
  for i, (row, speed, command) in enumerate(zip(inputs, speeds, commands, strict=True)):
    center = 0. if command in (3, 4) else get_lane_center_curvature(
      float(speed), row[3:3+knots], row[3+knots:3+2*knots], MC.X_IDXS, row[left:left+knots], row[right:right+knots],
      row[EDGE_END+1], row[EDGE_END+2])
    result[i] = lane.update(center)
  return result


def samples(archive, work, route, intent, speed):
  chunks, car, clock = [], [], []
  for path in sorted((archive / 'logs').glob('[0-9][0-9][0-9][0-9].npz')):
    with np.load(path) as data:
      chunks.append(data['inputs'])
      car.append(data['car'][:, [0, 2]])
      clock.append(data['model'][:, 0])
  np.testing.assert_array_equal(np.concatenate(clock), route['clock'])
  logged = np.vstack(chunks)
  del chunks
  original = design(logged, speed)
  parts = tuple(p.copy() for p in original)
  correction = lane_correction(logged, speed, np.zeros(len(speed)))
  logged_correction = correction.copy()
  for segment in np.unique(intent['segment']):
    if segment < 0:
      continue
    selected = np.flatnonzero(intent['segment'] == segment)
    rows = intent['row'][selected]
    root = work / 'extra' if intent['extra'][selected[0]] else archive
    with np.load(root / f'{segment}.replay.npz') as replay:
      inputs = replay['changed'].astype(np.float32)
      stamps = replay['t']
    indices = route['captured'].searchsorted(stamps - .001)
    np.testing.assert_allclose(route['captured'][indices], stamps, rtol=0., atol=.001)
    np.testing.assert_array_equal(indices[rows], selected)
    # The paired replays divided raw lateral acceleration by speed sampled at EOF + 50 ms.
    # Reconstruct curvature with the speed observed at model inference, as on the car.
    first = segment - int(root != archive and (archive / f'{segment-1}.n.hevc').is_file())
    samples = np.vstack(car[first:segment+1])
    prior = np.maximum(0, samples[:, 0].searchsorted(stamps + DT_MDL, side='right') - 1)
    inputs[:, 1] *= (np.maximum(samples[prior, 1], 2.5) / np.maximum(speed[indices], 2.5))**2
    inputs[speed[indices] > .3, 2] = 0.  # A moving action cannot request shouldStop.
    for dest, src in zip(parts, design(inputs, speed[indices]), strict=True):
      dest[selected] = src[rows]
    correction[selected] = lane_correction(inputs, speed[indices], intent['command'][indices])[rows]
  return parts, correction, original, logged_correction


def train(archive, work):
  with np.load(archive / 'full/predictions.npz') as data:
    route = {key: data[key] for key in ('clock', 'time', 'captured', 'segment')}
  with np.load(work / 'intent.npz') as data:
    intent = dict(data)
  with np.load(work / 'targets.npz') as data:
    labels = dict(data)
  clock = route['clock']
  for records in (intent, labels):
    np.testing.assert_array_equal(records['clock'], clock)
  speed = labels['input_speed'].clip(min=0.).astype(np.float32)
  head, = np.flatnonzero(np.isclose(labels['horizons'], TARGET_DELAY))
  target = labels['targets'][:, head]
  eligible = intent['eligible'] & labels['valid'] & (speed > .3)
  if np.any(eligible & labels['active']):
    raise ValueError('Engaged steering in training data')
  parts, correction, original, logged_correction = samples(archive, work, route, intent, speed)
  master = parts[0][:, 0] / scale(speed)
  branch = master + correction
  logged_master = original[0][:, 0] / scale(speed)
  fitted = np.full(len(clock), np.nan)
  logged_fit = np.full(len(clock), np.nan)
  fold = np.full(len(clock), -1)

  def subset(features, rows):
    return tuple(p[rows] for p in features)

  def estimate(rows):
    consecutive = (np.diff(rows) == 1) & (np.diff(intent['segment'][rows]) == 0)
    return fit(subset(parts, rows), (target[rows] - correction[rows]) * scale(speed[rows]), consecutive)

  for i, (training, test) in enumerate(splits(clock, route['segment'], eligible)):
    params = estimate(training)
    fold[test] = i
    fitted[test] = predict(subset(parts, test), speed[test], params) + correction[test]
    logged_fit[test] = predict(subset(original, test), speed[test], params) + logged_correction[test]
    errors = [np.mean(abs(signal[test] - target[test]) * speed[test]**2) for signal in (master, branch, fitted)]
    print('block', i, 'train', len(training), 'test', len(test), 'MAE', np.round(errors, 5), flush=True)
  np.testing.assert_array_equal(np.isfinite(fitted), eligible)
  np.testing.assert_array_equal(np.isfinite(logged_fit), eligible)
  np.savez(work / 'results.npz', **route, target=target, master=master, branch=branch, fit=fitted, eligible=eligible, fold=fold,
           speed=speed, measured=labels['present'], desire=intent['desire'], delay=np.full(len(clock), TARGET_DELAY),
           logged_master=logged_master, logged_fit=logged_fit, yaw_plan=parts[0][:, NOMINAL] / scale(speed))
  np.savez(work / 'lateral.npz', **estimate(np.flatnonzero(eligible)))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('archive', type=Path)
  parser.add_argument('work', type=Path)
  args = parser.parse_args()
  train(args.archive, args.work)
