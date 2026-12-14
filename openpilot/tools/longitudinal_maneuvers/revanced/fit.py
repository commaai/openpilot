"""Cross-fit a shared model-output translator. No car state, route position or event IDs in inputs."""
import argparse
from pathlib import Path

import numpy as np

from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.longitudinal_maneuvers.revanced.baseline import plan_long
from openpilot.tools.longitudinal_maneuvers.revanced.dataset import load

WINDOW = 3
LAGS = (0.2, 0.5, 1.)
FOLDS = 5
PURGE = 20.


def pool(trajectories):
  # Same temporal basis for each coordinate, including standard deviations.
  return np.stack([group.mean(-1) for group in np.array_split(trajectories, 6, axis=-1)], axis=-1)


def transform(inputs):
  count = len(inputs)
  nodes = ModelConstants.IDX_N
  plan_end = 3 + 18 * nodes
  leads_end = plan_end + len(ModelConstants.LEAD_T_OFFSETS) * (1 + 8 * ModelConstants.LEAD_TRAJ_LEN)
  edges_end = leads_end + 2 * (ModelConstants.NUM_LANE_LINES + ModelConstants.NUM_ROAD_EDGES) * nodes
  plan = inputs[:, 3:plan_end].reshape(count, 18, nodes)
  leads = inputs[:, plan_end:leads_end].reshape(count, len(ModelConstants.LEAD_T_OFFSETS), -1)
  edges = inputs[:, leads_end:edges_end].reshape(count, -1, nodes)
  velocity = plan[:, 6]
  changes = pool(velocity - velocity[:, :1])
  primary = np.column_stack((inputs[:, :3], pool(plan[:, 9]), changes, velocity[:, 0]))
  other = np.column_stack((pool(plan).reshape(count, -1), leads.reshape(count, -1),
                           pool(edges).reshape(count, -1), inputs[:, edges_end:]))
  return primary, other


def history(inputs):
  primary, other = transform(inputs)
  signals = [primary, other]
  for lag in LAGS:
    previous = np.maximum(np.arange(len(inputs)) - round(lag / DT_MDL), 0)
    signals.append(primary - primary[previous])
  signals.append(other - other[previous])
  # Causal moving average, followed by a continuous speed interaction shared by all maneuvers.
  stacked = np.column_stack(signals)
  averaged = np.zeros_like(stacked)
  for lag in range(WINDOW):
    averaged += stacked[np.maximum(np.arange(len(inputs)) - lag, 0)] / WINDOW
  width = primary.shape[1]
  context = other.shape[1]
  changes = averaged[:, width + context:width + context + width * len(LAGS)]
  dynamics = np.column_stack((averaged[:, :width], changes))
  return np.column_stack((averaged, dynamics * np.tanh(averaged[:, width-1:width])))


def split_folds(time, aligned):
  indices = np.flatnonzero(aligned)
  for test in np.array_split(indices, FOLDS):
    outside = (time < time[test[0]] - PURGE) | (time > time[test[-1]] + PURGE)
    yield indices[outside[indices]], test


def predict(features, params):
  normalized = np.clip((features - params['center']) / params['scale'], -5., 5.)
  return features[:, :1] + normalized @ params['weights'] + params['bias']


def bounded_action(predictions):
  # Absolute acceleration bounds only. No MPC, jerk limiter, boost or output filter.
  return np.clip(predictions, ACCEL_MIN, ACCEL_MAX)


def train(features, targets, strength):
  center = features.mean(axis=0, dtype=np.float64).astype(np.float32)
  scale = np.maximum(features.std(axis=0, dtype=np.float64), 1e-5).astype(np.float32)
  # Stronger prior on the high-dimensional context than on the action and plan dynamics.
  normalized = np.clip((features - center) / scale, -5., 5.)
  width = 16  # 3 action fields, 6 acceleration bins, 6 speed change bins and initial speed
  context = (features.shape[1] - 2 * width * (1 + len(LAGS))) // 2
  penalty = np.repeat([1., 3500., 3., 3500., 1.],
                      [width, context, width * len(LAGS), context, width * (1 + len(LAGS))])
  residual = targets - features[:, :1]
  design = np.column_stack((normalized, np.ones(len(features))))
  regularizer = np.diag(np.r_[penalty, 0.]) * strength * len(features)
  sample_weight = np.ones(len(features))
  for _ in range(2):
    weighted = design.T * sample_weight
    weights = np.linalg.solve(weighted @ design + regularizer, weighted @ residual)
    error = np.abs(design @ weights - residual).mean(axis=1)
    sample_weight = np.minimum(1., 0.35 / np.maximum(error, 1e-6))
  return {'center': center, 'scale': scale, 'weights': weights[:-1], 'bias': weights[-1]}


def inject_replays(directory, features, data, extra=None, extra_transform=None):
  """Replace complete feature histories at matched times. Never duplicate the corresponding human labels."""
  captured = data['captured']
  source = np.zeros(len(features), dtype=int)
  injected_action = np.full(len(features), np.nan)
  for path in sorted(directory.glob('*.replay.npz')):
    with np.load(path) as replay, np.load(path.with_name(path.name.replace('.replay.', '.labels.'))) as labels:
      times = replay['t']
      indices = captured.searchsorted(times - 0.001).clip(max=len(captured)-1)
      frames = labels['t'].searchsorted(times - 0.009)
      np.testing.assert_allclose(labels['t'][frames] + 0.008, times, atol=0.001, rtol=0.)
      commands = labels['commands'][frames]
      # No model state from the previous segment. Allow 132 frames to fill the desire queue.
      good = (np.abs(captured[indices] - times) < 0.001) & (np.arange(len(times)) >= 132 + round(max(LAGS) / DT_MDL) + WINDOW)
      if not good.any():
        continue
      error = abs(replay['base'][good, 0] - data['action'][indices[good]])
      if np.median(error) > 0.1 or np.quantile(error, 0.9) > 0.3:
        print(path.name, 'control replay mismatch', np.median(error))
        continue
      yaw_error = abs(replay['yaw'] - data['actual_yaw'][indices])
      compatible = (yaw_error < np.deg2rad(4.)) & good
      stable = np.convolve(compatible.astype(int), np.ones(21), mode='same') == 21
      selected = stable & (commands != 0) & data['usable'][indices]
      rows = indices[selected]
      features[rows] = history(replay['changed'].astype(np.float32))[selected]
      if extra is not None:
        extra[rows] = extra_transform(replay['changed'].astype(np.float32))[selected]
      source[rows] = commands[selected]
      injected_action[rows] = replay['changed'][selected, 0]
      print(path.name, 'paired MAE', round(float(error.mean()), 3), 'accepted', len(rows))
  data['desire'] = source
  data['injected_action'] = injected_action
  data['original'] = data['aligned'].copy()
  data['aligned'] = data['aligned'] | (source != 0)
  print('desire counts', np.unique(source[source != 0], return_counts=True), 'eligible', data['aligned'].sum())


def fit(inputs, data, strength, replays=None):
  features = history(inputs)
  if replays is not None:
    inject_replays(replays, features, data)
  aligned = data['aligned']
  targets = data['targets']
  predictions = np.full_like(targets, np.nan)
  folds = np.full(len(inputs), -1)
  for fold, (train_idx, test_idx) in enumerate(split_folds(data['time'], aligned)):
    params = train(features[train_idx], targets[train_idx], strength)
    predictions[test_idx] = predict(features[test_idx], params)
    folds[test_idx] = fold
  params = train(features[aligned], targets[aligned], strength)
  baseline = plan_long(inputs, data['horizons'][0], data['ego_speed'])
  return params, dict(**data, predictions=bounded_action(predictions), raw=predictions, folds=folds, baseline=baseline)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('directory', type=Path)
  parser.add_argument('output', type=Path)
  parser.add_argument('--replays', type=Path)
  parser.add_argument('--strength', type=float, default=0.001)
  args = parser.parse_args()
  args.output.mkdir(exist_ok=True, parents=True)
  params, results = fit(*load(args.directory), args.strength, args.replays)
  np.savez(args.output / 'predictions.npz', **results)
  np.savez(args.output / 'weights.npz', **params)
