"""Offline inference for the wheel-supervised fit. Only numeric arrays are loaded."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.longitudinal_maneuvers.revanced.fit import FOLDS, LAGS, WINDOW, bounded_action, history

WEIGHTS = Path(__file__).with_name('wheel_fit.npz')
PRIMARY = 16  # Three action fields, two six-bin trajectories and initial speed
DYNAMICS = PRIMARY * (1 + len(LAGS))
PLAN_END = 3 + 18 * ModelConstants.IDX_N
TREE_LAGS = (2, 7, 15)
SPEED_LAGS = (1, 3, 6, 10, 20)
SPEED_SCALES = (0.2, 3., 12.)
WARMUP = max(SPEED_LAGS) + WINDOW - 1


def features(model):
  # Retain every published trajectory and spread. Exclude timestamps, IDs and runtime diagnostics.
  values = [model.action.desiredAcceleration, model.action.desiredCurvature, float(model.action.shouldStop)]
  for trajectory in (model.position, model.velocity, model.acceleration, model.orientation, model.orientationRate):
    for axis in ('x', 'y', 'z', 'xStd', 'yStd', 'zStd'):
      values.extend(getattr(trajectory, axis))
  for lead in model.leadsV3:
    values.append(lead.prob)
    for axis in ('x', 'y', 'v', 'a', 'xStd', 'yStd', 'vStd', 'aStd'):
      values.extend(getattr(lead, axis))
  for boundary in (*model.laneLines, *model.roadEdges):
    values.extend(boundary.y)
    values.extend(boundary.z)
  values.extend(model.laneLineProbs)
  values.extend(model.laneLineStds)
  values.extend(model.roadEdgeStds)
  meta = model.meta
  values.extend([meta.engagedProb, float(meta.hardBrakePredicted)])
  values.extend(meta.desireState)
  values.extend(meta.desirePrediction)
  for key, probabilities in sorted(meta.disengagePredictions.to_dict().items()):
    if key != 't':
      values.extend(probabilities)
  return values


def splits(clock, segments, eligible):
  # The reference drive used 15-minute blocks with the remaining tail in the last block.
  width = min(15, (int(segments.max()) + 1) // FOLDS)
  if not width:
    raise ValueError('Need at least five full segments')
  blocks = np.minimum(segments // width, FOLDS - 1)
  for block in range(FOLDS):
    times = clock[blocks == block]
    outside = (clock < times.min() - 60.) | (clock > times.max() + 60.)
    train_rows = np.flatnonzero(eligible & outside)
    test_rows = np.flatnonzero(eligible & (blocks == block))
    if not len(train_rows) or not len(test_rows):
      raise ValueError(f'Insufficient coverage for block {block}')
    yield train_rows, test_rows


def tree_features(inputs):
  plan = inputs[:, 3:PLAN_END].reshape(len(inputs), 18, ModelConstants.IDX_N)
  speed = plan[:, 6, 0]
  lead = inputs[:, PLAN_END:]
  current = np.column_stack([inputs[:, :3], speed, plan[:, 9, [0, 6, 9, 12, 15, 18, 23]], lead[:, [0, 1, 13, 19, 25]],
                             plan[:, 3, [10, 18, 26]], plan[:, 14, [10, 18, 26]]])
  indices = np.arange(len(inputs))
  return np.column_stack([current, *[current - current[np.maximum(0, indices-lag)] for lag in TREE_LAGS],
                          *[speed - speed[np.maximum(0, indices-lag)] for lag in SPEED_LAGS]])


def design(features, extra):
  offset = (features.shape[1] - 2 * DYNAMICS) // 2 + PRIMARY
  dynamics = np.column_stack([features[:, :PRIMARY], features[:, offset:offset+DYNAMICS-PRIMARY]])
  context = np.column_stack([features[:, PRIMARY:offset], features[:, offset+DYNAMICS-PRIMARY:-DYNAMICS]])
  speed = dynamics[:, PRIMARY-1:PRIMARY]
  regression = np.column_stack([dynamics, dynamics * np.tanh(speed),
                                *[dynamics * np.tanh(speed / scale) for scale in SPEED_SCALES], context])
  return regression, np.column_stack([dynamics, extra])


def regression_input(matrix, center, scale):
  normalized = np.clip((matrix - center) / scale, -5., 5.)
  return np.column_stack([normalized, np.ones(len(matrix), dtype=np.float32)])


def predict(regression, trees, params):
  """Traverse all four forests together. Child indices are absolute and leaves point to themselves."""
  linear = regression_input(regression, params['center'], params['scale']) @ params['coeff'] + regression[:, :1]
  roots, feature, threshold = params['roots'], params['feature'], params['threshold']
  values, left, right = params['values'], params['left'], params['right']
  outputs = np.empty(linear.shape, dtype=np.float64)
  for start in range(0, len(trees), 512):
    batch = trees[start:start+512]
    indices = np.arange(len(batch))[:, None, None]
    nodes = roots
    for _ in range(int(params['depth'])):
      nodes = np.where(batch[indices, feature[nodes]] <= threshold[nodes], left[nodes], right[nodes])
    outputs[start:start+len(batch)] = params['intercept'] + values[nodes].sum(axis=2)
  return bounded_action(.6 * bounded_action(linear) + .4 * bounded_action(outputs))


def predict_log(inputs, weights=WEIGHTS):
  """One contiguous recording in extract.features order, with weights for the same driving model."""
  if inputs.ndim != 2 or not len(inputs) or not np.isfinite(inputs).all():
    raise ValueError('Expected a nonempty finite matrix of model outputs')
  inputs = inputs.astype(np.float32, copy=False)
  with np.load(weights, allow_pickle=False) as params:
    result = predict(*design(history(inputs), tree_features(inputs)), params)
  result[:WARMUP] = np.nan
  return result


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('recording', type=Path, help='Extracted segment NPZ with original model inputs')
  parser.add_argument('output', type=Path)
  parser.add_argument('--weights', type=Path, default=WEIGHTS)
  args = parser.parse_args()
  with np.load(args.recording) as recording:
    predictions = predict_log(recording['inputs'], args.weights)
  np.savez(args.output, predictions=predictions)
