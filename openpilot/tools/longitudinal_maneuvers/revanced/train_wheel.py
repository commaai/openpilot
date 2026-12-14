"""Cross-fit the four wheel-derived acceleration targets and export the full-data fit."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from openpilot.tools.longitudinal_maneuvers.revanced.baseline import plan_long
from openpilot.tools.longitudinal_maneuvers.revanced.dataset import load
from openpilot.tools.longitudinal_maneuvers.revanced.fit import history, inject_replays
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_fit import (DYNAMICS, PRIMARY, SPEED_SCALES, design, predict,
                                                                     regression_input, splits, tree_features)
from openpilot.tools.longitudinal_maneuvers.revanced.wheel_labels import wheel_signal


def export_models(regression, models):
  """Keep continuous splits and leaf values without serializing Python objects."""
  roots, arrays, depth, offset = [], [], 0, 0
  for model in models:
    roots.append([])
    for (tree,) in model._predictors:
      nodes = tree.nodes
      if nodes['is_categorical'].any():
        raise ValueError('Categorical split in continuous model')
      roots[-1].append(offset)
      depth = max(depth, int(nodes['depth'].max()))
      leaf = nodes['is_leaf'].astype(bool)
      children = [offset + np.where(leaf, np.arange(len(nodes)), nodes[key]) for key in ('left', 'right')]
      arrays.append((nodes['feature_idx'], nodes['num_threshold'], nodes['value'], *children))
      offset += len(nodes)
  feature, threshold, values, left, right = map(np.concatenate, zip(*arrays, strict=True))
  return dict(**regression, intercept=np.array([model._baseline_prediction.item() for model in models]),
              roots=np.asarray(roots, np.int32), depth=depth, feature=feature.astype(np.int32), threshold=threshold,
              values=values, left=left.astype(np.int32), right=right.astype(np.int32))


def fit_regression(matrix, targets):
  center = matrix.mean(0, dtype=np.float64).astype(np.float32)
  scale = np.maximum(matrix.std(0, dtype=np.float64).astype(np.float32), 1e-5)
  features = regression_input(matrix, center, scale)
  penalty = np.full(features.shape[1], 17500.)
  penalty[:2*DYNAMICS] = 1.
  penalty[PRIMARY:DYNAMICS] = 3.
  penalty[2*DYNAMICS:(2+len(SPEED_SCALES))*DYNAMICS] = 10.
  penalty[-1] = 0.
  regularizer = np.diag(penalty) * len(matrix) * .0002
  residual = targets.astype(np.float32) - matrix[:, :1]
  weights = np.ones((len(matrix), 1), dtype=np.float32)
  for _ in range(3):
    weighted = features * weights
    gram = features.T @ weighted
    coeff = np.linalg.solve(gram.astype(float) + regularizer, weighted.T @ residual).astype(np.float32)
    error = abs(features @ coeff - residual).mean(1, keepdims=True)
    weights = np.minimum(1., .2 / np.maximum(error, 1e-5))
  return {"center": center, "scale": scale, "coeff": coeff}


def train(regression, trees, targets):
  models = []
  for target in targets.T:
    model = HistGradientBoostingRegressor(max_iter=140, learning_rate=.075, max_leaf_nodes=12, min_samples_leaf=180,
                                          l2_regularization=8, early_stopping=False, random_state=0)
    models.append(model.fit(trees, target))
  return export_models(fit_regression(regression, targets), models)


def prepare(directory, wheels, replays):
  inputs, data = load(directory, signal=wheel_signal(wheels))
  features, extra = history(inputs), tree_features(inputs)
  if replays:
    inject_replays(replays, features, data, extra, tree_features)
  baseline = plan_long(inputs, data['horizons'][0], data['logged_speed'])
  return *design(features, extra), dict(**data, baseline=baseline)


def run(directory, wheels, replays, output):
  regression, trees, data = prepare(directory, wheels, replays)
  eligible, targets = data['aligned'], data['targets']
  predictions = np.full_like(targets, np.nan)
  folds = np.full(len(targets), -1)
  for fold, (training, test) in enumerate(splits(data['clock'], data['segment'], eligible)):
    params = train(regression[training], trees[training], targets[training])
    predictions[test] = predict(regression[test], trees[test], params)
    folds[test] = fold
    print('block', fold, len(test), 'MAE', abs(predictions[test] - targets[test]).mean(0), flush=True)
  output.mkdir(parents=True, exist_ok=True)
  np.savez(output / 'predictions.npz', **data, predictions=predictions, folds=folds)
  params = train(regression[eligible], trees[eligible], targets[eligible])
  np.savez_compressed(output / 'wheel_fit.npz', **params)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('directory', type=Path)
  parser.add_argument('wheels', type=Path)
  parser.add_argument('output', type=Path)
  parser.add_argument('--replays', type=Path)
  args = parser.parse_args()
  run(args.directory, args.wheels, args.replays, args.output)
