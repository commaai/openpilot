"""Extract model outputs and separate supervision streams from a single route's rlogs."""
import argparse
import concurrent.futures
import pathlib
import time

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.lib.route import Route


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


def extract(job):
  path, url, wheel_labels = job
  streams = {key: [] for key in ('car', 'state', 'control', 'motion', 'model', 'inputs')}
  delay = np.nan
  commit = ''
  for event in LogReader(url):
    kind = event.which()
    timestamp = event.logMonoTime * 1e-9
    if kind == 'initData':
      commit = event.initData.gitCommit
    elif kind == 'carParams':
      delay = event.carParams.longitudinalActuatorDelay
    elif kind == 'carState':
      car = event.carState
      streams['car'].append([timestamp, np.nan if wheel_labels else car.aEgo, car.vEgo, car.leftBlinker or car.rightBlinker,
                             event.valid and car.gearShifter == 'drive', car.steeringAngleDeg])
    elif kind == 'selfdriveState':
      state = event.selfdriveState
      streams['state'].append([timestamp, not event.valid or state.enabled or state.active])
    elif kind == 'carControl':
      control = event.carControl
      streams['control'].append([timestamp, not event.valid or control.enabled or control.longActive or control.latActive])
    elif kind == 'deviceMotion':
      motion = event.deviceMotion.angularVelocityDevice
      streams['motion'].append([timestamp, motion.z, event.valid and motion.valid])
    elif kind == 'modelV2':
      model = event.modelV2
      if len(model.position.x) != ModelConstants.IDX_N:
        continue
      streams['model'].append([timestamp, event.valid, model.big, model.meta.laneChangeState.raw,
                               np.interp(1.5, model.orientation.t, model.orientation.z), model.leadsV3[0].prob,
                               model.leadsV3[0].x[0], model.timestampEof * 1e-9])
      streams['inputs'].append(features(model))
  arrays = {key: np.asarray(data, dtype=np.float32 if key == 'inputs' else np.float64) for key, data in streams.items()}
  temporary = path.with_suffix('.tmp.npz')
  np.savez(temporary, **arrays, delay=delay, commit=commit)
  temporary.replace(path)
  print(path.stem, arrays['inputs'].shape, flush=True)


def download(route, directory, wheel_labels=False):
  paths = Route(route).log_paths()
  jobs = [(directory / f'{index:04d}.npz', url, wheel_labels) for index, url in enumerate(paths) if url]
  pending = [job for job in jobs if not job[0].exists()]
  print(f'{len(jobs)}/{len(paths)} full logs, {len(pending)} new', flush=True)
  with concurrent.futures.ProcessPoolExecutor(4) as pool:
    for future in concurrent.futures.as_completed([pool.submit(extract, job) for job in pending]):
      if future.exception():
        print(type(future.exception()).__name__, flush=True)
  return len(jobs) == len(paths) and all(path.exists() for path, _ in jobs)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('route')
  parser.add_argument('directory', type=pathlib.Path)
  parser.add_argument('--wheel-labels', action='store_true', help='Skip legacy acceleration extraction')
  parser.add_argument('--polls', type=int, default=1)
  args = parser.parse_args()
  args.directory.mkdir(parents=True, exist_ok=True)
  for attempt in range(args.polls):
    if attempt:
      time.sleep(45)
    if download(args.route, args.directory, args.wheel_labels):
      break
