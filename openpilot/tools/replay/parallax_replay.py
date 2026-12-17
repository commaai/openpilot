"""Measure Parallax v3 on packed cameras or augmented Big rows in a local file, without a message bus."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import time

import numpy as np

from openpilot.selfdrive.modeld.parallax.pipeline import CameraRunner
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.replay import Replay
from openpilot.selfdrive.modeld.parallax.vision.taps import WIDTH


def measure(state, *, rows=None, images=None, model=None, inputs=None):
  """Advance one independent replay, with stale inputs and partial warm-ups explicitly excluded."""
  total = len(state['frame_id'])
  required = ('frame_id', 'timestamp_ns', 'speed', 'curvature', 'left', 'right')
  signals = {key: state[key] for key in required}
  if total == 0 or any(column.shape != (total,) for column in signals.values()):
    raise ValueError('Expected aligned camera times, motion and switches')
  prefix = state.get('prefix', np.zeros(total, bool))
  if prefix.shape != (total,) or prefix.dtype != bool:
    raise ValueError('Invalid history prefix mask')
  if rows is not None:
    if rows.shape != (total, WIDTH) or rows.dtype != np.float32 or model is not None or images is not None:
      raise ValueError('Expected one augmented Big row per frame')
  else:
    if model is None or images is None or images.shape != (total, 2, 6, 128, 256) or images.dtype != np.uint8:
      raise ValueError('Expected packed uint8 narrow and wide camera images')
    inputs = state if inputs is None else inputs
    pulse, action, traffic = (inputs[key] for key in ('pulse', 'action', 'traffic'))
    if pulse.shape != (total, 8) or action.shape != (total, 2) or traffic.shape != (total, 2):
      raise ValueError('Expected a desire pulse, action times and traffic convention per frame')
  runner = ParallaxRunner() if rows is not None else CameraRunner(model)
  ready = np.zeros(total, bool)
  output = {'ready': ready, 'frame_id': signals['frame_id'], 'timestamp_ns': signals['timestamp_ns'],
            'prediction': np.full((total, 6), np.nan, np.float32), 'acceleration': np.full(total, np.nan),
            'curvature_request': np.full(total, np.nan), 'should_stop': np.zeros(total, bool),
            'curve_correction': np.full(total, np.nan), 'source_frame': np.full(total, -1, np.int64),
            'source_timestamp_ns': np.full(total, -1, np.int64), 'runtime_ms': np.zeros(total)}
  for i in range(total):
    sample = tuple(values[i].item() for values in signals.values())
    start = time.perf_counter_ns()
    if rows is not None:
      result = runner.step_output(*sample, rows[i], prefix=prefix[i])
    else:
      result = runner.step(*sample, images[i], pulse[i], action[i], traffic[i], prefix=prefix[i])
    output['runtime_ms'][i] = (time.perf_counter_ns() - start) / 1e6
    if result is None:
      continue
    ready[i] = True
    for key in ('prediction', 'acceleration', 'should_stop', 'curve_correction', 'source_frame', 'source_timestamp_ns'):
      output[key][i] = getattr(result, key)
    output['curvature_request'][i] = result.curvature
  return output


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('state', type=Path, help='NPZ of per-frame motion, switches and exposure times')
  parser.add_argument('destination', type=Path, help='New local NPZ file for diagnostic outputs')
  mode = parser.add_mutually_exclusive_group(required=True)
  mode.add_argument('--rows', type=Path, help='NPY of precomputed augmented Big outputs')
  mode.add_argument('--images', type=Path, help='NPY of packed narrow and wide images')
  parser.add_argument('--graph', type=Path, help='Augmented Big ONNX file for --images')
  parser.add_argument('--inputs', type=Path, help='Optional NPZ of pulse, action and traffic arrays if separate from state')
  args = parser.parse_args()
  if bool(args.graph) != bool(args.images) or (args.rows and args.inputs):
    parser.error('--images requires --graph. Use --inputs only for image replay.')
  if args.destination.exists():
    parser.error('Diagnostic output already exists')
  with ExitStack() as stack:
    state = stack.enter_context(np.load(args.state, allow_pickle=False))
    if args.rows:
      output = measure(state, rows=np.load(args.rows, mmap_mode='r', allow_pickle=False))
    else:
      inputs = stack.enter_context(np.load(args.inputs, allow_pickle=False)) if args.inputs else None
      images = np.load(args.images, mmap_mode='r', allow_pickle=False)
      output = measure(state, images=images, model=Replay(args.graph), inputs=inputs)
  with args.destination.open('xb') as stream:
    np.savez(stream, **output)
  ready = output['ready']
  print(f'{int(ready.sum())} forecasts from {len(ready)} frames')
  if ready.any():
    median, p95 = np.percentile(output['runtime_ms'][ready], [50, 95])
    source = 'Big CPU inference' if args.images else 'precomputed row access'
    print(f'{source} and Parallax v3 per ready frame, median {median:.3f} ms, p95 {p95:.3f} ms')


if __name__ == '__main__':
  main()
