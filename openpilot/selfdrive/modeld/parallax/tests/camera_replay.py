"""Opt-in host test of packed camera pairs through Big, modeld and captured controller output."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.parallax.tests.camera_host import IMAGE_SHAPE, make_state, run_packed
from openpilot.selfdrive.modeld.parallax.tests.test_can import replay_can

FRAMES = 40
ACTION_T = np.array([.37651372, .525], np.float32)
TRAFFIC = np.array([1., 0.], np.float32)


def generated():
  # A moving luminance pattern exercises both full-size warp buffers, without private fixtures.
  pair = np.full(IMAGE_SHAPE, 128, np.uint8)
  for i in range(FRAMES):
    pair[0, :4] = (np.arange(256) + 3*i) % 200 + 30
    pair[1, :4] = (np.arange(256) + 5*i) % 200 + 30
    yield pair, 8.5, 0., False, i >= 20, np.zeros(8, np.float32), ACTION_T, TRAFFIC


def recorded(path, inputs):
  images = np.load(path, mmap_mode='r', allow_pickle=False)
  with np.load(inputs, allow_pickle=False) as data:
    signals = [data[key] for key in ('speed', 'curvature', 'left', 'right', 'pulse', 'action', 'traffic')]
    if min(len(images), *(len(field) for field in signals)) < FRAMES:
      raise ValueError('Insufficient samples for replay')
  for i in range(FRAMES):
    yield images[i], *(field[i] for field in signals)


def run(model, warp, samples):
  state = make_state(model, warp)
  publish = modeld.PublishState()
  previous = log.ModelDataV2.Action()
  plan = FirstOrderFilter(0., 3., DT_MDL)
  lane = FirstOrderFilter(0., .5, DT_MDL)
  slowdown = FirstOrderFilter(0., .05, DT_MDL, initialized=False)
  messages, speeds = [], []
  for i, (images, speed, curvature, left, right, pulse, action_t, traffic) in enumerate(samples):
    outputs = run_packed(state, images, pulse, action_t, traffic)
    if state.parallax_row is None:
      raise RuntimeError('Missing Big observation taps')
    event, driving = log.Event.new_message(), log.Event.new_message()
    event.init('modelV2')
    driving.init('drivingModelData')
    stamp = round(i * DT_MDL * 1e9)
    event.logMonoTime = driving.logMonoTime = stamp
    speed = float(speed)
    car = SimpleNamespace(vEgo=speed, leftBlinker=bool(left), rightBlinker=bool(right), leftBlindspot=False, rightBlindspot=False)
    baseline = modeld.get_action_from_model(outputs, previous, *action_t, speed, plan, lane, False, None, slowdown)
    modeld.fill_model_msg(event, outputs, baseline, publish, i, i, i, 0., stamp, 0., True)
    event.modelV2.big = True
    previous = modeld.parallax_action(state.parallax_runner, event.modelV2, state.parallax_row, car, float(curvature), baseline, True)
    if (previous is baseline) != (i < 30):
      raise RuntimeError(f'Unexpected modeld selection at frame {i}')
    event.modelV2.action = previous
    modeld.fill_driving_model_data(driving, event)
    messages.append((event, driving))
    speeds.append(speed)
  if len(messages) != FRAMES:
    raise RuntimeError('Short camera sequence')
  return replay_can(messages, np.asarray(speeds))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('model', type=Path, help='Local augmented Big ONNX')
  parser.add_argument('warp', type=Path, help='Trusted local CPU warp pickle')
  parser.add_argument('--images', type=Path, help='Optional packed NPY sequence in place of the generated pattern')
  parser.add_argument('--inputs', type=Path, help='NPZ with motion, blinker, desire, action-time and traffic inputs')
  args = parser.parse_args()
  if bool(args.images) != bool(args.inputs):
    parser.error('Supply both --images and --inputs or neither')
  samples = recorded(args.images, args.inputs) if args.images else generated()
  results = run(args.model, args.warp, samples)
  for name, packets in results.items():
    if not packets:
      raise RuntimeError(f'No {name} frames captured')
    print(f'{name} captured {len(packets)} messages in memory')


if __name__ == '__main__':
  main()
