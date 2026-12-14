"""Replay paired small-model passes on local camera pairs with xx Desires labels."""
import argparse
import base64
import pickle
from pathlib import Path

import av
import cv2
import numpy as np
import onnxruntime as ort

from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.drive_helpers import should_stop, smooth_value
from openpilot.selfdrive.modeld.fill_model_msg import PublishState, fill_model_msg
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.longitudinal_maneuvers.revanced.baseline import SMOOTH_SECONDS
from openpilot.tools.longitudinal_maneuvers.revanced.extract import features


def warp(frame, matrix):
  image = frame.to_ndarray(format='yuv420p')
  height, width = frame.height, frame.width
  planes = image[height:].reshape(2, height // 2, width // 2)
  flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
  luma = cv2.warpPerspective(image[:height], matrix, (512, 256), flags=flags, borderMode=cv2.BORDER_REPLICATE)
  uv = matrix * np.array([[1., 1., .5], [1., 1., .5], [2., 2., 1.]], np.float32)
  chroma = [cv2.warpPerspective(plane, uv, (256, 128), flags=flags, borderMode=cv2.BORDER_REPLICATE) for plane in planes]
  return np.stack((luma[::2, ::2], luma[1::2, ::2], luma[::2, 1::2], luma[1::2, 1::2], *chroma))


class Pass:
  def __init__(self, session):
    self.session = session
    self.slices = pickle.loads(base64.b64decode(session.get_modelmeta().custom_metadata_map['output_slices']))
    self.state = {item.name: np.zeros(item.shape, np.uint8 if item.type == 'tensor(uint8)' else np.float32)
                  for item in session.get_inputs() if item.name.startswith('state_')}
    self.parser = Parser()
    self.publish = PublishState()
    self.accel = 0.

  def run(self, images, pulse, delays, velocity):
    outputs = self.session.run(None, dict(self.state, new_img=images, desire=pulse.astype(np.float32),
                                         traffic_convention=np.array([[1., 0.]], np.float32), action_t=delays))
    for spec, value in zip(self.session.get_outputs()[1:], outputs[1:], strict=True):
      self.state[spec.name.removeprefix('next_')] = value
    flat = outputs[0].reshape(-1)
    result = self.parser.parse_outputs({name: flat[None, sl] for name, sl in self.slices.items()})
    raw = float(result['action'][0, 1])
    self.accel = smooth_value(raw, self.accel, SMOOTH_SECONDS)
    action = log.ModelDataV2.Action(desiredAcceleration=float(self.accel), shouldStop=bool(should_stop(velocity, raw)),
                                    desiredCurvature=float(result['action'][0, 0]) / max(2.5, velocity)**2)
    message = log.Event.new_message()
    message.init('modelV2')
    fill_model_msg(message, result, action, self.publish, 0, 0, 0, 0., 0, 0., True)
    model = message.modelV2
    return features(model), np.interp(1.5, model.orientation.t, model.orientation.z)


def replay(session, root, index):
  data = np.load(root / f'{index}.labels.npz')
  pulse = data['pulse']
  if not pulse.any():
    return
  streams = {}
  for event in LogReader(str(root / f'{index}.zst')):
    kind = event.which()
    if kind in ('narrowRoadEncodeIdx', 'wideRoadEncodeIdx', 'deviceState', 'narrowRoadCameraState', 'extrinsicsCalibration',
                'carParams', 'lateralDelay', 'carState'):
      streams.setdefault(kind, []).append((event.logMonoTime * 1e-9, getattr(event, kind)))
  camera = DEVICE_CAMERAS[(str(streams['deviceState'][0][1].deviceType), str(streams['narrowRoadCameraState'][0][1].sensor))]
  narrow = [item for _, item in streams['narrowRoadEncodeIdx'] if item.segmentNum == index]
  wide = [item for _, item in streams['wideRoadEncodeIdx'] if item.segmentNum == index]
  times = np.array([item.timestampEof * 1e-9 for item in narrow])
  assert len(times) == len(pulse) and np.max(abs(times - 0.008 - data['t'])) < 0.002
  assert [item.frameId for item in narrow] == [item.frameId for item in wide]
  long_delay = streams['carParams'][0][1].longitudinalActuatorDelay + SMOOTH_SECONDS
  indices = {key: np.maximum(0, np.searchsorted([t for t, _ in streams[key]], times + DT_MDL, side='right') - 1)
             for key in ('carState', 'extrinsicsCalibration', 'lateralDelay')}
  control, injected = Pass(session), Pass(session)
  first = max(0, int(np.where(pulse.any(1))[0][0]) - 150)
  last = min(len(times), int(np.where(pulse.any(1))[0][-1]) + 260)
  rows = []
  with av.open(str(root / f'{index}.n.hevc')) as front, av.open(str(root / f'{index}.w.hevc')) as extra:
    for i, (road, side) in enumerate(zip(front.decode(video=0), extra.decode(video=0), strict=True)):
      if i < first:
        continue
      if i >= last:
        break
      rpy = np.array(streams['extrinsicsCalibration'][indices['extrinsicsCalibration'][i]][1].rpyCalib)
      velocity = streams['carState'][indices['carState'][i]][1].vEgo
      lateral = streams['lateralDelay'][indices['lateralDelay'][i]][1].lateralDelay
      delays = np.array([[lateral, long_delay]], np.float32) + 1.5 * DT_MDL
      images = np.stack([warp(frame, get_warp_matrix(rpy, intrinsics, big).astype(np.float32))
                         for frame, intrinsics, big in [(road, camera.narrow_road.intrinsics, False), (side, camera.wide_road.intrinsics, True)]])
      base, base_yaw = control.run(images, np.zeros(8), delays, velocity)
      changed, yaw = injected.run(images, pulse[i], delays, velocity)
      rows.append((times[i], base, changed, base_yaw, yaw))
  assert len(rows) == last-first
  np.savez(root / f'{index}.replay.npz', **dict(zip(('t', 'base', 'changed', 'base_yaw', 'yaw'), map(np.array, zip(*rows, strict=True)), strict=True)))
  print(index, len(rows), np.argwhere(pulse).tolist(), flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('directory', type=Path)
  parser.add_argument('segments', nargs='+', type=int)
  args = parser.parse_args()
  model_path = Path(__file__).resolve().parents[3] / 'selfdrive/modeld/models/driving_supercombo.onnx'
  engine = ort.InferenceSession(str(model_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
  print(engine.get_providers(), flush=True)
  for segment in args.segments:
    replay(engine, args.directory, segment)
