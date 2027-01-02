#!/usr/bin/env python3
"""Runs comma's big driving model Springbok on the comma four itself: vision on the DSP (80 ms), policy on the GPU (22 ms), 10 Hz.

  main thread     every 2nd camera frame: warp on the GPU -> image history -> vision thread (dsp.py)
  policy thread   vision's features -> policy on the GPU, meanwhile the small heads on the CPU -> cameraOdometry
                  policy's result -> modelV2, and a second modelV2 50 ms later (delay.py)

Vision works on one image while the policy works on the one before.
If the DSP or the GPU fails, modeld ends and modelV2 stops: there is no other model to fall back to.
"""
import atexit
import gc
import os
from tinygrad.tensor import Tensor
import threading
import time
import numpy as np
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, should_stop, smooth_value, get_curvature_from_plan
from openpilot.selfdrive.modeld.delay import FRAME_STEP, MAX_AGE, ImageHistory, message, next_frame
from openpilot.selfdrive.modeld.dsp import Vision, VisionResult
from openpilot.selfdrive.modeld.gpu_policy import Policy, gpu_priority
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_driving_model_data, fill_pose_msg, PublishState
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.helpers import load_arrays, load_model

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3
POLICY_TIMEOUT_MS = 200
WARP_PRIORITY = 1  # of its GPU context: the DSP waits for the warp, it goes before the policy (4) and driver monitoring (8)


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                          lat_action_t: float, long_action_t: float, v_ego: float) -> log.ModelDataV2.Action:
  if 'action' not in model_output:
    plan = model_output['plan'][0]
    desired_accel = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0],
                                        plan[:,Plan.ACCELERATION][:,0],
                                        ModelConstants.T_IDXS,
                                        action_t=long_action_t)
    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
  else:
    desired_accel = model_output['action'][0,1]
    desired_curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2
  stop = should_stop(v_ego, desired_accel)
  desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
  if v_ego > MIN_LAT_CONTROL_SPEED:
    desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, LAT_SMOOTH_SECONDS)
  else:
    desired_curvature = prev_action.desiredCurvature

  return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),
                                desiredAcceleration=float(desired_accel),
                                shouldStop=bool(stop))


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


class Warp:
  """both cameras -> the model's view [2, 6, 128, 256], uint8, on the GPU"""
  def __init__(self, cam_w: int, cam_h: int):
    jits = load_model(f'driving_warp_{cam_w}x{cam_h}')
    self.run_warp = jits['run']
    self.warp_inputs = {k: Tensor(np.zeros(shape, dtype=dtype), device=dev).realize()
                        for k, (shape, dtype, dev) in jits['input_specs'].items()}
    self.frames = np.frombuffer(self.warp_inputs['input_frame']._buffer().as_memoryview(allow_zero_copy=True),
                                dtype=np.uint8).reshape(jits['input_specs']['input_frame'][0])
    self.tfm = np.frombuffer(self.warp_inputs['M_inv']._buffer().as_memoryview(allow_zero_copy=True), dtype=np.float32).reshape(2, 3, 3)
    self.frame_copy_size = self.frames.shape[1]
    self.run([np.zeros(self.frame_copy_size, dtype=np.uint8)] * 2, [np.eye(3, dtype=np.float32)] * 2)  # the first run is slower

  def run(self, frames: list[np.ndarray], transforms: list[np.ndarray]) -> np.ndarray:
    for i in range(2):
      np.copyto(self.frames[i], frames[i][:self.frame_copy_size])
      self.tfm[i] = transforms[i]
    return self.run_warp(**self.warp_inputs).numpy()


VISION_HEADS = ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'pose', 'wide_from_device_euler', 'road_transform')


class VisionHeads:
  """Small float32 heads behind Springbok's features (3 ms on CPU, overlapped with the 22 ms GPU policy)."""
  def __init__(self, arrays: dict[str, np.ndarray], scale: float, zero: int):
    self.w = {k.removeprefix('heads.'): np.array(v) for k, v in arrays.items() if k.startswith('heads.')}
    self.scale, self.zero = np.float32(scale), np.float32(zero)

  def _mlp(self, name: str, x: np.ndarray) -> np.ndarray:
    w = self.w
    y = x - x.mean()
    y = y / np.sqrt(np.square(y).mean() + 1e-5) * w[f'{name}.norm.weight'] + w[f'{name}.norm.bias']
    z = w[f'{name}.c_fc.weight'] @ y
    return x + w[f'{name}.c_proj.weight'] @ (.5 * z * (1 + np.tanh(np.float32(.7978845608) * (z + np.float32(.044715) * z * z * z))))

  def __call__(self, raw: np.ndarray) -> dict[str, np.ndarray]:
    x = self._mlp('mlp2', self._mlp('mlp1', (raw.mean(0, dtype=np.float32) - self.zero) * self.scale))
    p = self._mlp('pose_mlp', x)
    return {n: ((self.w['pose.weight'] @ p + self.w['pose.bias']) * self.w['pose.scale'] if n == 'pose'
                else self.w[f'{n}.weight'] @ x + self.w[f'{n}.bias'])[None] for n in VISION_HEADS}


class ModelState:
  """what comes after vision: the policy on the GPU, with the history of the features inside, and the small heads on the CPU"""
  prev_desire: np.ndarray  # for tracking the rising edge of the pulse

  def __init__(self, vision: Vision):
    arrays, metadata = load_arrays('springbok_policy_gpu')
    self.policy = Policy(arrays, metadata, vision.scale, vision.zero)
    self.heads = VisionHeads(arrays, vision.scale, vision.zero)
    self.parser = Parser()
    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.last_frame = 0
    self.run_time = 0.022  # s, running mean
    for i in range(3):
      self.policy.submit(np.full((32, 512), vision.zero, dtype=np.uint16), self.prev_desire, np.zeros(2), np.zeros(2), i)
      self.policy.wait(POLICY_TIMEOUT_MS)
    self.policy.reset()

  def run(self, frame: int, vision_result: VisionResult, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    started = time.monotonic()
    if frame <= self.last_frame or (frame - self.last_frame) % FRAME_STEP:  # another clock or the other half of the frames
      self.policy.reset()
    self.last_frame = frame

    # Model decides when action is completed, so desire input is just a pulse triggered on rising edge
    inputs['desire_pulse'][0] = 0
    desire = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    self.prev_desire[:] = inputs['desire_pulse']
    self.policy.submit(vision_result.raw, desire, inputs['traffic_convention'], inputs['action_t'], frame=frame // FRAME_STEP)

    # the GPU works meanwhile
    raw_vision = self.heads(vision_result.raw)
    policy = {k: v[np.newaxis] for k, v in self.policy.wait(POLICY_TIMEOUT_MS).items()}
    self.run_time += .1 * (min(time.monotonic() - started, .1) - self.run_time)
    raw_pred = np.concatenate([*raw_vision.values(), *policy.values()], axis=1) if SEND_RAW_PRED else None
    outputs_dict = self.parser.parse_outputs(raw_vision | policy)
    if raw_pred is not None:
      outputs_dict['raw_pred'] = raw_pred
    return outputs_dict


def main(demo=False):
  cloudlog.warning("modeld init")

  vision = Vision()
  vision.start()
  atexit.register(vision.stop)

  params = Params()
  params.put_bool("ChestnutLoading", False)
  params.remove("ChestnutActive")

  gc.disable()

  st = time.monotonic()
  cloudlog.warning("loading model")
  model = ModelState(vision)

  # visionipc clients
  while True:
    available_streams = VisionIpcClient.available_streams("camerad", block=False)
    if available_streams:
      use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_NARROW_ROAD in available_streams
      main_wide_camera = VisionStreamType.VISION_STREAM_NARROW_ROAD not in available_streams
      break
    time.sleep(.1)

  vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_NARROW_ROAD
  vipc_client_main = VisionIpcClient("camerad", vipc_client_main_stream, True)
  vipc_client_extra = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
  cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

  while not vipc_client_main.connect(False):
    time.sleep(0.1)
  while use_extra_client and not vipc_client_extra.connect(False):
    time.sleep(0.1)

  cam_w, cam_h = vipc_client_main.width, vipc_client_main.height
  assert cam_w is not None and cam_h is not None
  cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({cam_w} x {cam_h})")
  if use_extra_client:
    cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

  with gpu_priority(WARP_PRIORITY):
    warp = Warp(cam_w, cam_h)
  vision.wait_ready()
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")

  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  def policy_loop():
    try:
      run_policy(vision, model, CP)
    except Exception:
      cloudlog.exception("policy thread failed, exiting modeld")
      os._exit(1)
  threading.Thread(target=policy_loop, daemon=True).start()
  config_realtime_process(7, 55)  # all modeld threads share Core 7; main + DSP preempt policy's CPU heads so the 80 ms DSP starts immediately

  sm = SubMaster(["deviceState", "narrowRoadCameraState", "extrinsicsCalibration"])
  images = ImageHistory()
  last_frame_id: int | None = None

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  extrinsics_calibration_seen = False
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()

  while True:
    # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
    while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
      buf_main = vipc_client_main.recv()
      meta_main = FrameMeta(vipc_client_main)
      if buf_main is None:
        break

    if buf_main is None:
      cloudlog.debug("vipc_client_main no frame")
      continue

    if use_extra_client:
      # Keep receiving extra frames until frame id matches main camera
      while True:
        buf_extra = vipc_client_extra.recv()
        meta_extra = FrameMeta(vipc_client_extra)
        if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
          break

      if buf_extra is None:
        cloudlog.debug("vipc_client_extra no frame")
        continue

      if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
        cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                         extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")

    else:
      # Use single camera
      buf_extra = buf_main
      meta_extra = meta_main

    sm.update(0)
    if sm.updated["extrinsicsCalibration"] and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
      device_from_calib_euler = np.array(sm["extrinsicsCalibration"].rpyCalib, dtype=np.float32)
      dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
      main_intrinsics = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
      model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
      has_wide_camera = use_extra_client or main_wide_camera
      extra_intrinsics = dc.wide_road.intrinsics if has_wide_camera else dc.narrow_road.intrinsics
      model_transform_extra = get_warp_matrix(device_from_calib_euler, extra_intrinsics, True).astype(np.float32)
      extrinsics_calibration_seen = True

    # the model's two images are 4 frames apart: always the even or always the odd frames
    if next_frame(last_frame_id, meta_main.frame_id) != meta_main.frame_id:
      continue
    last_frame_id = meta_main.frame_id

    warped = warp.run([np.frombuffer(buf.data, dtype=np.uint8) for buf in (buf_main, buf_extra)], [model_transform_main, model_transform_extra])
    vision.put(images.update(meta_main.frame_id, warped), (meta_main, meta_extra, extrinsics_calibration_seen))


def run_policy(vision: Vision, model: ModelState, CP: car.CarParams) -> None:
  config_realtime_process(7, 54)

  # messaging
  pm = PubMaster(["modelV2", "drivingModelData", "cameraOdometry"])
  sm = SubMaster(["carState", "narrowRoadCameraState", "driverMonitoringState", "carControl", "controlsState", "lateralDelay"])

  publish_state = PublishState()

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., FRAME_STEP / ModelConstants.MODEL_RUN_FREQ)
  last_vipc_frame_id = 0
  prev_long: float | None = None
  run_count = 0

  # TODO this needs more thought, use .2s extra for now to estimate other delays
  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()

  while True:
    vision_result = vision.get(.1)
    if vision_result is None:
      continue
    meta_main, meta_extra, extrinsics_calibration_seen = vision_result.tag

    sm.update(0)
    desire = DH.desire
    is_rhd = sm["driverMonitoringState"].isRHD
    lat_delay = sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS

    traffic_convention = np.zeros(2)
    traffic_convention[int(is_rhd)] = 1

    vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    if desire >= 0 and desire < ModelConstants.DESIRE_LEN:
      vec_desire[desire] = 1

    # tracked dropped frames
    contiguous = meta_main.frame_id - last_vipc_frame_id == FRAME_STEP
    vipc_dropped_frames = max(0, (meta_main.frame_id - last_vipc_frame_id) // FRAME_STEP - 1)
    last_vipc_frame_id = meta_main.frame_id
    frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
    if run_count < 10: # let frame drops warm up
      frame_dropped_filter.x = 0.
      frames_dropped = 0.
    run_count = run_count + 1

    frame_drop_ratio = frames_dropped / (1 + frames_dropped)

    # how old the image will be when the first message leaves
    frame_delay = time.monotonic() + model.run_time - meta_main.timestamp_eof * 1e-9
    action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
    lat_action_t = lat_delay + frame_delay + action_delay
    long_action_t = long_delay + frame_delay + action_delay
    inputs: dict[str, np.ndarray] = {
      'desire_pulse': vec_desire,
      'traffic_convention': traffic_convention,
      'action_t': np.array([lat_action_t, long_action_t], dtype=np.float32),
    }

    mt1 = time.perf_counter()
    result = model.run(meta_main.frame_id, vision_result, inputs)
    mt2 = time.perf_counter()
    msg_prev_long = prev_long if contiguous else None
    prev_long = float(result['action'][0, 1])
    model_execution_time = vision_result.dsp_time + mt2 - mt1
    if run_count % 100 == 0:  # the DSP must stay below 100 ms
      cloudlog.event("modeld_times", dsp=vision_result.dsp_time, policy=mt2 - mt1)

    posenet_send = messaging.new_message('cameraOdometry')
    fill_pose_msg(posenet_send, result, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, extrinsics_calibration_seen)
    pm.send('cameraOdometry', posenet_send)

    # a result is used for 100 ms: a second message 50 ms after the first
    first_sent = time.monotonic()
    for first in (True, False):
      if not first:
        time.sleep(max(0., first_sent + DT_MDL - time.monotonic()))
      now = time.monotonic()
      age = now - meta_main.timestamp_eof * 1e-9
      if not 0. <= age <= MAX_AGE:
        cloudlog.error(f"model result of frame {meta_main.frame_id} is {age:.3f} s old, not sent")
        break
      sm.update(0)
      v_ego = max(sm["carState"].vEgo, 0.)
      frame_id = sm["narrowRoadCameraState"].frameId
      model_output = message(result, age, v_ego, lat_action_t, 0. if first else now - first_sent, msg_prev_long)

      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')

      if not sm['carControl'].latActive:
        prev_action.desiredCurvature = sm['controlsState'].curvature
      action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego)
      prev_action = action
      fill_model_msg(modelv2_send, model_output, action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, extrinsics_calibration_seen, new_result=first)
      modelv2_send.modelV2.big = True

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob)
      modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
      modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction

      fill_driving_model_data(drivingdata_send, modelv2_send)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)

if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning("got SIGINT")
