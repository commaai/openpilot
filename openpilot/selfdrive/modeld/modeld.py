#!/usr/bin/env python3
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast
import base64
import ctypes
import gc
from functools import cached_property
import os
os.environ['GMMU'] = '0' # for chestnut fast loading, noop for qcom
os.environ.setdefault('AM_POWER_LIMIT', '100')
from tinygrad.device import Buffer, Device
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.realize import run_linear
from tinygrad.tensor import Tensor
from tinygrad.helpers import round_up
from tinygrad.uop.ops import UOp
if TYPE_CHECKING:
  from tinygrad.runtime.ops_amd import AMDDevice
import math
import pickle
import threading
import time
import numpy as np
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.hardware.usb import cable_connected, usb_host_connected
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.common.transformations.model import calib_from_sbigmodel_at, get_warp_matrix
from openpilot.selfdrive.navigation import model_map
from openpilot.selfdrive.navigation.odin import NAV_VECTOR_LEN, encode_nav_instruction
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, should_stop, smooth_value, get_curvature_from_plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_driving_model_data, fill_pose_msg, PublishState
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.helpers import chestnut_present, chestnut_compiled, load_model, wait_for_chestnut

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3
BIG_MODEL_TIMEOUT = 60
NAV_STALE_TIMEOUT = 1.5
TURN_DESIRES = [log.Desire.turnLeft, log.Desire.turnRight]


def get_desire_input(desire: np.ndarray, prev_desire: np.ndarray) -> np.ndarray:
  """Lane changes are a pulse on the rising edge, the model decides when they are completed. Turns are held while the blinker is on."""
  desire_input = np.where(desire - prev_desire > .99, desire, 0)
  desire_input[TURN_DESIRES] = desire[TURN_DESIRES]
  return desire_input


def wide_calib_from_model(metadata: Mapping[str, str]) -> np.ndarray | None:
  """The framing of the wide camera a model was trained on. None is the stock one. The model has to give both numbers."""
  fl, cy = metadata.get('sbigmodel_fl'), metadata.get('sbigmodel_cy')
  return calib_from_sbigmodel_at(float(fl), float(cy)) if fl is not None and cy is not None else None


def gate_nav_inputs(
  nav_map: np.ndarray,
  zero_nav_map: np.ndarray,
  nav_vec: np.ndarray,
  zero_nav_vec: np.ndarray,
  vec_desire: np.ndarray,
  *,
  has_map: bool,
  has_navigation: bool,
  map_ok: bool,
  nav_ok: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
  """Drop map and instruction together when either is stale/invalid so the model never sees half-valid nav inputs."""
  if has_map and has_navigation:
    active = map_ok and nav_ok
    if active:
      vec_desire[[1, 2, 5, 6]] = 0.0
    return (nav_map if active else zero_nav_map), (nav_vec if active else zero_nav_vec)
  if has_map:
    if map_ok:
      vec_desire[[1, 2, 5, 6]] = 0.0
    return (nav_map if map_ok else zero_nav_map), None
  if has_navigation:
    return None, (nav_vec if nav_ok else zero_nav_vec)
  return None, None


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


class ChestnutGpuState:
  # GPU metrics require modeld's GPU context
  def __init__(self, pm: PubMaster, big: bool):
    self.pm = pm
    self.big = big
    self.valid = True
    self.sends = 0
    self.metrics = {}

  @cached_property
  def power_limit(self) -> int:
    smu = cast("AMDDevice", Device["AMD"]).iface.dev_impl.smu
    return smu._send_msg(smu.smu_mod.PPSMC_MSG_GetPptLimit, 0, read_back_arg=True, timeout=100)

  def send(self) -> None:
    msg = messaging.new_message('chestnutGpuState')
    state = msg.chestnutGpuState
    self.sends += 1
    if self.big and "AMD" in Device._opened_devices and self.sends % 100 == 1:
      try:
        smu = cast("AMDDevice", Device["AMD"]).iface.dev_impl.smu
        metrics_t = smu.smu_mod.SmuMetricsExternal_t
        smu._send_msg(smu.smu_mod.PPSMC_MSG_TransferTableSmu2Dram, smu.smu_mod.TABLE_SMU_METRICS, timeout=100)
        metrics_buf = bytearray(smu.adev.vram.view(smu.driver_table_paddr, ctypes.sizeof(metrics_t))[:])
        metrics = metrics_t.from_buffer(metrics_buf).SmuMetrics
        self.metrics = {'tempC': metrics.AvgTemperature[smu.smu_mod.TEMP_HOTSPOT],
                        'memoryTempC': metrics.AvgTemperature[smu.smu_mod.TEMP_MEM],
                        'powerDrawW': metrics.AverageSocketPower,
                        'powerLimitW': self.power_limit,
                        'gpuUsagePercent': metrics.AverageGfxActivity,
                        'gpuClockMhz': metrics.AverageGfxclkFrequencyPostDs,
                        'fanSpeedRpm': metrics.AvgFanRpm}
        self.valid = True
      except Exception:
        if self.valid:
          cloudlog.exception("chestnut state read failed")
        self.valid = False
        self.metrics.clear()
    if self.big:
      for k, v in self.metrics.items():
        setattr(state, k, v)

    msg.valid = not self.big or (self.valid and bool(self.metrics))
    self.pm.send('chestnutGpuState', msg)


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


def input_view(buffer: Buffer, shape: tuple[int, ...], dtype: DType, offset: int) -> Tensor:
  view = buffer.view(math.prod(shape) * dtype.itemsize, offset).ensure_allocated()
  return Tensor(UOp.from_buffer(view, dtype)).reshape(shape)


def compile_copy(tensor: Tensor) -> Callable[[], Tensor]:
  fn, externs = Tensor.export(tensor)
  linked = Tensor.link(Tensor.compile(fn), externs)

  def copy():
    run_linear(linked, input_uops=externs, jit=True)
    return tensor
  return copy


class ModelState:
  prev_desire: np.ndarray  # for tracking the rising edge of the pulse

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool):
    jits = load_model('driving', chestnut)
    self.model_device = jits['input_specs']['new_img'][2]
    self.input_shapes = {name: (shape, np.dtype(dtype)) for name, (shape, dtype, _) in jits['input_specs'].items()}
    self.state_pairs = {name: f'next_{name}' for name in self.input_shapes if f'next_{name}' in jits['metadata']['output_shapes']}
    self.vision_input_names = ('img', 'big_img')
    self.output_slices = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))
    self.model_metadata = dict(jits['metadata']['metadata'])
    self.has_map = 'nav_map' in self.input_shapes
    self.has_navigation = 'navigation' in self.input_shapes
    self.nav_distance_mode = str(self.model_metadata.get('nav_distance_mode', 'linear'))
    self.nav_include_destination = str(self.model_metadata.get('nav_include_destination', '0')) == '1'
    self.nav_mode = str(self.model_metadata.get('nav_mode', ''))
    raw_hw = self.model_metadata.get('nav_heading_half_window')
    self.nav_heading_half_window = float(raw_hw) if raw_hw is not None else None
    self.calib_from_sbig = wide_calib_from_model(self.model_metadata)
    self.transform_extra = np.zeros((3, 3), dtype=np.float32)

    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.chestnut = chestnut

    stride, y_height, uv_height, _ = get_nv12_info(cam_w, cam_h)
    self.frame_copy_size = stride * (y_height + uv_height)
    warp_artifact = load_model(f'driving_warp_{cam_w}x{cam_h}', chestnut)
    self.zero_copy_warp = self.model_device.startswith('QCOM') and 'input_frame_0' in warp_artifact['input_specs']
    self.can_map_blob = self.zero_copy_warp and hasattr(Device[self.model_device].iface, 'map')
    self._blob_cache: dict[int, Tensor] = {}
    self._fallback_frames: list[Tensor] | None = None
    self.pack_inputs()
    self.run_warp = warp_artifact['run']
    self.run_model = jits['run']
    self.outputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize() for name, (shape, dtype, device) in jits['output_specs'].items()}
    self.copy_outputs = compile_copy(self.outputs['outputs'].to('CPU'))
    self.parser = Parser()

  def pack_inputs(self) -> None:
    # Pack host inputs into one upload to reduce USB transfer overhead for the eGPU.
    self.input_queues = {name: Tensor(np.zeros(shape, dtype=dtype), device=self.model_device).realize()
                         for name, (shape, dtype) in self.input_shapes.items() if name in self.state_pairs}
    shapes = {'tfm': (2, 3, 3)} | {name: shape for name, (shape, _) in self.input_shapes.items()
                                   if name not in self.state_pairs and name != 'new_img'}
    npy_size = sum(round_up(math.prod(shape) * 4, 128) for shape in shapes.values())
    total_size = npy_size if self.zero_copy_warp else npy_size + 2 * self.frame_copy_size
    if self.model_device.startswith('QCOM'):
      # QCOM KGSL/MSM allocations are CPU-mapped write-combining memory; stage inputs directly to avoid extra copies.
      self.input_device = Tensor(np.zeros(total_size, dtype=np.uint8), device=self.model_device).realize()
      self.packed_input = np.frombuffer(self.input_device._buffer().host.view(fmt='B').mv, dtype=np.uint8)
      self.copy_inputs: Callable[[], Tensor] = lambda: self.input_device
    else:
      self.packed_input = np.zeros(total_size, dtype=np.uint8)
      self.input_host = Tensor(self.packed_input, device='NPY')
      self.input_device = self.input_host.to(self.model_device)
      self.copy_inputs = compile_copy(self.input_device)
      self.copy_inputs()
    self.npy = {}
    offset = 0
    for name, shape in shapes.items():
      self.npy[name] = np.ndarray(shape, dtype=np.float32, buffer=self.packed_input, offset=offset)
      self.input_queues[name] = input_view(self.input_device._buffer(), shape, dtypes.float32, offset)
      offset += round_up(self.npy[name].nbytes, 128)
    tfm_tensor = self.input_queues.pop('tfm')
    if self.zero_copy_warp:
      self.frames = np.empty((0,), dtype=np.uint8)
      self.warp_inputs = {'M_inv': tfm_tensor}
    else:
      self.frames = self.packed_input[npy_size:].reshape(2, self.frame_copy_size)
      self.warp_inputs = {'input_frame': input_view(self.input_device._buffer(), self.frames.shape, dtypes.uint8, npy_size),
                          'M_inv': tfm_tensor}

  def slice_outputs(self, model_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
    return {k: model_outputs[np.newaxis, v] for k,v in output_slices.items()}

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    if self.zero_copy_warp:
      for i, key in enumerate(self.vision_input_names):
        buf = bufs[key]
        arr = np.frombuffer(buf.data, dtype=np.uint8, count=self.frame_copy_size)
        if self.can_map_blob and hasattr(buf, 'fd'):
          ptr = arr.ctypes.data
          if ptr not in self._blob_cache:
            self._blob_cache[ptr] = Tensor.from_blob(ptr, (self.frame_copy_size,), dtype='uint8', device=self.model_device)
          self.warp_inputs[f'input_frame_{i}'] = self._blob_cache[ptr]
        else:
          if self._fallback_frames is None:
            self._fallback_frames = [Tensor(np.zeros(self.frame_copy_size, dtype=np.uint8), device=self.model_device).realize() for _ in range(2)]
          np.copyto(np.frombuffer(self._fallback_frames[i]._buffer().host.view(fmt='B').mv, dtype=np.uint8), arr)
          self.warp_inputs[f'input_frame_{i}'] = self._fallback_frames[i]
        self.npy['tfm'][i] = transforms[key]
    else:
      for i, key in enumerate(self.vision_input_names):
        np.copyto(self.frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.frame_copy_size))
        self.npy['tfm'][i] = transforms[key]

    inputs['desire_pulse'][0] = 0
    self.npy['desire'][:] = get_desire_input(inputs['desire_pulse'], self.prev_desire)
    self.prev_desire[:] = inputs['desire_pulse']
    self.npy['traffic_convention'][:] = inputs['traffic_convention']
    self.npy['action_t'][:] = inputs['action_t']
    if self.has_map:
      nav_map = inputs.get('nav_map')
      if nav_map is not None:
        self.npy['nav_map'][:] = nav_map
      else:
        self.npy['nav_map'].fill(0.0)
    if self.has_navigation:
      navigation = inputs.get('navigation')
      if navigation is not None:
        self.npy['navigation'][:] = navigation
      else:
        self.npy['navigation'].fill(0.0)

    self.copy_inputs()
    self.input_queues['new_img'] = self.run_warp(**self.warp_inputs)
    self.run_model(output_buffers=self.outputs, **self.input_queues)
    if self.chestnut and (err := Device[cast(str, self.outputs['outputs'].device)].error_state.host.view(fmt='q')[0]):
      raise RuntimeError(f"chestnut failed with {err}")
    if after_enqueue is not None:
      after_enqueue()
    model_output = self.copy_outputs().numpy()[0]
    if self.chestnut and not np.all(np.isfinite(model_output)):
      raise RuntimeError("model output not finite")
    for name, next_name in self.state_pairs.items():
      self.input_queues[name], self.outputs[next_name] = self.outputs[next_name], self.input_queues[name]
    outputs_dict = self.parser.parse_outputs(self.slice_outputs(model_output, self.output_slices))

    if SEND_RAW_PRED:
      outputs_dict['raw_pred'] = model_output.copy()
    return outputs_dict

  def warmup(self) -> None:
    dummy_frames = {k: np.zeros(self.frame_copy_size, dtype=np.uint8) for k in self.vision_input_names}
    eye = np.eye(3, dtype=np.float32)
    dims = {'desire_pulse': ModelConstants.DESIRE_LEN, 'traffic_convention': 2, 'action_t': 2}
    self.run(dummy_frames, dict.fromkeys(self.vision_input_names, eye), {k: np.zeros(v, dtype=np.float32) for k, v in dims.items()})
    self.packed_input[:] = 0
    for key in self.state_pairs:
      # assign(0) would compile a kernel
      buf = self.input_queues[key]._buffer()
      buf.copy_from(Tensor(np.zeros(buf.nbytes, dtype=np.uint8), device='NPY')._buffer())
    self.prev_desire[:] = 0


def main(demo=False):
  cloudlog.warning("modeld init")

  # a cable is a chestnut on its way, unless a USB host is on it
  CHESTNUT = chestnut_compiled() and (chestnut_present() or (cable_connected() and not usb_host_connected()))
  if CHESTNUT:
    from tinygrad.runtime.ops_amd import AMDDevice
    AMDDevice.wait_timeout_ms = 3000
  params = Params()
  params.put_bool("ChestnutLoading", CHESTNUT)
  params.remove("ChestnutActive")

  gc.disable()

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

  st = time.monotonic()
  cloudlog.warning("loading model")
  model = None
  if CHESTNUT:
    big_model = None
    def load_big():
      nonlocal big_model
      try:
        wait_for_chestnut()
        m = ModelState(cam_w, cam_h, True)
        m.warmup()
        big_model = m
      except Exception:
        cloudlog.exception("big model load failed")
    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT)
    model = big_model
    if model is None and not params.get_bool("ChestnutRetry"):
      # a crank can cut the chestnut power during the load, retry once with an onroad cycle
      cloudlog.error("big model load failed, cycling onroad to retry")
      params.put_bool("ChestnutRetry", True)
      params.put_bool("OnroadCycleRequested", True)
    else:
      params.put_bool("ChestnutActive", model is not None)

  small_model = ModelState(cam_w, cam_h, False) if model is None or CHESTNUT else None
  if model is None:
    model = small_model
  assert model is not None
  params.put_bool("ChestnutLoading", False)
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")
  cloudlog.warning(f"wide camera framing from the model: {model.calib_from_sbig is not None}")

  config_realtime_process(7, 54)

  # messaging
  pub_socks = ["modelV2", "drivingModelData", "cameraOdometry"] + (["chestnutGpuState"] if CHESTNUT else [])
  pm = PubMaster(pub_socks)
  sm = SubMaster(["deviceState", "carState", "narrowRoadCameraState", "extrinsicsCalibration", "driverMonitoringState",
                  "carControl", "controlsState", "lateralDelay", "navInstruction"],
                 ignore_alive=["navInstruction"], ignore_avg_freq=["navInstruction"], ignore_valid=["navInstruction"])
  vipc_client_map = VisionIpcClient("mapsd", VisionStreamType.VISION_STREAM_MAP, True)
  last_map_connect = -1.0
  map_buf_shape = model.input_shapes['nav_map'][0] if model.has_map else (1, 1, 256, 256)
  nav_map_arr = np.zeros(map_buf_shape, dtype=np.float32)
  zero_nav_map_arr = np.zeros(map_buf_shape, dtype=np.float32)
  nav_vec_shape = model.input_shapes['navigation'][0] if model.has_navigation else (1, NAV_VECTOR_LEN)
  nav_vec_arr = np.zeros(nav_vec_shape, dtype=np.float32)
  zero_nav_vec_arr = np.zeros(nav_vec_shape, dtype=np.float32)
  last_map_ts = 0.0

  publish_state = PublishState()
  params = Params()
  chestnut_state = ChestnutGpuState(pm, model.chestnut) if CHESTNUT else None

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / ModelConstants.MODEL_RUN_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  extrinsics_calibration_seen = False
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()

  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  # TODO this needs more thought, use .2s extra for now to estimate other delays
  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()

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
    desire = DH.desire
    is_rhd = sm["driverMonitoringState"].isRHD
    frame_id = sm["narrowRoadCameraState"].frameId
    v_ego = max(sm["carState"].vEgo, 0.)
    lat_delay = sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS
    if sm.updated["extrinsicsCalibration"] and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
      device_from_calib_euler = np.array(sm["extrinsicsCalibration"].rpyCalib, dtype=np.float32)
      dc = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
      main_intrinsics = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
      model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
      has_wide_camera = use_extra_client or main_wide_camera
      extra_intrinsics = dc.wide_road.intrinsics if has_wide_camera else dc.narrow_road.intrinsics
      for m in (model, small_model):
        if m is not None:
          m.transform_extra = get_warp_matrix(device_from_calib_euler, extra_intrinsics, True, m.calib_from_sbig).astype(np.float32)
      extrinsics_calibration_seen = True

    traffic_convention = np.zeros(2)
    traffic_convention[int(is_rhd)] = 1

    vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    if desire >= 0 and desire < ModelConstants.DESIRE_LEN:
      vec_desire[desire] = 1

    # tracked dropped frames
    vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
    frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
    if run_count < 10: # let frame drops warm up
      frame_dropped_filter.x = 0.
      frames_dropped = 0.
    run_count = run_count + 1

    frame_drop_ratio = frames_dropped / (1 + frames_dropped)

    bufs = {name: buf_extra if 'big' in name else buf_main for name in model.vision_input_names}
    transforms = {name: model.transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
    frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
    action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
    lat_action_t = lat_delay + frame_delay + action_delay
    long_action_t = long_delay + frame_delay + action_delay
    inputs: dict[str, np.ndarray] = {
      'desire_pulse': vec_desire,
      'traffic_convention': traffic_convention,
      'action_t': np.array([lat_action_t, long_action_t], dtype=np.float32),
    }
    now_nav = time.monotonic()
    map_ok = False
    if model.has_map:
      if not vipc_client_map.is_connected() and (now_nav - last_map_connect) >= 1.0:
        last_map_connect = now_nav
        vipc_client_map.connect(False)
      if vipc_client_map.is_connected():
        mbuf = vipc_client_map.recv(timeout_ms=0)
        if mbuf is not None:
          if vipc_client_map.timestamp_sof > 0:
            if model.nav_mode == model_map.NAV_MODE:
              nav_map_arr[0], nav_vec_arr[0] = model_map.unpack(mbuf.data)
            else:
              nav_map_arr[:] = np.frombuffer(mbuf.data, dtype=np.uint8, count=nav_map_arr.size).reshape(nav_map_arr.shape)
            last_map_ts = now_nav
          else:
            nav_map_arr.fill(0.0)
            last_map_ts = 0.0
      if last_map_ts > 0.0 and (now_nav - last_map_ts) > NAV_STALE_TIMEOUT:
        nav_map_arr.fill(0.0)
        last_map_ts = 0.0
      map_ok = last_map_ts > 0.0
    nav_ok = False
    if model.nav_mode == model_map.NAV_MODE:
      nav_ok = map_ok  # the numbers came with the map
    elif model.has_navigation:
      ni = sm['navInstruction']
      nav_fresh = sm.recv_time['navInstruction'] > 0.0 and (now_nav - sm.recv_time['navInstruction']) <= NAV_STALE_TIMEOUT
      nav_ok = sm.valid['navInstruction'] and sm.alive['navInstruction'] and nav_fresh
      encode_nav_instruction(
        ni.maneuverType, ni.maneuverModifier, float(ni.maneuverDistance),
        valid=nav_ok, distance_mode=model.nav_distance_mode,
        include_destination=model.nav_include_destination, out=nav_vec_arr,
      )
    if model.has_map or model.has_navigation:
      gated_map, gated_nav = gate_nav_inputs(
        nav_map_arr, zero_nav_map_arr, nav_vec_arr, zero_nav_vec_arr, vec_desire,
        has_map=model.has_map, has_navigation=model.has_navigation, map_ok=map_ok, nav_ok=nav_ok,
      )
      if gated_map is not None:
        inputs['nav_map'] = gated_map
      if gated_nav is not None:
        inputs['navigation'] = gated_nav

    mt1 = time.perf_counter()
    try:
      send_chestnut = (chestnut_state is not None and
                       run_count % round(ModelConstants.MODEL_RUN_FREQ / SERVICE_LIST['chestnutGpuState'].frequency) == 0)
      model_output = model.run(bufs, transforms, inputs, chestnut_state.send if send_chestnut else None)
    except Exception:
      if not model.chestnut:
        raise
      # fallback to small model
      cloudlog.exception("big model failed, fall back to small")
      params.put_bool("ChestnutActive", False)
      model = small_model
      assert model is not None
      if chestnut_state is not None:
        chestnut_state.big = False
      run_count = 0
      model_output = None
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1

    if model_output is not None:
      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')
      posenet_send = messaging.new_message('cameraOdometry')

      if not sm['carControl'].latActive:
        prev_action.desiredCurvature = sm['controlsState'].curvature
      action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego)
      prev_action = action
      fill_model_msg(modelv2_send, model_output, action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, extrinsics_calibration_seen)
      modelv2_send.modelV2.big = model.chestnut

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob)
      modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
      modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction

      fill_driving_model_data(drivingdata_send, modelv2_send)
      fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, extrinsics_calibration_seen)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)
      pm.send('cameraOdometry', posenet_send)
    last_vipc_frame_id = meta_main.frame_id

if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning("got SIGINT")
