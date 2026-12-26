#!/usr/bin/env python3
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast
import base64
import ctypes
import gc
import hashlib
from pathlib import Path
from functools import cached_property
import os
os.environ['GMMU'] = '0' # for chestnut fast loading, noop for qcom
os.environ.setdefault('AM_POWER_LIMIT', '100')
from tinygrad.device import Buffer, Device
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.jit import CapturedJit
from tinygrad.codegen.compile import lower_and_compile
from tinygrad.tensor import Tensor
from tinygrad.helpers import round_up
from tinygrad.uop.ops import UOp
if TYPE_CHECKING:
  from tinygrad.runtime.ops_amd import AMDDevice
import json
import math
import pickle
import threading
from queue import SimpleQueue
import time
import numpy as np
from PIL import Image
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from opendbc.car.tesla.values import CAR as TESLA
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.hardware.usb import cable_connected, usb_host_connected
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, set_core_affinity, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, get_accel_from_plan_horizon, \
                                                     get_lane_center_curvature, should_stop, smooth_value, get_curvature_from_plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.lane_assist import LaneAssist, Switch as LaneAssistSwitch
from openpilot.selfdrive.modeld.parallax.audio import AudioBuffer
from openpilot.selfdrive.modeld.parallax.context.n0 import N0Context, is_n0, two_frame
from openpilot.selfdrive.modeld.parallax.context.runtime import Context as ParallaxContext
from openpilot.selfdrive.modeld.parallax.context.v4 import V4Context
from openpilot.selfdrive.modeld.parallax.heads.head import Head as ParallaxHead
from openpilot.selfdrive.modeld.parallax.heads import v4 as v4_module
from openpilot.selfdrive.modeld.parallax.heads.v4 import LEAD_T, V4Head, weights as v4_weights
from openpilot.selfdrive.modeld.parallax.navinput import FEATURE as NAV_FEATURE
from openpilot.selfdrive.modeld.parallax.plan_view import format_views
from openpilot.selfdrive.modeld.parallax.runner import BLINKER_T, ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.n0crops import Crops as N0Crops, TwoFrames as N0TwoFrames
from openpilot.selfdrive.modeld.parallax.vision.n0worker import PLANES_SHAPE as N0_PLANES, TWO_FRAME_SHAPE as N0_TWO_FRAMES, N0Worker
from openpilot.selfdrive.modeld.parallax.vision.side import SideStrips
from openpilot.selfdrive.modeld.parallax.reality.memory import ModelFeatures
from openpilot.selfdrive.modeld.parallax.vision.sidenet import CabinProcess, SideProcess, cabin_job, has_cabin, has_net as has_side_net, side_job
from openpilot.selfdrive.modeld.parallax.vision.taps import CHECKPOINT, SCHEMA, STOCK, WIDTH
from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_driving_model_data, fill_pose_msg, fill_xyzt, PublishState
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.helpers import MODELS_DIR, chestnut_present, chestnut_compiled, modeld_pkl_path, load_oob, wait_for_chestnut
from openpilot.tools.longitudinal_maneuvers.revanced.live import load_fits
from openpilot.tools.longitudinal_maneuvers.revanced.maneuvers import DesireTracker

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3
FIT_PULL_AWAY_SPEED = 0.3
BIG_MODEL_TIMEOUT = 60


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                          lat_action_t: float, long_action_t: float, v_ego: float,
                          plan_offset: FirstOrderFilter, lane_offset: FirstOrderFilter, lane_change: bool,
                          fit_accel: float | None, fit_slowdown: FirstOrderFilter,
                          fit_curvature: float | None = None) -> log.ModelDataV2.Action:
  plan, plan_stds = model_output['plan'][0], model_output['plan_stds'][0]
  action_accel = model_output['action'][0,1] if 'action' in model_output else None
  a_plan = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0], plan[:,Plan.ACCELERATION][:,0], ModelConstants.T_IDXS, action_t=long_action_t)
  if action_accel is not None:
    # the plan is off-policy, so it drifts above the speed the road needs. keep its changes, but the action's level
    a_plan -= plan_offset.update(a_plan - action_accel)
  # long uses the whole plan to slow down early, also for models with an action
  horizon = (plan[:,Plan.VELOCITY][:,0],
             plan[:,Plan.ACCELERATION][:,0],
             plan[:,Plan.POSITION][:,0],
             plan[:,Plan.POSITION][:,1],
             plan_stds[:,Plan.POSITION][:,0],
             np.array(ModelConstants.T_IDXS),
             long_action_t)
  desired_accel = get_accel_from_plan_horizon(a_plan, *horizon)
  if fit_accel is None:
    fit_slowdown.initialized = False
  else:
    # the fit to human driving replaces the near-term accel. plan long handles warm-up and dropped frames
    # the early slow down can switch on and off between frames, so filter only that part
    a_fit = fit_accel + fit_slowdown.update(get_accel_from_plan_horizon(fit_accel, *horizon) - fit_accel)
    # the fit sometimes wants to go too early while stopped, so the plan must agree to pull away
    desired_accel = min(a_fit, desired_accel) if v_ego < FIT_PULL_AWAY_SPEED else a_fit
  if 'action' not in model_output:
    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
  elif fit_curvature is not None:
    desired_curvature = fit_curvature
  else:
    desired_curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2
  lane_lines, lane_probs = model_output['lane_lines'][0,:,:,0], model_output['lane_lines_prob'][0,1::2]
  # off during lane changes, it would pull back to the old lane. the filter fades it out and back in
  lane_center = 0.0 if lane_change else get_lane_center_curvature(v_ego, plan[:,Plan.POSITION][:,0], plan[:,Plan.POSITION][:,1],
                                                                  np.array(ModelConstants.X_IDXS), lane_lines[1], lane_lines[2],
                                                                  lane_probs[1], lane_probs[2])
  desired_curvature += lane_offset.update(lane_center)
  stop = should_stop(v_ego, desired_accel)
  # Keep plan-long's filter on fallback. The fit already targets the near-term wheel response.
  if fit_accel is None:
    desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
  if v_ego > MIN_LAT_CONTROL_SPEED:
    desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, LAT_SMOOTH_SECONDS)
  else:
    desired_curvature = prev_action.desiredCurvature

  return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),
                                desiredAcceleration=float(desired_accel),
                                shouldStop=bool(stop),
                                actionAcceleration=float(action_accel if action_accel is not None else float('nan')))


def get_fit_input_action(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action, v_ego: float) -> log.ModelDataV2.Action:
  # same action as on master, the fit was trained on logs from master
  accel = model_output['action'][0,1]
  curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2 if v_ego > MIN_LAT_CONTROL_SPEED else prev_action.desiredCurvature
  return log.ModelDataV2.Action(desiredCurvature=float(curvature),
                                desiredAcceleration=float(smooth_value(accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)),
                                shouldStop=should_stop(v_ego, accel))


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
  jit = CapturedJit(tensor, Tensor.compile(fn), externs, [], [], {})
  return lambda: jit([], {})


# Big with Chestnut uses the Parallax v2 weights by default. It accepts only the measured augmented Big artifact.
# A missing or wrong artifact loads the stock Big model and the old action path.
PARALLAX_AMD_SHA256 = '878e30aee913f0a35290feb86d0073cb3fd31aee6df7f92b7d68837baeec82cb'
PARALLAX_MODEL_PATH = MODELS_DIR / 'big_driving_parallax_tinygrad.pkl'
# up to this many skipped or invalid frames in a row are bridged, more restarts the 1.5 s v3 warm-up
PARALLAX_MAX_BRIDGE = 2
PARALLAX_LOG_TIME = [-1e9]
NOT_FINITE_RETRIES = 1  # the frame is run again on the big model, about one frame late, before the fallback to the small model
NAV_SWITCH_PERIOD_S = .2  # the param NavigationEnabled is read this often
NAV_STALE_S = .5  # a map input for a time farther away than this is not used
SIDE_LOG_TIME = [-1e9]
SIDE_CUT_LIMIT = .015  # s, Big takes ~36 ms. On a comma four the cut takes 2.1 ms and the encode 4.4 ms (p99)
# one predictor instead of the three-seed average, to stay inside the 50 ms frame budget
PARALLAX_SEEDS = (43,)


def replay_graph(chestnut: bool):
  path = os.environ.get('PARALLAX_V3_MODEL', str(PARALLAX_MODEL_PATH))
  if not (chestnut and path):
    return None
  try:
    with Path(path).open('rb') as graph:
      if hashlib.file_digest(graph, 'sha256').hexdigest() != PARALLAX_AMD_SHA256:
        raise ValueError('Unrecognized Parallax replay graph')
    jits = load_oob(Path(path), True)
    metadata = jits['metadata']['metadata']
    if (metadata['model_checkpoint'] != CHECKPOINT or metadata['parallax_schema'] != SCHEMA or
        tuple(jits['output_specs']['outputs'][0]) != (1, WIDTH)):
      raise ValueError('Incompatible Parallax replay graph')
    # the V4 head (heads/v4.py) drives on Big; the current head only when V4 cannot be made. ParallaxV4 is not read
    try:
      runner = ParallaxRunner(context=V4Context(max_bridge=PARALLAX_MAX_BRIDGE), heads=V4Head())
      cloudlog.info("Parallax: V4 head")
      return jits, runner
    except Exception:
      cloudlog.exception('Parallax: V4 unavailable, using the current head')
    return jits, ParallaxRunner(context=ParallaxContext(max_bridge=PARALLAX_MAX_BRIDGE), heads=ParallaxHead(PARALLAX_SEEDS))
  except Exception:
    cloudlog.exception('Parallax v2 unavailable, using the stock Big model')
    return None


def prepare_side(runner, strips, rpy, buf, frame_id):
  """Cut the wide camera's side strips and encode them. After a failure or a slow cut, v3 runs this frame without them."""
  start = time.monotonic()
  try:
    strips.calibrate(rpy)
    luma = np.frombuffer(buf.data, dtype=np.uint8, count=buf.stride * buf.height).reshape(buf.height, buf.stride)
    cut = strips.extract(luma[:, :buf.width], runner.side_wide)
    cut, wide = cut if runner.side_wide else (cut, None)
    runner.prepare_side(frame_id, cut, wide=wide, encode=time.monotonic() - start < SIDE_CUT_LIMIT)
  except Exception:
    # a traceback every frame slows modeld down, log at most every 10 s
    if start - SIDE_LOG_TIME[0] > 10.:
      SIDE_LOG_TIME[0] = start
      cloudlog.exception('Parallax side strips failed')


def prepare_side_view(runner, *job):
  """The side view of a net with a process of its own: the process reads the wide camera. job: as sidenet.side_job"""
  try:
    runner.prepare_side_view(job[0], side_job(*job))
  except Exception:
    if time.monotonic() - SIDE_LOG_TIME[0] > 10.:
      SIDE_LOG_TIME[0] = time.monotonic()
      cloudlog.exception('Parallax side view failed')


def prepare_cabin(runner, frame_id, rpy, focal):
  """The driver camera's windows: their process reads the camera. After a failure the model runs without them."""
  try:
    runner.prepare_cabin(frame_id, cabin_job(frame_id, rpy, focal))
  except Exception:
    if time.monotonic() - DRIVER_LOG_TIME[0] > 10.:
      DRIVER_LOG_TIME[0] = time.monotonic()
      cloudlog.exception('Parallax driver camera windows failed')


DRIVER_LOG_TIME = [-1e9]


def prepare_driver(runner, client):
  """Take the newest driver-camera frame (the head's whole-frame driver view), resize its luma to 160x96 as training, encode the
  source frame's pair. Without a frame or after a failure, those slots have no driver cells."""
  start = time.monotonic()
  try:
    buf = client.recv(0)
    if buf is None:
      return
    luma = np.frombuffer(buf.data, dtype=np.uint8, count=buf.stride * buf.height).reshape(buf.height, buf.stride)[:, :buf.width]
    frame = np.asarray(Image.fromarray(luma).resize((160, 96), Image.BOX))
    runner.prepare_driver(client.frame_id, frame, encode=time.monotonic() - start < SIDE_CUT_LIMIT)
  except Exception:
    if start - DRIVER_LOG_TIME[0] > 10.:
      DRIVER_LOG_TIME[0] = start
      cloudlog.exception('Parallax driver frame failed')


class NavReader:
  """The newest map input from mapsd for a head that reads one, None = no map: the switch is off, no usable route, or stale."""
  def __init__(self, params):
    self.params = params
    self.sock = messaging.sub_sock('navModelInput', conflate=True)
    self.on, self.read_t = False, -math.inf
    self.feature, self.target_t = None, -math.inf

  def update(self, t):
    if t - self.read_t >= NAV_SWITCH_PERIOD_S:
      self.read_t, self.on = t, self.params.get_bool("NavigationEnabled")
    try:
      msg = messaging.recv_one_or_none(self.sock)
      if msg is not None:
        self.feature = np.array(msg.navModelInput.feature, dtype=np.float32) if msg.valid else None
        self.target_t = msg.navModelInput.targetMonoTime * 1e-9
    except Exception:
      self.feature = None
      parallax_log_failure()
    fresh = abs(t - self.target_t) < NAV_STALE_S
    usable = self.on and fresh and self.feature is not None and self.feature.shape == (NAV_FEATURE,) and np.isfinite(self.feature).all()
    return self.feature if usable else None


def parallax_action(runner, model_v2, row, car_state, curvature, fallback, valid, audio=None):
  """Select both controls from the same exposure. Preserve the stock diagnostic action field."""
  if runner is None:
    return fallback
  parallax_step(runner, model_v2, row, car_state, curvature, valid, audio)
  return parallax_output(runner, model_v2, fallback)


def parallax_log_failure():
  # a traceback every frame slows modeld down, log at most every 10 s
  now = time.monotonic()
  if now - PARALLAX_LOG_TIME[0] > 10.:
    PARALLAX_LOG_TIME[0] = now
    cloudlog.exception('Parallax replay frame rejected')


def parallax_begin(runner, frame_id, timestamp_eof, car_state, curvature, valid, audio=None):
  """For a head that reads no output of this frame's Big run (V4): its forecast during the Big wait. Returns
  (begun, forecast); parallax_step then adds the Big row (finish) or marks the frame missing."""
  speed = car_state.vEgo   # negative in reverse: the distance history counts it back
  if not (valid and math.isfinite(speed) and math.isfinite(curvature)):
    return False, None
  try:
    runner.set_blindspot(car_state.leftBlindspot, car_state.rightBlindspot)
    return True, runner.begin(frame_id, timestamp_eof, speed, curvature, car_state.leftBlinker, car_state.rightBlinker, audio=audio)
  except Exception:
    runner.reset()
    parallax_log_failure()
    return False, None


def parallax_step(runner, model_v2, row, car_state, curvature, valid, audio=None, early=None):
  """Run v3 on this frame. True while v3 drives: a new command, or its last one held through a short skip.
  early: parallax_begin's (begun, forecast) for a head that ran during the Big wait; None runs the whole step here."""
  # every frame tells which head runs, so a log never depends on when the ParallaxModelName param was written
  model_v2.parallaxHead = runner.heads.name
  result = None
  speed = car_state.vEgo   # negative in reverse: the distance history counts it back
  if early is not None:
    begun, forecast = early
    if begun:
      try:
        if valid and row is not None:
          runner.finish_later(row)
          result = forecast
        else:
          # no Big row for this frame: it is held as a skipped frame and its forecast is not used
          runner.finish_missing()
      except Exception:
        runner.reset()
        parallax_log_failure()
  # a skipped frame: the context bridges short gaps and restarts after longer ones
  elif valid and row is not None and math.isfinite(speed) and math.isfinite(curvature):
    try:
      runner.set_blindspot(car_state.leftBlindspot, car_state.rightBlindspot)
      result = runner.step_output(model_v2.frameId, model_v2.timestampEof, speed, curvature,
                                  car_state.leftBlinker, car_state.rightBlinker, row, audio=audio)
    except Exception:
      runner.reset()
      parallax_log_failure()
  return parallax_hold(runner, result)


def parallax_hold(runner, result):
  """Keep this frame's forecast as the head's command, or hold its last one through a short skip. True while the head drives."""
  if result is not None:
    runner.last_action, runner.last_plan, runner.held = result.as_action(), result.ui_plan(), 0
    runner.last_distance_plan, runner.last_requests, runner.last_reverse = result.ui_distance_plan(), result.blinker, result.reverse
    runner.last_scene = result.scene
  elif runner.last_action is not None and runner.held < PARALLAX_MAX_BRIDGE:
    # hold v3's last command through a short skip, switching to the old fit for one frame jerks the wheel
    runner.held += 1
  else:
    runner.last_action = runner.last_plan = runner.last_distance_plan = runner.last_requests = runner.last_reverse = runner.last_scene = None
  return runner.last_action is not None


def parallax_output(runner, model_v2, fallback):
  """v3's command from parallax_step, or the fallback when v3 does not drive."""
  if runner is None or runner.last_action is None:
    return fallback
  if runner.last_plan is not None:
    # the UI draws it and curve_speed slows down for its curves
    t, x, y, plan_speed, accel, heading = runner.last_plan.T.tolist()
    plan = {'t': t, 'x': x, 'y': y, 'speed': plan_speed, 'accel': accel, 'heading': heading}
    if runner.last_distance_plan is not None:
      distance, dx, dy, dheading, dtime = runner.last_distance_plan.T.tolist()
      plan.update(distance=distance, distanceX=dx, distanceY=dy, distanceHeading=dheading, distanceTime=dtime)
    model_v2.parallaxPlan = plan
  reverse = getattr(runner, 'last_reverse', None)
  if runner.last_requests is not None or reverse is not None:
    # selfdrived turns these into blinker / reverse request alerts
    requests = {'t': list(BLINKER_T)}
    if runner.last_requests is not None:
      left, right = runner.last_requests.T.tolist()
      requests.update(leftBlinkerProbs=left, rightBlinkerProbs=right)
    if reverse is not None:
      requests['reverseProbs'] = reverse.tolist()
    model_v2.modelRequests = requests
  scene = getattr(runner, 'last_scene', None)
  if scene is not None:
    # only the UI reads this field (lane lines, road edges and leads of the head)
    model_v2.parallaxScene = {
      'x': scene['x'].tolist(),
      'laneLinesY': scene['lane_y'].ravel().tolist(), 'laneLineStds': scene['lane_std'].ravel().tolist(), 'laneLineProbs': scene['lane_prob'].tolist(),
      'roadEdgesY': scene['edge_y'].ravel().tolist(), 'roadEdgeStds': scene['edge_std'].ravel().tolist(),
      'leads': [{'prob': float(p), 't': list(LEAD_T), 'x': lead[:, 0].tolist(), 'y': lead[:, 1].tolist(), 'v': lead[:, 2].tolist(), 'a': lead[:, 3].tolist()}
                for p, lead in zip(scene['lead_prob'], scene['lead'], strict=True)],
    }
  return log.ModelDataV2.Action(**runner.last_action, actionAcceleration=fallback.actionAcceleration)


# N0: the V4 head on our own vision encoder (EfficientNet-B0 on Big's warped crops) on the Chestnut. Big's network never runs; the
# stock small model runs on the comma's GPU for the pose (calibration, localizer), the UI's lane lines, the leads of the FCW alerts and
# the driver monitoring's disengage predictions, never for the command
N0_RESTART_CORES = {0, 1, 2, 3}   # the little cores: where the thread that starts a new N0 encoder process runs
N0_ENCODER_PATH = Path(__file__).parent / 'parallax' / 'vision' / 'n0_encoder_tinygrad.pkl'
# the own-vision steering switch (model settings, ParallaxOwnVisionSteer): the N0 head's package beside the V4 head's
N0_WEIGHTS = Path(__file__).parent / 'parallax' / 'n0' / 'parallax_v4.npz'
N0_MANIFEST = Path(__file__).parent / 'parallax' / 'n0' / 'parallax_v4.json'
N0_NAME = "Own vision (fleet, quick)"   # shown on the home screen and logged as modelV2.parallaxHead while the switch is on
# where gas and brake come from under N0: 'n0' (the N0 head drives both axes) or 'small' (the stock small model's own action)
N0_LONG = 'n0'


def n0_selected(params) -> bool:
  """the own-vision steering switch is on and the N0 package is an own-vision head: the V4 head module then reads the N0 package"""
  try:
    if not (params.get_bool("ParallaxOwnVisionSteer") and N0_WEIGHTS.exists() and N0_MANIFEST.exists()):
      return False
    v4_module.use_package(N0_WEIGHTS, N0_MANIFEST)
    if is_n0(v4_weights()):
      return True
    v4_module.use_package(v4_module.PACKAGE_WEIGHTS, v4_module.PACKAGE_MANIFEST)
    return False
  except Exception:
    cloudlog.exception('Parallax: cannot read the N0 package')
    v4_module.use_package(v4_module.PACKAGE_WEIGHTS, v4_module.PACKAGE_MANIFEST)
    return False


def n0_runner():
  try:
    runner = ParallaxRunner(context=N0Context(max_bridge=PARALLAX_MAX_BRIDGE), heads=V4Head())
    runner.heads.name = N0_NAME
    cloudlog.info("Parallax: N0 head (own vision)")
    return runner
  except Exception:
    cloudlog.exception('Parallax: N0 head unavailable')
    return None


def n0_carry(runner, features):
  """N0: add the encoder outputs (frame id, grid, early) of the frame begin() started last (the frame before this one; None = it has
  none: held as a skipped frame) to the head's context. modeld does it in the small model's wait, before this frame's begin(): the
  context begin() reads is the same as when the outputs are added at the end of their own frame. Outputs of any other frame than the
  one begin() started are not added (held as missing). True when that frame's outputs were added."""
  if runner.context.pending is None:   # no frame was started (invalid, or reset): nothing to add
    return False
  try:
    started = runner.context.pending[1]   # the frame id begin() started
    if features is not None and features[0] == started:
      runner.finish_features(features[1], features[2])
      return True
    if features is not None:
      cloudlog.error(f"N0 encoder outputs of frame {features[0]}, the context waits for frame {started}: held as missing")
    if runner.context.last_inputs is None:   # no frame to hold yet (the first frame of a context): start over
      runner.reset()
      return False
    runner.finish_missing()
  except Exception:
    runner.reset()
    parallax_log_failure()
  return False


def n0_step(runner, model_v2, early, carried):
  """N0's parallax_step: this frame's forecast is the command when its begin() ran and the frame before had its encoder outputs
  (as V4 drops the forecast of a frame without Big's row); else the last command is held through a short skip"""
  model_v2.parallaxHead = runner.heads.name
  begun, forecast = early if early is not None else (False, None)
  return parallax_hold(runner, forecast if begun and carried else None)


def n0_fallback(curvature):
  """the command while the N0 head has none: the measured curvature and no accel (selfdrived asks for a takeover); never another
  model's action"""
  return log.ModelDataV2.Action(desiredCurvature=float(curvature) if math.isfinite(curvature) else 0., desiredAcceleration=0.,
                                shouldStop=False)


def n0_plan_fields(model_v2, plan, v_ego):
  """modelV2's plan fields (the UI path, curve_speed's speed and yaw rate, radard's speed) from the N0 head's own plan (Forecast.ui_plan:
  t, x, y right, speed, accel, heading right in deg at the head's horizons), on the stock times. Without a plan (the neutral command):
  straight ahead at the measured speed, so no other model's plan reaches curve_speed"""
  if plan is None:
    t = np.asarray(ModelConstants.T_IDXS, np.float64)
    plan = np.column_stack((t, v_ego * t, 0. * t, np.full(len(t), v_ego), 0. * t, 0. * t))
  t, x, y, speed, accel, heading = (np.asarray(c, np.float64) for c in np.asarray(plan, np.float64).T)
  if t[0] > 0.:   # the plan starts at the car: t = 0 at the head's reference point, with the first speed and accel
    t, x, y, heading = np.r_[0., t], np.r_[0., x], np.r_[0., y], np.r_[0., heading]
    speed, accel = np.r_[speed[0], speed], np.r_[accel[0], accel]
  ts = np.asarray(ModelConstants.T_IDXS, np.float64)
  times = ts.tolist()
  zero = np.zeros(len(ts), np.float32)
  psi = np.radians(np.interp(ts, t, heading))
  # the head gives no spread: the stds the small model filled are replaced by 0, so no field mixes the two models
  fill_xyzt(model_v2.position, times, np.interp(ts, t, x), np.interp(ts, t, y), zero, zero, zero, zero)
  fill_xyzt(model_v2.velocity, times, np.interp(ts, t, speed), zero, zero)
  fill_xyzt(model_v2.acceleration, times, np.interp(ts, t, accel), zero, zero)
  fill_xyzt(model_v2.orientation, times, zero, zero, psi)
  fill_xyzt(model_v2.orientationRate, times, zero, zero, np.gradient(psi, ts))


def n0_small_long(action, small):
  """N0 steering with the stock small model's gas and brake: the N0 command's curvature, the small model's accel and stop request. The
  plan fields of modelV2 stay the small model's, so the planner's speed limits read the model whose accel it follows."""
  action.desiredAcceleration, action.shouldStop = small.desiredAcceleration, small.shouldStop
  return action


def n0_encoder():
  """N0's encoder process (vision/n0worker.py): the Chestnut runs in it, never in modeld; the encoder file is checked against the head's
  manifest there; a two-frame package's encoder takes the newest frame's crops and those of the frame before it"""
  return N0Worker(N0_ENCODER_PATH, json.loads(v4_module.MANIFEST.read_text()).get('encoder_sha256', ''),
                  planes_shape=N0_TWO_FRAMES if two_frame(v4_weights()) else N0_PLANES)


def lane_assist_step(action, assist, switch_on, drives, model_output, v_ego, lane_x, blinker, lane_change, lat_active):
  """The head's command plus the lane centering correction toward the ego lane lines of the model that ran on the comma (Big on V4,
  the stock small model under own vision), while the driver's switch is on. The same for every head the selector picks."""
  action.headCurvature = action.desiredCurvature
  action.laneAssistOn = switch_on
  if drives:
    lane_y, lane_probs = model_output['lane_lines'][0, 1:3, :, 0], model_output['lane_lines_prob'][0, 1::2][1:3]
    action.desiredCurvature = float(action.desiredCurvature + assist.update(
      v_ego, lane_x, lane_y[0], lane_y[1], lane_probs[0], lane_probs[1], blinker, lane_change, lat_active and switch_on))
  else:
    assist.reset()
  return action


class ModelState:
  prev_desire: np.ndarray  # for tracking the rising edge of the pulse

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool):
    replay = replay_graph(chestnut)
    self.parallax_row = None
    self.parallax_runner = None
    if replay is None:
      jits = load_oob(modeld_pkl_path(chestnut), chestnut)
    else:
      jits, self.parallax_runner = replay
    self.model_device = jits['input_specs']['new_img'][2]
    self.input_shapes = {name: (shape, np.dtype(dtype)) for name, (shape, dtype, _) in jits['input_specs'].items()}
    self.state_pairs = {name: f'next_{name}' for name in self.input_shapes if f'next_{name}' in jits['metadata']['output_shapes']}
    self.vision_input_names = ('img', 'big_img')
    self.output_slices = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))
    self.checkpoint = jits['metadata']['metadata'].get('model_checkpoint', '')

    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.chestnut = chestnut

    stride, y_height, uv_height, _ = get_nv12_info(cam_w, cam_h)
    self.frame_copy_size = stride * (y_height + uv_height)
    self.pack_inputs()
    with open(MODELS_DIR / f'{"big_" if chestnut else ""}driving_warp_{cam_w}x{cam_h}_tinygrad.pkl', 'rb') as f:
      self.run_warp = pickle.load(f)['run']
    self.run_warp.captured._linear = lower_and_compile(self.run_warp.captured._linear)
    self.run_model = jits['run']
    self.run_model.captured._linear = lower_and_compile(self.run_model.captured._linear)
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
    self.packed_input = np.zeros(npy_size + 2 * self.frame_copy_size, dtype=np.uint8)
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
    self.frames = self.packed_input[npy_size:].reshape(2, self.frame_copy_size)
    self.warp_inputs = {'input_frame': input_view(self.input_device._buffer(), self.frames.shape, dtypes.uint8, npy_size),
                        'M_inv': self.input_queues.pop('tfm')}

  def slice_outputs(self, model_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
    return {k: model_outputs[np.newaxis, v] for k,v in output_slices.items()}

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    for i, key in enumerate(self.vision_input_names):
      np.copyto(self.frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.frame_copy_size))
      self.npy['tfm'][i] = transforms[key]

    # Model decides when action is completed, so desire input is just a pulse triggered on rising edge
    inputs['desire_pulse'][0] = 0
    self.npy['desire'][:] = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    self.prev_desire[:] = inputs['desire_pulse']
    self.npy['traffic_convention'][:] = inputs['traffic_convention']
    self.npy['action_t'][:] = inputs['action_t']

    for attempt in range(NOT_FINITE_RETRIES + 1):
      self.copy_inputs()
      self.input_queues['new_img'] = self.run_warp(**self.warp_inputs)
      self.run_model(output_buffers=self.outputs, **self.input_queues)
      if self.chestnut and (err := Device[cast(str, self.outputs['outputs'].device)].error_state.host.view(fmt='q')[0]):
        raise RuntimeError(f"chestnut failed with {err}")
      if after_enqueue is not None and attempt == 0:
        after_enqueue()
      model_output = self.copy_outputs().numpy()[0]
      if not self.chestnut or np.all(np.isfinite(model_output[:STOCK])):
        break
      # the queues are swapped only after a good run, so the next attempt starts from the same state
      bad = [name for name, part in self.output_slices.items() if not np.all(np.isfinite(model_output[part]))]
      cloudlog.error(f"big model output not finite, attempt {attempt + 1}: {bad}")
    else:
      raise RuntimeError("model output not finite")
    for name, next_name in self.state_pairs.items():
      self.input_queues[name], self.outputs[next_name] = self.outputs[next_name], self.input_queues[name]
    return self._decode_output(model_output)

  def _decode_output(self, model_output: np.ndarray) -> dict[str, np.ndarray]:
    # Preserve raw taps before Parser modifies views in place. Never append them to rawPredictions.
    self.parallax_row = model_output.copy() if self.parallax_runner is not None and model_output.shape == (WIDTH,) else None
    if self.parallax_runner is not None:
      model_output = model_output[:STOCK]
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
    self.reset_queues()

  def reset_parallax(self) -> None:
    # Parallax v3 context only. Big keeps its recurrent state, like the drives v3 was trained on
    self.parallax_row = None
    if self.parallax_runner is not None:
      self.parallax_runner.reset()

  def reset_queues(self) -> None:
    self.reset_parallax()
    for key in self.state_pairs:
      self.input_queues[key].assign(0).realize()
    self.prev_desire[:] = 0


def model_submaster() -> SubMaster:
  # modeld samples the 100 Hz controls messages once per camera frame.
  return SubMaster(["deviceState", "carState", "narrowRoadCameraState", "extrinsicsCalibration", "driverMonitoringState",
                    "carControl", "controlsState", "lateralDelay"], frequency=ModelConstants.MODEL_RUN_FREQ)


class Ahead:
  """A second thread of modeld: the parts of a forecast that need nothing of this frame's pictures, on another core while modeld's own waits for the
  Chestnut's USB in the upload (it does not hold Python then). The forecast waits for them, so they change nothing but the time."""
  CORE = 6   # camerad's: the encoder of an own-vision model runs there too, and never together with this

  def __init__(self):
    self.work, self.done, self.busy = SimpleQueue(), SimpleQueue(), False
    threading.Thread(target=self.run, daemon=True).start()

  def run(self):
    set_core_affinity([self.CORE])
    while True:
      for part in self.work.get():
        try:
          part()
        except Exception:
          cloudlog.exception('Parallax: work ahead failed')
      self.done.put(None)

  def start(self, *parts):
    self.busy = True
    self.work.put(parts)

  def wait(self):
    if self.busy:
      self.done.get()
      self.busy = False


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
  # N0 (own vision): the head drives from our encoder on the Chestnut, the small model runs on the comma's GPU for everything else,
  # and neither Big's nor the small model's action is ever the command (without the encoder: the neutral command and a takeover alert)
  n0_mode = n0_selected(params)
  # before ChestnutActive: selfdrived raises no Big model alert under N0, and the model settings show the lane centering assist as
  # unavailable (it reads another model's lane lines)
  params.put_bool("ParallaxOwnVision", n0_mode)
  n0 = None
  head_n0 = n0_runner() if n0_mode else None
  n0_carried = False   # the frame before this one had its encoder outputs added
  n0_crops = N0Crops() if n0_mode else None   # the encoder's input: both cameras' crops, made on the CPU
  # a two-frame encoder's input: this frame's crops and the frame before's (crops are made for every valid frame)
  n0_pair = N0TwoFrames() if n0_mode and two_frame(v4_weights()) else None
  # the side view's net on the comma's own GPU, in a process of its own: it makes its graph (17 s) while Big loads
  side_process = SideProcess() if CHESTNUT and not n0_mode and has_side_net() else None
  # the same for the net on the driver camera's windows
  cabin_process = CabinProcess() if CHESTNUT and not n0_mode and has_cabin() else None
  # for the Reality View (parallax/reality), only when its toggle is on: a copy of the vision features after the driving output is sent
  reality_features = ModelFeatures() if params.get_bool("RealityView") else None
  if CHESTNUT:
    big_model = None
    def load_big():
      nonlocal big_model
      try:
        wait_for_chestnut()
        if n0_mode:   # the encoder process loads and warms up the encoder itself
          big_model = n0_encoder()
          return
        m = ModelState(cam_w, cam_h, True)
        m.warmup()
        big_model = m
      except Exception:
        cloudlog.exception("N0 encoder load failed" if n0_mode else "big model load failed")
    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT)
    if n0_mode:
      n0 = big_model
    else:
      model = big_model
    if big_model is None and not params.get_bool("ChestnutRetry"):
      # a crank can cut the chestnut power during the load, retry once with an onroad cycle
      cloudlog.error("chestnut model load failed, cycling onroad to retry")
      params.put_bool("ChestnutRetry", True)
      params.put_bool("OnroadCycleRequested", True)
    else:
      params.put_bool("ChestnutActive", big_model is not None)

  small_model = ModelState(cam_w, cam_h, False) if model is None or CHESTNUT else None
  if model is None:
    model = small_model
  assert model is not None
  if side_process is not None:
    if model.parallax_runner is not None:
      model.parallax_runner.side_net = side_process
    else:
      side_process.close()
  if cabin_process is not None:
    if model.parallax_runner is not None:
      model.parallax_runner.cabin_net = cabin_process
    else:
      cabin_process.close()
  params.put_bool("ChestnutLoading", False)
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting{' (N0)' if n0_mode else ''}")

  config_realtime_process(7, 54)

  # messaging
  pub_socks = ["modelV2", "drivingModelData", "cameraOdometry"] + (["chestnutGpuState"] if CHESTNUT else [])
  pm = PubMaster(pub_socks)
  sm = model_submaster()

  publish_state = PublishState()
  params = Params()
  # the home screen and the model settings show which Parallax head drives and the plan views it fills, nothing with the stock model
  shown = head_n0 if n0_mode else model.parallax_runner
  if shown is not None:
    params.put("ParallaxModelName", shown.heads.name)
    params.put("ParallaxPlanViews", format_views(shown.plan_views()))
  else:
    params.remove("ParallaxModelName")
    params.remove("ParallaxPlanViews")
  # under N0 modeld never opens the Chestnut (its encoder process does): no GPU state to send from here
  chestnut_state = ChestnutGpuState(pm, False if n0_mode else model.chestnut) if CHESTNUT else None
  n0_restart = {'count': 0, 'worker': None}   # one restart of a failed encoder process, made beside the frames

  def n0_fail(why):
    """the encoder process failed (dead, hung, wrong frame): no features from now on (the head holds its last command, then the neutral
    one and the takeover alert); the process is stopped and started again once, beside the frames"""
    nonlocal n0
    cloudlog.error(f"N0 encoder failed: {why}")
    old, n0 = n0, None
    params.put_bool("ChestnutActive", False)

    def restart(old=old):
      try:   # this thread has modeld's realtime scheduling and core: the new encoder process must start as an ordinary process
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.sched_setaffinity(0, N0_RESTART_CORES)
      except OSError:
        pass
      if old is not None:
        old.close()   # the Chestnut is free again before the new process opens it
      if n0_restart['count'] < 1:
        n0_restart['count'] += 1
        try:
          n0_restart['worker'] = n0_encoder()
        except Exception:
          cloudlog.exception("N0 encoder restart failed")
    threading.Thread(target=restart, daemon=True).start()

  def n0_in_wait(runner, fid, valid, cams, warps):
    """N0, all in the small model's wait: the encoder outputs of the frame before (done in the encoder process long ago) go into the
    context; then this frame's crops (made on the CPU as the training store makes them) go to the encoder process, whose outputs go
    into the context in the next frame's wait. An answer that is late, or for another frame, is held as a frame with no outputs."""
    nonlocal n0_carried
    features = None
    if n0 is not None:
      try:
        features = n0.collect()   # (frame id, grid, early) of the frame sent last, or None
      except Exception as e:
        n0_fail(e)
    n0_carried = n0_carry(runner, features)
    if n0 is not None and valid:
      try:
        free = n0.free()   # False: both slots still on earlier frames, this frame has no outputs
        if free or n0_pair is not None:   # a two-frame encoder keeps every frame's crops for the next frame
          planes = n0_crops.planes(cams, warps)
          if n0_pair is not None:
            planes = n0_pair.planes(planes, fid)
          if free:
            n0.enqueue(planes, fid)
      except Exception as e:
        n0_fail(e)

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / ModelConstants.MODEL_RUN_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  extrinsics_calibration_seen = False
  side_strips = None  # side-view strips of the wide camera for a Parallax head with a side input
  driver_client = None  # driver camera stream for a Parallax head with a driver view (connected on first use)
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
  prev_fit_action = log.ModelDataV2.Action()
  model_y = CP.carFingerprint == TESLA.TESLA_MODEL_Y
  # Preload the fallback so switching networks needs no file access and starts with an empty history.
  small_fits = load_fits(model_y, big=False)
  long_fit, lateral_fit = load_fits(model_y, big=True, checkpoint=model.checkpoint) if model.chestnut else small_fits
  desire_tracker = DesireTracker()
  plan_offset = FirstOrderFilter(0.0, 3.0, DT_MDL)
  fit_slowdown = FirstOrderFilter(0.0, 0.05, DT_MDL, initialized=False)
  lane_offset = FirstOrderFilter(0.0, 0.5, DT_MDL)
  lane_assist = LaneAssist()
  lane_switch = LaneAssistSwitch(params)
  # only a head with map weights reads the map
  nav_reader = NavReader(params) if shown is not None and getattr(shown.heads, 'has_nav', False) else None
  lane_x = np.array(ModelConstants.X_IDXS)

  DH = DesireHelper()
  # the head hears the last 1.6 s of the microphone; every message is kept, so the sockets are not conflated
  audio_sock = messaging.sub_sock('rawAudioData', conflate=False)
  alert_sock = messaging.sub_sock('selfdriveState', conflate=False)
  audio_buffer = AudioBuffer()
  ahead = Ahead()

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
    # audio up to the moment the frame's car state is read, as in training: drained now, its features made during the Big wait
    # (audio_features); any error only drops the audio for this frame
    audio_t_read = time.monotonic_ns()
    try:
      audio_msgs = (messaging.drain_sock(audio_sock), messaging.drain_sock(alert_sock))
    except Exception:
      audio_msgs = None
    audio_out = {}

    def audio_features(msgs=audio_msgs, t_read=audio_t_read, out=audio_out):
      if 'audio' in out:
        return out['audio']
      try:
        out['audio'] = None if msgs is None else audio_buffer.step(msgs[0], msgs[1], t_read, cloudlog.error)
      except Exception:
        out['audio'] = None
      if msgs is None or out['audio'] is None:
        audio_buffer.reset()
      return out['audio']
    # The driving model gets lane changes only. Parallax reads the blinkers directly.
    desire = DH.desire
    controls_valid = sm['carControl'].latActive and sm.all_checks(['carState', 'carControl', 'controlsState'])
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
      model_transform_extra = get_warp_matrix(device_from_calib_euler, extra_intrinsics, True).astype(np.float32)
      extrinsics_calibration_seen = True
      if has_wide_camera and side_strips is None:
        side_strips = SideStrips(dc.wide_road.intrinsics)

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
    transforms = {name: model_transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
    frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
    action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
    lat_action_t = lat_delay + frame_delay + action_delay
    long_action_t = long_delay + frame_delay + action_delay
    inputs: dict[str, np.ndarray] = {
      'desire_pulse': vec_desire,
      'traffic_convention': traffic_convention,
      'action_t': np.array([lat_action_t, long_action_t], dtype=np.float32),
    }

    parallax_valid = False
    # the head that drives: N0's on our encoder, else the one on Big (model.parallax_runner), else none (the stock model drives)
    head_runner = head_n0 if n0_mode else model.parallax_runner
    if head_runner is not None:
      head_runner.context.rhd = is_rhd
      if nav_reader is not None:
        head_runner.nav = nav_reader.update(time.monotonic())
      parallax_valid = (use_extra_client and abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) <= 10_000_000
                        and extrinsics_calibration_seen and sm.all_checks(['carState', 'controlsState'])
                        and math.isfinite(sm['controlsState'].curvature) and math.isfinite(sm['carState'].vEgo))
      try:
        if head_runner.context.discontinuous(meta_main.frame_id, meta_main.timestamp_eof):
          head_runner.reset() if n0_mode else model.reset_parallax()
      except ValueError:
        head_runner.reset() if n0_mode else model.reset_parallax()
        parallax_valid = False

    mt1 = time.perf_counter()
    try:
      send_chestnut = (chestnut_state is not None and
                       run_count % round(ModelConstants.MODEL_RUN_FREQ / SERVICE_LIST['chestnutGpuState'].frequency) == 0)
      after = chestnut_state.send if send_chestnut else None
      runner = head_runner
      if n0_mode and n0 is None and n0_restart['worker'] is not None:   # the restarted encoder process is ready
        n0, n0_restart['worker'] = n0_restart['worker'], None
        params.put_bool("ChestnutActive", True)
        cloudlog.warning("N0 encoder restarted")
      cameras_match = use_extra_client and abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) <= 10_000_000
      if runner is not None and getattr(runner.heads, 'side', None) is not None and side_strips is not None and cameras_match:
        # cut and encode the side strips while the GPU runs Big
        def after(send=after, runner=runner, strips=side_strips, rpy=device_from_calib_euler, buf=buf_extra, fid=meta_main.frame_id,
                  wide_fid=meta_extra.frame_id):
          if send is not None:
            send()
          if getattr(runner.side_net, 'takes_job', False):
            prepare_side_view(runner, fid, wide_fid, rpy, strips.intrinsics)
          else:
            prepare_side(runner, strips, rpy, buf, fid)
      if getattr(runner, 'cabin_net', None) is not None and extrinsics_calibration_seen:
        def after(send=after, runner=runner, fid=meta_main.frame_id, rpy=device_from_calib_euler, focal=dc.cabin.focal_length):
          if send is not None:
            send()
          prepare_cabin(runner, fid, rpy, focal)
      if runner is not None and getattr(runner.heads, 'dcam', None) is not None:
        if driver_client is None:
          driver_client = VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_DRIVER, True)
        if driver_client.is_connected() or driver_client.connect(False):
          # the driver frame after the strips, still inside the GPU wait (8.4 ms measured on the rack)
          def after(send=after, runner=runner, client=driver_client):
            if send is not None:
              send()
            prepare_driver(runner, client)
      # last in the GPU wait: the audio features, then for a head that reads no output of this frame's Big run (V4) its whole
      # forecast, so only adding the Big row to its context is left after Big (a frame over 50 ms makes modeld skip a frame)
      early_mode = runner is not None and getattr(runner.context, 'EARLY', False)
      early = (False, None) if early_mode else None

      def after(send=after, runner=runner, early_mode=early_mode, fid=meta_main.frame_id, eof=meta_main.timestamp_eof, valid=parallax_valid,
                cams=(buf_main, buf_extra), warps=(model_transform_main, model_transform_extra)):
        nonlocal early
        if send is not None:
          send()
        ahead.wait()
        audio = audio_features()
        if n0_mode and runner is not None:
          n0_in_wait(runner, fid, valid, cams, warps)
        if early_mode:
          early = parallax_begin(runner, fid, eof, sm['carState'], sm['controlsState'].curvature, valid, audio)
      if early_mode and not n0_mode:
        ahead.start(runner.finish_ahead, audio_features)
      model_output = model.run(bufs, transforms, inputs, after)
    except Exception:
      if not model.chestnut:
        raise
      # fallback to small model
      cloudlog.exception("big model failed, fall back to small")
      params.put_bool("ChestnutActive", False)
      model = small_model
      assert model is not None
      long_fit, lateral_fit = small_fits
      desire_tracker = DesireTracker()
      prev_fit_action = log.ModelDataV2.Action()
      plan_offset.x = lane_offset.x = 0.
      fit_slowdown.initialized = False
      if chestnut_state is not None:
        chestnut_state.big = False
      run_count = 0
      model_output = None
    ahead.wait()   # done already, except after a failure of the model
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1

    if model_output is not None:
      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')
      posenet_send = messaging.new_message('cameraOdometry')

      if not sm['carControl'].latActive:
        prev_action.desiredCurvature = sm['controlsState'].curvature
        prev_fit_action.desiredCurvature = sm['controlsState'].curvature
      # fill the message with the action from master first, the fit reads its inputs from the message
      if 'action' in model_output:
        prev_fit_action = get_fit_input_action(model_output, prev_fit_action, v_ego)
      fill_model_msg(modelv2_send, model_output, prev_fit_action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, extrinsics_calibration_seen)
      # the Chestnut runs the driving vision: Big, or under N0 our encoder
      modelv2_send.modelV2.big = (n0 is not None) if n0_mode else model.chestnut

      # Never pair a new plan with a stale action. LongFit checks camera continuity.
      fit_warm = False
      if not modelv2_send.valid or 'action' not in model_output or long_fit is None:
        if long_fit is not None:
          long_fit.reset()
        prev_fit_action = log.ModelDataV2.Action()
      else:
        fit_warm = long_fit.observe(modelv2_send.modelV2)

      # While v3 drives, the fits only keep their history. Their predictions cost about as much CPU as v3, and a frame over
      # 50 ms makes modeld skip a camera frame, which jerks Big's plan and so the wheel.
      if n0_mode:
        # N0: the forecast of this frame's begin() (its encoder outputs are added in the next frame's wait)
        parallax_drives = head_runner is not None and n0_step(head_runner, modelv2_send.modelV2, early if head_runner is runner else None,
                                                             n0_carried and parallax_valid and modelv2_send.valid)
      else:
        parallax_drives = model.parallax_runner is not None and parallax_step(
          model.parallax_runner, modelv2_send.modelV2, model.parallax_row, sm['carState'], sm['controlsState'].curvature,
          parallax_valid and modelv2_send.valid, audio_features(), early if model.parallax_runner is runner else None)
      if nav_reader is not None and head_runner is not None:
        modelv2_send.modelV2.parallaxNav = parallax_drives and head_runner.nav is not None
      # under N0 the fits never drive: they are not run
      fit_accel = long_fit.estimate() if fit_warm and not parallax_drives and not n0_mode else None

      fit_curvature = None
      if lateral_fit is not None and long_fit is not None and not n0_mode:
        ready = fit_warm and v_ego > MIN_LAT_CONTROL_SPEED
        active = ready and controls_valid and math.isfinite(sm['controlsState'].curvature)
        # Use this frame's input, before DesireHelper consumes the new predictions.
        command, age = desire_tracker.update(desire, modelv2_send.modelV2.frameId, sm['carState'], active)
        if ready and fit_accel is not None:
          fit_curvature = lateral_fit.curvature(long_fit.frames, v_ego, command, age)

      lane_change = DH.lane_change_state in (log.LaneChangeState.laneChangeStarting, log.LaneChangeState.laneChangeFinishing)
      if n0_mode:
        # N0: the head's command, else the neutral one
        action = parallax_output(head_runner, modelv2_send.modelV2, n0_fallback(sm['controlsState'].curvature))
        modelv2_send.modelV2.parallaxFallback = not parallax_drives
        if N0_LONG == 'small':
          n0_small_long(action, get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego, plan_offset,
                                                      lane_offset, False, None, fit_slowdown, None))
        else:
          n0_plan_fields(modelv2_send.modelV2, head_runner.last_plan if parallax_drives else None, v_ego)
      else:
        action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego, plan_offset, lane_offset,
                                       lane_change, fit_accel, fit_slowdown, fit_curvature)
        action = parallax_output(model.parallax_runner, modelv2_send.modelV2, action)
      # the ego lane lines keep the head's command near the lane center on the highway, while the driver's switch is on, for every head
      action = lane_assist_step(action, lane_assist, lane_switch.update(time.monotonic()), parallax_drives, model_output, v_ego, lane_x,
                                sm['carState'].leftBlinker or sm['carState'].rightBlinker, lane_change, sm['carControl'].latActive)
      prev_action = action
      modelv2_send.modelV2.action = action

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      if n0_mode:
        # no model starts a lane change or sets the blinkers under N0 (controlsd sets them from laneChangeState)
        modelv2_send.modelV2.meta.laneChangeState = log.LaneChangeState.off
        modelv2_send.modelV2.meta.laneChangeDirection = log.LaneChangeDirection.none
      else:
        DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob)
        modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
        modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction

      fill_driving_model_data(drivingdata_send, modelv2_send)
      fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, extrinsics_calibration_seen)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)
      pm.send('cameraOdometry', posenet_send)
      if reality_features is not None:
        reality_features.write(model.parallax_row, meta_main.frame_id)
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
