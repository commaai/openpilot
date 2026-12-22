"""The N0 head's car side (context/n0.py, modeld's N0 path): its vision inputs are training's mnx maths on our encoder's outputs (no
Big input anywhere), a missing command is held for 2 frames and then neutral (never another model's action), and the plan fields
modelV2 carries come from the head's own plan. Without an N0 package installed, the head weights are the package's with random mnx_*
projections and the Big-space context tables removed."""
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.parallax.context import n0 as n0_module
from openpilot.selfdrive.modeld.parallax.heads import v4
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.tests import test_v4
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.selfdrive.modeld.parallax.vision.n0crops import Crops, TwoFrames
from openpilot.selfdrive.modeld.parallax.vision.n0offline import N0Offline, camera_buffer
from openpilot.selfdrive.modeld.parallax.vision.side import SideStrips
from openpilot.selfdrive.modeld.parallax.vision import n0worker
from openpilot.selfdrive.modeld.parallax.vision.n0worker import N0Worker, N0WorkerError
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

FAKE = 'openpilot.selfdrive.modeld.parallax.tests.n0_fake_encoder:FakeEncoder'
PLANES = (2, 6, 128, 256)
BIG_SPACE = ("ctx.grid_mean", "ctx.grid_std", "ctx.mean", "ctx.std", "ctx.proj", "ctx.mass_mean", "ctx.mass_std", "ctx.past_proj", "ctx.past_mean")


@pytest.fixture
def n0_weights(monkeypatch):
  w = dict(v4.weights())
  if not n0_module.is_n0(w):
    w = {k: v for k, v in w.items() if k not in BIG_SPACE}
    rng = np.random.default_rng(0)
    for name, (o, i) in (("mnx_grid", (512, 256)), ("mnx_sum", (64, 512)), ("mnx_cell", (24, 256))):
      w[name + ".weight"] = rng.normal(0., 1. / i**.5, (1, o, i)).astype(np.float32)
      w[name + ".bias"] = rng.normal(0., .1, (1, o)).astype(np.float32)
  monkeypatch.setattr(v4, "weights", lambda: w)
  monkeypatch.setattr(n0_module.v4_module, "weights", lambda: w)
  return w


def features(rng):
  return rng.normal(0., 1., (32, 256)).astype(np.float32), rng.normal(0., 1., (128, 256)).astype(np.float32)


def run(runner, frames, rng, skip=()):
  """begin / finish_features over frames; returns the stored features by frame and the last forecast"""
  stored, forecast = {}, None
  for f in frames:
    if f in skip:
      continue
    out = runner.begin(f, f * 50_000_000, 12., .001, False, False)
    stored[f] = features(rng)
    runner.finish_features(*stored[f])
    forecast = out if out is not None else forecast
  return stored, forecast


def test_vision_inputs_are_training_maths(n0_weights):
  runner = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  stored, forecast = run(runner, range(1000, 1300), np.random.default_rng(1), skip={1200})
  assert forecast is not None and np.isfinite(forecast.as_action()["desiredCurvature"])
  ctx = runner.context
  _, _, _, summary, grid, _, _, cells, mask = ctx._inputs()
  src = int(ctx.source_frame)
  g0 = stored[src][0] @ ctx.grid_w.T + ctx.grid_b
  np.testing.assert_allclose(grid[0], g0, atol=1e-5)   # the source frame: float32
  np.testing.assert_allclose(summary[0], g0.mean(0) @ ctx.sum_w.T + ctx.sum_b, atol=1e-5)
  grids, ok = ctx.past_inputs
  for k in range(1, ctx.past_count + 1):
    frame = src - 4 * ctx.past_stride * k
    if frame in stored:   # history: the binary16 grid, projected
      ref = stored[frame][0].astype(np.float16).astype(np.float32) @ ctx.grid_w.T + ctx.grid_b
      assert ok[k - 1]
      np.testing.assert_allclose(grids[k - 1], ref, atol=1e-5)
    else:   # the skipped frame has no grid: masked
      assert not ok[k - 1] and not grids[k - 1].any()
  # cells: columns 24-30 come from Big's grid in V4 (occupancy mass, depth): 0 here; 0-23 are mnx_cell of the slot frames
  assert not cells[0, ..., 24:31].any()
  assert cells[0, mask[0], :, :24].any()


@pytest.mark.parametrize("cells_off", [False, True])
def test_now_only_package_reads_the_current_frame(n0_weights, cells_off):
  """a now-only package (ctx.now_only) reads no memory content, no past grids and no content in cell slots 1-7, as its training;
  with ctx.cells_off (N0A) no content in cell slot 0 either. The slot geometry and the slot mask stay."""
  n0_weights["ctx.now_only"] = np.ones(1, np.float32)
  if cells_off:
    n0_weights["ctx.cells_off"] = np.ones(1, np.float32)
  runner = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  assert runner.context.now_only and runner.context.cells_off == cells_off
  run(runner, range(1000, 1300), np.random.default_rng(1))
  ctx = runner.context
  _, _, _, _, _, older, available, cells, mask = ctx._inputs()
  assert not older[0, :, :64].any() and older[0, :, 64:].any() and not available.any()
  if ctx.past_count:
    assert not ctx.past_inputs[0].any() and not ctx.past_inputs[1].any()
  assert not cells[0, 1:, :, :24].any() and cells[0, 0, :, :24].any() != cells_off
  assert cells[0, mask[0], :, 31:].any() and mask.any()


def test_missing_command_is_held_then_neutral(n0_weights):
  runner = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  rng = np.random.default_rng(2)
  car = SimpleNamespace(vEgo=12., leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False)
  model = log.ModelDataV2.new_message()
  actions = []
  previous = None   # the encoder outputs of the frame before, added in this frame's wait (modeld's order)
  for f in range(2000, 2060):
    carried = modeld.n0_carry(runner, previous)
    early = modeld.parallax_begin(runner, f, f * 50_000_000, car, .001, True)
    drives = modeld.n0_step(runner, model, early, carried)
    action = modeld.parallax_output(runner, model, modeld.n0_fallback(.0123))
    actions.append((drives, action.desiredCurvature, action.desiredAcceleration))
    previous = None if f >= 2049 else (f, *features(rng))   # the encoder gives no outputs from frame 2049 on
  assert actions[49][0], "the head drives before the encoder stops"
  head = actions[49][1:]
  assert actions[50][0] and actions[51][0] and actions[50][1:] == actions[51][1:] == head   # held 2 frames
  for drives, curvature, accel in actions[52:]:   # then neutral: the measured curvature, no accel
    assert not drives and curvature == pytest.approx(.0123) and accel == 0.


class ScheduledWorker:
  """N0Worker's queue on a frame clock: frames are run in order, each for its run time in frames (late ones longer than a frame), with
  at most n0worker.SLOTS sent and not answered; collect() at frame time t gives the newest answer done by then"""
  def __init__(self, rng, late):
    self.rng, self.late, self.now = rng, late, 0.
    self.busy, self.done_at = [], 0.

  def free(self):
    return len(self.busy) < n0worker.SLOTS

  def enqueue(self, planes, frame_id):
    assert self.free()
    run = 1.3 if frame_id in self.late else .4
    self.done_at = max(self.done_at, self.now) + run
    self.busy.append((frame_id, self.done_at))

  def collect(self):
    newest = None
    while self.busy and self.busy[0][1] <= self.now:
      newest = self.busy.pop(0)[0]
    return None if newest is None else (newest, *features(self.rng))


def drive(late):
  """modeld's N0 order per frame (collect, carry, enqueue, begin, step) for frames 4000-4099 with the given late frames; the frames
  without the frame before's outputs and the frames the head does not drive (fallback), after the warm-up"""
  runner = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  rng = np.random.default_rng(5)
  worker = ScheduledWorker(rng, late)
  car = SimpleNamespace(vEgo=12., leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False)
  model = log.ModelDataV2.new_message()
  missing, fallback = [], []
  for i, f in enumerate(range(4000, 4100)):
    worker.now = i + .1   # the small model's wait, 0.1 frame into the frame
    carried = modeld.n0_carry(runner, worker.collect())
    if worker.free():
      worker.enqueue(None, f)
    early = modeld.parallax_begin(runner, f, f * 50_000_000, car, .001, True)
    drives = modeld.n0_step(runner, model, early, carried)
    if f >= 4050:
      if not carried:
        missing.append(f)
      if not drives:
        fallback.append(f)
  return missing, fallback


def test_late_answer_costs_only_its_frame(n0_weights):
  """a late answer (1.3 frames, as the car's 65 ms ones) loses only its own frame: the next frame is in the other slot and answered in
  time. The head holds its command over 2 frames: 2 late answers in a row, or 2 frames apart (the car's bursts), are bridged; 3 in a
  row (a backlog) is the fallback (the alert)"""
  assert drive(()) == ([], [])
  assert drive((4060,)) == ([4061], [])   # frame 4060's outputs, added in frame 4061's wait, are missing
  assert drive((4060, 4070)) == ([4061, 4071], [])
  assert drive((4060, 4062)) == ([4061, 4063], [])   # with one slot: 4061-4064 missing and 4063-4064 fallback
  assert drive((4060, 4061)) == ([4061, 4062], [])
  missing, fallback = drive((4060, 4061, 4062))
  assert missing == [4061, 4062, 4063, 4064] and fallback == [4063, 4064]


def test_carry_matches_finishing_at_frame_end(n0_weights):
  """adding a frame's encoder outputs in the next frame's wait gives the same forecasts as adding them at the end of their frame"""
  rng = np.random.default_rng(3)
  feats = {f: features(rng) for f in range(3000, 3100)}
  a = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  b = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  for f in range(3000, 3100):
    fa = a.begin(f, f * 50_000_000, 9., .002, False, False)
    a.finish_features(*feats[f])
    if f > 3000:
      modeld.n0_carry(b, (f - 1, *feats[f - 1]))
    fb = b.begin(f, f * 50_000_000, 9., .002, False, False)
    assert (fa is None) == (fb is None)
    if fa is not None:
      assert fa.as_action() == fb.as_action()


def test_plan_fields_are_the_heads_plan():
  t = np.array([.25, .5, 1., 1.5, 2., 3., 4., 6., 8., 10.])
  plan = np.column_stack((t, 10. * t, .05 * t**2, np.full(len(t), 10.), np.zeros(len(t)), 2. * t))
  model = log.ModelDataV2.new_message()
  modeld.n0_plan_fields(model, plan, 10.)
  assert list(model.position.t) == pytest.approx(ModelConstants.T_IDXS)
  np.testing.assert_allclose(model.velocity.x, 10., atol=1e-6)
  assert model.position.x[0] == 0. and model.position.x[-1] == pytest.approx(100., abs=1e-3)
  np.testing.assert_allclose(np.degrees(model.orientationRate.z), 2., atol=1e-3)   # heading 2 deg/s right
  # no plan (the neutral command): straight ahead at the measured speed, no yaw for curve_speed
  modeld.n0_plan_fields(model, None, 7.)
  np.testing.assert_allclose(model.velocity.x, 7., atol=1e-6)
  assert not np.any(model.orientationRate.z) and not np.any(model.position.y)


def test_offline_runner_is_the_car_path(n0_weights):
  """vision/n0offline.py (the car's per-frame N0 path for offline feeds) gives the same commands as modeld's functions in modeld's
  order with the same encoder outputs: the side strips first, the frame's crops to the encoder, its outputs into the context in the next
  frame"""
  rng = np.random.default_rng(5)
  table = {}

  def encoder(planes):   # a stand-in encoder: features drawn per frame (the crops' content does not matter here)
    key = int(planes[0, 0, 0, 0]) * 256 + int(planes[1, 0, 0, 0])
    if key not in table:
      table[key] = rng.normal(0., 1., (160, 256)).astype(np.float32)
    return table[key]

  dc = DEVICE_CAMERAS[('mici', 'os04c10')]
  off = N0Offline(encoder=encoder)
  off.warps([0., 0., 0.], dc.narrow_road.intrinsics, dc.wide_road.intrinsics)
  ref = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  strips = SideStrips(dc.wide_road.intrinsics) if getattr(ref.heads, 'side', None) is not None else None
  car = SimpleNamespace(vEgo=9., leftBlinker=False, rightBlinker=False, leftBlindspot=False, rightBlindspot=False)
  model = log.ModelDataV2.new_message()
  w, h = dc.narrow_road.width, dc.narrow_road.height
  previous = None
  for f in range(3000, 3040):
    y = np.full((h, w), f % 251, np.uint8)
    uv = np.full((h // 2, w), (f * 7) % 253, np.uint8)
    bufs = (camera_buffer(y, uv), camera_buffer(y, uv))
    action, _, drives = off.step(f, f * 50_000_000, 9., .002, False, False, bufs)
    if strips is not None:   # modeld's order: the side strips first
      modeld.prepare_side(ref, strips, np.zeros(3, np.float32), bufs[1], f)
    carried = modeld.n0_carry(ref, previous)
    early = modeld.parallax_begin(ref, f, f * 50_000_000, car, .002, True)
    want_drives = modeld.n0_step(ref, model, early, carried)
    want = modeld.parallax_output(ref, model, modeld.n0_fallback(.002))
    feats = off.features[1:]
    previous = (f, *feats)
    assert drives == want_drives
    assert action.desiredCurvature == want.desiredCurvature and action.desiredAcceleration == want.desiredAcceleration
  assert drives and np.isfinite(action.desiredCurvature)


def test_two_frames_are_the_newest_then_the_frame_before():
  """a two-frame encoder's input: the newest frame's planes, then the planes of frame id - 1; with no planes of that frame (the first
  frame, a skipped or invalid one) the newest frame stands in for it (a zero difference), as training fills a missing previous frame"""
  pair = TwoFrames()
  frame = {f: np.full(PLANES, f, np.uint8) for f in range(10, 16)}
  for f, prev in ((10, 10), (11, 10), (12, 11), (14, 14), (15, 14)):   # frame 13 has no planes
    out = pair.planes(frame[f], f)
    assert out.shape == n0worker.TWO_FRAME_SHAPE
    assert (out[:, :6] == f).all() and (out[:, 6:] == prev).all(), (f, prev)


def test_two_frame_package_feeds_both_frames(n0_weights, monkeypatch):
  """an N0 package with ctx.two_frame: the offline car path (and modeld) gives the encoder this frame's crops and the frame before's;
  a one-frame package gives this frame's crops only"""
  dc = DEVICE_CAMERAS[('mici', 'os04c10')]
  w, h = dc.narrow_road.width, dc.narrow_road.height
  for flag in (False, True):
    weights = dict(n0_weights)
    if flag:
      weights["ctx.two_frame"] = np.ones(1, np.float32)
    else:
      weights.pop("ctx.two_frame", None)
    assert n0_module.two_frame(weights) == flag
    for module in (v4, n0_module.v4_module):
      monkeypatch.setattr(module, "weights", lambda weights=weights: weights)
    monkeypatch.setattr(modeld, "v4_weights", lambda weights=weights: weights)
    seen = []

    def encoder(planes, seen=seen):
      seen.append(np.array(planes))
      return np.zeros((160, 256), np.float32)

    off = N0Offline(encoder=encoder)
    off.warps([0., 0., 0.], dc.narrow_road.intrinsics, dc.wide_road.intrinsics)
    for f in range(100, 104):
      y = np.full((h, w), f, np.uint8)
      off.step(f, f * 50_000_000, 9., .002, False, False, (camera_buffer(y, y[:h // 2]), camera_buffer(y, y[:h // 2])))
    assert all(p.shape == (n0worker.TWO_FRAME_SHAPE if flag else PLANES) for p in seen)
    if flag:   # luma planes hold the frame's value: the newest frame, then the one before (the first frame: itself)
      assert [(int(p[0, 0, 0, 0]), int(p[0, 6, 0, 0])) for p in seen] == [(100, 100), (101, 100), (102, 101), (103, 102)]


def test_worker_two_frame_round_trip():
  """the encoder process of a two-frame encoder: slots of [2, 12, 128, 256], handed to the encoder with that shape"""
  w = N0Worker(Path('0'), '', FAKE, planes_shape=n0worker.TWO_FRAME_SHAPE)
  try:
    for f in (20, 21):
      w.enqueue(np.full(n0worker.TWO_FRAME_SHAPE, f, np.uint8), f)
      frame, grid, _ = w.collect(timeout=5.)
      assert frame == f and grid[0, 0] == f
  finally:
    w.close()


def test_crops_equal_the_training_warp():
  """the encoder's input made on the car (vision/n0crops.py, from camerad's NV12 buffers) equals the training store's crops
  (dense_build.warp, cv2's nearest warp) on every pixel: fixtures_n0crops.npz holds a real calibration's two warps and the training
  warp's planes of a random frame (numpy seed 7, the I420 rows Y, U, V)"""
  with np.load(Path(__file__).with_name("fixtures_n0crops.npz")) as z:
    m, want = z["M"], z["planes"]
  w, h = 1344, 760
  yuv = np.random.default_rng(7).integers(0, 256, (h * 3 // 2, w), dtype=np.uint8)
  stride, y_height, _, size = get_nv12_info(w, h)
  buf = np.zeros(size, np.uint8)
  buf[:stride * h].reshape(h, stride)[:, :w] = yuv[:h]
  uv = buf[stride * y_height:stride * y_height + stride * (h // 2)].reshape(h // 2, stride)
  uv[:, 0:w:2], uv[:, 1:w:2] = yuv[h:h + h // 4].reshape(h // 2, w // 2), yuv[h + h // 4:].reshape(h // 2, w // 2)
  cam = SimpleNamespace(width=w, height=h, stride=stride, uv_offset=stride * y_height, data=buf.tobytes())
  crops = Crops(background=False)
  np.testing.assert_array_equal(crops.planes((cam, cam), m), want)
  # a new matrix is computed beside the frames: until it is ready the last indices are used, then the new ones
  bg = Crops()
  bg.planes((cam, cam), m)
  shifted = m.copy()
  shifted[:, 0, 2] += 3.
  first = bg.planes((cam, cam), shifted).copy()
  for _ in range(200):
    if not bg.lag():
      break
    time.sleep(.01)
  np.testing.assert_array_equal(bg.planes((cam, cam), shifted), Crops(background=False).planes((cam, cam), shifted))
  assert first.shape == (2, 6, 128, 256)


def test_outputs_of_another_frame_are_not_added(n0_weights):
  """encoder outputs for any frame but the one begin() started are held as missing, never mixed in"""
  runner = ParallaxRunner(context=n0_module.N0Context(max_bridge=2), heads=v4.V4Head())
  rng = np.random.default_rng(4)
  for f in range(5000, 5003):
    runner.begin(f, f * 50_000_000, 9., 0., False, False)
    assert modeld.n0_carry(runner, (f, *features(rng)))
  runner.begin(5003, 5003 * 50_000_000, 9., 0., False, False)
  assert not modeld.n0_carry(runner, (5002, *features(rng)))
  assert runner.context.pending is None and not runner.context.views[-1][5]   # held, marked not real


def exited(pid):
  """the process is gone (or a zombie nobody has reaped yet)"""
  try:
    return Path(f'/proc/{pid}/status').read_text().split('State:')[1].split()[0] == 'Z'
  except FileNotFoundError:
    return True


def test_worker_round_trip_and_death():
  """answers carry the frame id they were made from; at most SLOTS frames at a time; a dead process is an error, not a hang"""
  w = N0Worker(Path('0'), '', FAKE)
  try:
    if os.cpu_count() > n0worker.WORKER_CORE:
      assert os.sched_getaffinity(w.pid) == {n0worker.WORKER_CORE}
    for f in (10, 11, 12):
      assert w.free()
      w.enqueue(np.full(PLANES, f, np.uint8), f)
      frame, grid, early = w.collect(timeout=5.)
      assert frame == f and grid.shape == (32, 256) and early.shape == (128, 256) and grid[0, 0] == f == early[-1, -1]
    assert w.collect() is None   # nothing sent
    w.enqueue(np.full(PLANES, 13, np.uint8), 13)
    assert w.free()   # a second frame before the first is answered: the other slot
    w.enqueue(np.full(PLANES, 14, np.uint8), 14)
    assert not w.free()
    with pytest.raises(N0WorkerError):   # a third
      w.enqueue(np.zeros(PLANES, np.uint8), 15)
    frame, grid, _ = w.collect(timeout=5.)   # the newest answer; the older one is read and dropped
    assert frame == 14 and grid[0, 0] == 14 and w.free() and w.collect() is None
    pid = w.pid
    os.kill(pid, signal.SIGKILL)
    with pytest.raises(N0WorkerError):
      for f in range(16, 19):
        w.enqueue(np.zeros(PLANES, np.uint8), f)
        w.collect(timeout=1.)
  finally:
    w.close()
  assert exited(pid)


def test_worker_core_is_not_the_ui_or_modeld_core():
  """the encoder process has ordinary scheduling: on the UI's realtime core (68-77 % busy onroad) or modeld's its answers come late.
  The cores come from the code that pins the UI and modeld."""
  selfdrive = Path(__file__).parents[3]
  ui_cores = re.search(r'cores = \{([\d, ]+)\}', (selfdrive / 'ui' / 'ui.py').read_text()).group(1)
  modeld_core = re.search(r'config_realtime_process\((\d+), ', (selfdrive / 'modeld' / 'modeld.py').read_text()).group(1)
  busy = {int(c) for c in ui_cores.split(',') if c.strip()} | {int(modeld_core)}
  assert busy == {5, 7}   # the scan finds them
  assert n0worker.WORKER_CORE not in busy


def test_worker_late_then_hung():
  """a late answer is no outputs for that frame, and the next frame goes into the other slot: the process starts it when the late one is
  done; no answer for HUNG_TIMEOUT is an error"""
  slow = N0Worker(Path('0.3'), '', FAKE)
  pids = [slow.pid]
  try:
    slow.enqueue(np.full(PLANES, 1, np.uint8), 1)
    assert slow.collect(timeout=.02) is None and slow.free()
    slow.enqueue(np.full(PLANES, 2, np.uint8), 2)
    assert not slow.free()
    time.sleep(.35)
    assert slow.collect()[0] == 1   # the late one is there, the next one is not yet
    time.sleep(.3)
    frame, grid, _ = slow.collect()
    assert frame == 2 and grid[0, 0] == 2 and slow.free()
  finally:
    slow.close()
  hung = N0Worker(Path('5'), '', FAKE)
  pids.append(hung.pid)
  try:
    hung.enqueue(np.zeros(PLANES, np.uint8), 1)
    time.sleep(n0worker.HUNG_TIMEOUT + .1)
    with pytest.raises(N0WorkerError):
      hung.free()
  finally:
    hung.close()
  assert all(exited(pid) for pid in pids)
  with pytest.raises(N0WorkerError):   # the encoder does not load
    N0Worker(Path('fail'), '', FAKE)


def test_worker_run_error_is_a_death():
  """an encoder error in the process (an OSError of the Chestnut's USB too) ends it with status 1: modeld sees a dead process"""
  w = N0Worker(Path('runfail'), '', FAKE)
  try:
    w.enqueue(np.zeros(PLANES, np.uint8), 1)
    with pytest.raises(N0WorkerError, match='exit status 1'):
      w.collect(timeout=5.)
  finally:
    w.close()


def test_waits_for_the_chestnut_lock(tmp_path, monkeypatch):
  """the encoder process loads only when no other process (an earlier one that is stopping) holds the Chestnut's lock"""
  lock = tmp_path / 'am_usb:1-1.lock'
  lock.touch()
  monkeypatch.setattr(n0worker, 'CHESTNUT_LOCKS', str(tmp_path / 'am_usb*.lock'))
  holder = os.open(lock, os.O_RDWR)
  fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
  waited, held = n0worker.wait_chestnut_free(.3)
  assert waited >= .3 and held == [str(lock)]
  os.close(holder)
  waited, held = n0worker.wait_chestnut_free(5.)
  assert waited < .1 and held == []


def test_worker_exits_with_modeld():
  """modeld killed (SIGKILL: no clean up in modeld): its encoder process exits, so it never holds the Chestnut for the next modeld"""
  script = "; ".join(("import time", "from pathlib import Path", "from openpilot.selfdrive.modeld.parallax.vision.n0worker import N0Worker",
                       f"w = N0Worker(Path('0'), '', {FAKE!r})", "print(w.pid, flush=True)", "time.sleep(60)"))
  parent = subprocess.Popen([sys.executable, '-c', script], stdout=subprocess.PIPE, text=True)
  try:
    child = int(parent.stdout.readline())
    assert not exited(child)
    parent.kill()
    parent.wait(5.)
    deadline = time.monotonic() + 5.
    while not exited(child) and time.monotonic() < deadline:
      time.sleep(.05)
    assert exited(child)
  finally:
    parent.kill()


class SwitchParams:
  """params with only the own-vision steering switch"""
  def __init__(self, on):
    self.on = on

  def get_bool(self, key):
    return self.on if key == "ParallaxOwnVisionSteer" else False


def test_switch_picks_the_package():
  """the switch off keeps the V4 package (the car as without N0); on, the V4 head module reads the N0 package, an own-vision head"""
  try:
    assert not modeld.n0_selected(SwitchParams(False))
    assert v4.WEIGHTS == v4.PACKAGE_WEIGHTS and not n0_module.is_n0(v4.weights())
    assert modeld.n0_selected(SwitchParams(True))
    assert v4.WEIGHTS == modeld.N0_WEIGHTS and n0_module.is_n0(v4.weights())
    assert modeld.n0_runner().heads.name == modeld.N0_NAME
  finally:
    v4.use_package(v4.PACKAGE_WEIGHTS, v4.PACKAGE_MANIFEST)


def test_shipped_n0_package_is_the_trained_head():
  """the N0 package's head on the package's test cases gives the trainer's reference outputs (its manifest: pack_ref_v405.py)"""
  try:
    v4.use_package(modeld.N0_WEIGHTS, modeld.N0_MANIFEST)
    reference = json.loads(modeld.N0_MANIFEST.read_text())["reference"]
    head = v4.V4Head()
    for case, expected in enumerate(reference):
      np.testing.assert_allclose(head.predict(*test_v4.inputs(case)), expected, atol=.0002, rtol=.0001)
  finally:
    v4.use_package(v4.PACKAGE_WEIGHTS, v4.PACKAGE_MANIFEST)


def test_lane_assist_acts_for_every_head():
  """the lane centering assist acts on the driving head's command whichever head the selector picks (own vision included): on, a car
  left of the lane center gets a push to the right; off, or while no head drives, the head's command goes out unchanged"""
  x = np.array(ModelConstants.X_IDXS)
  lines = np.zeros((1, ModelConstants.NUM_LANE_LINES, ModelConstants.IDX_N, ModelConstants.LANE_LINES_WIDTH), np.float32)
  lines[0, 1, :, 0], lines[0, 2, :, 0] = .5 - 1.75, .5 + 1.75   # the car 0.5 m left of the lane center
  output = {'lane_lines': lines, 'lane_lines_prob': np.full((1, 2 * ModelConstants.NUM_LANE_LINES), .95, np.float32)}

  def final(switch_on, drives):
    assist = modeld.LaneAssist()
    for _ in range(100):
      action = modeld.lane_assist_step(log.ModelDataV2.Action(desiredCurvature=.001), assist, switch_on, drives, output, 30., x,
                                       False, False, True)
    return action

  on, off, idle = final(True, True), final(False, True), final(True, False)
  assert on.laneAssistOn and on.headCurvature == np.float32(.001) and on.desiredCurvature > on.headCurvature
  assert not off.laneAssistOn and off.desiredCurvature == off.headCurvature == np.float32(.001)
  assert idle.desiredCurvature == idle.headCurvature


def test_small_model_longitudinal():
  """N0 steering with the small model's gas and brake: the N0 command's curvature, the small model's accel and stop request"""
  n0 = log.ModelDataV2.Action(desiredCurvature=.01, desiredAcceleration=1.9, shouldStop=False)
  small = log.ModelDataV2.Action(desiredCurvature=-.02, desiredAcceleration=-.7, shouldStop=True)
  out = modeld.n0_small_long(n0, small)
  assert out.desiredCurvature == pytest.approx(.01) and out.desiredAcceleration == pytest.approx(-.7) and out.shouldStop


def test_neutral_command_is_finite():
  a = modeld.n0_fallback(float('nan'))
  assert a.desiredCurvature == 0. and a.desiredAcceleration == 0. and not a.shouldStop
