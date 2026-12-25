"""Parallax Personal v3.10.4. Wide fleet 20h head plus a personal fine-tune on all of the driver's manual drives, seed 43, 250
ms wheel target, trained on the plan of the same frame as the car feeds it, plus the seconds after the driver's takeovers
(his own steering and pedals once openpilot was off, 3x weight beside as many of his slow turns, also in the fleet base
step), the head's own plan of the driver's path as extra outputs (UI only), lane-change-only inputs, traffic-side input,
microphone input (the last 1.6 s as 16 log-mel steps; no audio gives the head without it).
Side view: two 80x80 strips of the wide camera, 28 to 58 deg left and right (that frame and 10 frames before), encoded once
per frame into 50 tokens and read at the head's 8 history slots as extra cells (heads/edge.py). Without the wide camera the
slots read the tokens of black strips. A head file with dcam_* weights also reads the whole driver-camera frame the same way;
slots without a driver frame have no driver cells."""
from functools import lru_cache
import hashlib
import io
from pathlib import Path

import numpy as np

from ..audio import STEPS, read as audio_read
from openpilot.selfdrive.modeld.parallax.heads.edge import Encoder, FrameEncoder

NAME = "v3.10.4"  # shown on the home screen, the same as the README title (tests/test_name.py)
# shown in the model settings, a few plain lines written with the head
DESCRIPTION = ("Follows the big model's plan and corrects it.\n" +
               "Reads the wide camera's side view and the microphone.\n" +
               "Trained on all of the driver's drives and takeovers.")
WEIGHTS = Path(__file__).with_name("parallax_v2.npz")
SHA256 = "45b9986ce9d3df0a8e7a30869aa7e43d773edf1fc9d20ad4bc8162df7f0adbf2"
SIGNATURE = "f9ec31b515fd0f1df24a03c8e7ce21a26b036ae682fe2b13288ad9d9f8501920"
SEEDS = (43,)
OUTPUTS = ("accel", "yawrate", "lateral", "side", "dv", "heading")
INPUTS = ("x", "valid", "sig", "summary", "grid", "older", "available", "cells", "history")
SHAPES = ((4, 40), (4,), (4, 5), (64,), (32, 512), (6, 72), (6,), (8, 128, 36), (8,))
PLAN_CHANNELS = ("x", "y", "speed", "accel", "heading")
# the plan's distance part (heads trained with it): points along the driven path, metres
PLAN_DISTANCES = np.array([5., 10., 20., 30., 45., 60., 80., 100., 150., 200.], np.float32)
DISTANCE_CHANNELS = ("y", "heading", "log1p_time")
# the blinker and reverse heads: seconds from the frame (runner.BLINKER_T)
BLINKER_HORIZONS = (0., 2., 4., 6., 8., 10.)
# side view (arm C): 50 tokens per history slot, 5 x 5 per side of the wide camera, 28 to 58 deg left and right
SIDE_YAW, SIDE_FOV, SIDE_CELLS = 43., 30., 50
_COLUMN = (np.arange(5) + .5) / 5 * SIDE_FOV - SIDE_FOV / 2
# bearing (rad, + = right) and row of each token; the encoder mirrors the left strip, so its columns run outward on both sides
SIDE_BEARING = np.radians(np.repeat(np.concatenate([-(SIDE_YAW + _COLUMN), SIDE_YAW + _COLUMN]).reshape(2, 1, 5), 5, 1).reshape(-1))
SIDE_ROW = np.tile(np.repeat(np.arange(5), 5), 2) / 2. - 1.
# the look cells of a wide picture (vision/side.py), 5 rows x 19 columns, 16 px each, 58 deg left to 58 deg right
WIDE_CELLS = 5 * 19
WIDE_BEARING = np.tile(((np.arange(19) + .5) * 16 - 152) / (40 / np.tan(np.radians(SIDE_FOV / 2))), 5).astype(np.float32)
WIDE_ROW = np.repeat(np.arange(5), 19) / 2. - 1.


def distance_driven(horizons, speeds, heading):
  """x (m) at horizons: the speeds [0 s and horizons] along the headings (deg, 0 at 0 s), straight lines between the points of both.

  The same sum as the training's (path_speed.follow): 8 steps between two points."""
  u = (np.arange(8) + .5) / 8
  h = np.radians(np.concatenate(([0.], heading)))
  between = lambda y: y[:-1, None] * (1. - u) + y[1:, None] * u   # noqa: E731
  return np.cumsum((between(speeds) * np.cos(between(h))).mean(axis=1) * np.diff(horizons, prepend=0.))


def side_geometry(delta, bearing=SIDE_BEARING, row=SIDE_ROW, out=None):
  """delta [8 slots, 4] (old forward, old right, old yaw, age) -> [8, cells, 8], the main cells' motion columns without depth; written into
  out when it is given."""
  dx, dy, yaw, age = (delta[:, k:k + 1] for k in range(4))
  b = bearing[None] + yaw
  # each column is written into the float32 result (one rounding, as a stack and astype), without a float64 copy of all columns
  out = np.empty((len(delta), len(bearing), 8), np.float32) if out is None else out
  out[..., 0] = dx / 40.
  out[..., 1] = dy / 15.
  out[..., 2] = row
  out[..., 3] = np.sin(b) * 3.5
  out[..., 4] = np.cos(b)
  out[..., 5] = np.log1p(np.maximum(age, 0.)) / 3.
  out[..., 6] = np.sin(yaw)
  out[..., 7] = np.cos(yaw) - 1.
  return out


def _frame_rays():
  """bearing (rad, + = right) and elevation of each whole-driver-frame token (6 x 10 grid of the 1344x760 cabin camera: equidistant
  fisheye, f 425 px, looking backward: camera x = -device y, camera y = device z, camera z = -device x), zero calibration."""
  u, v = np.meshgrid((np.arange(10) + .5) / 10 * 1344., (np.arange(6) + .5) / 6 * 760.)
  du, dv = u.ravel() - 672., v.ravel() - 380.
  theta, phi = np.hypot(du, dv) / 425., np.arctan2(dv, du)
  cam = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)
  dev = cam @ np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
  return np.arctan2(dev[:, 1], dev[:, 0]), -np.arctan2(-dev[:, 2], np.hypot(dev[:, 0], dev[:, 1])) / .5


FRAME_BEARING, FRAME_ROW = _frame_rays()
FRAME_CELLS = 60


@lru_cache(maxsize=1)
def weights():
  payload = WEIGHTS.read_bytes()
  if hashlib.sha256(payload).hexdigest() != SHA256:
    raise ValueError("Parallax v2 weights failed SHA-256 verification")
  with np.load(io.BytesIO(payload), allow_pickle=False) as z:
    p = dict(z)
  if (p.pop("identity").tobytes().hex() != SIGNATURE or int(p.pop("step")) != 950
      or tuple(p.pop("seeds")) != SEEDS or not np.array_equal(p["scale"], [1, 5, 1, 2, 2, 10])):
    raise ValueError("Unexpected Parallax model identity")
  for value in p.values():
    if value.dtype != np.float32 or not np.isfinite(value).all():
      raise ValueError("Invalid Parallax parameter")
    value.flags.writeable = False
  return p


def _softmax(x):
  y = np.exp(x - x.max(axis=-1, keepdims=True))
  return y / y.sum(axis=-1, keepdims=True)


def _unit(x):
  """LayerNorm of the last axis without its weight and bias. np.add.reduce / n is what x.mean does inside, without its Python
  wrapper (the same float32 result, about 20 us less per call)."""
  n = x.shape[-1]
  y = x - np.add.reduce(x, axis=-1, keepdims=True) / n
  y /= np.sqrt(np.add.reduce(y * y, axis=-1, keepdims=True) / n + 1.e-5)
  return y


def _silu(x):
  """x / (1 + exp(-x)). exp can overflow to inf for a large negative x (the result is then -0): the callers set
  np.errstate(over="ignore") once for the whole step, as one errstate per call costs more than the SiLU."""
  return x / (1. + np.exp(-x))


def _inputs(args):
  result = []
  for name, value, shape in zip(INPUTS, args, SHAPES, strict=True):
    x = np.asarray(value)
    if x.shape == (1, *shape):
      x = x[0]
    if x.shape != shape:
      raise ValueError(f"Expected one {name} tensor of shape {shape}, got {x.shape}")
    if name in ("valid", "available", "history"):
      if x.dtype != np.bool_:
        raise ValueError(f"Expected boolean {name}")
    else:
      if x.dtype.kind != "f":
        raise ValueError(f"Expected floating point {name}")
      x = np.asarray(x, dtype=np.float32)
      if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite {name}")
    result.append(x)
  if not result[1][0] or not result[-1][0]:
    raise ValueError("Current motion and visual slots are required")
  return result


class Head:
  """One observation per call. The leading dimension inside the network indexes ensemble seeds.

  seeds: which of SEEDS to run and average. This bundle contains only seed 43."""
  name = NAME

  def __init__(self, seeds=SEEDS):
    p = weights()
    idx = [SEEDS.index(seed) for seed in seeds]
    self.n = len(idx)
    self.scale = p["scale"]
    self.params = p = {k: v[idx] if k != "scale" and v.ndim and v.shape[0] == len(SEEDS) else v for k, v in p.items()}
    self.linear = {k[:-7]: (v.transpose(0, 2, 1), p.get(k[:-7]+".bias")) for k, v in p.items()
                   if k.endswith(".weight") and v.ndim == 3}
    self.has_plan = "plan_head.1" in self.linear
    self.has_blinker = "blink_head.1" in self.linear
    self.has_reverse = "reverse_head.1" in self.linear
    self.blinker = self.reverse = None
    self.has_audio = "audio.out.weight" in p
    self.plan = None
    # side view: present when the head file carries side_* weights (one seed)
    self.side = Encoder({k: v[0] for k, v in p.items() if k.startswith("side_enc.")}) if "side_cell.weight" in p else None
    self.side_used = False
    # tokens of black strips, made once here so a step never runs the encoder after the GPU wait
    self._zero = np.repeat(self.side.tokens(np.zeros((2, 2, 80, 80), np.uint8))[None], 8, axis=0) if self.side is not None else None
    # driver camera (whole frame): present when the head file carries dcam_* weights
    self.dcam = FrameEncoder({k: v[0] for k, v in p.items() if k.startswith("dcam_enc.")}) if "dcam_cell.weight" in p else None

  def _fc(self, name, x):
    w, b = self.linear[name]
    y = x @ w
    if b is not None:
      y += b[:, None, :]
    return y

  def _norm(self, name, x, unit=None):
    """LayerNorm name of x. unit: _unit(x) when the caller has it already (several norms of the same x)."""
    y = _unit(x) if unit is None else unit
    return y * self.params[name+".weight"][:, None, :] + self.params[name+".bias"][:, None, :]

  def _recent(self, prefix, x, valid, heads):
    z = self._fc(prefix+".embed", x) + self.params[prefix+".position"][:, 0]
    qkv = self._fc(prefix+".qkv", self._norm(prefix+".norm", z))
    q, k, v = qkv.reshape(self.n, 4, 3, heads, -1).transpose(2, 0, 3, 1, 4)
    score = (q[:, :, :1] @ k.swapaxes(-1, -2)) / np.float32(k.shape[-1]**.5)
    score[..., ~valid] = -np.inf
    prior = (_softmax(score) @ v).reshape(self.n, 1, -1)
    return z[:, :1] + self._fc(prefix+".mix", prior)

  def _decode(self, motion, signal):
    fc = self._fc
    pair = np.concatenate((motion, signal), axis=-1)
    intent = signal + fc("intent.2", _silu(fc("intent.0", pair)))
    features = np.concatenate((motion, intent), axis=-1)
    result = []
    for i in ("0", "1"):
      branch = fc("branch."+i+".2", _silu(fc("branch."+i+".0", features)))
      result.append(fc("read."+i, motion + branch))
    return features, np.concatenate(result, axis=-1)

  def side_cells(self, tokens, delta):
    """tokens [8 slots, 50, C] of the slot frames, delta [8, 4] -> [8, 50, 36] cells appended to the slots' Big cells."""
    learned = self._fc("side_cell", np.asarray(tokens, np.float32)[None])[0] + self.params["side_slot"][0, 0]
    return np.concatenate((learned, side_geometry(np.asarray(delta, np.float64))), axis=-1)

  def _raw(self, x, valid, sig, summary, grid, older, available, cells, history, audio=None, side_tokens=None, delta=None, dcam_tokens=None):
    fc = self._fc
    motion = self._recent("motion", x, valid, 3) + .18 * fc("summary.1", summary[None])
    signal = self._recent("signal", sig, valid, 2)
    request = self._norm("request.0", np.concatenate((motion, signal), axis=-1))
    ask = _silu(fc("request.1", request))
    content = fc("content", ask).reshape(self.n, 2, 512)
    attention = (content @ grid.T) / np.float32(512.**.5)
    image_scores = attention + fc("position", ask).reshape(self.n, 2, 32)
    image = fc("gridout", fc("spatial.1", _softmax(image_scores) @ grid).reshape(self.n, 1, 32))

    # An extra null key has zero logit and value, including when all remote slots are masked.
    score = np.zeros((self.n, 1, 7), dtype=np.float32)
    score[..., :6] = (ask @ fc("memoryk", older).swapaxes(-1, -2)) / 4.
    score[..., :6][..., ~available] = -np.inf
    remote = fc("memoryout", _softmax(score)[..., :6] @ fc("memoryv", older))

    root = motion + .12 * image + .10 * remote
    # no audio (no micd, a gap, the first 1.6 s, or every step masked) gives exactly 0 here
    if self.has_audio and audio is not None and audio[1].any():
      root = root + .10 * audio_read(self.params, "audio.", ask, audio[0], audio[1])
    features, out = self._decode(root, signal)
    self.side_used = self.side is not None
    if self.side_used:
      # without the tokens (no wide camera, or offline tools with Big's inputs only) the side cells come from black strips
      tokens = self.zero_tokens() if side_tokens is None else side_tokens
      cells = np.concatenate((cells, self.side_cells(tokens, delta)), axis=1)
    hidden = None
    if self.dcam is not None:
      # driver-frame cells of the slots whose frame has tokens; the others are masked (no driver frame, as training)
      view = np.array([t is not None for t in dcam_tokens]) if dcam_tokens is not None else np.zeros(8, bool)
      tokens = np.stack([np.zeros((FRAME_CELLS, 32), np.float32) if t is None else np.asarray(t, np.float32) for t in (dcam_tokens or [None] * 8)])
      learned = self._fc("dcam_cell", tokens[None])[0] + self.params["dcam_slot"][0, 0]
      per0 = cells.shape[1]
      cells = np.concatenate((cells, np.concatenate((learned, side_geometry(delta, FRAME_BEARING, FRAME_ROW)), axis=-1)), axis=1)
      hidden = np.zeros((8, cells.shape[1]), bool)
      hidden[:, per0:] = ~view[:, None]
    per = cells.shape[1]
    spatial = cells.reshape(8 * per, 36)
    missing = ~history
    for _ in range(2):
      query = _silu(fc("query.1", self._norm("query.0", features))) + fc("path", out)
      rays = fc("look", query).reshape(self.n, 2, 36)
      scores = (rays @ spatial.T) / 6.
      scores.reshape(self.n, 2, 8, per)[:, :, missing, :] = -np.inf
      if hidden is not None:
        scores.reshape(self.n, 2, 8, per)[:, :, hidden] = -np.inf
      view = (_softmax(scores) @ spatial).reshape(self.n, 1, 72)
      features, out = self._decode(root + .15 * fc("mix.1", view), signal)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax forecast")
    if self.has_plan:
      self.plan = fc("plan_head.3", _silu(fc("plan_head.1", self._norm("plan_head.0", features))))[:, 0].mean(axis=0)
    if self.has_blinker:
      logits = fc("blink_head.3", _silu(fc("blink_head.1", self._norm("blink_head.0", features))))[:, 0]
      self.blinker = (1. / (1. + np.exp(-logits))).mean(axis=0).reshape(len(BLINKER_HORIZONS), 2)
    if self.has_reverse:
      logits = fc("reverse_head.3", _silu(fc("reverse_head.1", self._norm("reverse_head.0", features))))[:, 0]
      self.reverse = (1. / (1. + np.exp(-logits))).mean(axis=0)
    return out[:, 0]

  def zero_tokens(self):
    """tokens of black strips for all 8 slots (as training, where a slot frame has no strips)."""
    return self._zero

  def predict(self, x, valid, sig, summary, grid, older, available, cells, history, audio=None, side_tokens=None, delta=None, dcam_tokens=None):
    """Return float32 [m/s², °/s, 2 x °/m, m, m/s, °].

    Yaw is the wheel-equivalent rate at 250 ms and column 2 the curvature of the same wheel target. Other near targets cover
    0.5 s, far targets 2 s."""
    values = _inputs((x, valid, sig, summary, grid, older, available, cells, history))
    if self.side is not None:
      # slot poses for the side cells' geometry; offline tools without them get zero poses (the cells still read)
      delta = np.zeros((8, 4)) if delta is None else np.asarray(delta, np.float64).reshape(8, 4)
      if side_tokens is not None:
        # one entry per slot; a slot frame without tokens (no strips, or not encoded in time) reads black strips, as training
        zero = self.zero_tokens()
        side_tokens = np.stack([zero[j] if t is None else np.asarray(t, np.float32).reshape(SIDE_CELLS, -1) for j, t in enumerate(side_tokens)])
    self.plan = self.blinker = self.reverse = None
    if audio is not None:
      mel, ok = np.asarray(audio[0], dtype=np.float32), np.asarray(audio[1], dtype=bool)
      if mel.shape != (STEPS, 128) or ok.shape != (STEPS,) or not np.isfinite(mel).all():
        raise ValueError("Invalid Parallax audio input")
      audio = (mel, ok)
    with np.errstate(over="ignore"):   # for _silu
      return self._raw(*values, audio=audio, side_tokens=side_tokens, delta=delta, dcam_tokens=dcam_tokens).mean(axis=0) * self.scale

  def path(self, speed):
    """The last predict() call's plan of the driver's path, or None without plan weights.

    Returns float32 [horizons, 6]: time (s), then x forward (m), y right (m), speed (m/s), accel (m/s²), heading right (°)
    of the rear axle, in the car frame at the input time. speed is the measured speed given to the context."""
    if self.plan is None:
      return None
    p = self.params
    horizons = p["plan_horizons"]
    n = len(horizons) * len(PLAN_CHANNELS)
    out = (self.plan[:n] * p["plan_std"][:n] + p["plan_mean"][:n]).reshape(len(horizons), len(PLAN_CHANNELS))
    if "plan_own_speed" in p:
      # The plan holds the real speeds, and the speed now in the first x (the other x are not trained). The measured speed only moves them.
      out = out.astype(np.float64)
      out[:, 2] += speed - out[0, 0]
      out[:, 0] = distance_driven(horizons.astype(np.float64), np.concatenate(([speed], out[:, 2])), out[:, 4])
    else:
      out[:, 0] += speed * horizons
      out[:, 2] += speed
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax plan")
    return np.column_stack((horizons, out)).astype(np.float32)

  @property
  def has_distance_plan(self):
    """the plan head also plans by distance (its outputs go past the time plan)"""
    p = self.params
    return self.has_plan and len(p["plan_mean"]) == len(p["plan_horizons"]) * len(PLAN_CHANNELS) + len(PLAN_DISTANCES) * len(DISTANCE_CHANNELS)

  def distance_path(self):
    """The last predict() call's plan by distance along the path, or None when the plan has no distance part.

    Returns float32 [len(PLAN_DISTANCES), 4]: distance (m), y right (m), heading right (°), time to get there (s), from the
    same point as path()."""
    p = self.params
    n = len(p["plan_horizons"]) * len(PLAN_CHANNELS)
    if self.plan is None or len(self.plan) != n + len(PLAN_DISTANCES) * len(DISTANCE_CHANNELS):
      return None
    out = (self.plan[n:] * p["plan_std"][n:] + p["plan_mean"][n:]).reshape(len(PLAN_DISTANCES), len(DISTANCE_CHANNELS))
    out[:, 2] = np.expm1(np.maximum(out[:, 2], 0.))   # trained as log1p(time)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax distance plan")
    return np.column_stack((PLAN_DISTANCES, out)).astype(np.float32)

  def blinker_probs(self):
    """The last predict() call's probability that the driver has the left and right blinker on at BLINKER_HORIZONS, float32
    [len(BLINKER_HORIZONS), 2] (left, right), or None without blinker weights."""
    return None if self.blinker is None else self.blinker.astype(np.float32)

  def reverse_probs(self):
    """The last predict() call's probability that the car is in reverse at BLINKER_HORIZONS, float32 [len(BLINKER_HORIZONS)], or None
    without reverse weights."""
    return None if getattr(self, "reverse", None) is None else self.reverse.astype(np.float32)
