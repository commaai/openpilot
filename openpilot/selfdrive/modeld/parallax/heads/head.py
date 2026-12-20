"""Parallax Personal v3.10.3. Wide fleet 20h head plus a personal fine-tune on all of the driver's manual drives, seed 43, 250
ms wheel target, trained on the plan of the same frame as the car feeds it, plus the seconds after the driver's takeovers
(his own steering and pedals once openpilot was off, 3x weight beside as many of his slow turns, also in the fleet base
step), the head's own plan of the driver's path as extra outputs (UI only), lane-change-only inputs, traffic-side input,
microphone input (the last 1.6 s as 16 log-mel steps; no audio gives the head without it)."""
from functools import lru_cache
import hashlib
import io
from pathlib import Path

import numpy as np

from ..audio import STEPS, read as audio_read

WEIGHTS = Path(__file__).with_name("parallax_v2.npz")
SHA256 = "deb7a1c19f2f4977dcb9c089ee4d4897c69fdc28e13efb8877adbbdbe0ce7a07"
SIGNATURE = "5a3ca5658d8b63b7f4c45af5afbbbb479cf01e05b555536f9f6d3835a3443226"
SEEDS = (43,)
OUTPUTS = ("accel", "yawrate", "lateral", "side", "dv", "heading")
INPUTS = ("x", "valid", "sig", "summary", "grid", "older", "available", "cells", "history")
SHAPES = ((4, 40), (4,), (4, 5), (64,), (32, 512), (6, 72), (6,), (8, 128, 36), (8,))
PLAN_CHANNELS = ("x", "y", "speed", "accel", "heading")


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


def _silu(x):
  with np.errstate(over="ignore"):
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
  def __init__(self, seeds=SEEDS):
    p = weights()
    idx = [SEEDS.index(seed) for seed in seeds]
    self.n = len(idx)
    self.scale = p["scale"]
    self.params = p = {k: v[idx] if k != "scale" and v.ndim and v.shape[0] == len(SEEDS) else v for k, v in p.items()}
    self.linear = {k[:-7]: (v.transpose(0, 2, 1), p.get(k[:-7]+".bias")) for k, v in p.items()
                   if k.endswith(".weight") and v.ndim == 3}
    self.has_plan = "plan_head.1" in self.linear
    self.has_audio = "audio.out.weight" in p
    self.plan = None

  def _fc(self, name, x):
    w, b = self.linear[name]
    y = x @ w
    if b is not None:
      y += b[:, None, :]
    return y

  def _norm(self, name, x):
    y = x - x.mean(-1, keepdims=True)
    y /= np.sqrt((y * y).mean(-1, keepdims=True) + 1.e-5)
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

  def _raw(self, x, valid, sig, summary, grid, older, available, cells, history, audio=None):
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
    spatial = cells.reshape(1024, 36)
    missing = ~history
    for _ in range(2):
      query = _silu(fc("query.1", self._norm("query.0", features))) + fc("path", out)
      rays = fc("look", query).reshape(self.n, 2, 36)
      scores = (rays @ spatial.T) / 6.
      scores.reshape(self.n, 2, 8, 128)[:, :, missing, :] = -np.inf
      view = (_softmax(scores) @ spatial).reshape(self.n, 1, 72)
      features, out = self._decode(root + .15 * fc("mix.1", view), signal)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax forecast")
    if self.has_plan:
      self.plan = fc("plan_head.3", _silu(fc("plan_head.1", self._norm("plan_head.0", features))))[:, 0].mean(axis=0)
    return out[:, 0]

  def predict(self, x, valid, sig, summary, grid, older, available, cells, history, audio=None):
    """Return float32 [m/s², °/s, 2 x °/m, m, m/s, °].

    Yaw is the wheel-equivalent rate at 250 ms and column 2 the curvature of the same wheel target. Other near targets cover
    0.5 s, far targets 2 s."""
    values = _inputs((x, valid, sig, summary, grid, older, available, cells, history))
    self.plan = None
    if audio is not None:
      mel, ok = np.asarray(audio[0], dtype=np.float32), np.asarray(audio[1], dtype=bool)
      if mel.shape != (STEPS, 128) or ok.shape != (STEPS,) or not np.isfinite(mel).all():
        raise ValueError("Invalid Parallax audio input")
      audio = (mel, ok)
    return self._raw(*values, audio=audio).mean(axis=0) * self.scale

  def path(self, speed):
    """The last predict() call's plan of the driver's path, or None without plan weights.

    Returns float32 [horizons, 6]: time (s), then x forward (m), y right (m), speed (m/s), accel (m/s²), heading right (°)
    of the rear axle, in the car frame at the input time. speed is the measured speed given to the context."""
    if self.plan is None:
      return None
    p = self.params
    horizons = p["plan_horizons"]
    out = (self.plan * p["plan_std"] + p["plan_mean"]).reshape(len(horizons), len(PLAN_CHANNELS))
    out[:, 0] += speed * horizons
    out[:, 2] += speed
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax plan")
    return np.column_stack((horizons, out)).astype(np.float32)
