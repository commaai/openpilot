"""Frozen occupancy and the calibrated per-cell geometry of original Parallax v3."""
import numpy as np

from .head import weights

_X = ((np.tile(np.arange(16, dtype=np.float32), 8)*32. + 15.5) - 256.) / 910.
_Y = ((np.repeat(np.arange(8, dtype=np.float32), 16)*32. + 15.5) - 47.6) / 910.


def _samples():
  # 4x8 to 8x16, half-pixel centers, replicated boundary.
  y, x = np.mgrid[:8, :16].reshape(2, 128).astype(np.float32) * .5 - .25
  x, y = x.clip(0., 7.), y.clip(0., 3.)
  left, top = x.astype(np.int32), y.astype(np.int32)
  right, bottom = (left+1).clip(max=7), (top+1).clip(max=3)
  dx = (x-left).astype(np.float32)
  dy = (y-top).astype(np.float32)
  return ((8*top+left, (1.-dy)*(1.-dx)), (8*top+right, (1.-dy)*dx),
          (8*bottom+left, dy*(1.-dx)), (8*bottom+right, dy*dx))


_SAMPLES = _samples()


def _array(value, shape):
  x = np.asarray(value, dtype=np.float32)
  if x.shape != shape or not np.isfinite(x).all():
    raise ValueError(f"Expected finite camera evidence with shape {shape}")
  return x


def from_grid(raw_grid):
  """Map raw Big [32,512] to inverse depth, two backward pixel displacements and near mass."""
  p = weights()
  x = _array(raw_grid, (32, 512))
  z = ((x-p["occ.center"])/p["occ.scale"]).clip(-5., 5.)
  y = z @ p["occ.w1"] + p["occ.b1"] + p["occ.position"]
  y *= 1./(1.+np.exp(-np.clip(y, -80., 80.)))
  raw = y @ p["occ.w2"] + p["occ.b2"]
  scores = raw[:, :-2] + p["occ.bias"]
  probs = np.exp(scores-scores.max(-1, keepdims=True))
  probs /= probs.sum(-1, keepdims=True)
  bins = p["occ.bins"]
  result = np.empty((32, 4), np.float32)
  result[:, 0] = probs @ bins
  result[:, 1:3] = 2.*np.tanh(raw[:, -2:])
  result[:, 3] = probs[:, bins >= (1./15.)].sum(-1)
  return result


def make_cells(early, occ, delta):
  """Return [1,8,128,36] with the same final binary16 round trip as the CPU simulator."""
  p = weights()
  early = _array(early, (8, 128, 24))
  occ = _array(occ, (8, 32, 4))
  dx, dy, yaw, age = _array(delta, (8, 4)).T[:, :, None]
  if np.any(age < 0):
    raise ValueError("Negative visual history age")
  mass = np.zeros((8, 128, 4), np.float32)
  for ids, coefficient in _SAMPLES:
    mass += occ[:, ids] * coefficient[None, :, None]
  z = 1./mass[..., 0].clip(1./120., 1./3.5)
  c, s = np.cos(yaw), np.sin(yaw)
  right = _X * z
  result = np.empty((8, 128, 36), np.float32)
  result[..., :24] = early
  result[..., 24:28] = ((mass - p["occ.mean"])/p["occ.std"].clip(min=1.e-6)).clip(-6., 6.)
  result[..., 28] = (z*c-right*s+dx)/40.
  result[..., 29] = (z*s+right*c+dy)/15.
  result[..., 30] = _Y*z/6.
  result[..., 31] = _X*3.5
  result[..., 32] = (_Y-.09)*7.
  result[..., 33] = np.log1p(age)/3.
  result[..., 34] = s
  result[..., 35] = c-1.
  return result[None].astype(np.float16).astype(np.float32)


def prepare_slot(early, occ):
  """The part of one history slot that depends only on that frame: [128,28] (already binary16 rounded) and inverse depth z."""
  p = weights()
  early = _array(early, (128, 24))
  occ = _array(occ, (32, 4))
  mass = np.zeros((128, 4), np.float32)
  for ids, coefficient in _SAMPLES:
    mass += occ[ids] * coefficient[:, None]
  z = 1./mass[:, 0].clip(1./120., 1./3.5)
  static = np.empty((128, 28), np.float32)
  static[:, :24] = early
  static[:, 24:28] = ((mass - p["occ.mean"])/p["occ.std"].clip(min=1.e-6)).clip(-6., 6.)
  return static.astype(np.float16), z


def cells_from_slots(slots, delta):
  """make_cells from prepare_slot results, recomputing only the columns that depend on the motion since each frame."""
  dx, dy, yaw, age = _array(delta, (8, 4)).T[:, :, None]
  if np.any(age < 0):
    raise ValueError("Negative visual history age")
  z = np.stack([slot[1] for slot in slots])
  right = _X * z
  c, s = np.cos(yaw), np.sin(yaw)
  result = np.empty((8, 128, 36), np.float32)
  result[..., :28] = np.stack([slot[0] for slot in slots])
  moving = np.empty((8, 128, 8), np.float32)
  moving[..., 0] = (z*c-right*s+dx)/40.
  moving[..., 1] = (z*s+right*c+dy)/15.
  moving[..., 2] = _Y*z/6.
  moving[..., 3] = _X*3.5
  moving[..., 4] = (_Y-.09)*7.
  moving[..., 5] = np.log1p(age)/3.
  moving[..., 6] = s
  moving[..., 7] = c-1.
  result[..., 28:] = moving.astype(np.float16)
  return result[None]
