"""Parallax V4.0.2: a head that does not read Big's plan or lane lines (their motion-token columns are set to zero). It reads Big's
vision grid, the early cells of the history slots, its own motion, the lamps, and a summary and memory made from the mean of the
vision grid (context/v4.py). Same outputs and plan format as heads.head.Head. The weights file holds the network, the plan head,
the context statistics and the glimpse sizes, so a new file of the same kind replaces it without code changes; parallax_v4.json
holds the file's SHA-256. The V4.0.2 weights were trained on the car's own inputs (motion tokens and slot timing), on the driver's
normal manual driving and on all of his takeovers whose V4 inputs match the car's (the recovery stage). At a stop the curvature
output is trained to his wheel's curvature 250 ms later. The plan for the UI is a 6 s time plan."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .head import Head, PLAN_CHANNELS, _inputs, _silu, _softmax

NAME = "V4.0.2"  # shown on the home screen
# shown in the model settings, a few plain lines written with the head
DESCRIPTION = ("Does not use the big model's plan: it decides from the camera features, its memory and the blinker.\n" +
               "No side view or microphone yet.\n" +
               "Trained on the driver's drives and all of his takeovers.\n" +
               "Learns his wheel at a stop.")
WEIGHTS = Path(__file__).with_name("parallax_v4.npz")
MANIFEST = Path(__file__).with_name("parallax_v4.json")
SCALE = (1, 5, 1, 2, 2, 10)
# motion-token columns V4 never reads: Big's plan (7-18, 27-38) and lane lines (3-6, 23-26)
HIDDEN_COLUMNS = np.array(list(range(3, 19)) + list(range(23, 39)))


@lru_cache(maxsize=1)
def weights():
  payload = WEIGHTS.read_bytes()
  if hashlib.sha256(payload).hexdigest() != json.loads(MANIFEST.read_text())["sha256"]:
    raise ValueError("Parallax V4 weights failed SHA-256 verification")
  with np.load(io.BytesIO(payload), allow_pickle=False) as z:
    p = dict(z)
  if not np.array_equal(p["scale"], SCALE):
    raise ValueError("Unexpected Parallax V4 output scale")
  for value in p.values():
    if value.dtype != np.float32 or not np.isfinite(value).all():
      raise ValueError("Invalid Parallax V4 parameter")
    value.flags.writeable = False
  return p


class V4Head(Head):
  """heads.head.Head with V4's weights: the glimpse count, request width and look count come from the weight shapes."""
  name = NAME

  def __init__(self):
    p = {k: v for k, v in weights().items() if not k.startswith("ctx.")}
    self.n = 1
    self.scale = p["scale"]
    self.params = p
    self.linear = {k[:-7]: (v.transpose(0, 2, 1), p.get(k[:-7]+".bias")) for k, v in p.items() if k.endswith(".weight") and v.ndim == 3}
    self.has_plan = "plan_head.1" in self.linear
    self.plan = None
    self.ask = p["memoryk.weight"].shape[1]
    self.glimpses = p["content.weight"].shape[1] // 512
    self.looks = p["look.weight"].shape[1] // 36

  def _raw(self, x, valid, sig, summary, grid, older, available, cells, history):
    fc = self._fc
    x = x.copy()
    x[:, HIDDEN_COLUMNS] = 0.
    motion = self._recent("motion", x, valid, 3) + .18 * fc("summary.1", summary[None])
    signal = self._recent("signal", sig, valid, 2)
    request = self._norm("request.0", np.concatenate((motion, signal), axis=-1))
    ask = _silu(fc("request.1", request))
    content = fc("content", ask).reshape(self.n, self.glimpses, 512)
    attention = (content @ grid.T) / np.float32(512.**.5)
    image_scores = attention + fc("position", ask).reshape(self.n, self.glimpses, 32)
    image = fc("gridout", fc("spatial.1", _softmax(image_scores) @ grid).reshape(self.n, 1, -1))

    # An extra null key has zero logit and value, including when all remote slots are masked.
    score = np.zeros((self.n, 1, 7), dtype=np.float32)
    score[..., :6] = (ask @ fc("memoryk", older).swapaxes(-1, -2)) / np.float32(self.ask**.5)
    score[..., :6][..., ~available] = -np.inf
    remote = fc("memoryout", _softmax(score)[..., :6] @ fc("memoryv", older))

    root = motion + .12 * image + .10 * remote
    features, out = self._decode(root, signal)
    spatial = cells.reshape(1024, 36)
    missing = ~history
    for _ in range(2):
      query = _silu(fc("query.1", self._norm("query.0", features))) + fc("path", out)
      rays = fc("look", query).reshape(self.n, self.looks, 36)
      scores = (rays @ spatial.T) / 6.
      scores.reshape(self.n, self.looks, 8, 128)[:, :, missing, :] = -np.inf
      view = (_softmax(scores) @ spatial).reshape(self.n, 1, self.looks * 36)
      features, out = self._decode(root + .15 * fc("mix.1", view), signal)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax V4 forecast")
    if self.has_plan:
      self.plan = fc("plan_head.3", _silu(fc("plan_head.1", self._norm("plan_head.0", features))))[:, 0].mean(axis=0)
    return out[:, 0]

  def predict(self, x, valid, sig, summary, grid, older, available, cells, history):
    """Return float32 [m/s², °/s, 2 x °/m, m, m/s, °], as heads.head.Head.predict."""
    values = _inputs((x, valid, sig, summary, grid, older, available, cells, history))
    self.plan = None
    return self._raw(*values).mean(axis=0) * self.scale


__all__ = ["PLAN_CHANNELS", "V4Head", "weights"]
