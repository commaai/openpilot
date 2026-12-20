"""Parallax V4.0.4: a head that does not read Big's plan or lane lines (their motion-token columns are set to zero). It reads Big's
vision grid, the early cells of the history slots, its own motion, the lamps, and a summary and memory made from the mean of the
vision grid (context/v4.py). Same outputs and plan format as heads.head.Head. The weights file holds the network, the plan head,
the context statistics and the glimpse sizes, so a new file of the same kind replaces it without code changes; parallax_v4.json
holds the file's SHA-256. The V4.0.2 weights were trained on the car's own inputs (motion tokens and slot timing), on the driver's
normal manual driving and on all of his takeovers whose V4 inputs match the car's (the recovery stage). At a stop the curvature
output is trained to his wheel's curvature 250 ms later. V4.0.3 added the wide camera's side view: the side strips of each history
slot's frame (heads.edge.Encoder tokens) as extra look cells, masked where a slot frame has no tokens, so without the wide camera it
runs without side cells. V4.0.4 also reads the microphone like v3.10.4 (audio.* weights; no audio adds exactly 0). The plan for the UI is a
6 s time plan."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from ..audio import STEPS, read as audio_read
from .edge import Encoder
from .head import BLINKER_HORIZONS, Head, PLAN_CHANNELS, SIDE_CELLS, _inputs, _silu, _softmax, side_geometry

# lane lines and road edges (lane_head): 4 lines x 5 points y, their log std, 2 edges x 5 y, their log std (standardised with lane_mean /
# lane_std), then 4 line probability logits; points at LANE_X m ahead. leads (lead_head): 3 x (probability logit, then x / 50, y / 5,
# (speed - ego) / 10, accel / 3 at LEAD_T s)
LANE_X = np.array([0., 6.75, 18.75, 36.75, 60.75], np.float32)
LANE_REG = 60
LEAD_T = (0., 2., 4., 6., 8., 10.)
LEAD_SCALE = np.array([50., 5., 10., 3.], np.float32)

NAME = "V4.0.4"  # shown on the home screen
# shown in the model settings, a few plain lines written with the head
DESCRIPTION = ("Does not use the big model's plan: it decides from the camera features, its memory and the blinker.\n" +
               "Reads the side of the wide camera.\n" +
               "Hears the microphone.\n" +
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
    self.has_blinker = "blink_head.1" in self.linear
    self.has_reverse = "reverse_head.1" in self.linear
    self.has_scene = "lane_head.1" in self.linear and "lead_head.1" in self.linear
    self.plan = self.blinker = self.reverse = self.scene_raw = None
    self.ask = p["memoryk.weight"].shape[1]
    self.glimpses = p["content.weight"].shape[1] // 512
    self.looks = p["look.weight"].shape[1] // 36
    # side view: present when the weights file carries side_* weights. A slot without tokens (no wide camera, or a strip frame not
    # encoded in time) has its side cells masked, as in training, so without the wide camera the head runs without side cells.
    self.side = Encoder({k: v[0] for k, v in p.items() if k.startswith("side_enc.")}) if "side_cell.weight" in p else None
    self.side_used = False
    # microphone: present when the weights file carries audio.* weights; no audio (or every step masked) adds exactly 0
    self.has_audio = "audio.out.weight" in p
    self.dcam = None

  def side_cells(self, tokens, delta):
    """tokens [8 slots, 50, C], delta [8, 4] -> [8, 50, 36] cells appended to the slots' Big cells."""
    learned = self._fc("side_cell", np.asarray(tokens, np.float32)[None])[0] + self.params["side_slot"][0, 0]
    return np.concatenate((learned, side_geometry(np.asarray(delta, np.float64))), axis=-1)

  def _raw(self, x, valid, sig, summary, grid, older, available, cells, history, side_tokens=None, delta=None, audio=None):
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
    if self.has_audio and audio is not None and audio[1].any():
      root = root + .10 * audio_read(self.params, "audio.", ask, audio[0], audio[1])
    features, out = self._decode(root, signal)
    hidden = None
    have = np.array([t is not None for t in side_tokens]) if self.side is not None and side_tokens is not None else np.zeros(8, bool)
    # no slot with tokens: the head without side cells (exactly)
    self.side_used = bool(have.any())
    if self.side_used:
      tokens = np.stack([np.zeros((SIDE_CELLS, 32), np.float32) if t is None else np.asarray(t, np.float32).reshape(SIDE_CELLS, -1) for t in side_tokens])
      cells = np.concatenate((cells, self.side_cells(tokens, delta)), axis=1)
      hidden = np.zeros((8, cells.shape[1]), bool)
      hidden[:, 128:] = ~have[:, None]
    per = cells.shape[1]
    spatial = cells.reshape(8 * per, 36)
    missing = ~history
    for _ in range(2):
      query = _silu(fc("query.1", self._norm("query.0", features))) + fc("path", out)
      rays = fc("look", query).reshape(self.n, self.looks, 36)
      scores = (rays @ spatial.T) / 6.
      scores.reshape(self.n, self.looks, 8, per)[:, :, missing, :] = -np.inf
      if hidden is not None:
        scores.reshape(self.n, self.looks, 8, per)[:, :, hidden] = -np.inf
      view = (_softmax(scores) @ spatial).reshape(self.n, 1, self.looks * 36)
      features, out = self._decode(root + .15 * fc("mix.1", view), signal)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax V4 forecast")
    if self.has_plan:
      self.plan = fc("plan_head.3", _silu(fc("plan_head.1", self._norm("plan_head.0", features))))[:, 0].mean(axis=0)
    if self.has_blinker:
      logits = fc("blink_head.3", _silu(fc("blink_head.1", self._norm("blink_head.0", features))))[:, 0]
      self.blinker = (1. / (1. + np.exp(-logits))).mean(axis=0).reshape(len(BLINKER_HORIZONS), 2)
    if self.has_reverse:
      logits = fc("reverse_head.3", _silu(fc("reverse_head.1", self._norm("reverse_head.0", features))))[:, 0]
      self.reverse = (1. / (1. + np.exp(-logits))).mean(axis=0)
    if self.has_scene:   # lane lines, road edges and leads (UI only): raw outputs, decoded by scene()
      self.scene_raw = tuple(fc(f"{name}.3", _silu(fc(f"{name}.1", self._norm(f"{name}.0", features))))[:, 0].mean(axis=0)
                             for name in ("lane_head", "lead_head"))
    return out[:, 0]

  def scene(self, speed):
    """The last predict() call's lane lines, road edges and leads (trained on Big's outputs; for the UI only), or None without
    the lane_head / lead_head weights. speed: the measured speed given to the context.

    Returns dict: x [5] (m ahead), lane_y [4, 5] and lane_std [4, 5] (m, y right; far left, left, right, far right), lane_prob [4],
    edge_y [2, 5], edge_std [2, 5], lead_prob [3], lead [3, 6, 4] (x m, y m right, speed m/s, accel m/s²) at LEAD_T."""
    if self.scene_raw is None:
      return None
    lane, lead = self.scene_raw
    p = self.params
    reg = lane[:LANE_REG] * p["lane_std"] + p["lane_mean"]
    lead = lead.reshape(3, 1 + len(LEAD_T) * 4)
    traj = lead[:, 1:].reshape(3, len(LEAD_T), 4) * LEAD_SCALE
    traj[..., 2] += speed
    out = {"x": LANE_X.copy(), "lane_y": reg[:20].reshape(4, 5), "lane_std": np.exp(reg[20:40]).reshape(4, 5),
           "lane_prob": 1. / (1. + np.exp(-lane[LANE_REG:])), "edge_y": reg[40:50].reshape(2, 5), "edge_std": np.exp(reg[50:60]).reshape(2, 5),
           "lead_prob": 1. / (1. + np.exp(-lead[:, 0])), "lead": traj}
    if not all(np.isfinite(v).all() for v in out.values()):
      raise ValueError("Nonfinite Parallax V4 scene")
    return {k: v.astype(np.float32) for k, v in out.items()}

  def predict(self, x, valid, sig, summary, grid, older, available, cells, history, side_tokens=None, delta=None, audio=None):
    """Return float32 [m/s², °/s, 2 x °/m, m, m/s, °], as heads.head.Head.predict. side_tokens: one entry per history slot (None =
    that slot frame has no tokens), delta [8, 4] slot poses; both from the context, for weights with a side view."""
    values = _inputs((x, valid, sig, summary, grid, older, available, cells, history))
    self.plan = self.blinker = self.reverse = self.scene_raw = None
    if self.side is None:
      side_tokens = None
    elif side_tokens is not None:
      if len(side_tokens) != 8:
        raise ValueError("Invalid Parallax V4 side tokens")
      delta = np.zeros((8, 4)) if delta is None else np.asarray(delta, np.float64).reshape(8, 4)
    if audio is not None:
      mel, ok = np.asarray(audio[0], dtype=np.float32), np.asarray(audio[1], dtype=bool)
      if mel.shape != (STEPS, 128) or ok.shape != (STEPS,) or not np.isfinite(mel).all():
        raise ValueError("Invalid Parallax V4 audio input")
      audio = (mel, ok)
    return self._raw(*values, side_tokens=side_tokens, delta=delta, audio=audio).mean(axis=0) * self.scale


__all__ = ["PLAN_CHANNELS", "V4Head", "weights"]
