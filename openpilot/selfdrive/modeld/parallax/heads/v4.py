"""Parallax V4.2.24: a head that does not read Big's plan or lane lines (their motion-token columns are set to zero). It reads Big's
vision grid, the early cells of the history slots, its own motion, the lamps, and a summary and memory made from the mean of the
vision grid (context/v4.py). Same outputs and plan format as heads.head.Head. The weights file holds the network, the plan head,
the context statistics and the glimpse sizes, so a new file of the same kind replaces it without code changes; parallax_v4.json
holds the file's SHA-256. The V4.0.2 weights were trained on the car's own inputs (motion tokens and slot timing), on the driver's
normal manual driving and on all of his takeovers whose V4 inputs match the car's (the recovery stage). At a stop the curvature
output is trained to his wheel's curvature 250 ms later. V4.0.3 added the wide camera's side view: the side strips of each history
slot's frame (heads.edge.Encoder tokens) as extra look cells, masked where a slot frame has no tokens, so without the wide camera it
runs without side cells. V4.0.4 also reads the microphone like v3.10.4 (audio.* weights; no audio adds exactly 0). V4.0.5 added a
memory of the recent past: the glimpses read the vision grids of the 16 frames 0.4, 0.8 ... 6.4 s back together with the current grid
(the past frames pass through the weights' PCA table as in training; a frame not yet seen is masked), trained from the fleet stage up,
and the blinker history: left / right at the recent and far history times and distances, and the time and distance since each lamp was
last on (it does not reset when the lamp goes off). Its fleet stage also trains the curvature output. The plan for the UI is a 6 s
time plan."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .. import mapinput, navinput
from ..audio import STEPS, read as audio_read
from ..vision.cabin import CABIN_BEARING, CABIN_ROW, LOOK_CELLS as CABIN_CELLS, LOOK_COLUMNS as CABIN_COLUMNS
from .edge import Encoder
from ..context.indexes import LAMP_CAP_M, LAMP_CAP_S
from .head import BLINKER_HORIZONS, Head, PLAN_CHANNELS, SIDE_BEARING, SIDE_CELLS, SIDE_ROW, WIDE_BEARING, WIDE_CELLS, WIDE_ROW, _inputs, \
                  _silu, _softmax, _unit, side_geometry

# lane lines and road edges (lane_head): 4 lines x 5 points y, their log std, 2 edges x 5 y, their log std (standardised with lane_mean /
# lane_std), then 4 line probability logits; points at LANE_X m ahead. leads (lead_head): 3 x (probability logit, then x / 50, y / 5,
# (speed - ego) / 10, accel / 3 at LEAD_T s)
LANE_X = np.array([0., 6.75, 18.75, 36.75, 60.75], np.float32)
LANE_REG = 60
LEAD_T = (0., 2., 4., 6., 8., 10.)
LEAD_SCALE = np.array([50., 5., 10., 3.], np.float32)

# lamp history before any lamp was seen: flags off, time / distance since last on at the cap (60 s, 500 m), duration 0
LAMP_NEVER = np.zeros(80, np.float32)
LAMP_NEVER[[74, 77]], LAMP_NEVER[[75, 78]] = np.log1p(LAMP_CAP_S), np.log1p(LAMP_CAP_M)

NAME = "V4.2.24"  # shown on the home screen
# shown in the model settings, a few plain lines written with the head
DESCRIPTION = ("Does not use the big model's plan: it decides from the camera features, its memory and the blinker.\n" +
               "Does not read the car's own motion: it predicts it from the camera.\n" +
               "Reads the newest camera frame it has (1 frame old).\n" +
               "Reads the side of the wide camera.\n" +
               "Picks out the strongest spots in the camera features, so one car or person is not averaged away.\n" +
               "Hears the microphone.\n" +
               "Reads the map around the car, and the route when there is one, when Navigation Alpha is on.\n" +
               "Remembers the last 6 s of the camera and the blinker.\n" +
               "Sees the blind-spot lights and remembers them as it does the blinker.\n" +
               "Plans its own path 10 s ahead and predicts the blinker and reverse.\n" +
               "Trained on the driver's drives and all of his takeovers, from its first stage.\n" +
               "Learns his wheel at walking pace (to 5 m/s), not only at a stop.")
WEIGHTS = PACKAGE_WEIGHTS = Path(__file__).with_name("parallax_v4.npz")
MANIFEST = PACKAGE_MANIFEST = Path(__file__).with_name("parallax_v4.json")
SCALE = (1, 5, 1, 2, 2, 10)
READ_T = .25  # the content read's saliency temperature (training: fov/fixed/v4side_net.py READ_T)
# motion-token columns V4 never reads: Big's plan (7-18, 27-38) and lane lines (3-6, 23-26)
HIDDEN_COLUMNS = np.array(list(range(3, 19)) + list(range(23, 39)))


class PastTable:
  """The fixed maths of one past frame, done once per new grid (context finish) so a frame's forecast only reads small arrays.
  Training rebuilds each past token from its fp16 PCA token (tok @ proj.T + mean) and normalises it ((g - grid_mean) / grid_std).
  The glimpse read is linear in that grid, so the head uses the PCA token directly:
    content . g_norm = (content @ q.T) . tok + content . c,  q = proj.T / grid_std, c = (mean - grid_mean) / grid_std
    spatial(g_norm)  = tok @ (q @ W_spatial.T) + c @ W_spatial.T   (the spatial layer has no bias)"""
  def __init__(self, p):
    proj = np.asarray(p["ctx.past_proj"], np.float32)
    self.mean = np.asarray(p["ctx.past_mean"], np.float32)
    self.proj = proj
    gm, gs = np.asarray(p["ctx.grid_mean"], np.float32), np.asarray(p["ctx.grid_std"], np.float32)
    self.q = np.ascontiguousarray(proj.T / gs)   # [128, 512]
    self.c = (self.mean - gm) / gs   # [512]
    ws = np.asarray(p["spatial.1.weight"][0], np.float32)   # [S, 512]
    self.qs = np.ascontiguousarray(self.q @ ws.T)   # [128, S]
    self.cs = self.c @ ws.T   # [S]

  def frame(self, grid):
    """(PCA tokens [32, 128] after the fp16 store, their spatial values [32, S]) of one raw grid [32, 512]"""
    tok = ((np.asarray(grid, np.float32) - self.mean) @ self.proj).astype(np.float16).astype(np.float32)
    return tok, tok @ self.qs + self.cs

  def grids(self, tok):
    """the normalised grids [..., 32, 512] the training store rebuilds from PCA tokens (the reference path)"""
    return tok @ self.q + self.c


def use_package(npz, manifest):
  """the head's weights from another package file (modeld: the own-vision steering switch), before any head or context is made"""
  global WEIGHTS, MANIFEST
  WEIGHTS, MANIFEST = Path(npz), Path(manifest)
  weights.cache_clear()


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


def side_encoder(p):
  """the encoder of the side strips (heads/edge.py) from the head's weights file"""
  return Encoder({k: v[0] for k, v in p.items() if k.startswith("side_enc.")}, raw="side_new.raw" in p)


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
    # the gas / brake and steering requests are read from the plan, .25 s ahead: present when the weights file carries request_path.*
    self.has_request_path = "request_path" in self.linear
    self.has_blinker = "blink_head.1" in self.linear
    self.has_reverse = "reverse_head.1" in self.linear
    self.has_scene = "lane_head.1" in self.linear and "lead_head.1" in self.linear
    self.plan = self.blinker = self.reverse = self.scene_raw = None
    self.ask = p["memoryk.weight"].shape[1]
    self.glimpses = p["content.weight"].shape[1] // 512
    # rich memory: the glimpse positions cover 32 current tokens plus 32 per past frame (0 = no past read)
    self.past = p["position.weight"].shape[1] // self.glimpses // 32 - 1
    # lamp history: the lamp embedding reads 80 more columns after the 5 lamp columns (0 = none)
    self.lamp_hist = p["signal.embed.weight"].shape[2] - 5
    # the car's own motion as an input: ctx.motion_mask [4, 40] keeps (1) or removes (0, the training mean) each motion column, as the
    # head was trained (none = every column); a head without motion inputs predicts its motion from vision instead
    self.motion_mask = weights()["ctx.motion_mask"][0] if "ctx.motion_mask" in weights() else None
    self.looks = p["look.weight"].shape[1] // 36
    self.past_table = PastTable({**weights(), **p}) if self.past and "ctx.past_proj" in weights() else None
    # side view: present when the weights file carries side_* weights. A slot without tokens (no wide camera, or a strip frame not
    # encoded in time) has its side cells masked, as in training, so without the wide camera the head runs without side cells.
    self.side = side_encoder(p) if "side_cell.weight" in p else None
    # a net of its own for the newest slot (vision/sidenet.py), present with side_new.* weights: a root term and the slot's look cells
    self.has_side_net = "side_new.root.weight" in p
    # its look cells: 50 of two strips, or 95 of one wide picture (then the older slots, which read the strips, have 45 cells that no read sees)
    self.wide = self.has_side_net and p["side_new.read.where"].shape[-2] > 2 * SIDE_CELLS
    self.newest_cells = WIDE_CELLS if self.wide else SIDE_CELLS
    # the car's windows in the driver camera (vision/cabin.py), present with side_cabin.* weights: a root term from the newest slot and look cells in
    # every slot, from a net of its own (vision/sidenet.py). A slot without an answer has its cells masked, as in training
    self.has_cabin = "side_cabin.root.weight" in p
    if self.has_cabin:   # what tells the slots apart, the newest first [8, 1, 28]
      self.cabin_slot = np.concatenate((p["side_cabin.slot"][0], p["side_cabin.older"][0, 0]))
    self.side_used = False
    self._side_learned = {}   # id(tokens) -> (tokens, their learned side cells): see _slot_side_cells
    # microphone: present when the weights file carries audio.* weights; no audio (or every step masked) adds exactly 0
    self.has_audio = "audio.out.weight" in p
    # map input: present when the weights file carries nav.* weights; no map (navinput.py feature None) adds nothing
    self.has_nav = "nav.out.weight" in p
    # content read: present when the weights file carries read_* weights. Saliency heads over all cells plus a per-channel max over the
    # newest two slots, added to the root before the first decode
    self.has_read = "read_score.weight" in p
    self._read = None, None, None   # which slots were read last -> which cells (None = all), their slot / position terms
    self.dcam = None

  def content_read(self, spatial, where, groups):
    """spatial = the cells that are read [m, 36], where = their slot / position terms [n, heads, m] -> the root term [n, 1, H]. Saliency: one
    linear score per cell and head plus that term, softmax at READ_T over the cells; peak: the per-channel max over each of groups = lists of
    cells [.., 36] of the newest two slots (a group without cells is 0)."""
    score = np.ascontiguousarray(self._fc("read_score", spatial[None]).swapaxes(-1, -2))   # one head's scores beside each other: a faster softmax
    seen = _softmax((score + where) / np.float32(READ_T)) @ spatial
    x = np.zeros((self.n, 1, self.params["read_out.0.weight"].shape[-1]), np.float32)
    x[..., :seen.shape[1] * 36] = seen.reshape(self.n, 1, -1)
    for k, cells in enumerate(groups, seen.shape[1]):
      if cells:
        x[..., k * 36:(k + 1) * 36] = np.max([c.reshape(-1, 36).max(axis=0) for c in cells], axis=0)
    return self._fc("read_out.2", self._norm("read_out.0", x))

  def _places(self, side, cabin):
    """(slot, number of the cell in training's row of the slot) of each cell in the order of _raw: Big's cells of the 8 slots, the newest slot's
    side cells, the older slots' side cells, the 8 slots' cells of the driver camera's windows"""
    blocks = [(range(8), 0, 128)]
    if side:
      blocks += [(range(1), 128, self.newest_cells), (range(1, 8), 128, SIDE_CELLS)]
    if cabin:
      blocks += [(range(8), 128 + self.newest_cells, CABIN_CELLS)]
    return np.concatenate([np.stack(np.meshgrid(slots, np.arange(first, first + n), indexing="ij"), -1).reshape(-1, 2) for slots, first, n in blocks]).T

  def _slot_side_cells(self, new, old, side_tokens, delta, newest=None):
    """side_cells of the 8 slots' tokens (None = black strips), written into new [newest_cells, 36] (slot 0) and old [7, 50, 36]; newest = the
    look cells of slot 0 from its own net, in place of its tokens. A frame's tokens stay the same while the frame moves through the
    slots, so the projection of each is kept from the step that first read it: the same per-slot matmul, so the same result."""
    kept = {}
    for j, t in enumerate(side_tokens):
      hit = self._side_learned.get(id(t))
      if hit is None or hit[0] is not t:
        x = np.zeros((SIDE_CELLS, 32), np.float32) if t is None else np.asarray(t, np.float32).reshape(SIDE_CELLS, -1)
        hit = (t, self._fc("side_cell", x[None, None])[0, 0])
      kept[id(t)] = hit   # the entry keeps t, so its id is not used again by another array while it is kept
      if j or newest is None:   # the slot term after the projection, as in side_cells
        np.add(hit[1], self.params["side_slot"][0, 0, j], out=(old[j - 1] if j else new)[:, :28])
    self._side_learned = kept
    if newest is not None:
      new[:, :28] = newest
    side_geometry(delta[:1], *((WIDE_BEARING, WIDE_ROW) if self.wide else (SIDE_BEARING, SIDE_ROW)), out=new[None, :, 28:])
    side_geometry(delta[1:], out=old[..., 28:])

  def _cabin_cells(self, out, answers, delta):
    """the look cells of the driver camera's windows, written into out [8, 120, 36]: answers = of each slot the net's look cells [120, 28]
    (None = no picture of that frame, its cells are not read)"""
    for j, cells in enumerate(answers):
      if cells is None:
        out[j, :, :28] = 0.
      else:
        np.add(cells, self.cabin_slot[j], out=out[j, :, :28])
    side_geometry(delta, CABIN_BEARING, CABIN_ROW, out=out[..., 28:])

  def side_cells(self, tokens, delta):
    """tokens [8 slots, 50, C], delta [8, 4] -> [8, 50, 36] cells appended to the slots' Big cells."""
    learned = self._fc("side_cell", np.asarray(tokens, np.float32)[None])[0] + self.params["side_slot"][0, 0]
    return np.concatenate((learned, side_geometry(np.asarray(delta, np.float64))), axis=-1)

  def _raw(self, x, valid, sig, summary, grid, older, available, cells, history, side_tokens=None, delta=None, audio=None, past=None,
           lamp_history=None, nav=None, side_answer=None, cabin=None):
    fc = self._fc
    if self.lamp_hist:   # the blinker history columns at each lamp index; none = "no lamp seen yet", as in training
      extra = np.tile(LAMP_NEVER, self.lamp_hist // len(LAMP_NEVER)) if lamp_history is None else lamp_history
      sig = np.concatenate((sig, np.broadcast_to(extra, sig.shape[:-1] + (self.lamp_hist,))), axis=-1)
    x = x.copy()
    x[:, HIDDEN_COLUMNS] = 0.
    motion = self._recent("motion", x, valid, 3) + .18 * fc("summary.1", summary[None])
    signal = self._recent("signal", sig, valid, 2)
    request = self._norm("request.0", np.concatenate((motion, signal), axis=-1))
    ask = _silu(fc("request.1", request))
    content = fc("content", ask).reshape(self.n, self.glimpses, 512)
    if self.past and past is not None and len(past) == 3:
      # past frames as PCA tokens (PastTable): the same read, with the per-grid maths done once in the context
      tok, stok, past_ok = past
      t = self.past_table
      scores = np.concatenate(((content @ grid.T), (content @ t.q.T) @ tok.reshape(-1, 128).T + (content @ t.c)[..., None]), axis=-1)
      image_scores = scores / np.float32(512.**.5) + fc("position", ask).reshape(self.n, self.glimpses, 32 * (1 + self.past))
      image_scores[..., 32:][..., np.repeat(~past_ok, 32)] = -np.inf
      w = _softmax(image_scores)
      spatial = fc("spatial.1", w[..., :32] @ grid) + w[..., 32:] @ stok.reshape(-1, stok.shape[-1])
      image = fc("gridout", spatial.reshape(self.n, 1, -1))
    else:
      hidden_tokens = None
      if self.past:
        # the past grids join the current tokens in one glimpse read; a past frame without a grid is masked (no past yet = all masked)
        past_grids, past_ok = past if past is not None else (np.zeros((self.past, 32, 512), np.float32), np.zeros(self.past, bool))
        grid = np.concatenate((grid, past_grids.reshape(-1, 512)), axis=0)
        hidden_tokens = np.concatenate((np.zeros(32, bool), np.repeat(~past_ok, 32)))
      attention = (content @ grid.T) / np.float32(512.**.5)
      image_scores = attention + fc("position", ask).reshape(self.n, self.glimpses, grid.shape[0])
      if hidden_tokens is not None:
        image_scores[..., hidden_tokens] = -np.inf
      image = fc("gridout", fc("spatial.1", _softmax(image_scores) @ grid).reshape(self.n, 1, -1))

    # An extra null key has zero logit and value, including when all remote slots are masked.
    score = np.zeros((self.n, 1, 7), dtype=np.float32)
    score[..., :6] = (ask @ fc("memoryk", older).swapaxes(-1, -2)) / np.float32(self.ask**.5)
    score[..., :6][..., ~available] = -np.inf
    remote = fc("memoryout", _softmax(score)[..., :6] @ fc("memoryv", older))

    root = motion + .12 * image + .10 * remote
    if self.has_audio and audio is not None and audio[1].any():
      root = root + .10 * audio_read(self.params, "audio.", ask, audio[0], audio[1])
    if self.has_nav and nav is not None:
      root = root + mapinput.read(self.params, ask[0], nav)[None]
    newest = None
    if self.has_side_net and side_tokens is not None:
      if side_answer is None:   # no answer of the newest slot's net: no side view at all, as the training rows without one
        side_tokens = None
      else:
        width = root.shape[-1]
        root = root + side_answer[:width]
        newest = side_answer[width:].reshape(self.newest_cells, -1)
    have = np.array([t is not None for t in side_tokens]) if self.side is not None and side_tokens is not None else np.zeros(8, bool)
    have[0] |= newest is not None
    # no slot with tokens: the head without side cells (exactly)
    self.side_used = bool(have.any())
    # all cells in one array without gaps, in the order of _places; have / history / seated say which slots' cells are read
    ends = np.cumsum([8 * 128] + [self.newest_cells, 7 * SIDE_CELLS] * self.side_used + [8 * CABIN_CELLS] * (cabin is not None))
    spatial = np.empty((ends[-1], 36), np.float32)
    parts = np.split(spatial, ends[:-1])
    main = parts[0].reshape(8, 128, 36)
    main[:] = cells
    new = old = seat = None
    seated = np.zeros(8, bool)
    delta = None if delta is None else np.asarray(delta, np.float64)
    if self.side_used:
      new, old = parts[1], parts[2].reshape(7, SIDE_CELLS, 36)
      self._slot_side_cells(new, old, side_tokens, delta, newest)
    if cabin is not None:
      width = root.shape[-1]
      root = root + cabin[0][:width]
      seat, seated = parts[-1].reshape(8, CABIN_CELLS, 36), np.array([a is not None for a in cabin])
      self._cabin_cells(seat, [None if a is None else a[width:].reshape(CABIN_CELLS, -1) for a in cabin], delta)
    have, seated = have & history, seated & history
    key = history.tobytes(), have.tobytes(), seated.tobytes(), self.side_used, cabin is not None
    if self._read[0] != key:   # the same cells are read on nearly every frame
      slot, cell = self._places(*key[-2:])
      ok = np.where(cell < 128, history[slot], np.where(cell < 128 + self.newest_cells, have[slot], seated[slot]))
      terms = self.params["read_where"][:, :, slot[ok], cell[ok]] if self.has_read else None
      self._read = key, None if ok.all() else ok, terms
    if self._read[1] is not None:   # a cell that is not read is left out: the same as a score of -inf
      spatial = spatial[self._read[1]]
    if self.has_read:
      # the peaks: forward, left, right (of the wide picture the middle column in both), then the left and the right half of the windows
      half, middle = SIDE_CELLS // 2, CABIN_COLUMNS // 2
      two = [k for k in (0, 1) if history[k]]
      groups = [[main[k] for k in two]]
      if self.side_used:
        left = np.arange(WIDE_CELLS) % 19 <= 9 if self.wide else np.arange(SIDE_CELLS) < half
        groups += [([new[m]] if have[0] else []) + ([old[0, a:a + half]] if have[1] else []) for m, a in ((left, 0), (left[::-1], half))]
      elif cabin is not None:
        groups += [[], []]
      if cabin is not None:
        rows = seat[:2].reshape(2, -1, CABIN_COLUMNS, 36)
        groups += [[rows[k][:, a:a + middle] for k in (0, 1) if seated[k]] for a in (0, middle)]
      root = root + self.content_read(spatial, self._read[2], groups)
    features, out = self._decode(root, signal)
    for _ in range(2):
      query = _silu(fc("query.1", self._norm("query.0", features))) + fc("path", out)
      rays = fc("look", query).reshape(self.n, self.looks, 36)
      scores = (rays @ spatial.T) / np.float32(6.)
      view = (_softmax(scores) @ spatial).reshape(self.n, 1, self.looks * 36)
      features, out = self._decode(root + .15 * fc("mix.1", view), signal)
    if not np.isfinite(out).all():
      raise ValueError("Nonfinite Parallax V4 forecast")
    unit = _unit(features)   # the output heads normalise the same features: do it once
    if self.has_plan:
      plan = fc("plan_head.3", _silu(fc("plan_head.1", self._norm("plan_head.0", features, unit))))
      self.plan = plan[:, 0].mean(axis=0)
      if self.has_request_path:
        out = np.concatenate((fc("request_path", plan), out[..., 2:]), axis=-1)
    if self.has_blinker:
      logits = fc("blink_head.3", _silu(fc("blink_head.1", self._norm("blink_head.0", features, unit))))[:, 0]
      self.blinker = (1. / (1. + np.exp(-logits))).mean(axis=0).reshape(len(BLINKER_HORIZONS), 2)
    if self.has_reverse:
      logits = fc("reverse_head.3", _silu(fc("reverse_head.1", self._norm("reverse_head.0", features, unit))))[:, 0]
      self.reverse = (1. / (1. + np.exp(-logits))).mean(axis=0)
    if self.has_scene:   # lane lines, road edges and leads (UI only): raw outputs, decoded by scene()
      self.scene_raw = tuple(fc(f"{name}.3", _silu(fc(f"{name}.1", self._norm(f"{name}.0", features, unit))))[:, 0].mean(axis=0)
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

  def predict(self, x, valid, sig, summary, grid, older, available, cells, history, side_tokens=None, delta=None, audio=None, past=None,
              lamp_history=None, nav=None, side_answer=None, cabin=None):
    """Return float32 [m/s², °/s, 2 x °/m, m, m/s, °], as heads.head.Head.predict. side_tokens: one entry per history slot (None =
    that slot frame has no tokens), delta [8, 4] slot poses; both from the context, for weights with a side view.
    side_answer: vision/sidenet.py's array for the newest slot (None = none in time), for weights with that net.
    cabin: the array of the driver camera's windows per history slot (None = no picture of that frame), or None = no driver camera. Without the
    newest slot's the head runs without the driver camera."""
    if self.motion_mask is not None:
      x = np.asarray(x, dtype=np.float32) * self.motion_mask
    values = _inputs((x, valid, sig, summary, grid, older, available, cells, history))
    self.plan = self.blinker = self.reverse = self.scene_raw = None
    if self.side is None:
      side_tokens = None
    elif side_tokens is not None:
      if len(side_tokens) != 8:
        raise ValueError("Invalid Parallax V4 side tokens")
      delta = np.zeros((8, 4)) if delta is None else np.asarray(delta, np.float64).reshape(8, 4)
    if side_answer is not None:
      side_answer = np.asarray(side_answer, np.float32)
      size = self.params["side_new.root.weight"].shape[1] + self.newest_cells * 28 if self.has_side_net else 0
      if side_answer.shape != (size,) or not np.isfinite(side_answer).all():
        raise ValueError("Invalid Parallax V4 side answer")
    if cabin is not None and cabin[0] is None:   # none for the newest slot: no driver camera at all, as the training rows without one
      cabin = None
    if cabin is not None:
      size = self.params["side_cabin.root.weight"].shape[1] + CABIN_CELLS * 28 if self.has_cabin else 0
      if len(cabin) != 8 or any(a is not None and (a.shape != (size,) or a.dtype != np.float32) for a in cabin) \
         or not np.isfinite(cabin[0]).all():
        raise ValueError("Invalid Parallax V4 driver camera answer")
      delta = np.zeros((8, 4)) if delta is None else np.asarray(delta, np.float64).reshape(8, 4)
    if audio is not None:
      mel, ok = np.asarray(audio[0], dtype=np.float32), np.asarray(audio[1], dtype=bool)
      if mel.shape != (STEPS, 128) or ok.shape != (STEPS,) or not np.isfinite(mel).all():
        raise ValueError("Invalid Parallax V4 audio input")
      audio = (mel, ok)
    if past is not None and len(past) == 3:   # PCA tokens + spatial values per past frame (context: PastTable.frame)
      tok, stok, ok = np.asarray(past[0], dtype=np.float32), np.asarray(past[1], dtype=np.float32), np.asarray(past[2], dtype=bool)
      if self.past_table is None or tok.shape != (self.past, 32, 128) or stok.shape[:2] != (self.past, 32) or ok.shape != (self.past,) \
         or not np.isfinite(tok).all() or not np.isfinite(stok).all():
        raise ValueError("Invalid Parallax V4 past tokens")
      past = (tok, stok, ok)
    elif past is not None:
      grids, ok = np.asarray(past[0], dtype=np.float32), np.asarray(past[1], dtype=bool)
      if not self.past or grids.shape != (self.past, 32, 512) or ok.shape != (self.past,) or not np.isfinite(grids).all():
        raise ValueError("Invalid Parallax V4 past grids")
      past = (grids, ok)
    if lamp_history is not None:
      lamp_history = np.asarray(lamp_history, dtype=np.float32)
      if not self.lamp_hist or lamp_history.shape != (self.lamp_hist,) or not np.isfinite(lamp_history).all():
        raise ValueError("Invalid Parallax V4 lamp history")
    if nav is not None:
      nav = np.asarray(nav, dtype=np.float32)
      if not self.has_nav or nav.shape != (navinput.FEATURE,) or not np.isfinite(nav).all():
        raise ValueError("Invalid Parallax V4 map input")
    with np.errstate(over="ignore"):   # for _silu
      return self._raw(*values, side_tokens=side_tokens, delta=delta, audio=audio, past=past,
                       lamp_history=lamp_history, nav=nav, side_answer=side_answer, cabin=cabin).mean(axis=0) * self.scale


__all__ = ["PLAN_CHANNELS", "V4Head", "weights"]
