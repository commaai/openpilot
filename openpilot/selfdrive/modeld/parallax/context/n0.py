"""Causal 20 Hz inputs for the N0 head: the V4 head (heads/v4.py) on our own vision encoder, with no input from Big. Per camera frame
the encoder (vision/n0.py, EfficientNet-B0 on Big's warped crops) gives grid [32, 256] and early [128, 256] in its PCA space; the
weights' trainable projections (mnx_grid 256 -> 512, mnx_sum 512 -> 64, mnx_cell 256 -> 24) make the head's vision inputs, as training
does (PFSide.forward, the mnx branch):
  grid      the source frame's mnx_grid(grid)
  summary   mnx_sum of that grid's token mean
  memory    each memory row's mnx_sum of its frame's projected token mean (the 64 summary columns of the row)
  past      the projected grids of the frames 4 x past_stride x k frames before the source frame (masked where none)
  cells     columns 0-23 mnx_cell(early) of each history slot's frame (0 where the slot has no frame), 24-30 zero (the occupancy mass
            and the depth columns come from Big's grid in V4), 31-35 the slot geometry (image position, age, yaw) as V4
History entries (cell slots 1-7, memory rows, past grids) are rounded to binary16 before the projections, as the training table holds
them; the source frame and cell slot 0 stay float32, as training computes the newest frame live. Motion, lamps, lamp history, blind
spots and the side view are V4's (V4Context). The lane and path token columns are zero."""

import numpy as np

from . import runtime
from .indexes import PAST_FRAME_STEP
from .v4 import V4Context, V4History
from ..heads import v4 as v4_module

N0_KEYS = ("mnx_grid.weight", "mnx_grid.bias", "mnx_sum.weight", "mnx_sum.bias", "mnx_cell.weight", "mnx_cell.bias")
MOTION_KEYS = ("center", "scale", "diffmean", "diffstd")
NO_LANES, NO_PATH = np.zeros(4, np.float32), np.zeros((2, 5), np.float32)
# the slot geometry of a cell (columns 31-35) does not depend on the slot's depth: a placeholder slot for cells_from_slots
_GEOMETRY_SLOT = (np.zeros((128, 28), np.float16), np.ones(128, np.float32))


def is_n0(weights):
  """True for weights with the N0 projections (an N0 package)"""
  return all(k in weights for k in N0_KEYS)


def two_frame(weights):
  """True for an N0 package whose encoder reads two frames (ctx.two_frame: the newest frame, then the frame before it)"""
  return "ctx.two_frame" in weights


def _linear(w, name):
  """(weight [out, in], bias [out]) of a packaged linear layer (the package may keep a leading seed axis of 1)"""
  weight, bias = np.asarray(w[name + ".weight"], np.float32), np.asarray(w[name + ".bias"], np.float32)
  return weight.reshape(weight.shape[-2:]), bias.reshape(-1)


class N0Context(V4Context):
  EARLY = True

  def __init__(self, max_bridge=0):
    w = v4_module.weights()
    if not is_n0(w):
      raise ValueError("Not an N0 package: no mnx_* projections")
    self.v4 = {k: np.asarray(w["ctx." + k], dtype=np.float64) for k in MOTION_KEYS}
    self.grid_w, self.grid_b = _linear(w, "mnx_grid")
    self.sum_w, self.sum_b = _linear(w, "mnx_sum")
    self.cell_w, self.cell_b = _linear(w, "mnx_cell")
    if self.grid_w.shape != (512, 256) or self.sum_w.shape != (64, 512) or self.cell_w.shape != (24, 256):
      raise ValueError("Unexpected N0 projection shapes")
    self.past_count = int(w["ctx.past_count"][0]) if "ctx.past_count" in w else 0
    self.past_stride = int(w["ctx.past_stride"][0]) if "ctx.past_stride" in w else 1
    self.past_table = None
    self.lamp_hist = "ctx.lamp_hist" in w
    self.lamp_width = int(w["signal.embed.weight"].shape[2]) - 5 if self.lamp_hist else 0
    self.blindspot = (False, False)
    # a head trained on the current frame alone (ctx.now_only: the fit's mnx_now_only) reads no memory content, no past grids and no
    # content of cell slots 1-7, as in its training
    self.now_only = "ctx.now_only" in w
    # a head whose trainer fed no cell content on any slot (ctx.cells_off: N0A, the now-only gather before the trainer's 5ac9a68) reads
    # no content in cell slot 0 either
    self.cells_off = "ctx.cells_off" in w
    runtime.Context.__init__(self, max_bridge=max_bridge)

  def project(self, mean):
    """the summary space (64) of a projected grid's token mean [512]"""
    return (np.asarray(mean, np.float32) @ self.sum_w.T + self.sum_b).astype(np.float32)

  def reset(self):
    V4Context.reset(self)
    # a memory row is history: the binary16 version of its frame (index 1 of the frame's summary pair)
    self.history = V4History(lambda pair: self.project(pair[1]))

  def _taps(self, visual, early, off_summary):
    """one frame's encoder outputs -> (grid, summary, stage) pairs (float32 for the frame as the source / slot 0, binary16-rounded
    inputs for the frame as history)"""
    g = np.asarray(visual, dtype=np.float32).reshape(32, 256)
    e = np.asarray(early, dtype=np.float32).reshape(128, 256)
    if not (np.isfinite(g).all() and np.isfinite(e).all()):
      self.reset()
      raise ValueError('Nonfinite N0 encoder outputs')
    g16, e16 = g.astype(np.float16).astype(np.float32), e.astype(np.float16).astype(np.float32)
    grid = (g @ self.grid_w.T + self.grid_b, g16 @ self.grid_w.T + self.grid_b)
    summary = (grid[0].mean(0), grid[1].mean(0))
    stage = (e @ self.cell_w.T + self.cell_b, e16 @ self.cell_w.T + self.cell_b)
    return grid, summary, stage

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary=None, *, prefix=False):
    """runtime.Context.step on the encoder outputs (visual = grid [32, 256], early = [128, 256]); no lanes or path"""
    return runtime.Context.step(self, frame_id, timestamp_ns, speed, curvature, left, right, NO_LANES, NO_PATH, visual, early, None,
                                prefix=prefix)

  def finish(self, lanes, path, visual, early, off_summary=None):
    """runtime.Context.finish on the encoder outputs of the frame begin() started; no lanes or path"""
    return runtime.Context.finish(self, NO_LANES, NO_PATH, visual, early, None)

  def _advance_post(self, i, frame_id, timestamp_ns, item, grid, summary, stage, real):
    if self.past_count and real:
      # a past grid is history: the projected binary16 grid. A skipped frame stores none: a past frame there is masked, as in training
      self.past[int(frame_id)] = grid[1]
      oldest = int(frame_id) - PAST_FRAME_STEP * self.past_stride * self.past_count - 8
      for f in [f for f in self.past if f < oldest]:
        del self.past[f]
    self.history.add_row(summary, frame_id)
    # a skipped frame holds the last frame's data, so it shares that frame's cell content
    if not real and len(self.views) > 1 and self.views[-2] is not None and self.views[-2][2] is grid and i - 1 in self.frames:
      self.frames[i] = self.frames[i - 1]
    else:
      self.frames[i] = stage
    self.frames.pop(i - int(runtime.TTL * runtime.RATE) - 6, None)
    self.views[-1] = (frame_id, timestamp_ns, grid, summary, item, real)

  def _past(self):
    """(projected grids [past_count, 32, 512], validity) of the past frames (0 where masked)"""
    grids = np.zeros((self.past_count, 32, 512), np.float32)
    ok = np.zeros(self.past_count, bool)
    for k in range(1, self.past_count + 1):
      hit = self.past.get(int(self.source_frame) - PAST_FRAME_STEP * self.past_stride * k)   # the exact frame, as training reads it
      if hit is not None:
        grids[k - 1] = hit
        ok[k - 1] = True
    return grids, ok

  def _inputs(self):
    states = np.asarray(self.tokens)[list(runtime.MOTION_TICKS)]
    s = self.v4
    x = np.column_stack(((states - s["center"]) / s["scale"],
                         (states[0] - states - s["diffmean"]) / s["diffstd"])).clip(-6., 6.).astype(np.float32)
    raw = states[:, 19:23]
    lamps = np.column_stack((raw[:, 0] < 0, raw[:, 0] > 0, raw[:, 2] / 3., raw[:, 3] / 5., np.full(4, float(self.rhd)))).astype(np.float32)
    self.lamp_inputs = self._lamp_columns() if self.lamp_hist else None
    self.source_frame, self.source_timestamp_ns, grid, summary, (idx, mask, delta) = self.source()
    self.past_inputs = self._past() if self.past_count else None
    older, available = self.history.context()
    # cell content: slot 0 as the source frame (float32), the older slots as history (binary16); a slot without a frame reads 0
    slots = [self.frames[int(j)] for j in idx]
    content = np.stack([slots[0][0]] + [slot[1] for slot in slots[1:]]) * np.asarray(mask, np.float32)[:, None, None]
    if self.now_only:   # training zeroes the history before its projections: memory content, past grids, slots 1-7 content
      older, available = older.copy(), np.zeros_like(available)
      older[:, :64] = 0.
      content[0 if self.cells_off else 1:] = 0.
      if self.past_count:
        self.past_inputs = (np.zeros_like(self.past_inputs[0]), np.zeros_like(self.past_inputs[1]))
    cells = runtime.cells_from_slots([_GEOMETRY_SLOT] * len(slots), delta)
    cells[0, ..., :24] = content
    cells[0, ..., 24:31] = 0.
    self.side_inputs = ([self.slot_tokens(self.tick_frame.get(int(j), -1)) for j in idx], np.asarray(delta, np.float64))
    base = (x[:, runtime.MOTION], np.ones(4, bool), lamps, self.project(summary[0]), grid[0], older, available)
    return tuple(np.ascontiguousarray(v[None]) for v in base) + (cells, mask[None])
