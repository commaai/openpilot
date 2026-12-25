"""Causal 20 Hz inputs for the V4 head (heads/v4.py): runtime.Context with V4's own statistics, and the summary and memory slots made
from the mean of Big's vision grid (projected with V4's own table) in place of Big's summary. History slots, lamps and motion are
built as in runtime.Context.

Rich memory (weights with ctx.past_count): the context keeps the grids of recent frames, each passed through the weights' PCA table
(512 -> 128 per token and back, fp16 in between: exactly what training read), and hands the head the grids of the frames
4 x past_stride x k frames before the source frame (k = 1 .. past_count; training: 16 frames at 0.4 s or 32 at 0.2 s, never a
mismatch: both numbers come from the weights). A frame without a stored grid is masked, as in training.

Lamp history (weights with ctx.lamp_hist): 80 columns (lamp_inputs) that the head appends to the lamps at each of the 4 motion
indexes, from the car's own
blinkers only: left / right now and 0.2 ... 6.2 s back, at 8 and 20 s, at 15 / 40 / 80 m back, and per side the time and distance
since it was last on (not reset when it goes off; capped at 60 s / 500 m) and how long it was on that time."""

import numpy as np

from . import runtime
from .indexes import LAMP_CAP_M, LAMP_CAP_S, LAMP_FRAMES_BACK, LAMP_METRES_BACK, LAMP_ROWS, MOTION_TICKS, PAST_FRAME_STEP, RATE
from ..heads import head as head_module
from ..heads import v4 as v4_module

CTX_KEYS = ("center", "scale", "diffmean", "diffstd", "grid_mean", "grid_std", "mean", "std", "proj", "mass_mean", "mass_std")


def v4_statistics():
  w = v4_module.weights()
  return {k: np.asarray(w["ctx."+k], dtype=np.float64) for k in CTX_KEYS}




class V4History(runtime.History):
  """runtime.History with the memory rows projected by V4's table (from the mean of the vision grid)"""
  def __init__(self, project):
    super().__init__()
    self.project = project

  def project_row(self, summary):
    return self.project(summary)


class V4Context(runtime.Context):
  # the V4 head reads no output of the current frame's Big run, so modeld can run it during the Big wait (begin / finish)
  EARLY = True

  def __init__(self, max_bridge=0):
    self.v4 = v4_statistics()
    # the grid normalisation in float32 (the head reads it as float32): 3x faster than in float64, a difference of at most 1 ulp
    self.grid_norm = (self.v4["grid_mean"].astype(np.float32), self.v4["grid_std"].astype(np.float32))
    w = v4_module.weights()
    self.past_count = int(w["ctx.past_count"][0]) if "ctx.past_count" in w else 0
    self.past_stride = int(w["ctx.past_stride"][0]) if "ctx.past_stride" in w else 1
    self.past_table = v4_module.PastTable(w) if self.past_count else None
    self.lamp_hist = "ctx.lamp_hist" in w
    # history columns the head reads after the 5 lamp columns: 80 = the blinkers; 160 = the blinkers, then the blind-spot flags in
    # the same layout (training: timing_grid sidehist.py)
    self.lamp_width = int(w["signal.embed.weight"].shape[2]) - 5 if self.lamp_hist else 0
    self.blindspot = (False, False)   # carState left / rightBlindspot of the newest frame (the runner sets it before each step)
    super().__init__(max_bridge=max_bridge)
    # the occupancy mass in the cells is normalised by the shared geometry table; V4 was trained with its own
    shared = head_module.weights()
    self.mass_shared = (np.asarray(shared["occ.mean"], np.float64), np.asarray(shared["occ.std"], np.float64).clip(min=1.e-6))

  def project(self, summary):
    s = self.v4
    row = (np.asarray(summary, dtype=float) - s["mean"]) / s["std"]
    return (row.clip(-6., 6.) @ s["proj"]).clip(-6., 6.).astype(np.float32)

  def reset(self):
    super().reset()
    self.history = V4History(self.project)
    self.past = {}
    self.past_inputs = None
    self.lamp_inputs = None
    # lamp history: one row per frame (frame id, time s, distance m, left, right lamp, left, right blind spot) and per signal and
    # side the last on time / distance / duration. A ring written twice (row i and i + N), so the last N rows are always one ordered
    # view: no per-frame copy of the history
    self.lamp_size = LAMP_ROWS
    self.lamp_buf = np.zeros((2 * self.lamp_size, 7), np.float64)
    self.lamp_pos = -1
    self.lamp_count = 0
    self.lamp_state = [[-np.inf, -np.inf, None, 0.] for _ in range(4)]   # left lamp, right lamp, left blind spot, right blind spot
    self.lamp_t = self.lamp_m = 0.
    self.lamp_rises = True   # no reverse yet in this drive: the metres only rise and are searched by halving

  def _advance_post(self, i, frame_id, timestamp_ns, item, grid, summary, stage, real):
    if self.past_count and real:
      # once per new Big grid (finish / step): the training store's fp16 PCA tokens and the head's fixed maths on them (PastTable),
      # so a frame only copies small arrays. A skipped frame (filled with the last inputs) stores none: a past frame there is masked, as in training
      self.past[int(frame_id)] = self.past_table.frame(grid)
      oldest = int(frame_id) - PAST_FRAME_STEP * self.past_stride * self.past_count - 8
      for f in [f for f in self.past if f < oldest]:
        del self.past[f]
    super()._advance_post(i, frame_id, timestamp_ns, item, grid, summary, stage, real)

  def _observe(self, v, k, left, right, lanes, poly):
    if self.lamp_hist:
      # the car state of this frame (begin / step, and each skipped frame with the last inputs): one ring row per frame ID
      self.lamp_t += 1. / RATE
      self.lamp_m += float(v) / RATE   # reverse takes the metres back
      self.lamp_rises &= v >= 0
      signals = (left, right, *self.blindspot)
      for signal, on in enumerate(signals):
        st = self.lamp_state[signal]
        if on:
          st[2] = self.lamp_t if st[2] is None else st[2]
          st[0], st[1], st[3] = self.lamp_t, self.lamp_m, self.lamp_t - st[2]
        else:
          st[2] = None
      self.lamp_pos = (self.lamp_pos + 1) % self.lamp_size
      self.lamp_count = min(self.lamp_count + 1, self.lamp_size)
      row = (int(self.last_frame_id), self.lamp_t, self.lamp_m, *(float(bool(on)) for on in signals))
      self.lamp_buf[self.lamp_pos] = row
      self.lamp_buf[self.lamp_pos + self.lamp_size] = row
    super()._observe(v, k, left, right, lanes, poly)

  def _past(self):
    """(PCA tokens [past_count, 32, 128], their spatial values [past_count, 32, S], validity) of the past frames (0 where masked)"""
    tok = np.zeros((self.past_count, 32, 128), np.float32)
    stok = np.zeros((self.past_count, 32, self.past_table.qs.shape[1]), np.float32)
    ok = np.zeros(self.past_count, bool)
    for k in range(1, self.past_count + 1):
      hit = self.past.get(int(self.source_frame) - PAST_FRAME_STEP * self.past_stride * k)   # the exact frame, as training reads it
      if hit is not None:
        tok[k - 1], stok[k - 1] = hit
        ok[k - 1] = True
    return tok, stok, ok

  def _lamp_columns(self):
    """the lamp-history columns at the newest frame: the 80 blinker columns (training: v4lamphist.py), then with lamp_width 160 the
    80 blind-spot columns in the same layout (training: timing_grid sidehist.py)"""
    end = self.lamp_pos + self.lamp_size + 1
    rows = self.lamp_buf[end - self.lamp_count:end]
    now = len(rows) - 1
    # the row indices are the same for both signal pairs: find them once
    # the lamps at frames 4k back (k = 0..31), then 160 and 400 frames back (index = the first held frame at or after each)
    j_frames = np.clip(np.searchsorted(rows[:, 0], rows[now, 0] - LAMP_FRAMES_BACK), 0, now)
    # 15, 40 and 80 m back (held rows only, as training): the first row after the car was last that far behind this place
    m = rows[:, 2]
    if self.lamp_rises:
      j_metres = np.clip(np.searchsorted(m, m[now] - LAMP_METRES_BACK), 0, now)
    else:
      behind = m[::-1, None] < m[now] - LAMP_METRES_BACK
      j_metres = np.where(behind.any(0), len(m) - behind.argmax(0), 0)
    out = self._signal_columns(0, rows, j_frames, j_metres)
    return np.concatenate((out, self._signal_columns(1, rows, j_frames, j_metres))) if self.lamp_width == 160 else out

  def _signal_columns(self, signal, rows, j_frames, j_metres):
    """the 80 history columns of one signal pair (0 = blinkers, 1 = blind spots) at the newest frame"""
    t, m = rows[:, 1], rows[:, 2]
    out = np.zeros(80, np.float32)
    now = len(rows) - 1
    cols = slice(3 + 2 * signal, 5 + 2 * signal)
    out[:68] = rows[j_frames, cols].ravel()
    out[68:74] = rows[j_metres, cols].ravel()
    for side in range(2):
      last_t, last_m, _, dur = self.lamp_state[2 * signal + side]
      out[74 + 3 * side] = np.log1p(min(t[now] - last_t, LAMP_CAP_S))
      out[75 + 3 * side] = np.log1p(min(max(0., m[now] - last_m), LAMP_CAP_M))
      out[76 + 3 * side] = np.log1p(dur)
    return out

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary, *, prefix=False):
    """runtime.Context.step with the mean of the vision grid in place of Big's summary"""
    grid = np.asarray(visual, dtype=np.float32).reshape(32, 512)
    return super().step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, grid.mean(0), prefix=prefix)

  def finish(self, lanes, path, visual, early, off_summary):
    """runtime.Context.finish with the mean of the vision grid in place of Big's summary"""
    grid = np.asarray(visual, dtype=np.float32).reshape(32, 512)
    return super().finish(lanes, path, visual, early, grid.mean(0))

  def _inputs(self):
    states = np.asarray(self.tokens)[list(MOTION_TICKS)]
    s = self.v4
    x = np.column_stack(((states - s["center"]) / s["scale"],
                         (states[0] - states - s["diffmean"]) / s["diffstd"])).clip(-6., 6.).astype(np.float32)
    raw = states[:, 19:23]
    lamps = np.column_stack((raw[:, 0] < 0, raw[:, 0] > 0, raw[:, 2] / 3., raw[:, 3] / 5., np.full(4, float(self.rhd)))).astype(np.float32)
    self.lamp_inputs = self._lamp_columns() if self.lamp_hist else None
    self.source_frame, self.source_timestamp_ns, grid, summary, (idx, mask, delta) = self.source()
    visual = (np.asarray(grid, np.float32) - self.grid_norm[0]) / self.grid_norm[1]
    self.past_inputs = self._past() if self.past_count else None   # counted back from source(): a held-over source moves it too
    older, available = self.history.context()
    cells = runtime.cells_from_slots([self.frames[int(j)] for j in idx], delta)
    # side view: the tokens of each slot's frame (None where that frame has none) and the slot poses, for weights with a side view
    self.side_inputs = ([self.slot_tokens(self.tick_frame.get(int(j), -1)) for j in idx], np.asarray(delta, np.float64))
    self.side_answer = self.answer_of(self.tick_frame.get(int(idx[0]), -1))   # for weights with a net of their own for the newest slot
    self.cabin_inputs = [self.last_of(self.cabin_answers, self.tick_frame.get(int(j), -1)) for j in idx] if self.cabin_answers else None
    # occupancy mass columns: from the shared normalisation back to the mass, then V4's normalisation
    mean, std = self.mass_shared
    mass = cells[..., 24:28] * std + mean
    cells[..., 24:28] = ((mass - s["mass_mean"]) / s["mass_std"].clip(min=1.e-6)).clip(-6., 6.)
    base = (x[:, runtime.MOTION], np.ones(4, bool), lamps, self.project(summary), visual, older, available)
    return tuple(np.ascontiguousarray(v[None]) for v in base) + (cells, mask[None])
