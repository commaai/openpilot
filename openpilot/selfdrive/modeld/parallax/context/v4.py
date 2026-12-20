"""Causal 20 Hz inputs for the V4 head (heads/v4.py): runtime.Context with V4's own statistics, and the summary and memory slots made
from the mean of Big's vision grid (projected with V4's own table) in place of Big's summary. History slots, lamps and motion are
built as in runtime.Context."""
import numpy as np

from . import runtime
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

  def update(self, speed, summary, frame_id):
    self.tick += 1
    self.now = self.tick / runtime.RATE
    self.station = self.distance
    if frame_id % 4 == runtime.MEMORY_PHASE:
      self.rows.append((self.now, self.station, self.tick + 1 >= 136, self.project(summary)))
    while self.rows and self.now - self.rows[0][0] > 20.215 and (
        self.now - self.rows[0][0] > runtime.TTL or self.station - self.rows[0][1] > 88.):
      self.rows.popleft()
    self.distance += min(45., max(0., speed)) * .05


class V4Context(runtime.Context):
  def __init__(self, max_bridge=0):
    self.v4 = v4_statistics()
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

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, off_summary, *, prefix=False):
    """runtime.Context.step with the mean of the vision grid in place of Big's summary"""
    grid = np.asarray(visual, dtype=np.float32).reshape(32, 512)
    return super().step(frame_id, timestamp_ns, speed, curvature, left, right, lanes, path, visual, early, grid.mean(0), prefix=prefix)

  def _inputs(self):
    states = np.asarray(self.tokens)[[30, 20, 10, 0]]
    s = self.v4
    x = np.column_stack(((states - s["center"]) / s["scale"],
                         (states[0] - states - s["diffmean"]) / s["diffstd"])).clip(-6., 6.).astype(np.float32)
    raw = states[:, 19:23]
    lamps = np.column_stack((raw[:, 0] < 0, raw[:, 0] > 0, raw[:, 2] / 3., raw[:, 3] / 5., np.full(4, float(self.rhd)))).astype(np.float32)
    self.source_frame, self.source_timestamp_ns, grid, summary, (idx, mask, delta) = self.views[0]
    visual = (grid - s["grid_mean"]) / s["grid_std"]
    older, available = self.history.context()
    cells = runtime.cells_from_slots([self.frames[int(j)] for j in idx], delta)
    # side view: the tokens of each slot's frame (None where that frame has none) and the slot poses, for weights with a side view
    self.side_inputs = ([self.slot_tokens(self.tick_frame.get(int(j), -1)) for j in idx], np.asarray(delta, np.float64))
    # occupancy mass columns: from the shared normalisation back to the mass, then V4's normalisation
    mean, std = self.mass_shared
    mass = cells[..., 24:28] * std + mean
    cells[..., 24:28] = ((mass - s["mass_mean"]) / s["mass_std"].clip(min=1.e-6)).clip(-6., 6.)
    base = (x[:, runtime.MOTION], np.ones(4, bool), lamps, self.project(summary), visual, older, available)
    return tuple(np.ascontiguousarray(v[None]) for v in base) + (cells, mask[None])
