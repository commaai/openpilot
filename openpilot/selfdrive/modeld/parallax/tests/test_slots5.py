"""The history slots and the summary memory must pick the frames the training rows hold (5 Hz frames, by frame ID)."""
import numpy as np

from openpilot.selfdrive.modeld.parallax.context import runtime
from openpilot.selfdrive.modeld.parallax.context.bank import PoseBank
from openpilot.selfdrive.modeld.parallax.context.runtime import MEMORY_PHASE, SLOT_REUSE, SLOT_STRIDE, Context, History


def test_bank_slots_on_the_5hz_frames():
  bank = PoseBank(max_age=runtime.TTL, stride=SLOT_STRIDE, reuse=SLOT_REUSE)
  rng = np.random.default_rng(5)
  for i in range(2400):
    speed = 25. if i < 1200 else 3.
    index, valid, delta = bank.step(i, i / runtime.RATE, speed, rng.normal(0., .02), decision_t=(i + 3) / runtime.RATE)
    if i > 1300:
      # every valid slot is a multiple of 4 frames back from the source, and the times slots are 0.6 / 1.0 / 1.6 / 3.0 s
      assert valid.all()
      assert np.all((i - index[1:]) % SLOT_STRIDE == 0)
      np.testing.assert_allclose(delta[1:5, 3], [.6, 1., 1.6, 3.], atol=1e-6)


def test_slot_reuse_at_speed():
  # at 25 m/s the 15 m slot and the 0.6 s slot are the same 5 Hz frame: with reuse both are valid
  bank = PoseBank(max_age=runtime.TTL, stride=4, reuse=True)
  for i in range(200):
    index, valid, _ = bank.step(i, i / runtime.RATE, 25., 0., decision_t=(i + 3) / runtime.RATE)
  assert valid.all() and index[5] == index[1]


def test_memory_on_frame_id_phase_after_restart(monkeypatch):
  monkeypatch.setattr(runtime, 'project', lambda summary: np.full(64, float(np.asarray(summary).reshape(-1)[0]), np.float32))
  for start in (1000, 1001, 1003):
    history = History()
    for f in range(start, start + 600):
      history.update(10., np.full(512, float(f)), f)
    stored = [int(row[3][0]) for row in history.rows]
    assert stored and all(f % 4 == MEMORY_PHASE for f in stored)


def test_context_restart_keeps_the_phase(monkeypatch):
  monkeypatch.setattr(runtime, 'project', lambda summary: np.full(64, float(np.asarray(summary).reshape(-1)[0]), np.float32))
  ctx = Context(max_bridge=2)
  lanes, path = np.zeros(4), np.zeros(10)
  grid, early = np.zeros(32 * 512, np.float32), np.zeros(128 * 24, np.float32)
  frames = list(range(100, 400)) + list(range(457, 800))   # a gap longer than the bridge restarts the context
  for f in frames:
    ctx.step(f, f * 50_000_000, 10., 0., False, False, lanes, path, grid, early, np.full(512, float(f), np.float32))
  assert all(int(row[3][0]) % 4 == MEMORY_PHASE for row in ctx.history.rows)
