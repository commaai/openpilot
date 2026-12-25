"""The V4 head on the portable fixtures of test_head.py. Expected values come from the packaged V4 weights' PyTorch network (the plan and
lane-line columns of the motion tokens set to zero, as in training); they are stored with the weights in parallax_v4.json, so a new
weights file brings its own."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from ..context.runtime import SOURCE_LAG
from ..context.v4 import V4Context
from ..heads import v4
from ..heads.geometry import from_grid, make_cells
from ..heads.v4 import V4Head, HIDDEN_COLUMNS
from ..settings import package_settings
from ..vision.sidenet import SideNet, cabin_weights, side_weights
from .test_head import fixture

REFERENCE = json.loads(v4.MANIFEST.read_text())["reference"]
# the same network with seed-4242 strips at every history slot (weights with a side view; pack_ref_side.py)
SIDE_REFERENCE = json.loads(v4.MANIFEST.read_text()).get("side_reference")
# the same network with that side view and seed-4245 driver camera pictures at every history slot (weights with the driver camera)
CABIN_REFERENCE = json.loads(v4.MANIFEST.read_text()).get("cabin_reference")
# the same network with seed-5 log-mel steps, every step on, no side view (weights with audio; pack_ref_side.py)
AUDIO_REFERENCE = json.loads(v4.MANIFEST.read_text()).get("audio_reference")
# the same network with seed-9 past grids, every past frame present, no side view or audio (weights with rich memory; pack_ref_v405.py)
PAST_REFERENCE = json.loads(v4.MANIFEST.read_text()).get("past_reference")


def past_input(n, seed=9):
  return np.random.RandomState(seed).normal(0., 1., size=(n, 32, 512)).astype(np.float32), np.ones(n, bool)


def audio_input(seed=5):
  return np.random.RandomState(seed).normal(-6., 2., size=(16, 128)).astype(np.float32), np.ones(16, bool)


def strips(seed=4242):
  return np.random.RandomState(seed).randint(0, 256, size=(8, 2, 2, 80, 80)).astype(np.uint8)


def older_picture(seed=4243):
  return np.random.RandomState(seed).randint(0, 256, size=(2, 80, 80)).astype(np.uint8)


def wide_pictures(seed=4244):
  return np.random.RandomState(seed).randint(0, 256, size=(3, 80, 304)).astype(np.uint8)


def side_inputs(case):
  base, raw, early, delta = fixture(case)
  occ = np.stack([from_grid(grid) for grid in raw])
  cells = make_cells(early, occ, delta)
  return (*base[:-1], cells[0], base[-1]), delta

def inputs(case):
  base, raw, early, delta = fixture(case)
  occ = np.stack([from_grid(grid) for grid in raw])
  cells = make_cells(early, occ, delta)
  return (*base[:-1], cells[0], base[-1])


class TestV4Head(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.model = V4Head()

  def test_forecast(self):
    for case, expected in enumerate(REFERENCE):
      args = inputs(case)
      actual = self.model.predict(*args)
      self.assertEqual(actual.shape, (6,))
      self.assertEqual(actual.dtype, np.float32)
      np.testing.assert_allclose(actual, expected, atol=.0002, rtol=.0001)
      np.testing.assert_array_equal(self.model.predict(*(v[None] for v in args)), actual)

  def test_hidden_inputs(self):
    # Big's plan and lane-line columns, masked motion tokens and masked slots have exactly zero influence
    args = list(inputs(2))
    actual = self.model.predict(*args)
    x = args[0].copy()
    x[:, HIDDEN_COLUMNS] += 3.
    args[0] = x
    np.testing.assert_array_equal(self.model.predict(*args), actual)
    args = list(inputs(1))
    actual = self.model.predict(*args)
    args[0][~args[1]] += 5.
    args[2][~args[1]] -= 5.
    args[5][~args[6]] -= 5.
    args[7][~args[8]] += 5.
    np.testing.assert_array_equal(self.model.predict(*args), actual)

  def test_side_view(self):
    if self.model.side is None:
      self.skipTest("weights without a side view")
    s = strips()
    tokens = [self.model.side.tokens(s[j]) for j in range(8)]
    pictures = wide_pictures() if self.model.wide else np.stack((*s[0], older_picture()))
    answer = SideNet(side_weights(self.model.params))(pictures) if self.model.has_side_net else None
    for case, expected in enumerate(SIDE_REFERENCE):
      args, delta = side_inputs(case)
      np.testing.assert_allclose(self.model.predict(*args, side_tokens=tokens, delta=delta, side_answer=answer), expected, atol=.0002, rtol=.0001)
      # no tokens at any slot is the head without side cells (a car without the wide camera)
      plain = self.model.predict(*args)
      np.testing.assert_array_equal(self.model.predict(*args, side_tokens=[None] * 8, delta=delta), plain)
      np.testing.assert_allclose(plain, REFERENCE[case], atol=.0002, rtol=.0001)
      # a slot without tokens masks that slot's side cells only: its strips have no influence
      j = int(np.flatnonzero(args[8])[-1])   # a slot the history mask keeps
      if j == 0 and self.model.has_side_net:   # its cells come from the answer, not from tokens
        continue
      partial = list(tokens)
      partial[j] = None
      other = list(tokens)
      other[j] = self.model.side.tokens(strips(7)[j])
      self.assertFalse(np.array_equal(self.model.predict(*args, side_tokens=partial, delta=delta, side_answer=answer),
                                      self.model.predict(*args, side_tokens=other, delta=delta, side_answer=answer)))
      masked = list(other)
      masked[j] = None
      np.testing.assert_array_equal(self.model.predict(*args, side_tokens=partial, delta=delta, side_answer=answer),
                                    self.model.predict(*args, side_tokens=masked, delta=delta, side_answer=answer))

  def test_driver_camera(self):
    if not self.model.has_cabin:
      self.skipTest("weights without the driver camera")
    s, net = strips(), SideNet(cabin_weights(self.model.params))
    tokens, answer = [self.model.side.tokens(s[j]) for j in range(8)], SideNet(side_weights(self.model.params))(wide_pictures())
    pictures = np.random.RandomState(4245).randint(0, 256, size=(8, 3, 80, 384)).astype(np.uint8)
    windows = [net(x) for x in pictures]
    for case, expected in enumerate(CABIN_REFERENCE):
      args, delta = side_inputs(case)
      view = {'side_tokens': tokens, 'delta': delta, 'side_answer': answer}
      np.testing.assert_allclose(self.model.predict(*args, **view, cabin=windows), expected, atol=.0002, rtol=.0001)
      # no driver camera: the head with the side view alone
      np.testing.assert_allclose(self.model.predict(*args, **view, cabin=[None] * 8), SIDE_REFERENCE[case], atol=.0002, rtol=.0001)

  def test_audio(self):
    if not self.model.has_audio:
      self.skipTest("weights without audio")
    mel, ok = audio_input()
    for case, expected in enumerate(AUDIO_REFERENCE):
      args = inputs(case)
      np.testing.assert_allclose(self.model.predict(*args, audio=(mel, ok)), expected, atol=.0002, rtol=.0001)
      # no audio, or every step masked, is exactly the head without the microphone
      plain = self.model.predict(*args)
      np.testing.assert_array_equal(self.model.predict(*args, audio=(mel, np.zeros(16, bool))), plain)
      np.testing.assert_allclose(plain, REFERENCE[case], atol=.0002, rtol=.0001)

  def test_past(self):
    if not self.model.past:
      self.skipTest("weights without rich memory")
    grids, ok = past_input(self.model.past)
    for case, expected in enumerate(PAST_REFERENCE):
      args = inputs(case)
      np.testing.assert_allclose(self.model.predict(*args, past=(grids, ok)), expected, atol=.0002, rtol=.0001)
      # no past yet (every past frame masked) is exactly the head called without past grids, as in training
      plain = self.model.predict(*args)
      np.testing.assert_array_equal(self.model.predict(*args, past=(grids, np.zeros_like(ok))), plain)
      np.testing.assert_allclose(plain, REFERENCE[case], atol=.0002, rtol=.0001)
      # a masked past frame has no influence; a present one does
      partial = ok.copy()
      partial[3] = False
      changed = grids.copy()
      changed[3] += 2.
      np.testing.assert_array_equal(self.model.predict(*args, past=(grids, partial)), self.model.predict(*args, past=(changed, partial)))
      self.assertFalse(np.array_equal(self.model.predict(*args, past=(grids, ok)), self.model.predict(*args, past=(changed, ok))))
    # the car's path (PCA tokens and their spatial values, made once per grid by PastTable) equals the rebuilt grids training reads
    table = self.model.past_table
    raw = table.mean + np.random.RandomState(3).normal(0., 2., size=(self.model.past, 32, 512)).astype(np.float32)
    frames = [table.frame(g) for g in raw]
    tok, stok = np.stack([f[0] for f in frames]), np.stack([f[1] for f in frames])
    partial = ok.copy()
    partial[2] = False
    for case in range(len(PAST_REFERENCE)):
      args = inputs(case)
      np.testing.assert_allclose(self.model.predict(*args, past=(tok, stok, partial)),
                                 self.model.predict(*args, past=(table.grids(tok), partial)), atol=2e-4, rtol=1e-4)

  def test_plan(self):
    self.model.predict(*inputs(0))
    plan = self.model.path(10.)
    horizons = self.model.params["plan_horizons"]   # the package's own plan times (V4.0.7: 10 horizons to 10 s)
    self.assertEqual(plan.shape, (len(horizons), 6))
    self.assertTrue(np.isfinite(plan).all())
    np.testing.assert_allclose(plan[:, 0], horizons)

  def test_request_from_plan(self):
    """weights with request_path.* read the gas / brake and steering requests from their own plan; the other outputs and the plan stay"""
    weights = {k: v for k, v in v4.weights().items() if not k.startswith("request_path.")}
    n, sums = len(weights["plan_mean"]), ({3: 1.}, {4: -.5989, 9: 1.7104, 14: .3302, 19: -.0589, 24: .0131})   # the accel at .25 s; headings up to 2 s
    weight, bias = np.zeros((1, 2, n), np.float32), np.zeros((1, 2), np.float32)
    for row, columns in enumerate(sums):
      for c, x in columns.items():
        weight[0, row, c] = x * weights["plan_std"][c] / weights["scale"][row]
        bias[0, row] += x * weights["plan_mean"][c] / weights["scale"][row]
    with patch.object(v4, "weights", return_value=weights):
      plain = V4Head()
    with patch.object(v4, "weights", return_value=weights | {"request_path.weight": weight, "request_path.bias": bias}):
      model = V4Head()
    self.assertNotIn("request_path", package_settings(weights))
    self.assertEqual(package_settings(weights | {"request_path.weight": weight})["request_path"], "index")
    for case in range(3):
      request, before = model.predict(*inputs(case)), plain.predict(*inputs(case))
      plan = model.path(20.)
      np.testing.assert_allclose(request[0], plan[0, 4], atol=1e-5)
      np.testing.assert_allclose(request[1], plan[:5, 5] @ np.array(list(sums[1].values())), atol=1e-4)
      np.testing.assert_array_equal(request[2:], before[2:])
      np.testing.assert_array_equal(plan, plain.path(20.))

  def test_archive_damage(self):
    v4.weights.cache_clear()
    try:
      manifest = json.loads(v4.MANIFEST.read_text())
      with patch.object(v4, "MANIFEST", new=type("M", (), {"read_text": lambda self: json.dumps(dict(manifest, sha256="0"*64))})()):
        with self.assertRaises(ValueError):
          v4.weights()
    finally:
      v4.weights.cache_clear()


if __name__ == "__main__":
  unittest.main()


def camera_sample(frame):
  """generated taps of one camera frame: motion, blinker, Big's lanes / path, vision grid and early cells"""
  r = np.random.RandomState(frame)
  poly = np.zeros((2, 5))
  poly[0, 1], poly[1, 2] = 1., r.normal(0., 1e-3)
  return (9. + r.normal(0., .2), r.normal(0., 1e-3), bool(frame // 37 % 2), False, np.array([1.8, -1.8, .9, .9]) + r.normal(0., .05, 4),
          poly, r.normal(0., 1., 32 * 512).astype(np.float32), r.normal(0., 1., 128 * 24).astype(np.float32))


class TestDroppedFrame(unittest.TestCase):
  def test_dropped_frame_keeps_histories(self):
    """A skipped camera frame is filled with the last inputs (the car's bridge), so every history stays on the camera frame ID: when
    the skipped frame's taps equal the frame before it, every later input (motion, history cells, memory slots, side slots, lamp
    history) is exactly that of the run without the skip. A history that counts calls instead would shift by one. The one honest
    differences: the skipped frame has no Big grid of its own, so a past-grid read of that frame is masked (as training masks a frame
    without a grid), and it is never a source frame: at drop + SOURCE_LAG the skipped run reads the real frame before it (the same
    grid, as its taps are equal) where the full run reads frame drop."""
    drop, tick = 290, 50_000_000
    full, skipped = V4Context(max_bridge=2), V4Context(max_bridge=2)
    compared = masked = 0
    for frame in range(520):
      taps = camera_sample(drop - 1 if frame == drop else frame)
      expected = full.step(frame, frame * tick, *taps, None)
      if frame == drop:
        continue
      actual = skipped.step(frame, frame * tick, *taps, None)
      if frame < drop or expected is None:
        continue
      self.assertIsNotNone(actual)
      if frame == drop + SOURCE_LAG:
        self.assertEqual((skipped.source_frame, full.source_frame), (drop - 1, drop))
        np.testing.assert_array_equal(actual[4], expected[4])   # the grid: frame drop's taps equal frame drop - 1's
        continue
      for e, a in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(a, e)
      np.testing.assert_array_equal(skipped.lamp_inputs, full.lamp_inputs)
      if full.past_inputs is not None:
        reads_drop = np.array([full.source_frame - 4 * full.past_stride * (k + 1) == drop for k in range(full.past_count)])
        np.testing.assert_array_equal(skipped.past_inputs[-1], full.past_inputs[-1] & ~reads_drop)
        keep = full.past_inputs[-1] & ~reads_drop
        for e, a in zip(full.past_inputs[:-1], skipped.past_inputs[:-1], strict=True):
          np.testing.assert_array_equal(a[keep], e[keep])
        masked += int(reads_drop.any())
      np.testing.assert_array_equal(skipped.side_inputs[1], full.side_inputs[1])
      self.assertEqual(skipped.source_frame, full.source_frame)
      compared += 1
    self.assertGreater(compared, 200)
    if full.past_count:
      self.assertGreater(masked, 0)


class TestBlindSpotHistory(unittest.TestCase):
  def test_blind_spot_columns_follow_the_blinker_layout(self):
    """A head with 160 lamp-history columns reads the blinkers' 80, then the blind spots' 80 in the same layout (the same history
    lists from the index module): a blind-spot sequence gives exactly the columns the same sequence gives as blinkers, and a signal
    that never came on reads "never seen" (LAMP_NEVER)."""
    tick = 50_000_000
    lamp, spot = V4Context(max_bridge=2), V4Context(max_bridge=2)
    for ctx in (lamp, spot):
      ctx.lamp_hist, ctx.lamp_width = True, 160
    compared = 0
    for frame in range(400):
      speed, curvature, _, _, *rest = camera_sample(frame)
      on = (frame // 23 % 3 == 1, frame // 31 % 4 == 2)
      lamp.blindspot = (False, False)
      spot.blindspot = on
      a = lamp.step(frame, frame * tick, speed, curvature, *on, *rest, None)
      spot.step(frame, frame * tick, speed, curvature, False, False, *rest, None)
      if a is None:
        continue
      self.assertEqual(lamp.lamp_inputs.shape, (160,))
      np.testing.assert_array_equal(spot.lamp_inputs[80:], lamp.lamp_inputs[:80])
      np.testing.assert_array_equal(spot.lamp_inputs[:80], lamp.lamp_inputs[80:])
      np.testing.assert_array_equal(lamp.lamp_inputs[80:], v4.LAMP_NEVER)
      compared += 1
    self.assertGreater(compared, 300)


class TestMotionMask(unittest.TestCase):
  def test_masked_motion_columns_do_not_change_the_forecast(self):
    """A head trained without its own motion (ctx.motion_mask: speed now only) gives the same forecast whatever the other motion
    columns hold, and a change of the speed now still changes it."""
    head = V4Head()
    mask = np.zeros((4, 40), np.float32)
    mask[0, 0] = 1.
    head.motion_mask = mask
    args = list(inputs(0))
    base = head.predict(*args)
    other = np.array(args[0], np.float32)
    other[..., 1:] += 1.5
    other[..., 1:, 0] -= 2.
    np.testing.assert_array_equal(head.predict(other, *args[1:]), base)
    faster = np.array(args[0], np.float32)
    faster[..., 0, 0] += 1.
    self.assertFalse(np.array_equal(head.predict(faster, *args[1:]), base))
