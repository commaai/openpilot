"""The V4 head's forecast during the Big wait (Context.begin / finish) against the whole step after Big, and skipped frames:
a skipped frame is never read as a new source frame, and every other input stays as if the frame had held the last one."""
import numpy as np
import pytest

from ..context.runtime import SOURCE_LAG
from ..context.v4 import V4Context
from ..heads.v4 import HIDDEN_COLUMNS, V4Head
from ..runner import ParallaxRunner
from ..vision.taps import WIDTH

N = 1000
SKIPS = (200, 333, 334, 700)   # frames modeld missed: both contexts bridge them


def frames(seed=0, n=N):
  rng = np.random.default_rng(seed)
  out = []
  for i in range(n):
    v = 8. + 3. * np.sin(i / 40.)
    out.append({'frame_id': 1000 + i, 'timestamp_ns': 10**9 + 50_000_000 * i, 'speed': v, 'curvature': .01 * np.sin(i / 25.),
                'left': int(150 < i < 190), 'right': 0, 'lanes': rng.normal(size=4) * .3 + [1.7, -1.7, .9, .9],
                'path': rng.normal(size=(2, 5)) * .01, 'visual': rng.normal(size=(32, 512)).astype(np.float32),
                'early': rng.normal(size=(128, 24)).astype(np.float32), 'off_summary': rng.normal(size=512).astype(np.float32)})
  return out


def head_inputs(head, ctx, inputs):
  side_tokens, delta = ctx.side_inputs
  return head.predict(*inputs, side_tokens=side_tokens, delta=delta)


def test_begin_finish_equals_step():
  head = V4Head()
  a, b = V4Context(max_bridge=2), V4Context(max_bridge=2)
  compared = 0
  for i, f in enumerate(frames()):
    if i in SKIPS:
      continue
    want = a.step(**f)
    got = b.begin(f['frame_id'], f['timestamp_ns'], f['speed'], f['curvature'], f['left'], f['right'])
    assert (want is None) == (got is None)
    if want is not None:
      # every input equal except the lane and path columns of the motion tokens, which V4 does not read (heads/v4.py HIDDEN_COLUMNS)
      np.testing.assert_array_equal(np.delete(want[0], HIDDEN_COLUMNS, axis=-1), np.delete(got[0], HIDDEN_COLUMNS, axis=-1))
      for x, y in zip(want[1:], got[1:], strict=True):
        np.testing.assert_array_equal(x, y)
      np.testing.assert_array_equal(head_inputs(head, a, want), head_inputs(head, b, got))
      assert a.source_frame == b.source_frame
      compared += 1
    b.finish(f['lanes'], f['path'], f['visual'], f['early'], f['off_summary'])
  assert compared > N - 40 - len(SKIPS)


def test_finish_later_equals_finish():
  """modeld keeps the Big row for the next frame's begin(): every forecast is the same bit for bit, also over skipped frames, frames without
  a Big row and a restart; a row kept before a restart is dropped, a bad one restarts the context."""
  rng = np.random.default_rng(5)
  now, later = (ParallaxRunner(V4Context(max_bridge=2), V4Head()) for _ in range(2))
  compared = 0
  for i, f in enumerate(frames(5, 700)):
    if i in SKIPS:
      continue
    if i == 400:
      now.reset()
      later.reset()
      assert later.kept_row is None
    begin = f['frame_id'], f['timestamp_ns'], f['speed'], f['curvature'], f['left'], f['right']
    want, got = now.begin(*begin), later.begin(*begin)
    assert (want is None) == (got is None)
    if want is not None:
      for x, y in ((want.as_action(), got.as_action()), (want.ui_plan(), got.ui_plan()), (want.blinker, got.blinker)):
        np.testing.assert_array_equal(np.array([x.desiredAcceleration, x.desiredCurvature]) if hasattr(x, 'desiredCurvature') else x,
                                      np.array([y.desiredAcceleration, y.desiredCurvature]) if hasattr(y, 'desiredCurvature') else y)
      compared += 1
    if i % 90 == 7 and i > 8:
      now.finish_missing()
      later.finish_missing()
    else:
      row = rng.normal(size=WIDTH).astype(np.float32)
      now.finish(row)
      later.finish_later(row)
  assert compared > 500
  row[-1] = np.nan
  later.finish_later(row)
  with pytest.raises(ValueError):
    later.begin(f['frame_id'] + 1, f['timestamp_ns'] + 50_000_000, f['speed'], f['curvature'], 0, 0)
  assert later.kept_row is None and later.context.last_frame_id is None


def test_skipped_frame_is_not_a_source():
  """Frame 290 dropped (bridged) against a context where frame 290 repeats frame 289's taps: the source frame never is the
  skipped one (the real frame before it, SOURCE_LAG + 1 frames old, is read instead), and every other input is equal."""
  head = V4Head()
  fs = frames(1)
  drop = 290
  held = [dict(f) for f in fs]
  for key in ('visual', 'early', 'off_summary', 'lanes', 'path'):
    held[drop][key] = held[drop - 1][key]
  held[drop].update(speed=fs[drop - 1]['speed'], curvature=fs[drop - 1]['curvature'], left=fs[drop - 1]['left'], right=fs[drop - 1]['right'])
  a, b = V4Context(max_bridge=2), V4Context(max_bridge=2)
  for i, (f, g) in enumerate(zip(fs, held, strict=True)):
    want = a.step(**g)
    if i == drop:
      continue
    got = b.step(**f)
    if want is None:
      assert got is None
      continue
    if i == drop + SOURCE_LAG:
      assert b.source_frame == fs[drop - 1]['frame_id'] and a.source_frame == fs[drop]['frame_id']
      # the real frame before the gap: its own grid, not a copy presented as a new frame
      np.testing.assert_array_equal(got[4], want[4])
      continue
    assert b.source_frame == a.source_frame
    for x, y in zip(want, got, strict=True):
      np.testing.assert_array_equal(x, y)
    np.testing.assert_array_equal(head_inputs(head, a, want), head_inputs(head, b, got))


def test_two_skipped_frames_are_not_a_source():
  """Two frames dropped in a row (the whole bridge): the source frame is the real frame before the gap until a real frame is the
  source again, never a skipped frame's ID, and past grids are read for that real frame."""
  fs = frames(2)
  drop = (290, 291)
  c = V4Context(max_bridge=2)
  for i, f in enumerate(fs):
    if i in drop:
      continue
    out = c.step(**f)
    if out is None:
      continue
    want = fs[i - SOURCE_LAG]['frame_id'] if i - SOURCE_LAG not in drop else fs[drop[0] - 1]['frame_id']
    assert c.source_frame == want, (i, c.source_frame, want)
    if i == drop[-1] + SOURCE_LAG:
      assert c.source_frame == fs[drop[0] - 1]['frame_id']


def test_missing_big_row_is_a_skipped_frame():
  """begin() then finish_missing(): the frame holds the last Big outputs and is never read as a source frame."""
  head = V4Head()
  fs = frames(2)
  drop = 300
  b = V4Context(max_bridge=2)
  sources = []
  for i, f in enumerate(fs):
    got = b.begin(f['frame_id'], f['timestamp_ns'], f['speed'], f['curvature'], f['left'], f['right'])
    if got is not None:
      sources.append(b.source_frame)
      assert np.isfinite(head_inputs(head, b, got)).all()
      if i == drop + SOURCE_LAG:
        assert b.source_frame == fs[drop - 1]['frame_id']
    if i == drop:
      b.finish_missing()
    else:
      b.finish(f['lanes'], f['path'], f['visual'], f['early'], f['off_summary'])
  assert fs[drop]['frame_id'] not in sources


def test_token_store_prune_keeps_what_a_full_scan_keeps():
  """add_side_tokens drops old tokens from the front of the store; the kept set equals the full scan's (min of tick_frame)."""
  from ..context.runtime import SIDE_KEEP
  ctx = V4Context(max_bridge=2)
  rng = np.random.default_rng(3)
  for i, f in enumerate(frames(4, 900)):
    if i % 97 != 5:   # some frames without tokens, as when an encode is skipped
      ctx.add_side_tokens(f['frame_id'] - 3, rng.normal(size=(50, 32)).astype(np.float32))
    ctx.step(**f)
    oldest = min(ctx.tick_frame.values())
    assert all(k >= oldest - SIDE_KEEP for k in ctx.side_tokens)
    assert sorted(ctx.side_tokens) == list(ctx.side_tokens)
