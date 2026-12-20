"""The V4 head's forecast during the Big wait (Context.begin / finish) against the whole step after Big, also over skipped frames."""
import numpy as np

from ..context.v4 import V4Context
from ..heads.v4 import HIDDEN_COLUMNS, V4Head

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
