"""Every input's history indexes come from context/indexes.py: no other file of the package holds a literal copy of those lists."""
import re
import unittest
from pathlib import Path

import numpy as np

from ..context import indexes, runtime
from ..context.v4 import V4Context

ROOT = Path(__file__).resolve().parents[1]
# literal forms of the index lists (motion ticks, memory slots in s / m, lamp look-backs, the slot slack, the token history lengths)
COPIES = (r"\[\s*30,\s*20,\s*10,\s*0\s*\]", r"15\.?,\s*40\.?,\s*80\.?", r"3\.,\s*8\.,\s*20\.", r"4\s*\*\s*np\.arange\(\s*32", r"20\.215",
          r"maxlen=(27|31)\b", r"\b160,\s*400\b", r"8\.,\s*20\.\]")


class TestIndexes(unittest.TestCase):
  def test_no_copies(self):
    found = []
    for path in ROOT.rglob("*.py"):
      if path.name == "indexes.py" or path.parent.name == "tests":
        continue
      text = path.read_text()
      found += [f"{path.relative_to(ROOT)}: {pattern}" for pattern in COPIES if re.search(pattern, text)]
    self.assertEqual(found, [], "history indexes defined outside context/indexes.py")

  def test_context_uses_them(self):
    self.assertIs(runtime.SLOTS_S, indexes.SLOTS_S)
    self.assertIs(runtime.SLOTS_M, indexes.SLOTS_M)
    ctx = V4Context()
    self.assertEqual(ctx.tokens.maxlen, indexes.MOTION_TICKS[0] + 1)
    self.assertEqual(ctx.motion.maxlen, indexes.DH_WINDOW)
    # the source view and the whole bridge before it (a skipped source frame falls back to the newest real frame before it)
    self.assertEqual(ctx.views.maxlen, indexes.SOURCE_LAG + ctx.max_bridge + 2)
    self.assertEqual(V4Context(max_bridge=2).views.maxlen, indexes.SOURCE_LAG + 4)
    if ctx.lamp_hist:
      self.assertEqual(ctx.lamp_size, indexes.LAMP_ROWS)
    np.testing.assert_array_equal(indexes.LAMP_METRES_BACK, indexes.SLOTS_M)
