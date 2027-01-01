import unittest

from openpilot.selfdrive.ui.tests.diff.diff import find_diff_ranges, format_ranges


class TestDiffRanges(unittest.TestCase):
  def test_identical(self):
    self.assertEqual(find_diff_ranges([], (100, 100)), [])

  def test_ranges(self):
    self.assertEqual(find_diff_ranges([3, 4, 5, 9, 20, 21], (30, 30)), [(3, 5), (9, 9), (20, 21)])

  def test_different_lengths(self):
    # extra frames of the longer video are different, and merge with a diff right before them
    self.assertEqual(find_diff_ranges([2, 9], (10, 13)), [(2, 2), (9, 12)])
    self.assertEqual(find_diff_ranges([], (12, 10)), [(10, 11)])

  def test_format(self):
    self.assertEqual(format_ranges([(120, 179), (300, 300)], 60), ["frames 120-179 (2.00s-2.98s)", "frame 300 (5.00s)"])
    lines = format_ranges([(i * 2, i * 2) for i in range(15)], 60)
    self.assertEqual(len(lines), 11)
    self.assertEqual(lines[-1], "and 5 more")


if __name__ == "__main__":
  unittest.main()
