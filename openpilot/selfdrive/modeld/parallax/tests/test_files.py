"""The data files the runtime loads from this package must be real files on the device: not Git LFS pointers (the car does not fetch
LFS) and, in a git checkout, not LFS-tracked (each needs its line in parallax/.gitattributes)."""
from pathlib import Path
import shutil
import subprocess
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
DATA = sorted(p for pattern in ("*.npz", "*.pkl", "*.json") for p in PACKAGE.rglob(pattern) if "tests" not in p.parts)
LFS_POINTER = b"version https://git-lfs"


class TestPackageFiles(unittest.TestCase):
  def test_not_lfs_pointers(self):
    self.assertGreater(len(DATA), 0)
    for path in DATA:
      with path.open("rb") as f:
        self.assertFalse(f.read(len(LFS_POINTER)) == LFS_POINTER, f"{path.relative_to(PACKAGE)} is a Git LFS pointer")

  def test_not_lfs_tracked(self):
    git = shutil.which("git")
    if git is None or subprocess.run([git, "rev-parse"], cwd=PACKAGE, capture_output=True).returncode != 0:
      self.skipTest("not a git checkout")
    out = subprocess.run([git, "check-attr", "filter", "--", *map(str, DATA)], cwd=PACKAGE, capture_output=True, text=True, check=True)
    tracked = [line for line in out.stdout.splitlines() if line.endswith(": lfs")]
    self.assertEqual(tracked, [], "add these files to parallax/.gitattributes with -filter -diff -merge -text")


if __name__ == "__main__":
  unittest.main()
