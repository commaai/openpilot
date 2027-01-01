import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from openpilot.common.basedir import BASEDIR


class TestLFS(unittest.TestCase):
  def test_large_file_filter(self):
    checker = str(Path(BASEDIR) / "scripts/lint/check_added_large_files.py")
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      subprocess.run(["git", "init", "-q"], cwd=root, check=True)
      (root / ".gitattributes").write_text("*.asset filter=lfs\n")
      (root / "regular").write_bytes(b"x")
      (root / "binary file.asset").write_bytes(b"x")
      files = ["binary file.asset"] * 4096 + ["regular"]
      result = subprocess.run([sys.executable, checker, "--maxkb=0", *files], cwd=root, capture_output=True, text=True, timeout=15)
      self.assertEqual(result.returncode, 1)
      self.assertEqual(result.stdout, "regular (1 KB) exceeds 0 KB.\n")


  def test_list_large_index(self):
    # Both directions of the cat-file exchange exceed a pipe buffer.
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      subprocess.run(["git", "init", "-q"], cwd=root, check=True)
      expected = []
      for i in range(2048):
        name, oid = f"file {i:04d}", f"{i:064x}"
        (root / name).write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize 1\n")
        expected.append(f"{oid} {name}")
      (root / "regular").write_text("not a pointer")
      (root / "large").write_bytes(b"x" * 1025)
      subprocess.run(["git", "add", "--all"], cwd=root, check=True)
      result = subprocess.run([sys.executable, str(Path(BASEDIR) / "lfs.py"), "ls-files"],
                              cwd=root, check=True, capture_output=True, text=True, timeout=15)
      self.assertEqual(result.stdout.splitlines(), expected)
