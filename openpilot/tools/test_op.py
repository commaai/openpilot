import subprocess
import unittest
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory

OP = Path(__file__).resolve().parents[2] / "tools" / "op.sh"


def run_op(cwd, *args):
  return subprocess.run(
    ["/bin/bash", str(OP), *args], cwd=cwd,
    env={"PATH": f"{cwd}:/usr/bin:/bin", "SHELL": "/bin/bash"},
    capture_output=True, text=True, check=False, timeout=10,
  )


class TestOp(unittest.TestCase):
  def test_combined_global_options_do_not_execute_in_dry_run(self):
    with TemporaryDirectory(prefix="op CLI ") as cwd:
      # An accidental invocation should fail, not build the docs.
      python = Path(cwd) / "python"
      python.write_text("#!/bin/sh\nexit 73\n")
      python.chmod(0o755)

      for directory, no_verify in (("--dir", "--no-verify"), ("-d", "-n")):
        for options in permutations((("--dry",), (directory, cwd), (no_verify,))):
          with self.subTest(options=options):
            args = [arg for option in options for arg in option]
            result = run_op(cwd, *args, "docs", "--build")
            self.assertEqual(result.returncode, 0, result.stderr)
            assert "python docs/serve.py --build" in result.stdout, result.stdout

  def test_missing_dir_argument(self):
    with TemporaryDirectory() as cwd:
      python = Path(cwd) / "python"
      python.write_text("#!/bin/sh\nexit 73\n")
      python.chmod(0o755)

      missing_values = (("--dir",), ("--dry", "-d"))
      following_flags = ("-d", "--dir", "--dry", "-n", "--no-verify")
      for args in (*missing_values, *(("--no-verify", "--dir", flag, "docs", "--build") for flag in following_flags)):
        with self.subTest(args=args):
          result = run_op(cwd, *args)
          self.assertEqual(result.returncode, 1, result.stdout)
          assert "requires a directory" in result.stderr, result.stderr

  def test_no_command_after_global_options(self):
    with TemporaryDirectory() as cwd:
      result = run_op(cwd, "--dry", "-n")
      self.assertEqual(result.returncode, 0, result.stderr)
      assert "Usage:" in result.stdout, result.stdout

  def test_hyphenated_dir_argument(self):
    with TemporaryDirectory() as cwd:
      directory = Path(cwd) / "-sandbox"
      directory.mkdir()
      for value in (str(directory), "./-sandbox"):
        with self.subTest(value=value):
          result = run_op(cwd, "--dry", "--no-verify", "--dir", value, "docs", "--build")
          self.assertEqual(result.returncode, 0, result.stderr)
          assert "python docs/serve.py --build" in result.stdout, result.stdout
