import json
import os
import subprocess
import tempfile
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase

CABANA_DIR = Path(__file__).parent.parent
REPO_ROOT = CABANA_DIR.parents[2]
CABANA_BIN = CABANA_DIR / "cabana"
LAYOUTS_DIR = CABANA_DIR.parent / "jotpluggler" / "layouts"
MINIMAL_LAYOUT = {
  "current_tab_index": 0,
  "tabs": [{"name": "tab1", "root": {"title": "v", "curves": [{"name": "/carState/vEgo", "color": "#1f77b4"}]}}],
}
PYTHON_LAYOUT = {
  "current_tab_index": 0,
  "tabs": [{"name": "tab1", "root": {"title": "p", "curves": [{
    "name": "x", "color": "#1f77b4", "custom_python": {"linked_source": "/carState/vEgo", "function_code": "return value"},
  }]}}],
}


def run_cabana(*args: str, cwd: Path = CABANA_DIR) -> subprocess.CompletedProcess[str]:
  return subprocess.run([str(CABANA_BIN), *args], cwd=cwd, capture_output=True, text=True, timeout=30)


class TestCabanaUi(OpenpilotTestCase):
  def test_help_and_flag_order(self):
    res = run_cabana("-h")
    assert res.returncode == 0 and "--plots" in res.stderr, res.stderr
    for argv in (("--plots", "--help"), ("--demo", "--plots", "--help")):
      res = run_cabana(*argv)
      assert res.returncode == 0 and "--check-layout" in res.stderr, (argv, res.stderr)

  def test_all_bundled_layouts_and_legacy_xml(self):
    layouts = [p for p in sorted(LAYOUTS_DIR.glob("*.json")) if not p.name.startswith("_test_")]
    assert len(layouts) >= 17
    for path in layouts:
      res = run_cabana("--layout", path.stem, "--check-layout")
      assert res.returncode == 0, (path.name, res.stderr)
    expected = run_cabana("--plots", "--check-layout", "--layout", "tuning")
    res = run_cabana("--plots", "--check-layout", "--layout=layouts/tuning.xml")
    assert res.returncode == 0 and res.stdout == expected.stdout, (res.stdout, expected.stdout, res.stderr)

  def test_dbc_and_external_layout_guards(self):
    dbc_path = sorted((REPO_ROOT / "opendbc_repo/opendbc/dbc").glob("*.dbc"))[0]
    for spec in (dbc_path.stem, dbc_path.name, str(dbc_path)):
      res = run_cabana("--plots", "--check-layout", "--layout", "longitudinal", "--dbc", spec)
      assert res.returncode == 0, (spec, res.stderr)
    missing_dbc = run_cabana("--plots", "--check-layout", "--layout", "longitudinal", "--dbc", "no_such_dbc_xyz")
    assert missing_dbc.returncode != 0 and "DBC not found" in missing_dbc.stderr

    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      plain = tmp_dir / "plain.json"
      plain.write_text(json.dumps(MINIMAL_LAYOUT))
      local_dbc = tmp_dir / "local.dbc"
      local_dbc.write_text(dbc_path.read_text())
      res = run_cabana("--plots", "--check-layout", "--layout", "./plain.json", "--dbc", "./local.dbc", cwd=tmp_dir)
      assert res.returncode == 0, res.stderr

      # Bare layout name is not shadowed by a same-named directory in cwd.
      (tmp_dir / "tuning").mkdir()
      res = run_cabana("--plots", "--check-layout", "--layout", "tuning", cwd=tmp_dir)
      assert res.returncode == 0, res.stderr

      py_layout = tmp_dir / "with_python.json"
      py_layout.write_text(json.dumps(PYTHON_LAYOUT))
      res = run_cabana("--plots", "--check-layout", "--layout", str(py_layout))
      assert res.returncode != 0 and "cannot run Python" in res.stderr, res.stderr

      # Direct load from .jotpluggler_autosave and symlink inside layouts/ pointing outside must be rejected.
      autosave_dir = LAYOUTS_DIR / ".jotpluggler_autosave"
      created_autosave = not autosave_dir.exists()
      symlink_layout = LAYOUTS_DIR / f"_test_escape_{os.getpid()}.json"
      draft = autosave_dir / f"_test_draft_{os.getpid()}.json"
      try:
        symlink_layout.symlink_to(py_layout)
        res = run_cabana("--plots", "--check-layout", "--layout", str(symlink_layout))
        assert res.returncode != 0 and "cannot run Python" in res.stderr, res.stderr

        if created_autosave:
          autosave_dir.mkdir()
        draft.write_text(json.dumps(PYTHON_LAYOUT))
        res = run_cabana("--plots", "--check-layout", "--layout", str(draft))
        assert res.returncode != 0 and "cannot run Python" in res.stderr, res.stderr
      finally:
        symlink_layout.unlink(missing_ok=True)
        draft.unlink(missing_ok=True)
        if created_autosave:
          try:
            autosave_dir.rmdir()
          except OSError:
            pass

      # Invalid layout fails before initializing GLFW (even without --check-layout).
      res = run_cabana("--plots", "--layout", "no_such_layout_xyz")
      assert res.returncode == 1 and "Unknown layout" in res.stderr, res.stderr

      existing_xml = tmp_dir / "tuning.xml"
      existing_xml.write_text("<root/>")
      res = run_cabana("--plots", "--check-layout", "--layout", str(existing_xml))
      assert res.returncode != 0 and "Unsupported layout format" in res.stderr, res.stderr

      for missing in (tmp_dir / "missing_tuning.xml", tmp_dir / "layouts" / "tuning.xml"):
        res = run_cabana("--plots", "--check-layout", "--layout", str(missing))
        assert res.returncode != 0 and "Unknown layout" in res.stderr, (missing, res.stderr)

  def test_invalid_plot_args_and_op_juggle(self):
    bad = (
      ("--plots", "--stream", "--demo"),
      ("--plots", "--check-layout"),
      ("--plots", "--buffer-seconds"),
      ("--plots", "--buffer-seconds", "nan", "--layout", "tuning", "--check-layout"),
      ("--plots", "--time", "-1", "--layout", "tuning", "--check-layout"),
      ("--plots", "--demo", "5beb9b58bd12b691/0000010a--a51155e496"),
      ("--plots", "--layout", "tuning", "--check-layout", "--dbc", "../foo"),
    )
    for argv in bad:
      res = run_cabana(*argv)
      assert res.returncode != 0, argv

    env = {**os.environ, "DRY": "1"}
    with tempfile.TemporaryDirectory() as tmp:
      res = subprocess.run([str(REPO_ROOT / "tools/op.sh"), "--no-verify", "juggle", "--demo", "--install"],
                           cwd=tmp, env=env, capture_output=True, text=True, timeout=30)
      assert res.returncode == 0 and "scons -u openpilot/tools/cabana/cabana" in res.stdout, res.stdout + res.stderr
      res = subprocess.run([str(REPO_ROOT / "tools/op.sh"), "--no-verify", "juggle", "--layout", "./x.json"],
                           cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=30)
      assert res.returncode == 0 and "cabana --plots --layout ./x.json" in res.stdout, res.stdout + res.stderr
