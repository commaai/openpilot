import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.tools.jotpluggler.math_eval import _evaluate_user_code
from openpilot.tools.lib.logreader import save_log

JOTPLUGGLER_DIR = Path(__file__).parent
LAYOUTS_DIR = JOTPLUGGLER_DIR / "layouts"
ROUTE = "00000000--1111111111"


def _find_curve(layout_name: str, curve_name: str) -> dict:
  data = json.loads((LAYOUTS_DIR / f"{layout_name}.json").read_text())

  def walk(node: dict) -> dict | None:
    for curve in node.get("curves", []):
      if curve.get("name") == curve_name:
        return curve
    for child in node.get("children", []):
      found = walk(child)
      if found is not None:
        return found
    return None

  for tab in data["tabs"]:
    found = walk(tab["root"])
    if found is not None:
      return found
  raise AssertionError(f"{curve_name} not found in {layout_name}")


def _write_synthetic_segment(data_dir: Path, include_device_motion: bool = True, gps_fixes: bool = True) -> None:
  base_ns = 1_000_000_000_000
  msgs = []
  init = messaging.new_message("initData")
  init.logMonoTime = base_ns
  msgs.append(init)

  cp = messaging.new_message("carParams")
  cp.logMonoTime = base_ns
  cp.carParams.carFingerprint = "MOCK"
  cp.carParams.steerRatio = 15.5
  cp.carParams.tireStiffnessFactor = 0.85
  cp.carParams.steerActuatorDelay = 0.15
  torque = cp.carParams.lateralTuning.init("torque")
  torque.latAccelFactor = 2.4
  torque.friction = 0.12
  msgs.append(cp)

  for i in range(40):
    t_ns = base_ns + i * 50_000_000
    v_ego = 0.0 if i < 5 else 10.0 + 0.1 * i
    enabled = i >= 10
    for kind in ("carState", "carControl", "carOutput", "controlsState", "modelV2", "selfdriveState",
                 "longitudinalPlan", "accelerometer", "gyroscope",
                 *(("deviceMotion",) if include_device_motion else ()),
                 "extrinsicsCalibration", "cameraOdometry", "gpsLocationExternal", "liveLocationKalmanDEPRECATED"):
      msg = messaging.new_message(kind)
      msg.logMonoTime = t_ns
      msg.valid = True
      if kind == "carState":
        msg.carState.vEgo, msg.carState.aEgo, msg.carState.cruiseState.speed = v_ego, 0.5, 20.0
      elif kind == "carControl":
        msg.carControl.enabled = msg.carControl.longActive = enabled
        msg.carControl.actuators.accel = 0.45
        msg.carControl.angularVelocity = [0.0, 0.0, 0.02]
        msg.carControl.orientationNED = [0.01, 0.0, 0.0]
      elif kind == "carOutput":
        msg.carOutput.actuatorsOutput.accel = 0.4
      elif kind == "controlsState":
        msg.controlsState.curvature, msg.controlsState.desiredCurvature = 0.001, 0.0012
        msg.controlsState.lateralControlState.init("pidState")
      elif kind == "accelerometer":
        msg.accelerometer.init("acceleration").v = [0.1, 0.0, 9.81]
      elif kind == "gyroscope":
        msg.gyroscope.init("gyroUncalibrated").v = [0.0, 0.0, 0.02]
      elif kind == "modelV2":
        msg.modelV2.action.desiredCurvature = 0.0012
      elif kind == "longitudinalPlan":
        msg.longitudinalPlan.speeds = [v_ego + 0.1 * k for k in range(CONTROL_N)]
        msg.longitudinalPlan.accels = [0.4 + 0.01 * k for k in range(CONTROL_N)]
      elif kind == "gpsLocationExternal":
        msg.gpsLocationExternal.hasFix = gps_fixes and i > 0
        msg.gpsLocationExternal.latitude = 0.0 if (not gps_fixes or i == 0) else 32.7157 + i * 1e-5
        msg.gpsLocationExternal.longitude = 0.0 if (not gps_fixes or i == 0) else -117.1611
      elif kind == "liveLocationKalmanDEPRECATED":
        msg.liveLocationKalmanDEPRECATED.positionGeodetic.value = [32.7157 + i * 1e-5, -117.1611, 10.0]
        msg.liveLocationKalmanDEPRECATED.positionGeodetic.std = [0.05, 0.05, 0.1]
        msg.liveLocationKalmanDEPRECATED.positionGeodetic.valid = gps_fixes and i > 0
      msgs.append(msg)

  seg_dir = data_dir / f"{ROUTE}--0"
  seg_dir.mkdir(parents=True)
  save_log(str(seg_dir / "rlog.zst"), [m.as_reader() for m in msgs], compress=True)


class TestJotpluggler(OpenpilotTestCase):
  def test_help(self):
    result = subprocess.run(["./jotpluggler", "-h"], cwd=JOTPLUGGLER_DIR, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stderr

  def test_layout_math_edge_cases(self):
    haversine = _find_curve("gps_vs_llk", "haversine distance [m]")["custom_python"]
    env = {
      "np": np, "time": np.array([0.0, 1.0, 2.0]),
      "value": np.array([0.0, 0.0, 0.0]), "v1": np.array([179.9, 179.9, 179.9]),
      "v2": np.array([0.0, 0.0, 0.0]), "v3": np.array([-179.9, -179.9, -179.9]),
      "v4": np.array([0.0, 1.0, 0.0]), "v5": np.array([0.0, 0.0, 1.0]), "v6": np.array([1.0, 1.0, 1.0]),
    }
    exec(haversine["globals_code"], env, env)
    out_d = _evaluate_user_code(haversine["function_code"], env)
    assert np.isnan(out_d[0]) and np.allclose(out_d[1:], 22263.9, atol=5.0), out_d

    # Zero valid fixes and NaN/negative flags return NaN without failing.
    env_none = {**env, "v4": np.zeros(3), "v5": np.array([np.nan, -2.0, 0.0])}
    out_none = _evaluate_user_code(haversine["function_code"], env_none)
    assert np.all(np.isnan(out_none)), out_none

    yaw = _find_curve("tuning", "engaged curvature yaw")["custom_python"]
    yenv = {"np": np, "time": np.array([1.0, 2.0]), "value": np.array([0.2, 0.2]),
            "v1": np.array([0.0, 0.0]), "v2": np.array([1.0, 1.0]), "v3": np.array([0.0, 2.0])}
    exec(yaw["globals_code"], yenv, yenv)
    out_y = _evaluate_user_code(yaw["function_code"], yenv)
    assert np.isnan(out_y[0]) and np.isclose(out_y[1], 0.1), out_y

  def test_synthetic_route_layouts(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      _write_synthetic_segment(tmp_dir)
      for layout, expected in (
        ("longitudinal", "4 plots, 11 curves, "),
        ("locationd_debug", "6 plots, 16 curves, "),
        ("gps_vs_llk", "1/1 custom, 0 missing, 0 errors"),
        ("tuning", "8/8 custom, 0 missing, 0 errors"),
      ):
        res = subprocess.run(["./jotpluggler", "--check-layout", "--layout", layout, "--data-dir", str(tmp_dir), f"{ROUTE}/0"],
                             cwd=JOTPLUGGLER_DIR, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0 and expected in res.stdout and "0 missing, 0 errors" in res.stdout, (layout, res.stdout, res.stderr)

      # Also exercise cabana --plots --check-layout directly on a route.
      cabana = JOTPLUGGLER_DIR.parent / "cabana" / "cabana"
      res = subprocess.run([str(cabana), "--plots", "--check-layout", "--layout", "tuning", "--data-dir", str(tmp_dir), f"{ROUTE}/0"],
                           cwd=JOTPLUGGLER_DIR, capture_output=True, text=True, timeout=30)
      assert res.returncode == 0 and "8/8 custom, 0 missing, 0 errors" in res.stdout, res.stdout + res.stderr

      cp_layout = tmp_dir / "car_params.json"
      cp_paths = ["/carParams/steerRatio", "/carParams/tireStiffnessFactor", "/carParams/steerActuatorDelay",
                  "/carParams/lateralTuning/torque/latAccelFactor", "/carParams/lateralTuning/torque/friction"]
      cp_curves = [{"name": p, "color": "#1f77b4"} for p in cp_paths] + [{
        "name": "sum", "color": "#ff7f0e",
        "custom_python": {"linked_source": cp_paths[0], "additional_sources": cp_paths[1:],
                          "function_code": "return value + v1 + v2 + v3 + v4"},
      }]
      cp_layout.write_text(json.dumps({"current_tab_index": 0, "tabs": [{"name": "t", "root": {"title": "cp", "curves": cp_curves}}]}))
      res = subprocess.run(["./jotpluggler", "--check-layout", "--layout", str(cp_layout), "--data-dir", str(tmp_dir), f"{ROUTE}/0"],
                           cwd=JOTPLUGGLER_DIR, capture_output=True, text=True, timeout=30)
      assert res.returncode == 0 and "1/1 custom, 0 missing, 0 errors" in res.stdout, res.stdout + res.stderr

    # Legacy segment without deviceMotion exercises migration.py --keep-llk; 0 GPS fixes still succeed without error.
    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      _write_synthetic_segment(tmp_dir, include_device_motion=False, gps_fixes=False)
      for layout in ("gps_vs_llk", "locationd_debug"):
        res = subprocess.run(["./jotpluggler", "--check-layout", "--layout", layout, "--data-dir", str(tmp_dir), f"{ROUTE}/0"],
                             cwd=JOTPLUGGLER_DIR, capture_output=True, text=True, timeout=30)
        assert res.returncode == 0 and "0 missing, 0 errors" in res.stdout, (layout, res.stdout, res.stderr)
