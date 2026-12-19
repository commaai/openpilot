import json
import math
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from typing import Any

from openpilot.tools.jotpluggler.plotjuggler_xml import LayoutImportError, convert_layout


JOTP_DIR = Path(__file__).parent
PLOTJUGGLER_LAYOUTS = JOTP_DIR / "testdata" / "plotjuggler"
JOTP_LAYOUTS = JOTP_DIR / "testdata" / "jotpluggler_reference"


class _NumpyStub:
  float64 = float
  bool_ = bool
  pi = math.pi
  e = math.e
  abs = staticmethod(abs)
  sin = staticmethod(math.sin)
  cos = staticmethod(math.cos)
  sqrt = staticmethod(math.sqrt)
  arctan2 = staticmethod(math.atan2)

  @staticmethod
  def empty_like(values, dtype):
    return [dtype(0) for _ in values]


def _run_imported_custom_series(spec: dict, **vectors: list[float]):
  env: dict[str, Any] = {"np": _NumpyStub, **vectors}
  if spec["globals_code"]:
    exec(spec["globals_code"], env, env)
  wrapper = "def __jotpluggler_eval__():\n" + textwrap.indent(spec["function_code"], "  ")
  exec(wrapper, env, env)
  return env["__jotpluggler_eval__"]()


def _panes(node):
  if "split" not in node:
    return [node]
  return [pane for child in node["children"] for pane in _panes(child)]


def _assert_layout_node_equal(test: unittest.TestCase, imported: dict, expected: dict):
  if "split" in expected:
    test.assertEqual(imported["split"], expected["split"])
    test.assertEqual(len(imported["children"]), len(expected["children"]))
    for actual_size, expected_size in zip(imported["sizes"], expected["sizes"], strict=True):
      test.assertAlmostEqual(actual_size, expected_size, places=6)
    for actual_child, expected_child in zip(imported["children"], expected["children"], strict=True):
      _assert_layout_node_equal(test, actual_child, expected_child)
    return

  test.assertEqual(imported["title"], expected["title"])
  test.assertEqual(imported.get("range"), expected.get("range"))
  test.assertEqual(imported.get("y_limits"), expected.get("y_limits"))
  test.assertEqual(len(imported["curves"]), len(expected["curves"]))
  for actual_curve, expected_curve in zip(imported["curves"], expected["curves"], strict=True):
    for key in ("name", "color", "transform", "scale", "offset", "derivative_dt"):
      test.assertEqual(actual_curve.get(key), expected_curve.get(key))
    if "custom_python" in expected_curve:
      test.assertTrue("custom_python" in actual_curve)
      actual_spec = actual_curve["custom_python"]
      expected_spec = expected_curve["custom_python"]
      test.assertEqual(actual_spec["linked_source"], expected_spec["linked_source"])
      test.assertEqual(actual_spec["additional_sources"], expected_spec["additional_sources"])
      # Whitespace and comments differ between the Lua source and its hand-written
      # Python preset, but the generated code must at least be syntactically valid.
      compile(actual_spec["globals_code"], "<imported globals>", "exec")
      wrapped_function = "def __jotpluggler_eval__():\n" + textwrap.indent(actual_spec["function_code"], "  ")
      compile(wrapped_function, "<imported custom series>", "exec")


class TestPlotJugglerXmlImport(unittest.TestCase):
  def test_all_bundled_layouts_keep_their_plots(self):
    xml_layouts = sorted(PLOTJUGGLER_LAYOUTS.glob("*.xml"))
    self.assertEqual(len(xml_layouts), 14)

    for xml_path in xml_layouts:
      with self.subTest(layout=xml_path.name):
        imported = convert_layout(xml_path.read_bytes())
        expected_path = JOTP_LAYOUTS / f"{xml_path.stem}.json"
        expected = json.loads(expected_path.read_text(encoding="utf-8"))

        self.assertEqual(imported["_import_warnings"], [])
        self.assertEqual(imported["current_tab_index"], expected["current_tab_index"])
        self.assertEqual([tab["name"] for tab in imported["tabs"]], [tab["name"] for tab in expected["tabs"]])
        for imported_tab, expected_tab in zip(imported["tabs"], expected["tabs"], strict=True):
          _assert_layout_node_equal(self, imported_tab["root"], expected_tab["root"])

        imported_curves = [curve for tab in imported["tabs"] for pane in _panes(tab["root"]) for curve in pane["curves"]]
        expected_curves = [curve for tab in expected["tabs"] for pane in _panes(tab["root"]) for curve in pane["curves"]]
        self.assertEqual(len(imported_curves), len(expected_curves))
        actual_custom = [curve["custom_python"] for curve in imported_curves if "custom_python" in curve]
        expected_custom = [curve["custom_python"] for curve in expected_curves if "custom_python" in curve]
        self.assertEqual(len(actual_custom), len(expected_custom))
        self.assertEqual([spec["linked_source"] for spec in actual_custom], [spec["linked_source"] for spec in expected_custom])
        self.assertEqual([spec["additional_sources"] for spec in actual_custom], [spec["additional_sources"] for spec in expected_custom])
        for spec in actual_custom:
          compile(spec["globals_code"], "<imported globals>", "exec")

  def test_sidecar_verification_rejects_modified_custom_python(self):
    xml = """<root><tabbed_widget><Tab><Container><DockArea name="plot">
      <plot><curve name="derived" color="#112233"/></plot>
    </DockArea></Container></Tab></tabbed_widget><customMathEquations>
      <snippet name="derived"><linked_source>/carState/vEgo</linked_source>
        <function>return math.abs(value)</function>
      </snippet>
    </customMathEquations></root>"""
    with tempfile.TemporaryDirectory() as temp_dir:
      xml_path = Path(temp_dir) / "custom.xml"
      sidecar_path = Path(temp_dir) / "custom.json"
      xml_path.write_text(xml, encoding="utf-8")
      sidecar = convert_layout(xml)
      sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
      command = [sys.executable, str(JOTP_DIR / "plotjuggler_xml.py"), "--verify-sidecar", str(xml_path), str(sidecar_path)]
      result = subprocess.run(command, capture_output=True, text=True, check=False)
      self.assertEqual(result.returncode, 0, result.stderr)

      sidecar["tabs"][0]["root"]["curves"][0]["custom_python"]["function_code"] = "__import__('os').system('touch /tmp/nope')"
      sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
      result = subprocess.run(command, capture_output=True, text=True, check=False)
      self.assertEqual(result.returncode, 1)
      self.assertTrue("do not match" in result.stderr)

  def test_cli_emits_jotpluggler_json(self):
    xml_path = PLOTJUGGLER_LAYOUTS / "tuning.xml"
    result = subprocess.run([sys.executable, str(JOTP_DIR / "plotjuggler_xml.py"), str(xml_path)], capture_output=True, text=True, check=True)
    layout = json.loads(result.stdout)
    self.assertEqual([tab["name"] for tab in layout["tabs"]], ["Lateral", "Longitudinal", "Lateral Debug"])
    self.assertEqual(layout["_import_warnings"], [])

  def test_rejects_dtd_and_malformed_layouts(self):
    with self.assertRaisesRegex(LayoutImportError, "DTD and entity"):
      convert_layout(b"<!DOCTYPE root [<!ENTITY x SYSTEM 'file:///etc/passwd'>]><root/>")
    with self.assertRaisesRegex(LayoutImportError, "UTF-8"):
      convert_layout(b"<?xml version='1.0' encoding='latin-1'?><root/>")
    with self.assertRaisesRegex(LayoutImportError, "no tabbed_widget"):
      convert_layout("<root><not_a_layout/></root>")
    with self.assertRaisesRegex(LayoutImportError, "Invalid PlotJuggler XML"):
      convert_layout("<root><tabbed_widget>")
    with self.assertRaisesRegex(LayoutImportError, "exceeds"):
      convert_layout(b" " * (8 * 1024 * 1024 + 1))

  def test_unsupported_script_is_skipped_without_execution(self):
    xml = """<root>
      <tabbed_widget><Tab tab_name="Unsafe"><Container><DockArea name="plot">
        <plot mode="TimeSeries"><curve name="unsafe-series" color="#112233"/></plot>
      </DockArea></Container></Tab></tabbed_widget>
      <customMathEquations><snippet name="unsafe-series">
        <linked_source>/carState/vEgo</linked_source><function>os.execute('touch /tmp/should-not-exist')\nreturn value</function>
      </snippet></customMathEquations>
    </root>"""
    layout = convert_layout(xml)
    pane = layout["tabs"][0]["root"]
    self.assertEqual(pane["curves"], [])
    self.assertTrue(any("Skipped custom equation 'unsafe-series'" in warning for warning in layout["_import_warnings"]))
    self.assertTrue(any("no supported equation was found" in warning for warning in layout["_import_warnings"]))

  def test_imports_safe_custom_math_with_sources_and_transform(self):
    xml = """<root>
      <tabbed_widget><Tab tab_name="Custom"><Container><DockArea name="derived">
        <plot mode="TimeSeries">
          <curve name="engaged speed" color="#abcdef">
            <transform name="Scale/Offset"><options value_scale="2" value_offset="1" time_offset="0"/></transform>
          </curve>
        </plot>
      </DockArea></Container></Tab></tabbed_widget>
      <customMathEquations><snippet name="engaged speed">
        <global>threshold = 1</global>
        <function>if value &gt; threshold then\n  return math.abs(value) + v1\nelse\n  return 0\nend</function>
        <linked_source>/carState/vEgo</linked_source>
        <additional_sources><v1>/controlsState/vEgo</v1></additional_sources>
      </snippet></customMathEquations>
    </root>"""
    curve = convert_layout(xml)["tabs"][0]["root"]["curves"][0]
    self.assertEqual(curve["transform"], "scale")
    self.assertEqual(curve["scale"], 2.0)
    self.assertEqual(curve["offset"], 1.0)
    spec = curve["custom_python"]
    self.assertEqual(spec["linked_source"], "/carState/vEgo")
    self.assertEqual(spec["additional_sources"], ["/controlsState/vEgo"])
    compile(spec["globals_code"], "<globals>", "exec")
    wrapped_function = "def __jotpluggler_eval__():\n" + textwrap.indent(spec["function_code"], "  ")
    compile(wrapped_function, "<custom series>", "exec")
    self.assertTrue("np.abs(value)" in spec["function_code"])
    self.assertEqual(_run_imported_custom_series(spec, time=[0.0, 1.0], value=[0.5, 2.0], v1=[10.0, 3.0]), [0.0, 5.0])

  def test_imported_haversine_equation_runs_as_per_sample_series(self):
    layout = convert_layout((PLOTJUGGLER_LAYOUTS / "gps_vs_llk.xml").read_bytes())
    curve = next(curve for pane in _panes(layout["tabs"][0]["root"]) for curve in pane["curves"] if curve["name"] == "haversine distance [m]")
    spec = curve["custom_python"]
    lat1, lon1 = 32.7157, -117.1611
    lat2, lon2 = 32.7158, -117.1610
    actual = _run_imported_custom_series(spec, time=[0.0], value=[lat1], v1=[lon1], v2=[lat2], v3=[lon2])[0]
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    haversine = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    expected = 2 * 6378.137 * math.atan2(math.sqrt(haversine), math.sqrt(1 - haversine)) * 1000
    self.assertAlmostEqual(actual, expected, places=6)

  def test_invalid_math_arity_is_skipped(self):
    xml = """<root><tabbed_widget><Tab><Container><DockArea name="plot">
      <plot><curve name="bad" color="#112233"/></plot>
    </DockArea></Container></Tab></tabbed_widget><customMathEquations>
      <snippet name="bad"><linked_source>/carState/vEgo</linked_source>
        <function>return math.sin(value, v1)</function>
        <additional_sources><v1>/controlsState/vEgo</v1></additional_sources>
      </snippet>
    </customMathEquations></root>"""
    layout = convert_layout(xml)
    self.assertEqual(layout["tabs"][0]["root"]["curves"], [])
    self.assertTrue(any("requires 1 positional argument" in warning for warning in layout["_import_warnings"]))

  def test_preserves_lua_truthiness_for_zero(self):
    xml = """<root><tabbed_widget><Tab><Container><DockArea name="plot">
      <plot><curve name="truthy" color="#112233"/></plot>
    </DockArea></Container></Tab></tabbed_widget><customMathEquations>
      <snippet name="truthy"><linked_source>/carState/vEgo</linked_source>
        <function>return value and 1 or 0</function>
      </snippet>
    </customMathEquations></root>"""
    curve = convert_layout(xml)["tabs"][0]["root"]["curves"][0]
    result = _run_imported_custom_series(curve["custom_python"], time=[0.0, 1.0], value=[0.0, 2.0])
    self.assertEqual(result, [1.0, 1.0])

  def test_unsupported_transform_is_reported_but_curve_is_kept(self):
    layout = convert_layout("""<root><tabbed_widget><Tab><Container><DockArea name="plot">
      <plot><curve name="/carState/vEgo" color="#112233"><transform name="Unknown"/></curve></plot>
    </DockArea></Container></Tab></tabbed_widget></root>""")
    curve = layout["tabs"][0]["root"]["curves"][0]
    self.assertEqual(curve["name"], "/carState/vEgo")
    self.assertTrue(any("Ignored unsupported transform" in warning for warning in layout["_import_warnings"]))
