"""Import the safe, declarative subset of PlotJuggler XML layouts as JotPluggler JSON.

PlotJuggler's XML format can embed Lua scripts. This importer never evaluates those
scripts; it translates a small allow-listed subset of arithmetic and control flow
into JotPluggler's per-sample custom-series format and skips unsupported formulas
with an explicit warning.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

MAX_XML_BYTES = 8 * 1024 * 1024
MAX_JSON_SIDECAR_BYTES = 16 * 1024 * 1024
MAX_XML_ELEMENTS = 20_000
DEFAULT_COLOR = "#a0aab4"

_NUMPY_FUNCTIONS = {
  "abs": "abs",
  "acos": "arccos",
  "asin": "arcsin",
  "atan2": "arctan2",
  "ceil": "ceil",
  "cos": "cos",
  "exp": "exp",
  "floor": "floor",
  "log": "log",
  "log10": "log10",
  "max": "maximum",
  "min": "minimum",
  "pow": "power",
  "sin": "sin",
  "sqrt": "sqrt",
  "tan": "tan",
}
_SAFE_NUMPY_ATTRIBUTES = set(_NUMPY_FUNCTIONS.values()) | {"arctan", "pi", "e"}
_NUMPY_BINARY_FUNCTIONS = {"arctan2", "maximum", "minimum", "power"}
_LUA_TRUTHY_FUNCTION = "__jotpluggler_lua_truthy"


class LayoutImportError(ValueError):
  """Raised when an XML file is not a supported PlotJuggler layout."""


def _tag(element: ET.Element) -> str:
  return element.tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
  return [child for child in list(element) if _tag(child) == name]


def _first_child(element: ET.Element, name: str) -> ET.Element | None:
  return next((child for child in list(element) if _tag(child) == name), None)


def _finite_float(value: str | None) -> float | None:
  if value is None:
    return None
  try:
    result = float(value)
  except (TypeError, ValueError):
    return None
  return result if math.isfinite(result) else None


def _strip_lua_comment(line: str) -> str:
  quote = ""
  escaped = False
  for index, char in enumerate(line):
    if escaped:
      escaped = False
    elif char == "\\" and quote:
      escaped = True
    elif quote:
      if char == quote:
        quote = ""
    elif char in ("'", '"'):
      quote = char
    elif line.startswith("--", index):
      return line[:index]
  return line


def _continues_lua_expression(line: str) -> bool:
  return bool(re.search(r"(?:[+*/%^=<>!,.-]|\b(?:and|or|not))\s*$", line))


def _logical_lua_lines(source: str) -> list[str]:
  statements: list[str] = []
  pending = ""
  bracket_depth = 0
  for raw_line in source.splitlines():
    line = _strip_lua_comment(raw_line).strip()
    if not line:
      continue

    # Semicolons are statement separators in Lua. They are not used in the
    # bundled layouts, but accepting them makes simple user layouts portable.
    parts = line.split(";")
    for part in parts:
      part = part.strip()
      if not part:
        continue
      pending = f"{pending} {part}".strip()
      bracket_depth += sum(part.count(opening) - part.count(closing) for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")))
      if bracket_depth < 0:
        raise LayoutImportError("Unbalanced brackets in a PlotJuggler custom equation")
      if bracket_depth == 0 and not _continues_lua_expression(pending):
        statements.append(pending)
        pending = ""

  if pending:
    if bracket_depth != 0:
      raise LayoutImportError("Unbalanced brackets in a PlotJuggler custom equation")
    statements.append(pending)
  return statements


class _AtanCallTransformer(ast.NodeTransformer):
  def visit_Call(self, node: ast.Call) -> ast.AST:
    self.generic_visit(node)
    if isinstance(node.func, ast.Name) and node.func.id == "_jotpluggler_atan":
      if len(node.args) == 1 and not node.keywords:
        node.func = ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr="arctan", ctx=ast.Load())
      elif len(node.args) == 2 and not node.keywords:
        node.func = ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr="arctan2", ctx=ast.Load())
      else:
        raise LayoutImportError("Only one- or two-argument math.atan calls can be imported")
    return node


def _lua_truthy_call(value: ast.expr) -> ast.Call:
  return ast.Call(func=ast.Name(id=_LUA_TRUTHY_FUNCTION, ctx=ast.Load()), args=[value], keywords=[])


class _LuaTruthinessTransformer(ast.NodeTransformer):
  def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
    values = [self.visit(value) for value in node.values]
    result = values[-1]
    for value in reversed(values[:-1]):
      test = _lua_truthy_call(value)
      if isinstance(node.op, ast.And):
        result = ast.IfExp(test=test, body=result, orelse=value)
      else:
        result = ast.IfExp(test=test, body=value, orelse=result)
    return ast.copy_location(result, node)

  def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.expr:
    self.generic_visit(node)
    if isinstance(node.op, ast.Not):
      node.operand = _lua_truthy_call(node.operand)
    return node


def _translate_lua_expression(expression: str, *, allow_lua_truthiness: bool) -> str:
  translated = expression.strip()
  translated = translated.replace("~=", "!=")
  translated = translated.replace("^", "**")
  translated = re.sub(r"\btrue\b", "True", translated, flags=re.IGNORECASE)
  translated = re.sub(r"\bfalse\b", "False", translated, flags=re.IGNORECASE)
  translated = re.sub(r"\bnil\b", "None", translated)

  def replace_math(match: re.Match[str]) -> str:
    name = match.group(1)
    if name == "pi" or name == "e":
      return "np." + name
    if name == "atan":
      return "_jotpluggler_atan"
    replacement = _NUMPY_FUNCTIONS.get(name)
    if replacement is None:
      raise LayoutImportError(f"Unsupported Lua math function: math.{name}")
    return "np." + replacement

  translated = re.sub(r"\bmath\.([A-Za-z_][A-Za-z0-9_]*)", replace_math, translated)
  translated = re.sub(r"(?<![.\w])abs\s*\(", "np.abs(", translated)
  try:
    expression_ast = ast.parse(translated, mode="eval")
  except SyntaxError as err:
    raise LayoutImportError(f"Unsupported PlotJuggler expression: {expression}") from err
  expression_ast = _AtanCallTransformer().visit(expression_ast)
  if allow_lua_truthiness:
    expression_ast = _LuaTruthinessTransformer().visit(expression_ast)
  elif any(isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)) for node in ast.walk(expression_ast)):
    raise LayoutImportError("Logical operators are not supported in PlotJuggler global values")
  ast.fix_missing_locations(expression_ast)
  return ast.unparse(expression_ast.body)


def _translate_lua_block(source: str, *, allow_conditionals: bool) -> str:
  result: list[str] = []
  blocks: list[bool] = []  # True once an if block has seen its else branch.
  indent = 0
  for statement in _logical_lua_lines(source):
    statement = re.sub(r"^local\s+", "", statement)
    if statement.startswith("if ") and statement.endswith(" then"):
      if not allow_conditionals:
        raise LayoutImportError("Control flow is not supported in PlotJuggler global values")
      condition = statement[3:-5].strip()
      if not condition:
        raise LayoutImportError("Empty condition in PlotJuggler custom equation")
      condition_code = _translate_lua_expression(condition, allow_lua_truthiness=allow_conditionals)
      result.append("  " * indent + "if " + _LUA_TRUTHY_FUNCTION + "(" + condition_code + "):")
      blocks.append(False)
      indent += 1
      continue

    if statement.startswith("elseif ") and statement.endswith(" then"):
      if not allow_conditionals or not blocks or blocks[-1]:
        raise LayoutImportError("Invalid elseif in PlotJuggler custom equation")
      indent -= 1
      condition = statement[7:-5].strip()
      condition_code = _translate_lua_expression(condition, allow_lua_truthiness=allow_conditionals)
      result.append("  " * indent + "elif " + _LUA_TRUTHY_FUNCTION + "(" + condition_code + "):")
      indent += 1
      continue

    if statement == "else":
      if not allow_conditionals or not blocks or blocks[-1]:
        raise LayoutImportError("Invalid else in PlotJuggler custom equation")
      blocks[-1] = True
      indent -= 1
      result.append("  " * indent + "else:")
      indent += 1
      continue

    if statement == "end":
      if not allow_conditionals or not blocks:
        raise LayoutImportError("Unexpected end in PlotJuggler custom equation")
      blocks.pop()
      indent -= 1
      continue

    if statement.startswith("return "):
      body = "return " + _translate_lua_expression(statement[7:], allow_lua_truthiness=allow_conditionals)
    elif statement.startswith("return"):
      body = "return"
    else:
      assignment = re.match(r"^(.*?)\s*(?<![<>=!~])=(?!=)\s*(.+)$", statement)
      if assignment is not None:
        target, expression = assignment.groups()
        body = target.strip() + " = " + _translate_lua_expression(expression, allow_lua_truthiness=allow_conditionals)
      else:
        body = _translate_lua_expression(statement, allow_lua_truthiness=allow_conditionals)
    result.append("  " * indent + body)

  if blocks:
    raise LayoutImportError("Unclosed if block in PlotJuggler custom equation")
  return "\n".join(result)


def _assigned_names(source: str) -> set[str]:
  names: set[str] = set()
  try:
    tree = ast.parse(source)
  except SyntaxError as err:
    raise LayoutImportError("Invalid translated PlotJuggler equation") from err
  for node in ast.walk(tree):
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
      names.add(node.id)
  return names


class _SafeEquationValidator(ast.NodeVisitor):
  _STATEMENTS = (ast.Assign, ast.If, ast.Return, ast.Expr)
  _EXPRESSIONS = (
    ast.Name,
    ast.Constant,
    ast.Tuple,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Attribute,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
  )

  def __init__(self, allowed_names: set[str]):
    self.allowed_names = allowed_names

  def generic_visit(self, node: ast.AST) -> None:
    if not isinstance(node, self._STATEMENTS + self._EXPRESSIONS):
      raise LayoutImportError(f"Unsupported syntax in PlotJuggler custom equation: {type(node).__name__}")
    super().generic_visit(node)

  def visit_Name(self, node: ast.Name) -> None:
    if node.id not in self.allowed_names:
      raise LayoutImportError(f"Unknown name in PlotJuggler custom equation: {node.id}")

  def visit_Attribute(self, node: ast.Attribute) -> None:
    if not isinstance(node.value, ast.Name) or node.value.id != "np" or node.attr not in _SAFE_NUMPY_ATTRIBUTES:
      raise LayoutImportError("Only allow-listed NumPy functions are supported in PlotJuggler custom equations")
    self.generic_visit(node)

  def visit_Call(self, node: ast.Call) -> None:
    if isinstance(node.func, ast.Name) and node.func.id == _LUA_TRUTHY_FUNCTION:
      if len(node.args) != 1 or node.keywords:
        raise LayoutImportError("Invalid translated Lua truth test")
      self.visit(node.args[0])
      return
    if not isinstance(node.func, ast.Attribute) or not isinstance(node.func.value, ast.Name) or node.func.value.id != "np":
      raise LayoutImportError("Only allow-listed NumPy functions are supported in PlotJuggler custom equations")
    if node.func.attr not in _NUMPY_FUNCTIONS.values() and node.func.attr not in {"arctan", "arctan2"}:
      raise LayoutImportError("Only allow-listed NumPy functions are supported in PlotJuggler custom equations")
    if node.keywords:
      raise LayoutImportError("Keyword arguments are not supported in PlotJuggler custom equations")
    valid_arg_counts = {1, 2} if node.func.attr == "arctan" else {2} if node.func.attr in _NUMPY_BINARY_FUNCTIONS else {1}
    if len(node.args) not in valid_arg_counts:
      expected = "one or two" if node.func.attr == "arctan" else str(next(iter(valid_arg_counts)))
      raise LayoutImportError(f"NumPy function {node.func.attr} requires {expected} positional argument(s)")
    self.generic_visit(node)

  def visit_Assign(self, node: ast.Assign) -> None:
    for target in node.targets:
      self._visit_target(target)
    self.visit(node.value)

  def _visit_target(self, target: ast.AST) -> None:
    if isinstance(target, ast.Name):
      if target.id not in self.allowed_names or target.id == "np" or target.id.startswith("__jotpluggler_"):
        raise LayoutImportError(f"Invalid assignment target in PlotJuggler equation: {target.id}")
      return
    if isinstance(target, ast.Tuple):
      for element in target.elts:
        self._visit_target(element)
      return
    raise LayoutImportError("Only simple variable assignments are supported in PlotJuggler equations")


def _validate_lua_block(source: str, allowed_names: set[str]) -> None:
  if not source.strip():
    return
  try:
    tree = ast.parse(source)
  except SyntaxError as err:
    raise LayoutImportError("Invalid translated PlotJuggler equation") from err
  validator = _SafeEquationValidator(allowed_names)
  for statement in tree.body:
    validator.visit(statement)


def _parse_custom_equation(snippet: ET.Element) -> dict[str, Any]:
  name = snippet.get("name", "<unnamed>")
  linked_node = _first_child(snippet, "linked_source")
  linked_source = (linked_node.text or "").strip() if linked_node is not None else ""
  if not linked_source:
    raise LayoutImportError(f"Custom equation {name!r} has no linked source")

  sources: dict[int, str] = {}
  additional_node = _first_child(snippet, "additional_sources")
  if additional_node is not None:
    for source_node in list(additional_node):
      source_tag = _tag(source_node)
      match = re.fullmatch(r"v([1-9][0-9]*)", source_tag)
      source_path = (source_node.text or "").strip()
      if match is None or not source_path:
        raise LayoutImportError(f"Invalid additional source in custom equation {name!r}")
      source_index = int(match.group(1))
      if source_index in sources:
        raise LayoutImportError(f"Duplicate v{source_index} source in custom equation {name!r}")
      sources[source_index] = source_path

  expected_indices = list(range(1, len(sources) + 1))
  if sorted(sources) != expected_indices:
    raise LayoutImportError(f"Additional source names in custom equation {name!r} must be contiguous (v1, v2, ...)")
  additional_sources = [sources[index] for index in expected_indices]

  global_node = _first_child(snippet, "global")
  function_node = _first_child(snippet, "function")
  globals_code = _translate_lua_block((global_node.text or "") if global_node is not None else "", allow_conditionals=False)
  function_body = _translate_lua_block((function_node.text or "") if function_node is not None else "", allow_conditionals=True)
  global_names = _assigned_names(globals_code)
  input_names = {"time", "value", "np"} | {f"v{index}" for index in expected_indices}
  reserved_names = input_names | {"range", "len", "bool", "isinstance", "__builtins__", _LUA_TRUTHY_FUNCTION}
  if global_names & reserved_names:
    raise LayoutImportError("Custom equation globals cannot shadow JotPluggler inputs or Python runtime names")
  function_names = global_names | input_names | _assigned_names(function_body)
  _validate_lua_block(globals_code, global_names | {"np"})
  _validate_lua_block(function_body, function_names)
  if not any(isinstance(node, ast.Return) for node in ast.walk(ast.parse(function_body))):
    raise LayoutImportError(f"Custom equation {name!r} does not return a value")

  parameters = ["time", "value", *(f"v{index}" for index in expected_indices)]
  function_lines = [
    f"def {_LUA_TRUTHY_FUNCTION}(value):",
    "    return value is not None and (not isinstance(value, (bool, np.bool_)) or bool(value))",
    "",
    f"def __jotpluggler_eval_sample({', '.join(parameters)}):",
  ]
  if global_names:
    function_lines.append("    global " + ", ".join(sorted(global_names)))
  function_lines.extend("    " + line if line else "" for line in function_body.splitlines())
  call_args = [f"{parameter}[__jotpluggler_i]" for parameter in parameters]
  function_lines.extend(
    [
      "",
      "__jotpluggler_result = np.empty_like(value, dtype=np.float64)",
      "for __jotpluggler_i in range(len(value)):",
      "    __jotpluggler_result[__jotpluggler_i] = __jotpluggler_eval_sample(" + ", ".join(call_args) + ")",
      "return __jotpluggler_result",
    ]
  )
  return {
    "linked_source": linked_source,
    "additional_sources": additional_sources,
    "globals_code": globals_code,
    "function_code": "\n".join(function_lines),
  }


def _custom_equations(root: ET.Element, warnings: list[str]) -> dict[str, dict[str, Any]]:
  container = next((element for element in root.iter() if _tag(element) == "customMathEquations"), None)
  if container is None:
    return {}

  equations: dict[str, dict[str, Any]] = {}
  for snippet in list(container):
    if _tag(snippet) not in {"snippet", "equation"}:
      continue
    name = snippet.get("name", "").strip()
    if not name:
      warnings.append("Ignored a PlotJuggler custom equation without a name")
      continue
    if name in equations:
      warnings.append(f"Ignored duplicate PlotJuggler custom equation {name!r}")
      continue
    try:
      equations[name] = _parse_custom_equation(snippet)
    except LayoutImportError as err:
      warnings.append(f"Skipped custom equation {name!r}: {err}")
  return equations


def _parse_curve(curve: ET.Element, equations: dict[str, dict[str, Any]], warnings: list[str], pane_name: str) -> dict[str, Any] | None:
  name = curve.get("name", "").strip()
  if not name:
    warnings.append(f"Skipped an unnamed curve in plot {pane_name!r}")
    return None
  converted: dict[str, Any] = {
    "name": name,
    "color": curve.get("color", DEFAULT_COLOR).lower(),
  }
  if not re.fullmatch(r"#[0-9a-f]{6}", converted["color"]):
    converted["color"] = DEFAULT_COLOR
    warnings.append(f"Used the default color for curve {name!r} (invalid PlotJuggler color)")

  transform = _first_child(curve, "transform")
  if transform is not None:
    transform_name = transform.get("name", "")
    options = _first_child(transform, "options")
    if transform_name == "Derivative":
      converted["transform"] = "derivative"
      selection = options.get("radioChecked") if options is not None else None
      dt = _finite_float(options.get("lineEdit")) if options is not None and selection != "radioActual" else None
      if dt is not None and dt > 0.0:
        converted["derivative_dt"] = dt
    elif transform_name == "Scale/Offset":
      converted["transform"] = "scale"
      scale = _finite_float(options.get("value_scale")) if options is not None else None
      offset = _finite_float(options.get("value_offset")) if options is not None else None
      converted["scale"] = 1.0 if scale is None else scale
      converted["offset"] = 0.0 if offset is None else offset
      time_offset = _finite_float(options.get("time_offset")) if options is not None else None
      if time_offset not in (None, 0.0):
        warnings.append(f"Ignored the time offset on curve {name!r}; JotPluggler supports value scale/offset only")
    else:
      warnings.append(f"Ignored unsupported transform {transform_name!r} on curve {name!r}")

  equation = equations.get(name)
  if equation is not None:
    converted["custom_python"] = equation
  elif not name.startswith("/"):
    warnings.append(f"Skipped custom curve {name!r} in plot {pane_name!r}: no supported equation was found")
    return None
  return converted


def _parse_pane(area: ET.Element, equations: dict[str, dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
  title = area.get("name", "...") or "..."
  pane: dict[str, Any] = {"title": title}
  plot = next((element for element in area.iter() if _tag(element) == "plot"), None)
  if plot is None:
    warnings.append(f"Imported empty plot area {title!r}: no plot element was found")
    pane["curves"] = []
    return pane

  mode = plot.get("mode", "TimeSeries")
  if mode != "TimeSeries":
    warnings.append(f"Plot {title!r} uses unsupported mode {mode!r}; imported as a time-series plot")
  if plot.get("flip_x", "false").lower() == "true" or plot.get("flip_y", "false").lower() == "true":
    warnings.append(f"Plot {title!r} uses flipped axes, which JotPluggler does not support")

  range_node = _first_child(plot, "range")
  if range_node is not None:
    values = {key: _finite_float(range_node.get(key)) for key in ("left", "right", "bottom", "top")}
    if all(value is not None for value in values.values()):
      pane["range"] = values
    else:
      warnings.append(f"Ignored the incomplete or invalid axis range in plot {title!r}")

  limit_node = _first_child(plot, "limitY")
  if limit_node is not None:
    limits = {key: _finite_float(limit_node.get(key)) for key in ("min", "max")}
    limits = {key: value for key, value in limits.items() if value is not None}
    if limits:
      pane["y_limits"] = limits

  curves: list[dict[str, Any]] = []
  for curve in _children(plot, "curve"):
    converted = _parse_curve(curve, equations, warnings, title)
    if converted is not None:
      curves.append(converted)
  pane["curves"] = curves
  return pane


def _parse_sizes(value: str | None, child_count: int, warnings: list[str]) -> list[float]:
  if child_count <= 0:
    return []
  sizes = [_finite_float(part.strip()) for part in (value or "").split(";") if part.strip()]
  if len(sizes) != child_count or any(size is None or size < 0.0 for size in sizes):
    if value:
      warnings.append("Replaced invalid PlotJuggler splitter sizes with equal proportions")
    return [1.0 / child_count] * child_count
  total = sum(size for size in sizes if size is not None)
  if total <= 0.0:
    return [1.0 / child_count] * child_count
  return [size / total for size in sizes if size is not None]


def _parse_dock_node(node: ET.Element, equations: dict[str, dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
  node_name = _tag(node)
  if node_name == "DockArea":
    return _parse_pane(node, equations, warnings)
  if node_name != "DockSplitter":
    raise LayoutImportError(f"Unsupported PlotJuggler dock element: {node_name}")

  children = [child for child in list(node) if _tag(child) in {"DockArea", "DockSplitter"}]
  if not children:
    raise LayoutImportError("PlotJuggler splitter has no dock areas")
  orientation = node.get("orientation", "-")
  if orientation not in {"-", "|"}:
    warnings.append(f"Unknown splitter orientation {orientation!r}; imported as vertical")
  split = "vertical" if orientation != "|" else "horizontal"
  return {
    "split": split,
    "sizes": _parse_sizes(node.get("sizes"), len(children), warnings),
    "children": [_parse_dock_node(child, equations, warnings) for child in children],
  }


def _tab_root(tab: ET.Element, equations: dict[str, dict[str, Any]], warnings: list[str]) -> dict[str, Any]:
  containers = _children(tab, "Container")
  roots: list[dict[str, Any]] = []
  for container in containers:
    dock_children = [child for child in list(container) if _tag(child) in {"DockArea", "DockSplitter"}]
    roots.extend(_parse_dock_node(child, equations, warnings) for child in dock_children)
  if not roots:
    dock_children = [child for child in list(tab) if _tag(child) in {"DockArea", "DockSplitter"}]
    roots.extend(_parse_dock_node(child, equations, warnings) for child in dock_children)
  if not roots:
    raise LayoutImportError(f"PlotJuggler tab {tab.get('tab_name', '')!r} has no plots")
  if len(roots) == 1:
    return roots[0]
  warnings.append("Combined multiple top-level PlotJuggler containers in a vertical split")
  return {"split": "vertical", "sizes": [1.0 / len(roots)] * len(roots), "children": roots}


def _read_limited(path: Path, maximum: int, description: str) -> bytes:
  with path.open("rb") as source:
    data = source.read(maximum + 1)
  if len(data) > maximum:
    raise LayoutImportError(f"{description} exceeds the {maximum}-byte limit")
  return data


def _check_xml_size_and_structure(data: bytes) -> ET.Element:
  if len(data) > MAX_XML_BYTES:
    raise LayoutImportError(f"PlotJuggler XML exceeds the {MAX_XML_BYTES}-byte import limit")
  try:
    xml_text = data.decode("utf-8-sig")
  except UnicodeDecodeError as err:
    raise LayoutImportError("Only UTF-8 PlotJuggler XML layouts are supported") from err
  declaration = re.match(r"\s*<\?xml\b(.*?)\?>", xml_text, flags=re.IGNORECASE | re.DOTALL)
  encoding = re.search(r"\bencoding\s*=\s*(['\"])(.*?)\1", declaration.group(1), flags=re.IGNORECASE) if declaration else None
  if encoding is not None and encoding.group(2).lower().replace("_", "-") not in {"utf-8", "utf8"}:
    raise LayoutImportError("Only UTF-8 PlotJuggler XML layouts are supported")
  if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", xml_text, flags=re.IGNORECASE):
    raise LayoutImportError("DTD and entity declarations are not supported in PlotJuggler layouts")
  try:
    root = ET.fromstring(xml_text)
  except ET.ParseError as err:
    raise LayoutImportError(f"Invalid PlotJuggler XML: {err}") from err
  elements = 0
  stack: list[tuple[ET.Element, int]] = [(root, 1)]
  while stack:
    element, depth = stack.pop()
    elements += 1
    if elements > MAX_XML_ELEMENTS:
      raise LayoutImportError(f"PlotJuggler XML has more than {MAX_XML_ELEMENTS} elements")
    if depth > 128:
      raise LayoutImportError("PlotJuggler XML nesting exceeds 128 levels")
    stack.extend((child, depth + 1) for child in list(element))
  return root


def convert_layout(xml_text: str | bytes) -> dict[str, Any]:
  """Convert PlotJuggler XML into the JSON document consumed by JotPluggler."""
  data = xml_text.encode("utf-8") if isinstance(xml_text, str) else xml_text
  root = _check_xml_size_and_structure(data)
  tabbed_widget = next((element for element in root.iter() if _tag(element) == "tabbed_widget"), None)
  if tabbed_widget is None:
    raise LayoutImportError("PlotJuggler XML has no tabbed_widget")
  tabs = _children(tabbed_widget, "Tab")
  if not tabs:
    raise LayoutImportError("PlotJuggler layout has no tabs")

  warnings: list[str] = []
  equations = _custom_equations(root, warnings)
  converted_tabs = []
  for index, tab in enumerate(tabs):
    name = tab.get("tab_name", "").strip() or f"tab{index + 1}"
    converted_tabs.append({"name": name, "root": _tab_root(tab, equations, warnings)})

  current_tab = _first_child(tabbed_widget, "currentTabIndex")
  try:
    current_tab_index = int(current_tab.get("index", "0")) if current_tab is not None else 0
  except ValueError:
    current_tab_index = 0
    warnings.append("Ignored an invalid current tab index")
  current_tab_index = min(max(current_tab_index, 0), len(converted_tabs) - 1)
  return {
    "current_tab_index": current_tab_index,
    "tabs": converted_tabs,
    "_import_warnings": warnings,
  }


def _custom_series_specs(layout: Any) -> list[tuple[Any, dict[str, Any]]]:
  specs = []
  if not isinstance(layout, dict) or not isinstance(layout.get("tabs"), list):
    return specs

  stack = [tab.get("root") for tab in layout["tabs"] if isinstance(tab, dict)]
  while stack:
    node = stack.pop()
    if not isinstance(node, dict):
      continue
    if "split" in node:
      children = node.get("children")
      if isinstance(children, list):
        stack.extend(children)
      continue
    curves = node.get("curves")
    if not isinstance(curves, list):
      continue
    for curve in curves:
      if not isinstance(curve, dict):
        continue
      spec = curve.get("custom_python")
      if isinstance(spec, dict):
        specs.append((curve.get("name", ""), spec))
  return specs


def verify_sidecar(xml_path: Path, sidecar_path: Path) -> bool:
  """Check that sidecar custom Python is limited to formulas from the XML import."""
  try:
    imported = convert_layout(_read_limited(xml_path, MAX_XML_BYTES, "PlotJuggler XML"))
    with sidecar_path.open("rb") as source:
      sidecar_data = source.read(MAX_JSON_SIDECAR_BYTES + 1)
    if len(sidecar_data) > MAX_JSON_SIDECAR_BYTES:
      return False
    sidecar = json.loads(sidecar_data.decode("utf-8"))
  except (OSError, UnicodeError, json.JSONDecodeError, LayoutImportError, RecursionError):
    return False
  if not isinstance(sidecar, dict):
    return False
  expected = _custom_series_specs(imported)
  return all(spec in expected for spec in _custom_series_specs(sidecar))


def main(argv: list[str] | None = None) -> int:
  if argv is None:
    argv = sys.argv[1:]
  if len(argv) == 3 and argv[0] == "--verify-sidecar":
    if verify_sidecar(Path(argv[1]), Path(argv[2])):
      return 0
    print("Sidecar custom series do not match the validated PlotJuggler XML import", file=sys.stderr)
    return 1
  if len(argv) != 1:
    print(f"Usage: {Path(sys.argv[0]).name} <plotjuggler-layout.xml>", file=sys.stderr)
    return 2
  try:
    layout = convert_layout(_read_limited(Path(argv[0]), MAX_XML_BYTES, "PlotJuggler XML"))
  except (OSError, LayoutImportError) as err:
    print(err, file=sys.stderr)
    return 2
  json.dump(layout, sys.stdout, ensure_ascii=False, separators=(",", ":"))
  sys.stdout.write("\n")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
