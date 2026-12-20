"""Encode openpilot `navInstruction` (Mapbox Directions v5) into Valhalla Odin model vectors."""
from __future__ import annotations

import math
import numpy as np

VALHALLA_COMMAND_COUNT = 46
NAV_VECTOR_LEN = VALHALLA_COMMAND_COUNT + 1  # 46-dim Odin one-hot + scaled distance

_TURN_MODIFIERS = {
  'slight right': 9,
  'right': 10,
  'sharp right': 11,
  'uturn': 13,
  'sharp left': 14,
  'left': 15,
  'slight left': 16,
  'straight': 8,
}

_RAMP_MODIFIERS = {
  'right': 18,
  'slight right': 18,
  'sharp right': 18,
  'left': 19,
  'slight left': 19,
  'sharp left': 19,
  'straight': 17,
}

_EXIT_MODIFIERS = {
  'right': 20,
  'slight right': 20,
  'sharp right': 20,
  'left': 21,
  'slight left': 21,
  'sharp left': 21,
  'straight': 17,
}

_FORK_MODIFIERS = {
  'right': 23,
  'slight right': 23,
  'sharp right': 23,
  'left': 24,
  'slight left': 24,
  'sharp left': 24,
  'straight': 22,
}

_MERGE_MODIFIERS = {
  'right': 37,
  'slight right': 37,
  'left': 38,
  'slight left': 38,
}

_ARRIVE_MODIFIERS = {
  'right': 5,
  'left': 6,
}


def mapbox_to_odin(maneuver_type: str, maneuver_modifier: str) -> int:
  """Map Mapbox Directions v5 (type, modifier) strings to Valhalla Odin Maneuver::Type (0..45)."""
  mtype = (maneuver_type or '').strip().lower()
  mmod = (maneuver_modifier or '').strip().lower()
  if mtype in ('turn', 'end of road', 'new name', 'continue'):
    if mtype == 'continue' and not mmod:
      return 8
    return _TURN_MODIFIERS.get(mmod, 7 if mtype == 'new name' else 8)
  if mtype == 'on ramp':
    return _RAMP_MODIFIERS.get(mmod, 17)
  if mtype in ('off ramp', 'exit rotary', 'exit roundabout'):
    if mtype in ('exit rotary', 'exit roundabout'):
      return 27
    return _EXIT_MODIFIERS.get(mmod, 20)
  if mtype == 'fork':
    return _FORK_MODIFIERS.get(mmod, 22)
  if mtype == 'merge':
    return _MERGE_MODIFIERS.get(mmod, 25)
  if mtype in ('roundabout', 'rotary', 'roundabout turn'):
    return 26
  if mtype == 'arrive':
    return _ARRIVE_MODIFIERS.get(mmod, 4)
  return 0


def encode_nav_instruction(
  maneuver_type: str,
  maneuver_modifier: str,
  distance_m: float,
  *,
  valid: bool = True,
  distance_mode: str = 'linear',
  include_destination: bool = False,
  out: np.ndarray | None = None,
) -> np.ndarray:
  """Encode one maneuver into shape (1, 47) float32; invalid/unmapped returns all zeros."""
  vec = np.zeros((1, NAV_VECTOR_LEN), dtype=np.float32) if out is None else out
  vec.fill(0.0)
  if not valid or not math.isfinite(distance_m):
    return vec
  odin = mapbox_to_odin(maneuver_type, maneuver_modifier)
  min_odin = 4 if include_destination else 7
  if odin < min_odin or odin >= VALHALLA_COMMAND_COUNT:
    return vec
  d = max(float(distance_m), 0.0)
  vec[0, odin] = 1.0
  vec[0, -1] = math.log1p(d / 100.0) if distance_mode == 'log1p' else d / 100.0
  return vec
