from itertools import pairwise

import numpy as np
import raylib_nb as rl
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets import Widget

SIZE = 60
MARGIN_X = 12
MARGIN_Y = 8
SMOOTH = 4  # the sign is drawn this much larger and scaled down
YELLOW = np.array([255, 204, 0])
BLACK = np.array([16, 16, 16])

# the winding road sign, in units of 1/54 of its size from its center, y down
CORNER = 5
BORDER_INSET = 2.6
BORDER = 1.7
STROKE = 4.6
BOTTOM = 18.5
STRAIGHT = 1.2  # below the first bend and above the last one
RADIUS = 4.6
TURNS = np.repeat([54.07, -134.07, 134.07, -54.07], 6) / 6  # degrees, in short steps; the line ends straight up, above its start
HEAD_WIDTH = 15
HEAD_HEIGHT = 9.5


def road_line() -> np.ndarray:
  """The middle of the arrow's line, from its bottom to its head"""
  headings = np.radians(np.cumsum(TURNS) - TURNS / 2)
  steps = RADIUS * np.radians(np.abs(TURNS))[:, None] * np.stack([np.sin(headings), -np.cos(headings)], axis=1)
  steps = np.concatenate([[(0, BOTTOM), (0, -STRAIGHT)], steps, [(0, -STRAIGHT)]])
  return np.cumsum(steps, axis=0)


def sign_pixels() -> np.ndarray:
  """The road sign for a winding road: it fits a curve to either side"""
  axis = ((np.arange(SIZE * SMOOTH) + 0.5) / (SIZE * SMOOTH) - 0.5) * 54
  x, y = np.meshgrid(axis, axis)

  # distance to the edge of the rounded diamond, negative inside
  side = 26.5 / np.sqrt(2) + CORNER * (1 - 1 / np.sqrt(2))
  qx, qy = np.abs(x + y) / np.sqrt(2) - side + CORNER, np.abs(x - y) / np.sqrt(2) - side + CORNER
  edge = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - CORNER
  black = (edge < -BORDER_INSET) & (edge > -BORDER_INSET - BORDER)

  line = road_line()
  for (x0, y0), (x1, y1) in pairwise(line):
    dx, dy = x1 - x0, y1 - y0
    along = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    black |= (np.hypot(x - x0 - along * dx, y - y0 - along * dy) < STROKE / 2) & (y < BOTTOM)
  end = line[-1, 1]
  black |= (y < end) & (np.abs(x) < (y - end + HEAD_HEIGHT) / HEAD_HEIGHT * HEAD_WIDTH / 2)

  inside = (edge < 0).astype(float)[..., None]
  rgba = np.concatenate([np.where(black[..., None], BLACK, YELLOW) * inside, 255 * inside], axis=2)
  rgba = rgba.reshape(SIZE, SMOOTH, SIZE, SMOOTH, 4).mean(axis=(1, 3))
  rgba[..., :3] /= np.maximum(rgba[..., 3:] / 255, 1e-6)
  return np.ascontiguousarray(rgba.round().astype(np.uint8))


class CurveSpeedIcon(Widget):
  """On the top right of the camera view while the curve speed, not the model, is what slows the car"""
  def __init__(self):
    super().__init__()
    self._texture = rl.load_texture_from_image(rl.Image(None, SIZE, SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
    rl.update_texture(self._texture, sign_pixels())
    self._can_draw = True
    self._alpha_filter = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)

  def set_can_draw(self, can_draw: bool):
    self._can_draw = can_draw

  def _update_state(self):
    limited = ui_state.status == UIStatus.ENGAGED and ui_state.received_since_started('longitudinalPlan') and \
              ui_state.sm['longitudinalPlan'].curveSpeedLimited
    self._alpha_filter.update(limited and self._can_draw)

  def _render(self, rect: rl.Rectangle):
    if self._alpha_filter.x < 1e-2:
      return
    pos = rl.Vector2(rect.x + rect.width - MARGIN_X - SIZE, rect.y + MARGIN_Y)
    rl.draw_texture_ex(self._texture, pos, 0.0, 1.0, rl.Color(255, 255, 255, round(255 * self._alpha_filter.x)))
