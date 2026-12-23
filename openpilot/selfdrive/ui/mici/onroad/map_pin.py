import numpy as np
import raylib_nb as rl
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.mici.onroad.hud_renderer import WHEEL_MARGIN, WHEEL_SIZE
from openpilot.selfdrive.ui.mici.onroad.status import lerp_color
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets import Widget

HOLD_SECONDS = 1.0  # a shorter gap does not change the pin
USED = rl.Color(60, 140, 255, 255)
USED_ROADS_ONLY = USED  # there is no route, or the car is off it: the model reads only the roads around the car
NOT_USED = rl.Color(150, 150, 150, 255)

RADIUS = 11.5    # of the round part of the pin
TIP = 19         # from the center of the round part down to the tip
HOLE_RADIUS = 4.5
GAP = 3          # black around the pin, so that it stands off the wheel
OFFSET = (22, -31)  # of the round part from the center of the wheel


def pin_texture() -> rl.Texture:
  """A white pin with a black hole and a black gap around it: a tint colors only the pin. The round part is at the center"""
  half = TIP + 2 * GAP
  y, x = np.mgrid[-half:half, -half:half] + 0.5
  # the pin is a circle that shrinks to a point on its way down to the tip
  way = np.linspace(0, 1, 64)[:, None, None]
  distance = (np.hypot(x, y - TIP * way) - RADIUS * (1 - way)).min(axis=0)
  pin = np.clip(0.5 - distance, 0, 1) * np.clip(np.hypot(x, y) - HOLE_RADIUS + 0.5, 0, 1)
  rgba = np.repeat((255 * pin)[..., None], 4, axis=-1)
  rgba[..., 3] = 255 * np.clip(0.5 + GAP - distance, 0, 1)
  texture = rl.load_texture_from_image(rl.Image(None, 2 * half, 2 * half, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
  rl.update_texture(texture, np.ascontiguousarray(rgba.round().astype(np.uint8)))
  return texture


class MapPin(Widget):
  """On the top right of the steering wheel: blue while the driving model reads the map, grey while it does not"""
  def __init__(self):
    super().__init__()
    self._texture = pin_texture()
    self._used_time = float('-inf')
    self._used_color = USED
    self._used_filter = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)

  def _update_state(self):
    if ui_state.sm.updated['modelV2'] and ui_state.sm['modelV2'].parallaxNav:
      self._used_time = rl.get_time()
      self._used_color = USED_ROADS_ONLY if ui_state.sm['navModelInput'].roadsOnly else USED
    self._used_filter.update(rl.get_time() - self._used_time < HOLD_SECONDS)

  def _render(self, rect: rl.Rectangle):
    """In the rect of the steering wheel"""
    x = rect.x + rect.width / 2 + OFFSET[0] - self._texture.width / 2
    y = rect.y + rect.height - WHEEL_MARGIN - WHEEL_SIZE / 2 + OFFSET[1] - self._texture.height / 2
    rl.draw_texture_ex(self._texture, rl.Vector2(x, y), 0.0, 1.0, lerp_color(NOT_USED, self._used_color, self._used_filter.x))
