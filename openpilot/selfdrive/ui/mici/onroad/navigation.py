import itertools
import zlib
from collections import deque

import numpy as np
import raylib_nb as rl

from msgq.visionipc import VisionIpcClient
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.constants import CV
from openpilot.selfdrive.modeld.parallax.navinput import CAR_AT, PX
from openpilot.selfdrive.modeld.parallax.reality.memory import BEHIND
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.renderer import EGO, ROUTE_INTENSITY, SIZE
from openpilot.selfdrive.ui.onroad.cameraview import CONNECTION_RETRY_INTERVAL
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import FontWeight, TextAlignmentVertical, gui_app
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel, gui_label

PANEL_WIDTH = 261
STALE_SECONDS = 3
MODEL_STALE_SECONDS = 5  # the last picture stays this long, for example until the map of a new route is there
MARKER_MARGIN = 18  # pixels kept below the ego so its marker stays visible

# Recolor the model's grayscale frame for people: dim the white roads and make the grey route pop. Only the route's
# exact level (and its neighbors) is recolored, so antialiased road edges passing through that grey stay grey.
MAP_COLORS = np.repeat(np.round(np.arange(256) * 0.45).astype(np.uint8)[:, None], 3, axis=1)
MAP_COLORS[ROUTE_INTENSITY - 1:ROUTE_INTENSITY + 2] = (72, 235, 132)

# What the driving model reads (navModelInput), in color: all roads grey, the route blue, the next road change yellow
MODEL_ROADS = np.repeat(np.round(np.arange(256) * 0.55).astype(np.uint8)[:, None], 3, axis=1)
MODEL_ROUTE, MODEL_CHANGE = (60, 140, 255), (255, 210, 0)
SCREEN_ROUTE = (72, 235, 132)  # a route that the model does not read: the car is off the route


def model_map_colors(picture: np.ndarray, used: bool = True) -> np.ndarray:
  """The model's uint8 [3, PX, PX] layers as RGB."""
  image = MODEL_ROADS[picture[0]]
  image[picture[1] > 127] = MODEL_ROUTE if used else SCREEN_ROUTE
  image[picture[2] > 127] = MODEL_CHANGE
  return image


# Over the Reality View: only the roads around the car, on a picture that gets darker to the right
VIEW_MAP_SIZE, VIEW_MAP_CROP = 204, 190  # px on the screen, and of the model's picture
STRIP_EDGE = 56, 20  # px over which the strip behind the arrival text fades out
VIEW_ROADS, VIEW_ROADS_ALPHA, VIEW_ROUTE_ALPHA, VIEW_SHADE = (200, 208, 216), 0.5, 0.95, 0.84


def view_map(picture: np.ndarray, used: bool = True) -> np.ndarray:
  """The model's uint8 [3, PX, PX] layers as RGBA [VIEW_MAP_CROP, VIEW_MAP_CROP, 4]: it fades out to the left, and at the top and the bottom."""
  n = VIEW_MAP_CROP
  y0, x0 = int(PX * CAR_AT - 0.72 * n), (PX - n) // 2
  roads, route, change = picture[:, y0:y0 + n, x0:x0 + n].astype(np.float32) / 255
  t = np.linspace(0, 1, n, dtype=np.float32)
  fade = np.clip((t - 0.12) / 0.45, 0, 1) ** 1.3 * np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 24, 0, 1)[:, None]
  alpha, color = roads ** 0.6 * VIEW_ROADS_ALPHA, np.full((n, n, 3), VIEW_ROADS, np.float32)
  for layer, c in ((route, MODEL_ROUTE if used else SCREEN_ROUTE), (change, MODEL_CHANGE)):
    color += (np.array(c, np.float32) - color) * layer[..., None]
    alpha = np.maximum(alpha, layer * VIEW_ROUTE_ALPHA)
  return np.dstack((color, 255 * alpha * fade)).round().astype(np.uint8)


def draw_soft_strip(rect: rl.Rectangle):
  """Black behind a text on the map: soft to the left and at the top, on to the edge of the screen at the right and the bottom."""
  black, clear = rl.BLACK, rl.BLANK
  x, y, w, h = rect.x, rect.y, gui_app.width - rect.x, gui_app.height - rect.y
  dx, dy = STRIP_EDGE
  rl.draw_rectangle_rec(rl.Rectangle(x, y, w, h), black)
  # colors: top left, bottom left, bottom right, top right
  rl.draw_rectangle_gradient_ex(rl.Rectangle(x - dx, y, dx, h), clear, clear, black, black)
  rl.draw_rectangle_gradient_ex(rl.Rectangle(x, y - dy, w, dy), clear, black, black, clear)
  rl.draw_rectangle_gradient_ex(rl.Rectangle(x - dx, y - dy, dx, dy), clear, clear, black, clear)


def format_distance(meters: float) -> str:
  """m / ft under 1000 m / 300 m, km / mi beyond. From 100 km / mi on without a decimal, which has no room beside the arrow."""
  if ui_state.is_metric:
    if meters < 1000:
      return f'{round(meters / 10) * 10} m'
    far, unit = meters / 1000, 'km'
  else:
    if meters < 300:
      return f'{round(meters * CV.METER_TO_FOOT / 50) * 50} ft'
    far, unit = meters * CV.METER_TO_MILE, 'mi'
  return f'{far:.1f} {unit}' if far < 99.95 else f'{far:.0f} {unit}'


def format_left(seconds: float, meters: float, fits) -> str:
  """The time left, with the distance if both fit: a text that scrolls looks broken at a glance."""
  minutes = max(1, round(seconds / 60))
  time_left = f'{minutes} min' if minutes < 60 else f'{minutes // 60} h {minutes % 60} min'
  both = f'{time_left} / {format_distance(meters)}'
  return both if fits(both) else time_left


class NavigationPanel(Widget):
  """Turn instructions around the map frames mapsd publishes for the model."""

  def __init__(self):
    super().__init__()
    self._client = VisionIpcClient('mapsd', VisionStreamType.VISION_STREAM_MAP, True)
    self._last_connect = 0.0
    self._frame_time = 0.0
    self._texture = None
    self._model_texture = None
    self._model_time = 0.0
    self._view_texture = None
    self._over_view = False
    self._map_waits: deque[tuple[float, bytes, bool]] = deque()  # when it is shown, the picture, does the model use the route
    self._eta_label = UnifiedLabel('', 34, FontWeight.BOLD, rl.WHITE)
    self._accent = rl.Color(155, 230, 185, 255)
    self._muted = rl.Color(162, 175, 185, 255)

  def set_over_view(self, over_view: bool):
    """Draw on the Reality View instead of on a panel of its own"""
    self._over_view = over_view

  def _update_model_map(self):
    if ui_state.sm.updated['navModelInput']:
      message = ui_state.sm['navModelInput']
      if len(message.picture):
        used = ui_state.sm.valid['navModelInput'] and not message.roadsOnly
        # beside the Reality View the map shows the same moment as the view
        self._map_waits.append((rl.get_time() + (BEHIND if self._over_view else 0.0), bytes(message.picture), used))
    compressed = None
    while self._map_waits and self._map_waits[0][0] <= rl.get_time():
      _, compressed, used = self._map_waits.popleft()
    if compressed is not None:
      if self._model_texture is None:
        self._model_texture = rl.load_texture_from_image(rl.Image(None, PX, PX, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8))
        rl.set_texture_filter(self._model_texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
      picture = np.frombuffer(zlib.decompress(compressed), dtype=np.uint8).reshape(3, PX, PX)
      rl.update_texture(self._model_texture, model_map_colors(picture, used))
      if self._over_view:
        if self._view_texture is None:
          self._view_texture = rl.load_texture_from_image(rl.Image(None, VIEW_MAP_CROP, VIEW_MAP_CROP, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
          rl.set_texture_filter(self._view_texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        rl.update_texture(self._view_texture, np.ascontiguousarray(view_map(picture, used)))
      self._model_time = rl.get_time()

  def _update_state(self):
    self._update_model_map()
    if not self._client.is_connected():
      if rl.get_time() - self._last_connect < CONNECTION_RETRY_INTERVAL:
        return
      self._last_connect = rl.get_time()
      if not self._client.connect(False) or not self._client.num_buffers:
        return
      self._unload_texture()
      self._texture = rl.load_texture_from_image(rl.Image(None, SIZE, SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8))
    frame = self._client.recv(timeout_ms=0)
    if frame is not None and self._texture is not None:
      gray = np.frombuffer(frame.data, dtype=np.uint8, count=SIZE * SIZE)
      rl.update_texture(self._texture, MAP_COLORS[gray])
      # Without a usable map, mapsd publishes black frames with a zero timestamp.
      self._frame_time = rl.get_time() if self._client.timestamp_sof else 0.0

  @property
  def routing(self):
    return ui_state.sm.valid['navInstruction'] and ui_state.sm.alive['navInstruction']

  @property
  def map_ready(self):
    return self._texture is not None and 0 <= rl.get_time() - self._frame_time < STALE_SECONDS

  @property
  def model_map_ready(self):
    return self._model_texture is not None and self._model_time > 0 and rl.get_time() - self._model_time < MODEL_STALE_SECONDS

  def _draw_model_map(self, rect):
    """The whole picture the model reads, behind the turn and the time left."""
    size = min(rect.width, rect.height)
    left, top = rect.x + (rect.width - size) / 2, rect.y + (rect.height - size) / 2
    rl.draw_texture_pro(self._model_texture, rl.Rectangle(0, 0, PX, PX), rl.Rectangle(left, top, size, size), rl.Vector2(0, 0), 0, rl.WHITE)
    car = rl.Vector2(left + size / 2, top + size * CAR_AT)
    rl.draw_circle_v(car, 6, rl.BLACK)
    rl.draw_circle_v(car, 4.5, rl.WHITE)
    if not self.routing and not ui_state.nav_destination_set:
      return  # only the map: no turn and no time left
    for strip in (rl.Rectangle(rect.x, rect.y, rect.width, 56), rl.Rectangle(rect.x, rect.y + rect.height - 44, rect.width, 44)):
      rl.draw_rectangle_rec(strip, rl.Color(7, 13, 18, 170))

  def _draw_view_map(self, rect):
    right, size = rect.x + rect.width, VIEW_MAP_SIZE
    rl.draw_rectangle_gradient_h(int(right - size), int(rect.y), size, int(rect.height), rl.Color(0, 0, 0, 0), rl.Color(0, 0, 0, round(255 * VIEW_SHADE)))
    if self._view_texture is None or not self.model_map_ready:
      return
    left, top = right - size, rect.y + (rect.height - size) / 2
    source, target = rl.Rectangle(0, 0, VIEW_MAP_CROP, VIEW_MAP_CROP), rl.Rectangle(left, top, size, size)
    rl.draw_texture_pro(self._view_texture, source, target, rl.Vector2(0, 0), 0, rl.WHITE)
    x, y = left + size / 2, top + 0.72 * size
    arrow = [rl.Vector2(x, y + 3), rl.Vector2(x + 7, y + 7), rl.Vector2(x, y - 9), rl.Vector2(x - 7, y + 7)]
    rl.draw_triangle_fan(arrow, len(arrow), rl.WHITE)

  def _draw_status(self, rect):
    """What the map is waiting on, in place of the map."""
    statuses = (
      ('GPS fix', latest_gps_source(ui_state.sm) is not None),
      ('Route', self.routing),
      ('Map frames', self.map_ready),
    )
    for i, (name, ok) in enumerate(statuses):
      gui_label(rl.Rectangle(rect.x + 10, rect.y + 12 + i * 28, rect.width - 20, 26), f'{name}: {"yes" if ok else "no"}', 22,
                self._accent if ok else self._muted, FontWeight.MEDIUM, alignment_vertical=TextAlignmentVertical.TOP)

  def _draw_map(self, map_rect):
    rl.draw_rectangle_rec(map_rect, rl.BLACK)
    if self._texture is not None and self.map_ready:
      # A 1:1 crop of the model's frame, centered horizontally with the ego near the bottom.
      width, height = min(map_rect.width, SIZE), min(map_rect.height, SIZE)
      source = rl.Rectangle((SIZE - width) // 2, min(SIZE - height, max(0, EGO[1] + MARKER_MARGIN - height)), width, height)
      target = rl.Rectangle(map_rect.x + (map_rect.width - width) / 2, map_rect.y + map_rect.height - height, width, height)
      rl.draw_texture_pro(self._texture, source, target, rl.Vector2(0, 0), 0, rl.WHITE)
    else:
      self._draw_status(map_rect)

  def _render(self, rect):
    x, y = rect.x, rect.y
    model_map = self.model_map_ready
    if self._over_view:
      self._draw_view_map(rect)
    else:
      rl.draw_rectangle_rec(rect, rl.Color(7, 13, 18, 255))
    if model_map and not self._over_view:
      self._draw_model_map(rect)
    instruction = ui_state.sm['navInstruction']
    if self.routing:
      direction = instruction.maneuverModifier
      flip = -1 if 'left' in direction else 1
      # The maneuver arrow on a 1.4x grid, centered in the header's icon box, with round joins for the thick stroke.
      if direction in ('straight', ''):
        shape = [(0, 14), (0, -12), (-6, -5), (0, -12), (6, -5)]
      else:
        shape = [(-flip*9, 14), (-flip*9, -4), (-flip*2, -9), (flip*9, -9), (flip*3, -15), (flip*9, -9), (flip*3, -3)]
      points = [rl.Vector2(x + 31 + 1.4*px, y + 30 + 1.4*py) for px, py in shape]
      for a, b in itertools.pairwise(points):
        rl.draw_line_ex(a, b, 7, self._accent)
      for point in points:
        rl.draw_circle_v(point, 3.5, self._accent)
      gui_label(rl.Rectangle(x+64, y+11, rect.width-72, 40), format_distance(max(0, instruction.maneuverDistance)), 34, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)
    elif (not model_map and not self._over_view) or ui_state.nav_destination_set:
      gui_label(rl.Rectangle(x+12, y+18, rect.width-24, 30), 'Waiting for route', 26, rl.WHITE, FontWeight.BOLD,
                alignment_vertical=TextAlignmentVertical.TOP)
    if not model_map and not self._over_view:
      self._draw_map(rl.Rectangle(x+8, y+61, rect.width-16, rect.height-111))
    if self.routing:
      seconds = max(0, instruction.timeRemaining)
      remaining = max(0, instruction.distanceRemaining)
      place = rl.Rectangle(x+9, y+rect.height-45, rect.width-18, 40)
      font = gui_app.font(FontWeight.BOLD)
      self._eta_label.set_text(format_left(seconds, remaining, lambda text: measure_text_cached(font, text, 34).x <= place.width))
      if self._over_view:
        draw_soft_strip(place)
      self._eta_label.render(place)

  def _unload_model_texture(self):
    if self._model_texture:
      rl.unload_texture(self._model_texture)
      self._model_texture = None
    if self._view_texture:
      rl.unload_texture(self._view_texture)
      self._view_texture = None

  def _unload_texture(self):
    if self._texture:
      rl.unload_texture(self._texture)
      self._texture = None

  def close(self):
    self._unload_model_texture()
    self._unload_texture()
