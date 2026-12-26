import time
from collections.abc import Callable
from enum import StrEnum
from typing import NamedTuple
import raylib_nb as rl
import random
import string
from openpilot.cereal import log
from openpilot.selfdrive.ui.onroad.alert_renderer import Alert, get_alert
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.common.filter_simple import BounceFilter, FirstOrderFilter
from openpilot.system.ui.lib.application import ASSETS_DIR, gui_app, FontWeight, TextAlignment
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import UnifiedLabel

AlertStatus = log.SelfdriveState.AlertStatus

ALERT_MARGIN = 20
ALERT_TITLE_LETTER_SPACING = -0.02
ALERT_TITLE_MIN_FONT = 64

ALERT_FONT_SMALL = 66 - 50
ALERT_FONT_BIG = 88 - 40

# Constants
ALERT_COLORS = {
  AlertStatus.normal: rl.Color(0, 0, 0, 255),
  AlertStatus.userPrompt: rl.Color(255, 115, 0, 255),
  AlertStatus.critical: rl.Color(255, 0, 21, 255),
}

TURN_SIGNAL_BLINK_PERIOD = 1 / (80 / 60)  # Mazda heartbeat turn signal BPM

DEBUG = False


class IconSide(StrEnum):
  left = 'left'
  right = 'right'


# alerts drawn the same way, with the side of their icon
BLINKER_ALERTS = {
  # the blinker is on while a Parallax head drives (selfdrived/blinker_alert.py): the filled icon of a lane change
  'parallaxBlinkerLeft': IconSide.left,
  'parallaxBlinkerRight': IconSide.right,
  # the model asks for it (selfdrived/model_requests.py): the same icon, hollow
  'modelRequestLeftBlinker': IconSide.left,
  'modelRequestRightBlinker': IconSide.right,
  'modelRequestReverse': IconSide.left,
  'modelRequestDrive': IconSide.left,
}
REQUEST_ARROW = 'icons_mici/onroad/turn_signal_request_left.png'
REQUEST_REVERSE = 'icons_mici/onroad/reverse_request.png'
REQUEST_DRIVE = 'icons_mici/onroad/drive_request.png'
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def is_png(asset_path: str) -> bool:
  """False for a missing asset or a Git LFS pointer that was not pulled. raylib can't load those and the UI would stop"""
  try:
    with ASSETS_DIR.joinpath(asset_path).open('rb') as f:
      return f.read(len(PNG_SIGNATURE)) == PNG_SIGNATURE
  except OSError:
    return False


class IconLayout(NamedTuple):
  texture: rl.Texture
  side: IconSide
  margin_x: int
  margin_y: int


class AlertLayout(NamedTuple):
  text_rect: rl.Rectangle
  icon: IconLayout | None


class AlertRenderer(Widget):
  def __init__(self, alert_source: Callable[[], Alert | None] | None = None):
    super().__init__()
    self._alert_source = alert_source or (lambda: get_alert(ui_state.sm))

    self._alert_text1_label = UnifiedLabel(text="", font_size=ALERT_FONT_BIG, font_weight=FontWeight.DISPLAY, line_height=0.86,
                                           letter_spacing=ALERT_TITLE_LETTER_SPACING)
    self._alert_text2_label = UnifiedLabel(text="", font_size=ALERT_FONT_SMALL, font_weight=FontWeight.ROMAN, line_height=0.86,
                                           letter_spacing=0.025)

    self._background_rect: rl.Rectangle | None = None
    self._prev_alert: Alert | None = None
    self._text_gen_time = 0
    self._alert_text2_gen = ''

    # animation filters
    # TODO: use 0.1 but with proper alert height calculation
    self._alert_y_filter = BounceFilter(0, 0.1, 1 / gui_app.target_fps)
    self._alpha_filter = FirstOrderFilter(0, 0.05, 1 / gui_app.target_fps)

    self._turn_signal_timer = 0.0
    self._turn_signal_alpha_filter = FirstOrderFilter(0.0, 0.3, 1 / gui_app.target_fps)
    self._last_icon_side: IconSide | None = None

    self._load_icons()
    # custom sources (driver camera preview) are recreated per dialog, so don't register a callback that keeps them alive
    if alert_source is None:
      ui_state.add_offroad_transition_callback(self._offroad_transition)

  def _offroad_transition(self):
    # Don't fade out an alert from the previous onroad session
    self._prev_alert = None

  def _load_icons(self):
    self._txt_turn_signal_left = gui_app.texture('icons_mici/onroad/turn_signal_left.png', 104, 96)
    self._txt_turn_signal_right = gui_app.texture('icons_mici/onroad/turn_signal_left.png', 104, 96, flip_x=True)
    self._txt_blind_spot_left = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 134, 150)
    self._txt_blind_spot_right = gui_app.texture('icons_mici/onroad/blind_spot_left.png', 134, 150, flip_x=True)
    # a missing icon file must not stop the UI: the blinker requests then use the filled arrows, reverse and drive show no icon
    request_left, request_right = self._txt_turn_signal_left, self._txt_turn_signal_right
    if is_png(REQUEST_ARROW):
      request_left = gui_app.texture(REQUEST_ARROW, 104, 96)
      request_right = gui_app.texture(REQUEST_ARROW, 104, 96, flip_x=True)
    self._txt_blinker_alerts = {
      'parallaxBlinkerLeft': self._txt_turn_signal_left,
      'parallaxBlinkerRight': self._txt_turn_signal_right,
      'modelRequestLeftBlinker': request_left,
      'modelRequestRightBlinker': request_right,
    }
    if is_png(REQUEST_REVERSE):
      self._txt_blinker_alerts['modelRequestReverse'] = gui_app.texture(REQUEST_REVERSE, 104, 96)
    if is_png(REQUEST_DRIVE):
      self._txt_blinker_alerts['modelRequestDrive'] = gui_app.texture(REQUEST_DRIVE, 104, 96)

  def set_background_rect(self, rect: rl.Rectangle | None):
    """Set a background that is larger than the area of the text and icon."""
    self._background_rect = rect

  def will_render(self) -> tuple[Alert | None, bool]:
    alert = self._alert_source()
    return alert or self._prev_alert, alert is None

  def _icon_helper(self, alert: Alert) -> AlertLayout:
    icon_side = None
    txt_icon = None
    icon_margin_x = 20
    icon_margin_y = 18

    # alert_type format is "EventName/eventType" (e.g., "preLaneChangeLeft/warning")
    event_name = alert.alert_type.split('/')[0] if alert.alert_type else ''

    if event_name == 'preLaneChangeLeft':
      icon_side = IconSide.left
      txt_icon = self._txt_turn_signal_left
      icon_margin_x = 2
      icon_margin_y = 5

    elif event_name == 'preLaneChangeRight':
      icon_side = IconSide.right
      txt_icon = self._txt_turn_signal_right
      icon_margin_x = 2
      icon_margin_y = 5

    elif event_name in self._txt_blinker_alerts:
      icon_side = BLINKER_ALERTS[event_name]
      txt_icon = self._txt_blinker_alerts[event_name]
      icon_margin_x = 2
      icon_margin_y = 5

    elif event_name == 'laneChange':
      icon_side = self._last_icon_side
      txt_icon = self._txt_turn_signal_left if self._last_icon_side == 'left' else self._txt_turn_signal_right
      icon_margin_x = 2
      icon_margin_y = 5

    elif event_name == 'laneChangeBlocked':
      CS = ui_state.sm['carState']
      if CS.leftBlinker:
        icon_side = IconSide.left
      elif CS.rightBlinker:
        icon_side = IconSide.right
      else:
        icon_side = self._last_icon_side
      txt_icon = self._txt_blind_spot_left if icon_side == 'left' else self._txt_blind_spot_right
      icon_margin_x = 8
      icon_margin_y = 0

    else:
      self._turn_signal_timer = 0.0

    self._last_icon_side = icon_side

    # create text rect based on icon presence
    text_x = self._rect.x + ALERT_MARGIN
    text_width = self._rect.width - 2 * ALERT_MARGIN
    if icon_side == 'left':
      text_x = self._rect.x + self._txt_turn_signal_right.width
      text_width = self._rect.width - ALERT_MARGIN - self._txt_turn_signal_right.width
    elif icon_side == 'right':
      text_x = self._rect.x + ALERT_MARGIN
      text_width = self._rect.width - ALERT_MARGIN - self._txt_turn_signal_right.width
      if event_name in BLINKER_ALERTS:
        # "right blinker" is 7 px wider than this: use the transparent edge of the icon, so it stays on one line
        text_width += 10

    text_rect = rl.Rectangle(
      text_x,
      self._alert_y_filter.x,
      text_width,
      self._rect.height,
    )
    icon_layout = IconLayout(txt_icon, icon_side, icon_margin_x, icon_margin_y) if txt_icon is not None and icon_side is not None else None
    return AlertLayout(text_rect, icon_layout)

  def _render(self, rect: rl.Rectangle) -> bool:
    alert = self._alert_source()

    # Animate fade and slide in/out
    self._alert_y_filter.update(self._rect.y - 50 if alert is None else self._rect.y)
    self._alpha_filter.update(0 if alert is None else 1)

    if alert is None:
      # If still animating out, keep the previous alert
      if self._alpha_filter.x > 0.01 and self._prev_alert is not None:
        alert = self._prev_alert
      else:
        self._prev_alert = None
        return False
    else:
      self._prev_alert = alert

    self._draw_background(alert)

    alert_layout = self._icon_helper(alert)
    self._draw_text(alert, alert_layout)
    self._draw_icons(alert_layout)

    return True

  def _draw_icons(self, alert_layout: AlertLayout) -> None:
    if alert_layout.icon is None:
      return

    if time.monotonic() - self._turn_signal_timer > TURN_SIGNAL_BLINK_PERIOD:
      self._turn_signal_timer = time.monotonic()
      self._turn_signal_alpha_filter.x = 255 * 2
    else:
      self._turn_signal_alpha_filter.update(255 * 0.2)

    if alert_layout.icon.side == 'left':
      pos_x = int(self._rect.x + alert_layout.icon.margin_x)
    else:
      pos_x = int(self._rect.x + self._rect.width - alert_layout.icon.margin_x - alert_layout.icon.texture.width)

    if alert_layout.icon.texture in (self._txt_blind_spot_left, self._txt_blind_spot_right):
      icon_alpha = 255
    else:
      icon_alpha = int(min(self._turn_signal_alpha_filter.x, 255))

    rl.draw_texture_ex(alert_layout.icon.texture, rl.Vector2(pos_x, self._rect.y + alert_layout.icon.margin_y), 0.0, 1.0,
                       rl.Color(255, 255, 255, int(icon_alpha * self._alpha_filter.x)))

  def _draw_background(self, alert: Alert) -> None:
    rect = self._background_rect or self._rect

    # draw top gradient for alert text at top
    color = ALERT_COLORS.get(alert.status, ALERT_COLORS[AlertStatus.normal])
    color = rl.Color(color.r, color.g, color.b, int(255 * 0.90 * self._alpha_filter.x))
    translucent_color = rl.Color(color.r, color.g, color.b, int(0 * self._alpha_filter.x))

    small_alert_height = round(rect.height * 0.583) # 140px at mici height
    medium_alert_height = round(rect.height * 0.833) # 200px at mici height

    # alert_type format is "EventName/eventType" (e.g., "preLaneChangeLeft/warning")
    event_name = alert.alert_type.split('/')[0] if alert.alert_type else ''

    if event_name == 'preLaneChangeLeft':
      bg_height = small_alert_height
    elif event_name == 'preLaneChangeRight':
      bg_height = small_alert_height
    elif event_name == 'laneChange' or event_name in BLINKER_ALERTS:
      bg_height = small_alert_height
    elif event_name == 'laneChangeBlocked':
      bg_height = medium_alert_height
    else:
      bg_height = int(rect.height)

    solid_height = round(bg_height * 0.2)
    rl.draw_rectangle(int(rect.x), int(rect.y), int(rect.width), solid_height, color)
    rl.draw_rectangle_gradient_v(int(rect.x), int(rect.y + solid_height), int(rect.width),
                                 int(bg_height - solid_height),
                                 color, translucent_color)

  def _draw_text(self, alert: Alert, alert_layout: AlertLayout) -> None:
    icon_side = alert_layout.icon.side if alert_layout.icon is not None else None

    # TODO: hack
    alert_text1 = alert.text1.lower().replace('calibrating: ', 'calibrating:\n')
    # TODO: there should be a common way to determine font size based on text length to maximize rect
    if len(alert_text1) <= 12:
      font_size = 92 - 10
    elif len(alert_text1) <= 16:
      font_size = 70
    else:
      font_size = 64 - 10

    if icon_side is not None:
      font_size -= 10

    # the same size for all of these, whatever the length of the text
    event_name = alert.alert_type.split('/')[0] if alert.alert_type else ''
    if event_name in BLINKER_ALERTS:
      font_size = ALERT_TITLE_MIN_FONT

    # keep one-line titles on one line next to the confidence ball
    if '\n' not in alert_text1 and ' ' in alert_text1:
      font = gui_app.font(FontWeight.DISPLAY)
      while font_size > ALERT_TITLE_MIN_FONT and \
            measure_text_cached(font, alert_text1, font_size, font_size * ALERT_TITLE_LETTER_SPACING).x > alert_layout.text_rect.width:
        font_size -= 2

    color = rl.Color(255, 255, 255, int(255 * 0.9 * self._alpha_filter.x))

    text1_y_offset = 11 if font_size >= 70 else 4
    text_rect1 = rl.Rectangle(
      alert_layout.text_rect.x,
      alert_layout.text_rect.y - text1_y_offset,
      alert_layout.text_rect.width,
      alert_layout.text_rect.height,
    )
    self._alert_text1_label.set_text(alert_text1)
    self._alert_text1_label.set_text_color(color)
    self._alert_text1_label.set_font_size(font_size)
    self._alert_text1_label.set_alignment(TextAlignment.LEFT if icon_side != 'left' else TextAlignment.RIGHT)
    self._alert_text1_label.render(text_rect1)

    alert_text2 = alert.text2.lower()

    # randomize chars and length for testing
    if DEBUG:
      if time.monotonic() - self._text_gen_time > 0.5:
        self._alert_text2_gen = ''.join(random.choices(string.ascii_lowercase + ' ', k=random.randint(0, 40)))
        self._text_gen_time = time.monotonic()
      alert_text2 = self._alert_text2_gen or alert_text2

    if alert_text2:
      last_line_h = self._alert_text1_label.rect.y + self._alert_text1_label.get_content_height(int(alert_layout.text_rect.width))
      last_line_h -= 4
      if len(alert_text2) > 24:
        small_font_size = 32
      elif len(alert_text2) > 18:
        small_font_size = 36
      else:
        small_font_size = 40
      text_rect2 = rl.Rectangle(
        alert_layout.text_rect.x,
        last_line_h,
        alert_layout.text_rect.width,
        alert_layout.text_rect.height - last_line_h
      )
      color = rl.Color(255, 255, 255, int(255 * 0.65 * self._alpha_filter.x))

      self._alert_text2_label.set_text(alert_text2)
      self._alert_text2_label.set_text_color(color)
      self._alert_text2_label.set_font_size(small_font_size)
      self._alert_text2_label.set_alignment(TextAlignment.LEFT if icon_side != 'left' else TextAlignment.RIGHT)
      self._alert_text2_label.render(text_rect2)
