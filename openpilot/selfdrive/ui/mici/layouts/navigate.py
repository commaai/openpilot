import raylib_nb as rl
from collections.abc import Callable

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.navigation.destination import MAX_RECENTS, get_destination, get_recents, set_destination, stop_navigation
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.search import MAX_PLACES, MIN_QUERY_LENGTH, PlaceSearch, Position
from openpilot.selfdrive.ui.mici.layouts.dictation import DictationDialog, mic_texture
from openpilot.selfdrive.ui.mici.onroad.map_pin import pin_texture
from openpilot.selfdrive.ui.mici.onroad.navigation import format_distance
from openpilot.selfdrive.ui.mici.widgets.button import LABEL_COLOR, BigButton, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigInputDialog
from openpilot.selfdrive.ui.ui_state import device, ui_state
from openpilot.system.ui.lib.application import FontWeight, MousePos, gui_app
from openpilot.system.ui.widgets.label import UnifiedLabel
from openpilot.system.ui.widgets.scroller import NavScroller


def car_position() -> Position | None:
  source = latest_gps_source(ui_state.sm)
  return (ui_state.sm[source].longitude, ui_state.sm[source].latitude) if source is not None else None


def place_details(place: dict) -> str:
  distance = place.get('distance')
  return ', '.join(([format_distance(distance)] if distance is not None else []) + ([place['address']] if place['address'] else []))


class PlaceButton(BigButton):
  def __init__(self, on_place: Callable[[dict], None]):
    super().__init__("", " ")
    # the name on one line, so that two lines are left for the distance and the address
    self._label = UnifiedLabel("", 36, FontWeight.BOLD, LABEL_COLOR, wrap_text=False)
    self._place: dict | None = None
    self._on_place = on_place
    self.set_visible(lambda: self._place is not None)
    self.set_click_callback(self._on_click)

  def _on_click(self):
    if self._place is not None:
      self._on_place(self._place)

  def _get_label_font_size(self):
    return 36

  def set_place(self, place: dict | None):
    self._place = place
    if place is not None:
      self.set_text(place['name'])
      self.set_value(place_details(place))


class SearchDialog(BigInputDialog):
  """The best match shows under the text while typing."""
  TEXT_UP = 13
  PREVIEW_Y = 39

  def __init__(self, search: PlaceSearch, show_results: Callable[[], None]):
    super().__init__("address or place...", search.query, minimum_length=MIN_QUERY_LENGTH, confirm_callback=lambda _: show_results())
    self._search = search
    self._show_results = show_results
    self._preview = UnifiedLabel("", 20, FontWeight.MEDIUM, rl.Color(155, 230, 185, 255), wrap_text=False)
    # the microphone and the backspace share one place: without text there is nothing to delete
    self._mic_img = mic_texture(44)
    self._mic_alpha = FirstOrderFilter(0. if search.query else 255., 0.12, 1 / gui_app.target_fps)

  def _update_state(self):
    super()._update_state()
    if self._keyboard.text().strip() != self._search.query:
      self._search.set_text(self._keyboard.text(), car_position())
    self._search.locate(car_position())

  def _preview_text(self) -> str:
    if len(self._search.query) < MIN_QUERY_LENGTH:
      return ""
    if self._search.searching:
      return "searching..."
    result = self._search.result
    if len(result.places) == 0:
      return result.error or "nothing found"
    return ', '.join(text for text in (result.places[0]['name'], place_details(result.places[0])) if text)

  def _render(self, _):
    x = self._rect.x + self._enter_img.width + 30
    self._preview.set_text(self._preview_text())
    self._preview.render(rl.Rectangle(x, self._rect.y + self.PREVIEW_Y, self._rect.width - 2 * x, 22))
    super()._render(_)

    # it comes in slowly, so that quick taps on the backspace don't end on the microphone
    if self._keyboard.text() or self._keyboard.get_candidate_character():
      self._mic_alpha.x = 0.
    else:
      self._mic_alpha.update(255.)
    if self._mic_alpha.x > 1:
      alpha = self._mic_alpha.x * (0.35 if ui_state.started else 1.)
      rl.draw_texture_ex(self._mic_img, rl.Vector2(self._rect.width - 48 - self._mic_img.width / 2, self._rect.y + 10), 0, 1,
                         rl.Color(255, 255, 255, int(alpha)))

  def _on_dictation(self, text: str):
    self._keyboard.set_text(text)
    self._search.set_text(text, car_position(), typing=False)
    if self._text_valid(text):
      self._show_results()  # on top of this, a swipe down comes back here to fix a word

  def _handle_mouse_press(self, mouse_pos: MousePos):
    if not self.is_dismissing and rl.check_collision_point_rec(rl.Vector2(mouse_pos.x, mouse_pos.y), self._top_right_button_rect) and self._mic_alpha.x > 254:
      gui_app.push_widget(DictationDialog(self._on_dictation))
    else:
      super()._handle_mouse_press(mouse_pos)


class ResultsPage(NavScroller):
  def __init__(self, search: PlaceSearch, on_place: Callable[[dict], None]):
    super().__init__()
    self._search = search
    self._shown = search.result
    self._status = GreyBigButton("searching...", " ")
    self._status.set_visible(lambda: self._search.searching or len(self._search.result.places) == 0)
    self._retry = BigButton("try again")
    self._retry.set_visible(lambda: not self._search.searching and self._search.result.error != "")
    self._retry.set_click_callback(lambda: self._search.retry(car_position()))
    self._buttons = [PlaceButton(on_place) for _ in range(MAX_PLACES)]
    self._scroller.add_widgets([self._status, self._retry, *self._buttons])
    self._show_result()

  def _show_result(self):
    self._shown = self._search.result
    places = [] if self._search.searching else self._shown.places
    for i, button in enumerate(self._buttons):
      button.set_place(places[i] if i < len(places) else None)

  def _update_state(self):
    super()._update_state()
    self._search.locate(car_position())
    if self._search.result is not self._shown:
      self._show_result()
    result = self._search.result
    self._status.set_text("searching..." if self._search.searching else result.error or "nothing found")
    self._status.set_value(self._search.query)


class NavigateLayout(NavScroller):
  """Pick a destination: search, or one of the last ones."""
  TIMEOUT = 30  # seconds without a touch; the screens over the road view close after 5 s otherwise

  def __init__(self):
    super().__init__()
    self._on_start: Callable[[], None] | None = None
    self._search = PlaceSearch(ui_state.params)

    pin = pin_texture()
    self._search_button = BigButton("search", "address or place", pin)
    self._search_button.set_click_callback(self._show_search)
    self._stop_button = BigButton("stop navigation", " ", gui_app.texture("icons_mici/setup/cancel.png", 48, 48))
    self._stop_button.set_click_callback(self._stop)
    self._recent_buttons = [PlaceButton(self._start) for _ in range(MAX_RECENTS)]
    self._scroller.add_widgets([self._search_button, self._stop_button, *self._recent_buttons])

  def set_start_callback(self, callback: Callable[[], None]):
    self._on_start = callback

  def _refresh(self, destination: dict | None, recents: list[dict]):
    self._stop_button.set_visible(destination is not None)
    self._stop_button.set_value(destination.get('name', 'destination set') if destination is not None else " ")
    for i, button in enumerate(self._recent_buttons):
      button.set_place(recents[i] if i < len(recents) else None)

  def show_event(self):
    super().show_event()
    device.set_override_interactive_timeout(self.TIMEOUT)
    self._refresh(get_destination(ui_state.params, ui_state.started), get_recents(ui_state.params))

  def hide_event(self):
    super().hide_event()
    device.set_override_interactive_timeout(None)

  def _show_search(self):
    self._search.retry(car_position())  # for the text that is still there from before
    gui_app.push_widget(SearchDialog(self._search, lambda: gui_app.push_widget(ResultsPage(self._search, self._start))))

  def _start(self, place: dict):
    set_destination(ui_state.params, place)
    ui_state.nav_destination_set = True
    self._search.set_text("", None)
    if self._on_start is not None:
      self._on_start()

  def _stop(self):
    stop_navigation(ui_state.params)
    ui_state.nav_destination_set = False
    self._stop_button.set_visible(False)
