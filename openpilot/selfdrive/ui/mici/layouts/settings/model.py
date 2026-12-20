import functools

from openpilot.common.swaglog import cloudlog
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.modeld.parallax.heads import head as current_head, v4 as v4_head
from openpilot.selfdrive.modeld.parallax.heads.card import load as load_card
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView, head_views, next_view
from openpilot.selfdrive.ui.layouts.settings.common import restart_needed_callback
from openpilot.selfdrive.ui.mici.layouts.model_card import show_card
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigMultiToggle, BigParamControl, BigToggle, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import description_cards
from openpilot.selfdrive.ui.ui_state import ui_state

PLAN_VIEW_NAMES = {
  PlanView.TIME: "10 s path",
  PlanView.DISTANCE: "metre path",
}
NOT_AVAILABLE = "not in this model"
# the heads the V4 switch selects between: (ParallaxV4 value, head module with NAME and DESCRIPTION)
SWITCH_HEADS = ((False, current_head), (True, v4_head))


@functools.cache
def selected_views(v4: bool) -> set[PlanView]:
  """The plan views of the head the V4 switch selects, from its weights, so they are known before that head has driven"""
  try:
    return head_views(v4_head.V4Head() if v4 else current_head.Head())
  except Exception:
    cloudlog.exception("Parallax: cannot read the plan views of the selected head")
    return set()


def driving_model() -> str | None:
  """The head modeld drives with. Only onroad: modeld writes ParallaxModelName at its start and does not run offroad"""
  return ui_state.parallax_model_name if ui_state.started else None


def model_status(v4: bool, name: str) -> str:
  """'driving now' and / or 'next drive' for a model of the V4 switch"""
  labels = (("driving now", driving_model() == name), ("next drive", v4 == ui_state.params.get_bool("ParallaxV4")))
  return ", ".join(label for label, on in labels if on)


class ModelsDialog(NavScroller):
  """What a long press on the V4 row opens: each model the switch selects, its status and its description"""
  def __init__(self):
    super().__init__()
    cards = [GreyBigButton("models", "scroll for details", gui_app.texture("icons_mici/setup/green_info.png", 64, 64))]
    for v4, module in SWITCH_HEADS:
      cards.append(GreyBigButton(module.NAME, model_status(v4, module.NAME)))
      cards += description_cards(module.DESCRIPTION)
    self._scroller.add_widgets(cards)


class PlanViewToggle(BigMultiToggle):
  """Param ParallaxPlanView, read live by the road view. Steps through the views the selected head fills.
  Greyed out when that head fills fewer than two: the road view then draws its plan as it is."""
  def __init__(self):
    super().__init__("path shown", [PLAN_VIEW_NAMES[view] for view in PlanView],
                     description="The model's path on the road view.\n" +
                                 "10 s path: where it plans to be in the next 10 s.\n" +
                                 "Metre path: the road ahead by distance, also shown when stopped.\n" +
                                 "Both need a model that has them.")
    self.set_enabled(lambda: len(selected_views(ui_state.parallax_v4)) > 1)

  def _update_state(self):
    super()._update_state()
    view = ui_state.parallax_plan_view
    value = PLAN_VIEW_NAMES[view] if view in selected_views(ui_state.parallax_v4) else NOT_AVAILABLE
    if value != self.value:
      self.set_value(value)

  def _handle_mouse_release(self, mouse_pos):
    view = next_view(ui_state.parallax_plan_view, selected_views(ui_state.parallax_v4))
    BigButton._handle_mouse_release(self, mouse_pos)
    ui_state.params.put("ParallaxPlanView", int(view), block=True)
    # the road view picks it up at its next model frame
    ui_state.parallax_plan_view = view

  def _draw_content(self, btn_y: float):
    if self.value in self._options:
      super()._draw_content(btn_y)
      return
    # no view: the title and the text, all pills off
    BigButton._draw_content(self, btn_y)
    x = self._rect.x + self._rect.width - self._txt_enabled_toggle.width
    for i in range(len(self._options)):
      self._draw_pill(x, btn_y + 35 * i, False)


class V4Toggle(BigParamControl):
  """Param ParallaxV4, read by modeld at start. Like the stock toggles that need a restart: a change requests an onroad cycle,
  and the row is greyed out while engaged. A long press shows the models it selects between."""
  def __init__(self):
    super().__init__("V4 model", "ParallaxV4", toggle_callback=restart_needed_callback)
    self.set_enabled(lambda: not ui_state.engaged)
    self.set_long_press_callback(lambda: gui_app.push_widget(ModelsDialog()))

  def _handle_mouse_release(self, mouse_pos):
    super()._handle_mouse_release(mouse_pos)
    # the path row follows the selected head at once
    ui_state.parallax_v4 = self._checked


class SceneToggle(BigToggle):
  """Param ParallaxScene (on by default), read live by the road view: lane lines, road edges and leads from the driving model you
  picked where it has them, else from the big model."""
  def __init__(self):
    super().__init__("road lines, leads", "from this model", initial_state=ui_state.params.get("ParallaxScene", return_default=True),
                     description="The lane lines, road edges and lead cars on the road view come from the driving model you picked.\n" +
                                 "Off, or with a model that does not have them: from the big model.")

  def refresh(self):
    self.set_checked(ui_state.params.get("ParallaxScene", return_default=True))

  def _handle_mouse_release(self, mouse_pos):
    super()._handle_mouse_release(mouse_pos)
    ui_state.params.put_bool("ParallaxScene", self._checked, block=True)
    ui_state.parallax_scene = self._checked


class HornToggle(BigToggle):
  """Param ParallaxHorn (off by default), read live by the road view: the model's guess that you honk soon, as a line on the road view.
  It never honks."""
  def __init__(self):
    super().__init__("horn guess", "on the road view", initial_state=ui_state.params.get("ParallaxHorn", return_default=True),
                     description="Shows how likely the model thinks you honk now, in 2 s and in 4 s.\n" +
                                 "It never honks. Only models that have it show it.")

  def refresh(self):
    self.set_checked(ui_state.params.get("ParallaxHorn", return_default=True))

  def _handle_mouse_release(self, mouse_pos):
    super()._handle_mouse_release(mouse_pos)
    ui_state.params.put_bool("ParallaxHorn", self._checked, block=True)
    ui_state.parallax_horn = self._checked


class ModelLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    self._plan_view = PlanViewToggle()
    # one line: a second subtitle line under a title does not fit the row
    self._blinker_alerts = BigToggle("blinker alerts", "signal or reverse",
                                     initial_state=ui_state.params.get("ParallaxModelRequests", return_default=True),
                                     toggle_callback=lambda checked: ui_state.params.put_bool("ParallaxModelRequests", checked, block=True),
                                     description="An alert with a beep when the model asks you to signal or shift to reverse.\n" +
                                                 "Only models that can ask show it.")
    self._scene = SceneToggle()
    self._horn = HornToggle()
    self._v4 = V4Toggle()
    # the card of the shipped model, also after its alert is dismissed
    card = load_card()
    self._whats_new = BigButton("what's new", card["name"] if card is not None else "")
    self._whats_new.set_click_callback(show_card)
    self._whats_new.set_visible(card is not None)
    # the model driving now, onroad only
    self._model_name = GreyBigButton("driving", "")
    self._model_name.set_visible(lambda: driving_model() is not None)

    self._scroller.add_widgets([
      self._plan_view,
      self._blinker_alerts,
      self._scene,
      self._horn,
      self._v4,
      self._whats_new,
      self._model_name,
    ])

    ui_state.add_offroad_transition_callback(self._refresh)

  def show_event(self):
    super().show_event()
    self._refresh()

  def _update_state(self):
    super()._update_state()
    # modeld writes the name once it has started for the drive
    name = driving_model() or ""
    if name != self._model_name.value:
      self._model_name.set_value(name)

  def _refresh(self):
    ui_state.update_params()
    self._blinker_alerts.set_checked(ui_state.params.get("ParallaxModelRequests", return_default=True))
    self._scene.refresh()
    self._horn.refresh()
    self._v4.refresh()
