import functools

from openpilot.common.swaglog import cloudlog
from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.modeld.parallax.heads import v4 as v4_head
from openpilot.selfdrive.modeld.parallax.heads.card import load as load_card
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView, head_views, next_view
from openpilot.selfdrive.ui.layouts.settings.common import restart_needed_callback
from openpilot.selfdrive.ui.mici.layouts.model_card import show_card
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigMultiToggle, BigToggle, GreyBigButton
from openpilot.selfdrive.ui.ui_state import ui_state

PLAN_VIEW_NAMES = {
  PlanView.TIME: "10 s path",
  PlanView.DISTANCE: "metre path",
}
NOT_AVAILABLE = "not in this model"
# the driving models of the model selector, by the value of ParallaxOwnVisionSteer (False, True)
OWN_VISION = "Own vision (fleet, quick)"
DRIVING_MODELS = (v4_head.NAME, OWN_VISION)


@functools.cache
def selected_views() -> set[PlanView]:
  """The plan views of the V4 head, from its weights, so they are known before it has driven"""
  try:
    return head_views(v4_head.V4Head())
  except Exception:
    cloudlog.exception("Parallax: cannot read the plan views of the V4 head")
    return set()


def driving_model() -> str | None:
  """The head modeld drives with. Only onroad: modeld writes ParallaxModelName at its start and does not run offroad"""
  return ui_state.parallax_model_name if ui_state.started else None


class PlanViewToggle(BigMultiToggle):
  """Param ParallaxPlanView, read live by the road view. Steps through the views the selected head fills.
  Greyed out when that head fills fewer than two: the road view then draws its plan as it is."""
  def __init__(self):
    super().__init__("path shown", [PLAN_VIEW_NAMES[view] for view in PlanView],
                     description="The model's path on the road view.\n" +
                                 "10 s path: where it plans to be in the next 10 s.\n" +
                                 "Metre path: the road ahead by distance, also shown when stopped.\n" +
                                 "Both need a model that has them.")
    self.set_enabled(lambda: len(selected_views()) > 1)

  def _update_state(self):
    super()._update_state()
    view = ui_state.parallax_plan_view
    value = PLAN_VIEW_NAMES[view] if view in selected_views() else NOT_AVAILABLE
    if value != self.value:
      self.set_value(value)

  def _handle_mouse_release(self, mouse_pos):
    view = next_view(ui_state.parallax_plan_view, selected_views())
    BigButton._handle_mouse_release(self, mouse_pos)
    ui_state.params.put("ParallaxPlanView", int(view))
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


class ModelSelector(BigMultiToggle):
  """Param ParallaxOwnVisionSteer, read by modeld at start. Like the stock toggles that need a restart: a change requests an onroad
  cycle, and the row is greyed out while engaged."""
  def __init__(self):
    super().__init__("driving model", list(DRIVING_MODELS), toggle_callback=restart_needed_callback,
                     description=f"The model that drives. {v4_head.NAME}: the normal model.\n" +
                                 "Own vision: experimental. Our own camera model steers and drives gas and brake.\n" +
                                 "Its gas and brake are unreliable. Not validated.\n" +
                                 "A change applies after openpilot restarts.")
    self.set_enabled(lambda: not ui_state.engaged)
    self.refresh()

  def refresh(self):
    self.set_value(DRIVING_MODELS[int(ui_state.params.get_bool("ParallaxOwnVisionSteer"))])

  def _handle_mouse_release(self, mouse_pos):
    # the choice is written before the toggle callback requests the onroad cycle
    BigButton._handle_mouse_release(self, mouse_pos)
    self.set_value(DRIVING_MODELS[(DRIVING_MODELS.index(self.value) + 1) % len(DRIVING_MODELS)])
    ui_state.params.put_bool("ParallaxOwnVisionSteer", self.value == OWN_VISION)
    if self._toggle_callback:
      self._toggle_callback(self.value)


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
    ui_state.params.put_bool("ParallaxScene", self._checked)
    ui_state.parallax_scene = self._checked


class ModelLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    self._plan_view = PlanViewToggle()
    # one line: a second subtitle line under a title does not fit the row
    self._blinker_alerts = BigToggle("blinker alerts", "signal or reverse",
                                     initial_state=ui_state.params.get("ParallaxModelRequests", return_default=True),
                                     toggle_callback=lambda checked: ui_state.params.put_bool("ParallaxModelRequests", checked),
                                     description="An alert with a beep when the model asks you to signal or shift to reverse.\n" +
                                                 "Only models that can ask show it.")
    self._scene = SceneToggle()
    # read by modeld about once a second, so it also changes while driving
    self._lane_assist = BigToggle("lane centering", "highway assist",
                                  initial_state=ui_state.params.get("ParallaxLaneAssist", return_default=True),
                                  toggle_callback=lambda checked: ui_state.params.put_bool("ParallaxLaneAssist", checked),
                                  description="A small, bounded push toward the lane center on the highway, from the lane lines.\n" +
                                              "Off: the driving model steers alone.\n" +
                                              "Unavailable while an own-vision model drives (the lane lines come from another model).")
    # an own-vision head (N0) drives without it: the row shows that and cannot be changed while that head drives
    self._lane_assist.set_enabled(lambda: not (ui_state.started and ui_state.parallax_own_vision))
    self._model = ModelSelector()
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
      self._lane_assist,
      self._model,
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
    own = ui_state.started and ui_state.parallax_own_vision
    lane_value = "unavailable: own vision" if own else "highway assist"
    if lane_value != self._lane_assist.value:
      self._lane_assist.set_value(lane_value)

  def _refresh(self):
    ui_state.update_params()
    self._blinker_alerts.set_checked(ui_state.params.get("ParallaxModelRequests", return_default=True))
    self._scene.refresh()
    self._lane_assist.set_checked(ui_state.params.get("ParallaxLaneAssist", return_default=True))
    self._model.refresh()
