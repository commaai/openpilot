from openpilot.system.ui.widgets.scroller import NavScroller
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView, next_view
from openpilot.selfdrive.ui.mici.widgets.button import BigButton, BigMultiToggle, BigParamControl, BigToggle, GreyBigButton
from openpilot.selfdrive.ui.ui_state import ui_state

PLAN_VIEW_NAMES = {
  PlanView.TIME: "10 s path",
  PlanView.DISTANCE: "metre path",
}
NOT_AVAILABLE = "not in this model"


class PlanViewToggle(BigMultiToggle):
  """Param ParallaxPlanView. Steps through the views the driving model fills (ParallaxPlanViews, written by modeld at start).
  Greyed out when the model fills fewer than two: the road view then draws its plan as it is."""
  def __init__(self):
    super().__init__("path shown", [PLAN_VIEW_NAMES[view] for view in PlanView],
                     description="The model's path on the road view.\n" +
                                 "10 s path: where it plans to be in the next 10 s.\n" +
                                 "Metre path: the road ahead by distance, also shown when stopped.\n" +
                                 "Both need a model that has them; they become available once it has driven.")
    self.set_enabled(lambda: len(ui_state.parallax_plan_views) > 1)
    self.refresh()

  def refresh(self):
    view = ui_state.parallax_plan_view
    self.set_value(PLAN_VIEW_NAMES[view] if view in ui_state.parallax_plan_views else NOT_AVAILABLE)

  def _handle_mouse_release(self, mouse_pos):
    view = next_view(ui_state.parallax_plan_view, ui_state.parallax_plan_views)
    BigButton._handle_mouse_release(self, mouse_pos)
    ui_state.params.put("ParallaxPlanView", int(view), block=True)
    # the road view picks it up at its next model frame
    ui_state.parallax_plan_view = view
    self.refresh()

  def _draw_content(self, btn_y: float):
    if self.value in self._options:
      super()._draw_content(btn_y)
      return
    # no view: the title and the text, all pills off
    BigButton._draw_content(self, btn_y)
    x = self._rect.x + self._rect.width - self._txt_enabled_toggle.width
    for i in range(len(self._options)):
      self._draw_pill(x, btn_y + 35 * i, False)


class ModelLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    self._plan_view = PlanViewToggle()
    self._blinker_alerts = BigToggle("blinker alerts", "the model asks you to signal or shift to reverse",
                                     initial_state=ui_state.params.get("ParallaxModelRequests", return_default=True),
                                     toggle_callback=lambda checked: ui_state.params.put_bool("ParallaxModelRequests", checked, block=True),
                                     description="An alert with a beep when the model asks you to signal or shift to reverse.\n" +
                                                 "Only models that can ask show it.")
    self._v4 = BigParamControl("V4 model", "ParallaxV4",
                               description="Drive with the V4 model, which does not use Big's plan.\n" +
                                           "Takes effect at the next drive start. Change it with the car off.")
    self._v4.set_enabled(lambda: ui_state.is_offroad())
    # the model driving now, from modeld's last start
    self._model_name = GreyBigButton("driving", "")
    self._model_name.set_visible(lambda: ui_state.parallax_model_name is not None)

    self._scroller.add_widgets([
      self._plan_view,
      self._blinker_alerts,
      self._v4,
      self._model_name,
    ])

    ui_state.add_offroad_transition_callback(self._refresh)

  def show_event(self):
    super().show_event()
    self._refresh()

  def _refresh(self):
    ui_state.update_params()
    self._plan_view.refresh()
    self._blinker_alerts.set_checked(ui_state.params.get("ParallaxModelRequests", return_default=True))
    self._v4.refresh()
    self._model_name.set_value(ui_state.parallax_model_name or "")
