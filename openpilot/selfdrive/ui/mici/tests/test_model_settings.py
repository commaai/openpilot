"""The model selector picks the driving model (V4 or own vision, ParallaxOwnVisionSteer) and follows the stock restart toggles (onroad
cycle request, greyed out while engaged); the other rows change live. The path row uses the views of the V4 head, also offroad."""
import multiprocessing
import os
import time


def toggle_checks():
  os.environ["OFFSCREEN"] = "1"
  # no auto scale: after its probe window, the test window often crashes at init in a spawned process
  os.environ["SCALE"] = "1.0"
  import raylib_nb as rl
  from openpilot.common.prefix import OpenpilotPrefix
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.system.ui.lib.application import gui_app, MouseEvent, MousePos
    from openpilot.selfdrive.modeld.parallax.heads import v4
    from openpilot.selfdrive.modeld.parallax.plan_view import PlanView, head_views
    from openpilot.selfdrive.ui.ui_state import UIState, ui_state
    from openpilot.selfdrive.ui.mici.layouts.settings.model import OWN_VISION, PLAN_VIEW_NAMES, ModelLayoutMici, selected_views

    gui_app.init_window("model settings test")
    frames = gui_app.render()
    params = ui_state.params
    engaged = {"on": False}
    UIState.engaged = property(lambda self: self.started and engaged["on"])

    def show(widget) -> rl.Rectangle:
      rect = rl.Rectangle(60, 30, widget.rect.width, widget.rect.height)
      next(frames)
      widget.render(rect)
      return rect

    def tap(widget):
      # a real touch through the widget's input handling, so a greyed out row ignores it
      rect = show(widget)
      position = MousePos(rect.x + rect.width / 2, rect.y + rect.height / 2)
      for pressed, released, down in ((True, False, True), (False, True, False)):
        with gui_app._mouse._lock:
          gui_app._mouse._events.append(MouseEvent(position, 0, pressed, released, down, time.monotonic()))
        next(frames)
        widget.render(rect)

    # the V4 head's views come from its weights, by the runner's rule
    assert selected_views() == head_views(v4.V4Head()) == {PlanView.TIME, PlanView.DISTANCE}

    def cycle_requested() -> bool:
      # restart_needed_callback writes the request without block
      deadline = time.monotonic() + 1.0
      while not params.get_bool("OnroadCycleRequested") and time.monotonic() < deadline:
        time.sleep(0.01)
      return params.get_bool("OnroadCycleRequested")

    # the live rows write without block: a blocking write waits for an fsync on the UI thread, which takes seconds under disk load
    live_keys = ("ParallaxPlanView", "ParallaxScene", "ParallaxModelRequests", "ParallaxLaneAssist")
    blocking_writes = []
    put, put_bool = params.put, params.put_bool

    def put_spy(key, dat, block=False):
      if block and key in live_keys:
        blocking_writes.append(key)
      put(key, dat, block)

    def put_bool_spy(key, val, block=False):
      if block and key in live_keys:
        blocking_writes.append(key)
      put_bool(key, val, block)

    params.put, params.put_bool = put_spy, put_bool_spy

    def written(key, value) -> bool:
      # the write thread persists it soon after the tap
      deadline = time.monotonic() + 1.0
      while params.get(key, return_default=True) != value and time.monotonic() < deadline:
        time.sleep(0.01)
      return params.get(key, return_default=True) == value

    layout = ModelLayoutMici()
    layout.set_rect(rl.Rectangle(0, 0, gui_app.width, gui_app.height))
    model_row, plan_row, scene_row = layout._model, layout._plan_view, layout._scene

    # offroad, the name of the last drive left over: the selector shows V4 (the default) and a tap picks own vision, then V4 again
    ui_state.started = False
    ui_state.parallax_model_name = v4.NAME
    layout.show_event()
    assert model_row.enabled and model_row.value == v4.NAME and not params.get_bool("ParallaxOwnVisionSteer")
    tap(model_row)
    assert model_row.value == OWN_VISION and written("ParallaxOwnVisionSteer", True)
    tap(model_row)
    assert model_row.value == v4.NAME and written("ParallaxOwnVisionSteer", False)
    show(plan_row)
    assert plan_row.enabled and plan_row.value == PLAN_VIEW_NAMES[ui_state.parallax_plan_view]
    tap(plan_row)
    assert ui_state.parallax_plan_view == PlanView.DISTANCE and written("ParallaxPlanView", PlanView.DISTANCE)
    # offroad nothing says driving now
    layout._update_state()
    assert not layout._model_name.is_visible

    # onroad, not engaged: a tap writes the choice and requests the onroad cycle, like the stock restart toggles. The name as modeld
    # writes it: show_event read the params, which have no name without modeld
    ui_state.started = True
    ui_state.parallax_model_name = v4.NAME
    layout._update_state()
    assert layout._model_name.is_visible and layout._model_name.value == v4.NAME
    params.remove("OnroadCycleRequested")
    assert model_row.enabled
    tap(model_row)
    assert model_row.value == OWN_VISION and written("ParallaxOwnVisionSteer", True) and cycle_requested()
    params.remove("OnroadCycleRequested")
    tap(model_row)
    assert model_row.value == v4.NAME and written("ParallaxOwnVisionSteer", False) and cycle_requested()

    # engaged: the selector is greyed out and ignores a tap; the live rows still change
    engaged["on"] = True
    params.remove("OnroadCycleRequested")
    assert not model_row.enabled
    tap(model_row)
    assert model_row.value == v4.NAME and not params.get_bool("ParallaxOwnVisionSteer") and not cycle_requested()
    scene = params.get("ParallaxScene", return_default=True)
    tap(scene_row)
    assert ui_state.parallax_scene == (not scene) and written("ParallaxScene", not scene)
    tap(plan_row)
    assert written("ParallaxPlanView", PlanView.TIME)
    requests = params.get("ParallaxModelRequests", return_default=True)
    tap(layout._blinker_alerts)
    assert written("ParallaxModelRequests", not requests)
    # the lane centering switch is live too (modeld reads it about once a second): on by default, a tap turns it off and on
    assert params.get("ParallaxLaneAssist", return_default=True)
    tap(layout._lane_assist)
    assert written("ParallaxLaneAssist", False)
    tap(layout._lane_assist)
    assert written("ParallaxLaneAssist", True)
    # while an own-vision head drives the switch works the same
    ui_state.parallax_own_vision = True
    layout._update_state()
    assert layout._lane_assist.enabled
    tap(layout._lane_assist)
    assert written("ParallaxLaneAssist", False)
    tap(layout._lane_assist)
    assert written("ParallaxLaneAssist", True)
    assert blocking_writes == []
    gui_app.close()


def test_model_toggles():
  process = multiprocessing.get_context("spawn").Process(target=toggle_checks)
  process.start()
  process.join(120)
  assert process.exitcode == 0
