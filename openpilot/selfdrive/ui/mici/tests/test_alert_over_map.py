"""An alert is drawn over the navigation panel, which stays; without navigation it is drawn in the camera area as before"""
from unittest.mock import MagicMock, patch

import raylib_nb as raylib

from openpilot.selfdrive.ui.mici.onroad import SIDE_PANEL_WIDTH, augmented_road_view as arv


def draw(navigation, alert, reality_view=False):
  """the calls to the navigation panel, the winding road sign (with a Reality View) and the alert in their order: (name, x, width)"""
  view = arv.AugmentedRoadView.__new__(arv.AugmentedRoadView)
  rect = raylib.Rectangle(0, 0, 536, 240)
  calls = []
  for name in ('_model_renderer', '_hud_renderer', '_long_indicator', '_driver_state_renderer', '_confidence_ball', '_curve_speed_icon', '_map_pin',
               '_bookmark_icon', '_status', '_fade_texture', '_navigation', '_alert_renderer', '_switch_stream_if_needed', '_update_calibration',
               '_render_left_panel'):
    setattr(view, name, MagicMock())
  view._rect, view.available_streams, view._clients = rect, set(), {}
  view._reality_view = MagicMock(ready=reality_view)
  if reality_view:
    view._curve_speed_icon.render.side_effect = lambda r: calls.append(('sign', r.x, r.width))
  view._navigation.render.side_effect = lambda r: calls.append(('map', r.x, r.width))
  view._alert_renderer.render.side_effect = lambda r: calls.append(('alert', r.x, r.width))
  view._alert_renderer.will_render.return_value = (alert, alert is None)
  rl = MagicMock(Rectangle=raylib.Rectangle)
  ui_state = MagicMock(started=True, navigation_enabled=navigation, nav_destination_set=navigation, nav_roads_only=False)
  with patch.object(arv, 'rl', rl), patch.object(arv, 'ui_state', ui_state), patch.object(arv.CameraView, '_render'):
    view._render(rect)
  view._curve_speed_icon.set_can_draw.assert_called_once_with(alert is None)
  return calls, view._alert_renderer.set_background_rect.call_args.args[0]


def test_alert_over_map():
  alert = MagicMock(alert_type='steerSaturated/warning')
  for shown in (None, alert):
    calls, background = draw(True, shown)
    assert calls == [('map', 536 - arv.PANEL_WIDTH, arv.PANEL_WIDTH), ('alert', SIDE_PANEL_WIDTH, 536 - SIDE_PANEL_WIDTH)]
    assert (background.x, background.width) == (0, 536)
    assert draw(False, shown) == ([('alert', SIDE_PANEL_WIDTH, 536 - SIDE_PANEL_WIDTH)], None)


def test_reality_view():
  text = ('alert', SIDE_PANEL_WIDTH, 536 - SIDE_PANEL_WIDTH)
  for shown in (None, MagicMock(alert_type='steerSaturated/warning')):
    calls, background = draw(True, shown, True)
    assert calls == [('map', 536 - arv.VIEW_MAP_SIZE, arv.VIEW_MAP_SIZE), ('sign', 0, 536 - arv.VIEW_MAP_SIZE), text]
    assert background.width == 536
    assert draw(False, shown, True)[0] == [('sign', 0, 536), text]
