"""The navigation panel keeps its last picture over a short gap, and shows the route in another color while the model does not read the map"""
import zlib
from unittest.mock import MagicMock, patch

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.ui.mici.onroad import navigation


def update(panel, now, valid, layers=None, roads_only=False):
  """(is there a picture to draw, the color of the route in the picture that just came)"""
  msg = messaging.new_message('navModelInput', valid=valid)
  msg.navModelInput.roadsOnly = roads_only
  if layers is not None:
    msg.navModelInput.picture = zlib.compress(layers.tobytes())
  sm = MagicMock(updated={'navModelInput': True}, valid={'navModelInput': valid})
  sm.__getitem__.return_value = msg.as_reader().navModelInput
  rl = MagicMock()  # no window
  rl.get_time.return_value = now
  with patch.object(navigation, 'rl', rl), patch.object(navigation.ui_state, 'sm', sm):
    panel._update_model_map()
    return panel.model_map_ready, tuple(rl.update_texture.call_args.args[1][100, 100].tolist()) if layers is not None else None


def test_navigation_panel():
  layers = np.zeros((3, navigation.PX, navigation.PX), np.uint8)
  layers[1, 100, 100] = 255
  with patch.object(navigation, 'UnifiedLabel'):
    panel = navigation.NavigationPanel()
  assert update(panel, 10., False) == (False, None)
  assert update(panel, 11., True, layers) == (True, navigation.MODEL_ROUTE)
  assert update(panel, 14., False) == (True, None)  # a new route: its map is not there yet
  assert update(panel, 15., False, layers) == (True, navigation.SCREEN_ROUTE)  # off the route
  assert update(panel, 16., True, layers, roads_only=True) == (True, navigation.SCREEN_ROUTE)
  assert update(panel, 19., False) == (True, None)
  assert update(panel, 21., False) == (False, None)


def test_distance():
  for metric, meters, text in ((True, 994, '990 m'), (True, 1000, '1.0 km'), (True, 99940, '99.9 km'), (True, 99960, '100 km'), (True, 440300, '440 km'),
                               (False, 100, '350 ft'), (False, 1609.344, '1.0 mi'), (False, 200000, '124 mi')):
    with patch.object(navigation.ui_state, 'is_metric', metric):
      assert navigation.format_distance(meters) == text


def test_time_left():
  with patch.object(navigation.ui_state, 'is_metric', True):
    for seconds, meters, letters, text in ((720, 8500, 15, '12 min / 8.5 km'), (720, 8500, 12, '12 min'), (15900, 440300, 12, '4 h 25 min'),
                                           (10, 0, 12, '1 min / 0 m')):
      assert navigation.format_left(seconds, meters, lambda t, letters=letters: len(t) <= letters) == text
