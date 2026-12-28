from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from openpilot.selfdrive.ui.mici.onroad import augmented_road_view as mici
from openpilot.selfdrive.ui.onroad import augmented_road_view as road, cameraview


def check_late_frame(module, start_wide, withdraw=False):
  narrow, wide = module.NARROW_ROAD_CAM, module.WIDE_CAM
  source, target = (wide, narrow) if start_wide else (narrow, wide)
  request_speed = module.ROAD_CAM_MIN_SPEED + 1 if start_wide else module.WIDE_CAM_MAX_SPEED - 1
  car = SimpleNamespace(vEgo=request_speed)
  sm = {"carState": car, "carParams": SimpleNamespace(openpilotLongitudinalControl=True)}

  clients = {stream: Mock() for stream in cameraview.VisionStreamType}
  with patch.object(cameraview, "VisionIpcClient", side_effect=lambda name, stream, **kwargs: clients[stream]), \
       patch.object(cameraview.ui_state, "add_offroad_transition_callback"):
    view = cameraview.CameraView("camerad", source)
  view.available_streams = {narrow, wide}
  active = view.client
  original = view.frame = Mock()
  late = Mock()
  client = clients[target]
  client.recv.side_effect = [None, late]

  def step():
    module.AugmentedRoadView._switch_stream_if_needed(view, sm)
    view._handle_switch()

  step()
  assert view.stream_type == source and view.frame is original

  # The old target is ready, but the current stream is wanted again.
  if withdraw:
    view.available_streams = {narrow}
  else:
    car.vEgo = (module.ROAD_CAM_MIN_SPEED + module.WIDE_CAM_MAX_SPEED) / 2
  step()
  assert view.stream_type == source and view.client is active and view.frame is original
  assert not view._switching and view._target_client is None and view._target_stream_type is None
  client.recv.assert_called_once_with(timeout_ms=0)

  # A fresh request can still reuse the same subscriber.
  view.available_streams = {narrow, wide}
  car.vEgo = request_speed
  step()
  assert view.stream_type == target and view.client is client and view.frame is late


class TestCameraSwitch(TestCase):
  def test_late_frame_in_hysteresis_band(self):
    for module in (road, mici):
      for start_wide in (False, True):
        with self.subTest(layout=module.__name__, start_wide=start_wide):
          check_late_frame(module, start_wide)

  def test_wide_stream_withdrawn(self):
    for module in (road, mici):
      with self.subTest(layout=module.__name__):
        check_late_frame(module, start_wide=False, withdraw=True)
