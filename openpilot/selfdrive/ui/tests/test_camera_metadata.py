from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from openpilot.cereal import log
from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
from openpilot.selfdrive.ui.mici.onroad import augmented_road_view as mici_road, cabin_camera_dialog as mici_cabin
from openpilot.selfdrive.ui.onroad import augmented_road_view as road, cabin_camera_dialog as cabin, driver_state


def check_late_camera_metadata(module):
  # Old logs contain the two messages but neither ID. No new calibration accompanies a later sensor ID.
  sm = Mock()
  messages = {"deviceState": log.DeviceState.new_message(), "narrowRoadCameraState": log.FrameData.new_message(),
              "carState": SimpleNamespace(vEgo=0.)}
  sm.__getitem__ = Mock(side_effect=messages.__getitem__)
  sm.seen = dict.fromkeys(messages, True)
  sm.updated = {"extrinsicsCalibration": False}
  sm.recv_frame = {"extrinsicsCalibration": 0}
  rect = module.rl.Rectangle(0, 0, 536, 240)
  renderer = Mock()
  view = SimpleNamespace(device_camera=None, _matrix_cache_key=None, _cached_matrix=None, _content_rect=rect,
                         stream_type=module.NARROW_ROAD_CAM, view_from_calib=view_frame_from_device_frame,
                         model_renderer=renderer, _model_renderer=renderer)
  with patch.object(module.ui_state, "sm", sm):
    module.AugmentedRoadView._update_calibration(view)
    assert view.device_camera is None
    initial = module.AugmentedRoadView._calc_frame_matrix(view, rect)
    assert np.isfinite(initial).all()

    messages["deviceState"].deviceType = "mici"
    messages["narrowRoadCameraState"].sensor = "os04c10"
    module.AugmentedRoadView._update_calibration(view)
    assert view.device_camera is DEVICE_CAMERAS["mici", "os04c10"]
    updated = module.AugmentedRoadView._calc_frame_matrix(view, rect)
    assert not np.array_equal(initial, updated)
    assert module.AugmentedRoadView._calc_frame_matrix(view, rect) is updated
    assert renderer.set_transform.call_count == 2


def check_face_box_waits_for_coordinates(compact):
  state = log.DriverStateV2.new_message()
  data = state.leftDriverData
  data.faceProb = 1.
  dm = log.DriverMonitoringState.new_message()
  dm.visionPolicyState.faceDetected = True
  dialog = Mock()
  dialog.driver_state_renderer.get_driver_data.return_value = data
  dialog._camera_view._calc_frame_matrix.return_value = np.eye(3)
  draw = mici_cabin.BaseCabinCameraDialog._draw_face_detection if compact else cabin.CabinCameraDialog._draw_face_detection
  rect = cabin.rl.Rectangle(0, 0, 536, 240)
  with patch.object(cabin.ui_state, "sm", {"driverMonitoringState": dm, "driverStateV2": state}), \
       patch.object(mici_cabin, "draw_face_frame") as small_box, patch.object(cabin.rl, "draw_rectangle_rounded_lines_ex") as large_box:
    box = small_box if compact else large_box
    draw(dialog, rect)
    data.facePosition = [0., 0.]
    data.faceOrientationStd = [0.]
    draw(dialog, rect)
    box.assert_not_called()
    data.faceOrientationStd = [0., 0., 0.]
    draw(dialog, rect)
    box.assert_called_once()


class TestCameraMetadata(TestCase):
  def test_compact_camera_metadata(self):
    check_late_camera_metadata(mici_road)

  def test_large_camera_metadata(self):
    check_late_camera_metadata(road)

  def test_compact_face_box(self):
    check_face_box_waits_for_coordinates(compact=True)

  def test_large_face_box(self):
    check_face_box_waits_for_coordinates(compact=False)

  def test_face_icon_waits_for_three_pose_angles(self):
    state = log.DriverStateV2.new_message()
    sm = {"driverMonitoringState": log.DriverMonitoringState.new_message(), "driverStateV2": state,
          "selfdriveState": log.SelfdriveState.new_message()}
    with patch.object(driver_state.ui_state, "sm", sm), patch.object(driver_state.gui_app, "texture"), \
         patch.object(driver_state.ui_state, "received_since_started", return_value=True):
      renderer = driver_state.DriverStateRenderer()
      for angles in ([], [0.1], [0.1, 0.1]):
        state.leftDriverData.faceOrientation = angles
        renderer._update_state()
        assert not renderer.driver_pose_vals.any()
      state.leftDriverData.faceOrientation = [0.1, 0., 0.]
      renderer._update_state()
      assert renderer.driver_pose_vals[0] != 0
