import numpy as np
import raylib_nb as rl
from collections.abc import Callable
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.selfdrive.ui.mici.onroad import SIDE_PANEL_WIDTH
from openpilot.selfdrive.ui.mici.onroad.alert_renderer import AlertRenderer
from openpilot.selfdrive.ui.mici.onroad.driver_state import DriverStateRenderer
from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
from openpilot.selfdrive.ui.mici.onroad.hud_renderer import HudRenderer
from openpilot.selfdrive.ui.mici.onroad.long_indicator import LongIndicator
from openpilot.selfdrive.ui.mici.onroad.map_pin import MapPin
from openpilot.selfdrive.ui.mici.onroad.model_renderer import ModelRenderer
from openpilot.selfdrive.ui.mici.onroad.navigation import NavigationPanel, PANEL_WIDTH, VIEW_MAP_SIZE
from openpilot.selfdrive.ui.mici.onroad.confidence_ball import ConfidenceBall
from openpilot.selfdrive.ui.mici.onroad.reality_view import EDGE, RealityView
from openpilot.selfdrive.ui.mici.onroad.cameraview import CameraView
from openpilot.selfdrive.ui.mici.onroad.curve_speed_icon import CurveSpeedIcon
from openpilot.system.ui.lib.application import FontWeight, gui_app, MousePos, MouseEvent, TextAlignment, TextAlignmentVertical
from openpilot.system.ui.widgets.label import UnifiedLabel
from openpilot.system.ui.widgets import Widget
from openpilot.common.filter_simple import BounceFilter, FirstOrderFilter
from openpilot.common.transformations.camera import DEVICE_CAMERAS, DeviceCameraConfig, view_frame_from_device_frame
from openpilot.common.transformations.orientation import rot_from_euler
from enum import IntEnum

OpState = log.SelfdriveState.OpenpilotState
CALIBRATED = log.ExtrinsicsCalibration.Status.calibrated
NARROW_ROAD_CAM = VisionStreamType.VISION_STREAM_NARROW_ROAD
WIDE_CAM = VisionStreamType.VISION_STREAM_WIDE_ROAD
VisualAlert = car.CarControl.HUDControl.VisualAlert
DM_ALERTS = ('driverDistracted2', 'driverDistracted3')
UNCOLORED_ALERTS = ('brakeHold', 'resumeRequired', 'laneChangeBlocked', 'driverUnresponsive1', 'driverUnresponsive2', 'driverUnresponsive3')
DEFAULT_DEVICE_CAMERA = DEVICE_CAMERAS["tici", "ar0231"]


class BookmarkState(IntEnum):
  HIDDEN = 0
  DRAGGING = 1
  TRIGGERED = 2

WIDE_CAM_MAX_SPEED = 5.0  # m/s (11 mph)
ROAD_CAM_MIN_SPEED = 10.0  # m/s (22 mph)

CAM_Y_OFFSET = 20
LEFT_COLUMN_WIDTH = 92


class BookmarkIcon(Widget):
  PEEK_THRESHOLD = 150 # If icon peeks out this much, snap it fully visible
  FULL_VISIBLE_OFFSET = 200  # How far onscreen when fully visible
  HIDDEN_OFFSET = -50  # How far offscreen when hidden

  def __init__(self, bookmark_callback):
    super().__init__()
    self._bookmark_callback = bookmark_callback
    self._icon = gui_app.texture("icons_mici/onroad/bookmark.png", 180, 180)
    self._filled_icon = gui_app.texture("icons_mici/onroad/bookmark_fill.png", 180, 180)
    self._offset_filter = BounceFilter(0.0, 0.1, 1 / gui_app.target_fps)
    self._active_alpha = FirstOrderFilter(0.0, 0.1, 1 / gui_app.target_fps)

    # State
    self._interacting = False
    self._state = BookmarkState.HIDDEN
    self._swipe_start_x = 0.0
    self._swipe_current_x = 0.0
    self._is_swiping = False
    self._is_swiping_left: bool = False
    self._triggered_time: float = 0.0
    self._triggered_duration = 1.5
    self._swipe_expired = False
    self._from_edge = False

  def set_from_edge(self, from_edge: bool):
    """Only swipes that start at the right edge of the screen: the others are the Reality View's"""
    self._from_edge = from_edge

  def is_swiping_left(self) -> bool:
    """Check if currently swiping left (for scroller to disable)."""
    return self._is_swiping_left

  def interacting(self):
    interacting, self._interacting = self._interacting, False
    return interacting

  def _update_state(self):
    if self._state == BookmarkState.TRIGGERED and rl.get_time() - self._triggered_time >= self._triggered_duration:
      self._state = BookmarkState.HIDDEN
      self._swipe_expired = self._is_swiping

    swipe_offset = self._swipe_start_x - self._swipe_current_x
    armed = self._state == BookmarkState.DRAGGING and swipe_offset > self.PEEK_THRESHOLD
    if self._state == BookmarkState.DRAGGING:
      # Snap to the released position when armed, while allowing further dragging or cancellation.
      if armed:
        swipe_offset += self.FULL_VISIBLE_OFFSET - self.PEEK_THRESHOLD
      swipe_offset = min(swipe_offset, self.FULL_VISIBLE_OFFSET + 50)
      self._offset_filter.update(swipe_offset)

    elif self._state == BookmarkState.TRIGGERED:
      # Let another left swipe move the same bookmark.
      offset = self.FULL_VISIBLE_OFFSET
      if self._is_swiping and self._is_swiping_left:
        offset += min(swipe_offset, 50)
      self._offset_filter.update(offset)

    elif self._state == BookmarkState.HIDDEN:
      self._offset_filter.update(self.HIDDEN_OFFSET)

      if self._offset_filter.x < 1e-3:
        self._interacting = False

    self._active_alpha.update(float(armed or self._state == BookmarkState.TRIGGERED))

  def _handle_mouse_event(self, mouse_event: MouseEvent):
    if not ui_state.started:
      return

    if mouse_event.left_pressed:
      if self._from_edge and mouse_event.pos.x < self._rect.x + self._rect.width - EDGE:
        self._is_swiping = self._is_swiping_left = False
        return

      if self._state == BookmarkState.TRIGGERED:
        self._triggered_time = rl.get_time()
        self._triggered_duration = 0.5

      # Store relative position within widget
      self._swipe_start_x = mouse_event.pos.x
      self._swipe_current_x = mouse_event.pos.x
      self._is_swiping = True
      self._is_swiping_left = False
      self._swipe_expired = False

    elif mouse_event.left_down and self._is_swiping:
      self._swipe_current_x = mouse_event.pos.x
      swipe_offset = self._swipe_start_x - self._swipe_current_x
      self._is_swiping_left = swipe_offset > 0
      if self._is_swiping_left:
        self._interacting = True
        if self._state == BookmarkState.HIDDEN and not self._swipe_expired:
          self._state = BookmarkState.DRAGGING

    elif mouse_event.left_released:
      if self._is_swiping and self._state == BookmarkState.DRAGGING:
        swipe_distance = self._swipe_start_x - self._swipe_current_x

        # If peeking past threshold, transition to animating to fully visible and bookmark
        if swipe_distance > self.PEEK_THRESHOLD:
          self._state = BookmarkState.TRIGGERED
          self._triggered_time = rl.get_time()
          self._triggered_duration = 1.5
          self._bookmark_callback()
        else:
          # Otherwise, transition back to hidden
          self._state = BookmarkState.HIDDEN

      # Reset swipe state
      self._is_swiping = False
      self._is_swiping_left = False

  def _render(self, _):
    """Render the bookmark icon."""
    if self._offset_filter.x > 0:
      icon_x = self.rect.x + self.rect.width - round(self._offset_filter.x)
      icon_y = self.rect.y + (self.rect.height - self._icon.height) / 2  # Vertically centered
      for icon, alpha in ((self._icon, 1.0 - self._active_alpha.x), (self._filled_icon, self._active_alpha.x)):
        rl.draw_texture_ex(icon, rl.Vector2(icon_x, icon_y), 0.0, 1.0, rl.Color(255, 255, 255, round(255 * alpha)))


class AugmentedRoadView(CameraView):
  def __init__(self, bookmark_callback=None, stream_type: VisionStreamType = VisionStreamType.VISION_STREAM_NARROW_ROAD):
    super().__init__("camerad", stream_type)
    self._bookmark_callback = bookmark_callback
    self._set_placeholder_color(rl.BLACK)

    self.device_camera: DeviceCameraConfig | None = None
    self.view_from_calib = view_frame_from_device_frame.copy()
    self.view_from_wide_calib = view_frame_from_device_frame.copy()

    self._matrix_cache_key: tuple | None = None
    self._cached_matrix: np.ndarray | None = None
    self._content_rect = rl.Rectangle()
    self._last_click_time = 0.0

    # Bookmark icon with swipe gesture
    self._bookmark_icon = BookmarkIcon(bookmark_callback)

    self._reality_view = RealityView()
    self._reality_view_shown = False
    self._navigation = NavigationPanel()
    self._navigation_shown = False
    self._navigation_click_callback: Callable[[], None] | None = None
    self._map_pin = MapPin()
    self._model_renderer = ModelRenderer()
    self._hud_renderer = HudRenderer()
    self._long_indicator = LongIndicator()
    self._curve_speed_icon = CurveSpeedIcon()
    self._alert_renderer = AlertRenderer()
    self._driver_state_renderer = DriverStateRenderer(background=False)
    self._status = StatusFade(0.1)
    self._confidence_ball = ConfidenceBall()
    self._offroad_label = UnifiedLabel("start the car", 46, FontWeight.DISPLAY,
                                       text_color=rl.Color(255, 255, 255, 255),
                                       alignment=TextAlignment.LEFT,
                                       alignment_vertical=TextAlignmentVertical.TOP)
    self._offroad_sublabel = UnifiedLabel("to use openpilot", 40, FontWeight.ROMAN,
                                          text_color=rl.Color(255, 255, 255, int(255 * 0.65)),
                                          alignment=TextAlignment.LEFT)

    self._fade_texture = gui_app.texture("icons_mici/onroad/onroad_fade.png")

  def is_swiping_left(self) -> bool:
    """Check if currently swiping left (for scroller to disable)."""
    return self._bookmark_icon.is_swiping_left()

  def is_swiping_view(self) -> bool:
    """Check if a finger turns the Reality View (for scroller to disable)."""
    return self._reality_view.swiping

  def set_navigation_click_callback(self, callback: Callable[[], None]):
    self._navigation_click_callback = callback

  def _update_state(self):
    super()._update_state()

    # update offroad label
    if ui_state.panda_type == log.PandaState.PandaType.unknown:
      self._offroad_label.set_text("openpilot starting")
      self._offroad_label.set_font_size(46)
      self._offroad_sublabel.set_text("system booting")
    elif ui_state.ignition and not ui_state.started:
      self._offroad_label.set_text("openpilot can't start")
      self._offroad_label.set_font_size(46)
      self._offroad_sublabel.set_text("check alerts")
    else:
      self._offroad_label.set_text("start the car")
      self._offroad_label.set_font_size(46)
      self._offroad_sublabel.set_text("to use openpilot")

  def _handle_mouse_event(self, mouse_event: MouseEvent):
    super()._handle_mouse_event(mouse_event)
    if not self._reality_view_shown:
      self._reality_view.touched_without_view(mouse_event)

  def _handle_mouse_release(self, mouse_pos: MousePos):
    # Don't trigger click callback if bookmark was triggered
    if self._bookmark_icon.interacting() or self._reality_view.swiped:
      return
    map_left = self._rect.x + self._rect.width - VIEW_MAP_SIZE if self._reality_view_shown else self._content_rect.x + self._content_rect.width
    on_map = self._navigation_shown and mouse_pos.x >= map_left
    if on_map and self._navigation_click_callback is not None:
      self._navigation_click_callback()
    else:
      super()._handle_mouse_release(mouse_pos)

  def _render(self, rect: rl.Rectangle):
    # Offroad shows the side panel in its disengaged state with text in the camera area
    if not ui_state.started:
      self._reality_view_shown = False
      rl.draw_rectangle_rec(self.rect, rl.BLACK)
      self._render_offroad_text(rl.Rectangle(self.rect.x + SIDE_PANEL_WIDTH, self.rect.y, self.rect.width - SIDE_PANEL_WIDTH, self.rect.height))
      self._hud_renderer.set_wheel_critical_icon(False)
      self._driver_state_renderer.set_warning(False)
      self._render_left_panel(False)
      return

    self._switch_stream_if_needed(ui_state.sm)

    # Update calibration before rendering
    self._update_calibration()

    alert_to_render, not_animating_out = self._alert_renderer.will_render()
    show_navigation = ui_state.navigation_enabled and (ui_state.nav_destination_set or ui_state.nav_roads_only)
    self._navigation_shown = show_navigation

    self._reality_view_shown = self._reality_view.ready
    self._bookmark_icon.set_from_edge(self._reality_view_shown)
    self._navigation.set_over_view(self._reality_view_shown)
    if self._reality_view_shown:
      self._render_reality_view(alert_to_render, show_navigation)
      return

    # Create inner content area with border padding. Without navigation, the black side panel is on the left
    side_panel = 0 if show_navigation else SIDE_PANEL_WIDTH
    self._content_rect = rl.Rectangle(
      self.rect.x + side_panel,
      self.rect.y,
      self.rect.width - (PANEL_WIDTH if show_navigation else SIDE_PANEL_WIDTH),
      self.rect.height,
    )

    # Enable scissor mode to clip all rendering within content rectangle boundaries
    # This creates a rendering viewport that prevents graphics from drawing outside the border
    rl.begin_scissor_mode(
      int(self._content_rect.x),
      int(self._content_rect.y),
      int(self._content_rect.width),
      int(self._content_rect.height)
    )

    # Render the base camera view
    super()._render(self._content_rect)

    # Draw all UI overlays
    self._model_renderer.render(self._content_rect)

    # Fade out bottom of overlays for looks
    rl.draw_texture_ex(self._fade_texture, rl.Vector2(self._content_rect.x, self._content_rect.y), 0.0, 1.0, rl.WHITE)

    self._hud_renderer.set_can_draw_top_icons(alert_to_render is None)
    self._hud_renderer.set_wheel_over_camera(show_navigation)
    # critical alerts show a warning icon where the torque bar is
    self._hud_renderer.set_torque_bar_hidden(alert_to_render is not None and alert_to_render.status == log.SelfdriveState.AlertStatus.critical)
    showing = alert_to_render is not None and not not_animating_out
    event = alert_to_render.alert_type.split('/')[0] if showing else ''
    # with navigation the icons are on the alert's own color, where orange can't be seen: they stay white or green
    warning = showing and not show_navigation and event not in UNCOLORED_ALERTS and \
              (alert_to_render.status != log.SelfdriveState.AlertStatus.normal or alert_to_render.visual_alert == VisualAlert.steerRequired)
    self._hud_renderer.set_wheel_critical_icon(warning and event not in DM_ALERTS)
    self._driver_state_renderer.set_warning(warning and event in DM_ALERTS and (ui_state.status != UIStatus.DISENGAGED or ui_state.always_on_dm))
    if not show_navigation:
      self._alert_renderer.set_background_rect(None)
      self._alert_renderer.render(self._content_rect)
    self._hud_renderer.render(self._content_rect)

    self._confidence_ball.set_hidden(show_navigation or (alert_to_render is not None and not not_animating_out))
    self._confidence_ball.render(self._content_rect)

    # left of the confidence ball, which is not drawn beside the map
    self._curve_speed_icon.set_can_draw(alert_to_render is None)
    self._curve_speed_icon.render(rl.Rectangle(self._content_rect.x, self._content_rect.y,
                                               self._content_rect.width - (0 if show_navigation else SIDE_PANEL_WIDTH), self._content_rect.height))

    # Draw fake rounded border
    rl.draw_rectangle_rounded_lines_ex(self._content_rect, 0.2 * 1.02, 10, 50, rl.BLACK)

    # End clipping region
    rl.end_scissor_mode()

    # Custom UI extension point - add custom overlays here
    # Use self._content_rect for positioning within camera bounds
    if show_navigation:
      self._navigation.render(rl.Rectangle(self._content_rect.x + self._content_rect.width, self.rect.y, PANEL_WIDTH, self.rect.height))
      # alerts go over the camera and the map, with the text in the same place as without the map
      self._alert_renderer.set_background_rect(self.rect)
      self._alert_renderer.render(rl.Rectangle(self.rect.x + SIDE_PANEL_WIDTH, self.rect.y, self.rect.width - SIDE_PANEL_WIDTH, self.rect.height))

    self._render_left_panel(show_navigation)

    self._bookmark_icon.render(self.rect)

  def _render_reality_view(self, alert, show_navigation: bool):
    """The whole screen is the view, with the map on its right side"""
    self._content_rect = self.rect
    rl.begin_scissor_mode(int(self.rect.x), int(self.rect.y), int(self.rect.width), int(self.rect.height))
    self._reality_view.render(self.rect)
    if show_navigation:
      self._navigation.render(rl.Rectangle(self.rect.x + self.rect.width - VIEW_MAP_SIZE, self.rect.y, VIEW_MAP_SIZE, self.rect.height))

    self._curve_speed_icon.set_can_draw(alert is None)
    self._curve_speed_icon.render(rl.Rectangle(self.rect.x, self.rect.y, self.rect.width - (VIEW_MAP_SIZE if show_navigation else 0), self.rect.height))

    self._hud_renderer.set_can_draw_top_icons(alert is None)
    self._hud_renderer.set_wheel_over_camera(True)
    self._hud_renderer.set_wheel_critical_icon(False)
    self._driver_state_renderer.set_warning(False)
    self._hud_renderer.set_torque_bar_hidden(alert is not None and alert.status == log.SelfdriveState.AlertStatus.critical)
    # the steering bar stays left of the map, whose lowest line has the time left
    self._hud_renderer.render(rl.Rectangle(self.rect.x, self.rect.y, self.rect.width - (VIEW_MAP_SIZE if show_navigation else 0), self.rect.height))

    self._alert_renderer.set_background_rect(self.rect)
    self._alert_renderer.render(rl.Rectangle(self.rect.x + SIDE_PANEL_WIDTH, self.rect.y, self.rect.width - SIDE_PANEL_WIDTH, self.rect.height))

    # the driver's face, the longitudinal indicator and the steering wheel as over the camera with the map
    self._model_renderer.update_has_lead()
    self._render_left_panel(True)
    rl.end_scissor_mode()

    self._bookmark_icon.render(self.rect)

  def _render_offroad_text(self, rect: rl.Rectangle):
    rect = rl.Rectangle(rect.x + 8, rect.y + 8, rect.width - 16, rect.height - 16)
    if not self._offroad_sublabel.text:
      self._offroad_label.render(rect)
      return
    gap = 8
    label_h = self._offroad_label.get_content_height(int(rect.width))
    sub_h = self._offroad_sublabel.get_content_height(int(rect.width))
    y = rect.y
    self._offroad_label.render(rl.Rectangle(rect.x, y, rect.width, label_h))
    self._offroad_sublabel.render(rl.Rectangle(rect.x, y + label_h + gap, rect.width, sub_h))

  def _render_left_panel(self, show_navigation: bool):
    # DMoji, longitudinal indicator, and steering wheel are centered in the black side panel on the left,
    # or in a column along the left edge of the camera when navigation takes the side panel, and of the Reality View
    left_rect = rl.Rectangle(self._rect.x, self._rect.y, SIDE_PANEL_WIDTH, self._rect.height)
    if show_navigation:
      left_rect = rl.Rectangle(self._content_rect.x, self._content_rect.y, LEFT_COLUMN_WIDTH, self._content_rect.height)

    # Grey out DMoji when disengaged unless AlwaysOnDM is enabled. In the side panel nothing overlaps it, otherwise it hides under the set speed
    self._driver_state_renderer.set_should_draw(not show_navigation or not self._hud_renderer.drawing_top_icons())
    self._driver_state_renderer.set_dimmed(1.0 if not ui_state.started else 0.0 if ui_state.always_on_dm else self._status.weight(UIStatus.DISENGAGED))
    self._driver_state_renderer.set_show_under_alerts(True)
    # the 52px cone is centered 36px from the top left
    dm_size = self._driver_state_renderer.rect.width
    self._driver_state_renderer.set_position(left_rect.x + (left_rect.width - dm_size) / 2, left_rect.y + 36 - dm_size / 2)
    self._driver_state_renderer.render()
    self._long_indicator.set_should_draw(not show_navigation or not self._hud_renderer.drawing_top_icons())
    self._long_indicator.set_has_lead(ui_state.started and self._model_renderer.has_lead)
    self._long_indicator.render(left_rect)
    self._hud_renderer.render_steering_wheel(left_rect)
    if ui_state.started and ui_state.navigation_enabled:
      self._map_pin.render(left_rect)

  def close(self):
    self._navigation.close()
    super().close()

  def _switch_stream_if_needed(self, sm):
    if sm['carParams'].openpilotLongitudinalControl and WIDE_CAM in self.available_streams:
      v_ego = sm['carState'].vEgo
      if v_ego < WIDE_CAM_MAX_SPEED:
        target = WIDE_CAM
      elif v_ego > ROAD_CAM_MIN_SPEED:
        target = NARROW_ROAD_CAM
      else:
        # Hysteresis zone - keep current stream
        target = self.stream_type
    else:
      target = NARROW_ROAD_CAM

    if self.stream_type != target:
      self.switch_stream(target)

  def _update_calibration(self):
    # Update device camera if not already set
    sm = ui_state.sm
    if not self.device_camera and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
      self.device_camera = DEVICE_CAMERAS[(str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]

    # Check if camera calibration data is available and valid
    if not (sm.updated["extrinsicsCalibration"] and sm.valid['extrinsicsCalibration']):
      return

    calib = sm['extrinsicsCalibration']
    if len(calib.rpyCalib) != 3 or calib.calStatus != CALIBRATED:
      return

    # Update view_from_calib matrix
    device_from_calib = rot_from_euler(calib.rpyCalib)
    self.view_from_calib = view_frame_from_device_frame @ device_from_calib

    # Update wide calibration if available
    if hasattr(calib, 'wideFromDeviceEuler') and len(calib.wideFromDeviceEuler) == 3:
      wide_from_device = rot_from_euler(calib.wideFromDeviceEuler)
      self.view_from_wide_calib = view_frame_from_device_frame @ wide_from_device @ device_from_calib

  def _calc_frame_matrix(self, rect: rl.Rectangle) -> np.ndarray:
    cache_key = (
      ui_state.sm.recv_frame['extrinsicsCalibration'],
      int(self._content_rect.width),
      int(self._content_rect.height),
      self.stream_type,
      round(ui_state.sm['carState'].vEgo, 1),
    )

    if cache_key == self._matrix_cache_key and self._cached_matrix is not None:
      return self._cached_matrix

    # Get camera configuration
    device_camera = self.device_camera or DEFAULT_DEVICE_CAMERA
    is_wide_camera = self.stream_type == WIDE_CAM
    intrinsic = device_camera.wide_road.intrinsics if is_wide_camera else device_camera.narrow_road.intrinsics
    calibration = self.view_from_wide_calib if is_wide_camera else self.view_from_calib
    if is_wide_camera:
      zoom = 0.7 * 1.5
    else:
      zoom = np.interp(ui_state.sm['carState'].vEgo, [10, 30], [0.8, 1.0])

    # Calculate transforms for vanishing point
    inf_point = np.array([1000.0, 0.0, 0.0])
    calib_transform = intrinsic @ calibration
    kep = calib_transform @ inf_point

    # Calculate center points and dimensions
    w, h = self._content_rect.width, self._content_rect.height
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]

    # Ensure zoom views the whole area
    zoom = max(zoom, w / (2 * cx), h / (2 * cy))

    # Calculate max allowed offsets with margins
    margin = 5
    max_x_offset = max(0.0, cx * zoom - w / 2 - margin)
    max_y_offset = max(0.0, cy * zoom - h / 2 - margin)

    # Calculate and clamp offsets to prevent out-of-bounds issues
    try:
      if abs(kep[2]) > 1e-6:
        x_offset = np.clip((kep[0] / kep[2] - cx) * zoom, -max_x_offset, max_x_offset)
        y_offset = np.clip((kep[1] / kep[2] - cy) * zoom + CAM_Y_OFFSET, -max_y_offset, max_y_offset)
      else:
        x_offset, y_offset = 0, 0
    except (ZeroDivisionError, OverflowError):
      x_offset, y_offset = 0, 0

    # Cache the computed transformation matrix to avoid recalculations
    self._matrix_cache_key = cache_key
    self._cached_matrix = np.array([
      [zoom * 2 * cx / w, 0, -x_offset / w * 2],
      [0, zoom * 2 * cy / h, -y_offset / h * 2],
      [0, 0, 1.0]
    ])

    # built without rect.x/y so cache stays hot during scroll. ModelRenderer adds offset at draw time
    video_transform = np.array([
      [zoom, 0.0, (w / 2 - x_offset) - (cx * zoom)],
      [0.0, zoom, (h / 2 - y_offset) - (cy * zoom)],
      [0.0, 0.0, 1.0]
    ])
    self._model_renderer.set_transform(video_transform @ calib_transform)

    return self._cached_matrix


if __name__ == "__main__":
  gui_app.init_window("OnRoad Camera View")
  road_camera_view = AugmentedRoadView(lambda: None, stream_type=NARROW_ROAD_CAM)
  print("***press space to switch camera view***")
  try:
    for _ in gui_app.render():
      ui_state.update()
      if rl.is_key_released(rl.KeyboardKey.KEY_SPACE):
        if WIDE_CAM in road_camera_view.available_streams:
          stream = NARROW_ROAD_CAM if road_camera_view.stream_type == WIDE_CAM else WIDE_CAM
          road_camera_view.switch_stream(stream)
      road_camera_view.render(rl.Rectangle(0, 0, gui_app.width, gui_app.height))
  finally:
    road_camera_view.close()
