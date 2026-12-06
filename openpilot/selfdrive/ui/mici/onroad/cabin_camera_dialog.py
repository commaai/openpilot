import math
import numpy as np
import raylib_nb as rl
from opendbc.car.structs import car
from openpilot.cereal import log, messaging
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.monitoring.policy import DRIVER_MONITOR_SETTINGS
from openpilot.selfdrive.ui.mici.onroad import SIDE_PANEL_WIDTH, DIMMED_ICON_ALPHA
from openpilot.selfdrive.ui.mici.onroad.alert_renderer import AlertRenderer
from openpilot.selfdrive.ui.mici.onroad.cameraview import CameraView
from openpilot.selfdrive.ui.mici.onroad.status import lerp_color
from openpilot.selfdrive.ui.mici.onroad.driver_state import DriverStateRenderer, CONE_COLOR_GREEN, CONE_COLOR_ORANGE
from openpilot.selfdrive.ui.onroad.alert_renderer import Alert
from openpilot.selfdrive.ui.ui_state import ui_state, device
from openpilot.system.ui.lib.application import gui_app, FontWeight, TextAlignment
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.nav_widget import NavWidget
from openpilot.system.ui.widgets.button import SmallCircleIconButton
from openpilot.system.ui.widgets.label import gui_label, UnifiedLabel

AlertLevel = log.DriverMonitoringState.AlertLevel
AlertSize = log.SelfdriveState.AlertSize
AlertStatus = log.SelfdriveState.AlertStatus
AudibleAlert = log.SelfdriveState.AudibleAlert
VisualAlert = car.CarControl.HUDControl.VisualAlert

# mirrors the driverDistracted/driverUnresponsive events, keyed by (vision policy active, alert level)
DM_ALERTS = {
  (True, AlertLevel.one): Alert("Pay Attention", "", AlertSize.small, AlertStatus.normal,
                                VisualAlert.none, "driverDistracted1/permanent"),
  (True, AlertLevel.two): Alert("Pay Attention", "Driver Distracted", AlertSize.mid, AlertStatus.userPrompt,
                                VisualAlert.steerRequired, "driverDistracted2/permanent"),
  (True, AlertLevel.three): Alert("DISENGAGE IMMEDIATELY", "Driver Distracted", AlertSize.full, AlertStatus.critical,
                                  VisualAlert.steerRequired, "driverDistracted3/permanent"),
  (False, AlertLevel.one): Alert("Touch Steering Wheel: No Face Detected", "", AlertSize.small, AlertStatus.normal,
                                 VisualAlert.steerRequired, "driverUnresponsive1/permanent"),
  (False, AlertLevel.two): Alert("Touch Steering Wheel", "Driver Unresponsive", AlertSize.mid, AlertStatus.userPrompt,
                                 VisualAlert.steerRequired, "driverUnresponsive2/permanent"),
  (False, AlertLevel.three): Alert("DISENGAGE IMMEDIATELY", "Driver Unresponsive", AlertSize.full, AlertStatus.critical,
                                   VisualAlert.steerRequired, "driverUnresponsive3/permanent"),
}

ALERT_SOUNDS = {
  AlertLevel.one: AudibleAlert.preAlert,
  AlertLevel.two: AudibleAlert.promptDistracted,
  AlertLevel.three: AudibleAlert.warningImmediateUser,
}

DM_SETTINGS = DRIVER_MONITOR_SETTINGS()
BLINK_OPEN = 0.5  # blink prob below which the eye icon is fully lit

ICON_ALPHA = 0.9
RING_RADIUS = 31.2
RING_FADE_RADIUS = RING_RADIUS * 0.55  # ring fades in from here to its outer edge
RING_CORNER_RADIUS = 2.4
RING_COLOR_RANGE = (0.0, 0.35)  # ring color blends from low to high color over this fraction

STATUS_HIDE_TIME = 2.5  # hide "driver detected" after this long
STATUS_COLOR = rl.Color(255, 255, 255, int(255 * 0.9))
# drop shadow: stacked copies at gaussian quantiles approximate the blur
SHADOW_OFFSET, SHADOW_SIGMA, SHADOW_ALPHA = 2, 2, 0.5
SHADOW_QUANTILES = (-1.0, 0.0, 1.0)
SHADOW_LAYER_ALPHA = 1 - (1 - SHADOW_ALPHA) ** (1 / len(SHADOW_QUANTILES) ** 2)

FACE_FRAME_SIZE = 120
FACE_FRAME_BORDER = 6
FACE_FRAME_RADIUS = 18
FACE_FRAME_LEG = 18  # straight part of each corner bracket, the middle of each side is left open


def dm_alert() -> Alert | None:
  dm_state = ui_state.sm["driverMonitoringState"]
  return DM_ALERTS.get((dm_state.activePolicy == log.DriverMonitoringState.MonitoringPolicy.vision, dm_state.alertLevel.raw))


def ring_color(fraction: float, low: tuple[int, int, int], high: tuple[int, int, int]) -> rl.Color:
  return lerp_color(rl.Color(*low, 255), rl.Color(*high, 255), float(np.interp(fraction, RING_COLOR_RANGE, [0.0, 1.0])))


def _pack_colors(color: rl.Color, alpha: np.ndarray) -> np.ndarray:
  return (color.r | color.g << 8 | color.b << 16 | (np.clip(alpha, 0, 1) * 255).astype(np.uint32) << 24).astype(np.uint32)


def draw_ring(center: rl.Vector2, fraction: float, color: rl.Color):
  """Clockwise arc from the bottom covering fraction of a circle, with rounded ends and a radial fade-in"""
  arc_len = 2 * math.pi * RING_RADIUS * min(fraction, 1.0)
  if arc_len < 1:
    return

  # outer radius shrinks within RING_CORNER_RADIUS of either end to round the caps
  s = np.linspace(0, arc_len, max(8, int(arc_len)))
  d = np.minimum(np.minimum(s, arc_len - s), RING_CORNER_RADIUS)
  r_out = RING_RADIUS - RING_CORNER_RADIUS + np.sqrt(RING_CORNER_RADIUS ** 2 - (RING_CORNER_RADIUS - d) ** 2)
  r_fade = np.full_like(s, RING_FADE_RADIUS)
  edge_alpha = (r_out - RING_FADE_RADIUS) / (RING_RADIUS - RING_FADE_RADIUS)
  zero = np.zeros_like(s)

  theta = math.pi / 2 + s / RING_RADIUS
  direction = np.stack([np.cos(theta), np.sin(theta)], axis=1)

  rl.cpu.target_raylib()
  # fade from the inner radius to the edge, then a 1px antialiased edge
  for r0, r1, a0, a1 in ((r_fade, r_out, zero, edge_alpha), (r_out, r_out + 1, edge_alpha, zero)):
    pts = np.empty((2 * len(s), 2), np.float32)
    pts[0::2] = direction * r0[:, None] + (center.x, center.y)
    pts[1::2] = direction * r1[:, None] + (center.x, center.y)
    colors = np.empty(2 * len(s), np.uint32)
    colors[0::2] = _pack_colors(color, a0)
    colors[1::2] = _pack_colors(color, a1)
    rl.cpu.triangles(pts, colors, rl.cpu.TRIANGLE_STRIP)


def draw_face_frame(center: rl.Vector2, color: rl.Color):
  """Rounded square drawn only at its corners"""
  half, r, b, leg = FACE_FRAME_SIZE / 2, FACE_FRAME_RADIUS, FACE_FRAME_BORDER, FACE_FRAME_LEG
  for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
    corner = rl.Vector2(center.x + sx * (half - r), center.y + sy * (half - r))
    start = {(1, 1): 0, (-1, 1): 90, (-1, -1): 180, (1, -1): 270}[(sx, sy)]
    rl.draw_ring(corner, r - b, r, start, start + 90, 16, color)
    # legs run from the arc toward the middle of each side
    edge_x, edge_y = center.x + sx * half, center.y + sy * half
    rl.draw_rectangle_rec(rl.Rectangle(min(corner.x, corner.x - sx * leg), min(edge_y, edge_y - sy * b), leg, b), color)
    rl.draw_rectangle_rec(rl.Rectangle(min(edge_x, edge_x - sx * b), min(corner.y, corner.y - sy * leg), b, leg), color)


def draw_icon(texture: rl.Texture, center: rl.Vector2, alpha: float):
  rl.draw_texture_v(texture, rl.Vector2(center.x - texture.width / 2, center.y - texture.height / 2), rl.Color(255, 255, 255, int(255 * alpha)))


class CabinCameraView(CameraView):
  def _calc_frame_matrix(self, rect: rl.Rectangle):
    base = super()._calc_frame_matrix(rect)
    driver_view_ratio = 1.5
    base[0, 0] *= driver_view_ratio
    base[1, 1] *= driver_view_ratio
    return base


class BaseCabinCameraDialog(Widget):
  # Not a NavWidget so training guide can use this without back navigation
  def __init__(self):
    super().__init__()
    self._camera_view = CabinCameraView("camerad", VisionStreamType.VISION_STREAM_CABIN)
    self._alert_renderer = AlertRenderer(dm_alert)
    self.driver_state_renderer = DriverStateRenderer(background=False)
    self.driver_state_renderer.set_show_under_alerts(True)
    self._pm: messaging.PubMaster | None = None

    self._eye_icon = gui_app.texture("icons_mici/onroad/driver_monitoring/eye.png", 36, 25)
    self._phone_icon = gui_app.texture("icons_mici/onroad/driver_monitoring/phone.png", 26, 36)

    dt = 1 / gui_app.target_fps
    self._eye_visible_filter = FirstOrderFilter(0.0, 0.1, dt)
    self._eye_open_filter = FirstOrderFilter(0.0, 0.05, dt)
    self._phone_prob_filter = FirstOrderFilter(0.0, 0.1, dt)
    self._phone_detected_filter = FirstOrderFilter(0.0, 0.1, dt)
    self._status_alpha_filter = FirstOrderFilter(1.0, 0.1, dt)
    self._status_changed_time = 0.0

    self._status_label = UnifiedLabel("", 36, FontWeight.SEMI_BOLD, text_color=STATUS_COLOR, letter_spacing=-0.02, wrap_text=False)

    # restarts the preview's driver monitoring after a critical alert
    self._cancel_button = SmallCircleIconButton(gui_app.texture("icons_mici/setup/cancel.png", 42, 42))
    self._cancel_button.set_click_callback(lambda: ui_state.params.put_bool("DriverViewReset", True))
    self._cancel_button.set_touch_valid_callback(lambda: (alert := dm_alert()) is not None and alert.status == AlertStatus.critical)
    self._cancel_alpha_filter = FirstOrderFilter(0.0, 0.1, dt)

  def show_event(self):
    super().show_event()
    ui_state.params.put_bool("IsDriverViewEnabled", True)
    self._publish_alert_sound(None)
    device.set_override_interactive_timeout(300)
    ui_state.params.remove("DriverTooDistracted")
    self._pm = messaging.PubMaster(['selfdriveState'])

  def hide_event(self):
    super().hide_event()
    ui_state.params.put_bool("IsDriverViewEnabled", False)
    device.set_override_interactive_timeout(None)

  def _handle_mouse_release(self, _):
    ui_state.params.remove("DriverTooDistracted")

  def __del__(self):
    self.close()

  def close(self):
    if self._camera_view:
      self._camera_view.close()

  def _update_state(self):
    if self._camera_view:
      self._camera_view._update_state()
    super()._update_state()
    self.driver_state_renderer.set_should_draw(True)

    dd = self.driver_state_renderer.get_driver_data()
    face_detected = ui_state.sm["driverMonitoringState"].visionPolicyState.faceDetected

    # count blinks like driver monitoring does: only for visible eyes without sunglasses
    if dd.sunglassesProb >= DM_SETTINGS._SG_THRESHOLD:
      blink = 0.0
    else:
      blink = sum(blink_prob for blink_prob, eye_prob in ((dd.leftBlinkProb, dd.leftEyeProb), (dd.rightBlinkProb, dd.rightEyeProb))
                  if eye_prob > DM_SETTINGS._EYE_THRESHOLD) / 2
    eye_open = np.interp(blink, [BLINK_OPEN, DM_SETTINGS._BLINK_THRESHOLD], [1.0, 0.0]) if face_detected else 0.0

    self._eye_visible_filter.update((dd.leftEyeProb + dd.rightEyeProb) / 2)
    self._eye_open_filter.update(eye_open)
    self._phone_prob_filter.update(dd.phoneProb)
    self._phone_detected_filter.update(dd.phoneProb > DM_SETTINGS._PHONE_THRESH)

    status = tr("driver detected") if face_detected else tr("looking for driver")
    if status != self._status_label.text:
      self._status_label.set_text(status)
      self._status_changed_time = rl.get_time()

  def _render(self, rect):
    rl.draw_rectangle_rec(rect, rl.BLACK)
    content_rect = rl.Rectangle(rect.x + SIDE_PANEL_WIDTH, rect.y, rect.width - SIDE_PANEL_WIDTH, rect.height)

    rl.begin_scissor_mode(int(content_rect.x), int(content_rect.y), int(content_rect.width), int(content_rect.height))
    self._camera_view._render(content_rect)

    if not self._camera_view.frame:
      gui_label(content_rect, tr("camera starting"), font_size=54, font_weight=FontWeight.BOLD, alignment=TextAlignment.CENTER)
      rl.end_scissor_mode()
      self._publish_alert_sound(None)
      return

    dm_state = ui_state.sm["driverMonitoringState"]
    self._publish_alert_sound(dm_state)
    alert = dm_alert()

    self._draw_face_detection(content_rect)
    self._render_status(content_rect, alert is None)
    self._alert_renderer.render(content_rect)

    cancel_alpha = self._cancel_alpha_filter.update(alert is not None and alert.status == AlertStatus.critical)
    if cancel_alpha > 0.01:
      self._cancel_button.set_opacity(cancel_alpha)
      size = self._cancel_button.rect.width
      self._cancel_button.render(rl.Rectangle(content_rect.x + content_rect.width - size - 8, content_rect.y + content_rect.height - size - 8, size, size))

    # round the camera's corners
    rl.draw_rectangle_rounded_lines_ex(content_rect, 0.2 * 1.02, 10, 50, rl.BLACK)
    rl.end_scissor_mode()

    self._render_left_panel(rl.Rectangle(rect.x, rect.y, SIDE_PANEL_WIDTH, rect.height), alert)

  def _render_status(self, rect: rl.Rectangle, visible: bool):
    # "looking for driver" stays up, "driver detected" hides after a bit
    face_detected = ui_state.sm["driverMonitoringState"].visionPolicyState.faceDetected
    settled = face_detected and rl.get_time() - self._status_changed_time > STATUS_HIDE_TIME
    alpha = self._status_alpha_filter.update(visible and not settled)
    if alpha < 0.01:
      return

    status_rect = rl.Rectangle(rect.x + 20, rect.y + rect.height - 51, rect.width - 40, 36)
    self._status_label.set_text_color(rl.Color(0, 0, 0, round(255 * SHADOW_LAYER_ALPHA * alpha)))
    for zx in SHADOW_QUANTILES:
      for zy in SHADOW_QUANTILES:
        self._status_label.render(rl.Rectangle(status_rect.x + zx * SHADOW_SIGMA, status_rect.y + SHADOW_OFFSET + zy * SHADOW_SIGMA,
                                               status_rect.width, status_rect.height))
    self._status_label.set_text_color(rl.Color(STATUS_COLOR.r, STATUS_COLOR.g, STATUS_COLOR.b, int(STATUS_COLOR.a * alpha)))
    self._status_label.render(status_rect)

  def _render_left_panel(self, rect: rl.Rectangle, alert: Alert | None):
    center_x = rect.x + rect.width / 2

    distracted = alert is not None and alert.status != AlertStatus.normal and alert.alert_type.startswith("driverDistracted")
    self.driver_state_renderer.set_warning(distracted)
    dm_size = self.driver_state_renderer.rect.width
    self.driver_state_renderer.set_position(center_x - dm_size / 2, rect.y + 36 - dm_size / 2)
    self.driver_state_renderer.render()

    # eye ring shows eye visibility, the icon dims as the driver blinks
    eye_center = rl.Vector2(center_x, rect.y + 120)
    eye_visible = self._eye_visible_filter.x
    draw_ring(eye_center, eye_visible, ring_color(eye_visible, CONE_COLOR_ORANGE, CONE_COLOR_GREEN))
    draw_icon(self._eye_icon, eye_center, DIMMED_ICON_ALPHA + (ICON_ALPHA - DIMMED_ICON_ALPHA) * self._eye_open_filter.x)

    # phone ring shows phone probability, the icon lights up once it counts as detected
    phone_center = rl.Vector2(center_x, rect.y + 204)
    phone_prob = self._phone_prob_filter.x
    draw_ring(phone_center, phone_prob, ring_color(phone_prob, CONE_COLOR_GREEN, CONE_COLOR_ORANGE))
    draw_icon(self._phone_icon, phone_center, DIMMED_ICON_ALPHA + (ICON_ALPHA - DIMMED_ICON_ALPHA) * self._phone_detected_filter.x)

  def _publish_alert_sound(self, dm_state):
    """Publish selfdriveState with only alertSound field set"""
    if self._pm is None:
      return

    msg = messaging.new_message('selfdriveState')
    if dm_state is not None:
      msg.selfdriveState.alertSound = ALERT_SOUNDS.get(dm_state.alertLevel.raw, AudibleAlert.none)
    self._pm.send('selfdriveState', msg)

  def _draw_face_detection(self, rect: rl.Rectangle):
    dm_state = ui_state.sm["driverMonitoringState"]
    driver_data = self.driver_state_renderer.get_driver_data()
    if not dm_state.visionPolicyState.faceDetected:
      return

    # fade out as the face orientation gets uncertain
    face_x, face_y = driver_data.facePosition
    face_std = max(driver_data.faceOrientationStd[0], driver_data.faceOrientationStd[1])
    alpha = float(np.clip(1.0 - (face_std - 0.15) * 5, 0.0, 1.0))

    # use approx instead of distort_points
    # TODO: replace with distort_points
    tici_x = 1080.0 - 1714.0 * face_x
    tici_y = -135.0 + (504.0 + abs(face_x) * 112.0) + (1205.0 - abs(face_x) * 724.0) * face_y

    # Tici coords are relative to center, scale offset
    offset_x = (tici_x - 1080.0) * 1.25
    offset_y = (tici_y - 540.0) * 1.25

    # Map to mici screen, relative to the frame as it was tuned when drawn 1.5x zoomed into a 536x240 rect
    frame_scale = rect.height * self._camera_view._calc_frame_matrix(rect)[1, 1] / 360.0
    fbox_x = rect.x + rect.width / 2 + offset_x * 536.0 / 2160.0 * frame_scale
    fbox_y = rect.y + rect.height / 2 + offset_y * 240.0 / 1080.0 * frame_scale

    draw_face_frame(rl.Vector2(fbox_x, fbox_y), rl.Color(255, 255, 255, int(255 * alpha)))


class CabinCameraDialog(NavWidget, BaseCabinCameraDialog):
  def __init__(self):
    super().__init__()
    # TODO: this can grow unbounded, should be given some thought
    device.add_interactive_timeout_callback(gui_app.pop_widget)


if __name__ == "__main__":
  gui_app.init_window("Cabin Camera View (mici)")

  cabin_camera_view = CabinCameraDialog()
  gui_app.push_widget(cabin_camera_view)
  try:
    for _ in gui_app.render():
      ui_state.update()
  finally:
    cabin_camera_view.close()
