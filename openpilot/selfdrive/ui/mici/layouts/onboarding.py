import math
import numpy as np
import raylib_nb as rl
from collections.abc import Callable
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.mici.widgets.qr import QR
from openpilot.system.ui.lib.application import FontWeight, gui_app, TextAlignment
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.button import SmallCircleIconButton
from openpilot.system.ui.widgets.scroller import NavScroller, Scroller
from openpilot.system.ui.widgets.nav_widget import NavWidget
from openpilot.selfdrive.ui.mici.widgets.button import GreyBigButton, BigPillButton
from openpilot.system.ui.widgets.label import gui_label
from openpilot.system.ui.lib.multilang import tr
from openpilot.common.version import terms_version, training_version
from openpilot.selfdrive.ui.ui_state import ui_state, device
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationCircleButton
from openpilot.selfdrive.ui.mici.onroad.driver_state import DriverStateRenderer
from openpilot.selfdrive.ui.mici.onroad.cabin_camera_dialog import BaseCabinCameraDialog


class CabinCameraSetupDialog(BaseCabinCameraDialog):
  def __init__(self):
    super().__init__()
    self.driver_state_renderer = DriverStateRenderer(inset=True)
    self.driver_state_renderer.set_rect(rl.Rectangle(0, 0, 120, 120))
    self.driver_state_renderer.load_icons()

  def _render(self, rect):
    rl.begin_scissor_mode(int(rect.x), int(rect.y), int(rect.width), int(rect.height))
    self._camera_view._render(rect)

    if not self._camera_view.frame:
      gui_label(rect, tr("camera starting"), font_size=64, font_weight=FontWeight.BOLD,
                alignment=TextAlignment.CENTER)
      rl.end_scissor_mode()
      return

    # Position dmoji on opposite side from driver
    is_rhd = self.driver_state_renderer.is_rhd
    self.driver_state_renderer.set_position(
      rect.x + 8 if is_rhd else rect.x + rect.width - self.driver_state_renderer.rect.width - 8,
      rect.y + 8,
    )
    self.driver_state_renderer.render()

    self._draw_face_detection(rect)

    rl.end_scissor_mode()


class TrainingGuidePreDMTutorial(NavScroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    continue_button = BigPillButton("next")
    continue_button.set_click_callback(continue_callback)

    self._scroller.add_widgets([
      GreyBigButton("driver monitoring\ncheck", "scroll to continue",
                    gui_app.texture("icons_mici/setup/green_dm.png", 64, 64)),
      GreyBigButton("", "Next, we'll confirm comma four can see you."),
      GreyBigButton("", "openpilot uses the cabin camera to monitor driver attentiveness."),
      GreyBigButton("", "If it does not have a clear view of the driver, unplug and remount."),
      continue_button,
    ])

  def show_event(self):
    super().show_event()
    # Get driver monitoring model ready for next step
    ui_state.params.put_bool("IsDriverViewEnabled", True)


class DMBadFaceDetected(NavScroller):
  def __init__(self):
    super().__init__()

    back_button = BigPillButton("back")
    back_button.set_click_callback(self.dismiss)

    self._scroller.add_widgets([
      GreyBigButton("looking for driver", "make sure comma\nfour can see your face",
                    gui_app.texture("icons_mici/setup/orange_dm.png", 64, 64)),
      GreyBigButton("", "Remount if your face is blocked, or driver monitoring has difficulty tracking your face."),
      back_button,
    ])


class TrainingGuideDMTutorial(NavWidget):
  PROGRESS_DURATION = 4
  LOOKING_THRESHOLD_DEG = 30.0

  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    self._back_button = SmallCircleIconButton(gui_app.texture("icons_mici/setup/driver_monitoring/dm_question.png", 28, 48))
    self._back_button.set_click_callback(lambda: gui_app.push_widget(self._bad_face_page))
    self._back_button.set_touch_valid_callback(lambda: self.enabled and not self.is_dismissing)  # for nav stack
    self._good_button = SmallCircleIconButton(gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 42, 42))
    self._good_button.set_touch_valid_callback(lambda: self.enabled and not self.is_dismissing)  # for nav stack

    self._good_button.set_click_callback(continue_callback)
    self._good_button.set_enabled(False)

    self._progress = FirstOrderFilter(0.0, 0.5, 1 / gui_app.target_fps)
    self._dialog = CabinCameraSetupDialog()
    self._bad_face_page = DMBadFaceDetected()

    # Disable driver monitoring model when device times out for inactivity
    def inactivity_callback():
      ui_state.params.put_bool("IsDriverViewEnabled", False)

    device.add_interactive_timeout_callback(inactivity_callback)

  def show_event(self):
    super().show_event()
    self._dialog.show_event()
    self._progress.x = 0.0

  def _update_state(self):
    super()._update_state()
    if device.awake and not ui_state.params.get_bool("IsDriverViewEnabled"):
      ui_state.params.put_bool("IsDriverViewEnabled", True)

    if not ui_state.received_since_started("driverMonitoringState"):
      return

    dm_state = ui_state.sm["driverMonitoringState"]
    driver_data = self._dialog.driver_state_renderer.get_driver_data()
    self._dialog.driver_state_renderer.set_force_active(dm_state.visionPolicyState.faceDetected)

    if len(driver_data.faceOrientation) == 3:
      pitch, yaw, _ = driver_data.faceOrientation
      looking_center = abs(math.degrees(pitch)) < self.LOOKING_THRESHOLD_DEG and abs(math.degrees(yaw)) < self.LOOKING_THRESHOLD_DEG
    else:
      looking_center = False

    # stay at 100% once reached
    in_bad_face = gui_app.get_active_widget() == self._bad_face_page
    if ((dm_state.visionPolicyState.faceDetected and looking_center) or self._progress.x > 0.99) and not in_bad_face:
      slow = self._progress.x < 0.25
      duration = self.PROGRESS_DURATION * 2 if slow else self.PROGRESS_DURATION
      self._progress.x += 1.0 / (duration * gui_app.target_fps)
      self._progress.x = min(1.0, self._progress.x)
    else:
      self._progress.update(0.0)

    self._good_button.set_enabled(self._progress.x >= 0.999)

  def _render(self, _):
    self._dialog.render(self._rect)

    gradient_y = int(self._rect.y + self._rect.height - 80)
    gradient_h = int(self._rect.y) + int(self._rect.height) - gradient_y
    rl.draw_rectangle_gradient_v(int(self._rect.x), gradient_y,
                                 int(self._rect.width), gradient_h, rl.BLANK, rl.BLACK)

    # draw white ring around dm icon to indicate progress
    ring_thickness = 8

    # DM icon is 120x120, positioned on opposite side from driver
    dm_size = 120
    is_rhd = self._dialog.driver_state_renderer._is_rhd
    dm_center_x = (self._rect.x + dm_size / 2 + 8) if is_rhd else (self._rect.x + self._rect.width - dm_size / 2 - 8)
    dm_center_y = self._rect.y + dm_size / 2 + 8
    icon_edge_radius = dm_size / 2
    outer_radius = icon_edge_radius + 1  # 2px outward from icon edge
    inner_radius = outer_radius - ring_thickness  # Inset by ring_thickness
    start_angle = 90.0  # Start from bottom
    end_angle = start_angle + self._progress.x * 360.0  # Clockwise

    # Fade in alpha
    current_angle = end_angle - start_angle
    alpha = int(np.interp(current_angle, [0.0, 45.0], [0, 255]))

    # White to green
    color_t = np.clip(np.interp(current_angle, [45.0, 360.0], [0.0, 1.0]), 0.0, 1.0)
    r = int(np.interp(color_t, [0.0, 1.0], [255, 0]))
    g = int(np.interp(color_t, [0.0, 1.0], [255, 255]))
    b = int(np.interp(color_t, [0.0, 1.0], [255, 64]))
    ring_color = rl.Color(r, g, b, alpha)

    rl.draw_ring(
      rl.Vector2(dm_center_x, dm_center_y),
      inner_radius,
      outer_radius,
      start_angle,
      end_angle,
      36,
      ring_color,
    )

    if self._dialog._camera_view.frame:
      self._back_button.render(rl.Rectangle(
        self._rect.x + 8,
        self._rect.y + self._rect.height - self._back_button.rect.height,
        self._back_button.rect.width,
        self._back_button.rect.height,
      ))

      self._good_button.render(rl.Rectangle(
        self._rect.x + self._rect.width - self._good_button.rect.width - 8,
        self._rect.y + self._rect.height - self._good_button.rect.height,
        self._good_button.rect.width,
        self._good_button.rect.height,
      ))

    # rounded border
    rl.begin_scissor_mode(int(self._rect.x), int(self._rect.y), int(self._rect.width), int(self._rect.height))
    rl.draw_rectangle_rounded_lines_ex(self._rect, 0.2 * 1.02, 10, 50, rl.BLACK)
    rl.end_scissor_mode()


class TrainingGuideRecordFront(NavScroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    def on_accept():
      ui_state.params.put_bool("RecordFront", True)
      continue_callback()

    def on_decline():
      ui_state.params.put_bool("RecordFront", False)
      continue_callback()

    self._accept_button = BigConfirmationCircleButton("allow data uploading", gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 64, 64),
                                                      on_accept, exit_on_confirm=False)

    self._decline_button = BigConfirmationCircleButton("no, don't upload", gui_app.texture("icons_mici/setup/cancel.png", 64, 64), on_decline,
                                                       exit_on_confirm=False)

    self._scroller.add_widgets([
      GreyBigButton("cabin camera data", "do you want to share video data for training?",
                    gui_app.texture("icons_mici/setup/green_dm.png", 64, 64)),
      GreyBigButton("", "Sharing your data with comma helps improve openpilot for everyone."),
      self._accept_button,
      self._decline_button,
    ])


class TrainingGuideAttentionNotice(Scroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    continue_button = BigPillButton("next")
    continue_button.set_click_callback(continue_callback)

    self._scroller.add_widgets([
      GreyBigButton("welcome to openpilot", "scroll to continue",
                    gui_app.texture("icons_mici/setup/green_info.png", 64, 64)),
      GreyBigButton("", "openpilot is a driver assistance system."),
      GreyBigButton("", "It can assist with steering, accelerating, and braking."),
      GreyBigButton("", "It works with an attentive driver, not without one. You must be ready to take over at all times."),
      GreyBigButton("", "openpilot is not a self-driving car. You are fully responsible for driving the car.",
                    underline="not a self-driving car"),
      continue_button,
    ])


class TrainingGuideEngage(NavScroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    continue_button = BigPillButton("next")
    continue_button.set_click_callback(continue_callback)

    self._scroller.add_widgets([
      GreyBigButton("engaging\nopenpilot", "scroll to continue",
                    gui_app.texture("icons_mici/wheel.png", 64, 64)),
      GreyBigButton("", "Engage openpilot with your cruise control buttons.",
                    gui_app.texture("icons_mici/offroad_alerts/green_wheel.png", 64, 64)),
      GreyBigButton("", "While engaged, you can override the accelerator and steering at any time."),
      GreyBigButton("", "Disengage at any time by pressing the brake or your car's cancel button."),
      GreyBigButton("", "See your car's manual for info and limits that may apply."),
      GreyBigButton("read more about openpilot limitations", "swipe for QR code",
                    gui_app.texture("icons_mici/setup/small_slider/slider_arrow.png", 64, 56, flip_x=True)),
      QR("https://docs.comma.ai/limitations"),
      continue_button,
    ])


class TrainingGuideLaneChange(NavScroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    continue_button = BigPillButton("next")
    continue_button.set_click_callback(continue_callback)

    self._scroller.add_widgets([
      GreyBigButton("changing\nlanes", "scroll to continue",
                    gui_app.texture("icons_mici/onroad/turn_signal_left.png", 69, 64, flip_x=True)),
      GreyBigButton("", "openpilot can perform assisted lane changes."),
      GreyBigButton("", "Above 20 mph (32 km/h), signal and nudge the wheel to initiate."),
      GreyBigButton("", "Check the lane is clear. Once started, openpilot won't stop for other cars.",
                    gui_app.texture("icons_mici/onroad/blind_spot_left.png", 64, 64)),
      continue_button,
    ])


class TrainingGuideMaxSpeed(NavScroller):
  def __init__(self, continue_callback: Callable[[], None]):
    super().__init__()

    continue_button = BigPillButton("next")
    continue_button.set_click_callback(continue_callback)

    stock_long_cards = [
      GreyBigButton("adaptive cruise control", "scroll to continue",
                    gui_app.texture("icons_mici/longitudinal/speed_dial.png", 75, 64)),
      GreyBigButton("", "On your car, the stock cruise control system controls your speed."),
      GreyBigButton("", "That means openpilot does not control the gas or brakes."),
      GreyBigButton("", "Adjust the speed and following distance using your cruise control buttons."),
    ]
    op_long_cards = [
      GreyBigButton("openpilot adaptive cruise control", "scroll to continue",
                    gui_app.texture("icons_mici/longitudinal/speed_dial.png", 75, 64)),
      GreyBigButton("", "On certain supported cars, openpilot controls your speed."),
      GreyBigButton("", "openpilot uses your set speed as a maximum, not a target speed to drive."),
      GreyBigButton("", "It can slow for curves, stop for stop signs, stop for red lights, and more."),
      GreyBigButton("", "Adjust the max speed using your cruise control buttons."),
    ]

    def stock_long() -> bool:
      return ui_state.CP is not None and not ui_state.has_longitudinal_control

    for card in stock_long_cards:
      card.set_visible(stock_long)
    for card in op_long_cards:
      card.set_visible(lambda: not stock_long())

    self._scroller.add_widgets([*stock_long_cards, *op_long_cards, continue_button])


class TrainingGuide(NavWidget):
  def __init__(self, completed_callback: Callable[[], None], skip_dm: bool = False):
    super().__init__()

    def next_step(i: int) -> Callable[[], None]:
      return lambda: gui_app.push_widget(self._steps[i]) if i < len(self._steps) else completed_callback()

    steps: list[Callable[..., Widget]] = [TrainingGuideAttentionNotice, TrainingGuideEngage, TrainingGuideMaxSpeed, TrainingGuideLaneChange]
    if not skip_dm:
      steps += [TrainingGuidePreDMTutorial, TrainingGuideDMTutorial, TrainingGuideRecordFront]
    self._steps: list[Widget] = [step(continue_callback=next_step(i + 1)) for i, step in enumerate(steps)]

    self._child(self._steps[0])
    self._steps[0].set_enabled(lambda: self.enabled and not self.is_dismissing)  # for nav stack

  @property
  def first_step(self) -> Widget:
    return self._steps[0]

  def _render(self, _):
    self._steps[0].render(self._rect)


class TermsPage(Scroller):
  def __init__(self, on_accept, on_decline):
    super().__init__()

    self._accept_button = BigConfirmationCircleButton("accept\nterms", gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 64, 64), on_accept)
    self._decline_button = BigConfirmationCircleButton("decline &\nuninstall", gui_app.texture("icons_mici/setup/cancel.png", 64, 64), on_decline,
                                                       red=True, exit_on_confirm=False)

    self._terms_header = GreyBigButton("terms &\nconditions", "scroll to continue",
                                       gui_app.texture("icons_mici/setup/green_info.png", 64, 64))
    self._must_accept_card = GreyBigButton("", "You must accept the Terms & Conditions to use openpilot.")

    self._scroller.add_widgets([
      self._terms_header,
      GreyBigButton("swipe for QR code", "or go to https://comma.ai/terms",
                    gui_app.texture("icons_mici/setup/small_slider/slider_arrow.png", 64, 56, flip_x=True)),
      QR("https://comma.ai/terms"),
      self._must_accept_card,
      self._accept_button,
      self._decline_button,
    ])

  def _render(self, _):
    rl.draw_rectangle_rec(self._rect, rl.BLACK)
    super()._render(_)


class OnboardingWindow(Widget):
  def __init__(self, completed_callback: Callable[[], None]):
    super().__init__()
    self._completed_callback = completed_callback
    self._accepted_terms: bool = ui_state.params.get("HasAcceptedTerms") == terms_version
    self._training_done: bool = ui_state.params.get("CompletedTrainingVersion") == training_version

    self.set_rect(rl.Rectangle(0, 0, gui_app.width, gui_app.height))

    # Windows
    self._terms = TermsPage(on_accept=self._on_terms_accepted, on_decline=self._on_uninstall)
    self._terms.set_enabled(lambda: self.enabled)  # for nav stack
    # the driver monitoring setup didn't change, so skip it if any previous version of the guide was completed
    skip_dm = ui_state.params.get("CompletedTrainingVersion") not in (None, "0")
    self._training_guide = TrainingGuide(completed_callback=self._on_completed_training, skip_dm=skip_dm)
    self._training_guide.set_enabled(lambda: self.enabled)  # for nav stack

    # skip terms if they're already accepted, e.g. when only the training guide was updated
    self._first_page = self._training_guide.first_step if self._accepted_terms else self._terms

  def _on_uninstall(self):
    ui_state.params.put_bool("DoUninstall", True, block=True)

  def show_event(self):
    super().show_event()
    device.set_override_interactive_timeout(300)
    device.set_offroad_brightness(100)

  def hide_event(self):
    super().hide_event()
    # FIXME: when nav stack sends hide event to widget 2 below on push, this needs to be moved
    device.set_override_interactive_timeout(None)
    device.set_offroad_brightness(None)

  @property
  def completed(self) -> bool:
    return self._accepted_terms and self._training_done

  def close(self):
    ui_state.params.put_bool("IsDriverViewEnabled", False)
    self._completed_callback()

  def _on_terms_accepted(self):
    ui_state.params.put("HasAcceptedTerms", terms_version, block=True)
    gui_app.push_widget(self._training_guide)

  def _on_completed_training(self):
    ui_state.params.put("CompletedTrainingVersion", training_version, block=True)
    self.close()

  def _render(self, _):
    rl.draw_rectangle_rec(self._rect, rl.BLACK)
    self._first_page.render(self._rect)
