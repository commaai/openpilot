import numpy as np
import time
import threading
from collections.abc import Callable
from enum import Enum
from openpilot.cereal import messaging, log
from opendbc.car.structs import car
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import drop_realtime
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.lib.prime_state import PrimeState
from openpilot.selfdrive.ui.lib.notifications import Notifications
from openpilot.system.ui.lib.application import gui_app
from openpilot.common.hardware import HARDWARE, PC
from openpilot.common.hardware.usb import cable_connected, get_usb_state, is_chestnut_usb_id, usb_host_connected
from openpilot.selfdrive.modeld.helpers import chestnut_compiled
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView
from openpilot.selfdrive.selfdrived.alertmanager import OFFROAD_ALERTS

BACKLIGHT_OFFROAD = 65 if HARDWARE.get_device_type() == "mici" else 50
BACKLIGHT_MIN = 30  # the lowest backlight the display shows properly
# auto brightness goes below the backlight's floor by dimming the UI, down to 40% black
BRIGHTNESS_MIN = BACKLIGHT_MIN * 0.6 if HARDWARE.get_device_type() == "mici" else BACKLIGHT_MIN
PARAM_UPDATE_TIME = 1 / 5.0


class UIStatus(Enum):
  DISENGAGED = "disengaged"
  ENGAGED = "engaged"
  OVERRIDE = "override"


class ChestnutState(Enum):
  DISCONNECTED = "disconnected"
  UNCOMPILED = "uncompiled"
  READY = "ready"
  LOADING = "loading"
  ACTIVE = "active"
  FAILED = "failed"


class UIState:
  _instance: 'UIState | None' = None

  def __new__(cls):
    if cls._instance is None:
      cls._instance = super().__new__(cls)
      cls._instance._initialize()
    return cls._instance

  def _initialize(self):
    self.params = Params()
    self.sm = messaging.SubMaster(
      [
        "modelV2",
        "controlsState",
        "onroadEvents",
        "extrinsicsCalibration",
        "radarState",
        "deviceState",
        "pandaStates",
        "carParams",
        "driverMonitoringState",
        "carState",
        "driverStateV2",
        "narrowRoadCameraState",
        "wideRoadCameraState",
        "managerState",
        "selfdriveState",
        "longitudinalPlan",
        "gpsLocationExternal",
        "gpsLocation",
        "navInstruction",
        "navModelInput",
        "carOutput",
        "carControl",
        "vehicleParameters",
        "testJoystick",
        "rawAudioData",
        "dictation",
      ]
    )

    self.prime_state = PrimeState()
    self.notifications = Notifications()

    # UI Status tracking
    self.status: UIStatus = UIStatus.DISENGAGED
    self._started_frame: int = 0
    self.started_time: float = 0.0
    self._engaged_prev: bool = False
    self._started_prev: bool = False

    # Core state variables
    self.is_metric: bool = self.params.get_bool("IsMetric")
    self.initial_cruise_speed: int = self.params.get("InitialCruiseSpeedKph", return_default=True)
    self.is_release = self.params.get_bool("IsReleaseBranch")
    self.always_on_dm: bool = self.params.get_bool("AlwaysOnDM")
    self.navigation_enabled: bool = self.params.get_bool("NavigationEnabled")
    self.reality_view: bool = self.params.get_bool("RealityView")
    self.nav_destination_set: bool = self.params.get("NavDestination") is not None
    self.nav_roads_only_time: float = float('-inf')  # when the model last read the map without a route
    self.chestnut_present: bool = False
    self.chestnut_compiled: bool = chestnut_compiled()
    self.chestnut_active: bool | None = None
    self.chestnut_loading: bool = False
    self.chestnut_alert: bool = False
    self.parallax_model_name: str | None = None  # the Parallax head modeld drives with, written by modeld at start
    self.parallax_own_vision: bool = False  # that head drives on our own vision encoder (N0), written by modeld at start
    self.parallax_plan_view: PlanView = PlanView.TIME  # the plan view the driver picked in the settings
    self.parallax_scene: bool = True  # lane lines, road edges and leads from the Parallax head where it has them (settings)
    self.usb_connected: bool = False
    self.usb_connected_ts: float | None = None
    self.usb_disconnected_ts: float | None = None
    self.usb_unknown: bool = False
    self.chestnut_state = ChestnutState.DISCONNECTED
    self.started: bool = False
    self.ignition: bool = False
    self.recording_audio: bool = False
    self.panda_type: log.PandaState.PandaType = log.PandaState.PandaType.unknown
    self.personality: log.LongitudinalPersonality = log.LongitudinalPersonality.standard
    self.has_longitudinal_control: bool = False
    self.personality_param: int = log.LongitudinalPersonality.standard
    self.is_body: bool | None = False
    self.CP: car.CarParams | None = None
    self.light_sensor: float = -1.0

    self._params_thread: threading.Thread | None = None

    # Callbacks
    self._offroad_transition_callbacks: list[Callable[[], None]] = []
    self._engaged_transition_callbacks: list[Callable[[], None]] = []
    self._on_body_changed_callbacks: list[Callable[[], None]] = []

  def add_offroad_transition_callback(self, callback: Callable[[], None]):
    self._offroad_transition_callbacks.append(callback)

  def add_engaged_transition_callback(self, callback: Callable[[], None]):
    self._engaged_transition_callbacks.append(callback)

  def add_on_body_changed_callbacks(self, callback: Callable[[], None]):
    self._on_body_changed_callbacks.append(callback)

  @property
  def engaged(self) -> bool:
    return self.started and self.sm["selfdriveState"].enabled

  def is_onroad(self) -> bool:
    return self.started

  def is_offroad(self) -> bool:
    return not self.started

  def received_since_started(self, service: str) -> bool:
    return self.sm.recv_frame[service] > self._started_frame

  def update(self) -> None:
    self.prime_state.start()  # start thread after manager forks ui
    self.notifications.start()
    if self._params_thread is None:
      self._params_thread = threading.Thread(target=self._params_refresh_worker, daemon=True)
      self._params_thread.start()

    self.sm.update(0)
    self._update_state()
    self._update_status()
    self._update_chestnut_state()
    device.update()

  def _params_refresh_worker(self):
    drop_realtime()
    while True:
      self.update_params()
      time.sleep(PARAM_UPDATE_TIME)

  @property
  def nav_roads_only(self) -> bool:
    return time.monotonic() - self.nav_roads_only_time < 5

  def _update_state(self) -> None:
    if self.sm.updated["navModelInput"] and self.sm["navModelInput"].roadsOnly:
      self.nav_roads_only_time = time.monotonic()

    # Handle panda states updates
    if self.sm.updated["pandaStates"]:
      panda_states = self.sm["pandaStates"]

      if len(panda_states) > 0:
        # Get panda type from first panda
        self.panda_type = panda_states[0].pandaType
        # Check ignition status across all pandas
        if self.panda_type != log.PandaState.PandaType.unknown:
          self.ignition = any(state.ignitionLine or state.ignitionCan for state in panda_states)
    elif not self.sm.alive["pandaStates"]:
      self.panda_type = log.PandaState.PandaType.unknown

    # Handle wide road camera state updates
    if self.sm.updated["wideRoadCameraState"]:
      cam_state = self.sm["wideRoadCameraState"]
      self.light_sensor = max(100.0 - cam_state.exposureValPercent, 0.0)
    elif not self.sm.alive["wideRoadCameraState"] or not self.sm.valid["wideRoadCameraState"]:
      self.light_sensor = -1

    # Update started state
    self.started = self.sm["deviceState"].started and self.ignition

    # Update body state
    if self.CP is not None and self.is_body != self.CP.notCar:
      self.is_body = self.CP.notCar
      for callback in self._on_body_changed_callbacks:
        callback()

  def _update_status(self) -> None:
    if self.started and self.sm.updated["selfdriveState"]:
      ss = self.sm["selfdriveState"]
      state = ss.state

      if state in (log.SelfdriveState.OpenpilotState.preEnabled, log.SelfdriveState.OpenpilotState.overriding):
        self.status = UIStatus.OVERRIDE
      else:
        self.status = UIStatus.ENGAGED if ss.enabled else UIStatus.DISENGAGED

    # Check for engagement state changes
    if self.engaged != self._engaged_prev:
      for callback in self._engaged_transition_callbacks:
        callback()
      self._engaged_prev = self.engaged

    # Handle onroad/offroad transition
    if self.started != self._started_prev or self.sm.frame == 1:
      self.status = UIStatus.DISENGAGED
      if self.started:
        self._started_frame = self.sm.frame
        self.started_time = time.monotonic()
        self.chestnut_present = self.sm["deviceState"].chestnutPresent or (self.chestnut_compiled and self.usb_connected and not usb_host_connected())

      for callback in self._offroad_transition_callbacks:
        callback()

      self._started_prev = self.started

  def _update_chestnut_state(self) -> None:
    detected = self.sm["deviceState"].chestnutPresent
    if not self.started:
      self.chestnut_present = detected
      self.chestnut_state = (ChestnutState.FAILED if self.chestnut_alert else
                             ChestnutState.READY if detected and self.chestnut_compiled else
                             ChestnutState.UNCOMPILED if detected else ChestnutState.DISCONNECTED)
      return

    model_seen = self.received_since_started("modelV2")
    if not self.chestnut_present:
      self.chestnut_state = ChestnutState.DISCONNECTED
    elif not self.chestnut_compiled:
      self.chestnut_state = ChestnutState.UNCOMPILED
    elif self.chestnut_loading or not model_seen:
      self.chestnut_state = ChestnutState.LOADING
    elif self.chestnut_state == ChestnutState.FAILED or not detected or (model_seen and (not self.sm.alive["modelV2"] or not self.sm["modelV2"].big)):
      self.chestnut_state = ChestnutState.FAILED
    elif self.chestnut_active is False:
      self.chestnut_state = ChestnutState.FAILED
    else:
      self.chestnut_state = ChestnutState.ACTIVE

  def update_params(self) -> None:
    # For slower operations
    # Update longitudinal control state
    CP_bytes = self.params.get("CarParamsPersistent")
    if CP_bytes is not None:
      self.CP = messaging.log_from_bytes(CP_bytes, car.CarParams)
      if self.CP.alphaLongitudinalAvailable:
        self.has_longitudinal_control = self.params.get_bool("AlphaLongitudinalEnabled")
      else:
        self.has_longitudinal_control = self.CP.openpilotLongitudinalControl

    self.recording_audio = self.params.get_bool("RecordAudio") and self.started
    self.is_metric = self.params.get_bool("IsMetric")
    self.initial_cruise_speed = self.params.get("InitialCruiseSpeedKph", return_default=True)
    self.always_on_dm = self.params.get_bool("AlwaysOnDM")
    self.personality_param = self.params.get("LongitudinalPersonality", return_default=True)
    self.navigation_enabled = self.params.get_bool("NavigationEnabled")
    self.reality_view = self.params.get_bool("RealityView")
    self.nav_destination_set = self.params.get("NavDestination") is not None
    self.chestnut_active = self.params.get("ChestnutActive")
    self.chestnut_loading = self.params.get_bool("ChestnutLoading")
    self.parallax_model_name = self.params.get("ParallaxModelName")
    self.parallax_own_vision = self.params.get_bool("ParallaxOwnVision")
    plan_view = self.params.get("ParallaxPlanView", return_default=True)
    self.parallax_plan_view = PlanView(plan_view) if plan_view in list(PlanView) else PlanView.TIME
    self.parallax_scene = self.params.get("ParallaxScene", return_default=True)
    self.chestnut_alert = any(self.params.get(k) is not None for k, a in OFFROAD_ALERTS.items() if k.startswith("Offroad_Chestnut") and a["severity"] >= 0)
    now = time.monotonic()
    if cable_connected():
      self.usb_disconnected_ts = None
      if not self.usb_connected:
        self.usb_connected = True
        self.usb_connected_ts = now
        self.usb_unknown = False
      elif self.usb_connected_ts is not None and now - self.usb_connected_ts > 10.:
        self.usb_unknown = not any(is_chestnut_usb_id(d["vendorId"], d["productId"], True) for d in get_usb_state())
        self.usb_connected_ts = None
    elif self.usb_connected:
      if self.usb_disconnected_ts is None:
        self.usb_disconnected_ts = now
      elif now - self.usb_disconnected_ts > PARAM_UPDATE_TIME:
        self.usb_connected = False
        self.usb_connected_ts = None
        self.usb_unknown = False


class Device:
  def __init__(self):
    self._ignition = False
    self._interaction_time: float = -1
    self._override_interactive_timeout: int | None = None
    self._interactive_timeout_callbacks: list[Callable] = []
    self._prev_timed_out = False
    self._awake: bool = True
    self._logged_display: tuple[bool, str] | None = None

    self._offroad_brightness: int = BACKLIGHT_OFFROAD
    self._last_brightness: int = 0
    self._brightness_filter = FirstOrderFilter(BACKLIGHT_OFFROAD, 10.00, 1 / gui_app.target_fps)
    self._brightness_thread: threading.Thread | None = None
    self._brightness_event = threading.Event()
    self._brightness_target: int = 0

  @property
  def awake(self) -> bool:
    return self._awake

  def set_override_interactive_timeout(self, timeout: int | None) -> None:
    # Override the interactive timeout duration temporarily
    self._override_interactive_timeout = timeout
    self._reset_interactive_timeout()

  @property
  def interactive_timeout(self) -> int:
    if self._override_interactive_timeout is not None:
      return self._override_interactive_timeout

    ignition_timeout = 10 if gui_app.big_ui() else 5
    return ignition_timeout if ui_state.ignition else 30

  def _reset_interactive_timeout(self) -> None:
    self._interaction_time = time.monotonic() + self.interactive_timeout

  def add_interactive_timeout_callback(self, callback: Callable):
    self._interactive_timeout_callbacks.append(callback)

  def update(self):
    self._start_brightness_thread()  # start thread after manager forks ui

    # do initial reset
    if self._interaction_time <= 0:
      self._reset_interactive_timeout()

    self._update_brightness()
    self._update_wakefulness()
    self._log_display()

  def _start_brightness_thread(self):
    if self._brightness_thread is None or not self._brightness_thread.is_alive():
      self._brightness_thread = threading.Thread(target=self._brightness_worker, daemon=True)
      self._brightness_thread.start()

  def _brightness_worker(self):
    drop_realtime()
    while True:
      self._brightness_event.wait()
      self._brightness_event.clear()
      HARDWARE.set_screen_brightness(self._brightness_target)

  def set_offroad_brightness(self, brightness: int | None):
    if brightness is None:
      brightness = BACKLIGHT_OFFROAD
    self._offroad_brightness = min(max(brightness, 0), 100)

  def _update_brightness(self):
    clipped_brightness = self._offroad_brightness

    if ui_state.started and ui_state.light_sensor >= 0:
      clipped_brightness = ui_state.light_sensor

      # CIE 1931 - https://www.photonstophotos.net/GeneralTopics/Exposure/Psychometric_Lightness_and_Gamma.htm
      if clipped_brightness <= 8:
        clipped_brightness = clipped_brightness / 903.3
      else:
        clipped_brightness = ((clipped_brightness + 16.0) / 116.0) ** 3.0

      clipped_brightness = float(np.interp(clipped_brightness, [0, 1], [BRIGHTNESS_MIN, 100]))

    brightness = self._brightness_filter.update(clipped_brightness)
    gui_app.set_dim(1 - brightness / BACKLIGHT_MIN)
    brightness = round(max(brightness, BACKLIGHT_MIN))
    if not self._awake:
      brightness = 0

    if brightness != self._last_brightness:
      self._brightness_target = brightness
      self._brightness_event.set()
      self._last_brightness = brightness

  def _update_wakefulness(self):
    # Handle interactive timeout
    ignition_just_turned_off = not ui_state.ignition and self._ignition
    self._ignition = ui_state.ignition

    if ignition_just_turned_off or any(ev.left_down for ev in gui_app.mouse_events):
      self._reset_interactive_timeout()

    interaction_timeout = time.monotonic() > self._interaction_time
    if interaction_timeout and not self._prev_timed_out:
      timeout_time = self._interaction_time
      for callback in self._interactive_timeout_callbacks:
        callback()
      # a page closed here ends its timeout override: that must not turn the screen on again
      self._interaction_time = timeout_time
    self._prev_timed_out = interaction_timeout

    self._set_awake(ui_state.ignition or not interaction_timeout or PC)

  def _set_awake(self, on: bool):
    if on != self._awake:
      self._awake = on
      HARDWARE.set_display_power(on)
      gui_app.set_should_render(on)

  def _log_display(self):
    # only the page's name, what is typed or shown on it is private
    display = self._awake, type(gui_app.get_active_widget()).__name__
    if display != self._logged_display:
      self._logged_display = display
      cloudlog.info(f"display {'on' if self._awake else 'off'}, page {display[1]}")


# Global instance
ui_state = UIState()
device = Device()
