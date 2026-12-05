from collections import defaultdict
from math import atan2, radians
import numpy as np

from openpilot.cereal import log
from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.realtime import DT_DMON
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.stat_live import RunningStatFilter
from openpilot.common.transformations.camera import DEVICE_CAMERAS

AlertLevel = log.DriverMonitoringState.AlertLevel
MonitoringPolicy = log.DriverMonitoringState.MonitoringPolicy

def to_percent(v):
  return int(min(max(v * 100., 0.), 100.))

# ******************************************************************************************
#  NOTE: To fork maintainers.
#  Disabling or nerfing safety features will get you and your users banned from our servers.
#  We recommend that you do not change these numbers from the defaults.
# ******************************************************************************************

class DRIVER_MONITOR_SETTINGS:
  def __init__(self, demo=False):
    # https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202501899
    self._ALERT_MIN_SPEED = 2.8  # 10 km/h

    self._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT = 5.
    self._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT = 15.
    self._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT = 25.
    self._VISION_POLICY_ALERT_1_TIMEOUT = 5.
    self._VISION_POLICY_ALERT_2_TIMEOUT = 8.
    self._VISION_POLICY_ALERT_3_TIMEOUT = 13.

    # the driver camera preview shows its first alert after 1s, keeping the time between alerts
    if demo:
      self._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT -= 4.
      self._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT -= 4.
      self._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT -= 4.
      self._VISION_POLICY_ALERT_1_TIMEOUT -= 4.
      self._VISION_POLICY_ALERT_2_TIMEOUT -= 4.
      self._VISION_POLICY_ALERT_3_TIMEOUT -= 4.

    # no response = alert_3 sustained for certain amount of time
    self._NO_RESPONSE_TIMEOUT = 5.

    # lockout specs
    self._MAX_ALERT_3 = 2
    self._MAX_NO_RESPONSE = 1
    self._LOCKOUT_TIMES = [int(60 * n_min / DT_DMON) for n_min in [1, 5, 15, 30]]
    self._EXCESSIVE_SLEEP_ALERT_LOCKOUT_COUNT = 15
    self._SLEEP_ALERT_1_CNT_COOLDOWN = 20.

    self._TIMEOUT_RECOVERY_FACTOR_MAX = 5.
    self._TIMEOUT_RECOVERY_FACTOR_MIN = 1.25

    self._FACE_THRESHOLD = 0.7
    self._EYE_THRESHOLD = 0.65
    self._SG_THRESHOLD = 0.9
    self._BLINK_THRESHOLD = 0.865
    self._PHONE_THRESH = 0.5
    self._SLEEP_THRESH = 0.5
    self._POSE_PITCH_THRESHOLD = 0.3133
    self._POSE_PITCH_THRESHOLD_SLACK = 0.3237
    self._POSE_PITCH_THRESHOLD_STRICT = self._POSE_PITCH_THRESHOLD
    self._POSE_YAW_THRESHOLD = 0.4020
    self._POSE_YAW_THRESHOLD_SLACK = 0.5042
    self._POSE_YAW_THRESHOLD_STRICT = self._POSE_YAW_THRESHOLD
    self._POSE_YAW_MIN_STEER_DEG = 30
    self._POSE_YAW_STEER_FACTOR = 0.15
    self._POSE_YAW_STEER_MAX_OFFSET = 0.3927
    self._PITCH_NATURAL_OFFSET = 0.011 # initial value before offset is learned
    self._PITCH_NATURAL_THRESHOLD = 0.449
    self._YAW_NATURAL_OFFSET = 0.075 # initial value before offset is learned
    self._PITCH_NATURAL_VAR = 3*0.01
    self._YAW_NATURAL_VAR = 3*0.05
    self._PITCH_MAX_OFFSET = 0.124
    self._PITCH_MIN_OFFSET = -0.0881
    self._YAW_MAX_OFFSET = 0.289
    self._YAW_MIN_OFFSET = -0.0246

    self._DCAM_UNCERTAIN_ALERT_THRESHOLD = 0.1
    self._DCAM_UNCERTAIN_ALERT_COUNT = int(60  / DT_DMON)
    self._DCAM_UNCERTAIN_RESET_COUNT = int(2  / DT_DMON)
    self._HI_STD_THRESHOLD = 0.3
    self._HI_STD_FALLBACK_TIME = int(10  / DT_DMON)  # fall back to wheel touch if model is uncertain for 10s
    self._DISTRACTED_FILTER_TS = 0.25  # 0.6Hz

    self._POSE_CALIB_MIN_SPEED = 13  # 30 mph
    self._POSE_OFFSET_MIN_COUNT = int(60 / DT_DMON)  # valid data counts before calibration completes, 1min cumulative
    self._POSE_OFFSET_MAX_COUNT = int(360 / DT_DMON)  # stop deweighting new data after 6 min, aka "short term memory"
    self._WHEELPOS_CALIB_MIN_SPEED = 11
    self._WHEELPOS_THRESHOLD = 0.5
    self._WHEELPOS_FILTER_MIN_COUNT = int(15 / DT_DMON) # allow 15 seconds to converge wheel side
    self._WHEELPOS_DATA_AVG = 0.03
    self._WHEELPOS_DATA_VAR = 3*5.5e-5
    self._WHEELPOS_MAX_COUNT = -1

    self._ALWAYS_ON_SLEEP_MAX_WARNINGS = 3
    self._ALWAYS_ON_SLEEP_MIN_TIME = 10.
    self._ALWAYS_ON_SLEEP_ALERT_COOLDOWN = 60.
    self._ALWAYS_ON_SLEEP_POSE_WINDOW = 5.
    self._ALWAYS_ON_SLEEP_PHONE_THRESH = 0.1
    self._ALWAYS_ON_SLEEP_POSE_RANGE = radians(15.)

class DriverPose:
  def __init__(self, settings):
    pitch_filter_raw_priors = (settings._PITCH_NATURAL_OFFSET, settings._PITCH_NATURAL_VAR, 2)
    yaw_filter_raw_priors = (settings._YAW_NATURAL_OFFSET, settings._YAW_NATURAL_VAR, 2)
    self.yaw = 0.
    self.pitch = 0.
    self.pitch_offsetter = RunningStatFilter(raw_priors=pitch_filter_raw_priors, max_trackable=settings._POSE_OFFSET_MAX_COUNT)
    self.yaw_offsetter = RunningStatFilter(raw_priors=yaw_filter_raw_priors, max_trackable=settings._POSE_OFFSET_MAX_COUNT)
    self.calibrated = False
    self.low_std = True
    self.cfactor_pitch = 1.
    self.cfactor_yaw = 1.
    self.steer_yaw_offset = 0.

class DriverBlink:
  def __init__(self):
    self.left = 0.
    self.right = 0.

class AlwaysOnSleepFilter:
  def __init__(self, settings):
    self.settings = settings
    self.window_size = int(settings._ALWAYS_ON_SLEEP_POSE_WINDOW / DT_DMON) + 1
    self.pose_samples = np.empty((self.window_size, 3))
    self.warning_cooldown = 0
    self.warning_count = 0
    self.reset()

  def reset(self):
    self.frames = 0
    self.warning = False

  def update(self, driver_data):
    self.pose_samples[self.frames % self.window_size] = driver_data.faceOrientation
    self.frames += 1
    if driver_data.sleepProb <= self.settings._SLEEP_THRESH or driver_data.phoneProb > self.settings._ALWAYS_ON_SLEEP_PHONE_THRESH or \
       np.ptp(self.pose_samples[:min(self.frames, self.window_size)], axis=0).max() > self.settings._ALWAYS_ON_SLEEP_POSE_RANGE:
      self.frames = 0

  def update_warning(self, enabled):
    self.warning_cooldown = max(0, self.warning_cooldown - 1)
    self.warning = enabled and self.warning_count < self.settings._ALWAYS_ON_SLEEP_MAX_WARNINGS and self.warning_cooldown == 0 and \
                   self.frames >= int(self.settings._ALWAYS_ON_SLEEP_MIN_TIME / DT_DMON) + 1
    if self.warning:
      self.warning_count += 1
      self.warning_cooldown = int(self.settings._ALWAYS_ON_SLEEP_ALERT_COOLDOWN / DT_DMON)

# model output refers to center of undistorted+leveled image
ref_undistorted_cam = DEVICE_CAMERAS[("tici", "ar0231")].cabin
cabin_undistorted_FL = 598.0
cabin_undistorted_W, cabin_undistorted_H = (ref_undistorted_cam.width, ref_undistorted_cam.height)

def face_orientation_from_model(orient_model, pos_model, rpy_calib):
  pitch_model = orient_model[0]
  yaw_model = orient_model[1]

  face_pixel_position = ((pos_model[0]+0.5)*cabin_undistorted_W, (pos_model[1]+0.5)*cabin_undistorted_H)
  yaw_focal_angle = atan2(face_pixel_position[0] - cabin_undistorted_W//2, cabin_undistorted_FL)
  pitch_focal_angle = atan2(face_pixel_position[1] - cabin_undistorted_H//2, cabin_undistorted_FL)

  pitch = pitch_model + pitch_focal_angle
  yaw = -yaw_model + yaw_focal_angle

  pitch -= rpy_calib[1]
  yaw -= rpy_calib[2]
  return pitch, yaw


class DriverMonitoring:
  def __init__(self, rhd_saved=False, settings=None, always_on=False, demo=False):
    # init policy settings
    self.settings = settings if settings is not None else DRIVER_MONITOR_SETTINGS(demo=demo)
    self.always_on_sleep_filter = AlwaysOnSleepFilter(self.settings)
    self.demo = demo

    # init driver status
    wheelpos_filter_raw_priors = (self.settings._WHEELPOS_DATA_AVG, self.settings._WHEELPOS_DATA_VAR, 2)
    self.wheelpos_offsetter = RunningStatFilter(raw_priors=wheelpos_filter_raw_priors, max_trackable=self.settings._WHEELPOS_MAX_COUNT)
    self.pose = DriverPose(settings=self.settings)
    self.blink = DriverBlink()
    self.phone_prob = 0.
    self.sleep_prob = 0.

    self.alert_level = AlertLevel.none
    self.always_on = always_on
    self.distracted_types = defaultdict(bool)
    self.driver_distracted = False
    self.driver_distraction_filter = FirstOrderFilter(0., self.settings._DISTRACTED_FILTER_TS, DT_DMON)
    self.wheel_on_right = False
    self.wheel_on_right_last = None
    self.wheel_on_right_default = rhd_saved
    self.face_detected = False
    self.sleep_alert_1_cnt = 0
    self.sleep_alert_1_cnt_cooldown = 0
    self.alert_3_cnt = 0
    self.cnt_since_alert_3 = 0
    self.no_response_timeout = int(self.settings._NO_RESPONSE_TIMEOUT / DT_DMON)
    self.no_response_cnt = 0
    self.lockout_active = not demo and Params().get_bool("DriverTooDistracted")
    self.lockout_count = Params().get("DriverLockoutCount") or 0
    self.lockout_duration = self.settings._LOCKOUT_TIMES[min(max(self.lockout_count - 1, 0), len(self.settings._LOCKOUT_TIMES) - 1)]
    self.lockout_time_elapsed = 0
    self.step_change = 0.
    self.active_policy = MonitoringPolicy.vision
    self.driver_interacting = False
    self.op_engaged_prev = False
    self.is_model_uncertain = False
    self.hi_stds = 0
    self.model_std_max = 0.
    self.threshold_alert_1 = 0.
    self.threshold_alert_2 = 0.
    self.dcam_uncertain_cnt = 0
    self.dcam_reset_cnt = 0

    self._reset_awareness()
    self._set_policy(MonitoringPolicy.vision)

  def _reset_awareness(self):
    self.awareness = 1.
    self.last_vision_awareness = 1.
    self.last_wheeltouch_awareness = 1.

  def _set_policy(self, target_policy):
    if self.active_policy == MonitoringPolicy.vision and self.awareness <= self.threshold_alert_2:
      if target_policy == MonitoringPolicy.vision:
        self.step_change = DT_DMON / self.settings._VISION_POLICY_ALERT_3_TIMEOUT
      else:
        self.step_change = 0.
      return  # no exploit after orange alert
    elif self.awareness <= 0.:
      return

    if target_policy == MonitoringPolicy.vision:
      # when falling back from passive mode to active mode, reset awareness to avoid false alert
      if self.active_policy != MonitoringPolicy.vision:
        self.last_wheeltouch_awareness = self.awareness
        self.awareness = self.last_vision_awareness

      self.threshold_alert_1 = 1. - self.settings._VISION_POLICY_ALERT_1_TIMEOUT / self.settings._VISION_POLICY_ALERT_3_TIMEOUT
      self.threshold_alert_2 = 1. - self.settings._VISION_POLICY_ALERT_2_TIMEOUT / self.settings._VISION_POLICY_ALERT_3_TIMEOUT
      self.step_change = DT_DMON / self.settings._VISION_POLICY_ALERT_3_TIMEOUT
      self.active_policy = MonitoringPolicy.vision
    else:
      if self.active_policy == MonitoringPolicy.vision:
        self.last_vision_awareness = self.awareness
        self.awareness = self.last_wheeltouch_awareness

      self.threshold_alert_1 = 1. - self.settings._WHEELTOUCH_POLICY_ALERT_1_TIMEOUT / self.settings._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT
      self.threshold_alert_2 = 1. - self.settings._WHEELTOUCH_POLICY_ALERT_2_TIMEOUT / self.settings._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT
      self.step_change = DT_DMON / self.settings._WHEELTOUCH_POLICY_ALERT_3_TIMEOUT
      self.active_policy = MonitoringPolicy.wheeltouch

  def _set_pose_strictness(self, brake_disengage_prob, car_speed):
    bp = brake_disengage_prob
    k1 = max(-0.00156*((car_speed-16)**2)+0.6, 0.2)
    bp_normal = max(min(bp / k1, 0.5),0)
    self.pose.cfactor_pitch = np.interp(bp_normal, [0, 0.5],
                                           [self.settings._POSE_PITCH_THRESHOLD_SLACK,
                                            self.settings._POSE_PITCH_THRESHOLD_STRICT]) / self.settings._POSE_PITCH_THRESHOLD
    self.pose.cfactor_yaw = np.interp(bp_normal, [0, 0.5],
                                           [self.settings._POSE_YAW_THRESHOLD_SLACK,
                                            self.settings._POSE_YAW_THRESHOLD_STRICT]) / self.settings._POSE_YAW_THRESHOLD

  def _get_distracted_types(self):
    self.distracted_types = defaultdict(bool)

    if not self.pose.calibrated:
      pitch_error = self.pose.pitch - self.settings._PITCH_NATURAL_OFFSET
      yaw_error = self.pose.yaw - self.settings._YAW_NATURAL_OFFSET
    else:
      pitch_error = self.pose.pitch - min(max(self.pose.pitch_offsetter.filtered_stat.mean(),
                                                       self.settings._PITCH_MIN_OFFSET), self.settings._PITCH_MAX_OFFSET)
      yaw_error = self.pose.yaw - min(max(self.pose.yaw_offsetter.filtered_stat.mean(),
                                                    self.settings._YAW_MIN_OFFSET), self.settings._YAW_MAX_OFFSET)
    pitch_error = 0 if pitch_error > 0 else abs(pitch_error) # no positive pitch limit

    if yaw_error * self.pose.steer_yaw_offset > 0: # unidirectional
      yaw_error = max(abs(yaw_error) - min(abs(self.pose.steer_yaw_offset), self.settings._POSE_YAW_STEER_MAX_OFFSET), 0.)
    else:
      yaw_error = abs(yaw_error)

    pitch_threshold = self.settings._POSE_PITCH_THRESHOLD * self.pose.cfactor_pitch if self.pose.calibrated else self.settings._PITCH_NATURAL_THRESHOLD
    yaw_threshold = self.settings._POSE_YAW_THRESHOLD * self.pose.cfactor_yaw

    self.distracted_types['pose'] = bool((pitch_error > pitch_threshold) or (yaw_error > yaw_threshold))
    self.distracted_types['eye'] = bool((self.blink.left + self.blink.right)*0.5 > self.settings._BLINK_THRESHOLD)
    self.distracted_types['phone'] = bool(self.phone_prob > self.settings._PHONE_THRESH)
    self.distracted_types['sleep'] = bool(self.sleep_prob > self.settings._SLEEP_THRESH)

  def _update_states(self, driver_state, cal_rpy, car_speed, op_engaged, lowspeed, demo_mode=False, steering_angle_deg=0.):
    if op_engaged != self.op_engaged_prev:
      self.always_on_sleep_filter.reset()
    self.op_engaged_prev = op_engaged

    rhd_pred = driver_state.wheelOnRightProb
    # calibrates only when there's movement and either face detected
    if car_speed > self.settings._WHEELPOS_CALIB_MIN_SPEED and (driver_state.leftDriverData.faceProb > self.settings._FACE_THRESHOLD or
                                          driver_state.rightDriverData.faceProb > self.settings._FACE_THRESHOLD):
      self.wheelpos_offsetter.push_and_update(rhd_pred)

    wheelpos_calibrated = self.wheelpos_offsetter.filtered_stat.n >= self.settings._WHEELPOS_FILTER_MIN_COUNT

    if wheelpos_calibrated or demo_mode:
      self.wheel_on_right = self.wheelpos_offsetter.filtered_stat.M > self.settings._WHEELPOS_THRESHOLD
    else:
      self.wheel_on_right = self.wheel_on_right_default # use default/saved if calibration is unfinished
    # make sure no switching when engaged
    if op_engaged and self.wheel_on_right_last is not None and self.wheel_on_right_last != self.wheel_on_right and not demo_mode:
      self.wheel_on_right = self.wheel_on_right_last
    driver_data = driver_state.rightDriverData if self.wheel_on_right else driver_state.leftDriverData
    if not all(len(x) > 0 for x in (driver_data.faceOrientation, driver_data.facePosition,
                                    driver_data.faceOrientationStd, driver_data.facePositionStd)):
      self.always_on_sleep_filter.reset()
      return

    self.face_detected = driver_data.faceProb > self.settings._FACE_THRESHOLD
    self.pose.pitch, self.pose.yaw = face_orientation_from_model(driver_data.faceOrientation, driver_data.facePosition, cal_rpy)
    steer_d = max(abs(steering_angle_deg) - self.settings._POSE_YAW_MIN_STEER_DEG, 0.)
    self.pose.steer_yaw_offset = radians(steer_d) * -np.sign(steering_angle_deg) * self.settings._POSE_YAW_STEER_FACTOR
    if self.wheel_on_right:
      self.pose.yaw *= -1
      self.pose.steer_yaw_offset *= -1
    self.wheel_on_right_last = self.wheel_on_right
    self.model_std_max = max(driver_data.faceOrientationStd[0], driver_data.faceOrientationStd[1])
    self.pose.low_std = self.model_std_max < self.settings._HI_STD_THRESHOLD
    self.blink.left = driver_data.leftBlinkProb * (driver_data.leftEyeProb > self.settings._EYE_THRESHOLD) \
                      * (driver_data.sunglassesProb < self.settings._SG_THRESHOLD)
    self.blink.right = driver_data.rightBlinkProb * (driver_data.rightEyeProb > self.settings._EYE_THRESHOLD) \
                      * (driver_data.sunglassesProb < self.settings._SG_THRESHOLD)
    self.phone_prob = driver_data.phoneProb
    self.sleep_prob = driver_data.sleepProb

    self._get_distracted_types()
    self.driver_distracted = any(self.distracted_types.values()) and driver_data.faceProb > self.settings._FACE_THRESHOLD and self.pose.low_std
    self.driver_distraction_filter.update(self.driver_distracted)

    # only update offsetter when driver is actively driving the car above a certain speed
    if self.face_detected and car_speed > self.settings._POSE_CALIB_MIN_SPEED and self.pose.low_std and (not op_engaged or not self.driver_distracted):
      self.pose.pitch_offsetter.push_and_update(self.pose.pitch)
      self.pose.yaw_offsetter.push_and_update(self.pose.yaw)

    self.pose.calibrated = self.pose.pitch_offsetter.filtered_stat.n >= self.settings._POSE_OFFSET_MIN_COUNT and \
                           self.pose.yaw_offsetter.filtered_stat.n >= self.settings._POSE_OFFSET_MIN_COUNT

    if self.face_detected and not self.driver_distracted:
      dcam_uncertain = self.model_std_max > self.settings._DCAM_UNCERTAIN_ALERT_THRESHOLD
      if dcam_uncertain and not lowspeed:
        self.dcam_uncertain_cnt += 1
        self.dcam_reset_cnt = 0
      else:
        self.dcam_reset_cnt += 1
        if self.dcam_reset_cnt > self.settings._DCAM_UNCERTAIN_RESET_COUNT:
          self.dcam_uncertain_cnt = 0

    self.is_model_uncertain = self.hi_stds >= self.settings._HI_STD_FALLBACK_TIME
    self._set_policy(MonitoringPolicy.vision if self.face_detected and not self.is_model_uncertain else MonitoringPolicy.wheeltouch)
    if self.face_detected:
      if self.pose.low_std:
        self.hi_stds = 0
        if not lowspeed:
          self.always_on_sleep_filter.update(driver_data)
        else:
          self.always_on_sleep_filter.reset()
      else:
        if not self.driver_distracted:
          self.hi_stds += 1
        self.always_on_sleep_filter.reset()
    else:
      self.always_on_sleep_filter.reset()

  def _update_events(self, driver_engaged, op_engaged, lowspeed, wrong_gear):
    self.always_on_sleep_filter.update_warning(self.active_policy == MonitoringPolicy.vision)
    self.sleep_alert_1_cnt_cooldown = max(self.sleep_alert_1_cnt_cooldown - 1, 0)
    alert_level_prev = self.alert_level
    self.alert_level = AlertLevel.none
    self.driver_interacting = driver_engaged

    # alerts in the driver camera preview don't count toward lockout
    if not self.demo and (self.alert_3_cnt >= self.settings._MAX_ALERT_3 or self.no_response_cnt >= self.settings._MAX_NO_RESPONSE):
      if not self.lockout_active:
        self.lockout_count += 1
        self.lockout_duration = self.settings._LOCKOUT_TIMES[min(self.lockout_count - 1, len(self.settings._LOCKOUT_TIMES) - 1)]
        Params().put("DriverLockoutCount", self.lockout_count)
      self.lockout_active = True

    if self.lockout_active and self.sleep_alert_1_cnt < self.settings._EXCESSIVE_SLEEP_ALERT_LOCKOUT_COUNT:
      self.lockout_time_elapsed += 1
      if self.lockout_time_elapsed > self.lockout_duration:
        self.lockout_active = False
        self.alert_3_cnt = 0
        self.cnt_since_alert_3 = 0
        self.no_response_cnt = 0
        self.lockout_time_elapsed = 0

    always_on_valid = self.always_on and not wrong_gear
    if (self.driver_interacting and self.awareness > 0 and self.active_policy == MonitoringPolicy.wheeltouch) or \
       (not always_on_valid and not op_engaged) or \
       (always_on_valid and not op_engaged and self.awareness <= 0):
      # always reset on disengage with normal mode; disengage resets only on red if always on
      self._reset_awareness()
      return

    awareness_prev = self.awareness
    _reaching_alert_1 = self.awareness - self.step_change <= self.threshold_alert_1
    _reaching_alert_3 = self.awareness - self.step_change <= 0
    lowspeed_exemption = lowspeed and _reaching_alert_1
    always_on_exemption = always_on_valid and not op_engaged and _reaching_alert_3

    if self.awareness > 0 and \
       ((self.driver_distraction_filter.x < 0.37 and self.face_detected and self.pose.low_std) or lowspeed_exemption):
      if self.driver_interacting:
        self._reset_awareness()
        return
      # only restore awareness when paying attention and alert is not red
      self.awareness = min(self.awareness + ((self.settings._TIMEOUT_RECOVERY_FACTOR_MAX-self.settings._TIMEOUT_RECOVERY_FACTOR_MIN)*
                                             (1.-self.awareness)+self.settings._TIMEOUT_RECOVERY_FACTOR_MIN)*self.step_change, 1.)
      if self.awareness == 1.:
        self.last_wheeltouch_awareness = min(self.last_wheeltouch_awareness + self.step_change, 1.)
      # don't display alert banner when awareness is recovering and has cleared orange
      if self.awareness > self.threshold_alert_2:
        return

    certainly_distracted = self.driver_distraction_filter.x > 0.63 and self.driver_distracted and self.face_detected
    maybe_distracted = self.is_model_uncertain or not self.face_detected

    if certainly_distracted or maybe_distracted:
      # should always be counting if distracted unless at low speed and reaching green
      # also will not be reaching 0 if DM is active when not engaged
      if not (lowspeed_exemption or always_on_exemption):
        self.awareness = max(self.awareness - self.step_change, -0.1)

    if self.awareness <= 0.:
      # terminal alert: disengagement required
      self.alert_level = AlertLevel.three
      if awareness_prev > 0.:
        self.alert_3_cnt += 1
        self.cnt_since_alert_3 = 0
      else:
        self.cnt_since_alert_3 += 1
      if self.cnt_since_alert_3 == self.no_response_timeout:
        self.no_response_cnt += 1
    else:
      if self.awareness <= self.threshold_alert_2:
        self.alert_level = AlertLevel.two
      elif self.awareness <= self.threshold_alert_1:
        self.alert_level = AlertLevel.one
        if alert_level_prev == AlertLevel.none and self.active_policy == MonitoringPolicy.vision and \
           certainly_distracted and self.distracted_types['sleep'] and self.sleep_alert_1_cnt_cooldown == 0:
          self.sleep_alert_1_cnt = min(self.sleep_alert_1_cnt + 1, self.settings._EXCESSIVE_SLEEP_ALERT_LOCKOUT_COUNT)
          self.sleep_alert_1_cnt_cooldown = int(self.settings._SLEEP_ALERT_1_CNT_COOLDOWN / DT_DMON)
          self.lockout_active |= self.sleep_alert_1_cnt >= self.settings._EXCESSIVE_SLEEP_ALERT_LOCKOUT_COUNT

  def get_state_packet(self, valid=True):
    # build driverMonitoringState packet
    dat = messaging.new_message('driverMonitoringState', valid=valid)
    dm = dat.driverMonitoringState

    dm.lockout = self.lockout_active
    dm.lockoutCount = self.lockout_count
    dm.lockoutUntilRestart = self.sleep_alert_1_cnt >= self.settings._EXCESSIVE_SLEEP_ALERT_LOCKOUT_COUNT
    if self.lockout_active and not dm.lockoutUntilRestart:
      dm.lockoutMinutesRemaining = max(1, round((self.lockout_duration - self.lockout_time_elapsed) * DT_DMON / 60.))
    dm.alert3Count = self.alert_3_cnt
    dm.sleepAlert1Count = self.sleep_alert_1_cnt
    dm.noResponseCount = self.no_response_cnt
    dm.noResponseForceDecel = self.alert_level == AlertLevel.three and self.cnt_since_alert_3 >= self.no_response_timeout
    dm.alwaysOn = self.always_on
    dm.alwaysOnLockout = self.always_on and self.awareness <= self.threshold_alert_2
    dm.alertLevel = self.alert_level
    dm.activePolicy = self.active_policy
    dm.isRHD = self.wheel_on_right
    dm.rhdCalibration.calibratedPercent = to_percent(self.wheelpos_offsetter.filtered_stat.n / self.settings._WHEELPOS_FILTER_MIN_COUNT)
    dm.rhdCalibration.offset = self.wheelpos_offsetter.filtered_stat.M

    dm.visionPolicyState.awarenessPercent = to_percent(self.last_vision_awareness if self.active_policy != MonitoringPolicy.vision else self.awareness)
    dm.visionPolicyState.awarenessStep = self.step_change if self.active_policy == MonitoringPolicy.vision else 0.
    dm.visionPolicyState.isDistracted = self.driver_distracted
    dm.visionPolicyState.distractedTypes.pose = self.distracted_types['pose']
    dm.visionPolicyState.distractedTypes.eye = self.distracted_types['eye']
    dm.visionPolicyState.distractedTypes.phone = self.distracted_types['phone']
    dm.visionPolicyState.distractedTypes.sleep = self.distracted_types['sleep']
    dm.visionPolicyState.faceDetected = self.face_detected
    dm.visionPolicyState.pose.pitch = self.pose.pitch
    dm.visionPolicyState.pose.yaw = self.pose.yaw
    dm.visionPolicyState.pose.calibrated = self.pose.calibrated
    dm.visionPolicyState.pose.pitchCalib.calibratedPercent = to_percent(self.pose.pitch_offsetter.filtered_stat.n / self.settings._POSE_OFFSET_MIN_COUNT)
    dm.visionPolicyState.pose.pitchCalib.offset = self.pose.pitch_offsetter.filtered_stat.M
    dm.visionPolicyState.pose.yawCalib.calibratedPercent = to_percent(self.pose.yaw_offsetter.filtered_stat.n / self.settings._POSE_OFFSET_MIN_COUNT)
    dm.visionPolicyState.pose.yawCalib.offset = self.pose.yaw_offsetter.filtered_stat.M
    dm.visionPolicyState.pose.uncertainty = self.model_std_max
    dm.visionPolicyState.wheeltouchFallbackPercent = to_percent(self.hi_stds / self.settings._HI_STD_FALLBACK_TIME)
    dm.visionPolicyState.uncertainOffroadAlertPercent = to_percent(self.dcam_uncertain_cnt / self.settings._DCAM_UNCERTAIN_ALERT_COUNT)
    dm.visionPolicyState.alwaysOnSleep.warning = self.always_on_sleep_filter.warning
    dm.visionPolicyState.alwaysOnSleep.validCount = self.always_on_sleep_filter.frames
    dm.visionPolicyState.alwaysOnSleep.cooldownCount = self.always_on_sleep_filter.warning_cooldown

    dm.wheeltouchPolicyState.awarenessPercent = to_percent(self.last_wheeltouch_awareness if self.active_policy == MonitoringPolicy.vision else self.awareness)
    dm.wheeltouchPolicyState.awarenessStep = 0. if self.active_policy == MonitoringPolicy.vision else self.step_change
    dm.wheeltouchPolicyState.driverInteracting = self.driver_interacting
    return dat

  def run_step(self, sm, demo=False):
    if demo:
      car_speed = 30
      enabled = True
      wrong_gear = False
      lowspeed = False
      driver_engaged = False
      brake_disengage_prob = 1.0
      steering_angle_deg = 0.0
      rpyCalib = [0., 0., 0.]
    else:
      car_speed = sm['carState'].vEgo
      enabled = sm['selfdriveState'].enabled
      wrong_gear = sm['carState'].gearShifter not in (car.CarState.GearShifter.drive, car.CarState.GearShifter.low)
      lowspeed = car_speed < self.settings._ALERT_MIN_SPEED
      driver_engaged = sm['carState'].steeringPressed or sm['carState'].gasPressed
      brake_disengage_prob = sm['modelV2'].meta.disengagePredictions.brakeDisengageProbs[0] # brake disengage prob in next 2s
      steering_angle_deg = sm['carState'].steeringAngleDeg
      rpyCalib = sm['extrinsicsCalibration'].rpyCalib

    self._set_pose_strictness(
      brake_disengage_prob=brake_disengage_prob,
      car_speed=car_speed,
    )

    # Parse data from dmonitoringmodeld
    self._update_states(
      driver_state=sm['driverStateV2'],
      cal_rpy=rpyCalib,
      car_speed=car_speed,
      op_engaged=enabled,
      lowspeed=lowspeed,
      demo_mode=demo,
      steering_angle_deg=steering_angle_deg,
    )

    # Update distraction events
    self._update_events(
      driver_engaged=driver_engaged,
      op_engaged=enabled,
      lowspeed=lowspeed,
      wrong_gear=wrong_gear,
    )
