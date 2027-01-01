from collections import deque
import math

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.latcontrol import LatControl

# TODO This is speed dependent
STEER_ANGLE_SATURATION_THRESHOLD = 2.5  # Degrees


class LatControlAngle(LatControl):
  def __init__(self, CP, CI, dt):
    super().__init__(CP, CI, dt)
    self.sat_check_min_speed = 5.
    self.use_steer_limited_by_safety = CP.brand in ("tesla", "hyundai")
    # FOPDT delay-aligned expected steering angle tracker for angle EPS platforms without safety flags
    # (prevents normal 0.15-0.5 s turn-entry lag from false-triggering saturation).
    self._des_history: deque[float] = deque(maxlen=max(10, int(round(1.0 / max(dt, 1e-3)))))
    self._expected_angle_deg: float | None = None

  def reset(self):
    super().reset()
    self._des_history.clear()
    self._expected_angle_deg = None

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay):
    angle_log = log.ControlsState.LateralAngleState.new_message()

    if not active:
      angle_log.active = False
      angle_steers_des = float(CS.steeringAngleDeg)
      self._des_history.clear()
      self._expected_angle_deg = angle_steers_des
    else:
      angle_log.active = True
      angle_steers_des = math.degrees(VM.get_steer_from_curvature(-desired_curvature, CS.vEgo, params.roll))
      angle_steers_des += params.angleOffsetDeg
      if math.isfinite(angle_steers_des):
        self._des_history.append(angle_steers_des)
        if math.isfinite(lat_delay) and lat_delay > 0.02 and len(self._des_history) > 0:
          d_clamped = min(max(float(lat_delay), 0.0), 0.65)
          tau = min(0.12, 0.45 * d_clamped)
          dead_time = max(0.0, d_clamped - tau)
          delay_ticks = min(len(self._des_history) - 1, int(round(dead_time / max(self.dt, 1e-3))))
          des_delayed = self._des_history[-1 - delay_ticks]
          alpha = 1.0 - math.exp(-self.dt / max(tau, 1e-3))
          if self._expected_angle_deg is None or not math.isfinite(self._expected_angle_deg):
            self._expected_angle_deg = float(CS.steeringAngleDeg) if math.isfinite(CS.steeringAngleDeg) else angle_steers_des
          self._expected_angle_deg += alpha * (des_delayed - self._expected_angle_deg)
        else:
          self._expected_angle_deg = angle_steers_des
      else:
        self._des_history.clear()
        self._expected_angle_deg = None

    if self.use_steer_limited_by_safety:
      # these cars' carcontrollers calculate max lateral accel and jerk, so we can rely on carOutput for saturation
      angle_control_saturated = steer_limited_by_safety
    else:
      # Require BOTH instantaneous and FOPDT delay-aligned expected angle errors to exceed threshold:
      # - Fast/responsive EPS already tracking angle_steers_des never false-triggers on lagged expected_deg.
      # - Lagged EPS smoothly tracking expected_deg never false-triggers on normal turn-entry lag.
      # - Genuine sustained EPS torque/angle walls exceed BOTH cleanly.
      expected_deg = angle_steers_des if self._expected_angle_deg is None else self._expected_angle_deg
      angle_control_saturated = (
        math.isfinite(angle_steers_des)
        and math.isfinite(expected_deg)
        and math.isfinite(CS.steeringAngleDeg)
        and abs(angle_steers_des - CS.steeringAngleDeg) > STEER_ANGLE_SATURATION_THRESHOLD
        and abs(expected_deg - CS.steeringAngleDeg) > STEER_ANGLE_SATURATION_THRESHOLD
      )
    angle_log.saturated = bool(self._check_saturation(angle_control_saturated, CS, False, curvature_limited))
    angle_log.steeringAngleDeg = float(CS.steeringAngleDeg)
    angle_log.steeringAngleDesiredDeg = angle_steers_des
    return 0, float(angle_steers_des), angle_log
