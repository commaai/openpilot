import numpy as np
from opendbc.car.structs import car
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N
from openpilot.common.pid import PIDController
from openpilot.selfdrive.modeld.constants import ModelConstants

CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]

LongCtrlState = car.CarControl.Actuators.LongControlState


def long_control_state_trans(active, long_control_state, should_stop, brake_pressed, cruise_standstill):
  starting_condition = (not should_stop and
                        not cruise_standstill and
                        not brake_pressed)

  if not active:
    long_control_state = LongCtrlState.off

  else:
    if long_control_state == LongCtrlState.off:
      if not starting_condition:
        long_control_state = LongCtrlState.stopping
      else:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.stopping:
      if starting_condition:
        long_control_state = LongCtrlState.pid

    elif long_control_state == LongCtrlState.pid:
      if should_stop:
        long_control_state = LongCtrlState.stopping

  return long_control_state

class LongControl:
  def __init__(self, CP):
    self.CP = CP
    self.long_control_state = LongCtrlState.off
    self.pid = PIDController(0.0, (CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV),
                             rate=1 / DT_CTRL)
    self.last_output_accel = 0.0

  def reset(self):
    self.pid.reset()

  def update(self, active, CS, a_target, should_stop, accel_limits):
    """Update longitudinal control. This updates the state machine and runs a PID loop"""
    self.pid.neg_limit = accel_limits[0]
    self.pid.pos_limit = accel_limits[1]

    self.long_control_state = long_control_state_trans(active, self.long_control_state, should_stop,
                                                       CS.brakePressed, CS.cruiseState.standstill)
    if self.long_control_state == LongCtrlState.off:
      self.reset()
      output_accel = 0.

    elif self.long_control_state == LongCtrlState.stopping:
      output_accel = self.last_output_accel
      if output_accel > self.CP.stopAccel:
        output_accel = min(output_accel, 0.0)
        # TODO: can we just go straight to stopAccel?
        output_accel -= 1.0 * DT_CTRL  # m/s^2/s while trying to stop
      self.reset()

    else:  # LongCtrlState.pid
      error = a_target - CS.aEgo
      freeze_integrator = False
      if getattr(self.CP, 'brand', '') == 'ford':
        if CS.standstill and a_target > 0.0:
          # Ford ABS Auto-Hold keeps VehStop=1 (aEgo=0) for ~0.6-0.8 s during launch release;
          # freezing pid.i prevents positive integrator windup from lurching on launch.
          freeze_integrator = True
          if self.pid.i > 0.0:
            self.pid.i = 0.0
        elif (CS.standstill or CS.vEgo < 0.5) and a_target <= 0.0:
          # At stop achievement, KF1D aEgo lags negative while a_target eases toward 0.0;
          # prevent positive PID integrator hangover from commanding forward push after stopping.
          if self.pid.i > 0.0:
            self.pid.i = 0.0
          if error > 0.0:
            freeze_integrator = True
        elif not CS.standstill and a_target < -0.5:
          # Prevent Ford hydraulic brake-booster + KF1D lag (~0.35 s) from winding pid.i past
          # -0.20 m/s^2 on normal firm stops, while keeping full emergency authority when
          # braking falls >0.8 m/s^2 short of a_target.
          if error < 0.0 and error > -0.8 and self.pid.i <= -0.20:
            freeze_integrator = True
            self.pid.i = max(self.pid.i, -0.20)
          elif error > 0.15 and self.pid.i < 0.0:
            # Unwind negative brake integrator promptly as braking eases so brakes release cleanly.
            self.pid.i = min(0.0, self.pid.i + 1.2 * DT_CTRL)
      output_accel = self.pid.update(error, speed=CS.vEgo,
                                     feedforward=a_target,
                                     freeze_integrator=freeze_integrator)

    self.last_output_accel = np.clip(output_accel, accel_limits[0], accel_limits[1])
    return self.last_output_accel
