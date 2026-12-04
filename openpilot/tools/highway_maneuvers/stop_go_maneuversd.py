#!/usr/bin/env python3
"""Stop and go launches: hold the car stopped, then step aTarget straight to a launch accel and hold it for GO_TIME.

Two holds:
  stopped    shouldStop, the way openpilot normally stops: controls send the car's stopAccel (-2.0 on Toyota)
  max brake  aTarget -3.5 with shouldStop off: controls run the pid state and send it, ACCEL_MIN on Toyota
Every launch runs twice, in two passes over the list. Any driver input or disengaging during the hold or the launch
aborts it, and it repeats once the car is stopped and engaged again.
"""
from dataclasses import dataclass

from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

HOLD_TIME = 3.0  # s, stopped, engaged and off the pedals at the hold command before the launch
GO_TIME = 3.0  # s, at the launch accel
MAX_BRAKE = -3.5  # m/s^2, Toyota's ACCEL_MIN (a car with a higher minimum clips it)
SETUP_DECEL = -1.5  # m/s^2, bringing the car to a stop between launches
SETUP_STOP_SPEED = 1.0  # m/s, shouldStop below this while stopping
MESSAGE_TIME = 1.0  # s

# 0.12 is one Toyota accel frame at the 4 m/s^3 rate limit
STOPPED_TARGETS = (0.12, 0.5, 1.0, 2.0)
MAX_BRAKE_TARGETS = (0.12, 0.5, 1.0, 2.0)
PASSES = 2

HOLD_LABELS = {'stopped': '-2 (stopped)', 'max_brake': '-3.5 (max brake)'}


def description(hold: str, target: float) -> str:
  # generate_report.py parses this
  return f"launch: hold {HOLD_LABELS[hold]}, go +{target:g}m/s^2"


@dataclass
class Launch:
  hold: str  # 'stopped' or 'max_brake'
  target: float

  phase: str = 'setup'  # setup -> hold -> go -> done
  frames: int = 0

  @property
  def description(self) -> str:
    return description(self.hold, self.target)

  @property
  def active(self) -> bool:
    return self.phase in ('hold', 'go')

  def reset(self):
    self.phase = 'setup'
    self.frames = 0

  def remaining(self) -> float:
    return max((HOLD_TIME if self.phase == 'hold' else GO_TIME) - self.frames * DT_MDL, 0.)

  def hold_command(self) -> tuple[float, bool]:
    return (MAX_BRAKE, False) if self.hold == 'max_brake' else (0., True)

  def update(self, v_ego: float, standstill: bool, ready: bool) -> tuple[float, bool]:
    """ready: engaged and off the pedals. Returns aTarget and shouldStop"""
    if self.phase == 'go':
      self.frames += 1
      if self.frames * DT_MDL >= GO_TIME:
        self.phase = 'done'
      return self.target, False

    if self.phase == 'done':
      return SETUP_DECEL, v_ego < SETUP_STOP_SPEED

    if not (standstill and ready):
      # bring the car to a stop; max brake is only ever commanded at standstill
      self.reset()
      return SETUP_DECEL, v_ego < SETUP_STOP_SPEED

    if self.phase == 'setup':
      self.phase = 'hold'
      self.frames = 0
    self.frames += 1
    if self.frames * DT_MDL > HOLD_TIME:
      self.phase = 'go'
      self.frames = 1
      return self.target, False
    return self.hold_command()


def launches() -> list[Launch]:
  one_pass = [Launch('stopped', a) for a in STOPPED_TARGETS] + [Launch('max_brake', a) for a in MAX_BRAKE_TARGETS]
  return [Launch(m.hold, m.target) for _ in range(PASSES) for m in one_pass]


class LaunchRunner:
  """Steps through launches. Driver input or disengaging during a hold or launch aborts it, and it repeats."""
  def __init__(self, maneuvers: list[Launch]):
    self.maneuvers = iter(maneuvers)
    self.maneuver: Launch | None = next(self.maneuvers, None)
    self.complete_cnt = 0
    self.aborted_cnt = 0
    self.abort_reason = ''

  def update(self, v_ego: float, standstill: bool, long_active: bool, gas_pressed: bool,
             brake_pressed: bool) -> tuple[float, bool, str, str]:
    """Returns aTarget, shouldStop and alert text 1 and 2"""
    m = self.maneuver
    if m is None:
      return SETUP_DECEL, v_ego < SETUP_STOP_SPEED, 'Maneuvers Finished', ''

    ready = long_active and not gas_pressed and not brake_pressed
    if m.active and not ready:
      self.abort_reason = 'gas pressed' if gas_pressed else 'brake pressed' if brake_pressed else 'disengaged'
      self.aborted_cnt = int(MESSAGE_TIME / DT_MDL)
      m.reset()

    if self.complete_cnt > 0:
      self.complete_cnt -= 1
      accel, should_stop = m.update(v_ego, standstill, ready)
      if self.complete_cnt == 0:
        self.maneuver = next(self.maneuvers, None)
      return accel, should_stop, 'Complete', m.description

    accel, should_stop = m.update(v_ego, standstill, ready)
    if m.phase == 'done':
      self.complete_cnt = int(MESSAGE_TIME / DT_MDL)
      return accel, should_stop, 'Complete', m.description
    if m.phase == 'hold':
      return accel, should_stop, f'Active hold {HOLD_LABELS[m.hold]} {m.remaining():.1f}s', m.description
    if m.phase == 'go':
      return accel, should_stop, f'Active go +{m.target:g}m/s^2 {m.remaining():.1f}s', m.description

    if self.aborted_cnt > 0:
      self.aborted_cnt -= 1
      text1 = f'Aborted ({self.abort_reason}), will repeat'
    elif not long_active:
      text1 = 'Engage to continue'
    elif not standstill:
      text1 = 'Stopping'
    else:
      text1 = 'Release the pedals'
    return accel, should_stop, text1, m.description


def main():
  params = Params()
  cloudlog.info("stop_go_maneuversd is waiting for CarParams")
  params.get("CarParams", block=True)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'selfdriveState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['longitudinalPlan', 'driverAssistance', 'alertDebug'])
  runner = LaunchRunner(launches())

  while True:
    sm.update()
    CS = sm['carState']
    v_ego = max(CS.vEgo, 0.)
    accel, should_stop, text1, text2 = runner.update(v_ego, CS.standstill, sm['carControl'].longActive, CS.gasPressed, CS.brakePressed)

    alert_msg = messaging.new_message('alertDebug')
    alert_msg.valid = True
    alert_msg.alertDebug.alertText1 = text1
    alert_msg.alertDebug.alertText2 = text2
    pm.send('alertDebug', alert_msg)

    plan_send = messaging.new_message('longitudinalPlan')
    plan_send.valid = sm.all_checks()
    plan = plan_send.longitudinalPlan
    plan.aTarget = accel
    plan.shouldStop = should_stop
    plan.allowBrake = True
    plan.allowThrottle = True
    plan.hasLead = True
    plan.speeds = [float(v_ego)]
    pm.send('longitudinalPlan', plan_send)

    assistance_send = messaging.new_message('driverAssistance')
    assistance_send.valid = True
    pm.send('driverAssistance', assistance_send)


if __name__ == "__main__":
  main()
