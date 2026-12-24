import numpy as np
from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.desire_helper import LANE_CHANGE_SPEED_MIN

PLAN_GATE = [-0.5, 1.0]  # m/s the plan runs ahead of holding the current speed: no boost at 0.5 behind, full boost at 1 ahead
TURN_CURVATURE_MIN = 0.015
TURN_PLAN_LOOKAHEAD_S = 5.0
TURN_PLAN_Y_MIN = 6.0
TURN_PLAN_YAW_RATE_MIN = 0.25
TURN_DESIRE_PROB_MIN = 0.25
TURN_NAV_DISTANCE_MAX = 40.0
TURN_COOLDOWN_S = 2.0
TURN_NAV_MODIFIERS = ('left', 'right', 'sharp left', 'sharp right', 'uturn')


def get_accel_boost(personality=log.LongitudinalPersonality.standard):
  # extra accel on top of the model's in m/s^2, and the extra fraction of the model's accel when speeding up
  if personality==log.LongitudinalPersonality.relaxed:
    return 0.0, 0.0
  elif personality==log.LongitudinalPersonality.standard:
    return 0.15, 0.1
  elif personality==log.LongitudinalPersonality.aggressive:
    return 0.3, 0.2
  else:
    raise NotImplementedError("Longitudinal personality not supported")


def _in_intersection_or_turn(sm) -> bool:
  services = getattr(sm, 'services', sm)
  cs = sm['carState']
  model = sm['modelV2']
  if (cs.leftBlinker != cs.rightBlinker) and cs.vEgo < LANE_CHANGE_SPEED_MIN:
    return True
  curv = abs(model.action.desiredCurvature)
  if 'controlsState' in services:
    curv = max(curv, abs(sm['controlsState'].curvature))
  if curv > TURN_CURVATURE_MIN:
    return True
  des = model.meta.desireState
  if len(des) > log.Desire.turnRight and (des[log.Desire.turnLeft] + des[log.Desire.turnRight]) > TURN_DESIRE_PROB_MIN:
    return True
  pos_t = model.position.t
  if len(pos_t):
    for t, y in zip(pos_t, model.position.y, strict=False):
      if t < TURN_PLAN_LOOKAHEAD_S and abs(y) > TURN_PLAN_Y_MIN:
        return True
    for t, yr in zip(pos_t, model.orientationRate.z, strict=False):
      if t < TURN_PLAN_LOOKAHEAD_S and abs(yr) > TURN_PLAN_YAW_RATE_MIN:
        return True
  if 'navInstruction' in services and sm.valid['navInstruction'] and sm.alive['navInstruction']:
    ni = sm['navInstruction']
    if ni.maneuverDistance <= TURN_NAV_DISTANCE_MAX and str(ni.maneuverModifier).lower() in TURN_NAV_MODIFIERS:
      return True
  return False


class AccelBoost:
  def __init__(self, dt=DT_MDL):
    self.dt = dt
    self.plan_ahead_filter = FirstOrderFilter(0.0, 0.3, dt, initialized=False)  # smooths 1-3 frame blips in the plan
    self.bias_filter = FirstOrderFilter(0.0, 1.0, dt)  # the bias drops at once when the plan slows and comes back over ~1 s
    self.turn_cooldown = 0.0

  def reset(self):
    self.plan_ahead_filter.initialized = False
    self.bias_filter.x = 0.0
    self.turn_cooldown = 0.0

  def update(self, sm, output_a_target_e2e, curve_offset):
    bias, gain = get_accel_boost(sm['selfdriveState'].personality)
    pos = sm['modelV2'].position
    # m/s the plan's average speed over the next 10 s (distance / time) runs ahead of the current speed
    plan_ahead = pos.x[-1] / pos.t[-1] - max(sm['carState'].vEgo, 1.0) if len(pos.x) else PLAN_GATE[0]
    self.plan_ahead_filter.update(plan_ahead)
    if _in_intersection_or_turn(sm):
      self.turn_cooldown = TURN_COOLDOWN_S
    else:
      self.turn_cooldown = max(0.0, self.turn_cooldown - self.dt)
    gate = np.interp(self.plan_ahead_filter.x, PLAN_GATE, [0.0, 1.0]) if (curve_offset == 0.0 and self.turn_cooldown == 0.0) else 0.0
    self.bias_filter.x = min(self.bias_filter.x, bias * gate)  # drop at once when a slowdown shows up in the plan
    self.bias_filter.update(bias * gate)  # come back slowly once it clears

    gas_boost = gate * gain * max(output_a_target_e2e, 0.0)  # boost gas only while the road ahead is clear, braking is left to the model
    return output_a_target_e2e + gas_boost + self.bias_filter.x
