#!/usr/bin/env python3
"""Stop and go launches: hold the car stopped, then step aTarget straight to a launch accel and hold it for GO_TIME.

Two holds:
  stopped    shouldStop, the way openpilot normally stops: controls send the car's stopAccel (-2.0 on Toyota)
  max brake  aTarget -3.5 with shouldStop off: controls run the pid state and send it, ACCEL_MIN on Toyota
Every launch runs twice, in two passes over the list. Any driver input or disengaging during the hold or the launch
aborts it, and it repeats once the car is stopped and engaged again.

Variants (Toyota, needs opendbc's toyota-long-tune-variants hook): with CONFIG_PATH present, every launch also runs
once per configured variant of the car controller's launch, interleaved so each variant sees similar holds. The daemon
keeps VARIANT_PATH up to date with the current launch's variant and deletes it when done. Example CONFIG_PATH:
  {"holds": ["max_brake", "stopped"], "targets": [0.5, 1.0], "passes": 2,
   "variants": [{"name": "current"},
                {"name": "pb_small_0.15", "brake_mode_cmd": 0.15, "cancel_until_moving": false},
                {"name": "jump0_ramp", "brake_mode_cmd": "ramp", "ramp_rate": 4.0, "brake_mode_pb_until": 0.3, "cancel_until_moving": false},
                {"name": "rs_hold", "hold_release_standstill": false, "brake_mode_cmd": 0.15, "cancel_until_moving": false}]}
Variant keys are the fields of opendbc's LongVariant. A variant that holds in the PCM's standstill gets
" (pcm standstill)" added to its name, which the report uses to accept that hold.
"""
import json
import os
from dataclasses import dataclass, field

from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

HOLD_TIME = 3.0  # s, stopped, engaged and off the pedals at the hold command before the launch
GO_TIME = 3.0  # s, at the launch accel
MAX_BRAKE = -3.5  # m/s^2, Toyota's ACCEL_MIN (a car with a higher minimum clips it)
SETUP_DECEL = -1.5  # m/s^2, bringing the car to a stop between launches
SETUP_STOP_SPEED = 1.0  # m/s, shouldStop below this while stopping
COAST_TIME = 1.0  # s, coast after a launch before braking to the next stop, so the next variant is adopted while moving
MESSAGE_TIME = 1.0  # s

# 0.12 is one Toyota accel frame at the 4 m/s^3 rate limit
STOPPED_TARGETS = (0.12, 0.5, 1.0, 2.0)
MAX_BRAKE_TARGETS = (0.12, 0.5, 1.0, 2.0)
PASSES = 2

HOLD_LABELS = {'stopped': '-2 (stopped)', 'max_brake': '-3.5 (max brake)'}

CONFIG_PATH = '/data/stop_go_variants.json'  # overrides the config shipped next to this file
SHIPPED_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stop_go_variants.json')
VARIANT_PATH = '/dev/shm/toyota_long_variant.json'  # read by opendbc's Toyota CarController (variants branch)
VARIANT_WRITE_FRAMES = 10  # 0.5 s
PCM_STANDSTILL_TAG = ' (pcm standstill)'


def description(hold: str, target: float, variant: str | None = None) -> str:
  # generate_report.py parses this
  return f"launch: hold {HOLD_LABELS[hold]}, go +{target:g}m/s^2" + (f" [{variant}]" if variant else "")


@dataclass
class Launch:
  hold: str  # 'stopped' or 'max_brake'
  target: float
  variant: dict | None = field(default=None)  # LongVariant fields for the car controller, None for its default

  phase: str = 'setup'  # setup -> hold -> go -> done
  frames: int = 0

  @property
  def variant_name(self) -> str | None:
    if self.variant is None:
      return None
    return self.variant['name'] + (PCM_STANDSTILL_TAG if self.variant.get('hold_release_standstill') is False else '')

  @property
  def description(self) -> str:
    return description(self.hold, self.target, self.variant_name)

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
        self.frames = 0
      return self.target, False

    if self.phase == 'done':
      self.frames += 1
      if self.frames * DT_MDL < COAST_TIME:
        return 0., False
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


def load_config(path: str | None = None) -> tuple[list[Launch], str]:
  """Launches from the variants config (CONFIG_PATH, else the shipped one), interleaved (pass > hold > target > variant).
  Returns the default launch list, and an error text if the config is invalid."""
  if path is None:
    path = CONFIG_PATH if os.path.exists(CONFIG_PATH) else SHIPPED_CONFIG_PATH
  if not os.path.exists(path):
    return launches(), ''
  try:
    with open(path) as f:
      cfg = json.load(f)
    from opendbc.car.toyota.carcontroller import LongVariant  # only in opendbc's toyota-long-tune-variants
    variants = cfg['variants']
    names = [v['name'] for v in variants]
    assert len(set(names)) == len(names), 'variant names must be unique'
    for v in variants:
      LongVariant.parse(v)
    holds = cfg.get('holds', ['stopped', 'max_brake'])
    assert all(h in HOLD_LABELS for h in holds), f'holds must be in {list(HOLD_LABELS)}'
    targets = [float(t) for t in cfg.get('targets', STOPPED_TARGETS)]
    assert all(0 < t <= 2.0 for t in targets), 'targets must be in (0, 2]'
    passes = int(cfg.get('passes', PASSES))
    return [Launch(h, t, v) for _ in range(passes) for h in holds for t in targets for v in variants], ''
  except Exception as e:
    return launches(), f'Config error: {e}'[:120]


class VariantWriter:
  """Keeps VARIANT_PATH holding the current launch's variant (rewritten every VARIANT_WRITE_FRAMES, atomically) and
  removes it when there is none"""
  def __init__(self, path: str = VARIANT_PATH):
    self.path = path
    self.frame = 0
    self.last: dict | None = None

  def update(self, variant: dict | None):
    if variant is None:
      self.clear()
      return
    if variant != self.last:
      self.frame = 0  # write a change at once
    self.last = variant
    if self.frame % VARIANT_WRITE_FRAMES == 0:
      tmp = self.path + '.tmp'
      with open(tmp, 'w') as f:
        json.dump(variant, f)
      os.replace(tmp, self.path)
    self.frame += 1

  def clear(self):
    self.frame = 0
    self.last = None
    try:
      os.remove(self.path)
    except FileNotFoundError:
      pass


class LaunchRunner:
  """Steps through launches. Driver input or disengaging during a hold or launch aborts it, and it repeats."""
  def __init__(self, maneuvers: list[Launch]):
    self.queue = list(maneuvers)
    self.maneuvers = iter(self.queue)
    self.maneuver: Launch | None = next(self.maneuvers, None)
    self.index = 0
    self.complete_cnt = 0
    self.aborted_cnt = 0
    self.abort_reason = ''
    self.maneuver_started = False

  @property
  def variant_to_send(self) -> dict | None:
    """the current launch's variant, or the next one's as soon as the current launch's go has ended"""
    m = self.maneuver
    if m is None:
      return None
    if m.phase == 'done' and self.index + 1 < len(self.queue):
      return self.queue[self.index + 1].variant
    return m.variant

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
        self.index += 1
      return accel, should_stop, 'Complete', m.description

    accel, should_stop = m.update(v_ego, standstill, ready)
    if m.phase == 'done':
      self.complete_cnt = int(MESSAGE_TIME / DT_MDL)
      return accel, should_stop, 'Complete', m.description
    if m.phase in ('hold', 'go'):
      self.maneuver_started = True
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
  maneuvers, config_error = load_config()
  if config_error:
    cloudlog.error(f"stop_go_maneuversd: {config_error}")
  runner = LaunchRunner(maneuvers)
  writer = VariantWriter()

  try:
    while True:
      step(sm, pm, runner, writer, config_error)
  finally:
    writer.clear()


def step(sm, pm, runner, writer, config_error):
  sm.update()
  CS = sm['carState']
  v_ego = max(CS.vEgo, 0.)
  accel, should_stop, text1, text2 = runner.update(v_ego, CS.standstill, sm['carControl'].longActive, CS.gasPressed, CS.brakePressed)
  writer.update(runner.variant_to_send)
  if config_error and not runner.maneuver_started:
    text1, text2 = config_error, 'running the default launches without variants'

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
