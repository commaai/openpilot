"""The street around the car from behind and above, in place of the camera. realityviewd draws the street and our own car and may be late: the last
picture stays until the next one comes. The path is drawn here, from where that picture looks, under our own car."""
from typing import NamedTuple

import numpy as np
import raylib_nb as rl

from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.modeld.parallax.reality.memory import Pictures, Wish
from openpilot.selfdrive.modeld.parallax.reality.pose import EYE, WIDTH, project, swung, wrap
from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
from openpilot.selfdrive.ui.onroad.model_renderer import path_meters
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import MouseEvent, gui_app
from openpilot.system.ui.lib.polygon import Gradient, draw_polygon
from openpilot.system.ui.widgets import Widget

STALE_SECONDS = 7.0
EDGE = 48  # px at the left and right edge of the screen that keep their own swipes: to the home screen and the bookmark
MOVED = 12  # px, less is a tap
SWIPE_ANGLE = np.pi / WIDTH  # radians per px: a swipe over the whole screen goes half way around the car
SWIPE_HEIGHT = np.log(10.0) / 240  # a swipe down over the whole screen lifts the camera to ten times the height
HEIGHT_RANGE = 0.5, 30.0  # m over the road
TOUCHED_SECONDS = 1.0  # after the last touch new pictures still go before new moments
RETURN_SECONDS = 3.5  # after the last touch the view glides back
GLIDE_ANGLE, GLIDE_HEIGHT = np.radians(45), np.log(2.0)  # the most that it turns, and changes its height, from one picture to the next
FADE_SECONDS = 0.35  # from one picture to the next

TURN_GAIN, TURN_MAX, TURN_DEADBAND = 1.7, np.radians(40), np.radians(4)  # the view turns into the planned path

PATH_START, PATH_START_BACK, PATH_END, PATH_WIDTH, PATH_ALPHA = 2.4, 3.2, 90.0, 0.92, 0.62  # m, and PATH_WIDTH to each side
# m of it that are drawn: not seen up to here, at full strength from here on. A standing car's plan is short and points anywhere
PATH_FAINT, PATH_FULL = 2.0, 3.0
SLOPES_AT = np.geomspace(1.0, PATH_END, 24)  # m along the path
SLOPE_SECONDS = 0.3  # hills change more slowly than bumps
PATH_COLORS = {UIStatus.DISENGAGED: rl.Color(205, 212, 220, 255), UIStatus.OVERRIDE: rl.Color(255, 255, 255, 255),
               UIStatus.ENGAGED: rl.Color(40, 225, 130, 255)}
BRAKE_ACCEL = -0.4  # m/s^2


class Scene(NamedTuple):
  number: int  # of the picture
  since: float  # s, when it came
  street: np.ndarray
  own_car: np.ndarray  # our own car alone
  seen_from: tuple[float, float]  # angle and height


def mixed(before: np.ndarray, after: np.ndarray, part: float) -> np.ndarray:
  """uint8 pictures, part 0 to 1: from the one to the other"""
  k = round(256 * part)
  return ((before.astype(np.uint16) * (256 - k) + after.astype(np.uint16) * k) >> 8).astype(np.uint8)


def blit(picture: np.ndarray, target: rl.Rectangle):
  """uint8 [h, w, 4] on the screen, the colors already times their cover"""
  h, w = picture.shape[:2]
  rl.cpu.target_raylib()
  rl.cpu.blit(picture, w, h, 4 * w, False, rl.Rectangle(0, 0, w, h), target, rl.Vector2(0, 0), 0.0, rl.WHITE, w != target.width)


def glide_left(step: int, steps: int) -> float:
  """how much of the way back is left after this step: slow at both ends"""
  t = step / steps
  return 1 - t * t * (3 - 2 * t)


def turn_of(path: np.ndarray, v_ego: float) -> float | None:
  """how far the view turns to the left for a planned path [n, 3], None when the path is too short to tell"""
  far = path_meters(path[:, 0], path[:, 1])
  if far[-1] < 4.0:
    return None
  s = min(14.0, max(6.0, 1.6 * v_ego), far[-1])
  a = np.clip(TURN_GAIN * np.arctan2(np.interp(s, far, path[:, 1]), max(np.interp(s, far, path[:, 0]), 0.3)), -TURN_MAX, TURN_MAX)
  return float(np.sign(a) * max(abs(a) - TURN_DEADBAND, 0.0))


def path_of(model, mount_pitch: float = 0.0) -> np.ndarray | None:
  """the planned path in the view's frame [n, 3] (ahead, left, up): the Parallax head's when modeld sends one.
  mount_pitch: the net draws the street level with the comma, not with the road"""
  plan, position = model.parallaxPlan, model.position
  x, y, z = np.array(position.x), -np.array(position.y), -np.array(position.z)
  if len(plan.x) and len(plan.x) == len(plan.y):
    # the head has no height: the driving model's road height after the same m along the path. x can go back in a tight turn
    px, py = np.r_[0.0, plan.x], -np.r_[0.0, plan.y]
    x, y, z = px, py, np.interp(path_meters(px, py), path_meters(x, y), z) if len(x) else np.zeros(len(px))
  path = np.stack((x, y, z), 1)
  if len(path) < 2 or not np.isfinite(path).all():
    return None
  path[:, 2] += path[:, 0] * np.tan(mount_pitch) - path[0, 2]
  return path


class Slopes:
  """The plan's height nods with the car over bumps, the view does not. The path's mean slope up to each distance, made slow, keeps it on the road"""
  def __init__(self):
    self._slopes = np.zeros(len(SLOPES_AT))
    self._known = 0  # so many of them the path before reached
    self._last = float('-inf')

  def steady(self, path: np.ndarray, now: float) -> np.ndarray:
    far = path_meters(path[:, 0], path[:, 1])
    if far[-1] < SLOPES_AT[0]:
      return path
    slopes = np.interp(SLOPES_AT, far, path[:, 2] / np.maximum(far, 0.1))
    if now - self._last < 1.0:
      known = slice(self._known)
      slopes[known] += (self._slopes[known] - slopes[known]) * np.exp((self._last - now) / SLOPE_SECONDS)
    self._slopes, self._known, self._last = slopes, np.searchsorted(SLOPES_AT, far[-1]) + 1, now
    return np.column_stack((path[:, :2], far * np.interp(far, SLOPES_AT, slopes)))


def shown_part(path: np.ndarray) -> tuple[float, float]:
  """from where to where the path is drawn, m along it"""
  far = path_meters(path[:, 0], path[:, 1])
  return PATH_START_BACK if path[-1, 0] < -0.5 else PATH_START, min(far[-1], PATH_END)


def outline_of(path: np.ndarray, seen_from: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
  """the path as a band on the screen: its outline [n, 2], and the middle of its near and of its far end, in px"""
  far = path_meters(path[:, 0], path[:, 1])
  start, end = shown_part(path)
  if end < start + 0.1:
    return None
  s = np.geomspace(start, end, 40)
  points = np.stack([np.interp(s, far, path[:, k]) for k in range(3)], 1)
  way = np.gradient(points[:, :2], axis=0)
  way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-9
  side = np.stack((-way[:, 1], way[:, 0], np.zeros(len(way))), 1) * PATH_WIDTH
  eye, at = swung(*seen_from)
  (left, depth_left), (right, depth_right), (middle, _) = (project(points + k * side, eye, at) for k in (1, -1, 0))
  in_front = np.minimum(depth_left, depth_right) > 1.0
  n = len(s) if in_front.all() else int(np.argmin(in_front))  # from the car on, up to where the path leaves the picture
  return (np.concatenate((left[:n], right[:n][::-1])), middle[0], middle[n - 1]) if n >= 3 else None


class RealityView(Widget):
  def __init__(self):
    super().__init__()
    self._pictures: Pictures | None = None
    self._shown: Scene | None = None
    self._before: Scene | None = None  # the one that fades out
    self._glide: tuple[float, float, int, int] | None = None  # back to the usual view: swiped and lifted at its start, steps done, all steps
    self._last_step: tuple[float, float] = (0.0, 0.0)  # angle and height before the glide's newest step
    self._status = StatusFade(0.1)
    self._path: np.ndarray | None = None
    self._slopes = Slopes()
    self._strength = FirstOrderFilter(0.0, 0.3, 1 / gui_app.target_fps, initialized=False)  # of the path
    self._strength_target = 0.0
    self._outlines: tuple[np.ndarray | None, dict] = (None, {})  # of this path, by where they are seen from
    self._turn = FirstOrderFilter(0.0, 0.7, 1 / gui_app.target_fps)  # radians that the view turns by itself
    self._turn_target = 0.0
    self._swiped = 0.0  # radians that the finger turned the view
    self._lifted = 0.0  # the finger's log of the camera's height over its usual one
    self._press: tuple[float, float, float, float] | None = None  # x, y, swiped and lifted where the finger came down
    self._moved = False
    self._touch_time = float('-inf')

  @property
  def ready(self) -> bool:
    """is there a picture to show. Also asks for pictures"""
    if not ui_state.started or not ui_state.reality_view:
      return False
    if self._pictures is None:
      self._pictures = Pictures()
    self._pictures.ask(self._wish())
    newest = self._pictures.newest()
    return newest is not None and newest[-1] < STALE_SECONDS

  def _wish(self) -> Wish:
    CS = ui_state.sm['carState']
    openpilot_brakes = ui_state.status == UIStatus.ENGAGED and ui_state.sm['carOutput'].actuatorsOutput.accel < BRAKE_ACCEL
    touched = self._moved and (self._press is not None or rl.get_time() - self._touch_time < TOUCHED_SECONDS)
    return Wish(self.angle, self.height, CS.brakePressed or openpilot_brakes, CS.leftBlinker, CS.rightBlinker, touched or self._glide is not None)

  @property
  def angle(self) -> float:
    return float(wrap(self._turn.x + self._swiped))

  @property
  def height(self) -> float:
    """m from the road up to the camera"""
    return float(np.clip(EYE[2] * np.exp(self._lifted), *HEIGHT_RANGE))

  @property
  def swiping(self) -> bool:
    """a finger is down that turns the view: the screens must not scroll"""
    return self._press is not None

  @property
  def swiped(self) -> bool:
    """the last touch turned the view: it was no tap"""
    return self._moved

  def _handle_mouse_event(self, mouse_event: MouseEvent):
    x, y = mouse_event.pos
    if mouse_event.left_pressed:
      self._moved = False
      inside = self._rect.x + EDGE <= x < self._rect.x + self._rect.width - EDGE
      self._press = (x, y, self._swiped, self._lifted) if inside else None
      self._glide = None
    elif self._press is not None:
      x0, y0, swiped, lifted = self._press
      self._moved = self._moved or np.hypot(x - x0, y - y0) > MOVED
      if self._moved:
        # the side of the car that we look at goes with the finger
        self._swiped = swiped - (x - x0) * SWIPE_ANGLE
        self._lifted = float(np.clip(lifted + (y - y0) * SWIPE_HEIGHT, *np.log(np.divide(HEIGHT_RANGE, EYE[2]))))
      if mouse_event.left_released:
        self._press = None
        self._swiped = float(wrap(self._swiped))
    self._touch_time = rl.get_time()

  def touched_without_view(self, mouse_event: MouseEvent):
    """The camera is shown. When the view went away under a finger, that touch still counts as a swipe up to its end"""
    if mouse_event.left_pressed:
      self._moved = False
    if mouse_event.left_pressed or mouse_event.left_released:
      self._press = None

  def _update_state(self):
    sm = ui_state.sm
    CS = sm['carState']
    if sm.updated['modelV2']:
      calibration = sm['extrinsicsCalibration']
      calibrated = calibration.calStatus == log.ExtrinsicsCalibration.Status.calibrated and len(calibration.rpyCalib) == 3
      self._path = path_of(sm['modelV2'], calibration.rpyCalib[1] if calibrated else 0.0)
      turn = turn_of(self._path, CS.vEgo) if self._path is not None else None
      if turn is not None:
        self._turn_target = turn
      if self._path is not None and calibrated:
        self._path = self._slopes.steady(self._path, rl.get_time())
      start, end = shown_part(self._path) if self._path is not None else (0.0, 0.0)
      self._strength_target = float(np.interp(end - start, (PATH_FAINT, PATH_FULL), (0.0, 1.0)))
    if self._path is not None:
      self._strength.update(self._strength_target)
    # backing up: from the front, so that the street behind the car is in the picture
    target = np.pi if CS.gearShifter == car.CarState.GearShifter.reverse else self._turn_target
    self._turn.x = float(wrap(self._turn.x + wrap(target - self._turn.x) * self._turn.alpha))

    if self._press is None and (self._swiped or self._lifted) and rl.get_time() - self._touch_time > RETURN_SECONDS:
      self._glide_back()

  def _glide_back(self):
    """The view goes back in steps, one for each new picture"""
    if self._glide is None:
      way = max(abs(self._swiped) / GLIDE_ANGLE, abs(self._lifted) / GLIDE_HEIGHT)
      self._glide = self._swiped, self._lifted, 0, max(1, int(np.ceil(1.5 * way)))  # 1.5: the middle steps are the largest
    elif not self._step_shown():
      return
    swiped, lifted, step, steps = self._glide
    self._last_step = self.angle, self.height
    left = glide_left(step + 1, steps)
    self._swiped, self._lifted = swiped * left, lifted * left
    self._glide = (swiped, lifted, step + 1, steps) if step + 1 < steps else None

  def _step_shown(self) -> bool:
    """is the newest picture one of the glide's newest step"""
    newest = self._pictures.newest() if self._pictures is not None else None
    if newest is None:
      return True

    def apart(a, b):
      return abs(wrap(a[0] - b[0])) / GLIDE_ANGLE + abs(np.log(a[1] / b[1])) / GLIDE_HEIGHT
    now = self.angle, self.height
    return apart(newest[2], now) <= max(apart(self._last_step, now) / 2, 0.1)

  def _render(self, rect: rl.Rectangle):
    newest = self._pictures.newest() if self._pictures is not None else None
    if newest is None:
      return
    number, picture, seen_from, _ = newest
    now = rl.get_time()
    if self._shown is None or self._shown.number != number:
      street = picture.copy()
      own_car = street.copy()
      own_car[..., :3] = street[..., :3].astype(np.uint16) * street[..., 3:] // 255
      street[..., 3] = 255
      self._before, self._shown = self._shown, Scene(number, now, street, own_car, seen_from)
    part = (now - self._shown.since) / FADE_SECONDS
    if part >= 1:
      self._before = None
    street, own_car = self._shown.street, self._shown.own_car
    if self._before is not None:
      street, own_car = mixed(self._before.street, street, part), mixed(self._before.own_car, own_car, part)
    blit(street, rect)
    self._draw_path(rect, seen_from)
    blit(own_car, rect)

  def _draw_path(self, rect: rl.Rectangle, seen_from: tuple[float, float]):
    if self._path is None:
      return
    if self._outlines[0] is not self._path:
      self._outlines = self._path, {}
    known = self._outlines[1]
    if seen_from not in known:
      known[seen_from] = outline_of(self._path, seen_from)
    if known[seen_from] is None:
      return
    outline, near, last = known[seen_from]
    # the gradient's y goes from the bottom of the screen up (polygon.py)
    near, last = ((m[0] / rect.width, 1 - m[1] / rect.height) for m in (near, last))
    color = self._status.color(PATH_COLORS)
    colors = [rl.Color(color.r, color.g, color.b, round(255 * PATH_ALPHA * self._strength.x * a)) for a in (1.0, 0.8, 0.0)]
    draw_polygon(rect, (outline + (rect.x, rect.y)).astype(np.float32), gradient=Gradient(near, last, colors, [0.0, 0.3, 1.0]))
