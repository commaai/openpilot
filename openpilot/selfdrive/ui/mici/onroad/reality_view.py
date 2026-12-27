"""The street around the car from behind and above, in place of the camera. realityviewd draws the street and our own car and may be late: the last
picture stays until the next one comes. It shows the car where it was BEHIND s ago. The path of that moment is drawn here, from where that picture looks,
under our own car."""
from collections import deque
from typing import NamedTuple

import numpy as np
import raylib_nb as rl

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.modeld.parallax.reality.memory import BEHIND, Pictures, Wish
from openpilot.selfdrive.modeld.parallax.reality.pose import EYE, FOCAL, HEIGHT, WIDTH, axes, project, swung, wrap
from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
from openpilot.selfdrive.ui.onroad.model_renderer import path_meters
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import MouseEvent, gui_app
from openpilot.system.ui.lib.polygon import Gradient, draw_polygon
from openpilot.system.ui.lib.scroll_panel2 import AUTO_SCROLL_TC, GuiScrollPanel2, MIN_VELOCITY_FOR_CLICKING, ScrollState
from openpilot.system.ui.widgets import Widget

STALE_SECONDS = 7.0
FAR_GROUND = 300.0  # m
CAR_COVERS = 128  # of 255, how much of a place our own car covers at least. The net gives it a wide thin edge, in which the lane lines can be seen
EDGE = 48  # px at the left and right edge of the screen that keep their own swipes: to the home screen and the bookmark
MOVED = 12  # px, less is a tap
# A fast swipe over half to two thirds of the screen turns the view by about 45 degrees, with its glide. Fingers let go at 2200 to 8500 px/s, so a fast
# swipe always glides as far as it may
SWIPE_ANGLE = np.radians(50) / WIDTH  # radians per px
SWIPE_HEIGHT = np.log(3.0) / HEIGHT  # a swipe down over the whole screen lifts the camera to three times the height
GLIDE_ON = np.radians(17) / SWIPE_ANGLE, np.log(1.4) / SWIPE_HEIGHT  # px that the view goes on at most when the finger is lifted: around the car, up or down
FOLLOW_ANGLE = np.radians(12)  # the most that the shown picture is turned until the next one comes
FOLLOW_SECONDS = 1.0  # after the finger's last movement of the view: then the pictures of its last place are there
HEIGHT_RANGE = 0.5, 30.0  # m over the road
RETURN_SECONDS = 3.5  # after the last touch the view glides back
GLIDE_ANGLE, GLIDE_HEIGHT = np.radians(45), np.log(2.0)  # the most that it turns, and changes its height, from one picture to the next
FADE_SECONDS = 0.25  # from one picture to the next, a little less than they are apart
FADE_STEPS = 5  # each is worked out once: to mix two pictures takes the processor several ms

TURN_GAIN, TURN_MAX, TURN_DEADBAND = 1.7, np.radians(40), np.radians(4)  # the view turns into the planned path
# m/s: slower than the first the view keeps the turn that it has, from the second on it follows the path. A standing car's plan is short and points anywhere:
# on a drive of 29 minutes it turned the view by up to 293 degrees in one stop
TURN_SPEEDS = 5 * CV.MPH_TO_MS, 10 * CV.MPH_TO_MS
STANDS, STRAIGHT_SECONDS = 0.3, 0.8  # m/s, and how fast the view of a standing car goes back to straight from behind: nearly all of it in 2.5 s

PATH_START, PATH_START_BACK, PATH_END, PATH_WIDTH, PATH_ALPHA = 2.4, 3.2, 90.0, 0.92, 0.62  # m, and PATH_WIDTH to each side
# m of it that are drawn: not seen up to here, at full strength from here on. A standing car's plan is short and points anywhere
PATH_FAINT, PATH_FULL = 2.0, 3.0
SLOPES_AT = np.geomspace(1.0, PATH_END, 24)  # m along the path
SLOPE_SECONDS = 0.3  # hills change more slowly than bumps
PATH_COLORS = {UIStatus.DISENGAGED: rl.Color(205, 212, 220, 255), UIStatus.OVERRIDE: rl.Color(255, 255, 255, 255),
               UIStatus.ENGAGED: rl.Color(40, 225, 130, 255)}
PATH_STOPS, PATH_ALPHAS = (0.0, 0.7, 1.0), (0.0, 0.8, 1.0)  # share of the way from the path's near end to its far one, and how clear the path is there
# while engaged the path shows what the plan does with the speed: green down to a light slowing, then the harder the redder
ACCELS = -2.5, -1.5, -0.7, -0.3  # m/s^2
ACCEL_COLORS = (235, 45, 40), (255, 130, 0), (255, 210, 0), (40, 225, 130)
ACCEL_SECONDS = 0.3
BRAKE_ACCEL = -0.4  # m/s^2
MODEL_FREQ = 20
PAST_SECONDS = 8.0  # that are kept: BEHIND, and as long as a picture stays


class Moment(NamedTuple):
  """what goes with a picture of this moment"""
  time: float
  frame: int  # of modeld
  lamps: tuple[bool, bool, bool]  # brake, left, right
  reverse: bool
  path: np.ndarray | None = None
  strength: float = 0.0  # of the path
  accels: np.ndarray | None = None  # m/s^2 at SLOPES_AT m along the path
  turn: float = 0.0  # of the view into the path, radians


class Swipe(GuiScrollPanel2):
  """how far a finger went and how it goes on when it is lifted, as in the lists, but without an end. px"""
  EVERYWHERE = rl.Rectangle(-1e4, -1e4, 2e4, 2e4)

  def _get_offset_bounds(self, bounds_size: float, content_size: float) -> tuple[float, float]:
    return float('inf'), float('-inf')

  @property
  def going_on(self) -> bool:
    return self._state == ScrollState.AUTO_SCROLL

  def touch(self, mouse_event: MouseEvent, most: float):
    """most: px that it goes on at most"""
    self._handle_mouse_event(mouse_event, self.EVERYWHERE, 0.0, 0.0)
    self._previous_mouse_event = mouse_event
    self._velocity = float(np.clip(self._velocity, -most / AUTO_SCROLL_TC, most / AUTO_SCROLL_TC))

  def go_on(self):
    self._update_state(0.0, 0.0, None)


class Scene(NamedTuple):
  number: int  # of the picture
  since: float  # s, when it came
  street: np.ndarray
  own_car: np.ndarray  # our own car alone
  seen_from: tuple[float, float]  # angle and height
  outline: tuple[np.ndarray, np.ndarray, np.ndarray] | None  # of the path
  strength: float  # of the path
  accels: np.ndarray | None  # m/s^2 at SLOPES_AT m along the path
  path: np.ndarray | None


def mixed(before: np.ndarray, after: np.ndarray, part: float) -> np.ndarray:
  """uint8 pictures, part 0 to 1: from the one to the other"""
  k = round(256 * part)
  return ((before.astype(np.uint16) * (256 - k) + after.astype(np.uint16) * k) >> 8).astype(np.uint8)


def blit(picture: np.ndarray, target: rl.Rectangle):
  """uint8 [h, w, 4] on the screen, the colors already times their cover"""
  h, w = picture.shape[:2]
  rl.cpu.target_raylib()
  rl.cpu.blit(picture, w, h, 4 * w, False, rl.Rectangle(0, 0, w, h), target, rl.Vector2(0, 0), 0.0, rl.WHITE, w != target.width)


def without_car(street: np.ndarray, own_car: np.ndarray) -> np.ndarray:
  """the street, with what is beside our own car in its place"""
  covered = own_car[..., 3] > CAR_COVERS
  rows = np.flatnonzero(covered.any(1))
  if not len(rows):
    return street
  covered, street, last = covered[rows], street.copy(), street.shape[1] - 1
  left, right = np.maximum(covered.argmax(1) - 2, 0), np.minimum(last - covered[:, ::-1].argmax(1) + 2, last)
  a, b = (street[rows, side].astype(np.float32)[:, None] for side in (left, right))
  columns = np.arange(left.min(), right.max() + 1)
  part = ((columns - left[:, None]) / (right - left)[:, None]).astype(np.float32)[..., None]
  place = rows[:, None], columns
  street[place] = np.where((part > 0) & (part < 1), a + (b - a) * part, street[place]).astype(np.uint8)
  return street


def turned(street: np.ndarray, seen_from: tuple[float, float], angle: float) -> np.ndarray:
  """about how the street looks when the camera goes on by this angle around the car. Each row of the picture shifts as the ground in its middle does: the
  far ones most, those at the car not at all"""
  h, w = street.shape[:2]
  eye, at = swung(*seen_from)
  rays = np.column_stack((np.full(h, FOCAL), np.zeros(h), (np.arange(h) + 0.5) * HEIGHT / h - HEIGHT / 2)) @ axes(eye, at).T
  ground = eye + rays * np.minimum(eye[2] / np.maximum(-rays[:, 2], 1e-3), FAR_GROUND / FOCAL)[:, None]
  shift = np.round((project(ground, *swung(seen_from[0] + angle, seen_from[1]))[0][:, 0] - WIDTH / 2) * w / WIDTH).astype(np.int32)
  return street.reshape(-1, 4).view(np.uint32)[:, 0].take(np.clip(np.arange(w, dtype=np.int32) - shift[:, None], 0, w - 1)
                                                          + np.arange(h, dtype=np.int32)[:, None] * w)[..., None].view(np.uint8)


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


class Turn:
  """how far the view turns by itself, radians to the left, for each of modeld's frames"""
  def __init__(self):
    self.x = 0.0

  def update(self, path: np.ndarray | None, v_ego: float) -> float:
    turn = turn_of(path, v_ego) if path is not None else None
    if v_ego < STANDS:
      self.x *= np.exp(-1 / MODEL_FREQ / STRAIGHT_SECONDS)
    elif turn is not None:
      self.x += (turn - self.x) * np.interp(v_ego, TURN_SPEEDS, (0.0, 1.0))
    return float(self.x)


def path_of(model) -> np.ndarray | None:
  """the planned path in the view's frame [n, 3] (ahead, left, up): the Parallax head's when modeld sends one"""
  plan, position = model.parallaxPlan, model.position
  x, y, z = np.array(position.x), -np.array(position.y), -np.array(position.z)
  if len(plan.x) and len(plan.x) == len(plan.y):
    # the head has no height: the driving model's road height after the same m along the path. x can go back in a tight turn
    px, py = np.r_[0.0, plan.x], -np.r_[0.0, plan.y]
    x, y, z = px, py, np.interp(path_meters(px, py), path_meters(x, y), z) if len(x) else np.zeros(len(px))
  path = np.stack((x, y, z), 1)
  if len(path) < 2 or not np.isfinite(path).all():
    return None
  path[:, 2] -= path[0, 2]
  return path


def accels_of(model, path: np.ndarray) -> np.ndarray:
  """what the plan does with the speed at SLOPES_AT m along the path, m/s^2"""
  plan = model.parallaxPlan
  accels = np.array(plan.accel if len(plan.x) else model.acceleration.x)
  if len(plan.x) and len(accels):   # as path_of, which begins at the car
    accels = np.r_[accels[0], accels]
  if len(accels) != len(path) or not np.isfinite(accels).all():
    return np.zeros(len(SLOPES_AT))
  return np.interp(SLOPES_AT, path_meters(path[:, 0], path[:, 1]), accels)


def accel_colors(accels: np.ndarray) -> np.ndarray:
  """[n, 3], 0 to 255"""
  return np.stack([np.interp(accels, ACCELS, c) for c in zip(*ACCEL_COLORS, strict=True)], -1)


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
  """the path as a band on the screen: its outline [2 n, 2] and its middle [n, 2] in px, and m along it [n]"""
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
  return (np.concatenate((left[:n], right[:n][::-1])), middle[:n], s[:n]) if n >= 3 else None


class RealityView(Widget):
  def __init__(self):
    super().__init__()
    self._pictures: Pictures | None = None
    self._shown: Scene | None = None
    self._before: Scene | None = None  # the one that fades out
    self._mixed: tuple[tuple[int, int], np.ndarray] | None = None  # the street in this step of this picture's fade
    self._glide: tuple[float, float, int, int] | None = None  # back to the usual view: swiped and lifted at its start, steps done, all steps
    self._last_step: tuple[float, float] = (0.0, 0.0)  # angle and height before the glide's newest step
    self._status = StatusFade(0.1)
    self._past: deque[Moment] = deque(maxlen=round(PAST_SECONDS * MODEL_FREQ))
    self._slopes = Slopes()
    self._strength = FirstOrderFilter(0.0, 0.3, 1 / MODEL_FREQ, initialized=False)  # of the path
    self._accels = FirstOrderFilter(np.zeros(len(SLOPES_AT)), ACCEL_SECONDS, 1 / MODEL_FREQ, initialized=False)
    self._turn = FirstOrderFilter(0.0, 0.7, 1 / gui_app.target_fps)  # radians that the view turns by itself
    self._into_path = Turn()
    self._swiped = 0.0  # radians that the finger turned the view
    self._lifted = 0.0  # the finger's log of the camera's height over its usual one
    self._press: tuple[float, float] | None = None  # where the finger came down
    self._from = 0.0, 0.0  # swiped and lifted there
    self._swipes = Swipe(horizontal=True), Swipe(horizontal=False)
    self._bare: tuple[int, np.ndarray] | None = None  # the picture of this number without our own car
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

  def _now(self, frame: int = 0) -> Moment:
    CS = ui_state.sm['carState']
    openpilot_brakes = ui_state.status == UIStatus.ENGAGED and ui_state.sm['carOutput'].actuatorsOutput.accel < BRAKE_ACCEL
    lamps = CS.brakePressed or openpilot_brakes, CS.leftBlinker, CS.rightBlinker
    return Moment(rl.get_time(), frame, lamps, CS.gearShifter == car.CarState.GearShifter.reverse)

  def _late(self) -> Moment:
    """the moment that a picture shows that is begun now"""
    if not self._past:
      return self._now()
    then = rl.get_time() - BEHIND
    return next((m for m in reversed(self._past) if m.time <= then), self._past[0])

  def _wish(self) -> Wish:
    return Wish(self.angle, self.height, *self._late().lamps)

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
      self._press = (x, y) if inside else None
      self._glide = None
      if inside:
        self._from = self._swiped, self._lifted
        self._moved = any(s.going_on and abs(s.velocity) > MIN_VELOCITY_FOR_CLICKING for s in self._swipes)  # it only stops the view, as in the lists
        for swipe in self._swipes:
          swipe.set_offset(0.0)
    if self._press is not None:
      self._moved = self._moved or np.hypot(x - self._press[0], y - self._press[1]) > MOVED
      for swipe, most in zip(self._swipes, GLIDE_ON, strict=True):
        swipe.touch(mouse_event, most)
      self._follow_finger()
      if mouse_event.left_released:
        self._press = None
    self._touch_time = rl.get_time()

  def _follow_finger(self):
    # the side of the car that we look at goes with the finger
    aside, down = (s.get_offset() for s in self._swipes)
    self._swiped = self._from[0] - aside * SWIPE_ANGLE
    self._lifted = float(np.clip(self._from[1] + down * SWIPE_HEIGHT, *np.log(np.divide(HEIGHT_RANGE, EYE[2]))))

  def touched_without_view(self, mouse_event: MouseEvent):
    """The camera is shown. When the view went away under a finger, that touch still counts as a swipe up to its end"""
    if mouse_event.left_pressed:
      self._moved = False
    if mouse_event.left_pressed or mouse_event.left_released:
      self._press = None

  def _update_state(self):
    sm = ui_state.sm
    if sm.updated['modelV2']:
      path = path_of(sm['modelV2'])
      turn = self._into_path.update(path, sm['carState'].vEgo)
      if path is not None:
        path = self._slopes.steady(path, rl.get_time())
        start, end = shown_part(path)
        self._strength.update(float(np.interp(end - start, (PATH_FAINT, PATH_FULL), (0.0, 1.0))))
        self._accels.update(accels_of(sm['modelV2'], path))
      self._past.append(self._now(sm['modelV2'].frameId)._replace(path=path, strength=self._strength.x, accels=self._accels.x, turn=turn))
    late = self._late()
    # backing up: from the front, so that the street behind the car is in the picture
    target = np.pi if late.reverse else late.turn
    self._turn.x = float(wrap(self._turn.x + wrap(target - self._turn.x) * self._turn.alpha))

    if self._press is None and any(s.going_on for s in self._swipes):
      for swipe in self._swipes:
        swipe.go_on()
      self._follow_finger()
      self._touch_time = rl.get_time()
    if self._press is None and (self._swiped or self._lifted) and rl.get_time() - self._touch_time > RETURN_SECONDS:
      self._glide_back()

  def _glide_back(self):
    """The view goes back in steps, one for each new picture"""
    if self._glide is None:
      self._swiped = float(wrap(self._swiped))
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
    number, picture, seen_from, frame, _ = newest
    now = rl.get_time()
    if self._shown is None or self._shown.number != number:
      street = picture.copy()
      own_car = street.copy()
      own_car[..., :3] = street[..., :3].astype(np.uint16) * street[..., 3:] // 255
      street[..., 3] = 255
      moment = min(self._past, key=lambda m: abs(m.frame - frame)) if self._past else self._now()
      outline = outline_of(moment.path, seen_from) if moment.path is not None else None
      self._before, self._shown = self._shown, Scene(number, now, street, own_car, seen_from, outline, moment.strength, moment.accels,
                                                     moment.path)
    if self._moved and now - self._touch_time < FOLLOW_SECONDS:
      self._before = None
      self._render_turned(rect, self._shown)
      return
    step = int((now - self._shown.since) / FADE_SECONDS * FADE_STEPS + 0.5)
    if step >= FADE_STEPS or (self._before is not None and self._before.street.shape != self._shown.street.shape):
      self._before = None
    if self._before is None:
      blit(self._shown.street, rect)
      self._draw_path(rect, self._shown, 1.0)
      blit(self._shown.own_car, rect)
      return
    part = step / FADE_STEPS
    if self._mixed is None or self._mixed[0] != (number, step):
      self._mixed = (number, step), mixed(self._before.street, self._shown.street, part)
    blit(self._mixed[1], rect)
    self._draw_path(rect, self._before, 1 - part)
    self._draw_path(rect, self._shown, part)
    blit((self._shown if part >= 0.5 else self._before).own_car, rect)

  def _render_turned(self, rect: rl.Rectangle, scene: Scene):
    """The finger moves the view, and the next picture is not there yet: this one goes with it"""
    if self._bare is None or self._bare[0] != scene.number:
      self._bare = scene.number, without_car(scene.street, scene.own_car)
    angle, height = scene.seen_from
    more = FOLLOW_ANGLE * np.tanh(wrap(self.angle - angle) / FOLLOW_ANGLE)
    blit(turned(self._bare[1], scene.seen_from, more), rect)
    outline = outline_of(scene.path, (angle + more, height)) if scene.path is not None else None
    self._draw_path(rect, scene._replace(outline=outline), 1.0)
    blit(scene.own_car, rect)

  def _draw_path(self, rect: rl.Rectangle, scene: Scene, part: float):
    """part: how much of this scene is seen, 0 to 1"""
    if scene.outline is None or part <= 0:
      return
    outline, middle, meters = scene.outline
    # where the path's points lie on the straight line from its near to its far end
    way = middle[-1] - middle[0]
    stops = np.maximum.accumulate(((middle - middle[0]) @ way / max(way @ way, 1e-6)).clip(0, 1))
    shown_accels = scene.accels is not None and ui_state.has_longitudinal_control
    stops, meters = stops[::3], meters[::3]
    engaged = accel_colors(np.interp(meters, SLOPES_AT, scene.accels) if shown_accels else np.zeros(len(stops)))
    others = self._status.color({**PATH_COLORS, UIStatus.ENGAGED: rl.Color(0, 0, 0, 0)})
    rgb = np.array((others.r, others.g, others.b)) + self._status.weight(UIStatus.ENGAGED) * engaged
    alphas = 255 * PATH_ALPHA * scene.strength * part * np.interp(stops, PATH_STOPS, PATH_ALPHAS)
    colors = [rl.Color(*c) for c in np.column_stack((rgb, alphas)).round().clip(0, 255).astype(int).tolist()]
    # the gradient begins at the far end, and its y goes from the bottom of the screen up (polygon.py)
    near, last = ((m[0] / rect.width, 1 - m[1] / rect.height) for m in (middle[0], middle[-1]))
    gradient = Gradient(near, last, colors[::-1], (1 - stops)[::-1].tolist())
    draw_polygon(rect, (outline + (rect.x, rect.y)).astype(np.float32), gradient=gradient)
