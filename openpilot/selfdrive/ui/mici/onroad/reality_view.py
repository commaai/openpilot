"""The street around the car from behind and above, in place of the camera. realityviewd draws the street and our own car, about 4 times a second. In between
the last picture goes on here, with the car and with the finger, as if all of it lay on the road. The screen shows the car where it was SHOWN_BEHIND s ago.
The path of that moment is drawn here too, under our own car."""
import math
from collections import deque
from collections.abc import Generator
from functools import lru_cache
from typing import NamedTuple

import numpy as np
import raylib_nb as rl

from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.modeld.parallax.reality.memory import BEHIND, Pictures, Wish
from openpilot.selfdrive.modeld.parallax.reality.pose import EYE, FOCAL, HEIGHT, WIDTH, aim, wrap
from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
from openpilot.selfdrive.ui.onroad.model_renderer import path_meters
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import MouseEvent, gui_app
from openpilot.system.ui.lib.scroll_panel2 import AUTO_SCROLL_TC, GuiScrollPanel2, MIN_VELOCITY_FOR_CLICKING, ScrollState
from openpilot.system.ui.widgets import Widget

STALE_SECONDS = 7.0
MODEL_FREQ = 20
# A picture comes .2 s after its work began. Then it shows this moment, and it goes on from there until the next one is there
SHOWN_BEHIND = BEHIND + 0.2
MOST_AHEAD, MOST_BACK = 14, 2  # of modeld's frames that a picture is moved at most
FAR_GROUND = 300.0  # m
WIDE = 4  # px side by side go together when the street is turned. 8 take the processor .7 ms less, but slanting lines get teeth
STRAIGHT = np.radians(1.5)  # with less of a turn each row of the street only gets wider
CAR_COVERS = 128  # of 255, how much of a place our own car covers at least. The net gives it a wide thin edge, in which the lane lines can be seen
CAR_FAINT = 4  # less of it is not seen
EDGE = 48  # px at the left and right edge of the screen that keep their own swipes: to the home screen and the bookmark
MOVED = 12  # px, less is a tap
# A fast swipe over half to two thirds of the screen turns the view by about 45 degrees, with its glide. Fingers let go at 2200 to 8500 px/s, so a fast
# swipe always glides as far as it may
SWIPE_ANGLE = np.radians(50) / WIDTH  # radians per px
SWIPE_HEIGHT = np.log(3.0) / HEIGHT  # a swipe down over the whole screen lifts the camera to three times the height
GLIDE_ON = np.radians(17) / SWIPE_ANGLE, np.log(1.4) / SWIPE_HEIGHT  # px that the view goes on at most when the finger is lifted: around the car, up or down
FOLLOW_ANGLE, FOLLOW_HEIGHT = np.radians(50), np.log(1.6)  # the most that a picture is turned, and its height changed, until the next one comes
# s: the pictures are asked for where the view will be in the middle of the time that they are shown | the most that is
LEAD_SECONDS, LEAD_ANGLE = 0.33, np.radians(35)
BACK = np.radians(5)  # nearer than this counts
SPEED_SECONDS = 0.05  # how fast the view turns is taken over so long
HEIGHT_RANGE = 0.5, 30.0  # m over the road
RETURN_SECONDS = 3.5  # after the last touch the view glides back
GLIDE_ANGLE, GLIDE_HEIGHT = np.radians(120), np.log(4.0)  # a second: how fast it turns then, and changes its height
GLIDE_SHORTEST = 0.5  # s
FADE_PARTS = 0.33, 0.67  # from one picture to the next in these steps. Both show the same moment from the same place then
# What each frame of the screen does, one after the other: all at once would take longer than a frame has. While the view turns the street goes with it in
# nearly every frame
AT_REST, TURNING = ('street', 'path', 'new'), ('both', 'new')
TURNS = np.radians(5)  # a second, from here on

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
PATH_STOPS, PATH_ALPHAS = (0.0, 0.7, 1.0), (0.0, 0.8, 1.0)  # share of the way up the screen on a straight road, and how clear the path is there
# while engaged the path shows what the plan does with the speed: green down to a light slowing, then the harder the redder
ACCELS = -2.5, -1.5, -0.7, -0.3  # m/s^2
ACCEL_COLORS = (235, 45, 40), (255, 130, 0), (255, 210, 0), (40, 225, 130)
ACCEL_SECONDS = 0.3
BRAKE_ACCEL = -0.4  # m/s^2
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
  street: np.ndarray  # without our own car, uint32 [HEIGHT, WIDTH], as all pictures of the street here
  own_car: np.ndarray  # our own car alone, uint8 [h, w, 4]
  own_place: tuple[int, int]  # x and y of its corner
  seen_from: tuple[float, float]  # angle and height
  frame: int  # of modeld, that it shows


def blit(picture: np.ndarray, x: float, y: float):
  """uint8 [h, w, 4] on the screen, the colors already times their cover"""
  h, w = picture.shape[:2]
  rl.cpu.target_raylib()
  rl.cpu.blit(picture, w, h, 4 * w, False, rl.Rectangle(0, 0, w, h), rl.Rectangle(x, y, w, h), rl.Vector2(0, 0), 0.0, rl.WHITE, False)


def fill(street: np.ndarray, rect: rl.Rectangle):
  """the street on the whole screen. There is nothing under it to mix it with, and a plain copy takes a tenth of the time"""
  rl.cpu.target_raylib()
  screen = rl.cpu.screen()  # it holds the lowest line first
  if (rect.x, rect.y) == (0, 0) and screen.shape[:2] == street.shape:
    screen[::-1] = street[..., None].view(np.uint8)
  else:  # the screens scroll
    blit(street[..., None].view(np.uint8), rect.x, rect.y)


def bounds(filled: np.ndarray) -> slice:
  k = np.flatnonzero(filled)
  return slice(k[0], k[-1] + 1) if len(k) else slice(0, 0)


def car_box(picture: np.ndarray) -> tuple[slice, slice]:
  """the rows and the columns of a picture (uint8 [h, w, 4]) in which our own car is"""
  coarse = picture[::4, ::4, 3] > CAR_FAINT
  rows, columns = (slice(max(4 * b.start - 4, 0), 4 * b.stop + 4 if b.stop else 0) for b in (bounds(coarse.any(1)), bounds(coarse.any(0))))
  return rows, columns


def own_car_of(picture: np.ndarray, box: tuple[slice, slice]) -> np.ndarray:
  """our own car alone"""
  own_car = picture[box].copy()
  own_car[..., :3] = own_car[..., :3].astype(np.uint16) * own_car[..., 3:] // 255
  return own_car


def without_car(picture: np.ndarray, box: tuple[slice, slice]) -> np.ndarray:
  """uint8 [h, w, 4] -> uint32 [h, w]: the street, with what is beside our own car in its place"""
  street = picture.copy()
  street[..., 3] = 255
  street[:, :WIDE], street[:, -WIDE:] = street[:, WIDE:WIDE + 1], street[:, -WIDE - 1:-WIDE]  # goes on beyond the edge when the picture is moved
  covered, part_of_street = picture[box][..., 3] > CAR_COVERS, street[box]
  rows = bounds(covered.any(1))
  covered, place = covered[rows], part_of_street[rows]
  if len(place):
    last = place.shape[1] - 1
    left, right = np.maximum(covered.argmax(1) - 2, 0), np.minimum(last - covered[:, ::-1].argmax(1) + 2, last)
    a, b = (place[np.arange(len(place)), side].astype(np.float32)[:, None] for side in (left, right))
    part = ((np.arange(last + 1) - left[:, None]) / (right - left)[:, None]).astype(np.float32)[..., None]
    np.copyto(place, (a + (b - a) * part).clip(0, 255).astype(np.uint8), where=(part > 0) & (part < 1) & covered.any(1)[:, None, None])
  return street.view(np.uint32)[..., 0]


@lru_cache(maxsize=8)
def camera(angle: float, height: float) -> tuple[np.ndarray, np.ndarray]:
  """its place, and as columns the way it looks, its right, its down: as swung and axes, but that takes ten times as long, and here it is new in every frame"""
  c, s, there = math.cos(angle), math.sin(angle), aim(height)
  ahead, up = there[0] - EYE[0], there[2] - height
  far = math.hypot(ahead, up)
  flat, slope = ahead / far, up / far
  return np.array((EYE[0] * c, EYE[0] * s, height)), np.array(((flat * c, s, slope * c), (flat * s, -c, slope * s), (slope, 0.0, -flat)))


def on_screen(points: np.ndarray, seen_from: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
  """[n, 3] in the car's frame -> px [n, 2] and m ahead of the camera [n], as project"""
  eye, looks = camera(*seen_from)
  v = (points - eye) @ looks
  return v[:, 1:] * (FOCAL / np.maximum(v[:, :1], 0.05)) + (WIDTH / 2, HEIGHT / 2), v[:, 0]


class Mover:
  """Moves pictures of the street and mixes them, on the processor. Its memory stays: to get new memory for each step takes longer than the work"""
  def __init__(self):
    h, w = HEIGHT, WIDTH // WIDE
    self._z, self._x, self._y = (np.empty((h, w), np.float32) for _ in range(3))
    self._row, self._column = (np.empty((h, w), np.int32) for _ in range(2))
    self._source, self._across = np.empty((HEIGHT, WIDTH), np.int32), np.arange(WIDTH, dtype=np.int32)
    self._columns = (np.arange(WIDTH) - WIDTH / 2 + 0.5).reshape(w, WIDE).mean(1).astype(np.float32)
    self._group = np.arange(WIDE, dtype=np.int32) - WIDE // 2
    self._low, self._one = (np.empty((HEIGHT, WIDTH), np.uint32) for _ in range(2))

  def move(self, street: np.ndarray, seen_from: tuple[float, float], place: tuple[float, float], way: np.ndarray, out: np.ndarray) -> np.ndarray:
    """about how the street looks from another place (angle and height), and when the car has driven on by this way (m ahead, m left, radians left), if all of
    it lies on the road, and what is above the horizon very far away. Beyond the picture's edge its last px go on"""
    (eye, axes_then), (eye_now, axes_now) = camera(*seen_from), camera(*place)
    s, c = np.sin(way[2]), np.cos(way[2])
    turn = np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
    ahead, right, down = (turn @ axes_now).T
    eye_now = turn @ eye_now + (way[0], way[1], 0.0)
    # The camera does not lean, so all of a row looks down equally far: the way to the road is the same for all of it
    rays = FOCAL * ahead + (np.arange(HEIGHT) + 0.5 - HEIGHT / 2)[:, None] * down
    far = np.minimum(eye_now[2] / np.maximum(-rays[:, 2], 1e-3), FAR_GROUND / FOCAL)[:, None]
    middle, step = (eye_now - eye + far * rays) @ axes_then, far * (right @ axes_then)  # m ahead, right, down: the middle of each row, and from px to px
    straight = abs(wrap(place[0] - seen_from[0] + way[2])) < STRAIGHT
    return street.take(self._sources_straight(middle, step) if straight else self._sources(middle, step), out=out, mode='clip')

  def _sources_straight(self, middle: np.ndarray, step: np.ndarray) -> np.ndarray:
    """which px of the picture comes to each place. A third of the work of the other one"""
    depth = np.maximum(middle[:, 0], 0.05)
    row = (middle[:, 2] / depth * FOCAL + HEIGHT / 2).clip(0, HEIGHT - 1).astype(np.int32)
    wider = (step[:, 1] - middle[:, 1] / depth * step[:, 0]) / depth * FOCAL
    first = middle[:, 1] / depth * FOCAL + WIDTH / 2 + 0.01 - wider * (WIDTH / 2 - 0.5)
    source = self._source
    np.multiply(np.round(wider * 2**16).astype(np.int32)[:, None], self._across, out=source)
    source += np.round(first * 2**16).astype(np.int32)[:, None]
    source >>= 16
    np.maximum(source, 0, out=source)
    np.minimum(source, WIDTH - 1, out=source)
    source += row[:, None] * WIDTH
    return source

  def _sources(self, middle: np.ndarray, step: np.ndarray) -> np.ndarray:
    middle, step = middle.astype(np.float32), step.astype(np.float32)

    def across(k: int, out: np.ndarray):
      np.multiply(step[:, k:k + 1], self._columns, out=out)
      out += middle[:, k:k + 1]
    across(0, self._z)
    np.maximum(self._z, 0.05, out=self._z)
    np.divide(np.float32(FOCAL), self._z, out=self._z)
    for k, x, size, edge, whole in ((1, self._x, WIDTH, WIDE // 2, self._column), (2, self._y, HEIGHT, 0, self._row)):
      across(k, x)
      x *= self._z
      x += np.float32(size / 2 + 0.1)  # else what stands still falls on one side or the other of a px
      np.maximum(x, edge, out=x)
      np.minimum(x, size - 1 - edge, out=x)
      np.copyto(whole, x, casting='unsafe')
    self._row *= WIDTH
    self._row += self._column
    np.add(self._row[..., None], self._group, out=self._source.reshape(HEIGHT, -1, WIDE))
    return self._source

  def mix(self, before: np.ndarray, after: np.ndarray, part: float, out: np.ndarray) -> np.ndarray:
    """part 0 to 1: from the one to the other"""
    k, two, eight = round(256 * part), np.uint32(0xff00ff), np.uint32(8)  # two of the four colors of a px in each number, with room above them
    low, one = self._low, self._one
    for picture, share, add in ((before, np.uint32(256 - k), False), (after, np.uint32(k), True)):
      np.bitwise_and(picture, two, out=one)
      one *= share
      np.add(low, one, out=low) if add else np.copyto(low, one)
      np.right_shift(picture, eight, out=one)
      one &= two
      one *= share
      np.add(out, one, out=out) if add else np.copyto(out, one)
    low >>= eight
    low &= two
    out &= np.uint32(0xff00ff00)
    out |= low
    return out


class Way:
  """where the car was at each of modeld's frames"""
  def __init__(self):
    self._places: deque[tuple[int, float, float, float]] = deque(maxlen=round(PAST_SECONDS * MODEL_FREQ))  # frame, m ahead, m left, radians left
    self._table = np.zeros((4, 0))  # the same
    self._first = 0.0  # modeld's frame at 0 s, steady although messages come early or late

  def update(self, odometry, now: float):
    if len(odometry.trans) != 3 or len(odometry.rot) != 3:
      return
    frame, first = odometry.frameId, odometry.frameId - now * MODEL_FREQ
    if self._places and not 0 < frame - self._places[-1][0] < MODEL_FREQ:   # modeld began anew
      self._places.clear()
    if not self._places:
      self._places.append((frame - 1, 0.0, 0.0, 0.0))
      self._first = first
    last, x, y, angle = self._places[-1]
    ahead, left, turn = (v * (frame - last) / MODEL_FREQ for v in (odometry.trans[0], -odometry.trans[1], -odometry.rot[2]))
    self._places.append((frame, x + np.cos(angle) * ahead - np.sin(angle) * left, y + np.sin(angle) * ahead + np.cos(angle) * left, angle + turn))
    self._table = np.array(self._places).T
    self._first += (first - self._first) * (0.05 if abs(first - self._first) < 3 else 1.0)

  def frame(self, now: float) -> float | None:
    return now * MODEL_FREQ + self._first if self._places else None

  def between(self, before: float, after: float) -> np.ndarray:
    """m ahead, m left, radians left from the one frame to the other"""
    if not self._places:
      return np.zeros(3)
    (x, x_after), (y, y_after), (angle, angle_after) = (np.interp((before, after), self._table[0], p) for p in self._table[1:])
    s, c = np.sin(angle), np.cos(angle)
    return np.array((c * (x_after - x) + s * (y_after - y), c * (y_after - y) - s * (x_after - x), angle_after - angle))


def glide_left(t: float) -> float:
  """how much of the way back is left at this part of its time: slow at both ends"""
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


def clear_at(meters: np.ndarray, end: float) -> np.ndarray:
  """how clear the path is, 0 to 1, from its first m that are drawn to its end. It goes by the m along the path, as a straight road looks from behind the
  car: where it lies on the screen does not count, a turn can bring it back beside the car or out of the picture"""
  def share(m):
    return (m - meters[0]) / (m - EYE[0])
  return np.interp(share(meters) / share(end), PATH_STOPS, PATH_ALPHAS)


def outline_of(path: np.ndarray, seen_from: tuple[float, float]) -> tuple[np.ndarray, np.ndarray] | None:
  """the path as a band on the screen: its left and right edge in turns [2 n, 2] in px, and m along it [n]"""
  far = path_meters(path[:, 0], path[:, 1])
  start, end = shown_part(path)
  if end < start + 0.1:
    return None
  s = np.geomspace(start, end, 40)
  points = np.stack([np.interp(s, far, path[:, k]) for k in range(3)], 1)
  way = np.gradient(points[:, :2], axis=0)
  way /= np.linalg.norm(way, axis=1, keepdims=True) + 1e-9
  side = np.stack((-way[:, 1], way[:, 0], np.zeros(len(way))), 1) * PATH_WIDTH
  px, depth = on_screen(np.concatenate((points + side, points - side)), seen_from)
  (left, right), (depth_left, depth_right) = np.split(px, 2), np.split(depth, 2)
  in_front = np.minimum(depth_left, depth_right) > 1.0
  n = len(s) if in_front.all() else int(np.argmin(in_front))  # from the car on, up to where the path leaves the picture
  return (np.stack((left[:n], right[:n]), 1).reshape(-1, 2), s[:n]) if n >= 3 else None


class RealityView(Widget):
  def __init__(self):
    super().__init__()
    self._pictures: Pictures | None = None
    self._shown: Scene | None = None
    self._number = 0  # of the newest picture that we took
    self._new: Generator[None] | None = None  # the work for a new picture, in parts
    self._mover = Mover()
    # what the screen shows, and the next | the last picture moved to the place of the new one, and the mix of the two
    self._street, self._next, self._before, self._mixed = (np.zeros((HEIGHT, WIDTH), np.uint32) for _ in range(4))
    # the picture that the next one is made of, modeld's frame that it shows, and from where: its path is still missing
    self._next_view: tuple[Scene, float, tuple[float, float]] | None = None
    self._car: Scene | None = None  # the picture with our own car as the screen shows it
    self._step = 0
    self._path: tuple[np.ndarray, np.ndarray] | None = None  # as the screen shows it
    self._way = Way()
    self._speed = 0.0  # radians a second: how fast the view turns
    self._last_angle: tuple[float, float] | None = None  # s, and the view's angle then
    self._glide: tuple[float, float, float, float] | None = None  # back to the usual view: swiped and lifted at its start, when that was, how long it takes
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
    # when the finger is up the view gets slower as the lists do
    seconds = AUTO_SCROLL_TC * (1 - np.exp(-LEAD_SECONDS / AUTO_SCROLL_TC)) if self._press is None and self._swipes[0].going_on else LEAD_SECONDS
    return Wish(float(wrap(self.angle + np.clip(self._speed * seconds, -LEAD_ANGLE, LEAD_ANGLE))), self.height, *self._late().lamps)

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
    if sm.updated['cameraOdometry']:
      self._way.update(sm['cameraOdometry'], rl.get_time())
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
      self._glide_back(rl.get_time())
    self._measure_speed(rl.get_time())

  def _glide_back(self, now: float):
    if self._glide is None:
      self._swiped = float(wrap(self._swiped))
      way = max(abs(self._swiped) / GLIDE_ANGLE, abs(self._lifted) / GLIDE_HEIGHT)
      self._glide = self._swiped, self._lifted, now, max(GLIDE_SHORTEST, 1.5 * way)  # 1.5: it is fastest in the middle
    swiped, lifted, start, seconds = self._glide
    t = min((now - start) / seconds, 1.0)
    self._swiped, self._lifted = swiped * glide_left(t), lifted * glide_left(t)
    if t == 1.0:
      self._glide = None

  def _measure_speed(self, now: float):
    if self._last_angle is not None and now > self._last_angle[0]:
      seconds = now - self._last_angle[0]
      self._speed += (float(wrap(self.angle - self._last_angle[1])) / seconds - self._speed) * (1 - np.exp(-seconds / SPEED_SECONDS))
    self._last_angle = now, self.angle

  def _render(self, rect: rl.Rectangle):
    newest = self._pictures.newest() if self._pictures is not None else None
    if newest is None:
      return
    if self._shown is None:
      self._number, self._shown = newest[0], self._scene(newest)
      self._move_street(rl.get_time())
      self._show_next()
    self._work(newest)
    fill(self._street, rect)
    if self._path is not None:
      points, colors = self._path
      rl.cpu.target_raylib()
      rl.cpu.triangles(points + np.float32((rect.x, rect.y)), colors, rl.cpu.TRIANGLE_STRIP)
    if self._car.own_car.size:  # the view may look past our car
      blit(self._car.own_car, rect.x + self._car.own_place[0], rect.y + self._car.own_place[1])

  def _work(self, newest):
    steps = TURNING if abs(self._speed) > TURNS else AT_REST
    self._step += 1
    step = steps[self._step % len(steps)]
    if step == 'new' and not self._take_part(newest) and steps is TURNING:
      step = 'both'
    if step in ('street', 'both'):
      self._move_street(rl.get_time())
    if step in ('path', 'both'):
      self._show_next()

  def _take_part(self, newest) -> bool:
    """a part of the work for a new picture. False: there is none"""
    if self._new is not None and next(self._new, 'done') != 'done':
      return True
    self._new = None
    if self._number == newest[0]:
      return False
    self._number = newest[0]
    if self._nearer(newest):
      return False
    self._new = self._take(newest)
    next(self._new)
    return True

  def _nearer(self, newest) -> bool:
    """is the view nearer to the shown picture than to the newest one, which was asked for further on, and the finger has turned back? Most of the newest
    one would lie outside the screen then. The next one comes soon"""
    frame = self._way.frame(rl.get_time())
    shown, new = (abs(wrap(self.angle - seen_from[0])) for seen_from in (self._shown.seen_from, newest[2]))
    return shown + BACK < new and frame is not None and frame - SHOWN_BEHIND * MODEL_FREQ - self._shown.frame < MOST_AHEAD

  @staticmethod
  def _scene(newest) -> Scene:
    number, picture, seen_from, frame, _ = newest
    box = car_box(picture)
    return Scene(number, without_car(picture, box), own_car_of(picture, box), (box[1].start, box[0].start), seen_from, frame)

  def _take(self, newest) -> Generator[None]:
    """the new picture in place of the last one"""
    scene, before = self._scene(newest), self._shown
    yield
    # one that cannot follow to the place of the new one does not fade out, or everything would be there twice
    if self._place(before.seen_from, scene.seen_from) == scene.seen_from and abs(scene.frame - before.frame) <= MOST_AHEAD:
      self._mover.move(before.street, before.seen_from, scene.seen_from, self._way.between(before.frame, scene.frame), self._before)
      for part in FADE_PARTS:
        self._mover.mix(self._before, scene.street, part, self._mixed)
        self._shown = scene._replace(street=self._mixed)
        yield
    self._shown = scene

  def _move_street(self, now: float):
    """The street of the moment that the screen shows, from where the view is now"""
    scene, newest = self._shown, self._way.frame(now)
    frame = newest - SHOWN_BEHIND * MODEL_FREQ if newest is not None else scene.frame
    place = self._place(scene.seen_from, (self.angle, self.height))
    way = self._way.between(scene.frame, np.clip(frame, scene.frame - MOST_BACK, scene.frame + MOST_AHEAD))
    self._mover.move(scene.street, scene.seen_from, place, way, self._next)
    self._next_view = scene, frame, place

  def _show_next(self):
    if self._next_view is None:
      return
    (self._car, frame, place), self._next_view = self._next_view, None
    self._path = self._path_of(min(self._past, key=lambda m: abs(m.frame - frame)), place) if self._past else None
    self._street, self._next = self._next, self._street

  @staticmethod
  def _place(seen_from: tuple[float, float], wanted: tuple[float, float]) -> tuple[float, float]:
    """the wanted angle and height, or as near to them as a picture from there can follow"""
    angle, height = wrap(wanted[0] - seen_from[0]), np.log(wanted[1] / seen_from[1])
    return (wanted[0] if abs(angle) <= FOLLOW_ANGLE else float(seen_from[0] + np.clip(angle, -FOLLOW_ANGLE, FOLLOW_ANGLE)),
            wanted[1] if abs(height) <= FOLLOW_HEIGHT else float(seen_from[1] * np.exp(np.clip(height, -FOLLOW_HEIGHT, FOLLOW_HEIGHT))))

  def _path_of(self, moment: Moment, seen_from: tuple[float, float]) -> tuple[np.ndarray, np.ndarray] | None:
    """this moment's path as a band on the screen: its left and right edge in turns [2 n, 2] in px, and their colors [2 n]"""
    outline = outline_of(moment.path, seen_from) if moment.path is not None else None
    if outline is None:
      return None
    points, meters = outline
    shown_accels = moment.accels is not None and ui_state.has_longitudinal_control
    engaged = accel_colors(np.interp(meters, SLOPES_AT, moment.accels) if shown_accels else np.zeros(len(meters)))
    others = self._status.color({**PATH_COLORS, UIStatus.ENGAGED: rl.Color(0, 0, 0, 0)})
    rgb = np.array((others.r, others.g, others.b)) + self._status.weight(UIStatus.ENGAGED) * engaged
    alphas = 255 * PATH_ALPHA * moment.strength * clear_at(meters, shown_part(moment.path)[1])
    colors = np.column_stack((rgb, alphas)).round().clip(0, 255).astype(np.uint8).repeat(2, 0)
    return points.astype(np.float32), colors.view(np.uint32)[:, 0]
