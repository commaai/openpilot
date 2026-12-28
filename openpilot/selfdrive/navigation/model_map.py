"""The map input of models with nav_mode around_car, drawn as in their training data: a picture around the car, its heading up
(all roads, the route ahead, the next road change), and numbers for the next two road changes."""
import numpy as np

from openpilot.selfdrive.navigation.odin import mapbox_to_odin
from openpilot.selfdrive.navigation.route import PROJECTION_WINDOW, RouteTracker, angle_between, local_meters, nearest_segment

NAV_MODE = 'around_car'

SIZE = 256
AHEAD = 400.0  # meters from the car to the top of the picture
CAR_AT = 0.75  # of the height
METERS_PER_PIXEL = AHEAD / (SIZE * CAR_AT)
SCALE = 2  # drawn this many times larger, then averaged down
ROAD_WIDTH = 7.0  # meters
ROADS_RADIUS = 560.0  # meters around the car, past the corners of the picture

# brightness by the OSM highway type; other types are not drawn
ROAD_LEVELS = {'motorway': 255, 'trunk': 235, 'primary': 215, 'secondary': 195, 'tertiary': 175, 'unclassified': 155, 'residential': 135,
               'living_street': 115, 'service': 115, 'driveway': 115, 'parking_aisle': 115, 'alley': 115, 'track': 115}
RAMP_LEVEL = 165

GROUPS = ('turn', 'slight', 'keep', 'exit', 'ramp', 'merge', 'roundabout', 'uturn', 'arrive')
ODIN_GROUPS = {4: ('arrive', 0), 5: ('arrive', 0), 6: ('arrive', 0), 9: ('slight', 1), 10: ('turn', 1), 11: ('turn', 1), 12: ('uturn', 1),
               13: ('uturn', -1), 14: ('turn', -1), 15: ('turn', -1), 16: ('slight', -1), 17: ('ramp', 0), 18: ('ramp', 1), 19: ('ramp', -1),
               20: ('exit', 1), 21: ('exit', -1), 23: ('keep', 1), 24: ('keep', -1), 25: ('merge', 0), 26: ('roundabout', 0),
               37: ('merge', 1), 38: ('merge', -1)}  # side: -1 left, 1 right
CHANGE_LEN = len(GROUPS) + 7
NUMBERS_LEN = 45  # two road changes, then speed limits and the way back to the route, which training left at zero
PICTURE_SHAPE = (3, SIZE, SIZE)
FRAME_SIZE = 3 * SIZE * SIZE + 4 * NUMBERS_LEN

MARK_TURN = (40.0, 60.0)  # meters marked before and after a turn
MARK_SPLIT = (40.0, 200.0)  # and an exit, a fork, a ramp or a merge
PASSED = 20.0  # a road change stays the next one this far behind the car
CHANGES_AHEAD = 1000.0
ANOTHER_WAY = 60.0  # degrees
WAY_AHEAD = 3.0  # meters
PAST = 10.0  # meters past the nearest spot on a part of the route that goes another way

RoadChange = tuple[float, str, int]  # meters along the route, group, side
Roads = tuple[np.ndarray, np.ndarray, np.ndarray]  # points, the index where each road starts and the end, brightness


def road_level(detail: str) -> int:
  if detail.endswith('_link'):
    return RAMP_LEVEL if detail[:-5] in ROAD_LEVELS else 0
  return ROAD_LEVELS.get(detail, 0)


def road_changes(maneuvers, distance: np.ndarray) -> list[RoadChange]:
  """The road changes of a navRoute's maneuvers. The distance is of each of its coordinates."""
  changes = []
  for m in maneuvers:
    change = ODIN_GROUPS.get(mapbox_to_odin(m.type, m.modifier))
    if change is not None and m.index < len(distance):
      changes.append((float(distance[m.index]), *change))
  return sorted(changes, key=lambda c: c[0])


class RoutePlace:
  """Meters along the route. The nearest spot counts only where the route goes the way the car points: inside a wide turn the road after
  it gets nearest halfway through."""
  def __init__(self, tracker: RouteTracker):
    self.path, self.distance = tracker.path, tracker.distance
    self.origin = tracker.route[0]
    self.place: float | None = None
    self.sure = True
    self.driven = 0.0

  def same_way(self, s: float, course: float) -> bool:
    s = min(s, self.distance[-1] - WAY_AHEAD)
    ends = np.clip([s, s + WAY_AHEAD], 0, self.distance[-1])
    east, north = (np.diff(np.interp(ends, self.distance, self.path[:, axis]))[0] for axis in (0, 1))
    return (east == 0 and north == 0) or bool(angle_between(np.degrees(np.arctan2(east, north)), course) <= ANOTHER_WAY)

  def update(self, longitude: float, latitude: float, course: float, driven: float) -> float:
    """driven: the odometer at this position"""
    previous = -np.inf if self.place is None else self.place
    near = np.flatnonzero((self.distance[1:] >= previous + PROJECTION_WINDOW[0]) & (self.distance[:-1] <= previous + PROJECTION_WINDOW[1]))
    if not len(near):
      near = np.arange(len(self.path) - 1)
    segment, along, _ = nearest_segment(self.path[near], self.path[near + 1], local_meters([longitude, latitude], self.origin))
    segment = near[segment]
    nearest = float(self.distance[segment] + along * (self.distance[segment + 1] - self.distance[segment]))
    if self.place is None:
      self.place = nearest
    elif self.same_way(nearest, course):
      self.place = max(self.place, nearest) if self.sure else nearest
      self.sure = True
    else:
      self.place = min(self.place + max(driven - self.driven, 0.0), max(self.place, nearest + PAST))
      self.sure = False
    self.driven = driven
    return self.place


def path_distance(line: np.ndarray) -> np.ndarray:
  return np.r_[0.0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]


def points_at(line: np.ndarray, distance: np.ndarray, s) -> np.ndarray:
  return np.stack([np.interp(s, distance, line[:, 0]), np.interp(s, distance, line[:, 1])], -1)


def piece(line: np.ndarray, distance: np.ndarray, start: float, end: float) -> np.ndarray:
  if end <= start:
    return np.empty((0, 2))
  return points_at(line, distance, np.r_[start, distance[(distance > start) & (distance < end)], end])


def turn_angle(line: np.ndarray, distance: np.ndarray, s: float, side: int) -> float:
  """Degrees to the right: the largest change of direction to this side, over junctions up to 30 m wide."""
  best = 0.0
  for width in (0, 10, 20, 30) if side else (0,):
    a, b, c, d = points_at(line, distance, np.clip([s - 25, s - 5, s + width + 5, s + width + 25], 0, distance[-1]))
    u, v = b - a, d - c
    if u.any() and v.any():
      angle = float(-np.degrees(np.arctan2(u[0] * v[1] - u[1] * v[0], u @ v)))
      best = angle if not side or angle * side > best * side else best
  return best


def to_car(points: np.ndarray, car: np.ndarray, up: np.ndarray) -> np.ndarray:
  """East/north meters to meters ahead of the car and to its right."""
  d = points - car
  return np.stack([d[..., 0] * up[0] + d[..., 1] * up[1], d[..., 0] * up[1] - d[..., 1] * up[0]], -1)


BRUSH_RADIUS = ROAD_WIDTH / 2 * SCALE / METERS_PER_PIXEL
PAD = int(BRUSH_RADIUS) + 1
BRUSH = [(y, x) for y in range(-PAD, PAD + 1) for x in range(-PAD, PAD + 1) if x * x + y * y <= BRUSH_RADIUS**2]


def draw(points: np.ndarray, starts: np.ndarray, levels: np.ndarray) -> np.ndarray:
  """Lines in the car's frame, the brightest on top."""
  size, scale = SIZE * SCALE, SCALE / METERS_PER_PIXEL
  padded = size + 2 * PAD
  thin = np.zeros((padded, padded), dtype=np.uint8)
  if len(points) > 1 and len(levels):
    col = size / 2 + points[:, 1] * scale + PAD
    row = size * CAR_AT - points[:, 0] * scale + PAD
    line = np.repeat(np.arange(len(levels)), np.diff(starts))
    a = np.flatnonzero(line[1:] == line[:-1])
    b = a + 1
    seen = (np.maximum(col[a], col[b]) >= 0) & (np.minimum(col[a], col[b]) < padded) & (np.maximum(row[a], row[b]) >= 0) & (np.minimum(row[a], row[b]) < padded)
    a, b = a[seen], b[seen]
    level = np.asarray(levels, dtype=np.uint8)[line[a]]
    order = np.argsort(level, kind='stable')
    a, b, level = a[order], b[order], level[order]
    # clip each segment to the picture, then put its points at most a pixel apart
    low, high = np.zeros(len(a)), np.ones(len(a))
    for v in (col, row):
      d = v[b] - v[a]
      flat = np.abs(d) < 1e-9
      d = np.where(flat, 1.0, d)
      t0, t1 = -v[a] / d, (padded - 1 - v[a]) / d
      low = np.where(flat, low, np.maximum(low, np.minimum(t0, t1)))
      high = np.where(flat, high, np.minimum(high, np.maximum(t0, t1)))
    keep = high >= low
    a, b, level, low, high = a[keep], b[keep], level[keep], low[keep], high[keep]
    if len(a):
      n = np.ceil(np.hypot(col[b] - col[a], row[b] - row[a]) * (high - low)).astype(int) + 1
      segment = np.repeat(np.arange(len(n)), n)
      step = np.arange(len(segment)) - np.repeat(np.cumsum(n) - n, n)
      t = low[segment] + (high - low)[segment] * step / np.maximum(n - 1, 1)[segment]
      x = np.clip(np.floor(col[a[segment]] + (col[b] - col[a])[segment] * t).astype(int), 0, padded - 1)
      y = np.clip(np.floor(row[a[segment]] + (row[b] - row[a])[segment] * t).astype(int), 0, padded - 1)
      thin[y, x] = level[segment]
  wide = np.zeros((size, size), dtype=np.uint8)
  for y, x in BRUSH:
    np.maximum(wide, thin[PAD + y:PAD + y + size, PAD + x:PAD + x + size], out=wide)
  return (wide.reshape(SIZE, SCALE, SIZE, SCALE).sum((1, 3), dtype=np.uint16) // SCALE**2).astype(np.uint8)


def model_map(car: np.ndarray, course: float, roads: Roads, line: np.ndarray, s: float, changes: list[RoadChange]) -> tuple[np.ndarray, np.ndarray]:
  """(picture, numbers) for the car at an east/north position, s meters along the route's line in the same frame."""
  up = np.array([np.sin(np.radians(course)), np.cos(np.radians(course))])
  picture, numbers = np.zeros(PICTURE_SHAPE, dtype=np.uint8), np.zeros(NUMBERS_LEN, dtype=np.float32)
  points, starts, levels = roads
  if len(levels):
    picture[0] = draw(to_car(points, car, up), starts, levels)

  distance = path_distance(line)
  ahead = to_car(piece(line, distance, s, min(distance[-1], s + CHANGES_AHEAD)), car, up)
  picture[1] = draw(ahead, np.array([0, len(ahead)]), np.array([255]))

  changes = [c for c in changes if c[0] <= min(distance[-1], s + CHANGES_AHEAD) + 1]
  passed = sum(1 for c in changes if c[0] + PASSED <= s)
  for i, (start, group, side) in enumerate(changes[passed:passed + 2]):
    angle = turn_angle(line, distance, start, side)
    if group == 'arrive':
      side, angle = 0, 0.0
    elif group == 'ramp' and angle * side >= 45:  # a ramp that starts with a real turn
      group = 'turn'
    d = np.clip(start - s, 0, 1e4)
    out = numbers[i * CHANGE_LEN:(i + 1) * CHANGE_LEN]
    out[GROUPS.index(group)] = 1
    out[len(GROUPS):] = [side, np.clip(angle / 90, -2, 2), 1, min(d, 1000) / 1000, np.exp(-d / 30), np.exp(-d / 100), np.exp(-d / 300)]

  marks = []
  for start, group, _ in changes[max(passed - 1, 0):passed + 1]:  # what is left of the last change, and the next one
    if group != 'arrive':
      before, after = MARK_TURN if group in ('turn', 'uturn') else MARK_SPLIT
      marks.append(to_car(piece(line, distance, max(s, start - before), min(distance[-1], start + after)), car, up))
  marks = [m for m in marks if len(m)]
  if marks:
    picture[2] = draw(np.concatenate(marks), np.r_[0, np.cumsum([len(m) for m in marks])], np.full(len(marks), 255))
  return picture, numbers


def pack(picture: np.ndarray, numbers: np.ndarray) -> np.ndarray:
  """One buffer, so the model never gets a picture with the numbers of another."""
  return np.concatenate([picture.ravel(), numbers.astype(np.float32).view(np.uint8)])


def unpack(data) -> tuple[np.ndarray, np.ndarray]:
  frame = np.frombuffer(data, dtype=np.uint8, count=FRAME_SIZE)
  return frame[:-4 * NUMBERS_LEN].reshape(PICTURE_SHAPE), frame[-4 * NUMBERS_LEN:].copy().view(np.float32)
