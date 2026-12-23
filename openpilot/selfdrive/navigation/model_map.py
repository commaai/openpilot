"""The map input of the Parallax head, from the route navd sends, the basemap tiles and the GPS (modeld/parallax/navinput.py draws and encodes it)."""
import json
import threading
import time
import zlib
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np

from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.parallax import mapinput, navinput
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import EARTH_CIRCUMFERENCE, MapRenderer, mercator
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, local_meters
from openpilot.selfdrive.navigation.tiles import ArchiveChanged, RemoteTiles
from openpilot.selfdrive.navigation.vector_tile import decode_roads

GearShifter = car.CarState.GearShifter

PERIOD = 4  # mapsd updates (20 Hz) from one map input to the next
LEAD_S = .1  # the car's place is for this long after now: about the middle of the time modeld reads this input
GPS_DELAY_S = .22  # a fix is published this long after the moment it measures, as in training
GPS_ACCURACY_M = 20.
MAX_FIX_AGE_S = 2.
OFF_ROUTE_M, OFF_ROUTE_DEG = 15., 60.  # farther from the route's line, or driving another way = not on the route, as in training
COURSE_SPEED = 3.  # m/s, the GPS course means nothing below it
SCREEN_AHEAD_M = 2000.  # off the route: this much of the route is drawn on the screen
BEHIND_M, AHEAD_M = 60., 1000.  # the route's line given to navinput
ROADS_M = 700.  # roads are read this far around the car: the corners of the picture are 500 m away
JOINED_M = 30.  # the car joined a route when it was on its line this far from the line's start; off the line after that = it left the route
GEAR_S = 1.  # just after a gear change the car can still roll the other way, and the GPS speed is late
PARKED_M = 50.  # the course at the end of a drive is the course at the start of the next one, when the place is the same
MAX_TILES = 1000  # well inside the 64 MB cache
AROUND_M, AROUND_S = 1500., 300.  # without a route the tiles are loaded this far around the car, and for this long straight ahead
SECTION_M, TILE_STEP_M = 5000., 200.  # the tiles are loaded in sections of the route
LOAD_AHEAD_M = 100e3  # this far ahead: well inside the 64 MB cache, and enough for a stretch without network
RETURN_M = 5000.  # a map that was gone comes back only with this much more of the route loaded, so a weak network does not turn it on and off
RETRY_SECONDS = 2  # a weak network can be there for a few seconds only

# Protomaps kind_detail -> navinput's road classes, where the names differ. living_street is not drawn: the training map has almost none of them
ROAD_CLASS = {'driveway': 'service', 'parking_aisle': 'service', 'alley': 'service'}


def road_changes(route, distance):
  """[(m along the route, group, side)] of a navRoute message"""
  out = []
  for m in route.maneuvers:
    change = navinput.mapbox_kind(m.type, m.modifier)
    if change is not None and m.index < len(distance):
      out.append((float(distance[m.index]), *change))
  return out


def limits_at(limits, distance, s):
  """(limit now, the next known limit that differs from it, m to it), 0 = unknown. limits: km/h from each route point to the next"""
  if len(limits) != len(distance):
    return 0., 0., 0.
  now = int(np.clip(np.searchsorted(distance, s, side='right') - 1, 0, len(limits) - 1))
  ahead = np.flatnonzero((limits[now + 1:] > 0) & (limits[now + 1:] != limits[now]))
  if not len(ahead):
    return float(limits[now]), 0., 0.
  k = now + 1 + int(ahead[0])
  return float(limits[now]), float(limits[k]), float(distance[k] - s)


def tiles_around(spot, zoom, distance=ROADS_M):
  """The map tiles within so many meters of a (longitude, latitude)."""
  origin, reach = mercator(np.array([spot]))[0], distance / (EARTH_CIRCUMFERENCE * np.cos(np.radians(spot[1])))
  count = 1 << zoom
  low, high = (np.floor((origin + d * reach) * count).astype(int).tolist() for d in (-1, 1))
  return [(x % count, y) for x in range(low[0], high[0] + 1) for y in range(low[1], high[1] + 1)]


def tile_roads(tile):
  """(points [n, 2] as fractions of the tile, first [k + 1], brightness [k]) of a tile's drawn roads"""
  points, level = [], []
  for road in decode_roads(tile):
    brightness = navinput.road_level(ROAD_CLASS.get(road.detail, road.detail))
    if brightness:
      points.append(road.points)
      level.append(brightness)
  first = np.cumsum([0] + [len(p) for p in points])
  return np.concatenate(points) if points else np.empty((0, 2)), first, np.array(level, dtype=np.uint8)


class TileLoader:
  """Loads the tiles along the route in a thread, nearest first, so mapsd and the model never wait for the network. It tries again until it
  works; a place whose tiles are not all there has no map."""
  def __init__(self):
    self.renderer = None
    self.job: tuple = (None, set())  # (the route's tracker, the loaded sections)
    self.in_use = False
    self.failing = False
    self.tiles: set[tuple[int, int, int]] = set()  # all loaded tiles, (zoom, x, y)
    self.around = None  # off the route: the car's (longitude, latitude), its course and its speed
    self.steady = False  # there is more than the tiles around the car: a weak network does not turn the map on and off

  def start(self):
    threading.Thread(target=self._run, daemon=True).start()
    return self

  def set_route(self, tracker):
    self.job = tracker, set()

  def restart(self):
    """After an error with the tiles: a new reader, and the sections are checked again."""
    self.renderer = None
    self.job = self.job[0], set()
    self.tiles = set()

  def renderer_at(self, s):
    """The renderer when the tiles around s meters along the route are loaded, else None."""
    tracker, done = self.job
    if tracker is None:
      return None
    end = min(s + AHEAD_M + (0. if self.in_use else RETURN_M), tracker.distance[-1])
    loaded = set(range(int(max(0., s - AHEAD_M) // SECTION_M), int(end // SECTION_M) + 1)) <= done
    self.in_use = loaded and self.renderer is not None
    self.steady = self.steady or self.in_use
    return self.renderer if loaded else None

  def renderer_around(self, spot, course=None, speed=0.):
    """The renderer when the tiles around any (longitude, latitude) are loaded, else None. The thread loads them, and more of them in the direction
    of the course. A map that was gone comes back only with those."""
    self.around = spot, course, speed
    renderer = self.renderer
    if renderer is None or not {(renderer.zoom, x, y) for x, y in tiles_around(spot, renderer.zoom)} <= self.tiles:
      self.steady = False
    return renderer if self.steady else None

  def _tiles(self, spots, distance=ROADS_M + TILE_STEP_M):
    """TILE_STEP_M more: the car is between two spots most of the time"""
    if self.renderer is None:
      self.renderer = MapRenderer(PMTiles(RemoteTiles()))
    zoom = self.renderer.zoom
    return {(zoom, x, y) for spot in spots for x, y in tiles_around(spot, zoom, distance)}

  def _load(self, tiles):
    renderer = self.renderer
    renderer.archive.prefetch(tiles)
    self.tiles |= tiles
    self.failing = False

  def _load_ahead(self, spot, course, speed):
    """Off the route: a wider area and the way straight ahead, for a stretch without network."""
    tiles = self._tiles([spot], AROUND_M)
    if course is not None:
      way = np.arange(0., speed * AROUND_S, TILE_STEP_M)[:, None] / METERS_PER_DEGREE
      east, north = np.sin(np.radians(course)) / np.cos(np.radians(spot[1])), np.cos(np.radians(course))
      tiles |= self._tiles(np.array(spot) + way * [east, north])
    if not tiles <= self.tiles:
      self._load(tiles)
      if len(self.tiles) > MAX_TILES:  # the oldest ones can be gone from the cache
        self.tiles = tiles

  def _next(self):
    tracker, done = self.job
    if tracker is None or not np.isfinite(tracker.progress):
      return None
    start, end = max(0., tracker.progress - AHEAD_M), min(tracker.distance[-1], tracker.progress + LOAD_AHEAD_M)
    return next(((tracker, done, k) for k in range(int(start // SECTION_M), int(end // SECTION_M) + 1) if k not in done), None)

  def step(self):
    """Load the tiles around a car off the route, then one section. True when there may be more to do now."""
    around, self.around = self.around, None
    if around is not None:
      near = self._tiles([around[0]])
      if not near <= self.tiles:
        self._load(near)
      self._load_ahead(*around)
      self.steady = True
    job = self._next()
    if job is None:
      return False
    tracker, done, k = job
    s = np.append(np.arange(k * SECTION_M, (k + 1) * SECTION_M, TILE_STEP_M), (k + 1) * SECTION_M)
    spots = np.column_stack([np.interp(s, tracker.distance, tracker.route[:, axis]) for axis in (0, 1)])
    self._load(self._tiles(spots))
    done.add(k)
    return True

  def failed(self, error):
    if not self.failing:  # its text has no place and no address, see tiles.py
      cloudlog.error(f"mapsd: map tiles failed: {type(error).__name__}: {error}")
    self.failing = True
    # without network the loaded sections stay in use, any other error needs a new reader
    if isinstance(error, ArchiveChanged) or not isinstance(error, OSError):
      self.restart()

  def _run(self):
    while True:
      try:
        more = self.step()
      except Exception as e:
        self.failed(e)
        time.sleep(RETRY_SECONDS)
        continue
      if not more:
        time.sleep(.2)


class ModelMap:
  def __init__(self, params):
    self.params = {k: v for k, v in params.items() if k.startswith('nav.')}
    # what the head was trained with. 0: the map only on a route, on the route's line and in its direction. 1: also the roads around the car without a
    # route. 2: every map is at the car's own GPS place and in its course (mapinput.py)
    self.trained = int(params['nav.roads_only'][0]) if 'nav.roads_only' in params else 0
    self.tracker = None
    self.changes: list[tuple] = []
    self.limits = np.empty(0)
    self.turn_failed = False
    self.driven: deque = deque(maxlen=100)  # (time, m driven forward since the start, the same less the m in reverse), 5 s
    self.progress = None  # (monotonic time of the last used fix, m along the route then)
    self.off_route = False
    self.around_failed = False
    self.course = None  # navinput.hold_course
    self.roads_only = False
    self.gear = False, -np.inf  # (reverse, since when)
    self.parked = Path(Paths.comma_home() if PC else '/data') / 'navigation' / 'parked.json'
    self.parked_course = None  # the one in the file
    self.joined = False
    self.reason = ''  # why there is no map input now, for the log
    self.archive = None
    self.roads = lru_cache(maxsize=64)(self._load_roads)

  def set_route(self, route, tracker):
    self.tracker = tracker
    self.changes = road_changes(route, tracker.distance) if tracker is not None else []
    self.limits = np.array(route.speedLimits, dtype=np.float64)
    self.progress = None
    self.joined = False

  def _load_roads(self, z, x, y):
    tile = self.archive.get(z, x, y)
    return None if tile is None else tile_roads(tile)

  def drive(self, now, speed, reverse=False):
    """Called on every update: the distance driven carries the last fix to the time of the picture. Some cars give a speed below 0 in reverse."""
    t, forward, signed = self.driven[-1] if self.driven else (now, 0., 0.)
    passed = min(now - t, .5)
    self.driven.append((now, forward + max(speed, 0.) * passed, signed + (-abs(speed) if reverse else speed) * passed))

  def driven_at(self, t, signed=False):
    times, *meters = np.array(self.driven).T
    return float(np.interp(t, times, meters[signed]))

  def place(self, gps, received, now, speed, course_speed):
    """Meters along the route at now + LEAD_S, or None when the car is not on it."""
    fix_time = received - GPS_DELAY_S
    if self.progress is None or self.progress[0] != received:
      s = self.tracker.project(gps.longitude, gps.latitude)
      point = local_meters([gps.longitude, gps.latitude], self.tracker.route[0])
      spot = [np.interp(s, self.tracker.distance, self.tracker.path[:, axis]) for axis in (0, 1)]
      along = [[np.interp(np.clip(s + d, 0, self.tracker.distance[-1]), self.tracker.distance, self.tracker.path[:, axis]) for axis in (0, 1)]
               for d in (-navinput.CHORD_M, navinput.CHORD_M)]
      course = np.degrees(np.arctan2(along[1][0] - along[0][0], along[1][1] - along[0][1]))
      turned = abs((gps.bearingDeg - course + 180) % 360 - 180)
      self.off_route = bool(np.hypot(*(point - spot)) > OFF_ROUTE_M or (course_speed > COURSE_SPEED and turned > OFF_ROUTE_DEG))
      self.progress = received, s
    if self.off_route:
      return None
    return self.progress[1] + self.driven_at(now) - self.driven_at(fix_time) + max(speed, 0.) * LEAD_S

  def view(self, s, archive, zoom):
    """navinput.nav_input for the car at s meters along the route, from the vectors in local meters around it."""
    route, distance = self.tracker.route, self.tracker.distance
    lo, hi = max(0., s - BEHIND_M), min(distance[-1], s + AHEAD_M)
    if not lo <= s < hi:
      return None
    window = np.r_[lo, distance[(distance > lo) & (distance < hi)], hi]
    window = np.column_stack([np.interp(window, distance, route[:, axis]) for axis in (0, 1)])
    here = np.array([[np.interp(s, distance, route[:, axis]) for axis in (0, 1)]])
    origin, meters = mercator(here)[0], EARTH_CIRCUMFERENCE * np.cos(np.radians(here[0, 1]))
    line = (mercator(window) - origin) * [meters, -meters]
    scale = navinput.along(line)[-1] / (hi - lo)  # the route's meters are of a round earth, the picture's of the flat map
    roads = self.roads_around(here[0], archive, zoom)
    if roads is None:
      return None  # no road at all around a car on a route: the tiles are not there
    changes = [((m - lo) * scale, group, side) for m, group, side in self.changes if lo <= m <= hi]
    return navinput.nav_input(line, (s - lo) * scale, changes, roads, *limits_at(self.limits, distance, s))

  def roads_around(self, spot, archive, zoom):
    """(points in local meters around a (longitude, latitude), first, brightness) of the roads there, None without any"""
    origin, meters = mercator(np.array([spot]))[0], EARTH_CIRCUMFERENCE * np.cos(np.radians(spot[1]))
    if archive is not self.archive:
      self.archive = archive
      self.roads.cache_clear()
    count = 1 << zoom
    parts = [(self.roads(zoom, x, y), x, y) for x, y in tiles_around(spot, zoom)]
    parts = [(roads, x, y) for roads, x, y in parts if roads is not None and len(roads[2])]
    if not parts:
      return None
    points = np.concatenate([((roads[0] + [x, y]) / count - origin) * [meters, -meters] for roads, x, y in parts])
    first = np.cumsum(np.r_[0, np.concatenate([np.diff(roads[1]) for roads, _, _ in parts])])
    level = np.concatenate([roads[2] for roads, _, _ in parts])
    return points, first, level

  def look(self, sm):
    """On every pass of mapsd's loop: the distance driven, and the course after every fix, as in training. An error in it never stops mapsd."""
    now, reverse, source = time.monotonic(), sm['carState'].gearShifter == GearShifter.reverse, latest_gps_source(sm)
    self.drive(now, sm['carState'].vEgo, reverse)
    if source is None:
      return
    try:
      self.turn(sm[source], reverse, now)
    except Exception:
      if not self.turn_failed:
        cloudlog.exception("mapsd: the course of the map failed")
      self.turn_failed = True

  def turn(self, gps, reverse, now):
    """Keeps the course up to date. A parked car does not turn: its last course is there again at the next start."""
    if reverse != self.gear[0]:
      self.gear = reverse, now
    if now - self.gear[1] > GEAR_S:
      self.course = navinput.hold_course(self.course, gps.bearingDeg, gps.speed, reverse)
    if gps.speed > navinput.COURSE_SPEED or gps.horizontalAccuracy > GPS_ACCURACY_M:
      return
    if self.course is None:
      if self.parked.exists():
        longitude, latitude, course = json.loads(self.parked.read_text())
        if np.hypot(*local_meters((longitude, latitude), (gps.longitude, gps.latitude))) < PARKED_M:
          self.course = self.parked_course = course
    elif self.course != self.parked_course:
      self.parked_course = self.course
      self.parked.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
      self.parked.write_text(json.dumps([gps.longitude, gps.latitude, self.course]))

  def moved(self, sm, source, now):
    """m the car drove since the moment the fix measures, below 0 in reverse"""
    car_state = sm['carState']
    speed = -abs(car_state.vEgo) if car_state.gearShifter == GearShifter.reverse else car_state.vEgo
    return self.driven_at(now, signed=True) - self.driven_at(sm.recv_time[source] - GPS_DELAY_S, signed=True) + speed * LEAD_S

  @staticmethod
  def local(points, spot):
    """(longitude, latitude) points in the frame of roads_around"""
    meters = EARTH_CIRCUMFERENCE * np.cos(np.radians(spot[1]))
    return (mercator(points) - mercator(np.array([spot]))[0]) * [meters, -meters]

  def route_ahead(self, start, end, s, spot):
    """The route for mapinput.nav_input from start to end (m along it). s: where the car is on it, None = it did not join it yet"""
    route, distance = self.tracker.route, self.tracker.distance
    window = np.r_[start, distance[(distance > start) & (distance < end)], end]
    line = self.local(np.column_stack([np.interp(window, distance, route[:, axis]) for axis in (0, 1)]), spot)
    scale = navinput.along(line)[-1] / (end - start)  # as in view
    if s is None:
      return line, None, [], 0., 0., 0.
    changes = [((m - start) * scale, group, side) for m, group, side in self.changes if start <= m <= end]
    return line, (s - start) * scale, changes, *limits_at(self.limits, distance, s)

  def make_own_place(self, sm, renderer, loader):
    """The message for a head that reads every map at the car's own place"""
    now = time.monotonic()
    msg = messaging.new_message('navModelInput', valid=False)
    source = latest_gps_source(sm)
    if source is None or loader is None:
      return msg, 'no GPS fix'
    gps = sm[source]
    spot, course = (gps.longitude, gps.latitude), self.course
    speed = sm['carState'].vEgo
    s = self.place(gps, sm.recv_time[source], now, speed, abs(speed)) if self.tracker is not None else None  # the car's speed, as in training
    if s is None or renderer is None:
      renderer = loader.renderer_around(spot, course, gps.speed)
    if renderer is None:
      return msg, 'no tiles'
    route = None
    if self.tracker is not None:
      length = self.tracker.distance[-1]
      if s is not None and s < length:
        self.joined = self.joined or s >= JOINED_M
        route = self.route_ahead(max(0., s - BEHIND_M), min(length, s + AHEAD_M), max(s, 0.), spot)
      elif s is None and not self.joined:
        route = self.route_ahead(0., min(length, AHEAD_M + BEHIND_M), None, spot)
      if course is None:  # only for the screen: the car did not drive yet, the way of the route is up
        course = self.tracker.pose(max(self.tracker.progress, 0.))[2]
    roads = self.roads_around(spot, renderer.archive, renderer.zoom) or (np.empty((0, 2)), np.zeros(1, int), np.empty(0, np.uint8))
    moved = self.moved(sm, source, now)
    made = mapinput.nav_input((0., 0.), course, moved, roads, route)
    if made is not None and route is not None and not made[0][1].any():
      # the route is outside the picture: training has no such map (only the disc at the edge), it has the roads alone
      route = None
      made = mapinput.nav_input((0., 0.), course, moved, roads)
    if made is None:
      return msg, 'the course is not known' if course is None else 'nothing is mapped here'
    picture, numbers = made
    msg.navModelInput.picture = zlib.compress(picture.tobytes(), 1)
    if now - sm.recv_time[source] > MAX_FIX_AGE_S or gps.horizontalAccuracy > GPS_ACCURACY_M:
      return msg, 'no GPS fix'
    if not sm.alive['carState']:
      return msg, 'no car speed'
    if self.course is None:
      return msg, 'the course is not known'
    if not picture[0].any():  # the head never saw a map without a road, and a route is on a road: something is missing
      return msg, 'no road in the picture'
    msg.navModelInput.feature = mapinput.encode(self.params, picture, numbers).tolist()
    msg.navModelInput.numbers = numbers.tolist()
    msg.navModelInput.targetMonoTime = int((now + LEAD_S) * 1e9)
    msg.navModelInput.renderTime = time.monotonic() - now
    msg.navModelInput.roadsOnly = route is None
    msg.valid = True
    return msg, ''

  def around(self, sm, loader):
    """While the head has no map with a route: (picture for the screen, picture for a head trained with only the roads, its numbers), None = no map.
    The car is at its GPS place, which can be off the road. The screen shows the route too, if there is one."""
    source = latest_gps_source(sm)
    if loader is None or source is None or (self.tracker is None and not self.trained):
      return None
    gps, now = sm[source], time.monotonic()
    spot, course = (gps.longitude, gps.latitude), self.course
    renderer = loader.renderer_around(spot, course, gps.speed)
    if renderer is None:
      return None
    roads = self.roads_around(spot, renderer.archive, renderer.zoom)
    if course is None and self.tracker is not None:  # for the screen: the car did not drive yet, the way of the route is up
      course = self.tracker.pose(max(self.tracker.progress, 0.))[2]
    if roads is None or course is None:
      return None
    moved = self.moved(sm, source, now)
    made = navinput.roads_only((0., 0.), course, moved, roads)
    if made is None:
      return None
    picture, numbers = made
    usable = self.course is not None and sm.alive['carState'] and gps.horizontalAccuracy <= GPS_ACCURACY_M
    shown = picture.copy()
    if self.tracker is not None:
      route, distance, progress = self.tracker.route, self.tracker.distance, max(self.tracker.progress, 0.)
      window = np.r_[progress, distance[(distance > progress) & (distance < progress + SCREEN_AHEAD_M)], min(progress + SCREEN_AHEAD_M, distance[-1])]
      window = np.column_stack([np.interp(window, distance, route[:, axis]) for axis in (0, 1)])
      up = np.array([np.sin(np.radians(course)), np.cos(np.radians(course))])
      line = navinput.to_car(self.local(window, spot), moved * up, up)
      shown[1] = navinput.draw(line, [0, len(line)], [255])
    return shown, picture if usable else None, numbers

  def update(self, sm, renderer, loader=None):
    """The navModelInput message; not valid when the head must run without a map, then with only a picture for the screen, if there can be one.
    An error in it never stops mapsd."""
    try:
      if self.trained == 2:
        msg, reason = self.make_own_place(sm, renderer, loader)
        self.log(reason)
        return msg
      msg = self.make(sm, renderer)
    except Exception:
      if self.reason != 'error':
        self.reason = 'error'
        cloudlog.exception("mapsd: the model has no map: error")
      msg = messaging.new_message('navModelInput', valid=False)
      if self.trained == 2:
        return msg
    try:
      if not msg.valid:
        self.fill_around(msg, self.around(sm, loader))
    except Exception:
      if not self.around_failed:
        self.around_failed = True
        cloudlog.exception("mapsd: no map around the car")
    return msg

  def fill_around(self, msg, made):
    start = time.monotonic()
    shown, picture, numbers = made if made is not None else (None, None, None)
    roads_only = picture is not None and self.trained == 1
    if roads_only:
      msg.navModelInput = {'feature': navinput.encode(self.params, picture, numbers).tolist(), 'numbers': numbers.tolist(), 'roadsOnly': True,
                           'targetMonoTime': int((start + LEAD_S) * 1e9), 'renderTime': time.monotonic() - start}
      msg.valid = True
    if shown is not None:
      msg.navModelInput.picture = zlib.compress(shown.tobytes(), 1)
    if roads_only != self.roads_only:
      self.roads_only = roads_only
      cloudlog.warning(f"mapsd: the model {'reads' if roads_only else 'does not read'} the roads around the car")

  def make(self, sm, renderer):
    start = now = time.monotonic()
    msg = messaging.new_message('navModelInput', valid=False)
    made, reason = None, ''
    source = latest_gps_source(sm)
    if self.tracker is None:
      reason = 'no route'
    elif renderer is None:
      reason = 'no tiles'
    elif source is None or now - sm.recv_time[source] > MAX_FIX_AGE_S or sm[source].horizontalAccuracy > GPS_ACCURACY_M:
      reason = 'no GPS fix'
    elif not sm.alive['carState']:
      reason = 'no car speed'
    else:
      s = self.place(sm[source], sm.recv_time[source], now, sm['carState'].vEgo, sm[source].speed)
      made = self.view(s, renderer.archive, renderer.zoom) if s is not None else None
      reason = 'off the route' if s is None else 'no roads, or past the end of the route' if made is None else ''
    if made is not None:
      picture, numbers = made
      msg.valid = True
      msg.navModelInput = {'feature': navinput.encode(self.params, picture, numbers).tolist(), 'numbers': numbers.tolist(),
                           'picture': zlib.compress(picture.tobytes(), 1), 'targetMonoTime': int((now + LEAD_S) * 1e9),
                           'renderTime': time.monotonic() - start}
    self.log(reason)
    return msg

  def log(self, reason):
    if reason != self.reason:
      self.reason = reason
      cloudlog.warning(f"mapsd: the model {'reads the map' if not reason else 'has no map: ' + reason}")
