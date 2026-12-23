"""The map input of the Parallax head, from the route navd sends, the basemap tiles and the GPS (modeld/parallax/navinput.py draws and encodes it)."""
import threading
import time
import zlib
from collections import deque
from functools import lru_cache

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.parallax import navinput
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import EARTH_CIRCUMFERENCE, MapRenderer, mercator
from openpilot.selfdrive.navigation.route import local_meters
from openpilot.selfdrive.navigation.tiles import ArchiveChanged, RemoteTiles
from openpilot.selfdrive.navigation.vector_tile import decode_roads

PERIOD = 4  # mapsd updates (20 Hz) from one map input to the next
LEAD_S = .1  # the car's place is for this long after now: about the middle of the time modeld reads this input
GPS_DELAY_S = .22  # a fix is published this long after the moment it measures, as in training
GPS_ACCURACY_M = 20.
MAX_FIX_AGE_S = 2.
OFF_ROUTE_M, OFF_ROUTE_DEG = 15., 60.  # farther from the route's line, or driving another way = not on the route, as in training
COURSE_SPEED = 3.  # m/s, the GPS course means nothing below it
BEHIND_M, AHEAD_M = 60., 1000.  # the route's line given to navinput
ROADS_M = 700.  # roads are read this far around the car: the corners of the picture are 500 m away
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


def tiles_around(spot, zoom):
  """The map tiles within ROADS_M of a (longitude, latitude)."""
  origin, reach = mercator(np.array([spot]))[0], ROADS_M / (EARTH_CIRCUMFERENCE * np.cos(np.radians(spot[1])))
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

  def start(self):
    threading.Thread(target=self._run, daemon=True).start()
    return self

  def set_route(self, tracker):
    self.job = tracker, set()

  def restart(self):
    """After an error with the tiles: a new reader, and the sections are checked again."""
    self.renderer = None
    self.job = self.job[0], set()

  def renderer_at(self, s):
    """The renderer when the tiles around s meters along the route are loaded, else None."""
    tracker, done = self.job
    if tracker is None:
      return None
    end = min(s + AHEAD_M + (0. if self.in_use else RETURN_M), tracker.distance[-1])
    loaded = set(range(int(max(0., s - AHEAD_M) // SECTION_M), int(end // SECTION_M) + 1)) <= done
    self.in_use = loaded and self.renderer is not None
    return self.renderer if loaded else None

  def _next(self):
    tracker, done = self.job
    if tracker is None or not np.isfinite(tracker.progress):
      return None
    start, end = max(0., tracker.progress - AHEAD_M), min(tracker.distance[-1], tracker.progress + LOAD_AHEAD_M)
    return next(((tracker, done, k) for k in range(int(start // SECTION_M), int(end // SECTION_M) + 1) if k not in done), None)

  def step(self):
    """Load one section. True when there may be more to do now."""
    job = self._next()
    if job is None:
      return False
    tracker, done, k = job
    if self.renderer is None:
      self.renderer = MapRenderer(PMTiles(RemoteTiles()))
    s = np.append(np.arange(k * SECTION_M, (k + 1) * SECTION_M, TILE_STEP_M), (k + 1) * SECTION_M)
    spots = np.column_stack([np.interp(s, tracker.distance, tracker.route[:, axis]) for axis in (0, 1)])
    zoom = self.renderer.zoom
    self.renderer.archive.prefetch({(zoom, x, y) for spot in spots for x, y in tiles_around(spot, zoom)})
    self.failing = False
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
    self.tracker = None
    self.changes: list[tuple] = []
    self.limits = np.empty(0)
    self.driven: deque = deque(maxlen=100)  # (time, m driven since the start), 5 s
    self.progress = None  # (monotonic time of the last used fix, m along the route then)
    self.off_route = False
    self.reason = ''  # why there is no map input now, for the log
    self.archive = None
    self.roads = lru_cache(maxsize=64)(self._load_roads)

  def set_route(self, route, tracker):
    self.tracker = tracker
    self.changes = road_changes(route, tracker.distance) if tracker is not None else []
    self.limits = np.array(route.speedLimits, dtype=np.float64)
    self.progress = None

  def _load_roads(self, z, x, y):
    tile = self.archive.get(z, x, y)
    return None if tile is None else tile_roads(tile)

  def drive(self, now, speed):
    """Called on every update: the distance driven carries the last fix to the time of the picture."""
    t, m = self.driven[-1] if self.driven else (now, 0.)
    self.driven.append((now, m + max(speed, 0.) * min(now - t, .5)))

  def driven_at(self, t):
    times, meters = np.array(self.driven).T
    return float(np.interp(t, times, meters))

  def place(self, gps, received, now, speed):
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
      self.off_route = bool(np.hypot(*(point - spot)) > OFF_ROUTE_M or (gps.speed > COURSE_SPEED and turned > OFF_ROUTE_DEG))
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

    if archive is not self.archive:
      self.archive = archive
      self.roads.cache_clear()
    count = 1 << zoom
    parts = [(self.roads(zoom, x, y), x, y) for x, y in tiles_around(here[0], zoom)]
    parts = [(roads, x, y) for roads, x, y in parts if roads is not None and len(roads[2])]
    if not parts:
      return None  # no road at all around a car on a route: the tiles are not there
    points = np.concatenate([((roads[0] + [x, y]) / count - origin) * [meters, -meters] for roads, x, y in parts])
    first = np.cumsum(np.r_[0, np.concatenate([np.diff(roads[1]) for roads, _, _ in parts])])
    level = np.concatenate([roads[2] for roads, _, _ in parts])
    changes = [((m - lo) * scale, group, side) for m, group, side in self.changes if lo <= m <= hi]
    return navinput.nav_input(line, (s - lo) * scale, changes, (points, first, level), *limits_at(self.limits, distance, s))

  def update(self, sm, renderer):
    """The navModelInput message; not valid when the head must run without a map. An error in it never stops mapsd."""
    try:
      return self.make(sm, renderer)
    except Exception:
      if self.reason != 'error':
        self.reason = 'error'
        cloudlog.exception("mapsd: the model has no map: error")
      return messaging.new_message('navModelInput', valid=False)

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
      s = self.place(sm[source], sm.recv_time[source], now, sm['carState'].vEgo)
      made = self.view(s, renderer.archive, renderer.zoom) if s is not None else None
      reason = 'off the route' if s is None else 'no roads, or past the end of the route' if made is None else ''
    if made is not None:
      picture, numbers = made
      msg.valid = True
      msg.navModelInput = {'feature': navinput.encode(self.params, picture, numbers).tolist(), 'numbers': numbers.tolist(),
                           'picture': zlib.compress(picture.tobytes(), 1), 'targetMonoTime': int((now + LEAD_S) * 1e9),
                           'renderTime': time.monotonic() - start}
    if reason != self.reason:
      self.reason = reason
      cloudlog.warning(f"mapsd: the model {'reads the map' if not reason else 'has no map: ' + reason}")
    return msg
