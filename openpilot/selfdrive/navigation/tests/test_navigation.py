import gzip
import io
import json
import pickle
import re
import struct
import tempfile
import threading
import time
import unittest
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.helpers import model_nav_heading_half_window, model_nav_mode, read_model_metadata
from openpilot.selfdrive.modeld.modeld import gate_nav_inputs, wide_calib_from_model
from openpilot.selfdrive.navigation import model_map
from openpilot.selfdrive.navigation.helpers import GPS_DELAY, CarCourse, DrivenDistance
from openpilot.selfdrive.navigation.mapsd import MODEL_MAP_PERIOD, MapsD
from openpilot.selfdrive.navigation.navd import (
  MANEUVER_TRANSITION_THRESHOLD, RECOMPUTE_HOLD, REROUTE_TIME_MIN, ROUTE_RESEND_PERIOD, UPDATE_FREQ, RouteEngine, set_banner,
)
from openpilot.selfdrive.navigation.pmtiles import PMTiles, decode_directory, tile_id
from openpilot.selfdrive.navigation.renderer import (
  MAJOR, MEDIUM, MINOR, SIZE, STREET, TRACK, MapRenderer, display_image, draw_segments, mercator, project, stroke_widths,
)
from openpilot.selfdrive.navigation.route import HEADING_HALF_WINDOW, METERS_PER_DEGREE, RouteTracker
from openpilot.selfdrive.navigation.tiles import RemoteTiles
from openpilot.selfdrive.navigation.vector_tile import decode_lines, decode_roads

METER = 1 / 111319.49079327358  # degrees of latitude


def draw_line(image, points, intensity, width, **kwargs):
  draw_segments(image, points[:-1], points[1:], width / 2, intensity, **kwargs)


def varint(value):
  output = bytearray()
  while value > 127:
    output.append((value & 127) | 128)
    value >>= 7
  output.append(value)
  return bytes(output)


def field(number, value):
  if isinstance(value, bytes):
    return varint(number << 3 | 2) + varint(len(value)) + value
  return varint(number << 3) + varint(value)


def road_tile(crossing=None):
  # One vertical line, from (2048, 0) to (2048, 4096), and one non-road layer. With crossing='bridge' or 'tunnel',
  # a horizontal line from (1024, 2048) to (3072, 2048) at that level.
  geometry = b''.join(varint(v) for v in [9, 4096, 0, 10, 0, 8192])
  feature = field(2, b'\x00\x00') + field(3, 2) + field(4, geometry)
  roads = field(15, 2) + field(1, b'roads') + field(2, feature)
  if crossing is not None:
    geometry = b''.join(varint(v) for v in [9, 2048, 4096, 10, 4096, 0])
    roads += field(2, field(2, b'\x00\x00\x01\x01') + field(3, 2) + field(4, geometry))
  roads += field(3, b'kind') + field(3, f'is_{crossing}'.encode()) + field(4, field(1, b'minor_road')) + field(4, field(7, 1)) + field(5, 4096)
  return field(3, field(1, b'buildings')) + field(3, roads)


def make_archive(payload=None, leaf=False, run=1, max_zoom=0):
  """A PMTiles archive with one zoom-zero tile, in the root directory or in a leaf directory."""
  tile = gzip.compress(road_tile() if payload is None else payload)
  directory = gzip.compress(varint(1) + varint(0) + varint(run) + varint(len(tile)) + varint(1))
  child = directory if leaf else b''
  root = gzip.compress(varint(1) + varint(0) + varint(0) + varint(len(child)) + varint(1)) if leaf else directory
  metadata = gzip.compress(b'{"vector_layers":[{"id":"roads"}]}')
  header = bytearray(127)
  header[:8] = b'PMTiles\x03'
  offsets = [127, 127 + len(root), 127 + len(root) + len(metadata), 127 + len(root) + len(metadata) + len(child)]
  struct.pack_into('<11Q', header, 8, offsets[0], len(root), offsets[1], len(metadata), offsets[2], len(child), offsets[3], len(tile), 1, 1, 1)
  header[96:102] = bytes([1, 2, 2, 1, 0, max_zoom])
  return bytes(header + root + metadata + child + tile)


@contextmanager
def local_archive(data):
  """A PMTiles reader over in-memory bytes, bypassing the tile server."""
  source = MagicMock(size=len(data))
  source.read.side_effect = lambda offset, length: data[offset:offset + length]
  with closing(PMTiles(source)) as archive:
    yield archive


def mapbox_response(steps):
  response = MagicMock(status_code=200)
  response.json.return_value = {'routes': [{'legs': [{'steps': steps}]}]}
  return response


def route_engine(sm, pm, values, clock=time.monotonic):
  params = MagicMock()
  params.get.side_effect = values.get
  params.remove.side_effect = lambda key: values.pop(key, None)
  with patch('openpilot.selfdrive.navigation.navd.Api') as api:
    api.return_value.get_token.return_value = 'test-token'
    return RouteEngine(sm, pm, params=params, clock=clock)


class RangeServer(ThreadingHTTPServer):
  archive: bytes
  etag: str
  ignore_range: bool
  requests: list[dict[str, str]]


class RangeHandler(BaseHTTPRequestHandler):
  def do_GET(self):
    assert isinstance(self.server, RangeServer)
    self.server.requests.append(dict(self.headers))
    if self.headers.get('If-Match', self.server.etag) != self.server.etag:
      self.send_error(412)
      return
    if self.server.ignore_range:
      self.send_response(200)
      self.end_headers()
      return
    m = re.fullmatch(r'bytes=(\d+)-(\d+)', self.headers['Range'])
    assert m is not None
    offset, end = map(int, m.groups())
    data = self.server.archive[offset:end + 1]
    self.send_response(206)
    self.send_header('Content-Range', f'bytes {offset}-{end}/{len(self.server.archive)}')
    self.send_header('Content-Length', str(len(data)))
    self.send_header('ETag', self.server.etag)
    self.end_headers()
    self.wfile.write(data)

  def log_message(self, format: str, *args: object) -> None:  # noqa: A002  # stdlib override
    pass


class TileServerCase(unittest.TestCase):
  """Serves a leaf-directory archive over HTTP range requests, with the comma API and tile cache stubbed."""

  def setUp(self):
    self.directory = tempfile.TemporaryDirectory()
    self.addCleanup(self.directory.cleanup)
    self.cache = Path(self.directory.name) / 'navigation' / 'tiles'
    self.server = RangeServer(('127.0.0.1', 0), RangeHandler)
    self.server.archive = make_archive(leaf=True)
    self.server.etag = '"test-version"'
    self.server.ignore_range = False
    self.server.requests = []
    threading.Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True).start()
    self.addCleanup(self.server.server_close)
    self.addCleanup(self.server.shutdown)
    self.api = MagicMock(dongle_id='test-dongle')
    self.api.get_token.return_value = 'device-token'
    self.url = f'http://127.0.0.1:{self.server.server_port}/planet.pmtiles?sig=secret'
    self.api.get.return_value.json.return_value = {'url': self.url, 'expires': time.time() + 86400}  # noqa: TID251
    for name, value in [('Api', MagicMock(return_value=self.api)), ('Params', MagicMock()), ('PC', True)]:
      self.enterContext(patch(f'openpilot.selfdrive.navigation.tiles.{name}', value))
    self.enterContext(patch('openpilot.selfdrive.navigation.tiles.Paths.comma_home', return_value=self.directory.name))


class TestEndToEnd(TileServerCase):
  def test_navd_to_map_frames(self):
    """navd routes a destination over messaging; mapsd fetches tiles over HTTP and renders map frames."""
    destination = {'latitude': 0.01, 'longitude': 0}
    self.enterContext(patch('requests.get', return_value=mapbox_response([
      {'geometry': {'coordinates': [[0, -0.01], [0, 0.01]]}, 'distance': 2224, 'duration': 100, 'bannerInstructions': []}])))
    with OpenpilotPrefix():
      pm = messaging.PubMaster(['navInstruction', 'navRoute', 'gpsLocationExternal'])
      sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute', 'carState'])
      values = {'NavDestination': dict(destination)}
      navd = route_engine(messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'carState']), pm, values)
      mapsd = MapsD(nav_mode='')
      self.addCleanup(mapsd.close)

      def frame(fix=True, longitude=0.0):
        gps = messaging.new_message('gpsLocationExternal', valid=True)
        gps.gpsLocationExternal.hasFix = fix
        gps.gpsLocationExternal.longitude = longitude
        pm.send('gpsLocationExternal', gps)
        navd.update()
        sm.update(0)
        return mapsd.update(sm)

      image, timestamp = frame()
      # The route is centered over the white road, with the ego arrow three quarters down.
      self.assertEqual((image[128, 128], image[128, 131], image[188, 128], image[195, 128]), (128, 255, 255, 0))
      self.assertEqual(timestamp, sm.logMonoTime['gpsLocationExternal'])
      fetched = len(self.server.requests)
      tracker = mapsd.tracker
      self.assertEqual([(m.index, m.type) for m in sm['navRoute'].maneuvers], [(0, '')])
      navd.send_route()  # the same route again, as a restarted mapsd would get it
      frame()
      self.assertIs(mapsd.tracker, tracker)  # progress along it is kept
      values.pop('NavDestination')
      self.assertFalse(frame()[0].any())  # black without a route
      values['NavDestination'] = dict(destination)
      self.assertEqual(frame()[0][128, 128], 128)
      self.assertEqual(len(self.server.requests), fetched)  # the second route is served from the cache
      image, timestamp = frame(fix=False)
      self.assertFalse(image.any() or timestamp)  # black, not stale, without a fix
      self.assertFalse(frame(longitude=20 * METER)[0].any())  # nor once the car left the route
      self.assertEqual(frame()[0][128, 128], 128)
      self.api.get.assert_called_once()
      self.assertTrue(all('Range' in headers for headers in self.server.requests))
      self.assertTrue(all(headers['If-Match'] == self.server.etag for headers in self.server.requests[1:]))
      self.assertTrue(all(b'secret' not in p.read_bytes() for p in self.cache.iterdir()))
      # The archive is replaced on the server and the cache evicted: the next fetch fails, the map goes black,
      # and after a delay a fresh reader starts over on the new version.
      self.server.etag = '"new-version"'
      for cached in self.cache.iterdir():
        cached.unlink()
      values.pop('NavDestination')
      frame()
      values['NavDestination'] = dict(destination)
      image, timestamp = frame()
      self.assertFalse(image.any() or timestamp)
      fetched = len(self.server.requests)
      self.assertFalse(frame()[1])  # not retried yet
      self.assertEqual(len(self.server.requests), fetched)
      mapsd.retry_at = 0
      self.assertEqual(frame()[0][128, 128], 128)
      self.assertEqual((self.cache / 'version').read_text().split()[0], '"new-version"')


class TestRemoteTiles(TileServerCase):
  def test_shared_cache_and_refresh(self):
    with closing(PMTiles(RemoteTiles())) as archive:
      archive.source.expires = 0  # the signed URL is refreshed before the next fetch
      self.assertEqual(archive.get(0, 0, 0), road_tile())
      self.assertEqual(archive.get(0, 0, 0), road_tile())
      self.assertEqual(self.api.get.call_count, 2)
    count = len(self.server.requests)
    with closing(PMTiles(RemoteTiles())) as archive:
      self.assertEqual(archive.get(0, 0, 0), road_tile())
    # A second reader revalidates only the header; directories and tiles are shared on disk.
    self.assertEqual(len(self.server.requests), count + 1)
    with patch('openpilot.selfdrive.navigation.tiles.CACHE_LIMIT', 1), closing(RemoteTiles()) as source:
      source.read(1, 2)  # an uncached range is downloaded, then the cache is trimmed to the limit
    self.assertEqual([p.name for p in self.cache.iterdir()], ['version'])

  def test_prefetch_merges_nearby_ranges(self):
    with patch('openpilot.selfdrive.navigation.tiles.MERGE_GAP', 16), closing(RemoteTiles()) as source:
      count = len(self.server.requests)
      source.prefetch([(20, 10), (0, 10), (60, 10), (20, 10)])
      self.assertEqual(len(self.server.requests), count + 2)  # 0-29 in one request, 60-69 in another
      self.assertEqual(self.server.requests[-2]['Range'], 'bytes=0-29')
      for offset in (0, 20, 60):
        self.assertEqual(source.read(offset, 10), self.server.archive[offset:offset + 10])
      self.assertEqual(len(self.server.requests), count + 2)

  def test_failures(self):
    with closing(PMTiles(RemoteTiles())) as archive:
      self.server.etag = '"new-version"'
      with self.assertRaisesRegex(OSError, '412'):  # the archive changed under an open reader
        archive.get(0, 0, 0)
    with closing(PMTiles(RemoteTiles())) as archive:  # a new reader starts over on the new version
      self.assertEqual(archive.get(0, 0, 0), road_tile())
    self.server.ignore_range = True
    with self.assertRaisesRegex(OSError, '200'):
      RemoteTiles()
    self.api.get.return_value.raise_for_status.side_effect = requests.HTTPError(self.url)
    with self.assertRaisesRegex(OSError, '^Unable to fetch map tiles$'):  # the signed URL stays out of the error
      RemoteTiles()


class TestRouteEngine(unittest.TestCase):
  def setUp(self):
    self.pm = MagicMock()
    self.now = 100.0
    self.values = {'NavDestination': {'latitude': 0, 'longitude': 0.002}, 'LanguageSetting': 'main_en'}
    self.sm = MagicMock()
    self.sm.valid = dict.fromkeys(('gpsLocation', 'gpsLocationExternal'), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, time.monotonic_ns())
    self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic())
    self.sm.__getitem__.return_value = SimpleNamespace(hasFix=True, latitude=0, longitude=0, bearingDeg=90, speed=0.0, vEgo=0.0)
    self.engine = route_engine(self.sm, self.pm, self.values, clock=lambda: self.now)
    self.engine.last_position, self.engine.last_bearing = (0, 0), 90
    distance = 111.195  # Mapbox's length of 0.001 degrees at the equator
    self.response = mapbox_response([
      {'geometry': {'coordinates': [[0, 0], [0.0005, 0], [0.001, 0]]}, 'distance': distance, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0.001, 0], [0.002, 0]]}, 'distance': distance, 'duration': 10, 'bannerInstructions': []},
    ])

  def last_message(self, service):
    return next(call.args[1] for call in reversed(self.pm.send.call_args_list) if call.args[0] == service)

  def load_route(self):
    with patch('requests.get', return_value=self.response) as get:
      self.engine.calculate_route((0.002, 0))
    self.engine.send_route()
    return get

  def test_request_and_instruction(self):
    get = self.load_route()
    self.assertEqual(get.call_args.args[0], 'https://api.commadotai.com/v1/nav/directions/v5/mapbox/driving-traffic/0,0;0.002,0')
    options = get.call_args.kwargs['params']
    self.assertEqual((options['access_token'], options['bearings'], options['language']), ('test-token', '90,90;', 'en'))
    self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 5)
    self.engine.send_instruction()
    message = self.last_message('navInstruction')
    self.assertTrue(message.valid)
    instruction = message.navInstruction.to_dict()
    self.assertEqual((instruction['maneuverPrimaryText'], instruction['maneuverModifier'], instruction['timeRemaining']), ('Turn right', 'right', 20))
    self.engine.last_position = (0.0007, 0)  # on the step's second segment
    self.engine.send_instruction()
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.timeRemaining, 13, delta=0.05)
    self.engine.last_position = (0.001, 0)  # at the maneuver
    self.engine.send_instruction()
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.maneuverDistance, 0, delta=0.01)

  def test_banner_selection(self):
    banners = [{'distanceAlongGeometry': 100, 'primary': {'text': 'Turn right', 'type': 'turn', 'modifier': 'right'}},
               {'distanceAlongGeometry': 50, 'primary': {'text': 'Turn right'}, 'secondary': {'text': 'onto Main St'}}]
    # The last banner still ahead of the ego, else the first: 120 m, 70 m and 30 m from the maneuver.
    for distance, expected in [(120, ('Turn right', '', False)), (70, ('Turn right', '', True)), (30, ('Turn right', 'onto Main St', True))]:
      instruction = messaging.new_message('navInstruction').navInstruction
      set_banner(instruction, banners, distance)
      self.assertEqual((instruction.maneuverPrimaryText, instruction.maneuverSecondaryText, instruction.showFull), expected)

  def test_route_sent_on_change_and_periodically(self):
    sent = lambda: sum(call.args[0] == 'navRoute' for call in self.pm.send.call_args_list)  # noqa: E731
    with patch('requests.get', return_value=self.response):
      self.engine.update()  # the route to a new destination is sent once
      self.now += 1.0
      self.engine.update()
    self.assertEqual(sent(), 1)
    self.now += ROUTE_RESEND_PERIOD  # and again periodically in seconds, regardless of update frequency
    self.engine.update()
    self.assertEqual(sent(), 2)

  def test_maneuvers_and_rerouting(self):
    self.assertGreaterEqual(UPDATE_FREQ, 5.0)
    self.assertEqual(MANEUVER_TRANSITION_THRESHOLD, 15.0)
    self.load_route()
    self.engine.last_position = (0, 0.001)  # 111 m off route: reroute after REROUTE_TIME_MIN seconds off route
    for _ in range(int(REROUTE_TIME_MIN * UPDATE_FREQ)):
      self.assertFalse(self.engine.should_recompute())
      self.now += 1.0 / UPDATE_FREQ
    self.assertTrue(self.engine.should_recompute())
    with patch('requests.get') as get:
      self.engine.recompute_route(gps_ok=False)  # but not while the GPS drifts in a tunnel
      get.assert_not_called()
    with patch('requests.get', return_value=self.response) as get:
      self.engine.recompute_route(gps_ok=True)
      self.engine.off_route_since = self.now - REROUTE_TIME_MIN  # still off route, but held back for RECOMPUTE_HOLD seconds
      self.now += 0.5
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.now += RECOMPUTE_HOLD
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)
    self.engine.last_position = (0.0012, 0)  # 22 m past the first maneuver (> 15 m hold): switches before publishing
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 1)
    self.engine.last_position = (0.00215, 0)  # 17 m past the destination: arrived, but the route is kept nearby
    self.engine.send_instruction()
    self.assertIsNotNone(self.engine.route)
    self.engine.last_position = (0.0024, 0)  # driving away from the destination
    self.engine.send_instruction()
    self.assertIsNone(self.engine.route)
    self.assertNotIn('NavDestination', self.values)

  def test_turns_close_turns_uturn_and_missed_turn(self):
    m = METER
    # Route: 200 m north -> 90 deg right (200 m east) -> 90 deg left (100 m north) -> two close turns (20 m east, 100 m north) -> U-turn (10 m east, 150 m south)
    steps = [
      {'geometry': {'coordinates': [[0, 0], [0, 200 * m]]}, 'distance': 200, 'duration': 20,
       'bannerInstructions': [{'distanceAlongGeometry': 200, 'primary': {'text': 'Right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[0, 200 * m], [200 * m, 200 * m]]}, 'distance': 200, 'duration': 20,
       'bannerInstructions': [{'distanceAlongGeometry': 200, 'primary': {'text': 'Left', 'type': 'turn', 'modifier': 'left'}}]},
      {'geometry': {'coordinates': [[200 * m, 200 * m], [200 * m, 300 * m]]}, 'distance': 100, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Right', 'type': 'turn', 'modifier': 'right'}}]},
      {'geometry': {'coordinates': [[200 * m, 300 * m], [220 * m, 300 * m]]}, 'distance': 20, 'duration': 2,
       'bannerInstructions': [{'distanceAlongGeometry': 20, 'primary': {'text': 'Left', 'type': 'turn', 'modifier': 'left'}}]},
      {'geometry': {'coordinates': [[220 * m, 300 * m], [220 * m, 400 * m]]}, 'distance': 100, 'duration': 10,
       'bannerInstructions': [{'distanceAlongGeometry': 100, 'primary': {'text': 'Uturn', 'type': 'turn', 'modifier': 'uturn'}}]},
      {'geometry': {'coordinates': [[220 * m, 400 * m], [230 * m, 400 * m], [230 * m, 250 * m]]}, 'distance': 160, 'duration': 16,
       'bannerInstructions': [{'distanceAlongGeometry': 160, 'primary': {'text': 'Arrive', 'type': 'arrive', 'modifier': ''}}]},
      {'geometry': {'coordinates': [[230 * m, 250 * m], [230 * m, 250 * m]]}, 'distance': 0, 'duration': 0, 'bannerInstructions': []},
    ]
    self.engine.set_route(steps)
    self.engine.nav_destination = (230 * m, 250 * m)
    # 1. Normal 90 deg right turn after a 200 m straight block: must NOT reroute, must transition right after 15 m.
    for d in (100, 195, 200):
      self.engine.last_position = (0, d * m)
      self.assertFalse(self.engine.should_recompute())
      self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 0)
    for x in (5, 10, 14):
      self.engine.last_position = (x * m, 200 * m)
      self.assertFalse(self.engine.should_recompute())
      self.engine.send_instruction()
      self.assertEqual(self.engine.step_idx, 0)
    self.engine.last_position = (16 * m, 200 * m)
    self.assertFalse(self.engine.should_recompute())
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 1)  # switched BEFORE publishing
    self.assertEqual(self.last_message('navInstruction').navInstruction.maneuverModifier, 'left')
    for x in (30, 50, 100, 200):
      self.now += 1.0
      self.engine.last_position = (x * m, 200 * m)
      self.assertFalse(self.engine.should_recompute())
      self.engine.send_instruction()
    # 2. Normal 90 deg left turn + two turns 20 m apart:
    self.engine.last_position = (200 * m, 216 * m)
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 2)
    self.engine.last_position = (200 * m, 300 * m)
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 2)
    self.engine.last_position = (216 * m, 300 * m)  # 16 m past step 2 -> step 3 (4 m before step 3's left turn!)
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 3)
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.maneuverDistance, 4.0, delta=0.5)
    self.engine.last_position = (220 * m, 316 * m)  # 16 m past step 3 -> step 4 (U-turn)
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 4)
    # 3. 180 deg U-turn: advances cleanly past turn without reroute
    for pt in [(220 * m, 380 * m), (220 * m, 400 * m), (230 * m, 400 * m), (230 * m, 390 * m)]:
      self.now += 1.0
      self.engine.last_position = pt
      self.assertFalse(self.engine.should_recompute())
      self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 5)
    self.assertEqual(self.last_message('navInstruction').navInstruction.maneuverType, 'arrive')

    # 4. Genuinely missed 90 deg turn: driving straight north at 10 m/s past the 200 m corner MUST trigger reroute
    # (1.5 s to exceed OFF_ROUTE_DISTANCE=15 m, then REROUTE_TIME_MIN=1.0 s continuously off-route -> fires at step_k=26).
    self.engine.set_route(steps)
    self.engine.off_route_since = None
    self.engine.last_position = (0, 200 * m)
    self.engine.send_instruction()
    reroute_at_m = None
    for step_k in range(1, 70):  # 7 s at 10 Hz, driving 10 m/s straight past the turn
      self.now += 0.1
      self.engine.last_position = (0, (200 + step_k) * m)
      if self.engine.should_recompute():
        reroute_at_m = step_k
        break
    self.assertIsNotNone(reroute_at_m)
    self.assertGreaterEqual(reroute_at_m, 25)
    self.assertLessEqual(reroute_at_m, 27)

  def test_reroutes_when_driving_the_wrong_way(self):
    self.load_route()
    self.engine.last_position, self.engine.last_bearing, self.engine.last_speed = (0.0005, 0), 270, 8.0  # on the route's road
    self.assertFalse(self.engine.should_recompute())
    self.now += REROUTE_TIME_MIN
    self.assertTrue(self.engine.should_recompute())

  def test_instruction_at_the_car(self):
    self.load_route()
    self.engine.last_position = (0.0005, 0)
    self.engine.driven_since_fix = 5.0
    self.engine.send_instruction()
    self.assertAlmostEqual(self.last_message('navInstruction').navInstruction.maneuverDistance, 0.0005 * METERS_PER_DEGREE - 5, delta=0.01)

  def test_failed_request_clears_route(self):
    self.load_route()
    self.response.raise_for_status.side_effect = requests.HTTPError('test failure')
    self.load_route()
    self.assertIsNone(self.engine.route)
    self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 0)
    self.engine.send_instruction()
    self.assertFalse(self.last_message('navInstruction').valid)

  def test_gps_source(self):
    fixes = {'gpsLocation': SimpleNamespace(hasFix=True, latitude=1, longitude=1, bearingDeg=180, speed=0.0),
             'gpsLocationExternal': SimpleNamespace(hasFix=True, latitude=2, longitude=2, bearingDeg=0, speed=0.0), 'carState': SimpleNamespace(vEgo=0.0)}
    self.sm.__getitem__.side_effect = fixes.get
    self.sm.logMonoTime = {'gpsLocation': 2, 'gpsLocationExternal': 1}  # replayed logs are judged by receipt time
    with patch('requests.get', return_value=self.response):
      self.engine.update()
      self.assertEqual((self.engine.last_position, self.engine.last_bearing), ((1, 1), 180))  # the newest fix wins
      self.sm.valid['gpsLocation'] = False
      self.engine.update()
      self.assertEqual(self.engine.last_position, (2, 2))  # unless it is invalid
      fixes['gpsLocationExternal'] = SimpleNamespace(hasFix=True, latitude=3, longitude=3, bearingDeg=0, speed=0.0)
      self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic() - 3)  # or stale
      self.engine.update()
      self.assertEqual(self.engine.last_position, (2, 2))


class TestTiles(unittest.TestCase):
  def test_pmtiles_format(self):
    self.assertEqual([tile_id(1, x, y) for x, y in [(0, 0), (0, 1), (1, 1), (1, 0)]], [1, 2, 3, 4])
    self.assertEqual(sorted(tile_id(3, x, y) for x in range(8) for y in range(8)), list(range(21, 85)))
    # IDs 5, 10; runs 3, 1; lengths 4, 6; the second offset follows the first blob.
    data = bytes([2, 5, 5, 3, 1, 4, 6, 1, 0])
    self.assertEqual(decode_directory(data), ([5, 10], [(3, 4, 0), (1, 6, 4)]))
    for invalid in (b'\x80', b'\x01\x00\x01\x01\x00', data + b'\x00'):
      with self.assertRaises(ValueError):
        decode_directory(invalid)
    with local_archive(make_archive(run=3, max_zoom=1)) as archive:  # the zoom-zero tile is also addressed by IDs 1 and 2
      self.assertEqual(archive.get(1, 0, 1), road_tile())
      self.assertIsNone(archive.get(1, 1, 1))
    with self.assertRaises(ValueError), local_archive(make_archive()[:-1]):
      pass

  def test_vector_tiles(self):
    roads = decode_roads(road_tile())
    self.assertEqual((len(roads), roads[0].kind), (1, 'minor_road'))
    np.testing.assert_array_equal(roads[0].points, [[0.5, 0], [0.5, 1]])
    lines = decode_lines([9, 20, 20, 10, 10, 0, 9, 9, 9, 10, 0, 10])
    np.testing.assert_array_equal(lines[0], [[10, 10], [15, 10]])
    np.testing.assert_array_equal(lines[1], [[10, 5], [10, 10]])
    for data in (b'\x1a\xff', b'\x00', b'\x1a\x02\x0a\x04'):
      with self.assertRaises(ValueError):
        decode_roads(data)
    for commands in ([10, 1, 1], [9, 0], [9, 0, 0, 15]):
      with self.assertRaises(ValueError):
        decode_lines(commands)


class TestRendering(unittest.TestCase):
  def test_projection(self):
    # At the equator, 64m ahead is the image center and the car is 64px below it, at 1m per pixel.
    points = mercator(np.array([[0, 0], [0, 64 * METER], [64 * METER, 0]]))
    np.testing.assert_allclose(project(points, 0, 0, 0), [[128, 192], [128, 128], [192, 192]], atol=1e-5)
    np.testing.assert_allclose(project(points, 0, 0, 90), [[128, 192], [64, 192], [128, 128]], atol=1e-5)
    pixels = project(mercator(np.array([[-179.999, 0]])), 179.999, 0, 90)  # across the antimeridian
    self.assertAlmostEqual(pixels[0, 1], 192 - 222.6389816, places=5)

  def test_strokes(self):
    image = np.zeros((SIZE, SIZE), dtype=np.uint8)
    draw_line(image, np.array([[-1000, 128], [1000, 128]]), 255, 8)
    self.assertTrue(np.all(image[128] == 255))
    draw_line(image, np.array([[128, 0], [128, 256]]), 128, 5, overlay=True)  # the grey route replaces the white road
    self.assertEqual((image[128, 128], image[128, 131]), (128, 255))
    before = image.copy()
    draw_line(image, np.array([[-1000, -1000], [-500, -500]]), 255, 5)
    np.testing.assert_array_equal(image, before)
    draw_line(image, np.array([[40, 40], [40, 40]]), 255, 5)  # a zero-length segment is still a dot
    self.assertEqual(image[40, 40], 255)

  def test_crossings(self):
    route = np.array([[0.01, 0], [0.01, 0.01]])  # off to the side, out of the way of the probes
    images = {}
    for crossing in ('bridge', 'tunnel'):
      with local_archive(make_archive(road_tile(crossing))) as archive:
        images[crossing] = MapRenderer(archive).render(0, -40 * METER, 0, route)[0]  # the crossing 40m ahead
    # The horizontal road crosses the vertical one 40px above the ego, at row 152. A bridge severs the road beneath
    # just outside its own stroke; a tunnel passes underneath untouched. The cut has butt caps, so the
    # bridge's own end is not wrapped in black.
    self.assertEqual((images['bridge'][146, 128], images['bridge'][152, 128], images['bridge'][152, 200], images['bridge'][140, 128]), (0, 255, 255, 255))
    self.assertEqual((images['tunnel'][146, 128], images['tunnel'][152, 200]), (255, 255))
    # The ground road cuts over the tunnel beneath it, and the tunnel is drawn without its casing.
    self.assertEqual((images['tunnel'][152, 133], images['tunnel'][147, 200]), (0, 0))

  def test_road_widths(self):
    # Pinned at the style zoom of 1 m per pixel: 16.26 at the equator and 15.26 at 60 degrees. Tunnels have no casing.
    styles, levels = np.array([MAJOR, MEDIUM, STREET, MINOR, TRACK, STREET]), np.array([0, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(stroke_widths(16.256, styles, levels), [19.02, 15.48, 9.86, 6.70, 7.02, 7.89], atol=0.01)
    np.testing.assert_allclose(stroke_widths(15.256, styles, levels), [13.52, 10.78, 6.39, 4.16, 4.58, 4.62], atol=0.01)

  def test_route_tiles(self):
    route = np.array([[0, -0.01], [0, 0.01]])  # 2.2 km north along the prime meridian
    with local_archive(make_archive(max_zoom=15)) as archive:
      renderer = MapRenderer(archive)
      tiles = renderer.route_tiles(route)
      # Both columns beside the meridian, and the rows within the view radius of the route's ends.
      self.assertEqual({x for x, _ in tiles}, {16383, 16384})
      self.assertEqual({y for _, y in tiles}, set(range(16382, 16386)))

  def test_validity_and_display(self):
    route = np.array([[0, -0.01], [0, 0.01]])
    with local_archive(make_archive()) as archive:
      renderer = MapRenderer(archive)
      self.assertTrue(renderer.render(0, 0, 0, route)[1])
      self.assertFalse(renderer.render(0.01, 0, 0, route)[1])  # no road near the ego
      with patch.object(archive, 'get', return_value=None):  # a missing tile
        image, valid = MapRenderer(archive).render(0, 0, 0, route)
        self.assertFalse(valid)
        self.assertEqual(image[128, 128], 128)  # the route is still drawn
    with local_archive(make_archive(field(3, field(1, b'buildings')))) as archive:  # tiles without roads
      self.assertFalse(MapRenderer(archive).render(0, 0, 0, route)[1])


class TestRouteTracking(unittest.TestCase):
  def test_snap_heading_and_window(self):
    m = METER
    tracker = RouteTracker(np.array([[0, 0], [0, 200 * m], [200 * m, 200 * m]]))  # north 200m, then east 200m
    longitude, latitude, bearing = tracker.snap(3 * m, 100 * m)  # 3m right of the first leg
    self.assertAlmostEqual(tracker.progress, 100, delta=0.5)
    self.assertAlmostEqual(longitude, 0)  # lateral error removed
    self.assertAlmostEqual(latitude, 100 * m)
    self.assertAlmostEqual(bearing, 0, places=3)
    self.assertAlmostEqual(tracker.snap(0, 200 * m)[2], 45, places=2)  # at the corner the +-50m chord is mid-turn
    self.assertAlmostEqual(tracker.snap(0, 150 * m)[2], 45, places=2)  # progress never decreases
    tracker.snap(100 * m, 200 * m)  # progress 300: the window ahead no longer includes the first leg
    self.assertAlmostEqual(tracker.snap(150 * m, 200 * m)[0], 150 * m)  # so the window's offset is applied
    self.assertAlmostEqual(tracker.snap(200 * m, 200 * m)[2], 90, places=2)  # the chord clips at the route's end
    # Out and back along the same road: a fix near the far leg stays on the outbound leg within the window,
    # while a fresh tracker searches anywhere and lands on the return leg.
    route = np.array([[0, 0], [0, 1000 * m], [10 * m, 1000 * m], [10 * m, 0]])
    tracker = RouteTracker(route)
    tracker.snap(1 * m, 100 * m)
    self.assertAlmostEqual(tracker.snap(9 * m, 150 * m)[2], 0, places=3)
    self.assertAlmostEqual(tracker.progress, 150, delta=0.5)
    self.assertAlmostEqual(RouteTracker(route).snap(9 * m, 150 * m)[2], 180, places=3)


  def test_leaving_the_route(self):
    m = METER
    route = np.array([[0, 0], [0, 200 * m], [200 * m, 200 * m]])  # north 200m, then right

    def left(points, bearing, speed=8.0):
      tracker = RouteTracker(route)
      return [tracker.locate(x * m, y * m, b, speed)[1]
              for (x, y), b in zip(points, np.broadcast_to(bearing, len(points)), strict=True)]

    self.assertFalse(any(left([(8, y) for y in range(0, 190, 10)], 0)))  # another lane
    angle = np.radians(np.arange(0, 91, 10))  # a wide turn and a tight one
    for radius in (6, 15, 25):
      turn = [(radius - radius * np.cos(a), 200 - radius + radius * np.sin(a)) for a in angle]
      self.assertFalse(any(left(turn, np.degrees(angle))))
    missed = left([(0, y) for y in range(190, 230, 2)], 0)  # straight on at the corner
    self.assertEqual(missed.index(True), 13)  # 16 m past it
    self.assertTrue(all(missed[13:]))
    self.assertTrue(left([(0, 100)], 180)[0])  # on the road, the wrong way
    self.assertFalse(left([(0, 100)], 180, speed=1.0)[0])  # a slow course is noise

  def test_wide_turn(self):
    m = METER
    route = np.array([[0, 0], [0, 100 * m], [100 * m, 100 * m]])
    angle = np.radians(np.arange(0, 91, 2))
    radius = 30.0
    points = [(0, y) for y in range(70)] + [(radius - radius * np.cos(a), 70 + radius * np.sin(a)) for a in angle] + [(x, 100) for x in range(31, 90)]
    bearings = [0] * 70 + list(np.degrees(angle)) + [90] * 59
    driven = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(points), axis=0).T))]

    def progress(limit):
      tracker = RouteTracker(route)
      return np.array([tracker.locate(x * m, y * m, b, 5.0, d if limit else None)[0] for (x, y), b, d in zip(points, bearings, driven, strict=True)])

    self.assertGreater(np.diff(progress(False)).max(), 15)  # the nearest spot jumps across the corner
    limited = progress(True)
    self.assertLess(np.diff(limited).max(), 2)
    past = np.argmax(limited > 100 + MANEUVER_TRANSITION_THRESHOLD)
    self.assertGreater(bearings[past], 70)  # the turn is nearly done when its instruction goes
    self.assertAlmostEqual(limited[-1], progress(False)[-1])  # and progress has caught up
    tracker = RouteTracker(route)
    tracker.locate(0, 80 * m, 0, 5.0, 80.0)
    for _ in range(3):  # mapsd runs faster than the GPS: the same fix again does not move it on
      self.assertAlmostEqual(tracker.locate(30 * m, 100 * m, 90, 5.0, 82.0)[0], 83, delta=0.2)

  def test_uturn_on_the_same_road(self):
    m = METER
    tracker = RouteTracker(np.array([[0, 0], [0, 100 * m], [0, 0]]))
    angle = np.radians(np.arange(0, 181, 10))
    points = [(4, y) for y in range(0, 90, 5)] + [(4 * np.cos(a), 90 + 4 * np.sin(a)) for a in angle] + [(-4, y) for y in range(90, 0, -5)]
    bearings = [0] * 18 + [-np.degrees(a) % 360 for a in angle] + [180] * 18
    located = [tracker.locate(x * m, y * m, b, 5.0) for (x, y), b in zip(points, bearings, strict=True)]
    self.assertFalse(any(off for _, off in located))
    self.assertAlmostEqual(located[-1][0], 195, delta=0.5)

  def test_driven_since_fix(self):
    with patch('time.monotonic') as clock:
      clock.return_value = 0.0
      driven = DrivenDistance()
      for clock.return_value in np.arange(0, 2.0, 0.05):
        driven.update(10.0)
      now = clock.return_value
      self.assertAlmostEqual(driven.since_fix(now), 10 * GPS_DELAY, places=5)
      self.assertAlmostEqual(driven.since_fix(now - 0.1), 10 * (GPS_DELAY + 0.1), places=5)
      for clock.return_value in np.arange(now, now + 1.0, 0.05):
        driven.update(0.0)
      self.assertAlmostEqual(driven.since_fix(clock.return_value), 0.0)


class TestModelMap(unittest.TestCase):
  """The map around the car: a route 300 m north, then right, on a road north."""
  ROUTE = [[0, 0], [0, 300 * METER], [300 * METER, 300 * METER]]
  MANEUVERS = [('depart', ''), ('turn', 'right'), ('arrive', '')]

  def setUp(self):
    self.clock = self.enterContext(patch('time.monotonic', return_value=100.0))
    geometry = b''.join(varint(v) for v in [9, 4096, 0, 10, 0, 8192])
    feature = field(2, b'\x00\x00\x01\x01') + field(3, 2) + field(4, geometry)
    roads = field(15, 2) + field(1, b'roads') + field(2, feature) + field(3, b'kind') + field(3, b'kind_detail')
    roads += field(4, field(1, b'minor_road')) + field(4, field(1, b'residential')) + field(5, 4096)
    archive = self.enterContext(local_archive(make_archive(field(3, roads))))
    self.mapsd = MapsD(heading_half_window=20.0, nav_mode=model_map.NAV_MODE)
    self.mapsd.renderer = MapRenderer(archive)
    self.mapsd.prefetched = True
    route = messaging.new_message('navRoute').navRoute
    route.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in self.ROUTE]
    route.maneuvers = [{'index': i, 'type': t, 'modifier': m} for i, (t, m) in enumerate(self.MANEUVERS)]
    self.gps = SimpleNamespace(hasFix=True, longitude=0.0, latitude=0.0, bearingDeg=0.0, speed=10.0)
    self.car = SimpleNamespace(vEgo=10.0, gearShifter='drive')
    self.yaw = SimpleNamespace(z=0.0, valid=True)
    self.messages = {'navRoute': route, 'gpsLocation': SimpleNamespace(hasFix=False), 'gpsLocationExternal': self.gps, 'carState': self.car,
                     'deviceMotion': SimpleNamespace(angularVelocityDevice=self.yaw)}
    self.first = True

  def step(self, x=0.0, y=0.0, bearing=0.0, speed=10.0):
    """One GPS fix at a position in meters, and the frame after it."""
    self.gps.longitude, self.gps.latitude, self.gps.bearingDeg, self.gps.speed, self.car.vEgo = x * METER, y * METER, bearing, speed, speed
    frames = []
    for i in range(MODEL_MAP_PERIOD):
      self.clock.return_value += 0.05
      if i == 0:
        fix_time = self.clock.return_value
      sm = MagicMock(updated={'navRoute': self.first}, valid=dict.fromkeys(self.messages, True), services=[],
                     recv_time=dict.fromkeys(self.messages, fix_time), logMonoTime=dict.fromkeys(self.messages, 7))
      sm.__getitem__.side_effect = self.messages.__getitem__
      self.first = False
      frames.append(self.mapsd.update(sm))
    self.assertEqual(sum(f is not None for f in frames), 1)
    frame, timestamp = next(f for f in frames if f is not None)
    self.assertEqual(frame.shape, (model_map.FRAME_SIZE,))
    self.assertEqual(bool(timestamp), frame.any())
    return (*model_map.unpack(frame.tobytes()), timestamp)

  def test_frame(self):
    for y in range(0, 100, 2):
      picture, numbers, timestamp = self.step(y=y)
    self.assertTrue(timestamp)
    roads, route, mark = picture
    self.assertEqual((roads[192, 128], roads[250, 128], roads[192, 140]), (135, 135, 0))  # a residential road through the car
    self.assertEqual((route[180, 128], route[215, 128]), (255, 0))  # the route is only ahead of the car
    row = 192 - 200 / model_map.METERS_PER_PIXEL  # the turn, 200 m ahead
    self.assertEqual((route[round(row), 160], route[round(row), 100]), (255, 0))
    self.assertEqual((mark[round(row) + 10, 128], mark[round(row), 140], mark[180, 128]), (255, 255, 0))
    turn, arrive = numbers[:model_map.CHANGE_LEN], numbers[model_map.CHANGE_LEN:2 * model_map.CHANGE_LEN]
    self.assertEqual((turn[model_map.GROUPS.index('turn')], arrive[model_map.GROUPS.index('arrive')]), (1, 1))
    np.testing.assert_allclose(turn[9:12], [1, 1, 1], atol=0.05)  # right, 90 degrees
    self.assertAlmostEqual(turn[12] * 1000, 300 - 98 - 10 * (GPS_DELAY + 0.15 + 0.1), delta=2)  # where the car is, not the fix
    np.testing.assert_array_equal(arrive[9:12], [0, 0, 1])
    self.assertFalse(numbers[2 * model_map.CHANGE_LEN:].any())
    image = display_image(model_map.pack(picture, numbers).tobytes()).reshape(SIZE, SIZE)
    self.assertEqual((image[170, 128], image[188, 128], image[250, 128]), (128, 255, 135))  # the route, the car, the road

  def test_no_map(self):
    self.assertFalse(self.step(speed=1.0)[2])  # the car did not drive yet: its course is not known
    self.assertTrue(self.step(speed=10.0)[2])
    self.assertTrue(self.step(speed=0.0, bearing=170.0)[2])  # a standing car keeps its course
    self.assertFalse(self.step(x=30.0, y=20.0)[2])  # off the route
    self.assertTrue(self.step(y=20.0)[2])
    self.gps.hasFix = False
    self.assertFalse(self.step(y=20.0)[2])

  def test_heading_up(self):
    self.step(y=50.0)
    self.car.gearShifter = 'reverse'
    self.yaw.z = np.radians(30) / (0.05 * MODEL_MAP_PERIOD)
    roads = self.step(y=50.0, bearing=180.0, speed=1.0)[0][0]  # turned 30 degrees to the right, the road north is to the left now
    up = 60
    self.assertEqual((roads[192 - round(up * np.cos(np.radians(30))), 128 - round(up * np.sin(np.radians(30)))], roads[192 - up, 128]), (135, 0))

  def test_course(self):
    course = CarCourse()
    for _ in range(40):
      self.clock.return_value += 0.05
      course.update(20.0, 5.0)
    self.assertIsNone(course.degrees)
    course.fix(350.0, 1.0, self.clock.return_value)
    self.assertIsNone(course.degrees)
    course.fix(350.0, 5.0, self.clock.return_value + 0.001)
    assert course.degrees is not None
    np.testing.assert_allclose(course.degrees, (350 + 20 * GPS_DELAY) % 360, atol=0.1)  # turned since the moment the fix measures
    for _ in range(20):
      self.clock.return_value += 0.05
      course.update(20.0, 0.0)  # standing
    np.testing.assert_allclose(course.degrees, (350 + 20 * GPS_DELAY) % 360, atol=0.1)

  def test_place_in_a_wide_turn(self):
    tracker = RouteTracker(np.array(self.ROUTE))
    place = model_map.RoutePlace(tracker)
    angle = np.radians(np.arange(0, 91, 2))
    points = [(0, y) for y in range(270)] + [(30 - 30 * np.cos(a), 270 + 30 * np.sin(a)) for a in angle] + [(x, 300) for x in range(31, 90)]
    courses = [0] * 270 + list(np.degrees(angle)) + [90] * 59
    driven = np.r_[0, np.cumsum(np.hypot(*np.diff(np.array(points), axis=0).T))]
    places = np.array([place.update(x * METER, y * METER, c, d) for (x, y), c, d in zip(points, courses, driven, strict=True)])
    self.assertTrue((np.diff(places) >= 0).all())
    self.assertGreaterEqual(courses[int(np.argmax(places > 311))], 30)  # the road after the turn counts once the car points near it
    self.assertAlmostEqual(places[-1], 389, delta=1)

  def test_road_changes(self):
    steps = [('depart', ''), ('fork', 'slight left'), ('off ramp', 'slight right'), ('merge', 'slight left'), ('turn', 'uturn'),
             ('continue', 'straight'), ('arrive', 'left')]
    maneuvers = [SimpleNamespace(index=i, type=t, modifier=m) for i, (t, m) in enumerate(steps)]
    changes = model_map.road_changes(maneuvers, np.arange(0, 700, 100.0))
    self.assertEqual(changes, [(100, 'keep', -1), (200, 'exit', 1), (300, 'merge', -1), (400, 'uturn', -1), (600, 'arrive', 0)])


class TestMetadataAndNavGating(unittest.TestCase):
  def test_nav_mode_from_model_metadata(self):
    with tempfile.TemporaryDirectory() as td:
      new, old = Path(td) / 'new.onnx', Path(td) / 'old.onnx'
      new.write_bytes(field(7, b'\x00' * 64) + field(14, field(1, b'nav_mode') + field(2, model_map.NAV_MODE.encode())))
      old.write_bytes(field(7, b'\x00' * 64) + field(14, field(1, b'nav_heading_half_window') + field(2, b'20.0')))
      self.assertEqual((model_nav_mode(new), model_nav_mode(old)), (model_map.NAV_MODE, ''))
      self.assertEqual((MapsD(model_path=new).frame_size, MapsD(model_path=old).frame_size), (model_map.FRAME_SIZE, SIZE * SIZE))

  def test_wide_camera_framing_from_model_metadata(self):
    stock = get_warp_matrix(np.zeros(3), np.eye(3), True)
    self.assertIsNone(wide_calib_from_model({}))
    self.assertIsNone(wide_calib_from_model({'sbigmodel_fl': '260'}))  # an older export gave the focal length alone
    same = wide_calib_from_model({'sbigmodel_fl': '455.0', 'sbigmodel_cy': '151.8'})
    wide = wide_calib_from_model({'sbigmodel_fl': '260.0', 'sbigmodel_cy': '151.8'})
    np.testing.assert_allclose(get_warp_matrix(np.zeros(3), np.eye(3), True, same), stock, atol=1e-9)
    np.testing.assert_allclose(get_warp_matrix(np.zeros(3), np.eye(3), True, wide)[:2, :2], stock[:2, :2] * 455 / 260, atol=1e-9)

  def test_heading_window_from_model_metadata_pkl_and_onnx(self):
    with tempfile.TemporaryDirectory() as td:
      td_p = Path(td)
      # Compiled tinygrad safetensors artifact: <Q header_len + JSON {"__metadata__": {"metadata": ...}}
      st_p = td_p / 'model.safetensors'
      st_hdr = json.dumps({
        '__metadata__': {
          'metadata': json.dumps({'metadata': {'nav_heading_half_window': '20.0', 'nav_distance_mode': 'log1p'}}),
        },
      }).encode('utf-8')
      st_p.write_bytes(struct.pack('<Q', len(st_hdr)) + st_hdr + b'\x00' * 64)
      self.assertEqual(read_model_metadata(st_p)['nav_heading_half_window'], '20.0')
      self.assertEqual(model_nav_heading_half_window(st_p), 20.0)
      self.assertEqual(MapsD(model_path=st_p).heading_half_window, 20.0)

      # Out-of-band tinygrad pkl format: <q opcodes_len + pickle bytes + trailing weights
      pkl_p = td_p / 'model.pkl'
      opcodes = pickle.dumps({'metadata': {'metadata': {'nav_heading_half_window': '20.0', 'nav_distance_mode': 'log1p'}}})
      pkl_p.write_bytes(struct.pack('<q', len(opcodes)) + opcodes + b'\x00' * 64)
      self.assertEqual(read_model_metadata(pkl_p)['nav_heading_half_window'], '20.0')
      self.assertEqual(model_nav_heading_half_window(pkl_p), 20.0)
      self.assertEqual(MapsD(model_path=pkl_p).heading_half_window, 20.0)

      # Raw ONNX ModelProto field 14 (metadata_props) with a dummy field 7 graph blob skipped in O(1)
      onnx_p = td_p / 'model.onnx'
      entry = field(1, b'nav_heading_half_window') + field(2, b'35.0')
      onnx_p.write_bytes(field(7, b'\x00' * 1024) + field(14, entry))
      self.assertEqual(read_model_metadata(onnx_p)['nav_heading_half_window'], '35.0')
      self.assertEqual(MapsD(model_path=onnx_p).heading_half_window, 35.0)

      # Absent key falls back cleanly to default HEADING_HALF_WINDOW (50 m)
      no_key = td_p / 'no_key.pkl'
      opcodes2 = pickle.dumps({'metadata': {'metadata': {'nav_distance_mode': 'linear'}}})
      no_key.write_bytes(struct.pack('<q', len(opcodes2)) + opcodes2)
      self.assertEqual(MapsD(model_path=no_key).heading_half_window, HEADING_HALF_WINDOW)

  def test_gate_nav_inputs_drops_both_when_either_stale(self):
    live_map = np.full((1, 1, 4, 4), 128.0, dtype=np.float32)
    zero_map = np.zeros_like(live_map)
    live_vec = np.ones((1, 47), dtype=np.float32)
    zero_vec = np.zeros_like(live_vec)

    # Both live -> both forwarded, turn/keep desires masked
    desire = np.ones(8, dtype=np.float32)
    m, v = gate_nav_inputs(live_map, zero_map, live_vec, zero_vec, desire,
                           has_map=True, has_navigation=True, map_ok=True, nav_ok=True)
    assert m is live_map and v is live_vec
    np.testing.assert_array_equal(desire[[1, 2, 5, 6]], 0.0)
    np.testing.assert_array_equal(desire[[3, 4]], 1.0)

    # Map stale, nav live -> BOTH dropped and desire preserved
    desire = np.ones(8, dtype=np.float32)
    m, v = gate_nav_inputs(live_map, zero_map, live_vec, zero_vec, desire,
                           has_map=True, has_navigation=True, map_ok=False, nav_ok=True)
    assert m is zero_map and v is zero_vec
    np.testing.assert_array_equal(desire, 1.0)

    # Map live, nav stale -> BOTH dropped and desire preserved
    desire = np.ones(8, dtype=np.float32)
    m, v = gate_nav_inputs(live_map, zero_map, live_vec, zero_vec, desire,
                           has_map=True, has_navigation=True, map_ok=True, nav_ok=False)
    assert m is zero_map and v is zero_vec
    np.testing.assert_array_equal(desire, 1.0)


if __name__ == '__main__':
  unittest.main()
