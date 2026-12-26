import gzip
import json
import os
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
from unittest.mock import DEFAULT, MagicMock, patch

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.navigation import course
from openpilot.selfdrive.navigation.mapsd import MapsD
from openpilot.selfdrive.navigation.model_map import OFF_ROUTE_M
from openpilot.selfdrive.navigation.navd import LEFT_DISTANCE, REROUTE_COUNTER_MIN, ROUTE_RESEND_PERIOD, RouteEngine, route_speed_limits, set_banner, \
                                                 set_default_destination
from openpilot.selfdrive.navigation.pmtiles import PMTiles, decode_directory, tile_id
from openpilot.selfdrive.navigation.renderer import MAJOR, MEDIUM, MINOR, SIZE, STREET, TRACK, MapRenderer, draw_segments, mercator, project, stroke_widths
from openpilot.selfdrive.navigation.route import RouteTracker
from openpilot.selfdrive.navigation.tiles import ArchiveChanged, RemoteTiles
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


def route_engine(sm, pm, values):
  params = MagicMock()
  params.get.side_effect = values.get
  params.remove.side_effect = lambda key: values.pop(key, None)
  with patch('openpilot.selfdrive.navigation.navd.Api') as api:
    api.return_value.get_token.return_value = 'test-token'
    return RouteEngine(sm, pm, params=params)


def gps_fix(longitude, latitude, bearing, speed=5., gear='drive'):
  """also the carState and the deviceMotion of that moment"""
  return SimpleNamespace(hasFix=True, latitude=latitude, longitude=longitude, bearingDeg=bearing, speed=speed, horizontalAccuracy=1,
                         gearShifter=getattr(course.GearShifter, gear), vEgo=speed, angularVelocityDevice=SimpleNamespace(valid=True, z=0.))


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
      sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'navRoute'])
      values = {'NavDestination': dict(destination)}
      navd = route_engine(messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'carState', 'deviceMotion']), pm, values)
      mapsd = MapsD()
      self.addCleanup(mapsd.close)

      def frame(fix=True):
        gps = messaging.new_message('gpsLocationExternal', valid=True)
        gps.gpsLocationExternal.hasFix = fix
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

  def test_start_without_network(self):
    self.api.get.side_effect = requests.ConnectionError(self.url)
    with self.assertRaisesRegex(OSError, 'ConnectionError'):  # nothing on disk yet
      RemoteTiles()
    self.api.get.side_effect = None
    with closing(PMTiles(RemoteTiles())) as archive:
      self.assertEqual(archive.get(0, 0, 0), road_tile())

    for error in (requests.ConnectionError, requests.ReadTimeout):
      self.api.get.side_effect = error(self.url)
      with closing(PMTiles(RemoteTiles())) as archive:
        archive.prefetch([(0, 0, 0)])
        self.assertEqual(archive.get(0, 0, 0), road_tile())  # from the disk
        with self.assertRaisesRegex(OSError, error.__name__):
          archive.source.read(1, 2)  # not on disk
        self.assertTrue((self.cache / 'version').exists())

    # the archive changed while there was no network: seen at the first fetch, a new reader starts over
    self.server.etag = '"new-version"'
    with closing(PMTiles(RemoteTiles())) as archive:
      self.api.get.side_effect = None
      with self.assertRaisesRegex(ArchiveChanged, '412'):
        archive.source.read(1, 2)

  def test_cache_keeps_what_is_in_use(self):
    with closing(RemoteTiles()) as source:
      for offset in (1, 11, 21):
        source.read(offset, 10)
        os.utime(self.cache / f'{offset}-10', (offset, offset))
      source.read(1, 10)
      size = sum(p.stat().st_size for p in self.cache.iterdir() if p.name != 'version')
      with patch('openpilot.selfdrive.navigation.tiles.CACHE_LIMIT', size - 10):
        source._trim()
    self.assertEqual([(self.cache / f'{offset}-10').exists() for offset in (1, 11, 21)], [True, False, True])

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
      with self.assertRaisesRegex(ArchiveChanged, '412'):  # the archive changed under an open reader
        archive.get(0, 0, 0)
    with closing(PMTiles(RemoteTiles())) as archive:  # a new reader starts over on the new version
      self.assertEqual(archive.get(0, 0, 0), road_tile())
    self.server.ignore_range = True
    with self.assertRaisesRegex(OSError, '200'):
      RemoteTiles()
    self.api.get.return_value.raise_for_status.side_effect = requests.HTTPError(self.url)
    with self.assertRaisesRegex(OSError, r'^Unable to fetch map tiles \(HTTPError, status None\)$'):  # the signed URL stays out of the error
      RemoteTiles()


class TestRouteEngine(unittest.TestCase):
  def setUp(self):
    self.home = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(course.Paths, 'comma_home', return_value=self.home))
    self.enterContext(patch.object(course, 'PC', True))  # also on a device: never its own file
    self.pm = MagicMock()
    self.values = {'NavDestination': {'latitude': 0, 'longitude': 0.002}, 'LanguageSetting': 'main_en'}
    self.sm = MagicMock()
    self.sm.valid = dict.fromkeys(('gpsLocation', 'gpsLocationExternal'), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, time.monotonic_ns())
    self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic())
    self.sm.__getitem__.return_value = gps_fix(0, 0, 90)
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.engine.last_position, self.engine.course.degrees = (0, 0), 90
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
    self.sm.frame = 1
    with patch('requests.get', return_value=self.response):
      self.engine.update()  # the route to a new destination is sent once
      self.engine.update()
    self.assertEqual(sent(), 1)
    self.sm.frame = ROUTE_RESEND_PERIOD  # and again periodically, for a mapsd that started after it
    self.engine.update()
    self.assertEqual(sent(), 2)

  def test_maneuvers_and_rerouting(self):
    self.load_route()
    self.engine.last_position = (0, 0.001)  # 111 m off route: reroute after a few consecutive misses
    for _ in range(REROUTE_COUNTER_MIN):
      self.assertFalse(self.engine.should_recompute())
    self.assertTrue(self.engine.should_recompute())
    with patch('requests.get') as get:
      self.engine.recompute_route(gps_ok=False)  # but not while the GPS drifts in a tunnel
      get.assert_not_called()
    with patch('requests.get', return_value=self.response) as get:
      self.engine.recompute_route(gps_ok=True)
      self.engine.reroute_counter = REROUTE_COUNTER_MIN  # still off route, but an immediate second recompute is held back
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
    self.engine.last_position = (0.0012, 0)  # past the first maneuver
    self.engine.send_instruction()
    self.assertEqual(self.engine.step_idx, 1)
    self.engine.last_position = (0.00215, 0)  # 17 m past the destination: arrived, but the route is kept nearby
    self.engine.send_instruction()
    self.assertIsNotNone(self.engine.route)
    self.engine.last_position = (0.0024, 0)  # driving away from the destination
    self.engine.send_instruction()
    self.assertIsNone(self.engine.route)
    self.assertNotIn('NavDestination', self.values)

  def test_parked_off_the_road(self):
    """One new route for a car that stands off the road, the next one after it drove some way."""
    self.load_route()
    self.engine.last_position = (0.0005, 0.001)  # 111 m off the route
    with patch('requests.get', return_value=self.response) as get:
      for _ in range(60):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.engine.last_position = (0.0005, 0.0013)
      for _ in range(5):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 1)
      self.engine.last_position = (0.0005, 0.0016)
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)

  def test_missed_turn(self):
    """A car that drives on past its turn gets the new route in the same second as without the REROUTE_MOVED rule."""
    def seconds(speed):
      self.engine = route_engine(self.sm, self.pm, self.values)
      self.engine.last_position = (-60 * METER, 0)  # the route was asked for some way before the turn
      with patch('requests.get', return_value=self.response) as get:
        self.engine.recompute_route(gps_ok=True)
        for t in range(60):
          self.engine.last_position = (0, speed * t * METER)  # the route goes east, the car north
          self.engine.recompute_route(gps_ok=True)
          if get.call_count == 2:
            return t
    for speed in (6, 12, 30):
      with_rule = seconds(speed)
      with patch('openpilot.selfdrive.navigation.navd.REROUTE_MOVED', 0):
        self.assertEqual(with_rule, seconds(speed))

  def test_first_request_failed(self):
    """No network at the start: the first route is asked for again while the car stands."""
    self.engine.last_position = (0, 0)
    with patch('requests.get', side_effect=requests.ConnectionError) as get:
      for _ in range(40):
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 4)
    with patch('requests.get', return_value=self.response):
      for _ in range(10):
        self.engine.recompute_route(gps_ok=True)
    self.assertIsNotNone(self.engine.route)

  def test_failed_request(self):
    self.load_route()
    route = self.engine.route
    self.response.raise_for_status.side_effect = requests.HTTPError('test failure')
    self.load_route()
    self.assertIs(self.engine.route, route)  # the old route stays
    with patch('requests.get', return_value=self.response):  # but not for another destination
      self.engine.calculate_route((0.003, 0))
    self.engine.send_route()
    self.assertIsNone(self.engine.route)
    self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 0)
    self.engine.send_instruction()
    self.assertFalse(self.last_message('navInstruction').valid)

  def test_gps_source(self):
    fixes = {'gpsLocation': gps_fix(1, 1, 180), 'gpsLocationExternal': gps_fix(2, 2, 0), 'carState': gps_fix(0, 0, 0), 'deviceMotion': gps_fix(0, 0, 0)}
    self.sm.__getitem__.side_effect = fixes.get
    self.sm.logMonoTime = {'gpsLocation': 2, 'gpsLocationExternal': 1}  # replayed logs are judged by receipt time
    with patch('requests.get', return_value=self.response):
      self.engine.update()
      self.assertEqual((self.engine.last_position, self.engine.course.degrees), ((1, 1), 180))  # the newest fix wins
      self.sm.valid['gpsLocation'] = False
      self.engine.update()
      self.assertEqual(self.engine.last_position, (2, 2))  # unless it is invalid
      fixes['gpsLocationExternal'] = gps_fix(3, 3, 0)
      self.sm.recv_time = dict.fromkeys(self.sm.valid, time.monotonic() - 3)  # or stale
      self.engine.update()
      self.assertEqual(self.engine.last_position, (2, 2))


  def test_maneuvers_and_speed_limits_in_the_route(self):
    leg = self.response.json.return_value['routes'][0]['legs'][0]
    leg['steps'][0]['maneuver'] = {'type': 'depart'}
    leg['steps'][1]['maneuver'] = {'type': 'arrive', 'modifier': 'right'}
    leg['annotation'] = {'maxspeed': [{'speed': 25, 'unit': 'mph'}, {'unknown': True}]}
    self.assertEqual(self.load_route().call_args.kwargs['params']['annotations'], 'maxspeed')
    route = self.last_message('navRoute').navRoute
    self.assertEqual([(m.index, m.type, m.modifier) for m in route.maneuvers], [(0, 'depart', ''), (3, 'arrive', 'right')])
    self.assertEqual(list(route.speedLimits), [40, 0, 0, 0, 0])
    leg['annotation']['maxspeed'].append({'speed': 25, 'unit': 'mph'})  # does not fit the steps: unknown, not shifted
    self.assertEqual(route_speed_limits(leg), [])

  def test_refused_speed_limits(self):
    with patch('requests.get', side_effect=[MagicMock(status_code=422), self.response]) as get:
      self.engine.calculate_route((0.002, 0))
    self.assertNotIn('annotations', get.call_args.kwargs['params'])
    self.assertIsNotNone(self.engine.route)

  def test_change_destination(self):
    """The old route ends at once, and the new one is asked for without the wait between two requests."""
    def request(*args, **kwargs):
      self.assertEqual(len(self.last_message('navRoute').navRoute.coordinates), 0)
      return self.response

    with patch('requests.get', return_value=self.response) as get:
      self.engine.recompute_route(gps_ok=True)
      self.assertIsNotNone(self.engine.route)
      self.values['NavDestination'] = {'latitude': 0, 'longitude': 0.003}
      get.side_effect = request
      self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 2)
      self.assertIsNotNone(self.engine.route)
      self.values['NavDestination'] = {'latitude': 0, 'longitude': 0.004}
      get.side_effect = requests.ConnectionError
      for _ in range(3):  # no network: the old route is gone, and the wait counts for the same destination
        self.engine.recompute_route(gps_ok=True)
      self.assertEqual(get.call_count, 3)
      self.assertIsNone(self.engine.route)
      self.values.pop('NavDestination')
      self.engine.recompute_route(gps_ok=True)
      self.values['NavDestination'] = {'latitude': 0, 'longitude': 0.004}
      get.side_effect = None
      self.engine.recompute_route(gps_ok=True)  # stopped and set again
      self.assertIsNotNone(self.engine.route)

  def test_trip_is_over(self):
    """A drive that starts at the last destination does not go there again."""
    here, there = {'latitude': 0.001, 'longitude': 0}, {'latitude': 0.01, 'longitude': 0}
    for destination, default, left in ((here, here, None), (there, there, there), (here, None, here), (here, there, here)):
      with self.subTest(destination=destination, default=default):
        self.values.clear()
        self.values.update({'NavDestination': destination} | ({'NavDefaultDestination': default} if default else {}))
        self.engine.last_position = None
        with patch('requests.get', return_value=self.response):
          self.engine.update()
        self.assertEqual(self.values.get('NavDestination'), left)
        self.assertEqual(self.values.get('NavDefaultDestination'), default if left else None)

  def test_trip_over_stops(self):
    """A trip comes back after a stop with the car off, until the car arrives. Then it does not."""
    trip = {'name': 'a', 'latitude': 0, 'longitude': 0.01}
    self.response.json.return_value['routes'][0]['legs'][0]['steps'] = [
      {'distance': 1110, 'duration': 100, 'bannerInstructions': [], 'geometry': {'coordinates': [[0, 0], [0.01, 0]]}},
      {'distance': 0, 'duration': 0, 'bannerInstructions': [], 'geometry': {'coordinates': [[0.01, 0], [0.01, 0]]}},
    ]
    self.values.clear()
    self.values['NavDefaultDestination'] = trip
    self.engine.params.put.side_effect = lambda key, value, block: self.values.__setitem__(key, value)

    def drive(*longitudes):
      self.values.pop('NavDestination', None)  # as with the car off
      set_default_destination(self.engine.params)
      self.engine.clear_route()
      self.engine.last_position = (longitudes[0], 0)
      self.engine.recompute_hold = 0
      self.engine.drop_reached_default()
      for longitude in longitudes:
        self.engine.last_position = (longitude, 0)
        self.engine.recompute_route(gps_ok=True)
        self.engine.send_instruction()

    with patch('requests.get', return_value=self.response):
      drive(0, 0.004)
      drive(0.004, 0.008)  # a stop for food on the way
      self.assertEqual(self.values, {'NavDefaultDestination': trip, 'NavDestination': trip})
      drive(0.008, 0.0095)  # 56 m before the end: arrived, the route shows until the car is off
      self.assertEqual(self.values, {'NavDestination': trip})
      self.assertIsNotNone(self.engine.route)
      drive(0.03, 0.04)  # the next drive, also when the first GPS place is far away
      self.assertEqual(self.values, {})
      self.assertIsNone(self.engine.route)

  def test_default_destination(self):
    values = {'NavDefaultDestination': {'latitude': 1, 'longitude': 2}}
    params = MagicMock()
    params.get.side_effect = values.get
    params.put.side_effect = lambda key, value, block: values.__setitem__(key, value)
    set_default_destination(params)
    self.assertEqual(values['NavDestination'], {'latitude': 1, 'longitude': 2})
    values['NavDestination'] = {'latitude': 3, 'longitude': 4}
    set_default_destination(params)  # one that was set stays
    self.assertEqual(values['NavDestination'], {'latitude': 3, 'longitude': 4})


class TestDirection(unittest.TestCase):
  """Drives on a flat map around (0, 0), x to the east and y to the north in meters. A fix each second, as navd looks at them."""
  def setUp(self):
    self.home = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(course.Paths, 'comma_home', return_value=self.home))
    self.enterContext(patch.object(course, 'PC', True))  # also on a device: never its own file
    self.pm = MagicMock()
    self.values = {'NavDestination': {'latitude': 2000 * METER, 'longitude': 2000 * METER}}
    self.sm = MagicMock(frame=1)
    self.sm.valid = dict.fromkeys(('gpsLocation', 'gpsLocationExternal'), True)
    self.sm.logMonoTime = dict.fromkeys(self.sm.valid, 1)
    self.now = 100.
    self.enterContext(patch.object(time, 'monotonic', lambda: self.now))
    self.get = self.enterContext(patch('requests.get'))
    self.engine = route_engine(self.sm, self.pm, self.values)

  def answer(self, *steps):
    """The service gives this route from now on: a list of (x, y) for each step."""
    self.get.return_value = mapbox_response([
      {'geometry': {'coordinates': (np.array(path) * METER).tolist()}, 'duration': 1, 'bannerInstructions': [],
       'distance': float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())} for path in (*steps, [steps[-1][-1]] * 2)])

  def drive(self, places, gear='drive', bearing=None, speed=None):
    """One update a second at each place. The bearing and the speed are the ones of the way it moves, if not given."""
    places = np.array(places, dtype=float)
    moves = np.diff(places, axis=0, append=[2 * places[-1] - places[-2]])
    for (x, y), (east, north) in zip(places, moves, strict=True):
      self.now += 1
      self.sm.recv_time = dict.fromkeys(self.sm.valid, self.now)
      self.sm.__getitem__.return_value = gps_fix(x * METER, y * METER, np.degrees(np.arctan2(east, north)) % 360 if bearing is None else bearing,
                                                  np.hypot(east, north) if speed is None else speed, gear)
      self.engine.update()

  def bearings(self):
    return self.get.call_args.kwargs['params'].get('bearings')

  def test_parked_start(self):
    self.answer([(0, 0), (900, 0)])
    self.drive([(0, 0)] * 5, bearing=270., speed=.05)
    self.assertIsNone(self.bearings())  # its first drive: the bearing of a car that stands is noise
    (Path(self.home) / 'navigation').mkdir()
    (Path(self.home) / 'navigation/parked.json').write_text(json.dumps([0, 0, 80.]))
    for x, expected in ((10, '80,90;'), (90, None)):  # where it was parked, and at another place
      self.engine = route_engine(self.sm, self.pm, self.values)
      self.drive([(x, 0)] * 5, bearing=270., speed=.05)
      self.assertEqual(self.bearings(), expected)
    (Path(self.home) / 'navigation/parked.json').write_text('[')
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.drive([(0, 0)] * 5, bearing=270., speed=.05)
    self.assertIsNone(self.bearings())
    self.assertIsNotNone(self.engine.route)

  def test_backing_out(self):
    destination = self.values.pop('NavDestination')
    self.answer([(0, 0), (900, 0)])
    self.drive([(x, 0) for x in range(0, 30, 5)])
    self.drive([(25, 0)] * 2, gear='reverse', bearing=10., speed=.2)
    self.drive([(x, 0) for x in range(25, 15, -2)], gear='reverse')
    self.values['NavDestination'] = destination
    self.drive([(15, 0), (13, 0)], gear='reverse')
    self.assertEqual(self.bearings(), '90,90;')

  def test_against_the_route(self):
    self.answer([(0, 0), (900, 0)], [(900, 0), (900, 900)])
    self.drive([(x, 0) for x in range(400, 340, -10)])  # to the west, less than REROUTE_MOVED until the last second
    self.assertEqual(self.get.call_count, 1)
    self.answer([(300, 0), (-900, 0)], [(-900, 0), (-900, 900)])
    self.drive([(x, 0) for x in range(340, 100, -10)])  # still on the old line
    self.assertEqual((self.get.call_count, self.bearings()), (2, '270,90;'))
    self.drive([(x, 0) for x in range(100, -800, -10)])
    self.assertEqual(self.get.call_count, 2)

  def missed_fork(self, speed):
    """Seconds after a fork to the right until a car that goes on straight asks again."""
    asked = []
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.answer([(0, 0), (0, 300)], [(0, 300), (600, 1000)])
    self.get.side_effect = lambda *args, **kwargs: asked.append(self.now) or DEFAULT
    self.drive([(0, y) for y in range(0, 300 + 20 * speed, speed)])
    self.get.side_effect = None
    return asked[1] - asked[0] - 300 / speed

  def test_missed_fork(self):
    self.assertEqual(LEFT_DISTANCE, OFF_ROUTE_M)
    for speed, most in ((6, 6), (12, 4), (25, 3)):
      with self.subTest(speed=speed):
        seconds = self.missed_fork(speed)
        self.assertLessEqual(seconds, most)
        with patch('openpilot.selfdrive.navigation.navd.LEFT_COUNTER', np.inf):
          self.assertGreaterEqual(self.missed_fork(speed) - seconds, 2)

  def test_beside_the_route(self):
    """GPS that is off, also when it jumps, and short steps in a turn never ask again."""
    self.answer([(0, 0), (900, 0)])
    self.drive([(x, 0) for x in range(0, 100, 10)] + [(x, 22) for x in range(100, 300, 10)] + [(x, 0) for x in range(300, 400, 10)])
    self.assertEqual(self.get.call_count, 1)
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.answer([(0, 0), (0, 200)], [(0, 200), (12, 208)], [(12, 208), (600, 208)])
    self.drive([(0, y) for y in range(0, 200, 12)] + [(x, 208) for x in range(4, 400, 12)])
    self.assertEqual(self.get.call_count, 2)

  def test_along_the_route(self):
    """Steps that double back, a U-turn and the way past the destination never ask again."""
    there, back = [(x, 0) for x in range(0, 300, 10)], [(x, 12) for x in range(300, -500, -10)]
    for steps in ([[(0, 0), (300, 0), (300, 12), (-600, 12)]], [[(0, 0), (300, 0)], [(300, 0), (300, 12), (-600, 12)]]):
      self.get.reset_mock()
      self.engine = route_engine(self.sm, self.pm, self.values)
      self.answer(*steps)
      self.drive(there + [(303, 6)] + back[:6])
      self.assertEqual(self.engine.step_idx, len(steps) - 1)
      self.drive(back[6:])
      self.assertEqual(self.get.call_count, 1)
    self.engine = route_engine(self.sm, self.pm, self.values)
    self.values['NavDestination'] = {'longitude': 300 * METER, 'latitude': 0}
    self.answer([(0, 0), (300, 0)])
    self.drive([(x, 0) for x in range(0, 320, 10)] + [(x, 0) for x in range(320, 200, -10)])
    self.assertEqual(self.get.call_count, 2)

  def test_against_the_route_with_a_u_turn_ahead(self):
    """The route begins the wrong way and comes back on the same road: a car far from the U-turn did not make it."""
    self.answer([(0, 0), (900, 0)], [(900, 0), (900, 12), (-900, 12)])
    self.drive([(x, 12) for x in range(400, 200, -10)])
    self.assertEqual((self.get.call_count, self.bearings()), (2, '270,90;'))

  def test_circles_in_a_lot(self):
    self.answer([(0, 0), (900, 0)])
    self.drive([(100 + 18 * np.cos(a), 5 + 18 * np.sin(a)) for a in np.arange(0, 60, .25)])  # 4.5 m/s
    self.assertEqual(self.get.call_count, 1)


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


if __name__ == '__main__':
  unittest.main()
