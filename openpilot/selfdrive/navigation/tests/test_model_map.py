import time
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.modeld.parallax import navinput
from openpilot.selfdrive.navigation import model_map
from openpilot.selfdrive.navigation.model_map import ModelMap, TileLoader, limits_at, tiles_around
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, RouteTracker
from openpilot.selfdrive.navigation.tiles import ArchiveChanged
from openpilot.selfdrive.navigation.vector_tile import Road

ZOOM = 15
NORTH = 1 / METERS_PER_DEGREE  # degrees of latitude for a meter; the route is on the equator, where east is the same


class TestModelMap(unittest.TestCase):
  """A route 1,500 m north, then right, on roads that every tile has: a street, a driveway across it and a footway."""

  def setUp(self):
    lines = [Road(np.array([[.02, 0.], [.02, 1.]]), 'minor_road', 'residential', False, False),
             Road(np.array([[0., .9], [1., .9]]), 'minor_road', 'driveway', False, False),
             Road(np.array([[0., .85], [1., .85]]), 'path', 'footway', False, False)]
    self.enterContext(patch.object(model_map, 'decode_roads', return_value=lines))
    self.renderer = SimpleNamespace(archive=MagicMock(), zoom=ZOOM)
    self.map = ModelMap({'nav.x': 0, 'other': 0})
    self.encode = self.enterContext(patch.object(navinput, 'encode', return_value=np.ones(navinput.FEATURE, np.float32)))
    coordinates = [(0, 0), (0, 1000 * NORTH), (0, 1500 * NORTH), (900 * NORTH, 1500 * NORTH)]
    route = messaging.new_message('navRoute').navRoute
    route.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coordinates]
    route.maneuvers = [{'index': 0, 'type': 'depart'}, {'index': 2, 'type': 'turn', 'modifier': 'right'}, {'index': 3, 'type': 'arrive'}]
    route.speedLimits = [50, 0, 80, 0]
    self.map.set_route(route, RouteTracker(np.array(coordinates)))
    self.gps = SimpleNamespace(longitude=0., latitude=1300 * NORTH, bearingDeg=0., speed=20., horizontalAccuracy=2., hasFix=True)
    self.car = SimpleNamespace(vEgo=20., gearShifter='drive')
    self.sm = MagicMock(valid={'gpsLocation': False, 'gpsLocationExternal': True}, alive={'carState': True},
                        recv_time={'gpsLocationExternal': time.monotonic()}, logMonoTime={'gpsLocationExternal': 1})
    self.sm.__getitem__.side_effect = {'gpsLocationExternal': self.gps, 'carState': self.car}.get
    now = time.monotonic()
    for i in range(20):
      self.map.drive(now - 1 + i / 20, 20.)

  def test_input(self):
    with patch.object(navinput, 'nav_input', wraps=navinput.nav_input) as nav_input:
      msg = self.map.update(self.sm, self.renderer)
    self.assertTrue(msg.valid)
    self.assertEqual(self.encode.call_args.args[0], {'nav.x': 0})
    self.assertEqual(len(msg.navModelInput.feature), navinput.FEATURE)
    line, s, changes, _, limit, next_limit, next_limit_m = nav_input.call_args.args
    # the fix is .22 s old and the picture is for .1 s from now, at 20 m/s
    before = changes[0][0] - s
    self.assertAlmostEqual(before, 200 - 20 * (model_map.GPS_DELAY_S + model_map.LEAD_S), delta=1.5)
    self.assertEqual(changes[0][1:], ('turn', 1))
    self.assertEqual((limit, next_limit), (0, 80))
    self.assertAlmostEqual(next_limit_m, before, delta=1)
    self.assertAlmostEqual(navinput.along(line)[-1] - s, 1000, delta=2)
    picture = navinput.nav_input(*nav_input.call_args.args)[0]
    self.assertTrue(picture[1, 150, 128] and picture[2].any())
    self.assertEqual((picture[0, :, 128].max(), picture[0].max()), (115, 135))  # ahead only the driveway, not the footway
    self.assertEqual(len(np.unique(np.flatnonzero(picture[0, :, 100]) // 8)), 1)  # one crossing road

  def test_no_map(self):
    def reason(renderer=self.renderer):
      msg = self.map.update(self.sm, renderer)
      self.assertFalse(msg.valid or len(msg.navModelInput.feature))
      return self.map.reason
    self.assertEqual(reason(None), 'no tiles')
    fixes = [({'longitude': 20 * NORTH}, 'off the route'), ({'bearingDeg': 90.}, 'off the route'), ({'horizontalAccuracy': 50.}, 'no GPS fix'),
             ({'hasFix': False}, 'no GPS fix')]
    for i, (change, expected) in enumerate(fixes):
      before = dict(vars(self.gps))
      vars(self.gps).update(change)
      self.sm.recv_time['gpsLocationExternal'] += 1e-6 * (i + 1)  # a new fix
      self.assertEqual(reason(), expected)
      vars(self.gps).update(before)
    self.sm.recv_time['gpsLocationExternal'] = time.monotonic() - 3
    self.assertEqual(reason(), 'no GPS fix')
    self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
    self.assertTrue(self.map.update(self.sm, self.renderer).valid)
    self.encode.side_effect = ValueError
    self.assertEqual(reason(), 'error')  # and mapsd goes on
    self.map.set_route(messaging.new_message('navRoute').navRoute, None)
    self.assertEqual(reason(), 'no route')

  def test_screen_off_the_route(self):
    """Off the route the model has no map, but the screen shows the car at its GPS place beside the route."""
    loader = MagicMock()
    loader.renderer_around.return_value = self.renderer

    def picture(**change):
      vars(self.gps).update(change)
      self.car.vEgo = self.gps.speed
      self.map.driven.clear()
      for i in range(20):
        self.map.drive(time.monotonic() - 1 + i / 20, self.gps.speed)
      self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
      msg = self.map.update(self.sm, self.renderer, loader)
      self.assertFalse(msg.valid or len(msg.navModelInput.feature) or len(msg.navModelInput.numbers))
      return np.frombuffer(zlib.decompress(msg.navModelInput.picture), np.uint8).reshape(3, navinput.PX, navinput.PX)

    def columns(layer, row):
      return np.flatnonzero(layer[row] > 127)

    lot = 60 / navinput.M_PER_PX  # pixels
    shown = picture(longitude=60 * NORTH, speed=0., bearingDeg=250.)  # it did not drive yet: up is the way of the route
    self.assertTrue(shown[0].any() and not shown[2].any())
    self.assertAlmostEqual(columns(shown[1], 180).mean(), navinput.PX / 2 - lot, delta=1.5)
    for _ in range(20):
      picture(speed=5., bearingDeg=180.)
    south = picture(speed=0., bearingDeg=33.)  # at a standstill the GPS course means nothing
    self.assertAlmostEqual(columns(south[1], 200).mean(), navinput.PX / 2 + lot, delta=1.5)
    np.testing.assert_array_equal(picture(bearingDeg=300.), south)

    loader.renderer_around.return_value = None  # the tiles are not there yet
    self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
    self.assertFalse(len(self.map.update(self.sm, self.renderer, loader).navModelInput.picture))
    vars(self.gps).update(longitude=0., speed=20., bearingDeg=0.)  # on the route again
    self.car.vEgo = 20.
    self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
    loader.renderer_around.side_effect = ValueError
    self.assertTrue(self.map.update(self.sm, self.renderer, loader).valid)

  def test_roads_only(self):
    """A head that was trained with it reads the roads around the car when there is no route, or off the route; any other head has no map then."""
    loader = MagicMock()
    loader.renderer_around.return_value = self.renderer

    def update(loader=loader, **change):
      vars(self.gps).update(change)
      self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
      msg = self.map.update(self.sm, self.renderer, loader)
      made = msg.navModelInput
      return msg.valid, made.roadsOnly, np.frombuffer(zlib.decompress(made.picture), np.uint8).reshape(3, navinput.PX, navinput.PX) if made.picture else None

    self.map.set_route(messaging.new_message('navRoute').navRoute, None)
    valid, roads_only, shown = update()
    self.assertFalse(valid or roads_only or shown is not None)
    loader.renderer_around.assert_not_called()  # and its tiles are not loaded

    self.map.reads_roads = True
    with patch.object(navinput, 'roads_only', wraps=navinput.roads_only) as draw:
      valid, roads_only, shown = update()
    self.assertTrue(valid and roads_only and shown[0].any() and not shown[1:].any())
    self.assertAlmostEqual(draw.call_args.args[2], 20 * (model_map.GPS_DELAY_S + model_map.LEAD_S), delta=1.5)
    np.testing.assert_array_equal(self.encode.call_args.args[1], shown)
    self.assertFalse(self.encode.call_args.args[2].any())
    self.assertFalse(update(horizontalAccuracy=50.)[0])
    self.assertFalse(update(loader=None, horizontalAccuracy=2.)[0])

    self.setUp()
    self.map.reads_roads = True
    self.assertEqual(update()[:2], (True, False))  # on the route: the route
    valid, roads_only, shown = update(longitude=60 * NORTH)
    self.assertTrue(valid and roads_only and shown[1].any())  # the screen shows the route, the head does not read it
    self.assertFalse(self.encode.call_args.args[1][1:].any())
    self.assertEqual(update(longitude=0.)[:2], (True, False))
    self.map.course = None
    self.assertFalse(update(longitude=60 * NORTH, speed=0.)[0])  # the car did not drive yet

  def test_limits(self):
    limits, distance = np.array([50, 50, 0, 50, 70, 0]), np.arange(6) * 100.
    self.assertEqual(limits_at(limits, distance, 30.), (50, 70, 370))
    self.assertEqual(limits_at(limits, distance, 250.), (0, 50, 50))
    self.assertEqual(limits_at(limits, distance, 450.), (70, 0, 0))
    self.assertEqual(limits_at(np.empty(0), distance, 30.), (0, 0, 0))


class TestTileLoader(unittest.TestCase):
  def test_sections(self):
    renderer = MagicMock(zoom=ZOOM)
    self.enterContext(patch.object(model_map, 'RemoteTiles'))
    self.enterContext(patch.object(model_map, 'PMTiles'))
    make = self.enterContext(patch.object(model_map, 'MapRenderer', return_value=renderer))
    loader = TileLoader()
    self.assertFalse(loader.step())  # no route
    tracker = RouteTracker(np.array([(0, 0), (0, 300e3 * NORTH)]))
    loader.set_route(tracker)
    self.assertFalse(loader.step())  # no place on the route yet
    tracker.project(0, 12e3 * NORTH)
    self.assertIsNone(loader.renderer_at(12e3))
    renderer.archive.prefetch.side_effect = OSError
    with self.assertRaises(OSError):
      loader.step()
    self.assertIsNone(loader.renderer_at(12e3))
    renderer.archive.prefetch.side_effect = None
    self.assertTrue(loader.step())  # the car's section first
    self.assertIsNone(loader.renderer_at(12e3))  # not before RETURN_M more is there
    self.assertTrue(loader.step())
    self.assertIs(loader.renderer_at(12e3), renderer)
    self.assertIs(loader.renderer_at(18.5e3), renderer)
    self.assertIsNone(loader.renderer_at(19.5e3))
    loader.job[1].add(4)
    self.assertIsNone(loader.renderer_at(19.5e3))  # gone: one more section is too little to come back
    loader.job[1].remove(4)
    self.assertIs(loader.renderer_at(12e3), renderer)
    loaded = renderer.archive.prefetch.call_args_list[-2].args[0]
    self.assertTrue({(ZOOM, x, y) for x, y in tiles_around((0, 12e3 * NORTH), ZOOM)} <= loaded)
    steps = 2
    while loader.step():
      steps += 1
    self.assertEqual(steps, 21)  # 100 km ahead, not the whole route
    make.assert_called_once()
    # no network for the next sections: the loaded ones stay in use
    tracker.project(0, 60e3 * NORTH)
    renderer.archive.prefetch.side_effect = OSError
    with self.assertRaises(OSError):
      loader.step()
    loader.failed(OSError())
    self.assertIs(loader.renderer_at(60e3), renderer)
    self.assertIsNone(loader.renderer_at(114.5e3))
    make.assert_called_once()
    for error in (ArchiveChanged(), ValueError()):
      loader.renderer, loader.job = renderer, (tracker, {12})
      loader.failed(error)
      self.assertIsNone(loader.renderer_at(62e3))

  def test_every_place_is_loaded(self):
    """The map loop must never ask the network: the tiles around every place between two loaded spots are there too."""
    self.enterContext(patch.object(model_map, 'RemoteTiles'))
    self.enterContext(patch.object(model_map, 'PMTiles'))
    self.enterContext(patch.object(model_map, 'MapRenderer', return_value=MagicMock(zoom=ZOOM)))
    loader = TileLoader()
    tracker = RouteTracker(np.array([(0, 0), (31e3 * NORTH, 17e3 * NORTH), (34e3 * NORTH, 40e3 * NORTH)]))
    loader.set_route(tracker)
    tracker.project(0, 0)
    while loader.step():
      pass
    for s in np.arange(0, tracker.distance[-1], 10):
      self.assertIsNotNone(loader.renderer_around(tracker.pose(s)[:2]), s)

  def test_tiles_off_the_route(self):
    self.enterContext(patch.object(model_map, 'RemoteTiles'))
    self.enterContext(patch.object(model_map, 'PMTiles'))
    renderer = MagicMock(zoom=ZOOM)
    self.enterContext(patch.object(model_map, 'MapRenderer', return_value=renderer))
    loader = TileLoader()
    loader.set_route(None)
    far = (.2, .2)
    self.assertIsNone(loader.renderer_around(far))
    loader.step()
    self.assertIs(loader.renderer_around(far), renderer)
    self.assertIsNone(loader.renderer_around((.3, .2)))
    self.assertIsNone(loader.renderer_around((.2, .2 + 6e3 * NORTH), 0., 20.))
    loader.renderer_around(far, 0., 20.)
    while loader.step():
      loader.renderer_around(far, 0., 20.)
    for ahead in (0., 3e3, 5.9e3):  # 5 min straight ahead at this speed
      self.assertIs(loader.renderer_around((.2, .2 + ahead * NORTH), 0., 20.), renderer)
    calls = renderer.archive.prefetch.call_count
    loader.renderer_around(far, 0., 20.)
    self.assertFalse(loader.step())
    self.assertEqual(renderer.archive.prefetch.call_count, calls)
    loader.restart()
    self.assertIsNone(loader.renderer_around(far))

  def test_route_end(self):
    """All tiles up to the end are enough, also on a route shorter than RETURN_M."""
    self.enterContext(patch.object(model_map, 'RemoteTiles'))
    self.enterContext(patch.object(model_map, 'PMTiles'))
    renderer = MagicMock(zoom=ZOOM)
    self.enterContext(patch.object(model_map, 'MapRenderer', return_value=renderer))
    for length, places in ((3e3, (0., 1.5e3, 2.99e3)), (17e3, (13e3, 15.5e3, 16.99e3)), (15e3, (11e3, 14.99e3))):
      for place in places:
        loader = TileLoader()
        tracker = RouteTracker(np.array([(0, 0), (0, length * NORTH)]))
        loader.set_route(tracker)
        tracker.project(0, place * NORTH)
        while loader.step():
          pass
        self.assertIs(loader.renderer_at(place), renderer)


if __name__ == '__main__':
  unittest.main()
