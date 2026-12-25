import tempfile
import time
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.selfdrive.modeld.parallax import mapinput, navinput
from openpilot.selfdrive.navigation import course, model_map
from openpilot.selfdrive.navigation.model_map import ModelMap, TileLoader, limits_at, tiles_around
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, RouteTracker
from openpilot.selfdrive.navigation.tiles import ArchiveChanged
from openpilot.selfdrive.navigation.vector_tile import Road

ZOOM = 15
NORTH = 1 / METERS_PER_DEGREE  # degrees of latitude for a meter; the route is on the equator, where east is the same


def drawing(kind):
  """the mark of a head's weights that says how its maps were drawn in training"""
  return {'nav.roads_only': np.array([[kind]], np.float32)[0]}


class TestModelMap(unittest.TestCase):
  """A route 1,500 m north, then right, on roads that every tile has: a street, a driveway across it and a footway."""

  def setUp(self):
    lines = [Road(np.array([[.02, 0.], [.02, 1.]]), 'minor_road', 'residential', False, False),
             Road(np.array([[0., .9], [1., .9]]), 'minor_road', 'driveway', False, False),
             Road(np.array([[0., .85], [1., .85]]), 'path', 'footway', False, False)]
    self.enterContext(patch.object(model_map, 'decode_roads', return_value=lines))
    self.renderer = SimpleNamespace(archive=MagicMock(), zoom=ZOOM)
    home = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(course.Paths, 'comma_home', return_value=home))
    self.enterContext(patch.object(course, 'PC', True))  # also on a device: never its own file
    self.map = ModelMap({'nav.x': 0, 'other': 0})
    self.encode = self.enterContext(patch.object(navinput, 'encode', return_value=np.ones(navinput.FEATURE, np.float32)))
    self.enterContext(patch.object(mapinput, 'encode', self.encode))
    coordinates = [(0, 0), (0, 1000 * NORTH), (0, 1500 * NORTH), (900 * NORTH, 1500 * NORTH)]
    route = messaging.new_message('navRoute').navRoute
    route.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coordinates]
    route.maneuvers = [{'index': 0, 'type': 'depart'}, {'index': 2, 'type': 'turn', 'modifier': 'right'}, {'index': 3, 'type': 'arrive'}]
    route.speedLimits = [50, 0, 80, 0]
    self.map.set_route(route, RouteTracker(np.array(coordinates)))
    self.gps = SimpleNamespace(longitude=0., latitude=1300 * NORTH, bearingDeg=0., speed=20., horizontalAccuracy=2., hasFix=True)
    self.car = SimpleNamespace(vEgo=20., gearShifter='drive')
    self.motion = SimpleNamespace(angularVelocityDevice=SimpleNamespace(valid=True, z=0.))
    self.sm = MagicMock(valid={'gpsLocation': False, 'gpsLocationExternal': True}, alive={'carState': True},
                        recv_time={'gpsLocationExternal': time.monotonic()}, logMonoTime={'gpsLocationExternal': 1})
    self.sm.__getitem__.side_effect = {'gpsLocationExternal': self.gps, 'carState': self.car, 'deviceMotion': self.motion}.get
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
      self.map.course.turn(self.gps, False, time.monotonic(), self.gps.speed, 0.)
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
      self.map.course.turn(self.gps, False, time.monotonic(), self.gps.speed, 0.)
      msg = self.map.update(self.sm, self.renderer, loader)
      made = msg.navModelInput
      return msg.valid, made.roadsOnly, np.frombuffer(zlib.decompress(made.picture), np.uint8).reshape(3, navinput.PX, navinput.PX) if made.picture else None

    self.map.set_route(messaging.new_message('navRoute').navRoute, None)
    valid, roads_only, shown = update()
    self.assertFalse(valid or roads_only or shown is not None)
    loader.renderer_around.assert_not_called()  # and its tiles are not loaded

    self.map.trained = 1
    with patch.object(navinput, 'roads_only', wraps=navinput.roads_only) as draw:
      valid, roads_only, shown = update()
    self.assertTrue(valid and roads_only and shown[0].any() and not shown[1:].any())
    self.assertAlmostEqual(draw.call_args.args[2], 20 * (model_map.GPS_DELAY_S + model_map.LEAD_S), delta=1.5)
    np.testing.assert_array_equal(self.encode.call_args.args[1], shown)
    self.assertFalse(self.encode.call_args.args[2].any())
    self.assertFalse(update(horizontalAccuracy=50.)[0])
    self.assertFalse(update(loader=None, horizontalAccuracy=2.)[0])

    self.setUp()
    self.map.trained = 1
    self.assertEqual(update()[:2], (True, False))  # on the route: the route
    valid, roads_only, shown = update(longitude=60 * NORTH)
    self.assertTrue(valid and roads_only and shown[1].any())  # the screen shows the route, the head does not read it
    self.assertFalse(self.encode.call_args.args[1][1:].any())
    self.assertEqual(update(longitude=0.)[:2], (True, False))
    self.map.course.degrees = None
    self.assertFalse(update(longitude=60 * NORTH, speed=0.)[0])  # the car did not drive yet

  def test_own_place(self):
    """A head that reads every map at the car's own place: on the route, in a lot beside it, after a missed turn and without a route"""
    loader = MagicMock()
    loader.renderer_around.return_value = self.renderer
    self.map.trained = 2

    def update(renderer=self.renderer, **change):
      vars(self.gps).update(change)
      self.map.look(self.sm)
      self.sm.recv_time['gpsLocationExternal'] = time.monotonic()
      with patch.object(mapinput, 'nav_input', wraps=mapinput.nav_input) as draw:
        msg = self.map.update(self.sm, renderer, loader)
      made = msg.navModelInput
      picture = np.frombuffer(zlib.decompress(made.picture), np.uint8).reshape(3, navinput.PX, navinput.PX) if made.picture else None
      if msg.valid:
        self.assertEqual((len(made.feature), len(made.numbers)), (navinput.FEATURE, mapinput.NUMBERS))
        np.testing.assert_array_equal(self.encode.call_args.args[1], picture)  # the screen shows what the head reads
      return msg.valid, picture, draw.call_args.args if draw.called else None

    join = mapinput.JOIN_AT
    # a lot 60 m beside the start of the route, it did not drive yet
    valid, picture, args = update(longitude=-60 * NORTH, latitude=5 * NORTH, speed=0., bearingDeg=250.)
    self.assertFalse(valid)
    self.assertTrue(picture[1].any())
    self.map.course.gear = False, -np.inf
    self.car.vEgo = 2.
    valid, picture, args = update(speed=2., bearingDeg=90.)
    numbers = self.encode.call_args.args[2]
    self.assertTrue(valid and picture[1].any() and picture[2].any())
    self.assertIsNone(args[4][1])
    self.assertFalse(numbers[:join].any())
    np.testing.assert_allclose(numbers[[join, -1]], 1, atol=.01)  # straight ahead
    self.assertAlmostEqual(args[2], 20 * model_map.GPS_DELAY_S + 2 * model_map.LEAD_S, delta=2)
    # on the route, not in the middle of it and not in its direction
    self.car.vEgo = 20.
    for _ in range(15):  # the place on the route is searched near the last one
      valid, picture, args = update(longitude=8 * NORTH, latitude=1300 * NORTH, speed=20., bearingDeg=5.)
    line, s, changes, limit, next_limit, next_limit_m = args[4]
    self.assertTrue(valid and self.map.joined)
    self.assertEqual((args[1], limit, next_limit, changes[0][1:]), (5., 0, 80, ('turn', 1)))
    self.assertAlmostEqual(changes[0][0] - s, 200 - 20 * (model_map.GPS_DELAY_S + model_map.LEAD_S), delta=1.5)
    self.assertAlmostEqual(next_limit_m, changes[0][0] - s, delta=1)
    self.assertAlmostEqual(line[0, 0], -8, delta=.1)
    self.assertFalse(self.encode.call_args.args[2][join:].any())
    # it missed the turn: only the roads until there is a new route
    valid, picture, args = update(longitude=0., latitude=1560 * NORTH, bearingDeg=0.)
    self.assertTrue(valid and args[4] is None and not picture[1:].any())
    self.map.set_route(messaging.new_message('navRoute').navRoute, self.map.tracker)
    vars(self.gps).update(latitude=200 * NORTH)  # beside its start again, the route is in the picture
    self.assertIsNone(update(longitude=60 * NORTH)[2][4][1])
    self.map.set_route(messaging.new_message('navRoute').navRoute, None)
    self.assertIsNone(update()[2][4])
    self.assertFalse(update(horizontalAccuracy=50.)[0])
    loader.renderer_around.return_value = None
    self.assertEqual(update(horizontalAccuracy=2.)[:2], (False, None))
    self.assertEqual(self.map.reason, 'no tiles')

  def test_own_place_without_the_roads(self):
    """The head never gets the numbers of the route with a picture that has no roads."""
    loader = MagicMock()
    self.map.trained = 2
    self.map.look(self.sm)
    self.assertTrue(self.map.update(self.sm, self.renderer, loader).valid)
    self.encode.reset_mock()
    self.enterContext(patch.object(self.map, 'roads_around', lambda *args: None))
    msg = self.map.update(self.sm, self.renderer, loader)
    self.assertFalse(msg.valid or len(msg.navModelInput.feature) or len(msg.navModelInput.numbers))
    self.assertTrue(len(msg.navModelInput.picture))  # the screen still shows the route
    self.encode.assert_not_called()

  def test_own_place_far_from_the_route(self):
    """The route is outside the picture: the roads alone, no disc and no numbers, as without a destination"""
    self.map.trained = 2
    self.car.vEgo = self.gps.speed = 2.
    pictures = []
    for tracker in (self.map.tracker, None):
      self.map.set_route(messaging.new_message('navRoute').navRoute, tracker)
      vars(self.gps).update(longitude=-900 * NORTH, latitude=5 * NORTH, bearingDeg=270.)
      self.map.look(self.sm)
      msg = self.map.update(self.sm, self.renderer, MagicMock(renderer_around=MagicMock(return_value=self.renderer)))
      self.assertTrue(msg.valid and msg.navModelInput.roadsOnly)
      self.assertFalse(any(msg.navModelInput.numbers))
      pictures.append(np.frombuffer(zlib.decompress(msg.navModelInput.picture), np.uint8).reshape(3, navinput.PX, navinput.PX))
    self.assertTrue(pictures[0][0].any() and not pictures[0][1:].any())

  def test_moved_in_reverse(self):
    self.car.gearShifter = model_map.GearShifter.reverse
    for speed in (2., -2.):  # not every car gives a speed below 0
      self.car.vEgo = speed
      self.map.driven.clear()
      for i in range(21):
        self.map.drive(9 + i / 20, speed, reverse=True)
      self.sm.recv_time['gpsLocationExternal'] = 10.
      self.assertAlmostEqual(self.map.moved(self.sm, 'gpsLocationExternal', 10.), -2 * (model_map.GPS_DELAY_S + model_map.LEAD_S))

  def test_course(self):
    def turn(t, reverse=False, **change):
      vars(self.gps).update(change)
      self.map.course.turn(self.gps, reverse, t, self.gps.speed, 0.)
      return self.map.course.degrees

    self.assertIsNone(turn(10., speed=0.))
    self.assertEqual(turn(11., speed=5., bearingDeg=40.), 40.)
    self.assertEqual(turn(12., reverse=True, speed=1.6, bearingDeg=41.), 40.)  # it still rolls forward
    self.assertEqual(turn(14., reverse=True, speed=2., bearingDeg=230.), 50.)
    self.assertEqual(turn(15., reverse=True, speed=0., bearingDeg=99.), 50.)
    # the next drive
    self.map = ModelMap({})
    self.assertIsNone(turn(1., speed=0., longitude=80 * NORTH))
    self.assertEqual(turn(2., longitude=10 * NORTH), 50.)

  def test_course_into_a_parking_space(self):
    """Too slow for the GPS course, the car turns 90 deg to the right and stops. That is its course at the next start, also after a wrong first fix."""
    source, now = {'gpsLocationExternal': 5.}, 5.

    def drive(seconds, speed, yaw, **change):
      nonlocal now
      vars(self.gps).update(speed=speed, **change)
      self.car.vEgo, self.motion.angularVelocityDevice.z = speed, np.radians(yaw)
      for _ in range(round(seconds * 20)):
        now += .05
        source['gpsLocationExternal'] = now
        with patch.object(time, 'monotonic', return_value=now):
          self.map.look(self.sm)
      return self.map.course.degrees

    self.map = ModelMap(drawing(3))
    self.sm.recv_time = source
    self.assertEqual(drive(1, 5., 0., bearingDeg=300.), 300.)
    self.assertAlmostEqual(drive(6, 1.2, 15.), 30., delta=1.)
    self.assertFalse(self.map.course.parked.exists())  # one write at a stop, not one for each update
    self.assertAlmostEqual(drive(60, 0., .3), 30., delta=1.)  # a sensor's offset does not turn a car that stands
    self.map = ModelMap(drawing(3))
    vars(self.gps).update(speed=2.6, bearingDeg=170., horizontalAccuracy=90.)
    self.car.vEgo = 0.
    self.map.look(self.sm)
    self.assertIsNone(self.map.course.degrees)
    self.assertAlmostEqual(drive(1, 0., 0., horizontalAccuracy=2.), 30., delta=1.)
    self.assertAlmostEqual(drive(3, 1., -20., horizontalAccuracy=90.), 330., delta=1.)  # no good fix: in a garage
    drive(1, 0., 0., horizontalAccuracy=2.)
    self.map = ModelMap(drawing(3))
    self.assertIsNone(drive(3, 1., -20., horizontalAccuracy=90.))
    self.assertAlmostEqual(drive(1, 0., 0., horizontalAccuracy=2.), 270., delta=2.)  # it turned before the first good fix

  def test_the_weights_choose_the_course_rule(self):
    """A head from before the turning course (V4.2.14, drawing 2) gets exactly the course it was trained with; a head with drawing 3 the new one."""
    held, gear, seen = None, (False, -np.inf), {2: [], 3: []}
    random, before = np.random.default_rng(3), []
    maps = {kind: ModelMap(drawing(kind)) for kind in seen}
    for i in range(400):
      now, reverse = 100. + i * .1, i % 90 > 70
      gps = SimpleNamespace(longitude=1. + i, latitude=0., speed=float(random.choice([0., 1., 1.4, 1.6, 5.])), bearingDeg=float(random.uniform(0, 360)),
                            horizontalAccuracy=float(random.choice([2., 30.])))
      if reverse != gear[0]:   # the rule of V4.2.14 as it was written there
        gear = reverse, now
      if now - gear[1] > 1. and gps.speed > 1.5:
        held = (gps.bearingDeg + 180. * reverse) % 360
      before.append(held)
      for kind, m in maps.items():
        m.course.turn(gps, reverse, now, gps.speed, 20.)
        seen[kind].append(m.course.degrees)
    self.assertEqual(seen[2], before)
    self.assertNotEqual(seen[3], before)

  def test_a_head_of_a_newer_drawing(self):
    with self.assertRaisesRegex(ValueError, 'map drawing 4'):
      ModelMap(drawing(4))

  def test_own_place_of_both_drawings(self):
    for kind in (2, 3):
      self.map = ModelMap(drawing(kind))
      self.car.vEgo = self.gps.speed = 2.
      self.map.look(self.sm)
      self.assertTrue(self.map.update(self.sm, self.renderer, MagicMock(renderer_around=MagicMock(return_value=self.renderer))).valid)

  def test_limits(self):
    limits, distance = np.array([50, 50, 0, 50, 70, 0]), np.arange(6) * 100.
    self.assertEqual(limits_at(limits, distance, 30.), (50, 70, 370))
    self.assertEqual(limits_at(limits, distance, 250.), (0, 50, 50))
    self.assertEqual(limits_at(limits, distance, 450.), (70, 0, 0))
    self.assertEqual(limits_at(np.empty(0), distance, 30.), (0, 0, 0))


class TestPlaceAtACorner(unittest.TestCase):
  """The place on the route at a sharp corner, 120 m north and then to a side (modeld/parallax/routeplace.py): ModelMap.place at every fix"""

  def drive(self, angle, beside, speed, goes, trained=3):
    """meters of the car past the corner when the route was lost first, None = never. goes: 'on' = the car misses the turn, 'turns' = it takes it"""
    way, corner = np.radians(angle), 120.
    line = np.array([(0, 0), (0, corner), (300 * np.sin(way), corner + 300 * np.cos(way))])
    m = ModelMap({'nav.roads_only': np.array([trained], np.float32)})
    m.course.save = False
    m.set_route(SimpleNamespace(maneuvers=[], speedLimits=[]), RouteTracker(line * NORTH))
    place, heading, radius, places = np.array([beside, 60.]), 0., 9., []
    for i in range(int(110 / speed / .05)):
      t = 100 + i * .05
      if (goes == 'turns' and place[1] >= corner - radius * np.tan(abs(way) / 2)) or heading:
        heading = float(np.clip(heading + np.sign(angle) * np.degrees(speed * .05 / radius), -abs(angle), abs(angle)))
      place = place + speed * .05 * np.array([np.sin(np.radians(heading)), np.cos(np.radians(heading))])
      places.append((place, heading))
      m.drive(t, speed)
      if i < 5:
        continue
      (x, y), bearing = places[-1 - round(model_map.GPS_DELAY_S / .05)]
      gps = SimpleNamespace(longitude=x * NORTH, latitude=y * NORTH, bearingDeg=bearing % 360, speed=speed, horizontalAccuracy=2.)
      m.course.turn(gps, False, t, speed, 0.)
      if m.place(gps, t, t, speed, speed) is None:
        return place[1] - corner
    return None

  def setUp(self):
    home = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(course.Paths, 'comma_home', return_value=home))
    self.enterContext(patch.object(course, 'PC', True))

  def test_the_route_stays_until_the_corner(self):
    for angle in (75, 90, 103):
      for side in (-1, 1):
        for speed in (4., 8., 13.):  # 4 m beside the line, on the side of the turn: nearer to the road after the corner than to its own
          lost = self.drive(side * angle, side * 4., speed, 'on')
          with self.subTest(angle=angle, side=side, speed=speed):
            assert lost is not None
            self.assertGreater(lost, -.5)
            self.assertLess(lost, 12.)  # a missed turn is noticed soon

  def test_the_route_stays_in_the_turn(self):
    for angle in (75, 90, 103):
      for beside in (-4., 0., 4.):
        for speed in (4., 8.):
          with self.subTest(angle=angle, beside=beside, speed=speed):
            self.assertIsNone(self.drive(angle, beside, speed, 'turns'))

  def test_older_heads_keep_their_place(self):
    lost = self.drive(103, 4., 4., 'on', trained=1)
    assert lost is not None
    self.assertLess(lost, -2.)  # as in their training: the nearest spot of the route is the place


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
    self.assertIs(loader.renderer_at(0.), loader.renderer)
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
    far = (.2, .2 + 6e3 * NORTH)
    self.assertIsNone(loader.renderer_around(far, 0., 20.))
    renderer.archive.prefetch.side_effect = [None, OSError]
    loader.renderer_around(far, 0., 20.)
    with self.assertRaises(OSError):
      loader.step()
    self.assertIsNone(loader.renderer_around(far, 0., 20.))  # a weak network: not only the tiles around the car
    renderer.archive.prefetch.side_effect = None
    loader.step()
    for ahead in (0., 3e3, 5.9e3):  # 5 min straight ahead at this speed
      self.assertIs(loader.renderer_around((.2, far[1] + ahead * NORTH), 0., 20.), renderer)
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
