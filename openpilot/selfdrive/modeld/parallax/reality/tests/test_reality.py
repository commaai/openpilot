"""What passes between modeld, realityviewd and the screen"""
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import zstandard

import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.selfdrive.modeld.parallax.reality import memory, programs, realityviewd
from openpilot.selfdrive.modeld.parallax.reality.lens import USUAL, Lens
from openpilot.selfdrive.modeld.parallax.reality.night import Night, needed
from openpilot.selfdrive.modeld.parallax.reality.pose import HEIGHT, WIDTH, project, swung, wrap
from openpilot.selfdrive.modeld.parallax.reality.realityviewd import Motion, Order
from openpilot.system.manager.process_config import reality_view


class TestMemory(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    p = patch.object(memory, 'FOLDER', folder.name)
    p.start()
    self.addCleanup(p.stop)

  def test_features(self):
    row = np.random.default_rng(0).random(22040, np.float32)
    writer, reader = memory.Features(), memory.Features()
    self.assertIsNone(reader.read(7))
    writer.write(row, 7)
    c, g = reader.read(7)
    np.testing.assert_array_equal(c.ravel(), row[memory.CELLS])
    np.testing.assert_array_equal(g.ravel(), row[memory.GRID])
    self.assertIsNone(reader.read(8))
    writer.head[0] += 1   # modeld is writing the next frame
    self.assertIsNone(reader.read(7))
    self.assertEqual(reader.newest(), (7, None))
    writer.head[0] -= 1
    with patch.object(memory.time, 'sleep', side_effect=lambda _: writer.write(row, 8)), patch.object(reader, 'read', side_effect=[None, 'seen']):
      self.assertEqual(reader.newest(), (8, 'seen'))   # a try later

  def test_modeld_goes_on(self):
    row = np.zeros(22040, np.float32)
    with patch.object(memory, 'FOLDER', '/no/such/folder'):
      memory.ModelFeatures().write(row, 1)
    features = memory.ModelFeatures()
    features.write(None, 1)
    features.write(row[:5], 2)   # another net with other features
    self.assertIsNone(features.features)
    features.write(row, 3)

  def test_enlarged(self):
    picture = np.zeros((172, 384, 4), np.uint8)
    picture[..., 0], picture[..., 1], picture[..., 3] = np.linspace(0, 200, 384), np.linspace(0, 200, 172)[:, None], 255
    large = memory.enlarged(picture)
    self.assertEqual((large.shape, large.dtype), ((HEIGHT, WIDTH, 4), np.uint8))
    self.assertLess(np.abs(large[..., 0] - np.linspace(0, 200, WIDTH)).max(), 2)
    self.assertLess(np.abs(large[..., 1] - np.linspace(0, 200, HEIGHT)[:, None]).max(), 2)
    self.assertTrue((large[..., 3] == 255).all() and np.array_equal(memory.enlarged(large), large))

  def test_pictures(self):
    view, screen = memory.Pictures(), memory.Pictures()
    self.assertIsNone(screen.newest())
    self.assertIsNone(view.wished())
    wish = memory.Wish(.5, 6., brake=1.)
    screen.ask(wish)
    self.assertEqual(view.wished(), wish)
    for k in (1, 2, 3):
      view.write(np.full((HEIGHT, WIDTH, 4), k, np.uint8), wish._replace(angle=k), 10 * k)
      number, picture, seen_from, frame, age = screen.newest()
      self.assertTrue(number == k and (picture == k).all() and seen_from == (k, 6.) and frame == 10 * k and 0 <= age < 5)
    view.clear()
    self.assertIsNone(screen.newest())


class Drawn:
  """a view that knows whether its programs were made and its memory is new"""
  made = forgot = False

  stages, stage = {}, ''

  def __init__(self):
    self.ms = {}

  def warm_up(self, times=3):
    self.made = True

  def forget(self):
    self.forgot = True


class TestPrograms(unittest.TestCase):
  def test_kept(self):
    with tempfile.TemporaryDirectory() as folder:
      folder = Path(folder)
      (folder / 'weights').write_bytes(b'1')
      with patch.object(programs, 'WEIGHTS', folder / 'weights'), patch.object(programs, 'FOLDER', folder / 'programs'), \
           patch.object(programs, 'share_scratch'):
        programs.key.cache_clear()
        old = programs.own()
        self.assertTrue(programs.file() is None and programs.missing())
        programs.make(Drawn, lambda: None)
        view = programs.load()
        self.assertTrue(view.made and view.forgot)
        programs.key.cache_clear()
        self.assertEqual(programs.file(), old)
        # one that came meanwhile stays, whoever brought it
        old.write_bytes(b'from elsewhere')
        programs.make(Drawn, lambda: None)
        self.assertEqual((old.read_bytes(), list((folder / 'programs').iterdir())), (b'from elsewhere', [old]))
        (folder / 'weights').write_bytes(b'2')   # another net
        programs.key.cache_clear()
        self.assertNotEqual(programs.own(), old)
        self.assertIsNone(programs.file())
        programs.make(Drawn, lambda: None)
        programs.load()
        self.assertEqual(list((folder / 'programs').iterdir()), [programs.own()])
        # those that come with the code go first, but not the note that git LFS leaves in their place
        programs.ready().write_bytes(b'version https://git-lfs.github.com/spec/v1')
        self.assertEqual(programs.file(), programs.own())
        programs.ready().write_bytes(zstandard.ZstdCompressor().compress(programs.own().read_bytes()))
        programs.own().unlink()
        self.assertFalse(programs.missing())
        self.assertTrue(programs.load().made)
        programs.ready().rename(folder / 'programs_of_another_net.pkl.zst')
        self.assertTrue(programs.missing())
    programs.key.cache_clear()

  def test_come_with_the_code(self):
    """else every car makes them itself, for five minutes with the car off, and shows the camera until then. README.md says how to make them"""
    programs.key.cache_clear()
    self.assertEqual([p.name for p in programs.WEIGHTS.parent.glob('programs_*')], [programs.ready().name])


def run_main(folder, scores):
  """realityviewd as the manager starts it, with this folder for its weights, programs and pictures"""
  with patch.object(memory, 'FOLDER', folder), patch.object(programs, 'FOLDER', Path(folder)), patch.object(programs, 'WEIGHTS', Path(folder) / 'view.npz'):
    pictures = memory.Pictures()
    pictures.write(np.zeros((HEIGHT, WIDTH, 4), np.uint8), memory.Wish())   # one from before
    realityviewd.main()
  scores.put(int(Path('/proc/self/oom_score_adj').read_text()))


class TestFailure(unittest.TestCase):
  """whatever fails, the process ends without an error, its last picture is gone and the screen shows the camera"""
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.folder = Path(folder.name)

  def ends_quietly(self):
    context = multiprocessing.get_context('fork')
    scores = context.Queue()
    p = context.Process(target=run_main, args=(str(self.folder), scores))
    p.start()
    p.join(60)
    self.assertEqual(p.exitcode, 0)
    self.assertEqual(scores.get(timeout=5), 1000)   # the first to go when the memory is full
    with patch.object(memory, 'FOLDER', str(self.folder)):
      self.assertIsNone(memory.Pictures().newest())

  def test_missing(self):
    with patch.object(programs, 'WEIGHTS', self.folder):   # a folder: cannot be read
      programs.key.cache_clear()
      self.assertFalse(programs.missing())
    params = SimpleNamespace(get_bool=lambda key: True)
    with patch.object(programs, 'WEIGHTS', self.folder / 'view.npz'):
      self.assertFalse(reality_view(True, params, None) or reality_view(False, params, None))
      programs.WEIGHTS.write_bytes(b'1')
      self.assertTrue(reality_view(True, params, None))
      self.assertFalse(reality_view(True, SimpleNamespace(get_bool=lambda key: False), None))

  def test_broken(self):
    (self.folder / 'view.npz').write_bytes(b'no net')
    with patch.object(programs, 'WEIGHTS', self.folder / 'view.npz'), patch.object(programs, 'FOLDER', self.folder):
      programs.key.cache_clear()
      self.addCleanup(programs.key.cache_clear)
      programs.own().write_bytes(b'no programs')
      self.ends_quietly()

  def test_memory_short(self):
    def run():
      realityviewd.check_memory()
      raise AssertionError
    with patch.object(realityviewd, 'MEMORY_LEFT', 1e9), patch.object(realityviewd, 'run', run):
      self.assertRaises(MemoryError, realityviewd.check_memory)
      self.ends_quietly()
    realityviewd.check_memory()


class TestMaking(unittest.TestCase):
  def makers(self, ends, offroad=(), comes=1000):
    """how many makers are started when they end so (None: still at work). offroad: what the param says each time, then True. comes: the programs come
    from elsewhere when it has been asked for them so often"""
    started, offroad, asked = [], list(offroad), []

    class Maker:
      def __init__(self, **_):
        started.append(self)
        self.exitcode = ends[len(started) - 1]

      def start(self):
        pass

      def is_alive(self):
        return self.exitcode is None

      def join(self, *_):
        pass

      def kill(self):
        self.exitcode = -9 if self.exitcode is None else self.exitcode

    def made():
      asked.append(1)
      return True if len(asked) > comes or (started and started[-1].exitcode == 0) else None
    params = SimpleNamespace(get_bool=lambda key: offroad.pop(0) if offroad else True)
    with patch.object(realityviewd, 'Params', lambda: params), patch.object(programs, 'file', made), patch.object(realityviewd.time, 'sleep'), \
         patch.object(realityviewd.multiprocessing, 'get_context', lambda _: SimpleNamespace(Process=Maker)):
      try:
        realityviewd.make_while_off()
      except RuntimeError:
        return len(started), False
    return len(started), True

  def test_ends(self):
    self.assertEqual(self.makers([0]), (1, True))
    self.assertEqual(self.makers([1]), (1, False))
    self.assertEqual(self.makers([-9, -9, 0]), (3, True))
    self.assertEqual(self.makers([-9] * 9), (3, False))   # the memory is full each time: no more of it
    self.assertEqual(self.makers([None] * 5 + [-9, 0], [True, False] * 5), (7, True))   # we end it when the car goes on: that does not count
    self.assertEqual(self.makers([], [False] * 9, comes=5), (0, True))   # the car is on, and they come
    self.assertEqual(self.makers([None], comes=5), (1, True))   # while ours are being made


class TestTurns(unittest.TestCase):
  """our work stays out of the first part of modeld's frames"""
  def starts(self, answer_at, needs, slower=1.):
    """answer_at: ms from the start of modeld's frame to its answer, every 50 ms -> ms from the start of modeld's frame to the start and to the end of each"""
    now, answers, out = [10.], [10.], []

    def answer(_):
      newest = None
      while now[0] >= answers[0]:
        newest = SimpleNamespace(logMonoTime=int(answers[0] * 1e9), cameraOdometry=SimpleNamespace(
          timestampEof=int((answers[0] - (answer_at + realityviewd.PICTURE_TO_START) / 1e3) * 1e9)))
        answers[0] += .05
      return newest
    with patch.object(realityviewd, 'messaging') as messages, patch.object(realityviewd, 'time') as clock:
      messages.recv_one_or_none.side_effect = answer
      clock.clock_gettime.side_effect = lambda _: now[0]
      clock.sleep.side_effect = lambda s: now.__setitem__(0, now[0] + max(s, 1e-4))
      turns = realityviewd.Turns(dict(enumerate(needs)), lambda: None)
      for i, need in enumerate(needs):
        with turns(i):
          begin = (now[0] - 10.) * 1e3 + answer_at
          now[0] += need * slower / 1e3
        out.append((begin % 50, begin % 50 + need * slower))
    return np.array(out)

  def test_not_beside_the_start(self):
    for answer_at in (34., 42., 49.):   # on the desk, in the car, a slow car
      t = self.starts(answer_at, [5.] * 30)
      self.assertGreaterEqual(t[:, 0].min(), realityviewd.BUSY - .5)
      self.assertLessEqual(t[:, 1].max(), 50.5)
      self.assertGreater(len(np.unique(t[:, 0].round())), 3)   # more than one a frame

  def test_longer_than_a_frame(self):
    self.assertLess(self.starts(34., [40.] * 4)[:, 0].max(), realityviewd.BUSY + realityviewd.LATE)


class TestReport(unittest.TestCase):
  def test_every_minute(self):
    with patch.object(realityviewd, 'cloudlog') as log, patch.object(realityviewd.time, 'monotonic', lambda: 100.):
      report = realityviewd.Report()
      for s in range(70):
        report.moments += s % 2
        report.picture(100. + s, 99. + s if s else 95.)
        report.send(100. + s, 200. * s)
    log.event.assert_called_once()
    self.assertEqual(log.event.call_args.kwargs, {'pictures_per_second': 1.02, 'looks_per_second': .5, 'street_seen_seconds_ago': 1.,
                                                  'street_seen_seconds_ago_most': 5., 'chip_ms_per_second': 200})


class TestNight(unittest.TestCase):
  @staticmethod
  def street(low, high):
    picture = np.zeros((172, 384, 4), np.uint8)
    picture[..., 0], picture[..., 1], picture[..., 2] = np.linspace(low, high, 384), np.linspace(low, high, 384) * .5, low
    return picture

  def test_day_stays(self):
    day = self.street(20, 200)
    self.assertIs(Night()(day, 1.), day)

  def test_night(self):
    dark = self.street(12, 40)
    dark[:20, :20, :3] = 255   # a lamp
    dark[100:, 150:200, 3] = 255   # our own car
    new = Night()(dark, 1.)
    self.assertGreater(new[50, 300, 0], 1.5 * dark[50, 300, 0])
    self.assertLess(new[50, :8, :3].max(), 16)   # the darkest is black
    self.assertTrue((new[:20, :20, :3] >= 253).all() and (np.diff(new[50, :, 0].astype(int)) >= 0).all())
    self.assertTrue((new[..., 3] == dark[..., 3]).all())
    self.assertAlmostEqual(new[50, 380, 1] / new[50, 380, 0], dark[50, 380, 1] / dark[50, 380, 0], delta=.03)   # the hue

  def test_net_that_learned_it(self):
    self.assertTrue(needed(programs.WEIGHTS))
    with tempfile.TemporaryDirectory() as folder:
      np.savez(f'{folder}/net.npz', night=1)
      self.assertFalse(needed(f'{folder}/net.npz'))

  def test_slowly(self):
    night, dark, lamp = Night(), self.street(12, 40), self.street(60, 230)
    night(dark, 0.)
    before = night(dark, 1.)
    night(lamp, 1.6)   # under a street lamp for one picture
    self.assertLess(np.abs(night(dark, 2.2).astype(int) - before).max(), 25)
    for t in range(3, 60):
      night(lamp, t)
    self.assertIs(night(lamp, 60.), lamp)


class TestOrder(unittest.TestCase):
  """moments and pictures share the time that we get on the graphics chip"""
  @staticmethod
  def drive(speed, picture=62., part=23., parts=7, seconds=60.):
    """speed: ms of work in a second -> pictures a second, s between two of them at most, s from a look to a picture with it at most"""
    order, now, left, first, begun, seen = Order(), 0., 0, True, 0., 0.
    drawn, ages = [], []
    while now < seconds:
      todo = order.next(now, True, True, first)
      if todo == 'moment':
        order.moment_begins(now)
        left, begun = parts, now
      elif todo == 'part':
        left -= 1
        now += part / speed
        order.part_done(part, not left)
        if not left:
          first, seen = False, begun
      elif todo == 'picture':
        order.picture_begins(now)
        ages.append(now - seen)
        now += picture / speed
        drawn.append(now)
      else:
        now += .005
    return len(drawn) / seconds, np.diff(drawn).max(), max(ages)

  def test_pictures_and_looks(self):
    for speed, pictures in ((346., 3.6), (250., 1.9), (200., 1.1), (2000., 4.7)):
      a_second, gap, age = self.drive(speed)
      self.assertGreater(a_second, pictures)
      self.assertLess(gap, 1.6 / a_second)   # evenly
      self.assertLess(age, 2 * realityviewd.LOOK_SPAN + .5)   # the look goes on beside them, however slow the chip is

  def test_no_screen(self):
    order = Order()
    self.assertEqual(order.next(10., True, False, True), 'moment')
    order.moment_begins(10.)
    order.part_done(20., True)
    self.assertEqual([order.next(t, True, False, False) for t in (10.5, 12.1)], ['wait', 'moment'])


class TestParts(unittest.TestCase):
  def test_together(self):
    self.assertEqual(programs.together([1, 1, 1, 9, 1, 2, 1, .5], 3), [3, 1, 2, 2])


class TestMotion(unittest.TestCase):
  def test_until(self):
    def message(frame, ahead, right, turn_right):
      return SimpleNamespace(cameraOdometry=SimpleNamespace(frameId=frame, trans=[ahead, right, 0.], rot=[0., 0., turn_right]))
    waiting = [message(k, 20., 0., -20 * np.pi / 2 if k == 2 else 0.) for k in (1, 2, 3, 4)]
    motion = Motion(sock=object())
    with patch('openpilot.selfdrive.modeld.parallax.reality.realityviewd.messaging.drain_sock',
               side_effect=lambda _: [waiting.pop(0) for _ in range(len(waiting))]):
      np.testing.assert_allclose(motion.until(3), [2., 1., np.pi / 2], atol=1e-9)   # 1 m a frame, a quarter turn to the left after the second
      np.testing.assert_allclose(motion.until(4), [1., 0., 0.], atol=1e-9)
      np.testing.assert_allclose(motion.until(9), 0.)
    # back to the second frame: a quarter turn to the right, then what was ahead is on the left
    np.testing.assert_allclose(motion.back(4), 0., atol=1e-9)
    np.testing.assert_allclose(motion.back(3), [-1., 0., 0.], atol=1e-9)
    np.testing.assert_allclose(motion.back(1), [-2., 1., -np.pi / 2], atol=1e-9)


class TestLens(unittest.TestCase):
  def test_there_and_back(self):
    ahead, right, down = 1., np.linspace(-1.2, 1.2, 9), np.linspace(-.4, .4, 9)
    for rpy in (USUAL, USUAL + (.01, .02, -.03)):
      lens = Lens(rpy)
      a, r, d = lens.in_flat(*lens.true(ahead + 0 * right, right, down))
      np.testing.assert_allclose(r / a, right, atol=2e-3)
      np.testing.assert_allclose(d / a, down, atol=2e-3)
    self.assertLess(Lens().in_flat(-1., .1, 0.)[0], 0)   # behind the car


class TestCalibration(unittest.TestCase):
  def test_calibrate(self):
    known = []
    view = SimpleNamespace(calibrate=known.append)
    for status, rpy in (('uncalibrated', [0., .5, 0.]), ('calibrated', []), ('calibrated', [0., -.03, .02])):
      message = messaging.new_message('extrinsicsCalibration')
      message.extrinsicsCalibration.calStatus = status
      message.extrinsicsCalibration.rpyCalib = rpy
      realityviewd.calibrate(view, message.as_reader())
    realityviewd.calibrate(view, None)
    self.assertEqual(len(known), 1)
    np.testing.assert_allclose(known[0], [0., -.03, .02], atol=1e-6)

  def test_services(self):
    """a wrong name would go unseen: nothing would ever come"""
    with patch.object(realityviewd.messaging, 'sub_sock', side_effect=lambda name, **_: self.assertIn(name, SERVICE_LIST)) as sock, \
         patch.object(realityviewd, 'load_net'), patch.object(realityviewd.programs, 'file', return_value=Path('/')), \
         patch.object(realityviewd.programs, 'load'), patch.object(realityviewd.programs, 'in_turns'), patch.object(realityviewd, 'Turns'), \
         patch.object(realityviewd, 'Pictures'), patch.object(realityviewd, 'Features'), patch.object(realityviewd, 'check_memory', side_effect=MemoryError):
      self.assertRaises(MemoryError, realityviewd.run)
    self.assertEqual(sock.call_count, 2)


class TestPose(unittest.TestCase):
  def test_whole_car_in_picture(self):
    car = np.array([[x, y, z] for x in (-2.75, 2.) for y in (-1., 1.) for z in (.25, 1.62)])
    for height in (3.7, 5., 8., 12., 30.):
      for angle in np.linspace(-np.pi, np.pi, 25):
        places, depth = project(car, *swung(angle, height))
        self.assertTrue((depth > 0).all() and (places >= 0).all() and (places <= (WIDTH, HEIGHT + .5)).all(), (height, angle, places))
    np.testing.assert_allclose(swung(0., 3.701)[1], swung(0.)[1], atol=.02)   # no jump

  def test_turn(self):
    ahead = np.array([[30., 0., 0.]])
    (x, _), = project(ahead, *swung(0.))[0]
    self.assertAlmostEqual(x, WIDTH / 2)
    (x, _), = project(ahead, *swung(.2))[0]   # looks more to the left: what is ahead moves to the right
    self.assertGreater(x, WIDTH / 2)
    self.assertLess(project(ahead, *swung(np.pi))[1][0], 0)
    self.assertAlmostEqual(wrap(3.5 * np.pi), -.5 * np.pi)


if __name__ == '__main__':
  unittest.main()
