"""How far the Reality View turns by itself, and how its pictures go on until the next one comes"""
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.modeld.parallax.reality.pose import HEIGHT, WIDTH, project, swung
from openpilot.selfdrive.ui.mici.onroad import reality_view


def test_turn_of_a_standing_car():
  """its plan points anywhere: the view goes back to straight and stays there"""
  def path(angle, length=12.0):
    s = np.linspace(0, length, 33)
    return np.stack((s * np.cos(angle), s * np.sin(angle), 0 * s), 1)
  turn = reality_view.Turn()
  for _ in range(20):
    turn.update(path(0.4), 8.0)
  assert turn.x == pytest.approx(reality_view.turn_of(path(0.4), 8.0))
  held = turn.x
  for angle in (-0.5, 0.5) * 10:   # slowing down
    assert turn.update(path(angle), 1.5) == held
  rng, last = np.random.default_rng(0), held
  for frame in range(200):   # it stands
    new = turn.update(path(rng.uniform(-1.5, 1.5)), 0.0)
    assert 0 <= new <= last and (frame < 60 or new < np.radians(1))
    last = new
  steps = np.diff([turn.update(path(0.4), v) for v in np.linspace(0.3, 8.0, 100)])   # it drives off
  assert -1e-9 < steps.min() and steps.max() < np.radians(5)
  assert turn.x == pytest.approx(reality_view.turn_of(path(0.4), 8.0), abs=1e-3)


def test_picture_goes_with_the_car_and_the_finger():
  seen_from, mover, out = (0.0, 3.7), reality_view.Mover(), np.empty((HEIGHT, WIDTH), np.uint32)
  street = np.random.default_rng(0).integers(0, 2**32, (HEIGHT, WIDTH), dtype=np.uint32)
  assert np.array_equal(mover.move(street, seen_from, seen_from, np.zeros(3), out), street)
  # points on the road, before and after: the car drives on and turns, the finger turns and lifts the view
  points = np.array([(x, y, 0.0) for x in (9.0, 15.0, 30.0, 60.0) for y in (-3.5, 0.0, 4.0)])
  before, _ = project(points, *swung(*seen_from))
  checked = 0
  for place, way in (((0.0, 3.7), (7.0, 0.0, 0.0)), ((0.35, 3.7), (0.0, 0.0, 0.0)), ((-0.6, 5.0), (0.0, 0.0, 0.0)), ((0.35, 4.2), (6.0, 0.3, 0.03))):
    s, c = np.sin(way[2]), np.cos(way[2])
    x, y = points[:, 0] - way[0], points[:, 1] - way[1]
    after, depth = project(np.stack((c * x + s * y, c * y - s * x, 0 * x), 1), *swung(*place))
    for (u, v), (u_now, v_now), m in zip(before, after, depth, strict=True):
      if min(u, v, u_now, v_now) < 5 or max(u, u_now) > WIDTH - 6 or max(v, v_now) > HEIGHT - 6 or m < 1:
        continue
      street[:] = 0
      street[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2] = 1
      found = np.argwhere(mover.move(street, seen_from, place, np.array(way), out)).mean(0) + 0.5
      assert np.abs(found - (v_now, u_now)).max() < 2.5, (place, way, u_now, v_now, found)
      checked += 1
  assert checked > 25


def test_camera():
  rng = np.random.default_rng(0)
  for angle, height in ((0.0, 3.7), (0.7, 0.5), (-3.0, 30.0), (2.0, 9.0)):
    points = rng.uniform(-30, 30, (50, 3))
    for ours, theirs in zip(reality_view.on_screen(points, (angle, height)), project(points, *swung(angle, height)), strict=True):
      np.testing.assert_allclose(ours, theirs, atol=1e-6, rtol=1e-6)


def test_mix():
  rng = np.random.default_rng(0)
  a, b = (rng.integers(0, 256, (HEIGHT, WIDTH, 4), dtype=np.uint8) for _ in range(2))
  for part in (0.0, 0.3, 0.5, 1.0):
    mixed = reality_view.Mover().mix(a.view(np.uint32)[..., 0], b.view(np.uint32)[..., 0], part, np.empty((HEIGHT, WIDTH), np.uint32))
    assert np.abs(mixed[..., None].view(np.uint8) - (a * (1 - part) + b * part)).max() < 1.6


def test_street_without_our_car():
  street = np.zeros((HEIGHT, WIDTH, 4), np.uint8)
  street[:, :, 0] = np.linspace(0, 200, WIDTH)
  picture = street.copy()
  picture[150:200, 200:300, :3], picture[150:200, 200:300, 3] = 7, 200
  box = reality_view.car_box(picture)
  assert box[0].start <= 150 and 200 <= box[0].stop <= 208 and box[1].start <= 200 and 300 <= box[1].stop <= 308
  bare = reality_view.without_car(picture, box)[..., None].view(np.uint8)
  assert np.abs(bare[:, 4:-4, :3].astype(int) - street[:, 4:-4, :3]).max() <= 2 and (bare[..., 3] == 255).all()
  own_car = np.zeros_like(picture)
  own_car[box] = reality_view.own_car_of(picture, box)
  assert (own_car[150:200, 200:300, :3] == 7 * 200 // 255).all() and own_car[:, :200].max() == own_car[200:].max() == 0
  picture[..., 3] = 0  # the view may look past our car
  box = reality_view.car_box(picture)
  assert reality_view.own_car_of(picture, box).size == 0
  assert np.array_equal(reality_view.without_car(picture, box)[:, 4:-4, None].view(np.uint8)[..., :3], picture[:, 4:-4, :3])


def test_way():
  way, rng = reality_view.Way(), np.random.default_rng(0)
  assert way.frame(1.0) is None and not way.between(3, 8).any()
  shown = []
  for frame in range(100, 200):   # 20 m/s in a bend. One message is missing, and all come up to 20 ms late
    if frame != 150:
      now = 50.0 + frame / 20 + rng.uniform(0, 0.02)
      way.update(SimpleNamespace(frameId=frame, trans=[20.0, 0.0, 0.0], rot=[0.0, 0.0, -0.2]), now)
      shown.append(way.frame(50.0 + frame / 20) - frame)
  assert np.ptp(shown[60:]) < 0.15 and -0.5 < min(shown[60:])
  ahead, left, turn = way.between(145.5, 155.5)
  assert np.isclose(np.hypot(ahead, left), 10.0, atol=0.01) and np.isclose(turn, 0.1) and np.isclose(left, 10 * 0.05, atol=0.07)
  way.update(SimpleNamespace(frameId=3, trans=[20.0, 0.0, 0.0], rot=[0.0, 0.0, 0.0]), 70.0)   # modeld began anew
  assert abs(way.frame(70.0) - 3) < 0.01 and way.between(2, 3)[0] == 1.0


def test_finger_turns_back():
  """a picture that was asked for further on is not taken when the shown one is nearer, but not for long"""
  view, picture = reality_view.RealityView(), np.zeros((HEIGHT, WIDTH, 4), np.uint8)
  now = reality_view.rl.get_time()
  for frame in range(1, 60):
    view._way.update(SimpleNamespace(frameId=frame, trans=[20.0, 0.0, 0.0], rot=[0.0, 0.0, 0.0]), now + (frame - 59) / 20)
  shown = 59 - round(reality_view.SHOWN_BEHIND * 20)

  def takes(shown_angle, new_angle, frame=shown, swiped=0.3):
    view._shown, view._new, view._number, view._swiped = view._scene((1, picture, (shown_angle, 3.7), frame, 0.0)), None, 1, swiped
    return view._take_part((2, picture, (new_angle, 3.7), frame + 5, 0.0))
  assert takes(0.0, 0.3) and takes(0.3, 0.35) and takes(0.0, 0.5)
  assert not takes(0.4, 0.9)
  assert takes(0.4, 0.9, shown - reality_view.MOST_AHEAD - 1)  # the shown one is too old
