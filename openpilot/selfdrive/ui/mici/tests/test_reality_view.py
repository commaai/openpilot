"""The Reality View turns with the finger, keeps to its own part of the screen, and goes back behind the car.
Without it the swipe for the bookmark is as before"""
import multiprocessing
import os
import tempfile
import zlib


def view_checks():
  os.environ["OFFSCREEN"] = "1"
  from types import SimpleNamespace
  from unittest.mock import MagicMock, PropertyMock, patch
  import numpy as np
  import raylib_nb as rl
  from opendbc.car.structs import car
  from openpilot.common.prefix import OpenpilotPrefix
  from openpilot.selfdrive.modeld.parallax.reality import memory
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.common.constants import CV
    from openpilot.selfdrive.ui.mici.onroad import augmented_road_view, hud_renderer, navigation, reality_view
    from openpilot.system.ui.lib.application import MouseEvent, MousePos, gui_app
    gui_app.init_window("reality view test")
    gear = car.CarState.GearShifter
    now, state = [100.0], SimpleNamespace(vEgo=0.0, gearShifter=gear.drive, brakePressed=True, leftBlinker=False, rightBlinker=False)
    sm = MagicMock(updated={'modelV2': False})
    sm.__getitem__.return_value = state

    def finger(widget, *xs, down=0.0):
      for i, x in enumerate(xs):
        widget._handle_mouse_event(MouseEvent(MousePos(float(x), 100.0 + down * i), 0, i == 0, False, True, now[0]))
      return lambda: widget._handle_mouse_event(MouseEvent(MousePos(float(xs[-1]), 100.0 + down * i), 0, False, True, False, now[0]))

    def wait(widget, seconds):
      for _ in range(round(seconds * gui_app.target_fps)):
        now[0] += 1 / gui_app.target_fps
        widget._update_state()

    with patch.object(reality_view.ui_state, 'sm', sm), patch.object(reality_view.rl, 'get_time', side_effect=lambda: now[0]):
      view = reality_view.RealityView()
      view.set_rect(rl.Rectangle(0, 0, reality_view.WIDTH, 240))
      up = finger(view, 200, 250, 300)
      assert view.swiping and view.swiped and np.isclose(view.angle, -100 * reality_view.SWIPE_ANGLE)
      up()
      assert not view.swiping and view.swiped
      wait(view, 3)
      assert np.isclose(view.angle, -100 * reality_view.SWIPE_ANGLE)
      wait(view, 2)
      assert abs(view.angle) < 0.01  # it goes back, parked too
      state.vEgo = 10.0

      # half way around the car and up: back in steps, each only when the picture of the step before is there
      pictures = SimpleNamespace(newest=lambda: (0, None, seen[-1], 0.0))
      view._pictures, seen = pictures, [(0.0, 3.7)]
      finger(view, 60, 60 + reality_view.WIDTH * 0.8, down=40.0)()
      seen.append((view.angle, view.height))
      start = view.angle, view.height
      wait(view, 5)
      first = view.angle, view.height
      assert 0 < abs(first[0]) < abs(start[0]) and 3.7 < first[1] < start[1]
      wait(view, 10)
      assert (view.angle, view.height) == first  # its picture is not there yet
      seen.append(start)  # a picture that was begun before the step
      wait(view, 1)
      assert (view.angle, view.height) == first
      while view._glide is not None:
        seen.append((view.angle, view.height))
        wait(view, 0.1)
      angles = np.array([a for a, _ in seen[2:]] + [view.angle])
      turns = -np.diff(np.abs(angles))
      turns = turns[turns > 0]
      assert len(turns) > 2 and turns.max() <= reality_view.GLIDE_ANGLE + 1e-6 and turns[0] < turns.max() > turns[-1]
      assert view.angle == 0 and np.isclose(view.height, 3.7)

      finger(view, 200, 400)()
      wait(view, 4)
      assert view._glide is not None
      held = view.angle
      up = finger(view, 200, 200)  # a new touch ends it
      wait(view, 10)
      assert view._glide is None and view.angle == held
      up()
      view._pictures = None
      wait(view, 5)
      finger(view, 200, 205)()  # a tap
      assert not view.swiped and abs(view.angle) < 0.01
      for x in (10, reality_view.WIDTH - 10):  # these swipes are for the home screen and the bookmark
        up = finger(view, x, 268)
        assert not view.swiping and not view.swiped and abs(view.angle) < 0.01
        up()
      finger(view, 200, 200, down=60.0)()  # down: the camera goes up, and comes back too
      assert view.swiped and abs(view.angle) < 0.01 and np.isclose(view.height, 3.7 * 10 ** 0.25)
      wait(view, 20)
      assert np.isclose(view.height, 3.7, atol=0.01)
      for down in (-900.0, 900.0):
        finger(view, 200, 200, down=down)()
        assert np.isclose(view.height, reality_view.HEIGHT_RANGE[int(down > 0)])
        wait(view, 30)
      state.gearShifter = gear.reverse
      wait(view, 10)
      assert np.isclose(abs(view.angle), np.pi, atol=0.02)

    # a left turn of 270 degrees on a road that goes down: the height of our path goes with the m along it, not with x, which comes back
    angle, ours = np.radians(270) * np.linspace(0, 1, 33) ** 2, np.radians(90) * np.linspace(0, 1, 25)[1:]
    big = SimpleNamespace(x=10 * np.sin(angle), y=-10 * (1 - np.cos(angle)), z=0.4 * angle)
    path = reality_view.path_of(SimpleNamespace(position=big, parallaxPlan=SimpleNamespace(x=10 * np.sin(ours), y=-10 * (1 - np.cos(ours)))))
    np.testing.assert_allclose(path[1:], np.stack((10 * np.sin(ours), 10 * (1 - np.cos(ours)), -0.4 * ours), 1), atol=0.02)

    # a flat road, the comma 1.5 degrees nose down: the view draws that road falling away, and the path stays on it
    x, mount = np.linspace(0, 80, 33), np.radians(-1.5)

    def flat(nod=0.0, end=80.0):
      far = x * end / 80
      model = SimpleNamespace(position=SimpleNamespace(x=far, y=0 * far, z=far * np.tan(nod)), parallaxPlan=SimpleNamespace(x=[], y=[]))
      return reality_view.path_of(model, mount)
    np.testing.assert_allclose(flat()[:, 2], x * np.tan(mount))
    # a bump: 1 degree up and down 1.5 times a second. Then a short plan of a car that stops, and a long one again: no slope from before beyond its end
    slopes, times = reality_view.Slopes(), np.arange(0, 4, 0.05)
    ends = np.array([slopes.steady(flat(np.radians(np.sin(2 * np.pi * 1.5 * t))), t)[-1, 2] for t in times]) - 80 * np.tan(mount)
    assert np.abs(ends[20:]).max() < 0.5 * 80 * np.tan(np.radians(1))
    slopes.steady(flat(np.radians(3), end=5.0), 4.0)
    np.testing.assert_allclose(slopes.steady(flat(), 4.05)[4:, 2], flat()[4:, 2])

    augmented_road_view.ui_state.started = True

    # draw all of it for real: the street with our car, the path and the map
    layers = np.zeros((3, navigation.PX, navigation.PX), np.uint8)
    layers[0] = 255
    messages = {'carState': state, 'navModelInput': SimpleNamespace(picture=zlib.compress(layers.tobytes()), roadsOnly=False),
                'carOutput': SimpleNamespace(actuatorsOutput=SimpleNamespace(accel=0.0))}
    sm = MagicMock(updated={'modelV2': False, 'navModelInput': True}, valid={'navModelInput': True})
    sm.__getitem__.side_effect = messages.__getitem__
    with tempfile.TemporaryDirectory() as folder, patch.object(memory, 'FOLDER', folder), patch.object(reality_view.ui_state, 'sm', sm), \
         patch.object(reality_view.ui_state, 'reality_view', True):
      rect = rl.Rectangle(0, 0, reality_view.WIDTH, 240)
      view, panel = reality_view.RealityView(), navigation.NavigationPanel()
      assert not view.ready  # it asks, and has no picture yet
      net = memory.Pictures()
      assert net.wished() is not None
      drawn = np.full((240, reality_view.WIDTH, 4), 90, np.uint8)
      drawn[..., 3] = 0
      drawn[150:200, 250:290] = 30, 60, 200, 255  # our car
      net.write(drawn, memory.Wish())
      assert view.ready
      net.write(drawn // 3, memory.Wish())
      with patch.object(reality_view.rl, 'get_time', side_effect=lambda: now[0]):
        view._render(rect)
        net.write(drawn, memory.Wish())
        for part in (0.0, 0.5, 1.0):  # the one before fades out
          rl.begin_drawing()
          view._render(rect)
          shown = rl.cpu.screen()[::-1, :, :3].astype(int)
          rl.end_drawing()
          assert np.abs(shown[5, 5] - (30 + 60 * part)).max() <= 2
          now[0] += reality_view.FADE_SECONDS / 2
      view._path = np.stack((np.arange(33.0), np.zeros(33), np.zeros(33)), 1)
      panel.set_over_view(True)
      panel._update_model_map()
      rl.begin_drawing()
      view._render(rect)
      panel._draw_view_map(rect)
      picture = rl.cpu.screen()[::-1, :, :3].astype(int)  # it holds the lowest line first
      rl.end_drawing()
      assert (picture[5, 5] == 90).all()
      assert (picture[160:190, 260:280] == (30, 60, 200)).all()  # the path goes under our car
      assert (picture[120:149, 266:270, 1] > 100).all()  # and is ahead of it
      assert picture[120, -30:].mean() != 90 and picture[120, -30:].std() > 1  # the map
      net.head[1] -= reality_view.STALE_SECONDS  # too slow: the screen shows the camera until the next picture
      assert not view.ready
      net.write(drawn, memory.Wish())
      assert view.ready
    # the speed on the view: backing up it has no sign
    messages = {'carState': SimpleNamespace(vCruiseCluster=255.0, vEgo=0.0, vEgoCluster=0.0), 'selfdriveState': SimpleNamespace(personality='', enabled=False)}
    hud, rect = hud_renderer.HudRenderer(), rl.Rectangle(0, 0, reality_view.WIDTH, 240)
    with patch.object(hud_renderer, 'ui_state', MagicMock(sm=messages, is_metric=False)), patch.object(hud_renderer, '_draw_text') as text:
      for mph, shown in ((0, '0'), (30, '30'), (0, '0'), (-3, '3'), (0, '0')):
        messages['carState'].vEgo = messages['carState'].vEgoCluster = mph * CV.MPH_TO_MS
        hud._update_state()
        hud._draw_speed_top_left(rect, 1.0)
        assert text.call_args_list[-2].args[1] == shown and round(hud.speed) == max(0, mph)
    # the view goes away under a finger: the camera with all that is on it, and the touch opens nothing
    road = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
    for name in ('_model_renderer', '_hud_renderer', '_long_indicator', '_driver_state_renderer', '_confidence_ball', '_curve_speed_icon', '_map_pin',
                 '_bookmark_icon', '_status', '_navigation', '_alert_renderer', '_switch_stream_if_needed', '_update_calibration', '_reality_view'):
      setattr(road, name, MagicMock())
    road._fade_texture = gui_app.texture("icons_mici/onroad/onroad_fade.png")
    road._bookmark_icon.interacting.return_value, road._alert_renderer.will_render.return_value = False, (None, True)
    road._reality_view, road._clients, road.available_streams = reality_view.RealityView(), {}, set()
    road._rect = rl.Rectangle(0, 0, reality_view.WIDTH, 240)
    road._reality_view.set_rect(road._rect)
    shown = PropertyMock(return_value=True)
    with patch.object(reality_view.RealityView, 'ready', shown), patch.object(road._reality_view, 'render') as view_drawn, \
         patch.object(augmented_road_view.CameraView, '_render') as camera_drawn, patch.object(augmented_road_view.Widget, '_handle_mouse_release') as tapped, \
         patch.object(augmented_road_view, 'ui_state', MagicMock(started=True, navigation_enabled=True)):
      road._render(road._rect)
      up = finger(road._reality_view, 200, 260)
      assert view_drawn.called and not camera_drawn.called and road.is_swiping_view()
      shown.return_value = False
      road._navigation.reset_mock()
      road._alert_renderer.render.reset_mock()
      road._hud_renderer.reset_mock()
      road._render(road._rect)
      assert camera_drawn.called and road._navigation.render.called and road._alert_renderer.render.called and road._model_renderer.render.called
      assert road._hud_renderer.render_steering_wheel.called and road._driver_state_renderer.render.called
      assert road._navigation.set_over_view.call_args.args == (False,) and road._hud_renderer.set_show_speed.call_args.args == (False,)
      assert road.is_swiping_view()  # the screens do not scroll under this finger
      road._handle_mouse_event(MouseEvent(MousePos(260.0, 100.0), 0, False, True, False, now[0]))
      road._handle_mouse_release(MousePos(260.0, 100.0))
      assert not road.is_swiping_view() and not tapped.called
      for pressed in (True, False):  # the next touch is a tap as always
        road._handle_mouse_event(MouseEvent(MousePos(260.0, 100.0), 0, pressed, not pressed, pressed, now[0]))
      road._handle_mouse_release(MousePos(260.0, 100.0))
      assert tapped.called

    for from_edge, start, swipes in ((False, 268, True), (True, 268, False), (True, reality_view.WIDTH - 20, True)):
      icon = augmented_road_view.BookmarkIcon(lambda: None)
      icon.set_rect(rl.Rectangle(0, 0, reality_view.WIDTH, 240))
      icon.set_from_edge(from_edge)
      up = finger(icon, start, start - 60, start - 120)
      assert icon.is_swiping_left() == swipes
      up()


def test_reality_view():
  # a window in its own process, like the other UI tests
  process = multiprocessing.get_context("spawn").Process(target=view_checks)
  process.start()
  process.join(60)
  if process.is_alive():
    process.kill()
  assert process.exitcode == 0
