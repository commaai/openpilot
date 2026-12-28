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
  import openpilot.cereal.messaging as messaging
  from openpilot.common.prefix import OpenpilotPrefix
  from openpilot.selfdrive.modeld.parallax.reality import memory, pose
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.selfdrive.ui.mici.onroad import augmented_road_view, navigation, reality_view
    from openpilot.system.ui.lib.application import MouseEvent, MousePos, gui_app
    from openpilot.system.ui.lib.scroll_panel2 import AUTO_SCROLL_TC
    gui_app.init_window("reality view test")
    gear = car.CarState.GearShifter
    now, state = [100.0], SimpleNamespace(vEgo=0.0, gearShifter=gear.drive, brakePressed=True, leftBlinker=False, rightBlinker=False)
    sm = MagicMock(updated={'modelV2': False, 'cameraOdometry': False})
    sm.__getitem__.return_value = state

    def finger(widget, *xs, down=0.0):
      """down: px a step. All at one moment, so nothing goes on when it is lifted"""
      y = 100.0 + down * np.arange(len(xs))
      for i, x in enumerate(xs):
        if i == 1 and max(abs(x - xs[0]), abs(down)) > 13:   # a swipe begins to count after the first few px, as in the lists
          widget._handle_mouse_event(MouseEvent(MousePos(xs[0] + 13.0 * np.sign(x - xs[0]), y[0] + 13.0 * np.sign(down)), 0, False, False, True, now[0]))
        widget._handle_mouse_event(MouseEvent(MousePos(float(x), y[i]), 0, i == 0, False, True, now[0]))
      return lambda: widget._handle_mouse_event(MouseEvent(MousePos(float(xs[-1]), y[-1]), 0, False, True, False, now[0]))

    def wait(widget, seconds):
      for _ in range(round(seconds * gui_app.target_fps)):
        now[0] += 1 / gui_app.target_fps
        widget._update_state()

    with patch.object(reality_view.ui_state, 'sm', sm), patch.object(reality_view.rl, 'get_time', side_effect=lambda: now[0]), \
         patch.object(reality_view.rl, 'get_frame_time', return_value=1 / gui_app.target_fps):
      view = reality_view.RealityView()
      view.set_rect(rl.Rectangle(0, 0, reality_view.WIDTH, 240))
      up = finger(view, 200, 250, 300)
      assert view.swiping and view.swiped and np.isclose(view.angle, -87 * reality_view.SWIPE_ANGLE)
      up()
      assert not view.swiping and view.swiped
      wait(view, 3)
      assert np.isclose(view.angle, -87 * reality_view.SWIPE_ANGLE)
      wait(view, 2)
      assert abs(view.angle) < 0.01  # it goes back, parked too
      state.vEgo = 10.0

      # a flick: the view goes on after it, slower and slower, however fast it was, and a touch stops it
      for speed in (600.0, 6000.0):  # px/s
        for stopped in (False, True):
          at = now[0]
          for k in range(8):
            now[0] = at + k / 120
            view._handle_mouse_event(MouseEvent(MousePos(100.0 + speed * k / 120, 100.0), 0, k == 0, False, True, now[0]))
          view._handle_mouse_event(MouseEvent(MousePos(100.0 + speed * 7 / 120, 100.0), 0, False, True, False, now[0]))
          angles = [view._swiped]
          for _ in range(6 if stopped else 120):
            wait(view, 1 / gui_app.target_fps)
            angles.append(view._swiped)
          steps = -np.diff(angles)
          if stopped:
            up = finger(view, 300)
            wait(view, 0.5)
            assert view.swiped and view._swiped == angles[-1], (speed, view.swiped, view._swiped, angles[-3:])
            up()
            assert view.swiped  # no tap
          else:
            expected = min(speed * AUTO_SCROLL_TC, reality_view.GLIDE_ON[0]) * reality_view.SWIPE_ANGLE
            assert steps[0] > 0 and (np.diff(steps) <= 1e-9).all() and 0.75 * expected < steps.sum() < 1.1 * expected, (speed, steps[:3], steps.sum(), expected)
          wait(view, 20)
          assert abs(view.angle) < 0.01

      # a fast swipe over half to two thirds of the screen: about 45 degrees
      for share, speed in ((0.5, 3000.0), (0.6, 4000.0), (0.66, 8000.0)):
        at, way = now[0], share * reality_view.WIDTH
        for k in range(200):
          now[0] = at + k / 103
          view._handle_mouse_event(MouseEvent(MousePos(60 + min(speed * k / 103, way), 100.0), 0, k == 0, False, True, now[0]))
          if speed * (k + 1) / 103 > way:
            break
        view._handle_mouse_event(MouseEvent(MousePos(60 + min(speed * k / 103, way), 100.0), 0, False, True, False, now[0]))
        wait(view, 1.5)
        assert 35 < abs(np.degrees(view._swiped)) < 52, (share, speed, np.degrees(view._swiped))
        wait(view, 20)

      # half way around the car and up: it glides back, slowly at both ends
      for _ in range(4):
        finger(view, 60, 60 + reality_view.WIDTH * 0.8, down=20.0)()
      start = view.angle, view.height
      wait(view, reality_view.RETURN_SECONDS - 0.1)
      assert (view.angle, view.height) == start and view._wish().angle == start[0]
      angles, asked = [], []
      for _ in range(4 * gui_app.target_fps):
        wait(view, 1 / gui_app.target_fps)
        angles.append(view.angle)
        asked.append(view._wish().angle)
      speeds = np.abs(np.diff(angles)) * gui_app.target_fps
      assert (np.diff(np.abs(angles)) <= 1e-9).all() and view.angle == 0 and np.isclose(view.height, 3.7)
      assert speeds.max() < 1.05 * reality_view.GLIDE_ANGLE and np.abs(np.diff(speeds)).max() < 0.1 * speeds.max()
      # the pictures are asked for where the view will be when the screen shows them
      later = round(reality_view.LEAD_SECONDS * gui_app.target_fps)
      assert np.abs(np.array(asked[:-later]) - angles[later:]).max() < 0.4 * np.abs(np.array(angles[:-later]) - angles[later:]).max()
      assert asked[-1] == 0

      for _ in range(3):
        finger(view, 60, 450)()
      wait(view, 4)
      assert view._glide is not None and view.angle != 0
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
      assert view.swiped and abs(view.angle) < 0.01 and np.isclose(view.height, 3.7 * 3 ** (47 / 240))
      wait(view, 20)
      assert np.isclose(view.height, 3.7, atol=0.01)
      for down in (-1500.0, 1500.0):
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

    # a flat road
    x = np.linspace(0, 80, 33)

    def flat(nod=0.0, end=80.0):
      far = x * end / 80
      model = SimpleNamespace(position=SimpleNamespace(x=far, y=0 * far, z=far * np.tan(nod)), parallaxPlan=SimpleNamespace(x=[], y=[]))
      return reality_view.path_of(model)
    # a bump: 1 degree up and down 1.5 times a second. Then a short plan of a car that stops, and a long one again: no slope from before beyond its end
    slopes, times = reality_view.Slopes(), np.arange(0, 4, 0.05)
    ends = np.array([slopes.steady(flat(np.radians(np.sin(2 * np.pi * 1.5 * t))), t)[-1, 2] for t in times])
    assert np.abs(ends[20:]).max() < 0.5 * 80 * np.tan(np.radians(1))
    slopes.steady(flat(np.radians(3), end=5.0), 4.0)
    np.testing.assert_allclose(slopes.steady(flat(), 4.05)[4:, 2], flat()[4:, 2])

    # what the plan does with the speed: the big model's at its own points, the head's at its own, which begin a step after the car
    model = messaging.new_message('modelV2').modelV2
    model.position.x, model.position.y, model.position.z, model.acceleration.x = x.tolist(), (0 * x).tolist(), (0 * x).tolist(), (-x / 40).tolist()
    accels = reality_view.accels_of(model.as_reader(), reality_view.path_of(model.as_reader()))
    np.testing.assert_allclose(accels[::12], -reality_view.SLOPES_AT[::12] / 40, atol=1e-6)
    plan = model.parallaxPlan
    plan.x, plan.y = x[1:].tolist(), (0 * x[1:]).tolist()
    assert not reality_view.accels_of(model.as_reader(), reality_view.path_of(model.as_reader())).any()   # without its speeds
    plan.accel = [-2.0] * 32
    np.testing.assert_allclose(reality_view.accels_of(model.as_reader(), reality_view.path_of(model.as_reader())), -2.0)
    green, yellow, orange, red = [40, 225, 130], [255, 210, 0], [255, 130, 0], [235, 45, 40]
    assert reality_view.accel_colors(np.array((2.0, -0.3, -0.7, -1.5, -4.0))).tolist() == [green, green, yellow, orange, red]

    # the lamps, the gear and the turning of the view are those of the picture's moment
    late, lit = reality_view.RealityView(), []
    plan = SimpleNamespace(frameId=0, position=SimpleNamespace(x=x, y=0 * x, z=0 * x), parallaxPlan=SimpleNamespace(x=[], y=[]),
                           acceleration=SimpleNamespace(x=[]))
    live = {'carState': SimpleNamespace(brakePressed=False, leftBlinker=False, rightBlinker=False, gearShifter=gear.drive, vEgo=10.0),
            'carOutput': SimpleNamespace(actuatorsOutput=SimpleNamespace(accel=0.0)), 'modelV2': plan}
    sm = MagicMock(updated={'modelV2': True, 'cameraOdometry': False})
    sm.__getitem__.side_effect = live.__getitem__
    with patch.object(reality_view.ui_state, 'sm', sm), patch.object(reality_view.rl, 'get_time', side_effect=lambda: now[0]):
      for k in range(60):
        live['carState'].leftBlinker, plan.frameId = k >= 20, k
        now[0] += 0.05
        late._update_state()
        lit.append(late._wish().left)
    assert abs(lit.index(True) - 20 - memory.BEHIND / 0.05) <= 1 and late._past[-1].frame == 59

    # a standing car's short plan is not shown. One that jumps in length fades, and a longer one has its full strength
    messages = {'carState': state, 'carOutput': SimpleNamespace(actuatorsOutput=SimpleNamespace(accel=0.0))}
    sm = MagicMock(updated={'modelV2': True, 'cameraOdometry': False})
    sm.__getitem__.side_effect = messages.__getitem__
    with patch.object(reality_view.ui_state, 'sm', sm), patch.object(reality_view.rl, 'get_time', side_effect=lambda: now[0]):
      view, strengths = reality_view.RealityView(), []
      for end in [9.0] * 40 + [6.0, 4.5, 3.0, 6.0] * 10 + [4.0] * 40 + [9.0] * 40:
        far = x * end / 80
        messages['modelV2'] = SimpleNamespace(frameId=0, position=SimpleNamespace(x=far, y=0 * far, z=0 * far), parallaxPlan=SimpleNamespace(x=[], y=[]),
                                              acceleration=SimpleNamespace(x=[]))
        now[0] += 0.05
        view._update_state()
        strengths.append(view._strength.x)
      assert min(strengths[0], strengths[39], strengths[-1]) > 0.98 and strengths[119] < 0.01 and np.abs(np.diff(strengths)).max() < 0.2

    augmented_road_view.ui_state.started = True

    # draw all of it for real: the street with our car, the path and the map
    layers = np.zeros((3, navigation.PX, navigation.PX), np.uint8)
    layers[0] = 255
    messages = {'carState': state, 'navModelInput': SimpleNamespace(picture=zlib.compress(layers.tobytes()), roadsOnly=False),
                'carOutput': SimpleNamespace(actuatorsOutput=SimpleNamespace(accel=0.0))}
    sm = MagicMock(updated={'modelV2': False, 'cameraOdometry': False, 'navModelInput': True}, valid={'navModelInput': True})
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
        def shown():
          for _ in reality_view.AT_REST:  # the street moves once in so many frames
            rl.begin_drawing()
            view._render(rect)
            pixels = rl.cpu.screen()[::-1, :, :3].astype(int)
            rl.end_drawing()
          return pixels
        assert (shown()[5, 5] == 30).all()
        net.write(drawn, memory.Wish())
        steps = np.array([shown()[5, 5, 0] for _ in range(7)])  # the one before fades out
        assert (np.diff(steps) >= 0).all() and steps[-1] == 90 and np.abs(np.unique(steps) - (30, 50, 70, 90)).max() <= 2, steps
        assert (shown()[160:190, 260:280] == (30, 60, 200)).all()  # our car
      # each picture has the path of its own moment: the way of now is another one
      slowing = np.interp(reality_view.SLOPES_AT, (6.0, 12.0), (0.0, -3.0))
      ahead, aside = np.stack((np.arange(33.0), np.zeros(33), np.zeros(33)), 1), np.stack((np.arange(33.0), np.arange(33.0), np.zeros(33)), 1)
      view._past.extend(view._now(frame)._replace(path=path, strength=1.0, accels=slowing) for frame, path in ((7, ahead), (8, ahead), (30, aside)))
      net.write(drawn, memory.Wish(), 8)
      view._before = None
      with patch.object(navigation.rl, 'get_time', side_effect=lambda: now[0]):
        panel.set_over_view(True)
        panel._update_model_map()
        assert panel._view_texture is None  # it waits for the view, which is late
        sm.updated['navModelInput'] = False
        now[0] += memory.BEHIND
        panel._update_model_map()
      view._shown = None
      rl.begin_drawing()
      view._render(rect)
      panel._draw_view_map(rect)
      picture = rl.cpu.screen()[::-1, :, :3].astype(int)  # it holds the lowest line first
      rl.end_drawing()
      assert (picture[5, 5] == 90).all()
      assert (picture[160:190, 260:280] == (30, 60, 200)).all()  # the path goes under our car
      assert (picture[120:149, 266:270, 1] > 100).all()  # and is ahead of it
      # it slows down there: green at the car, red further on. A car whose speed is not ours has it all green
      for ours in (True, False):
        with patch.object(reality_view.ui_state, 'has_longitudinal_control', ours), \
             patch.object(view._status, 'color', return_value=rl.BLANK), patch.object(view._status, 'weight', return_value=1.0):
          view._shown = None
          rl.begin_drawing()
          view._render(rect)
          path = rl.cpu.screen()[::-1, 266:270, :3].astype(int).mean(1)
          rl.end_drawing()
        near, far = path[146], path[100:130][np.ptp(path[100:130], axis=1).argmax()]
        assert near[1] > near[0] and (far[0] > far[1] + 40) == ours
      # the path fades by the m along it: a straight road as before, and a U-turn stays clear from every side, also where it leaves the screen
      straight, bow = np.stack((np.arange(91.0), np.zeros(91), np.zeros(91)), 1), np.linspace(0, 1.3 * np.pi, 60)
      meters = np.linspace(reality_view.PATH_START, reality_view.PATH_END, 60)
      rows = pose.project(np.column_stack((meters, 0 * meters, 0 * meters)), *pose.swung(0.0))[0][:, 1]
      up_the_screen = (rows - rows[0]) / (rows[-1] - rows[0])
      np.testing.assert_allclose(reality_view.clear_at(meters, reality_view.shown_part(straight)[1]),
                                 np.interp(up_the_screen, reality_view.PATH_STOPS, reality_view.PATH_ALPHAS), atol=0.02)
      u_turn = 9 * np.stack((np.sin(bow), 1 - np.cos(bow), 0 * bow), 1)
      for seen_from in ((0.0, 3.7), (0.6, 3.7), (np.pi / 2, 3.7), (0.0, 18.0)):
        with patch.object(view._status, 'color', return_value=rl.BLANK), patch.object(view._status, 'weight', return_value=1.0):
          rl.begin_drawing()
          rl.clear_background(rl.BLACK)
          points, colors = view._path_of(view._now()._replace(path=u_turn, strength=1.0), seen_from)
          rl.cpu.target_raylib()
          rl.cpu.triangles(points, colors, rl.cpu.TRIANGLE_STRIP)
          path = rl.cpu.screen()[::-1, :, 1].astype(int)
          rl.end_drawing()
        (x, y), depth = (v.T for v in pose.project(u_turn[20:], *pose.swung(*seen_from)))
        on_screen = (depth > 2) & (x > 1) & (x < reality_view.WIDTH - 1) & (y > 3) & (y < 237)
        shown = [path[int(b) - 2:int(b) + 3, int(a)].max() for a, b in zip(x[on_screen], y[on_screen], strict=True)]  # it is only 2 px high far away
        assert len(shown) > 5 and min(shown) > 50, (seen_from, shown)
      assert picture[120, -30:].mean() != 90 and picture[120, -30:].std() > 1  # the map
      net.head[1] -= reality_view.STALE_SECONDS  # too slow: the screen shows the camera until the next picture
      assert not view.ready
      net.write(drawn, memory.Wish())
      assert view.ready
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
      assert road._driver_state_renderer.render.called and road._long_indicator.render.called and road._hud_renderer.render_steering_wheel.called
      shown.return_value = False
      road._navigation.reset_mock()
      road._alert_renderer.render.reset_mock()
      road._hud_renderer.reset_mock()
      road._render(road._rect)
      assert camera_drawn.called and road._navigation.render.called and road._alert_renderer.render.called and road._model_renderer.render.called
      assert road._hud_renderer.render_steering_wheel.called and road._driver_state_renderer.render.called
      assert road._navigation.set_over_view.call_args.args == (False,)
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


def column_checks():
  """the driver's face, the longitudinal indicator and the steering wheel on the view: the same as over the camera with the map"""
  os.environ["OFFSCREEN"] = "1"
  from types import SimpleNamespace
  from unittest.mock import MagicMock, patch
  import numpy as np
  import raylib_nb as rl
  from openpilot.cereal import log
  from openpilot.common.prefix import OpenpilotPrefix
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.selfdrive.ui.mici.onroad import augmented_road_view, driver_state, hud_renderer, long_indicator, map_pin, status
    from openpilot.selfdrive.ui.ui_state import UIStatus
    from openpilot.system.ui.lib.application import gui_app
    gui_app.init_window("left column test")
    S = log.SelfdriveState
    policy = SimpleNamespace(faceDetected=True, awarenessPercent=100, pose=SimpleNamespace(pitch=0.0, yaw=0.0))
    messages = {'driverMonitoringState': SimpleNamespace(activePolicy=log.DriverMonitoringState.MonitoringPolicy.vision, isRHD=False, visionPolicyState=policy),
                'driverStateV2': MagicMock(), 'carState': SimpleNamespace(vCruiseCluster=255.0, vEgo=9.0, vEgoCluster=9.0, steeringAngleDeg=0.0),
                'selfdriveState': SimpleNamespace(personality=S.new_message().personality, enabled=False, alertSize=S.AlertSize.none)}
    alert = MagicMock(alert_type='steerSaturated/warning', status=S.AlertStatus.normal)

    def screen(view, shown_map, engaged, alert, frames=90):
      """[240, 92, 3]: the left column over black"""
      messages['selfdriveState'].enabled, messages['selfdriveState'].alertSize = engaged, S.AlertSize.small if alert else S.AlertSize.none
      sm = MagicMock(frame=0, valid={'driverMonitoringState': True})
      sm.__getitem__.side_effect = messages.__getitem__
      state = MagicMock(sm=sm, started=True, status=UIStatus.ENGAGED if engaged else UIStatus.DISENGAGED, always_on_dm=False, has_longitudinal_control=True,
                        navigation_enabled=shown_map, nav_destination_set=shown_map, nav_roads_only=False, is_metric=False, chestnut_state=None)
      with patch.multiple(driver_state, ui_state=state), patch.multiple(hud_renderer, ui_state=state), patch.multiple(long_indicator, ui_state=state), \
           patch.multiple(status, ui_state=state), patch.multiple(augmented_road_view, ui_state=state), patch.multiple(map_pin, ui_state=state), \
           patch.object(augmented_road_view.CameraView, '_render'):
        road = augmented_road_view.AugmentedRoadView.__new__(augmented_road_view.AugmentedRoadView)
        for name in ('_model_renderer', '_confidence_ball', '_curve_speed_icon', '_map_pin', '_bookmark_icon', '_navigation', '_alert_renderer',
                     '_switch_stream_if_needed', '_update_calibration'):
          setattr(road, name, MagicMock())
        road._model_renderer.has_lead = True
        road._fade_texture = gui_app.texture("icons_mici/onroad/onroad_fade.png")
        road._hud_renderer, road._long_indicator = hud_renderer.HudRenderer(), long_indicator.LongIndicator()
        road._driver_state_renderer, road._status = driver_state.DriverStateRenderer(background=False), status.StatusFade(0.1)
        road._hud_renderer._torque_bar = MagicMock()
        road._reality_view, road._clients, road.available_streams = MagicMock(ready=view), {}, set()
        road._alert_renderer.will_render.return_value = (alert, alert is None)
        road._rect = rl.Rectangle(0, 0, gui_app.width, gui_app.height)
        for sm.frame in range(frames):
          rl.begin_drawing()
          rl.clear_background(rl.BLACK)
          road._render(road._rect)
          shown = rl.cpu.screen()[::-1, :92, :3].astype(int)
          rl.end_drawing()
      return shown

    for engaged in (True, False):
      camera = screen(False, True, engaged, None)
      face, long = camera[6:66, 16:76], camera[80:160, 16:76]
      assert face.max() > 60 and long.max() > 60
      assert (face[..., 1] - face[..., 0]).max() > 100 if engaged else np.ptp(face, axis=2).max() == 0  # green | grey
      for shown_map in (True, False):
        for shown_alert in (None, alert):
          assert np.abs(screen(True, shown_map, engaged, shown_alert) - camera).max() <= 2, (engaged, shown_map, shown_alert)
    # the set speed takes the place of the face and the indicator for a moment, and no speed is there without it
    messages['carState'].vCruiseCluster = 80.0
    assert np.abs(screen(True, False, True, None, frames=40) - camera)[80:160, 16:76].max() > 60


def in_own_process(checks):
  # a window in its own process, like the other UI tests
  process = multiprocessing.get_context("spawn").Process(target=checks)
  process.start()
  process.join(60)
  if process.is_alive():
    process.kill()
  assert process.exitcode == 0


def test_reality_view():
  in_own_process(view_checks)


def test_left_column():
  in_own_process(column_checks)
