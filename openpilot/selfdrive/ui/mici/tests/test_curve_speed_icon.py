"""The curve speed icon: fades in and out with the planner's state, only while engaged, without an alert, and it is drawn beside the set speed"""
import multiprocessing
import os


def icon_checks():
  os.environ["OFFSCREEN"] = "1"
  from unittest.mock import MagicMock, patch
  import numpy as np
  import raylib_nb as rl
  from openpilot.common.prefix import OpenpilotPrefix
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.selfdrive.ui.mici.onroad import curve_speed_icon as csi
    from openpilot.selfdrive.ui.ui_state import UIStatus
    from openpilot.system.ui.lib.application import gui_app
    gui_app.init_window("curve speed icon test")
    frames = gui_app.render()
    icon = csi.CurveSpeedIcon()
    camera = rl.Rectangle(0, 0, 275, 240)

    def run(seconds: float, limited: bool, status=UIStatus.ENGAGED, received=True, can_draw=True):
      """how visible the icon is in every frame, and the last frame's pixels"""
      sm = MagicMock()
      sm.__getitem__.return_value.curveSpeedLimited = limited
      state = MagicMock(sm=sm, status=status)
      state.received_since_started.return_value = received
      icon.set_can_draw(can_draw)
      alphas = []
      for _ in range(round(seconds * gui_app.target_fps)):
        next(frames)
        rl.clear_background(rl.BLACK)
        with patch.object(csi, 'ui_state', state):
          icon.render(camera)
        alphas.append(icon._alpha_filter.x)
      return alphas, np.flipud(np.array(rl.cpu.screen()))[..., :3].copy()

    alphas, screen = run(1, False)
    assert max(alphas) == 0 and not screen.any()

    alphas, screen = run(1, True)
    assert (np.diff(alphas) >= 0).all() and 0 < alphas[0] < 0.5 and alphas[-1] > 0.99
    scale = screen.shape[1] // gui_app.width
    rows, columns = (np.flatnonzero(screen.any(axis=(1 - axis, 2))) / scale for axis in (0, 1))
    assert rows.min() >= csi.MARGIN_Y and rows.max() < csi.MARGIN_Y + csi.SIZE
    assert columns.min() >= camera.width - csi.MARGIN_X - csi.SIZE and columns.max() < camera.width - csi.MARGIN_X

    alphas, screen = run(1, False)
    assert (np.diff(alphas) <= 0).all() and alphas[0] > 0.5 and alphas[-1] < 0.01 and not screen.any()

    for other in ({'status': UIStatus.DISENGAGED}, {'status': UIStatus.OVERRIDE}, {'received': False}, {'can_draw': False}):
      assert max(run(1, True, **other)[0]) < 0.01


def test_curve_speed_icon():
  # a window in its own process, like the other UI tests
  process = multiprocessing.get_context("spawn").Process(target=icon_checks)
  process.start()
  process.join(60)
  if process.is_alive():
    process.kill()
  assert process.exitcode == 0
