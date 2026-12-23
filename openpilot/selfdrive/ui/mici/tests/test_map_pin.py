"""The map pin is blue while the model reads the map, holds that over gaps under a second, and is grey after a longer one"""
import multiprocessing
import os


def pin_checks():
  os.environ["OFFSCREEN"] = "1"
  from unittest.mock import MagicMock, patch
  import raylib_nb as rl
  from openpilot.common.prefix import OpenpilotPrefix
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.selfdrive.ui.mici.onroad import map_pin
    from openpilot.system.ui.lib.application import gui_app
    gui_app.init_window("map pin test")
    pin = map_pin.MapPin()
    now = 100.0

    def run(seconds: float, used: bool) -> list[float]:
      nonlocal now
      weights = []
      sm = MagicMock(updated={'modelV2': True})
      sm.__getitem__.return_value.parallaxNav = used
      for _ in range(round(seconds * gui_app.target_fps)):
        now += 1 / gui_app.target_fps
        with patch.object(map_pin.ui_state, 'sm', sm), patch.object(map_pin.rl, 'get_time', return_value=now):
          pin._update_state()
        weights.append(pin._used_filter.x)
      return weights

    assert max(run(1, False)) == 0
    assert run(1, True)[-1] > 0.99
    for _ in range(3):
      assert min(run(0.9, False)) > 0.99
      run(0.1, True)
    assert run(2, False)[-1] < 0.01


def test_map_pin():
  # a window in its own process, like the other UI tests
  process = multiprocessing.get_context("spawn").Process(target=pin_checks)
  process.start()
  process.join(60)
  if process.is_alive():
    process.kill()
  assert process.exitcode == 0
