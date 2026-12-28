"""The model request alerts look like "Blinker seen": same text size, place, icon size and flash. Only their icon is hollow."""
import multiprocessing
import os


def look_checks():
  os.environ["OFFSCREEN"] = "1"
  os.environ["SCALE"] = "1.0"
  import numpy as np
  import raylib_nb as rl
  from openpilot.cereal import log
  from openpilot.common.hardware import HARDWARE
  from openpilot.common.prefix import OpenpilotPrefix
  HARDWARE.get_device_type = lambda: "mici"
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.selfdrive.selfdrived.events import ET, EVENTS
    from openpilot.selfdrive.ui.mici.onroad import SIDE_PANEL_WIDTH
    from openpilot.selfdrive.ui.mici.onroad.alert_renderer import AlertRenderer
    from openpilot.selfdrive.ui.onroad.alert_renderer import Alert
    from openpilot.system.ui.lib.application import gui_app

    gui_app.init_window("request alerts test")
    frames = gui_app.render()
    rect = rl.Rectangle(SIDE_PANEL_WIDTH, 0, gui_app.width - SIDE_PANEL_WIDTH, gui_app.height)

    def look(name: str, event_type: str = ET.WARNING):
      event = EVENTS[getattr(log.OnroadEvent.EventName, name)][event_type]
      alert = Alert(text1=event.alert_text_1, text2=event.alert_text_2, alert_type=f"{name}/{event_type}")
      renderer = AlertRenderer(alert_source=lambda: alert)
      renderer._alert_y_filter.x, renderer._alpha_filter.x = 0, 1
      next(frames)
      renderer.render(rect)
      label = renderer._alert_text1_label
      icon = renderer._icon_helper(alert).icon
      place = (icon.side, icon.margin_x, icon.margin_y, icon.texture.width, icon.texture.height)

      # the icon alone, just after a flash and later: the filled and hollow icons fade the same way
      brightness = []
      for alpha in (255 * 2, 60):
        renderer._turn_signal_timer = float("inf")
        renderer._turn_signal_alpha_filter.x = alpha
        next(frames)
        rl.clear_background(rl.BLACK)
        renderer._draw_icons(renderer._icon_helper(alert))
        pixels = np.flipud(np.array(rl.cpu.screen()))[..., :3].astype(int)
        brightness.append(int(pixels.max()))
        if alpha > 255:
          ys, xs = np.nonzero(pixels[..., 1] > 100)
          box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
          middle = pixels[(box[1] + box[3]) // 2, (box[0] + box[2]) // 2]
          color = pixels[pixels[..., 1] > 200].mean(axis=0)
      return (label._font_size, label.get_content_height(int(renderer._icon_helper(alert).text_rect.width)), place), box, brightness, middle, color

    for side in ("Left", "Right"):
      seen, request = look(f"parallaxBlinker{side}"), look(f"modelRequest{side}Blinker", ET.PERMANENT)
      assert seen[:2] == request[:2], (seen, request)
    reverse = look("modelRequestReverse", ET.PERMANENT)
    drive = look("modelRequestDrive", ET.PERMANENT)
    assert reverse[0] == drive[0] == look("parallaxBlinkerLeft")[0]
    assert reverse[1] == drive[1]
    for _, _, brightness, _, color in (request, reverse, drive):
      assert brightness[1] < brightness[0] / 2, brightness
      assert color[1] > 200 and color[0] < 100, color
    assert request[3].max() < 60, f"not hollow: {request[3]}"
    assert seen[3][1] > 200


def test_requests_look_like_blinker_seen():
  # a window in its own process, like the other UI tests
  process = multiprocessing.get_context("spawn").Process(target=look_checks)
  process.start()
  process.join(60)
  if process.is_alive():
    process.kill()
  assert process.exitcode == 0
