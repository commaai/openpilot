import threading
from collections.abc import Callable

import numpy as np
import raylib_nb as rl

from openpilot.common import qrcode
from openpilot.selfdrive.ui.onroad.cameraview import CameraView
from openpilot.system.ui.lib.application import FontWeight, TextAlignment, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.widgets.label import gui_label
from openpilot.system.ui.widgets.nav_widget import NavWidget


class QRScannerDialog[T](NavWidget):
  """Full screen camera view that decodes QR codes until `parse` accepts one, then dismisses and
  hands the parsed value to `on_qr_detected`. Swipe down to cancel.

  The camera view is passed in: the onroad UI uses its cabin camera view, apps without openpilot's
  UI state (AGNOS setup) a plain CameraView(follow_onroad=False)."""
  SCAN_INTERVAL_S = 0.25
  INVALID_CODE_DURATION_S = 1.0

  def __init__(self, camera_view: CameraView, parse: Callable[[str], T | None], on_qr_detected: Callable[[T], None],
               hint: str, invalid_hint: str):
    super().__init__()
    self._camera_view = camera_view
    self._parse = parse
    self._on_qr_detected = on_qr_detected
    self._hint = hint
    self._invalid_hint = invalid_hint
    self._detected = False
    self._last_scan_time = 0.0
    self._invalid_code_until = 0.0
    self._scan_thread: threading.Thread | None = None
    self._scan_result: str | None = None
    self._scan_generation = 0  # scans started before the last show_event are stale
    self.set_rect(rl.Rectangle(0, 0, gui_app.width, gui_app.height))

  def show_event(self):
    super().show_event()
    self._detected = False
    self._invalid_code_until = 0.0
    self._last_scan_time = 0.0
    # neither show nor scan the frame left over from the last time the scanner was open
    self._camera_view.discard_frames()
    self._scan_generation += 1
    self._scan_thread = None
    self._scan_result = None

  def __del__(self):
    self._camera_view.close()

  def _update_state(self):
    super()._update_state()

    now = rl.get_time()
    if self._detected or not self._camera_view.frame or now < self._invalid_code_until:
      return

    if self._scan_thread is not None:
      if self._scan_thread.is_alive():
        return
      self._scan_thread = None
      data, self._scan_result = self._scan_result, None
      if data is not None:
        value = self._parse(data)
        if value is None:
          self._invalid_code_until = now + self.INVALID_CODE_DURATION_S
          self._last_scan_time = self._invalid_code_until
        else:
          self._detected = True
          self.dismiss(lambda: self._on_qr_detected(value))
        return

    if now - self._last_scan_time < self.SCAN_INTERVAL_S:
      return
    self._last_scan_time = now

    frame = self._camera_view.frame
    y = np.frombuffer(frame.data, dtype=np.uint8, count=frame.height * frame.stride).reshape(frame.height, frame.stride)
    gray = y[:, :frame.width].copy()  # the vision buffer is recycled under the scan thread
    self._scan_thread = threading.Thread(target=self._scan, args=(gray, self._scan_generation), daemon=True)
    self._scan_thread.start()

  def _scan(self, gray: np.ndarray, generation: int):
    result = qrcode.decode(gray)
    if generation == self._scan_generation:
      self._scan_result = result

  def _render(self, rect):
    rl.begin_scissor_mode(int(rect.x), int(rect.y), int(rect.width), int(rect.height))
    self._camera_view._render(rect)

    if not self._camera_view.frame:
      gui_label(rect, tr("camera starting"), font_size=54, font_weight=FontWeight.BOLD,
                alignment=TextAlignment.CENTER)
    else:
      label_y = rect.y + rect.height * 3 / 4
      label_rect = rl.Rectangle(rect.x, label_y + (rect.height - label_y) / 2 - 20, rect.width, 40)
      text = self._invalid_hint if rl.get_time() < self._invalid_code_until else self._hint
      gui_label(label_rect, text, font_size=32, font_weight=FontWeight.MEDIUM,
                alignment=TextAlignment.CENTER,
                color=rl.Color(255, 255, 255, int(255 * 0.9)))

    rl.end_scissor_mode()
