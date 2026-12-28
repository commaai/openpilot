import os
from unittest.mock import Mock, patch

from openpilot.common.test import OpenpilotTestCase


class TestBookmark(OpenpilotTestCase):
  def setup_method(self):
    # Skip auto-scaling, which opens a window to measure the display.
    os.environ["SCALE"] = "1"
    import raylib_nb as rl
    from openpilot.selfdrive.ui.mici.onroad.augmented_road_view import BookmarkIcon, ui_state
    from openpilot.system.ui.lib.application import gui_app
    from openpilot.system.ui.lib.scroll_panel2 import GuiScrollPanel2

    self.enterContext(patch.object(ui_state, "started", True))
    self.enterContext(patch.object(rl, "get_time", return_value=0.0))
    self.enterContext(patch.object(rl, "get_frame_time", return_value=1 / 60))
    self.events = self.enterContext(patch.object(gui_app, "_mouse_events", []))
    self.bookmark = Mock()
    with patch.object(gui_app, "texture"):
      self.icon = BookmarkIcon(self.bookmark)
    self.bounds = rl.Rectangle(0, 0, 536, 240)
    self.icon.set_rect(self.bounds)
    self.panel = GuiScrollPanel2()
    self.panel.set_offset(-536)

  def frame(self, *positions, press=False, release=False):
    from openpilot.system.ui.lib.application import MouseEvent, MousePos
    self.events[:] = [MouseEvent(MousePos(x, 120), 0, press and i == 0, release, not release, i * .01) for i, x in enumerate(positions)]
    # The parent lays out its children before their mouse handlers run.
    self.panel.set_enabled(not self.icon.is_swiping_left())
    offset = self.panel.update(self.bounds, 1072)
    self.icon._process_mouse_events()
    return offset

  def test_batched_bookmark(self):
    self.frame(450, press=True)
    assert self.frame(430, 400) == -536
    assert self.frame(250) == -536
    assert self.frame(250, release=True) == -536
    self.bookmark.assert_called_once_with()

  def test_press_and_drag_in_one_frame(self):
    assert self.frame(450, 430, 250, press=True) == -536
    self.frame(250, release=True)
    self.bookmark.assert_called_once_with()

  def test_right_swipe_after_jitter(self):
    self.frame(200, 198, press=True)
    assert self.frame(220, 250) > -536
    self.frame(250, release=True)
    self.bookmark.assert_not_called()

  def test_swipe_from_home(self):
    self.panel.set_offset(0)
    self.icon.set_position(536, 0)
    assert self.frame(450, 430, 250, press=True) < 0
    self.frame(250, release=True)
    self.bookmark.assert_not_called()
