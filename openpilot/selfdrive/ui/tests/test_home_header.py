from openpilot.common.test import OpenpilotTestCase


class TestHomeHeader(OpenpilotTestCase):
  def test_buttons_fit_text(self, mocker):
    from openpilot.selfdrive.ui.layouts import home
    mocker.patch.object(home.gui_app, "font")
    layout = home.HomeLayout()
    layout.update_available, layout.alert_count = True, 1

    mocker.patch.object(home, "rl")
    mocker.patch.object(home, "gui_label")
    mocker.patch.object(home, "measure_text_cached", return_value=mocker.Mock(x=400, y=40))
    layout._render_header()

    assert layout.update_notif_rect.width > 400
    assert layout.alert_notif_rect.width > 400
    assert layout.alert_notif_rect.x > layout.update_notif_rect.x + layout.update_notif_rect.width
