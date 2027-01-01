from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert


class TestHomeLayout(OpenpilotTestCase):
  def test_alert_count_after_dismiss(self, mocker):
    from openpilot.selfdrive.ui.layouts.home import HomeLayout, HomeLayoutState
    from openpilot.system.ui.lib.application import gui_app, MousePos
    mocker.patch.object(gui_app, "font")

    set_offroad_alert("Offroad_ExcessiveActuation", True, extra_text="longitudinal")
    home = HomeLayout()
    home.show_event()

    # closing leaves the alert active, acknowledging clears it
    for button, count in ((home.offroad_alert.dismiss_btn, 1), (home.offroad_alert.excessive_actuation_btn, 0)):
      home._set_state(HomeLayoutState.ALERTS)
      button._handle_mouse_release(MousePos(0, 0))
      assert home.current_state == HomeLayoutState.HOME
      assert home.alert_count == count
