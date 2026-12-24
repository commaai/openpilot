import tempfile

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.alertmanager import OFFROAD_ALERTS, set_offroad_alert
from openpilot.selfdrive.ui.translations import update_translations
from openpilot.selfdrive.ui.translations.potools import parse_po


class TestOffroadAlerts(OpenpilotTestCase):
  def test_catalogs_have_alerts(self, mocker):
    with tempfile.TemporaryDirectory() as tmp:
      mocker.patch.object(update_translations, "TRANSLATIONS_DIR", tmp)
      mocker.patch.object(update_translations, "POT_FILE", f"{tmp}/app.pot")
      update_translations.update_translations()
      msgids = {entry.msgid for entry in parse_po(f"{tmp}/app_de.po")[1]}

    for name, alert in OFFROAD_ALERTS.items():
      assert {alert["text"], *alert.get("extras", [])} <= msgids, name

  def test_translated(self, mocker):
    from openpilot.selfdrive.ui.widgets.offroad_alerts import OffroadAlert
    from openpilot.system.ui.lib.application import gui_app
    from openpilot.system.ui.lib.multilang import multilang
    mocker.patch.object(gui_app, "font")
    mocker.patch.object(multilang, "_translations", {
      OFFROAD_ALERTS["Offroad_ExcessiveActuation"]["text"]: "Zu starke %1.",
      "lateral": "Lenkung",
    })

    set_offroad_alert("Offroad_ExcessiveActuation", True, extra_text="lateral")
    offroad_alert = OffroadAlert()
    offroad_alert.refresh()

    assert [alert.text for alert in offroad_alert.sorted_alerts if alert.visible] == ["Zu starke Lenkung."]
