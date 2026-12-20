from openpilot.common.params import Params
from openpilot.selfdrive.modeld.parallax.heads.card import load as load_card
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
from openpilot.selfdrive.ui.mici.widgets.button import BigPillButton, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog, description_cards
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.widgets.scroller import NavScroller

ALERT = "Offroad_ParallaxModelCard"
SEEN = "ParallaxModelCardSeen"  # id of the last card the driver dismissed


def card_dismissed(params: Params, card: dict) -> bool:
  return params.get(SEEN) == card["id"]


def update_alert(params: Params) -> None:
  """Show the new model alert until the driver dismisses this card. The card only changes with an update, so the UI checks at start"""
  card = load_card()
  set_offroad_alert(ALERT, card is not None and not card_dismissed(params, card), card["name"] if card is not None else None)


class ModelCardDialog(NavScroller):
  """What changed in the shipped model: the name and date, the summary and one card per item, then a slide to dismiss the alert"""
  def __init__(self, card: dict):
    super().__init__()
    self._params = Params()
    self._card = card

    cards = [GreyBigButton(card["name"], f"new model\n{card['date']}", gui_app.texture("icons_mici/setup/green_info.png", 64, 64))]
    cards += description_cards(card["summary"])
    for section in card["sections"]:
      cards += description_cards("\n".join(section["items"]), section["title"])
    if not card_dismissed(self._params, card):
      dismiss_button = BigPillButton("dismiss")
      dismiss_button.set_click_callback(self._confirm_dismiss)
      cards.append(dismiss_button)
    self._scroller.add_widgets(cards)

  def _confirm_dismiss(self):
    icon = gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 64, 64)
    gui_app.push_widget(BigConfirmationDialog("slide to\ndismiss", icon, self._dismiss_card))

  def _dismiss_card(self):
    self._params.put(SEEN, self._card["id"], block=True)
    set_offroad_alert(ALERT, False)
    self.dismiss()


def show_card() -> None:
  card = load_card()
  if card is not None:
    gui_app.push_widget(ModelCardDialog(card))
