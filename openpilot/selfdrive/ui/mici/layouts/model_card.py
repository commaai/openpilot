import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.modeld.parallax.heads.card import load as load_card
from openpilot.selfdrive.selfdrived.alertmanager import set_offroad_alert
from openpilot.selfdrive.ui.mici.widgets.button import BigPillButton, GreyBigButton
from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog
from openpilot.system.ui.lib.application import gui_app, TextAlignmentVertical
from openpilot.system.ui.widgets.scroller import NavScroller

ALERT = "Offroad_ParallaxModelCard"
SEEN = "ParallaxModelCardSeen"  # the last card the driver dismissed
PAGE_WIDTH = 496  # the screen width less the scroller padding
PAGE_HEIGHT = 200  # clear of the nav bar
BODY_FONT_SIZE = 26  # four lines of up to card.MAX_ITEM_CHARS fit under the title


def card_key(card: dict) -> str:
  """A version can come with the weights of the one before"""
  return f"{card['name']} {card['id']}"


def card_dismissed(params: Params, card: dict) -> bool:
  return params.get(SEEN) == card_key(card)


def update_alert(params: Params) -> None:
  """Show the new model alert until the driver dismisses this card. The card only changes with an update, so the UI checks at start"""
  card = load_card()
  set_offroad_alert(ALERT, card is not None and not card_dismissed(params, card), card["name"] if card is not None else None)


class CardPage(GreyBigButton):
  """One page of the card: a title with a few short lines under it"""
  def __init__(self, title: str, lines: list[str]):
    super().__init__(title, "\n".join(lines))
    self.set_rect(rl.Rectangle(0, 0, PAGE_WIDTH, PAGE_HEIGHT))
    self._sub_label.set_font_size(BODY_FONT_SIZE)
    self._sub_label.set_alignment_vertical(TextAlignmentVertical.TOP)


class ModelCardDialog(NavScroller):
  """What changed in the shipped model: the name, date and summary, one page per section, then a slide to dismiss the alert"""
  def __init__(self, card: dict):
    super().__init__()
    self._params = Params()
    self._card = card

    cards = [CardPage(card["name"], [card["date"], card["summary"]])]
    cards += [CardPage(section["title"], section["items"]) for section in card["sections"]]
    if not card_dismissed(self._params, card):
      dismiss_button = BigPillButton("dismiss")
      dismiss_button.set_click_callback(self._confirm_dismiss)
      cards.append(dismiss_button)
    self._scroller.add_widgets(cards)

  def _confirm_dismiss(self):
    icon = gui_app.texture("icons_mici/setup/driver_monitoring/dm_check.png", 64, 64)
    gui_app.push_widget(BigConfirmationDialog("slide to\ndismiss", icon, self._dismiss_card))

  def _dismiss_card(self):
    self._params.put(SEEN, card_key(self._card), block=True)
    set_offroad_alert(ALERT, False)
    self.dismiss()


def show_card() -> None:
  card = load_card()
  if card is not None:
    gui_app.push_widget(ModelCardDialog(card))
