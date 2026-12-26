"""The new model alert shows until the driver slides to dismiss the card. Opening the card or backing out of the slider keeps it,
and a new version brings it back. The card is a few pages, each with all its text on the screen."""
import multiprocessing
import os


def card_checks():
  # the UI modules load raylib, keep that out of the test process
  os.environ["OFFSCREEN"] = "1"
  # no auto scale: after its probe window, the test window often crashes at init in a spawned process
  os.environ["SCALE"] = "1.0"
  import raylib_nb as rl
  from openpilot.common.params import Params
  from openpilot.common.prefix import OpenpilotPrefix
  rl.set_config_flags(rl.ConfigFlags.FLAG_WINDOW_HIDDEN)
  with OpenpilotPrefix():
    from openpilot.system.ui.lib.application import gui_app
    from openpilot.system.ui.widgets.scroller import NavScroller
    from openpilot.selfdrive.modeld.parallax.heads.card import MAX_ITEM_CHARS, MAX_ITEMS, load as load_card
    from openpilot.selfdrive.ui.mici.layouts import model_card
    from openpilot.selfdrive.ui.mici.widgets.button import BigPillButton
    from openpilot.selfdrive.ui.mici.widgets.dialog import BigConfirmationDialog

    gui_app.init_window("model card test")
    frames = gui_app.render()
    params = Params()
    card = load_card()

    def step(n=120):
      for _ in range(n):
        next(frames)

    def alert_shown() -> bool:
      return params.get(model_card.ALERT) is not None

    # a new card shows the alert with its name
    model_card.update_alert(params)
    assert params.get(model_card.ALERT)["extra"] == card["name"]

    base = NavScroller()
    gui_app.push_widget(base)
    model_card.show_card()
    step()
    dialog = gui_app._nav_stack[-1]
    assert isinstance(dialog, model_card.ModelCardDialog)
    assert alert_shown(), "opening the card keeps the alert"

    # one page for the summary, one per section, then dismiss: at most 5 pages
    pages = dialog._scroller.items
    assert len(pages) == len(card["sections"]) + 2 <= 5
    # every page shows all its text, also a full page of the longest lines, and each section line is one line on the screen
    longest = "Launches sooner (101 ms, was 3720)"
    assert len(longest) == MAX_ITEM_CHARS
    for page in pages[:-1] + [model_card.CardPage("watch for", [longest] * MAX_ITEMS)]:
      text_height = page._label.get_content_height(page._title_width_hint()) + page._sub_label.get_content_height(page._subtitle_width_hint())
      assert text_height <= page.rect.height - 2 * page.LABEL_VERTICAL_PADDING
    one_line = model_card.CardPage("", ["x"])._sub_label.get_content_height(pages[0]._subtitle_width_hint())
    for item in [item for section in card["sections"] for item in section["items"]] + [longest]:
      assert model_card.CardPage("", [item])._sub_label.get_content_height(pages[0]._subtitle_width_hint()) == one_line, item

    # the last card opens the stock slider; backing out keeps the alert
    dismiss_button = dialog._scroller.items[-1]
    assert isinstance(dismiss_button, BigPillButton)
    dismiss_button._click_callback()
    confirm = gui_app._nav_stack[-1]
    assert isinstance(confirm, BigConfirmationDialog)
    confirm.dismiss()
    step()
    assert gui_app._nav_stack[-1] is dialog
    assert alert_shown() and params.get(model_card.SEEN) is None, "backing out of the slider keeps the alert"

    # a completed slide dismisses the alert and closes the card
    dismiss_button._click_callback()
    gui_app._nav_stack[-1]._slider._on_confirm()
    step(240)
    assert gui_app._nav_stack[-1] is base
    assert not alert_shown() and params.get(model_card.SEEN) == model_card.card_key(card)

    # the next start keeps it dismissed, and the card opens again without the dismiss button
    model_card.update_alert(params)
    assert not alert_shown()
    model_card.show_card()
    step()
    assert not any(isinstance(item, BigPillButton) for item in gui_app._nav_stack[-1]._scroller.items)

    # a new version brings the alert back, also with the same weights
    params.put(model_card.SEEN, f"V0 {card['id']}", block=True)
    model_card.update_alert(params)
    assert alert_shown()

    # no card: no alert, nothing opens
    model_card.load_card = lambda: None
    model_card.update_alert(params)
    assert not alert_shown()
    depth = len(gui_app._nav_stack)
    model_card.show_card()
    assert len(gui_app._nav_stack) == depth
    gui_app.close()


def test_model_card_alert():
  process = multiprocessing.get_context("spawn").Process(target=card_checks)
  process.start()
  process.join(120)
  assert process.exitcode == 0
