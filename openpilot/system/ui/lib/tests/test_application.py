from openpilot.common.test import OpenpilotTestCase


class TestFontFallback(OpenpilotTestCase):
  def test_unifont_is_kept(self, mocker):
    from openpilot.system.ui.lib.application import FontWeight, font_fallback, gui_app
    from openpilot.system.ui.lib.multilang import multilang
    mocker.patch.object(multilang, "_language", "th")
    mocker.patch.object(gui_app, "_fonts", {weight: mocker.MagicMock() for weight in FontWeight})
    fallback = mocker.patch.object(gui_app, "fallback_font").return_value

    unifont = gui_app.font(FontWeight.UNIFONT)
    assert font_fallback(unifont) is unifont
    assert font_fallback(gui_app.font(FontWeight.NORMAL)) is fallback
