"""The model's horn guess on the road view: one line at the top right of the camera, shown only with the 'horn guess' setting on
(param ParallaxHorn) and a model that has a horn output (modelV2.modelRequests.hornProbs). It never honks."""
import math

import raylib_nb as rl
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

SHOWN = ((0., "now"), (2., "2s"), (4., "4s"))  # the horizons on the line, s
FONT_SIZE = 30
# at or above this at any shown horizon the line is bright. Honks are rare (about one per 8 h of fleet driving): a calibrated head
# gives well under 1% almost all the time, so the line shows tenths of a percent and a few percent is already high
HIGH_PROB = 0.05
PAD = 10
BALL_WIDTH = 52  # the confidence ball's column at the right edge of the camera view


def horn_text(t, probs) -> tuple[str, float] | None:
  """('horn now 3% · 2s 12% · 4s 20%', the highest shown probability) from modelRequests t / hornProbs, or None when the lists are
  empty or do not match"""
  t, probs = list(t), list(probs)
  if len(probs) == 0 or len(t) != len(probs):
    return None
  parts, high = [], 0.
  for horizon, label in SHOWN:
    for h, p in zip(t, probs, strict=True):
      if abs(h - horizon) < 1e-3 and math.isfinite(p):
        parts.append(f"{label} {100 * p:.1f}%" if p < 0.1 else f"{label} {round(100 * p)}%")
        high = max(high, p)
  return ("horn " + " · ".join(parts), high) if parts else None


class HornIndicator(Widget):
  def __init__(self):
    super().__init__()
    self._font = gui_app.font(FontWeight.MEDIUM)
    self._text: tuple[str, float] | None = None

  def _update_state(self):
    self._text = None
    if ui_state.parallax_horn and ui_state.started and ui_state.received_since_started('modelV2'):
      requests = ui_state.sm['modelV2'].modelRequests
      self._text = horn_text(requests.t, requests.hornProbs)

  def _render(self, rect: rl.Rectangle):
    if self._text is None:
      return
    text, high = self._text
    size = measure_text_cached(self._font, text, FONT_SIZE)
    pos = rl.Vector2(rect.x + rect.width - BALL_WIDTH - size.x - PAD, rect.y + PAD)
    rl.draw_rectangle_rounded(rl.Rectangle(pos.x - PAD, pos.y - PAD / 2, size.x + 2 * PAD, size.y + PAD), 0.5, 8, rl.Color(0, 0, 0, 110))
    alpha = 0.95 if high >= HIGH_PROB else 0.65
    rl.draw_text_ex(self._font, text, pos, FONT_SIZE, 0, rl.Color(255, 255, 255, round(255 * alpha)))
