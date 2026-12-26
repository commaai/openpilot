import math
import time
from collections import deque
from collections.abc import Callable

import numpy as np
import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.mici.widgets.dialog import BigDialogBase
from openpilot.selfdrive.ui.ui_state import device, ui_state
from openpilot.system.ui.lib.application import FontWeight, MousePos, gui_app
from openpilot.system.ui.widgets.label import UnifiedLabel

BLUE = rl.Color(28, 160, 255, 255)
BAR_WIDTH, BAR_GAP = 4, 4
BAR_MAX = 84  # px
BARS_PER_CHUNK = 2
CHUNK_TIME = 0.05  # seconds, micd's chunks
QUIET_DB = -80.  # below it there is no sound at all
SPEECH_DB = 22.  # speech is at least that far over the room, less of it stays small
FALL_DB = 0.1  # per chunk, after one loud sound the bars grow again


def mic_texture(height: int) -> rl.Texture:
  return gui_app.texture("icons_mici/microphone.png", round(height * 0.7), height)


def bar_decibels(data: bytes) -> list[float]:
  """How loud the parts of a microphone chunk are."""
  sound = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768
  return [max(QUIET_DB, 20 * math.log10(float(np.std(part)) + 1e-6)) for part in np.array_split(sound, BARS_PER_CHUNK)]


class Waveform:
  """Bars from the quiet of the room to the loudest speech, however far away the driver sits."""

  def __init__(self):
    self._levels: deque[float] = deque([0.] * 80, maxlen=80)
    self._chunk_time = 0.
    self._quiet: float | None = None
    self._loud = 0.

  @property
  def level(self) -> float:
    return self._levels[-1]

  def add(self, data: bytes):
    decibels = bar_decibels(data)
    if self._quiet is None:
      self._quiet, self._loud = min(decibels), min(decibels) + SPEECH_DB
    self._quiet = min(self._quiet + FALL_DB / 4, *decibels)
    self._loud = max(self._loud - FALL_DB, self._quiet + SPEECH_DB, *decibels)
    self._levels.extend(max(0., (db - self._quiet) / (self._loud - self._quiet)) ** 1.5 for db in decibels)
    self._chunk_time = rl.get_time()

  def render(self, rect: rl.Rectangle):
    # the newest bars come in at the right, and move left smoothly between two chunks
    step = BAR_WIDTH + BAR_GAP
    offset = (1 - min((rl.get_time() - self._chunk_time) / CHUNK_TIME, 1.)) * BARS_PER_CHUNK * step
    middle = rect.y + rect.height / 2
    rl.begin_scissor_mode(int(rect.x), int(rect.y), int(rect.width), int(rect.height))
    for i, level in enumerate(reversed(self._levels)):
      x = rect.x + rect.width - (i + 1) * step + offset
      if x < rect.x - step:
        break
      height = BAR_WIDTH + level * (BAR_MAX - BAR_WIDTH)
      fade = min(1., (x - rect.x + step) / 120)
      rl.draw_rectangle_rounded(rl.Rectangle(x, middle - height / 2, BAR_WIDTH, height), 1, 4, rl.Color(BLUE.r, BLUE.g, BLUE.b, int(255 * fade)))
    rl.end_scissor_mode()


class DictationDialog(BigDialogBase):
  """Listens to the driver and shows the words as they come. A pause or a tap ends it, the words go to the callback."""
  START_TIMEOUT = 15  # seconds

  def __init__(self, on_text: Callable[[str], None]):
    super().__init__()
    self._on_text = on_text
    self._session = 0
    self._show_time = 0.
    self._state = 'loading'
    self._text = ""
    self._mic_img = mic_texture(76)
    self._glow = FirstOrderFilter(0., 0.1, 1 / gui_app.target_fps)
    self._waveform = Waveform()
    self._label = UnifiedLabel("", 34, FontWeight.BOLD, rl.WHITE)

  def show_event(self):
    super().show_event()
    self._listen()

  def hide_event(self):
    super().hide_event()
    self._close()

  def _close(self):
    # the writes land in order, a remove could come before the write that it should undo
    ui_state.params.put("DictationSession", {'session': self._session, 'close': True})

  def _listen(self):
    self._text = ""
    self._waveform = Waveform()
    self._show_time = time.monotonic()
    self._session = time.monotonic_ns()
    if ui_state.started:
      self._state = 'onroad'
      return
    self._state = 'loading'
    device.set_override_interactive_timeout(30)
    ui_state.params.put("DictationSession", {'session': self._session})

  def _update_state(self):
    super()._update_state()
    if self._state not in ('loading', 'listening') or self.is_dismissing:
      return

    sm = ui_state.sm
    if ui_state.started:
      self._state = 'onroad'
      self._text = ""
      return
    if self._state == 'listening' and sm.updated['rawAudioData']:
      self._waveform.add(sm['rawAudioData'].data)
    if sm.updated['dictation'] and sm['dictation'].session == self._session:
      self._state = str(sm['dictation'].state)
      self._text = sm['dictation'].text
      if self._state == 'done':
        if len(self._text) > 0:
          text = self._text
          self.dismiss(lambda: self._on_text(text))
        else:
          self._state = 'nothing'
    elif self._state == 'loading' and time.monotonic() - self._show_time > self.START_TIMEOUT:
      self._state = 'failed'
      self._close()

  def _message(self) -> str:
    return {
      'loading': "one moment...",
      'listening': "say an address or a place",
      'nothing': "nothing heard, tap to try again",
      'failed': "voice search did not start, tap to try again",
      'onroad': "voice search only works with the car off",
    }.get(self._state, "")

  def _render(self, _):
    listening = self._state == 'listening'
    glow = self._glow.update(self._waveform.level if listening else 0.)
    x, y = self._rect.x, self._rect.y
    center = rl.Vector2(x + 76, y + 84)
    if listening:
      rl.draw_circle_v(center, 50 + 14 * glow, rl.Color(BLUE.r, BLUE.g, BLUE.b, 40))
    rl.draw_circle_v(center, 50, rl.Color(255, 255, 255, 26))
    rl.draw_texture_ex(self._mic_img, rl.Vector2(center.x - self._mic_img.width / 2, center.y - self._mic_img.height / 2), 0, 1,
                       rl.WHITE if listening or self._state == 'done' else rl.Color(255, 255, 255, 90))
    self._waveform.render(rl.Rectangle(x + 156, y + 34, self._rect.width - 156 - 20, 100))

    self._label.set_text(self._text or self._message())
    self._label.set_text_color(rl.WHITE if self._text else rl.Color(255, 255, 255, 140))
    self._label.render(rl.Rectangle(x + 26, y + 148, self._rect.width - 52, 84))

  def _handle_mouse_release(self, mouse_pos: MousePos):
    super()._handle_mouse_release(mouse_pos)
    if self.is_dismissing:
      return
    if self._state == 'listening':
      ui_state.params.put("DictationSession", {'session': self._session, 'stop': True})
    elif self._state in ('nothing', 'failed'):
      self._listen()
