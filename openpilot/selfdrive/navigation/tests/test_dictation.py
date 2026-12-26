import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.navigation import dictationd
from openpilot.selfdrive.navigation.dictationd import CHUNK_TIME, LEAD_IN, MAX_SPEECH, NOTHING_HEARD, PAUSE, Dictation, Utterance, clean_text
from openpilot.system.manager.process_config import managed_processes
from openpilot.system.micd import SAMPLE_BUFFER

SESSION = 5


def sound(seconds, level):
  noise = np.random.default_rng(0).normal(0, level, (round(seconds / CHUNK_TIME), SAMPLE_BUFFER))
  return list(noise.astype(np.float32))


QUIET, SPEECH = 0.001, 0.1


class TestText(unittest.TestCase):
  def test_clean_text(self):
    for heard, text in (
      (" Coffee shop.", "Coffee shop"),
      (" 1600 Main Street, Springfield.", "1600 Main Street, Springfield"),
      (" [BLANK_AUDIO]", ""),
      (" (wind blowing) Airport!", "Airport"),
      (" Navigate to the airport.", "the airport"),
      (" Please take me to City Hall", "City Hall"),
      (" Find a gas station", "a gas station"),
      (" Take me to the nearest gas station.", "gas station"),
      (" Finder's Lane", "Finder's Lane"),
      (" Go to", "Go to"),
      (" Can you go to 10 Example Lane?", "10 Example Lane"),
      (" Hey comma, can you please take me to the airport? Thank you.", "the airport"),
      (" Okay, let's go to Main Street, please.", "Main Street"),
      (" I want to go to City Hall.", "City Hall"),
      (" Could you give me directions to the nearest coffee shop", "coffee shop"),
      (" Navigate me back to Springfield, thanks!", "Springfield"),
      (" I'd like to go to the beach.", "the beach"),
      (" I need a gas station.", "a gas station"),
      (" Where is the library?", "the library"),
      # names that only look like a command
      (" OK Corral", "OK Corral"),
      (" Comma Coffee", "Comma Coffee"),
      (" Let's Go Donuts", "Let's Go Donuts"),
      (" Take 5 Oil Change", "Take 5 Oil Change"),
      (" The Will Rogers Theatre", "The Will Rogers Theatre"),
      (" Route 66 Diner", "Route 66 Diner"),
      (" Get Fit Gym", "Get Fit Gym"),
      (" Thank You Bakery", "Thank You Bakery"),
      (" ...", ""),
      (" Hospital hospital, hospital hospital hosp", "Hospital hosp"),
      (" Walla Walla", "Walla Walla"),
    ):
      self.assertEqual(clean_text(heard), text)


class TestUtterance(unittest.TestCase):
  def heard(self, *parts):
    utterance = Utterance()
    for chunk in (chunk for part in parts for chunk in part):
      if not utterance.ended:
        utterance.add(chunk)
    return utterance

  def test_quiet(self):
    utterance = self.heard(sound(5, QUIET))
    self.assertFalse(utterance.started)
    self.assertLessEqual(utterance.time, LEAD_IN + 1e-6)

  def test_click(self):
    self.assertFalse(self.heard(sound(1, QUIET), sound(CHUNK_TIME, SPEECH), sound(1, QUIET)).started)

  def test_pause_ends_it(self):
    speech = (sound(1, QUIET), sound(2, SPEECH))
    self.assertFalse(self.heard(*speech, sound(PAUSE - 0.2, QUIET)).ended)
    utterance = self.heard(*speech, sound(PAUSE + 1, QUIET))
    self.assertTrue(utterance.ended)
    self.assertAlmostEqual(utterance.time, LEAD_IN + 2 + PAUSE, delta=0.2)

  def test_short_pause_goes_on(self):
    utterance = self.heard(sound(1, QUIET), sound(1, SPEECH), sound(0.5, QUIET), sound(1, SPEECH))
    self.assertTrue(utterance.started)
    self.assertFalse(utterance.ended)

  def test_max_length(self):
    self.assertAlmostEqual(self.heard(sound(1, QUIET), sound(MAX_SPEECH + 5, SPEECH)).time, MAX_SPEECH, delta=0.1)

  def test_loud_background(self):
    self.assertTrue(self.heard(sound(1, 0.02), sound(2, 0.2), sound(PAUSE + 0.5, 0.02)).ended)


class TestDictation(unittest.TestCase):
  def run_session(self, chunks, stop_after=None, close_after=None, whisper=None):
    """Plays the chunks at the speed of the clock that the code sees"""
    self.clock = 100.
    self.sent = []
    chunks = iter(chunks)
    n = 0

    def new_chunks():
      nonlocal n
      n += 1
      self.clock += CHUNK_TIME
      chunk = next(chunks, None)
      return [] if chunk is None else [chunk]

    def request(_):
      if close_after is not None and n >= close_after:
        return {'session': SESSION, 'close': True}
      return {'session': SESSION, 'stop': stop_after is not None and n >= stop_after}

    params, pm = MagicMock(), MagicMock()
    params.get.side_effect = request
    pm.send.side_effect = lambda _, msg: self.sent.append((str(msg.dictation.state), msg.dictation.text))
    self.whisper = whisper or MagicMock(return_value="coffee")
    dictation = Dictation(params, pm, None, self.whisper)
    dictation._new_chunks = new_chunks
    with patch.object(dictationd.time, 'monotonic', side_effect=lambda: self.clock), patch.object(messaging, 'drain_sock_raw'):
      dictation.run(SESSION)
    return self.sent

  def test_words_come_live(self):
    sent = self.run_session(sound(1, QUIET) + sound(2, SPEECH) + sound(3, QUIET))
    self.assertEqual(sent[0], ('loading', ''))
    self.assertIn(('listening', ''), sent)
    self.assertIn(('listening', 'coffee'), sent)
    self.assertEqual(sent[-1], ('done', 'coffee'))

  def test_quiet_is_not_read_again(self):
    self.run_session(sound(1, QUIET) + sound(2, SPEECH) + sound(3, QUIET))
    reads = [len(call.args[0]) * CHUNK_TIME / SAMPLE_BUFFER for call in self.whisper.call_args_list]
    self.assertLess(reads[-2], LEAD_IN + 2)
    self.assertGreaterEqual(reads[-1], LEAD_IN + 2 - 0.1)

  def test_tap_ends_it(self):
    self.assertEqual(self.run_session(sound(1, QUIET) + sound(9, SPEECH), stop_after=40)[-1], ('done', 'coffee'))
    self.assertLess(self.clock, 103)

  def test_nothing_heard(self):
    self.assertEqual(self.run_session(sound(20, QUIET))[-1], ('done', ''))
    self.whisper.assert_not_called()
    self.assertAlmostEqual(self.clock, 100 + NOTHING_HEARD, delta=0.3)

  def test_closed(self):
    self.assertNotIn('done', [state for state, _ in self.run_session(sound(20, SPEECH), close_after=30)])

  def test_no_microphone(self):
    with self.assertRaises(RuntimeError):
      self.run_session([])

  def test_private(self):
    self.assertFalse(SERVICE_LIST['dictation'].should_log)
    self.assertFalse(SERVICE_LIST['rawAudioData'].should_log)

  def test_only_with_the_car_off(self):
    with OpenpilotPrefix():
      params, CP = Params(), MagicMock(notCar=False)
      dictation, micd = managed_processes['dictationd'], managed_processes['micd']
      self.assertFalse(dictation.should_run(False, params, CP))
      self.assertFalse(micd.should_run(False, params, CP))
      params.put("DictationSession", {'session': SESSION}, block=True)
      self.assertTrue(dictation.should_run(False, params, CP))
      self.assertTrue(micd.should_run(False, params, CP))
      self.assertFalse(dictation.should_run(True, params, CP))
      params.put("DictationSession", {'session': SESSION, 'close': True}, block=True)
      self.assertFalse(dictation.should_run(False, params, CP))
      self.assertFalse(micd.should_run(False, params, CP))


if __name__ == "__main__":
  unittest.main()
