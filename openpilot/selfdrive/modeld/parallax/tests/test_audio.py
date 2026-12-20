"""Microphone input: buffer rules, alert mask, and that no audio gives exactly the head without audio."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

from ..audio import NEED, STEPS, AudioBuffer
from ..heads import head as H
from ..runner import ParallaxRunner

MS = 1_000_000


def fill(buffer, start_ns, n, step_ns=50*MS, seed=0):
  rng = np.random.RandomState(seed)
  t = start_ns
  for _ in range(n):
    t += step_ns
    buffer.add_audio(t, (rng.randn(800)*2000).astype(np.int16).tobytes())
  return t


def audio_params(seed=0):
  rng = np.random.RandomState(seed)
  shapes = {'mu': (128,), 'sd': (128,), 'position': (1, 16, 32), 'embed.weight': (32, 128), 'embed.bias': (32,),
            'conv.weight': (32, 32, 3), 'conv.bias': (32,), 'key.weight': (16, 32), 'key.bias': (16,),
            'value.weight': (24, 32), 'value.bias': (24,), 'out.weight': (H.weights()['summary.1.weight'].shape[1], 24)}
  p = {f'audio.{k}': (rng.randn(*s)*.3).astype(np.float32)[None] for k, s in shapes.items()}
  p['audio.sd'] = np.abs(p['audio.sd'])+.5
  return p


class TestAudioBuffer(unittest.TestCase):
  def test_empty_and_short(self):
    b = AudioBuffer()
    self.assertFalse(b.features(10**9)[1].any())
    t = fill(b, 0, NEED//800)   # one message short of 1.6 s
    self.assertFalse(b.features(t)[1].any())
    t = fill(b, t, 2)
    mel, ok = b.features(t)
    self.assertTrue(ok.all())
    self.assertEqual(mel.shape, (STEPS, 128))
    self.assertTrue(np.isfinite(mel).all())

  def test_stale_and_gap(self):
    b = AudioBuffer()
    t = fill(b, 0, 40)
    self.assertFalse(b.features(t+200*MS)[1].any())   # micd stopped
    b = AudioBuffer()
    t = fill(b, 0, 20)
    t = fill(b, t+150*MS, 20)                          # a 200 ms gap inside the window
    self.assertFalse(b.features(t)[1].any())

  def test_alert_mask(self):
    b = AudioBuffer()
    b.add_alert(0, 0)
    t = fill(b, 0, 40)
    b.add_alert(t-500*MS, 2)                           # disengage chime 0.5 s ago
    ok = b.features(t)[1]
    self.assertFalse(ok[-1])                           # the newest steps hear the chime
    self.assertTrue(ok[0])                             # 1.5 s ago it was quiet
    b.add_alert(t+20*MS, 0)
    self.assertFalse(b.features(t+20*MS)[1][-1])       # a one-shot sound stays masked for its length


def audio_msg(t_ns, data):
  return SimpleNamespace(logMonoTime=t_ns, rawAudioData=SimpleNamespace(data=data))


def alert_msg(t_ns, sound):
  return SimpleNamespace(logMonoTime=t_ns, selfdriveState=SimpleNamespace(alertSound=SimpleNamespace(raw=sound)))


class TestAudioStep(unittest.TestCase):
  """modeld's per-frame call: bad input gives no audio for that frame and never raises."""
  def good(self, t0, n, seed=0):
    rng = np.random.RandomState(seed)
    return [audio_msg(t0+(i+1)*50*MS, (rng.randn(800)*2000).astype(np.int16).tobytes()) for i in range(n)]

  def test_good_stream(self):
    b = AudioBuffer()
    msgs = self.good(0, 40)
    out = b.step(msgs, [alert_msg(0, 0)], msgs[-1].logMonoTime)
    self.assertTrue(out[1].all())

  def test_bad_messages(self):
    logged = []
    b = AudioBuffer()
    t = 0
    for bad in (b'\x01\x02\x03', None, 'text'):
      msgs = self.good(t, 40)
      self.assertIsNotNone(b.step(msgs, [], msgs[-1].logMonoTime))
      t = msgs[-1].logMonoTime+MS
      self.assertIsNone(b.step([audio_msg(t, bad)], [], t, logged.append))
      # the buffer starts over: after 1.6 s of good audio the features are back
      again = self.good(t, 34)
      self.assertTrue(b.step(again, [], again[-1].logMonoTime)[1].all())
      t = again[-1].logMonoTime
    self.assertEqual(len(logged), 1)   # logged at most every 10 s

  def test_empty_and_backward_time(self):
    b = AudioBuffer()
    msgs = self.good(10**10, 40)
    t = msgs[-1].logMonoTime
    out = b.step(msgs+[audio_msg(t+MS, b'')], [], t+MS)
    self.assertIsNotNone(out)
    back = self.good(10**9, 40)   # the clock went backward: start over, no error
    out = b.step(back, [], back[-1].logMonoTime)
    self.assertTrue(out[1].all())

  def test_bad_alert(self):
    b = AudioBuffer()
    msgs = self.good(0, 40)
    self.assertIsNone(b.step(msgs, [SimpleNamespace(logMonoTime=0)], msgs[-1].logMonoTime))


class TestAudioHead(unittest.TestCase):
  def inputs(self):
    rng = np.random.RandomState(1)
    return [rng.randn(*s).astype(np.float32) if s not in ((4,), (6,), (8,)) else np.ones(s, bool) for s in H.SHAPES]

  def test_head_without_audio_weights(self):
    plain = {k: v for k, v in H.weights().items() if not k.startswith('audio.')}
    with patch.object(H, 'weights', lambda: plain):
      head = H.Head()
    self.assertFalse(head.has_audio)
    x = self.inputs()
    mel = np.random.RandomState(3).randn(STEPS, 128).astype(np.float32)
    np.testing.assert_array_equal(head.predict(*x, audio=(mel, np.ones(STEPS, bool))), head.predict(*x))
    self.assertIs(ParallaxRunner(heads=head).heads, head)

  def test_missing_audio_is_the_base_head(self):
    x = self.inputs()
    base = H.Head().predict(*x)
    with_audio = {**H.weights(), **audio_params()}
    with patch.object(H, 'weights', lambda: with_audio):
      head = H.Head()
    self.assertTrue(head.has_audio)
    mel = np.random.RandomState(2).randn(STEPS, 128).astype(np.float32)-8
    np.testing.assert_array_equal(head.predict(*x), base)
    np.testing.assert_array_equal(head.predict(*x, audio=(mel, np.zeros(STEPS, bool))), base)
    self.assertGreater(np.abs(head.predict(*x, audio=(mel, np.ones(STEPS, bool)))-base).max(), 0.)


if __name__ == '__main__':
  unittest.main()
