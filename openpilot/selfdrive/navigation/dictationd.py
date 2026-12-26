#!/usr/bin/env python3
"""Speech to text for the place search, on the device's own processor.
The sound and the words stay in memory: they never go into a file or a log."""
import ctypes
import os
import re
import signal
import time
from pathlib import Path

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.swaglog import cloudlog
from openpilot.system.micd import SAMPLE_BUFFER, SAMPLE_RATE

WHISPER_DIR = Path(__file__).parent / 'whisper'
LIBRARY = WHISPER_DIR / 'libwhisper_voice.so'
MODEL = WHISPER_DIR / 'ggml-base.en-q8_0.bin'
CORES = [4, 6, 7]  # the big ones without the UI's

CHUNK_TIME = SAMPLE_BUFFER / SAMPLE_RATE
START_CHUNKS = 3  # loud chunks out of the last 5 that start the speech
LEAD_IN = 0.8  # seconds kept from before the speech
PAUSE = 1.2  # seconds of quiet that end it
MAX_SPEECH = 12.  # seconds
NOTHING_HEARD = 7.  # seconds without speech
UPDATE_PERIOD = 0.5  # seconds of new sound before the words are read again
MIC_TIMEOUT = 8.  # seconds, micd starts together with this process

ENCODER_RATE = 50  # whisper's sound steps per second
ENCODER_MARGIN = 256  # steps of quiet after the sound, it makes words up with less
ENCODER_MAX = 1500

PR_SET_DUMPABLE = 4

# people talk to it like to a voice assistant: "hey comma, can you please take me to ...", "I need some gas, thanks"
COMMAND = re.compile(r"""^
  ((hey|hi|hello|ok|okay|um|uh|so|well|alright|all\ right|yeah|yes|and|then|now)\b[ ,.!]*
   ((comma|siri|google|alexa|tesla|openpilot|open\ pilot)\b[ ,.!]*)?
   |(comma|siri|google|alexa|tesla|openpilot|open\ pilot)\b[ ,.!]+)*
  (please[ ,]+)?
  ((can|could|will|would)\ (you|we|i)\ ((please|just|maybe)\ )*
   |(i\ (want|need|would\ like|have)|i'd\ like|i\ wanna|i\ gotta|we\ (want|need|have))(\ you)?\ (to\ )?(please\ )?
   |let's\ |let\ us\ |i'm\ (going\ to\ |gonna\ )|we're\ (going\ to\ |gonna\ ))?
  ((((start|set|get|give|show)(\ (me|us|a|the|up))*\ )?(navigation|navigate|directions?|a\ route|route)(\ (me|us))?
    |(take|bring|drive|get|route)(\ (me|us))?|go|head|drive\ over|travel)(\ (over|back))?\ to
   |(search|look)\ (for|up)|find(\ (me|us))?|show\ (me|us)|where\ is|where's)\ """, re.IGNORECASE | re.VERBOSE)
WANT = re.compile(r"^((i|we) (want|need)|i'd like|i would like) (?!to )", re.IGNORECASE)
THANKS = re.compile(r"[ ,.!]+(please|thanks|thank you|thank you very much|for me)$", re.IGNORECASE)
NEAREST = re.compile(r"^(the |a |an )?(nearest|closest) ", re.IGNORECASE)  # the search does that by itself
REPEATS = re.compile(r"\b(.{2,60}?)([ ,.]+\1\b){2,}", re.IGNORECASE)  # whisper hangs on a word sometimes


def clean_text(text: str) -> str:
  """Only what goes into the search: no sound notes like [BLANK_AUDIO], no full stop, no "navigate to the nearest"."""
  text = re.sub(r"\[.*?\]|\(.*?\)", " ", text)
  text = REPEATS.sub(r'\1', ' '.join(text.split())).strip(' .,?!-')
  while (shorter := THANKS.sub('', text)) != text:
    text = shorter
  return NEAREST.sub('', WANT.sub('', COMMAND.sub('', text.strip(' .,?!-'))))


class Whisper:
  def __init__(self, library: Path = LIBRARY, model: Path = MODEL):
    self._lib = ctypes.CDLL(str(library))
    self._lib.voice_open.restype = ctypes.c_void_p
    self._lib.voice_text.restype = ctypes.c_char_p
    self._lib.voice_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    set_core_affinity(CORES[:1])  # its other threads get the other cores
    self._model = self._lib.voice_open(str(model).encode(), (ctypes.c_int * len(CORES))(*CORES), len(CORES))
    if self._model is None:
      raise RuntimeError("no whisper model")

  def __call__(self, sound: np.ndarray) -> str:
    samples = np.ascontiguousarray(sound, dtype=np.float32)
    steps = min(int(len(samples) / SAMPLE_RATE * ENCODER_RATE) + ENCODER_MARGIN, ENCODER_MAX)
    text = self._lib.voice_text(self._model, samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), len(samples), steps, None)
    if text is None:
      raise RuntimeError("whisper failed")
    return clean_text(text.decode(errors='ignore'))


class Utterance:
  """Finds the start and the end of the speech by its loudness over the quietest moments."""

  def __init__(self):
    self.chunks: list[np.ndarray] = []
    self.loud: list[bool] = []
    self.started = False
    self._floor = float('inf')
    self._last_sample = 0.

  def add(self, chunk: np.ndarray):
    # the difference between samples has little of the low rumble of a car or a fan
    level = float(np.sqrt(np.mean(np.diff(chunk, prepend=self._last_sample) ** 2))) + 1e-5
    self._last_sample = chunk[-1]
    self._floor = min(level, self._floor * 1.01)
    self.chunks.append(chunk)
    self.loud.append(level > 2.5 * self._floor)
    if not self.started:
      self.started = sum(self.loud[-5:]) >= START_CHUNKS
    if not self.started:
      keep = round(LEAD_IN / CHUNK_TIME)
      self.chunks, self.loud = self.chunks[-keep:], self.loud[-keep:]

  @property
  def quiet_time(self) -> float:
    return (self.loud[::-1].index(True) if True in self.loud else len(self.loud)) * CHUNK_TIME

  @property
  def time(self) -> float:
    return len(self.chunks) * CHUNK_TIME

  @property
  def ended(self) -> bool:
    return self.started and (self.quiet_time >= PAUSE or self.time >= MAX_SPEECH)

  @property
  def sound(self) -> np.ndarray:
    return np.concatenate(self.chunks)


class Dictation:
  def __init__(self, params, pm, sock, whisper):
    self._params = params
    self._pm = pm
    self._sock = sock
    self._whisper = whisper

  def send(self, session: int, state: str, text: str = ''):
    msg = messaging.new_message('dictation', valid=True)
    msg.dictation.session = session
    msg.dictation.state = state
    msg.dictation.text = text
    self._pm.send('dictation', msg)

  def _new_chunks(self) -> list[np.ndarray]:
    msgs = messaging.drain_sock(self._sock, wait_for_one=True)
    return [np.frombuffer(m.rawAudioData.data, dtype=np.int16).astype(np.float32) / 32768 for m in msgs if len(m.rawAudioData.data) > 0]

  def run(self, session: int):
    """One search: from the first sound to the pause after the last word."""
    self.send(session, 'loading')
    if self._whisper is None:
      self._whisper = Whisper()
    messaging.drain_sock_raw(self._sock)  # nothing from before the driver was told to speak
    utterance = Utterance()
    text, read_time = '', 0.
    start = last_sound = None
    begin = time.monotonic()

    while True:
      request = self._params.get("DictationSession") or {}
      if request.get('session') != session or request.get('close', False):
        return

      chunks = self._new_chunks()
      now = time.monotonic()
      if len(chunks) > 0:
        start = start or now
        last_sound = now
      elif now - (last_sound or begin) > MIC_TIMEOUT:
        raise RuntimeError("no sound from micd")
      for chunk in chunks:
        if not utterance.ended:
          utterance.add(chunk)

      nothing = not utterance.started and start is not None and now - start > NOTHING_HEARD
      done = utterance.ended or request.get('stop', False) or nothing
      # the words are final already when all that came after them is quiet
      spoken = utterance.time - utterance.quiet_time
      if utterance.started and spoken > read_time and (done or utterance.time - read_time >= UPDATE_PERIOD):
        read_time = utterance.time
        text = self._whisper(utterance.sound)
      if done:
        self.send(session, 'done', text)
        return
      if start is not None:
        self.send(session, 'listening', text)


def main():
  signal.signal(signal.SIGINT, signal.SIG_DFL)  # stop at once when the car starts, also in the middle of a read
  ctypes.CDLL(None).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)  # a crash report would have the sound and the words
  os.nice(10)
  params = Params()
  pm = messaging.PubMaster(['dictation'])
  dictation = Dictation(params, pm, messaging.sub_sock('rawAudioData', conflate=False, timeout=100), None)
  last_session = None

  while True:
    session = (params.get("DictationSession") or {}).get('session')
    if session is None or session == last_session:
      if session is not None:
        # it's over: the manager stops micd and us, the microphone is only on while the driver speaks
        params.remove("DictationSession")
      time.sleep(0.05)
      continue
    last_session = session
    try:
      dictation.run(session)
    except Exception as e:  # only its kind goes into the log
      cloudlog.error(f"dictation failed, {type(e).__name__}")
      dictation.send(session, 'failed')


if __name__ == "__main__":
  main()
