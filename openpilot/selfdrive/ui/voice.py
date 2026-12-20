#!/usr/bin/env python3
"""Voice clips for the driver, played by soundd below the alert sounds.

A request is the VoiceRequest param: {"id": str, "path": str, "plays": int}. The path is a mono 16-bit 48 kHz WAV.
soundd plays the clip at once, again 1 min after the first play ends and again 5 min after the second play ends.
A new request id replaces the old request. VoiceAck set to the request id stops the plays.
An alert sound always wins: it cuts the clip, and the cut play starts again from the start after the alert sounds
are quiet for POSTPONE_S. soundd writes its progress to VoiceStatus.

Command line (on the device, over ssh):
  voice.py say CLIP.wav [--id ID] [--plays N]    request a clip
  voice.py ack                                   stop the plays of the current request
  voice.py ask CLIP.wav --id ID [--seconds S]    play the question and a start beep, record the answer from the
                                                 microphone (rawAudioData from micd), then play an end beep
"""
import argparse
import os
import time
import wave

import numpy as np

from openpilot.cereal import messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

VOICE_DIR = "/data/parallax_voice"
ANSWER_DIR = os.path.join(VOICE_DIR, "answers")
NEW_MODEL_READY_WAV = os.path.join(BASEDIR, "openpilot/selfdrive/assets/sounds/new_model_ready.wav")

SAMPLE_RATE = 48000
REPEAT_GAPS = (60., 300.)  # seconds from the end of play 1 to play 2, and from the end of play 2 to play 3
MAX_PLAYS = len(REPEAT_GAPS) + 1
POSTPONE_TIME = 1.0  # seconds of no alert sound before a clip starts
MAX_CLIP_TIME = 40.
PARAMS_PERIOD = 1.0  # seconds between param reads in soundd
FINAL_STATES = ("done", "acked", "error")

BEEP_AMPLITUDE = 0.5
START_BEEP = ((1000., 0.12), (0., 0.06), (1000., 0.12))  # (frequency Hz, seconds), 0 Hz is silence
END_BEEP = ((500., 0.35),)
ANSWER_START_DELAY = 0.3  # seconds after the start beep, so that the beep is not in the answer
MIC_TIMEOUT = 3.
PLAY_TIMEOUT = 300.


def load_clip(path: str) -> np.ndarray:
  with wave.open(path, 'r') as wavefile:
    if wavefile.getnchannels() != 1 or wavefile.getsampwidth() != 2 or wavefile.getframerate() != SAMPLE_RATE:
      raise ValueError(f"clip must be mono 16-bit {SAMPLE_RATE} Hz")
    if wavefile.getnframes() > MAX_CLIP_TIME * SAMPLE_RATE:
      raise ValueError(f"clip is longer than {MAX_CLIP_TIME} s")
    return np.frombuffer(wavefile.readframes(wavefile.getnframes()), dtype=np.int16).astype(np.float32) / (2**16/2)


def write_wav(path: str, samples: np.ndarray, sample_rate: int) -> None:
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with wave.open(path, 'w') as wavefile:
    wavefile.setnchannels(1)
    wavefile.setsampwidth(2)
    wavefile.setframerate(sample_rate)
    wavefile.writeframes((np.clip(samples, -1., 1.) * 32767).astype(np.int16).tobytes())


def tones(parts) -> np.ndarray:
  out = []
  for frequency, duration in parts:
    t = np.arange(int(duration * SAMPLE_RATE)) / SAMPLE_RATE
    tone = BEEP_AMPLITUDE * np.sin(2 * np.pi * frequency * t)
    fade = np.minimum(1., np.minimum(t, duration - t) / 0.005)  # 5 ms fade in and out to stop clicks
    out.append((tone * fade).astype(np.float32))
  return np.concatenate(out)


class VoicePlayer:
  """Request state and play schedule. update() runs in the soundd loop, get_frames() in the audio callback."""

  def __init__(self):
    self.request_id: str | None = None
    self.clip: np.ndarray | None = None
    self.plays = 0
    self.plays_done = 0
    self.next_play_time: float | None = None  # None when no play is due
    self.playing: np.ndarray | None = None  # set while a play is in progress; the audio callback reads it
    self.frame = 0
    self.quiet_since: float | None = 0.
    self.state = "idle"
    self.last_params_time = -PARAMS_PERIOD

  @property
  def active(self) -> bool:
    return self.playing is not None

  def set_request(self, request_id: str, clip: np.ndarray, plays: int, now: float) -> None:
    self.playing = None
    self.request_id = request_id
    self.clip = clip
    self.plays = int(np.clip(plays, 1, MAX_PLAYS))
    self.plays_done = 0
    self.next_play_time = now
    self.state = "waiting"

  def stop(self, state: str) -> None:
    self.playing = None
    self.next_play_time = None
    self.state = state

  def update(self, now: float, alert_active: bool) -> bool:
    """Start, cut and finish plays. Returns True when the state changes."""
    if alert_active:
      self.quiet_since = None
      if self.playing is not None:
        self.playing = None
        self.next_play_time = now
        self.state = "cut"
        return True
      return False

    if self.quiet_since is None:
      self.quiet_since = now

    if self.playing is not None:
      if self.frame < len(self.playing):
        return False
      self.playing = None
      self.plays_done += 1
      if self.plays_done >= self.plays:
        self.stop("done")
      else:
        self.next_play_time = now + REPEAT_GAPS[self.plays_done - 1]
        self.state = "waiting"
      return True

    if self.next_play_time is not None and now >= self.next_play_time and now - self.quiet_since >= POSTPONE_TIME:
      self.frame = 0
      self.playing = self.clip
      self.state = "playing"
      return True
    return False

  def get_frames(self, frames: int) -> np.ndarray | None:
    clip = self.playing
    if clip is None:
      return None
    start = self.frame
    chunk = clip[start:start + frames]
    out = np.zeros(frames, dtype=np.float32)
    out[:len(chunk)] = chunk
    self.frame = start + len(chunk)
    return out

  def status(self) -> dict:
    return {"id": self.request_id or "", "state": self.state, "plays": self.plays_done}

  def read_params(self, params: Params, now: float) -> None:
    """Take a new request or an ack from the params. A request that VoiceStatus shows as finished is not played again."""
    request = params.get("VoiceRequest")
    if isinstance(request, dict) and request.get("id") and request["id"] != self.request_id:
      status = params.get("VoiceStatus")
      if self.request_id is None and isinstance(status, dict) and status.get("id") == request["id"] and status.get("state") in FINAL_STATES:
        self.request_id = request["id"]
        self.state = status["state"]
      else:
        try:
          self.set_request(request["id"], load_clip(request["path"]), request.get("plays", MAX_PLAYS), now)
        except Exception as e:
          self.request_id = request["id"]
          self.stop("error")
          cloudlog.error(f"voice request {request['id']} failed: {e}")
        cloudlog.event("voice request", id=request["id"], state=self.state)
        params.put("VoiceStatus", self.status())

    if self.request_id is not None and self.state not in FINAL_STATES and params.get("VoiceAck") == self.request_id:
      self.stop("acked")
      cloudlog.event("voice ack", id=self.request_id)
      params.put("VoiceStatus", self.status())

  def step(self, params: Params, now: float, alert_active: bool) -> None:
    """One soundd loop step: read the params once per PARAMS_PERIOD, then update the play state."""
    if now - self.last_params_time >= PARAMS_PERIOD:
      self.last_params_time = now
      self.read_params(params, now)
    if self.update(now, alert_active):
      cloudlog.event("voice " + self.state, id=self.request_id, plays=self.plays_done)
      params.put("VoiceStatus", self.status())


def request_new_model_ready(params: Params, commit: str) -> None:
  """Called by updated when an update is ready to install. Each update commit is told one time."""
  if params.get("VoiceUpdateTold") == commit:
    return
  params.put("VoiceRequest", {"id": f"update-{commit[:12]}", "path": NEW_MODEL_READY_WAV, "plays": MAX_PLAYS}, block=True)
  params.put("VoiceUpdateTold", commit, block=True)


def request_clip(params: Params, request_id: str, path: str, plays: int) -> None:
  load_clip(path)
  params.put("VoiceRequest", {"id": request_id, "path": os.path.abspath(path), "plays": plays}, block=True)


def wait_for_play(params: Params, request_id: str) -> None:
  start = time.monotonic()
  while time.monotonic() - start < PLAY_TIMEOUT:
    status = params.get("VoiceStatus")
    if isinstance(status, dict) and status.get("id") == request_id and status.get("state") in FINAL_STATES:
      if status["state"] != "done":
        raise RuntimeError(f"clip {request_id} ended as {status['state']}")
      return
    time.sleep(0.05)
  raise TimeoutError(f"clip {request_id} did not play in {PLAY_TIMEOUT} s (is soundd running?)")


def record_answer(sock, seconds: float) -> tuple[np.ndarray, int]:
  messaging.drain_sock(sock)
  chunks = []
  sample_rate = 0
  count = 0
  last_message = time.monotonic()
  while sample_rate == 0 or count < seconds * sample_rate:
    msgs = messaging.drain_sock(sock)
    if not msgs:
      if time.monotonic() - last_message > MIC_TIMEOUT:
        raise RuntimeError("rawAudioData stopped")
      time.sleep(0.02)
      continue
    last_message = time.monotonic()
    for msg in msgs:
      sample_rate = msg.rawAudioData.sampleRate
      chunk = np.frombuffer(msg.rawAudioData.data, dtype=np.int16).astype(np.float32) / 32768
      chunks.append(chunk)
      count += len(chunk)
  return np.concatenate(chunks)[:int(seconds * sample_rate)], sample_rate


def ask(params: Params, path: str, request_id: str, seconds: float) -> str:
  sock = messaging.sub_sock('rawAudioData', conflate=False, timeout=int(MIC_TIMEOUT * 1000))
  if sock.receive() is None:
    raise RuntimeError("no rawAudioData: micd runs only onroad")

  question = np.concatenate([load_clip(path), np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32), tones(START_BEEP)])
  question_path = os.path.join(VOICE_DIR, f"{request_id}_ask.wav")
  write_wav(question_path, question, SAMPLE_RATE)
  request_clip(params, request_id, question_path, 1)
  wait_for_play(params, request_id)

  time.sleep(ANSWER_START_DELAY)
  answer, sample_rate = record_answer(sock, seconds)
  answer_path = os.path.join(ANSWER_DIR, f"{request_id}.wav")
  write_wav(answer_path, answer, sample_rate)

  end_path = os.path.join(VOICE_DIR, "end_beep.wav")
  write_wav(end_path, tones(END_BEEP), SAMPLE_RATE)
  request_clip(params, f"{request_id}-end", end_path, 1)
  return answer_path


def main():
  parser = argparse.ArgumentParser(description="Voice clips through soundd")
  commands = parser.add_subparsers(dest="command", required=True)
  say_parser = commands.add_parser("say")
  say_parser.add_argument("path")
  say_parser.add_argument("--id", default=None)
  say_parser.add_argument("--plays", type=int, default=MAX_PLAYS)
  commands.add_parser("ack")
  ask_parser = commands.add_parser("ask")
  ask_parser.add_argument("path")
  ask_parser.add_argument("--id", required=True)
  ask_parser.add_argument("--seconds", type=float, default=30.)
  args = parser.parse_args()

  params = Params()
  if args.command == "say":
    request_id = args.id or f"say-{os.urandom(4).hex()}"
    request_clip(params, request_id, args.path, args.plays)
    print(request_id)
  elif args.command == "ack":
    request = params.get("VoiceRequest")
    if isinstance(request, dict):
      params.put("VoiceAck", request["id"], block=True)
  elif args.command == "ask":
    print(ask(params, args.path, args.id, args.seconds))


if __name__ == "__main__":
  main()
