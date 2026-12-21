import time

import numpy as np

from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.selfdrive.ui.soundd import MAX_VOLUME, MIN_VOLUME, Soundd
from openpilot.selfdrive.ui.voice import (MAX_PLAYS, NEW_MODEL_READY_WAV, POSTPONE_TIME, REPEAT_GAPS, VoicePlayer,
                                          load_clip, request_new_model_ready, write_wav, SAMPLE_RATE)

AudibleAlert = log.SelfdriveState.AudibleAlert
CLIP = np.full(1000, 0.5, dtype=np.float32)


def wait_status(params, state):
  # soundd writes VoiceStatus without blocking: wait for the write
  for _ in range(100):
    status = params.get("VoiceStatus")
    if isinstance(status, dict) and status.get("state") == state:
      return status
    time.sleep(0.01)
  raise AssertionError(f"VoiceStatus never became {state}: {params.get('VoiceStatus')}")


def play_to_end(player, now):
  while player.get_frames(256) is not None and player.frame < len(player.playing):
    pass
  return player.update(now, False)


class TestVoicePlayer:
  def test_repeat_schedule(self):
    player = VoicePlayer()
    player.set_request("a", CLIP, MAX_PLAYS, 0.)
    assert player.update(POSTPONE_TIME, False) and player.state == "playing"

    starts = [POSTPONE_TIME]
    now = POSTPONE_TIME + 1.
    play_to_end(player, now)
    for gap in REPEAT_GAPS:
      assert player.state == "waiting"
      assert not player.update(now + gap - 0.1, False)
      assert player.update(now + gap, False) and player.state == "playing"
      starts.append(now + gap)
      now += gap + 1.
      play_to_end(player, now)
    assert player.state == "done" and player.plays_done == MAX_PLAYS
    assert np.allclose(np.diff(starts), np.array(REPEAT_GAPS) + 1.)
    assert not player.update(now + 1000., False)

  def test_one_play(self):
    player = VoicePlayer()
    player.set_request("a", CLIP, 1, 0.)
    player.update(POSTPONE_TIME, False)
    play_to_end(player, 2.)
    assert player.state == "done" and player.plays_done == 1

  def test_alert_cuts_and_postpones(self):
    player = VoicePlayer()
    player.set_request("a", CLIP, MAX_PLAYS, 0.)
    player.update(POSTPONE_TIME, False)
    player.get_frames(256)
    assert player.update(2., True) and player.state == "cut"
    assert player.get_frames(256) is None and not player.active
    # no start while the alert is active, and not before POSTPONE_TIME of quiet
    assert not player.update(3., True)
    assert not player.update(4., False)
    assert not player.update(4. + POSTPONE_TIME - 0.01, False)
    assert player.update(4. + POSTPONE_TIME, False) and player.state == "playing"
    # the cut play starts again from the start and is not counted
    assert player.frame == 0 and player.plays_done == 0
    assert np.allclose(player.get_frames(256), CLIP[:256])

  def test_new_request_replaces_old(self):
    player = VoicePlayer()
    player.set_request("a", CLIP, MAX_PLAYS, 0.)
    player.update(POSTPONE_TIME, False)
    player.set_request("b", CLIP * 0.5, 1, 2.)
    assert not player.active and player.request_id == "b" and player.plays == 1
    assert player.update(3., False)
    assert np.allclose(player.get_frames(10), 0.25)


class TestVoiceParams:
  def setup_method(self):
    self.params = Params()
    for key in ("VoiceRequest", "VoiceAck", "VoiceStatus", "VoiceUpdateTold"):
      self.params.remove(key)

  def test_request_ack_and_status(self, tmp_path):
    path = str(tmp_path / "clip.wav")
    write_wav(path, CLIP, SAMPLE_RATE)
    player = VoicePlayer()
    self.params.put("VoiceRequest", {"id": "q1", "path": path, "plays": 3}, block=True)
    # no alert sound for longer than POSTPONE_TIME: the first play starts in the same step
    player.step(self.params, 10., False)
    assert player.request_id == "q1" and player.state == "playing"
    assert wait_status(self.params, "playing") == {"id": "q1", "state": "playing", "plays": 0}

    self.params.put("VoiceAck", "q1", block=True)
    player.step(self.params, 20., False)
    assert player.state == "acked" and not player.active
    wait_status(self.params, "acked")

  def test_finished_request_not_played_again_after_restart(self, tmp_path):
    path = str(tmp_path / "clip.wav")
    write_wav(path, CLIP, SAMPLE_RATE)
    self.params.put("VoiceRequest", {"id": "q1", "path": path}, block=True)
    self.params.put("VoiceStatus", {"id": "q1", "state": "done", "plays": 3}, block=True)
    player = VoicePlayer()
    player.step(self.params, 10., False)
    player.step(self.params, 20., False)
    assert player.request_id == "q1" and player.state == "done" and not player.active

  def test_bad_clip_is_an_error(self, tmp_path):
    path = str(tmp_path / "clip.wav")
    write_wav(path, CLIP, 16000)
    self.params.put("VoiceRequest", {"id": "bad", "path": path}, block=True)
    player = VoicePlayer()
    player.step(self.params, 10., False)
    assert player.state == "error"
    wait_status(self.params, "error")
    self.params.put("VoiceRequest", {"id": "missing", "path": str(tmp_path / "none.wav")}, block=True)
    player.step(self.params, 20., False)
    assert player.state == "error"

  def test_new_model_ready_told_once(self):
    request_new_model_ready(self.params, "abc123")
    request = self.params.get("VoiceRequest")
    assert request["path"] == NEW_MODEL_READY_WAV and request["plays"] == MAX_PLAYS
    self.params.put("VoiceRequest", {"id": "other", "path": "x"}, block=True)
    request_new_model_ready(self.params, "abc123")
    assert self.params.get("VoiceRequest")["id"] == "other"
    request_new_model_ready(self.params, "def456")
    assert self.params.get("VoiceRequest")["id"].startswith("update-def456")

  def test_new_model_ready_clip(self):
    clip = load_clip(NEW_MODEL_READY_WAV)
    assert 0.5 < len(clip) / SAMPLE_RATE < 5.


class TestSounddVoice:
  def test_alert_wins_in_output(self):
    s = Soundd()
    s.current_volume = 1.
    s.voice.set_request("a", CLIP, 1, 0.)
    s.voice.update(POSTPONE_TIME, False)
    assert np.allclose(s.get_sound_data(100), 0.5)

    s.update_alert(AudibleAlert.engage)
    out = s.get_sound_data(100)
    assert np.allclose(out, s.loaded_sounds[AudibleAlert.engage][:100])
    # the voice did not advance while the alert sound played
    assert s.voice.frame == 100

  def test_voice_at_full_volume_in_a_quiet_car(self):
    s = Soundd()
    s.current_volume = MIN_VOLUME
    s.voice.set_request("a", CLIP, 1, 0.)
    s.voice.update(POSTPONE_TIME, False)
    assert np.allclose(s.get_sound_data(100), 0.5 * MAX_VOLUME)

    # an alert during the clip still wins, at the alert volume
    s.update_alert(AudibleAlert.engage)
    out = s.get_sound_data(100)
    assert np.allclose(out, s.loaded_sounds[AudibleAlert.engage][:100] * MIN_VOLUME)
    assert s.voice.frame == 100
