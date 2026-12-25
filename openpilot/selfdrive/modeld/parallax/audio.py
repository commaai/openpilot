"""Microphone input for the Parallax head on the car: the last 1.6 s of rawAudioData as 16 log-mel steps, with the
openpilot alert-sound mask. Identical rules to the training rows (park54/audio/features.py); parity_test.py checks it.

Goes to selfdrive/modeld/parallax/audio.py. modeld drains rawAudioData and selfdriveState every frame (not conflated)
and calls features(t_read) with the time it reads carState for the frame.
"""
import time

import numpy as np

RATE = 16000
NFFT, WIN, HOP = 512, 400, 160
STEPS, PER = 16, 10
NMEL = 64
NEED = WIN+HOP*(STEPS*PER-1)   # 25,840 samples
KEEP = 32000                   # samples kept in the ring buffer
STALE_NS, GAP_NS = 150_000_000, 100_000_000
# AudibleAlert raw value -> (sound length s, plays once); looped sounds play while the alert stays
SOUNDS = {1: (1., True), 2: (1., True), 3: (1., True), 4: (.536, False), 5: (.536, False), 11: (.536, False),
          6: (.75, True), 7: (.75, False), 8: (.75, False), 9: (1., True)}
LAG_LO, LAG_HI = -.10, .40


def mel_bank():
  def hz_to_mel(f):
    return 2595.*np.log10(1.+f/700.)
  pts = 700.*(10**(np.linspace(hz_to_mel(50.), hz_to_mel(8000.), NMEL+2)/2595.)-1.)
  bins = np.fft.rfftfreq(NFFT, 1./RATE)
  bank = np.zeros((NMEL, len(bins)))
  for i in range(NMEL):
    lo, c, hi = pts[i:i+3]
    bank[i] = np.clip(np.minimum((bins-lo)/(c-lo), (hi-bins)/(hi-c)), 0., None)
  return bank


BANK = mel_bank()
HANN = np.hanning(WIN)
FRAME_IDX = np.arange(WIN)[None, :]+HOP*np.arange(STEPS*PER)[:, None]


def frame_logmel(frames):
  """[n, WIN] float samples -> [n, 64] log-mel of each 25 ms frame."""
  power = np.abs(np.fft.rfft(frames*HANN, NFFT))**2
  return np.log(power @ BANK.T+1e-9)


def pool(m):
  """[160, 64] frame log-mels -> [16, 128]: per 100 ms step the mean then the max."""
  m = m.reshape(STEPS, PER, NMEL)
  return np.concatenate([m.mean(1), m.max(1)], 1)


def logmel(x):
  """[NEED] float samples -> [16, 128]."""
  return pool(frame_logmel(x[FRAME_IDX]))


class AlertSounds:
  """Intervals (ns) when openpilot plays a sound, built from every selfdriveState message in order."""
  def __init__(self):
    self.value = 0
    self.onset = 0
    self.done = []   # finished intervals [start, end]

  def update(self, t_ns, alert_sound):
    if alert_sound == self.value:
      return
    if self.value in SOUNDS:
      length, once = SOUNDS[self.value]
      end = self.onset+length*1e9 if once else max(t_ns, self.onset+length*1e9)
      self.done.append((self.onset+LAG_LO*1e9, end+LAG_HI*1e9))
      self.done = self.done[-8:]
    self.value, self.onset = alert_sound, t_ns

  def intervals(self, now_ns):
    out = list(self.done)
    if self.value in SOUNDS:
      length, once = SOUNDS[self.value]
      end = self.onset+length*1e9 if once else max(now_ns, self.onset+length*1e9)
      out.append((self.onset+LAG_LO*1e9, end+LAG_HI*1e9))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


class AudioBuffer:
  def __init__(self):
    self.alerts = AlertSounds()
    self.last_log = 0.
    self.reset()

  def reset(self):
    """Forget the audio (the alert sounds stay). Features come back after 1.6 s of new audio."""
    self.pcm = np.zeros(0, np.int16)
    self.times = []    # (logMonoTime, samples) of the messages in the buffer, oldest first
    self.total = 0     # samples received so far
    # frame log-mels already computed: a frame ending at sample `end` is kept by its end; reused while the hop grid holds
    self.frame_end = np.zeros(0, np.int64)
    self.frame_mel = np.zeros((0, NMEL))

  def step(self, audio_msgs, alert_msgs, t_read, log=None):
    """modeld's call each frame: add the drained messages and return (mel, step_ok), or None after any error.
    Never raises; an error resets the buffer, so a bad message costs 1.6 s of audio and the head runs without it."""
    try:
      for msg in alert_msgs:
        self.add_alert(msg.logMonoTime, msg.selfdriveState.alertSound.raw)
      for msg in audio_msgs:
        self.add_audio(msg.logMonoTime, msg.rawAudioData.data)
      mel, ok = self.features(t_read)
      if not np.isfinite(mel).all():
        raise ValueError('nonfinite audio features')
      return mel, ok
    except Exception:
      self.reset()
      if log is not None and time.monotonic()-self.last_log > 10.:
        self.last_log = time.monotonic()
        log('Parallax: audio input failed, the head runs without audio')
      return None

  def add_audio(self, t_ns, data):
    if len(data) % 2:
      raise ValueError('odd byte count in rawAudioData')
    if len(self.times) and t_ns < self.times[-1][0]:
      self.reset()   # time went backward: start over
    x = np.frombuffer(data, dtype=np.int16)
    self.pcm = np.concatenate([self.pcm, x])[-KEEP:]
    self.total += len(x)
    self.times.append((t_ns, len(x)))
    while sum(n for _, n in self.times[1:]) >= KEEP:
      self.times.pop(0)

  def _frames(self):
    """[160, 64] log-mels of the frames ending at total, total - 160, ...; only frames not computed before are new."""
    ends = self.total-HOP*np.arange(STEPS*PER)[::-1]
    known = np.minimum(np.searchsorted(self.frame_end, ends), max(len(self.frame_end)-1, 0))
    have = np.zeros(len(ends), bool)
    if len(self.frame_end):
      have = self.frame_end[known] == ends
    out = np.empty((len(ends), NMEL))
    out[have] = self.frame_mel[known[have]]
    new = np.flatnonzero(~have)
    if len(new):
      x = self.pcm.astype(np.float32)/32768.
      start = ends[new]-WIN-(self.total-len(x))
      out[new] = frame_logmel(x[start[:, None]+np.arange(WIN)[None]])
    self.frame_end, self.frame_mel = ends, out
    return out

  def add_alert(self, t_ns, alert_sound):
    self.alerts.update(t_ns, int(alert_sound))

  def features(self, t_read):
    """(mel [16, 128] float32, step_ok [16] bool). All steps False = no audio (stale, gap, or under 1.6 s buffered)."""
    mel = np.zeros((STEPS, 2*NMEL), np.float32)
    ok = np.zeros(STEPS, bool)
    if len(self.times) == 0 or t_read-self.times[-1][0] > STALE_NS:
      return mel, ok
    got, k = 0, len(self.times)
    while k > 0 and got < NEED:
      k -= 1
      got += self.times[k][1]
    if got < NEED:
      return mel, ok
    ts = np.array([t for t, _ in self.times[k:]], dtype=np.int64)
    if len(ts) > 1 and np.diff(ts).max() > GAP_NS:
      return mel, ok
    mel[:] = pool(self._frames())
    last = self.times[-1][0]
    hi = last-(STEPS-1-np.arange(STEPS))*.1e9
    lo = hi-.1e9-WIN/RATE*1e9
    iv = self.alerts.intervals(t_read)
    dev = ((iv[:, 0][None] < hi[:, None]) & (iv[:, 1][None] > lo[:, None])).any(1) if len(iv) else np.zeros(STEPS, bool)
    ok[:] = ~dev
    return mel, ok


def read(params, prefix, ask, mel, ok):
  """The head's audio term (numpy, ensemble axis first like heads/head.py). ask [n, 1, 16] -> [n, 1, H]; all masked -> 0."""
  p = {k: params[prefix+k] for k in ('mu', 'sd', 'embed.weight', 'embed.bias', 'conv.weight', 'conv.bias', 'position', 'key.weight', 'key.bias',
                                     'value.weight', 'value.bias', 'out.weight')}
  z = (mel[None]-p['mu'][:, None])/p['sd'][:, None]                                  # [n, 16, 128]
  z = _silu(z @ p['embed.weight'].transpose(0, 2, 1)+p['embed.bias'][:, None])       # [n, 16, 32]
  w, b = p['conv.weight'], p['conv.bias']                                              # [n, 32, 32, 3]
  zp = np.zeros((len(z), STEPS+2, z.shape[-1]), z.dtype)
  zp[:, 1:-1] = z
  conv = sum(zp[:, j:j+STEPS] @ w[..., j].transpose(0, 2, 1) for j in range(3))+b[:, None]
  z = z+_silu(conv)+p['position'][:, 0]
  key = z @ p['key.weight'].transpose(0, 2, 1)+p['key.bias'][:, None]               # [n, 16, 16]
  value = z @ p['value.weight'].transpose(0, 2, 1)+p['value.bias'][:, None]         # [n, 16, 24]
  score = np.zeros((len(z), 1, STEPS+1), np.float32)
  score[..., :STEPS] = (ask @ key.swapaxes(-1, -2))/np.float32(key.shape[-1]**.5)   # the ask width: 16 (v3), 32 (V4)
  score[..., :STEPS][..., ~ok] = -np.inf
  e = np.exp(score-score.max(-1, keepdims=True))
  attn = (e/e.sum(-1, keepdims=True))[..., :STEPS]
  return (attn @ value) @ p['out.weight'].transpose(0, 2, 1)


def _silu(x):
  with np.errstate(over="ignore"):
    return x/(1.+np.exp(-x))
