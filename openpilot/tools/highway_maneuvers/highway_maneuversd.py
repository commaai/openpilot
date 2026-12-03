#!/usr/bin/env python3
import numpy as np
from dataclasses import dataclass

from openpilot.cereal import messaging
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.tools.longitudinal_maneuvers.maneuversd import Action, Maneuver as _Maneuver

TARGET_SPEED = 65. * CV.MPH_TO_MS  # every maneuver is centered on this speed
MAX_ACCEL = 1.0  # m/s^2, no profile commands more than this
MAX_SPEED_DEV = 1.0  # m/s, no profile swings speed more than this either side of TARGET_SPEED

# between maneuvers: approach the next start speed, then command exactly 0 accel for READY_TIME so every run starts
# from a settled car. speed must stay within READY_SPEED_DEV of the start speed while holding, or the approach resumes
SETTLE_SPEED_DEV = 0.1  # m/s, start holding 0 accel this close to the start speed
READY_SPEED_DEV = 0.5  # m/s
READY_TIME = 3.0  # s
SETUP_GAIN = 0.5  # 1/s, accel per m/s of speed error while approaching
SETUP_ACCEL_MAX = 1.0  # m/s^2
SETUP_JERK = 1.0  # m/s^3, setup accel ramps instead of stepping
MESSAGE_TIME = 1.0  # s, how long 'Complete' and abort messages show

MIN_DURATION = 16.  # s, periodic runs are at least this long, with at least 2 full amplitude cycles
NOISE_DURATION = 20.  # s

# for scale, carState.aEgo noise above 1 Hz at highway speed has std 0.09 and |p99| 0.31 m/s^2 (29 segments).
# the noise runs peak at half of that range: 0.15 m/s^2 is the reasonable level, and they stay at or under 1.5x of it
NOISE_STD_PER_MAX = 1 / 2.5  # gaussian std as a fraction of the clipped peak

# measured longitudinalPlan.aTarget noise on Toyota hybrids with the unfiltered plan: rms (m/s^2) in bands of
# periods (s). almost all of it is slow, unlike white noise. generate_report.py measures runs in the same bands
ATARGET_NOISE_BANDS = (
  (4., 20., 0.057),
  (2., 4., 0.019),
  (1., 2., 0.010),
  (0.5, 1., 0.007),
  (0.25, 0.5, 0.0036),
  (0., 0.25, 0.0038),
)
SPECTRUM_NOISE_DURATION = 40.  # s, long enough for a few cycles of the 4-20 s band


def _times(duration: float) -> np.ndarray:
  return np.arange(int(round(duration / DT_MDL)) + 1) * DT_MDL


def full_cycles(period: float) -> int:
  return max(2, int(np.ceil(MIN_DURATION / period - 1 - 1e-6)))


def _periodic_profile(wave, amplitude: float, period: float) -> np.ndarray:
  """A half amplitude half cycle, full amplitude cycles, then a half amplitude half cycle. The lead-in lifts speed by
  half the swing and the tail takes it back, so speed swings evenly around the start speed and the run ends where it
  started, with accel at 0 at both ends. wave maps phase (cycles) to [-1, 1] with wave(x + 0.5) = -wave(x)"""
  cycles = full_cycles(period)
  t = _times(period * (cycles + 1))
  envelope = np.where((t < period / 2 - 1e-6) | (t > period * (cycles + 0.5) - 1e-6), 0.5, 1.)
  a = amplitude * envelope * wave(t / period)
  a[-1] = 0.  # last breakpoint ends the run
  return a


def sine_profile(amplitude: float, period: float) -> np.ndarray:
  return _periodic_profile(lambda x: np.sin(2 * np.pi * x), amplitude, period)


def triangle_profile(amplitude: float, period: float) -> np.ndarray:
  return _periodic_profile(lambda x: 2 / np.pi * np.arcsin(np.sin(2 * np.pi * x)), amplitude, period)


def square_profile(amplitude: float, period: float) -> np.ndarray:
  return _periodic_profile(lambda x: np.where((x % 1.) < 0.5 - 1e-6, 1., -1.), amplitude, period)


def noise_profile(peak: float, bandwidth: float | None, seed: int) -> np.ndarray:
  """Clipped gaussian noise with a fixed seed, so every car sees the same sequence. Bandwidth in Hz, None for white at 20 Hz."""
  n = len(_times(NOISE_DURATION))
  if peak == 0.:
    return np.zeros(n)
  x = np.random.default_rng(seed).standard_normal(n)
  if bandwidth is not None:
    alpha = DT_MDL / (DT_MDL + 1 / (2 * np.pi * bandwidth))
    for i in range(1, n):
      x[i] = x[i - 1] + alpha * (x[i] - x[i - 1])
  x = x / x.std() * peak * NOISE_STD_PER_MAX
  x = np.clip(x - x.mean(), -peak, peak)
  x[0] = x[-1] = 0.  # start and end without a step
  return x


def band_mask(freqs: np.ndarray, min_period: float, max_period: float) -> np.ndarray:
  return (freqs >= 1 / max_period) & (freqs < (1 / min_period if min_period > 0 else np.inf))


def spectrum_noise_profile(bands, duration: float, seed: int) -> np.ndarray:
  """Noise with the given rms in each band of periods: random phases with a fixed seed, flat within each band"""
  n = len(_times(duration))
  freqs = np.fft.rfftfreq(n, DT_MDL)
  rng = np.random.default_rng(seed)
  x = np.zeros(n)
  for min_period, max_period, rms in bands:
    spectrum = np.zeros(len(freqs), dtype=complex)
    mask = band_mask(freqs, min_period, max_period)
    spectrum[mask] = np.exp(2j * np.pi * rng.random(mask.sum()))
    band = np.fft.irfft(spectrum, n)
    x += band / band.std() * rms
  # ease in and out over 1 s so the run starts and ends at 0, then restore the total rms
  total = np.sqrt(sum(rms ** 2 for *_, rms in bands))
  ramp = int(1. / DT_MDL)
  taper = np.ones(n)
  taper[:ramp] = taper[-ramp:][::-1] = 0.5 - 0.5 * np.cos(np.pi * np.arange(ramp) / ramp)
  x = (x - x.mean()) * taper
  return x / x.std() * total


@dataclass
class HighwayManeuver(_Maneuver):
  kind: str = ''
  _holding: bool = False  # at the start speed, commanding 0 accel
  _setup_accel: float = 0.

  def get_accel(self, v_ego: float, long_active: bool, /) -> float:  # type: ignore[override]
    self._run_completed = False
    if self._active:
      return self._step()

    speed_error = self.initial_speed - v_ego
    if not long_active:
      self._holding = False
      self._setup_accel = 0.
    elif self._holding:
      self._holding = abs(speed_error) < READY_SPEED_DEV
    else:
      self._holding = abs(speed_error) < SETTLE_SPEED_DEV

    target = 0. if self._holding else float(np.clip(SETUP_GAIN * speed_error, -SETUP_ACCEL_MAX, SETUP_ACCEL_MAX))
    step = SETUP_JERK * DT_MDL
    self._setup_accel = float(np.clip(target, self._setup_accel - step, self._setup_accel + step))

    # the ready time only counts once the command has reached 0
    self._ready_cnt = (self._ready_cnt + 1) if self._holding and self._setup_accel == 0. else 0
    if self._ready_cnt > (READY_TIME / DT_MDL):
      self._active = True
      return self._step()
    return self._setup_accel

  def reset(self):
    super().reset()
    self._ready_cnt = 0
    self._holding = False
    self._setup_accel = 0.

  @property
  def remaining(self) -> float:
    return max(self.actions[0].time_bp[-1] - self._action_frames * DT_MDL, 0.)


def speed_change(accel: np.ndarray) -> np.ndarray:
  """Speed relative to the start of a profile, as the plan holds each value for a frame"""
  return np.concatenate([[0.], np.cumsum(accel[:-1] * DT_MDL)])


def _maneuver(kind: str, description: str, accel: np.ndarray) -> HighwayManeuver:
  # every run starts and ends at TARGET_SPEED, and stays within MAX_SPEED_DEV of it
  v = speed_change(accel)
  assert np.abs(accel).max() <= MAX_ACCEL + 1e-6, description
  assert np.abs(v).max() <= MAX_SPEED_DEV + 0.01, description
  assert abs(v[-1]) < 0.05, description
  t = _times(DT_MDL * (len(accel) - 1))
  # one dense Action per run: every Action adds a frame at its end, which would stretch the period
  return HighwayManeuver(description, [Action(accel.tolist(), t.tolist())], initial_speed=TARGET_SPEED, kind=kind)


# generate_report.py parses these descriptions
def periodic(kind: str, amplitude: float, period: float) -> HighwayManeuver:
  profile = {'sine': sine_profile, 'triangle': triangle_profile, 'square': square_profile}[kind]
  return _maneuver(kind, f"{kind}: +-{amplitude:g}m/s^2, {period:g}s period", profile(amplitude, period))


def noise(peak: float, bandwidth: float | None, seed: int) -> HighwayManeuver:
  band = 'white' if bandwidth is None else f'{bandwidth:g}Hz band'
  profile = noise_profile(peak, bandwidth, seed)
  return _maneuver('noise', f"noise: {peak:g}m/s^2 peak ({profile.std():.2g} rms), {band}", profile)


def measured_noise(seed: int) -> HighwayManeuver:
  profile = spectrum_noise_profile(ATARGET_NOISE_BANDS, SPECTRUM_NOISE_DURATION, seed)
  return _maneuver('noise', f"noise: {profile.std():.2g}m/s^2 rms, measured aTarget spectrum", profile)


MANEUVERS = [
  # small and large sines at short, medium and long periods. the speed limit caps the period: a sine swings
  # +-A*T/2pi, a triangle +-A*T/8 and a square +-A*T/4, so +-1 m/s^2 waves stop at 6, 8 and 4 s
  *[periodic('sine', a, p) for a, p in ((0.25, 2.), (0.25, 8.), (0.5, 5.), (0.5, 10.), (1.0, 2.), (1.0, 6.))],
  *[periodic('triangle', a, p) for a, p in ((0.5, 4.), (1.0, 8.))],
  *[periodic('square', a, p) for a, p in ((0.25, 10.), (0.5, 8.), (1.0, 4.))],
  # baseline with no injected noise, then noise shaped like the real plan's, then white noise under and at
  # 1.5x the reasonable 0.15 m/s^2 peak
  noise(0., None, 0),
  measured_noise(20),
  noise(0.1, None, 1),
  noise(0.225, None, 2),
]


class ManeuverRunner:
  """Steps through MANEUVERS. Driver input or disengaging aborts the current run, which repeats once re-engaged."""
  def __init__(self, maneuvers: list[HighwayManeuver]):
    self.maneuvers = iter(maneuvers)
    self.maneuver: HighwayManeuver | None = next(self.maneuvers, None)
    self.complete_cnt = 0
    self.aborted_cnt = 0
    self.abort_reason = ''

  def update(self, v_ego: float, long_active: bool, gas_pressed: bool, brake_pressed: bool) -> tuple[float, str, str]:
    """Returns accel and alert text 1 and 2"""
    if self.complete_cnt > 0:
      assert self.maneuver is not None
      self.complete_cnt -= 1
      text = ('Complete', self.maneuver.description)
      if self.complete_cnt == 0:
        self.maneuver = next(self.maneuvers, None)
      return 0., *text

    if self.maneuver is None:
      return 0., 'Maneuvers Finished', ''

    m = self.maneuver
    if m.active and (not long_active or gas_pressed or brake_pressed):
      self.abort_reason = 'gas pressed' if gas_pressed else 'brake pressed' if brake_pressed else 'disengaged'
      self.aborted_cnt = int(MESSAGE_TIME / DT_MDL)
      m.reset()

    accel = m.get_accel(v_ego, long_active)

    if m._run_completed:
      self.complete_cnt = int(MESSAGE_TIME / DT_MDL)
      return accel, 'Complete', m.description
    if m.active:
      return accel, f'Active {m.kind} {accel:+.2f}m/s^2 {m.remaining:.1f}s', m.description

    if self.aborted_cnt > 0:
      self.aborted_cnt -= 1
      text1 = f'Aborted ({self.abort_reason}), will repeat'
    elif not long_active:
      text1 = 'Engage to continue'
    elif m._ready_cnt > 0:
      text1 = f'Starting in {int(max(READY_TIME - m._ready_cnt * DT_MDL, 0)) + 1}s'
    else:
      text1 = f'Setting up to {m.initial_speed * CV.MS_TO_MPH:0.1f} mph'
    return accel, text1, m.description


def main():
  params = Params()
  cloudlog.info("highway_maneuversd is waiting for CarParams")
  params.get("CarParams", block=True)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'selfdriveState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['longitudinalPlan', 'driverAssistance', 'alertDebug'])

  runner = ManeuverRunner(MANEUVERS)

  while True:
    sm.update()

    CS = sm['carState']
    v_ego = max(CS.vEgo, 0)
    accel, text1, text2 = runner.update(v_ego, sm['carControl'].longActive, CS.gasPressed, CS.brakePressed)

    alert_msg = messaging.new_message('alertDebug')
    alert_msg.valid = True
    alert_msg.alertDebug.alertText1 = text1
    alert_msg.alertDebug.alertText2 = text2
    pm.send('alertDebug', alert_msg)

    plan_send = messaging.new_message('longitudinalPlan')
    plan_send.valid = sm.all_checks()
    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.aTarget = accel
    longitudinalPlan.shouldStop = False
    longitudinalPlan.allowBrake = True
    longitudinalPlan.allowThrottle = True
    longitudinalPlan.hasLead = True
    longitudinalPlan.speeds = [float(v_ego)]
    pm.send('longitudinalPlan', plan_send)

    assistance_send = messaging.new_message('driverAssistance')
    assistance_send.valid = True
    pm.send('driverAssistance', assistance_send)


if __name__ == "__main__":
  main()
