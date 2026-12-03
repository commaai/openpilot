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

READY_SPEED_DEV = 0.5  # m/s, speed must be this close to the maneuver's start speed
READY_TIME = 3.0  # s, for this long before a run starts
SETUP_GAIN = 0.5  # 1/s, accel per m/s of speed error while setting up
SETUP_ACCEL_MAX = 1.0  # m/s^2
MESSAGE_TIME = 1.0  # s, how long 'Complete' and abort messages show

MIN_DURATION = 16.  # s, periodic runs are at least this long and at least 2 cycles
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


def _cycles(period: float) -> int:
  return max(2, int(np.ceil(MIN_DURATION / period - 1e-6)))


def sine_profile(amplitude: float, period: float) -> np.ndarray:
  t = _times(period * _cycles(period))
  return amplitude * np.sin(2 * np.pi * t / period)


def triangle_profile(amplitude: float, period: float) -> np.ndarray:
  t = _times(period * _cycles(period))
  return amplitude * 2 / np.pi * np.arcsin(np.sin(2 * np.pi * t / period))


def square_profile(amplitude: float, period: float) -> np.ndarray:
  t = _times(period * _cycles(period))
  a = np.where((t % period) < period / 2 - 1e-6, amplitude, -amplitude)
  a[-1] = 0.  # last breakpoint ends the run
  return a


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

  def get_accel(self, v_ego: float, long_active: bool, /) -> float:  # type: ignore[override]
    self._run_completed = False
    ready = abs(v_ego - self.initial_speed) < READY_SPEED_DEV and long_active
    self._ready_cnt = (self._ready_cnt + 1) if ready else 0

    if self._ready_cnt > (READY_TIME / DT_MDL):
      self._active = True

    if not self._active:
      return float(np.clip(SETUP_GAIN * (self.initial_speed - v_ego), -SETUP_ACCEL_MAX, SETUP_ACCEL_MAX))

    return self._step()

  def reset(self):
    super().reset()
    self._ready_cnt = 0

  @property
  def remaining(self) -> float:
    return max(self.actions[0].time_bp[-1] - self._action_frames * DT_MDL, 0.)


def _maneuver(kind: str, description: str, accel: np.ndarray) -> HighwayManeuver:
  # center the speed swing on TARGET_SPEED
  v = np.concatenate([[0.], np.cumsum((accel[1:] + accel[:-1]) / 2 * DT_MDL)])
  assert np.abs(accel).max() <= MAX_ACCEL + 1e-6, description
  assert (v.max() - v.min()) / 2 <= MAX_SPEED_DEV + 1e-6, description
  t = _times(DT_MDL * (len(accel) - 1))
  # one dense Action per run: every Action adds a frame at its end, which would stretch the period
  return HighwayManeuver(description, [Action(accel.tolist(), t.tolist())],
                         initial_speed=float(TARGET_SPEED - (v.max() + v.min()) / 2), kind=kind)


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
  *[periodic('sine', a, p) for a, p in ((0.25, 2.), (0.25, 10.), (0.5, 5.), (0.5, 12.), (1.0, 2.), (1.0, 6.))],
  *[periodic('triangle', a, p) for a, p in ((0.5, 4.), (1.0, 8.))],
  *[periodic('square', a, p) for a, p in ((0.25, 12.), (0.5, 8.), (1.0, 4.))],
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
