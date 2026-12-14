"""Offline Tesla Model Y wheel and pulse supervision. Match the signal layout to the recorded platform."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from openpilot.tools.lib.logreader import LogReader
from openpilot.tools.lib.route import Route

WHEEL_SPEED, WHEEL_PULSE, DRIVE_SPEED = 373, 341, 599
DT = .01


def extract_wheels(paths, output):
  wheels, pulses, flags, drive = [], [], [], []
  for path in paths:
    if path is None:
      raise ValueError('Missing full log')
    for event in LogReader(path):
      if event.which() != 'can':
        continue
      timestamp = event.logMonoTime * 1e-9
      for message in event.can:
        if message.src != 0 or message.address not in (WHEEL_SPEED, WHEEL_PULSE, DRIVE_SPEED):
          continue
        bits = int.from_bytes(message.dat, 'little')
        if message.address == WHEEL_SPEED:
          wheels.append((timestamp, *[((bits >> shift) & 8191) / 90. for shift in (0, 13, 26, 39)]))
        elif message.address == WHEEL_PULSE:
          pulses.append((timestamp, *message.dat[:4]))
          flags.append((timestamp, (bits >> 40) & 1))
        else:
          drive.append((timestamp, (((bits >> 12) & 4095) - 500) / 45.))
  np.savez(output, wheels=wheels, pulses=pulses, flags=flags, di=drive)


def unbatch(times):
  nominal = np.arange(len(times)) * np.median(np.diff(times[::100])) / 100
  clock = nominal + gaussian_filter1d(times - nominal, 15)
  if not np.all(np.diff(clock) > 0):
    raise ValueError('Nonmonotonic corrected timestamps')
  return clock


def wheel_signal(path):
  with np.load(path) as source:
    wheel, pulse, drive, flags = (source[key] for key in ('wheels', 'pulses', 'di', 'flags'))
  increments = np.diff(pulse[:, 1:], axis=0) % 255
  if not np.all(flags[:, 1] == 1) or increments.max() >= 40:
    raise ValueError('Invalid pulse counters')
  counts = np.r_[0., np.cumsum(increments.mean(1))]
  speed = wheel[:, 1:].mean(1)
  reference = np.interp(wheel[:, 0], *drive.T)
  moving = (reference > 5) & (speed > 5)
  if not moving.any() or counts[-1] == 0:
    raise ValueError('Insufficient motion to calibrate the wheel scale')
  scale = np.median(reference[moving] / speed[moving])
  tick = scale * np.trapezoid(speed, wheel[:, 0]) / counts[-1]
  wheel_time, pulse_time = unbatch(wheel[:, 0]), unbatch(pulse[:, 0])
  clock = np.arange(max(wheel_time[0], pulse_time[0]), min(wheel_time[-1], pulse_time[-1]), DT)
  wheel_speed = np.interp(clock, wheel_time, speed) * scale
  distance = np.interp(clock, pulse_time, counts) * tick
  pulse_speed = gaussian_filter1d(np.gradient(distance, DT), 7, truncate=3.)
  fraction = np.clip((pulse_speed - .65) / 1.05, 0., 1.)
  weight = fraction**2 * (3 - 2 * fraction)
  fused = pulse_speed + (wheel_speed - pulse_speed) * weight
  smoothed = gaussian_filter1d(fused, 9, truncate=3.)
  return clock, smoothed, np.gradient(smoothed, DT)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('route')
  parser.add_argument('output', type=Path)
  args = parser.parse_args()
  extract_wheels(Route(args.route).log_paths(), args.output)
