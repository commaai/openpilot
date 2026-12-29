#!/usr/bin/env python3
"""
The prebuilt versions of openpilot. Each device type has its own branch for every channel, named <name>-<device>.
They can all have the same build in them, or different ones.

  channels.py nightly          # the channel's branches
  channels.py nightly mici     # just this device's
"""
import sys
from dataclasses import dataclass
from pathlib import Path

DEVICES = ("tizi", "mici")


@dataclass(frozen=True)
class Channel:
  name: str        # in branches, logs, and code
  shown: str       # on the device. this can change at any time
  release: bool = True

  def branch(self, device: str) -> str:
    return f"{self.name}-{device}"


CHANNELS = [
  Channel("release", "release"),
  Channel("staging", "staging"),
  Channel("nightly", "nightly"),
  Channel("nightly-dev", "nightly-dev", release=False),
  Channel("nightly-chestnut", "nightly-chestnut"),
  Channel("nightly-chestnut-dev", "nightly-chestnut-dev", release=False),
]


def get_device_type() -> str:
  """Same as HARDWARE's, but the updater can't need anything that has to be built first."""
  try:
    return Path("/sys/firmware/devicetree/base/model").read_text().strip("\x00").split("comma ")[-1]
  except OSError:
    return "pc"


def find_channel(name: str) -> Channel | None:
  """By either name."""
  return next((c for c in CHANNELS if name in (c.name, c.shown)), None)


def shown_name(name: str) -> str:
  channel = find_channel(name)
  return channel.shown if channel is not None else name


if __name__ == "__main__":
  channel = find_channel(sys.argv[1])
  if channel is None:
    sys.exit(f"no channel named {sys.argv[1]}")
  print("\n".join(channel.branch(d) for d in sys.argv[2:] or DEVICES))
