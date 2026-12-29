"""The prebuilt versions of openpilot. Each device type gets its own manifest for a channel, but they can be the same build."""
from dataclasses import dataclass
from pathlib import Path

DEVICES = ("tizi", "mici")


@dataclass(frozen=True)
class Channel:
  name: str
  release: bool = True


CHANNELS = [
  Channel("release"),
  Channel("staging"),
  Channel("nightly"),
  Channel("nightly-dev", release=False),
  Channel("nightly-chestnut"),
  Channel("nightly-chestnut-dev", release=False),
]
CHANNEL_NAMES = [c.name for c in CHANNELS]


def get_device_type() -> str:
  """Same as HARDWARE's, but the updater can't need anything that has to be built first."""
  try:
    return Path("/sys/firmware/devicetree/base/model").read_text().strip("\x00").split("comma ")[-1]
  except OSError:
    return "pc"
