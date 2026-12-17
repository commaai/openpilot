#!/usr/bin/env python3
"""A stand-in camerad for testing QR scanning on a PC: publishes a QR code "photo" as the cabin
camera over VisionIPC, where the real camerad would.

  CAMERAD="python -m openpilot.system.ui.lib.tests.fake_qr_camerad 'WIFI:T:WPA;S:test;P:password1;;'" \\
    python openpilot/system/ui/setup.py
"""
import argparse
import time

import numpy as np
from msgq.visionipc import VisionIpcServer

from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common import qrcode

W, H = 1344, 760  # the comma four cabin stream's frame size


def qr_matrix(data: str) -> np.ndarray:
  raw = data.encode()
  for version in range(1, 21):
    count_bits = 8 if version <= 9 else 16
    if 4 + count_bits + len(raw) * 8 <= qrcode._capacity(version) * 8:
      return np.array(qrcode._Qr(version, raw).modules, dtype=bool)
  raise ValueError("too long")


def camera_scene(data: str, box: int = 10, size: tuple[int, int] = (W, H), seed: int = 0) -> np.ndarray:
  """A QR code held up somewhere in a noisy, unevenly lit gray frame."""
  rng = np.random.default_rng(seed)
  m = np.pad(qr_matrix(data), 4)
  code = np.repeat(np.repeat(np.where(m, 30.0, 225.0), box, axis=0), box, axis=1).astype(np.float64)
  w, h = size
  img = np.full((h, w), 180.0)
  img += np.linspace(-40, 30, w)[None, :]  # lighting gradient
  y0, x0 = (h - code.shape[0]) // 2 + 20, (w - code.shape[1]) // 2 - 90
  img[y0:y0 + code.shape[0], x0:x0 + code.shape[1]] = code + np.linspace(-25, 20, code.shape[1])[None, :]
  img += rng.normal(0, 6, img.shape)
  return np.clip(img, 0, 255).astype(np.uint8)


def nv12(gray: np.ndarray) -> bytes:
  h, w = gray.shape
  return gray.tobytes() + bytes([128]) * (w * h // 2)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("payload", help="text to put in the QR code")
  parser.add_argument("--fps", type=float, default=20)
  parser.add_argument("--startup-delay", type=float, default=0.0, help="seconds before the first frame, like camerad's sensor init")
  args = parser.parse_args()
  time.sleep(args.startup_delay)

  frame = nv12(camera_scene(args.payload))
  server = VisionIpcServer("camerad")
  stream = VisionStreamType.VISION_STREAM_CABIN
  server.create_buffers_with_sizes(stream, 4, W, H, len(frame), W, W * H)
  server.start_listener()

  frame_id = 0
  while True:
    ts = time.monotonic_ns()
    server.send(stream, frame, frame_id, ts, ts)
    frame_id += 1
    time.sleep(1 / args.fps)


if __name__ == "__main__":
  main()
