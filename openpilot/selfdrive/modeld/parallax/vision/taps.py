"""Frozen Big one-pass output layout. All returned arrays own their storage."""
import numpy as np

STOCK = 18456
WIDTH = STOCK + 128*24 + 512
CHECKPOINT = 'f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768'
SCHEMA = 'parallax-v3-big-vision-1'


def unpack(row: np.ndarray) -> dict[str, np.ndarray]:
  if row.shape != (WIDTH,) or row.dtype != np.float32:
    raise ValueError('Expected one float32 row from the augmented Big network')
  visual = row[2066:18450].reshape(32, 512)
  early = row[STOCK:STOCK+3072].reshape(128, 24)
  summary = row[STOCK+3072:]
  if not np.isfinite(row).all():
    raise ValueError('Nonfinite camera model output')
  return {'visual': visual.copy(), 'early': early.copy(), 'off_summary': summary.copy()}
