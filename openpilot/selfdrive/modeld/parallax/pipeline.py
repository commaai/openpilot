"""Keep recurrent Big and Parallax state synchronized in offline benchmarks."""
import numpy as np

from .runner import ParallaxRunner


class CameraRunner:
  """Supply a replay engine implementing reset() and step(images, pulse, action_t, traffic)."""

  def __init__(self, model):
    self.model = model
    self.policy = ParallaxRunner()
    self.reset()

  def reset(self):
    self.model.reset()
    self.policy.reset()

  def step(self, frame_id, timestamp_ns, speed, curvature, left, right, images, pulse, action_t, traffic, *, prefix=False):
    try:
      if self.policy.context.discontinuous(frame_id, timestamp_ns):
        self.reset()
      if images.shape != (2, 6, 128, 256) or images.dtype != np.uint8:
        raise ValueError('Expected packed narrow and wide uint8 images')
      if pulse.shape != (8,) or not np.isin(pulse, (0, 1)).all() or pulse.sum() > 1:
        raise ValueError('Expected one desire edge or an all-zero pulse')
      if action_t.shape != (2,) or not np.isfinite(action_t).all() or (action_t < 0).any():
        raise ValueError('Invalid action times')
      if traffic.shape != (2,) or not np.isin(traffic, (0, 1)).all() or traffic.sum() != 1:
        raise ValueError('Expected one-hot traffic convention')
      row = self.model.step(images, pulse, action_t, traffic)
      return self.policy.step_output(frame_id, timestamp_ns, speed, curvature, left, right, row, prefix=prefix)
    except Exception:
      self.reset()
      raise
