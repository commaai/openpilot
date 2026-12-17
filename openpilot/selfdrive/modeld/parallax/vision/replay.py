"""CPU-only reference for one uninterrupted sequence of packed camera inputs."""
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .taps import CHECKPOINT, SCHEMA, WIDTH


class Replay:
  def __init__(self, model_path: str | Path, threads: int = 1):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    self.engine = ort.InferenceSession(str(model_path), sess_options=opts, providers=['CPUExecutionProvider'])
    meta = self.engine.get_modelmeta().custom_metadata_map
    if meta.get('model_checkpoint') != CHECKPOINT or meta.get('parallax_schema') != SCHEMA:
      raise ValueError('Expected a Parallax v3 Big graph')
    self.states = [s for s in self.engine.get_inputs() if s.name.startswith('state_')]
    self.outputs = ['outputs', *['next_' + spec.name for spec in self.states]]
    shapes = {s.name: s.shape for s in self.engine.get_outputs()}
    if shapes.get('outputs') != [1, WIDTH] or len(self.states) != 3 or any(shapes.get('next_' + spec.name) != spec.shape for spec in self.states):
      raise ValueError('Wrong output width or recurrent queue shapes')
    self.reset()

  def reset(self) -> None:
    dtypes = {'tensor(uint8)': np.uint8, 'tensor(float)': np.float32}
    self.state = {s.name: np.zeros(s.shape, dtypes[s.type]) for s in self.states}
    self.frames = 0

  def step(self, images: np.ndarray, desire: np.ndarray, action_t: np.ndarray, traffic: np.ndarray) -> np.ndarray:
    """Use a rising-edge desire pulse, same-tick action times and narrow then wide packed YUV."""
    if images.shape != (2, 6, 128, 256) or images.dtype != np.uint8:
      raise ValueError('Expected packed uint8 narrow and wide camera images')
    feed = {'new_img': np.ascontiguousarray(images)}
    for name, value, shape in [('desire', desire, (8,)), ('action_t', action_t, (1, 2)), ('traffic_convention', traffic, (1, 2))]:
      feed[name] = np.ascontiguousarray(value, dtype=np.float32).reshape(shape)
      if not np.isfinite(feed[name]).all():
        raise ValueError(f'Nonfinite {name}')
    raw, *next_states = self.engine.run(self.outputs, self.state | feed)
    if not np.isfinite(raw).all():
      raise ValueError('Nonfinite model output')
    self.state = {s.name: array for s, array in zip(self.states, next_states, strict=True)}
    self.frames += 1
    return raw[0]
