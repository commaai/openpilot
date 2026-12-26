#!/usr/bin/env python3
"""Compile the warp of both cameras from their windows (window.py) to the big model's input. The same arithmetic as tinygrad's
examples/openpilot/compile_warp.py, only the place of a pixel in the buffer differs. On a comma with the Chestnut, in tinygrad_repo:
  GMMU=0 DEV=USB+AMD:LLVM JIT_BATCH_SIZE=0 HCQ2=1 TC_OPT=2 TC_MIN_GLOBALS=32 \\
  python ../openpilot/selfdrive/modeld/parallax/vision/compile_window_warp.py 1344 760 OUTPUT.pkl"""
import argparse
import pickle

import numpy as np
from tinygrad import Context, Device, Tensor, TinyJit
from examples.openpilot.compile_warp import frames_to_tensor
from examples.openpilot.helpers import allocate_inputs, benchmark, make_retargetable

from openpilot.common.transformations.model import MEDMODEL_INPUT_SIZE
from openpilot.selfdrive.modeld.parallax.vision.window import SIZES, window_bytes


def warp(window, M_inv, start, dst_shape, src_shape, columns):
  """window: the pixels as sent, columns a row. start: row and column of its first pixel in the whole picture"""
  w_dst, h_dst = dst_shape
  h_src, w_src = src_shape
  x = Tensor.arange(w_dst).reshape(1, w_dst).expand(h_dst, w_dst).reshape(-1)
  y = Tensor.arange(h_dst).reshape(h_dst, 1).expand(h_dst, w_dst).reshape(-1)
  src_x = M_inv[0, 0] * x + M_inv[0, 1] * y + M_inv[0, 2]
  src_y = M_inv[1, 0] * x + M_inv[1, 1] * y + M_inv[1, 2]
  src_w = M_inv[2, 0] * x + M_inv[2, 1] * y + M_inv[2, 2]
  col = Tensor.round(src_x / src_w).clip(0, w_src - 1).cast('int') - start[1]
  row = Tensor.round(src_y / src_w).clip(0, h_src - 1).cast('int') - start[0]
  return window[(row * columns + col).clip(0, window.shape[0] - 1)]


def prepare(data, M_inv, start, size, cam_w, cam_h):
  (h, w), (model_w, model_h) = size, MEDMODEL_INPUT_SIZE
  M_inv_uv = M_inv * Tensor([[1.0, 1.0, 0.5], [1.0, 1.0, 0.5], [2.0, 2.0, 1.0]], device=Device.DEFAULT)
  uv = data[h * w:].reshape(h // 2, w)
  with Context(SPLIT_REDUCEOP=0):
    planes = [warp(data[:h * w], M_inv, start, (model_w, model_h), (cam_h, cam_w), w).realize()]
    planes += [warp(uv[:, i::2].flatten(), M_inv_uv, start // 2, (model_w // 2, model_h // 2), (cam_h // 2, cam_w // 2), w // 2).realize() for i in (0, 1)]
  return frames_to_tensor(Tensor.cat(*planes).reshape((model_h * 3 // 2, model_w)))


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('width', type=int)
  parser.add_argument('height', type=int)
  parser.add_argument('output')
  args = parser.parse_args()
  sizes = [window_bytes(s) for s in SIZES]
  specs = {'input_frame': ((sum(sizes),), np.dtype(np.uint8).str, Device.DEFAULT), 'M_inv': ((2, 3, 3), np.dtype(np.float32).str, Device.DEFAULT),
           'start': ((2, 2), np.dtype(np.int32).str, Device.DEFAULT)}

  def make_inputs(seed):
    rng = np.random.default_rng(seed)

    def initialize(views):
      views['input_frame'][:] = rng.integers(0, 256, views['input_frame'].shape, dtype=np.uint8)
      views['M_inv'][:] = np.eye(3) + rng.standard_normal((2, 3, 3)) * 1e-4
      views['start'][:] = 0
    return allocate_inputs(specs, initialize)

  @TinyJit(prune=True)
  def run(input_frame, M_inv, start):
    parts = (input_frame[:sizes[0]], input_frame[sizes[0]:])
    return Tensor.stack(*(prepare(parts[i], M_inv[i], start[i], SIZES[i], args.width, args.height) for i in (0, 1)))

  expected = benchmark(run, **(inputs := make_inputs(42)))
  for _ in range(3):
    np.testing.assert_array_equal(benchmark(run, **inputs), expected)
  with np.testing.assert_raises(AssertionError):
    np.testing.assert_array_equal(benchmark(run, **make_inputs(43)), expected)
  make_retargetable(run)
  with open(args.output, 'wb') as f:
    pickle.dump({'metadata': {}, 'run': run, 'input_specs': specs}, f)
