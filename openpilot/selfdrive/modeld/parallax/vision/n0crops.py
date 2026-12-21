"""N0's encoder input on the CPU: both cameras' calibrated crops of the newest frame, Big's model crops, as the training store computes
them (dense_build.warp: cv2.warpPerspective nearest neighbour with the inverse map and a replicated border, 512 x 256 luma, 256 x 128
chroma), made straight from camerad's NV12 buffers: [2 cameras (narrow, wide), 6 planes (luma [::2, ::2], [1::2, ::2], [::2, 1::2],
[1::2, 1::2], U, V), 128, 256] uint8. Nearest neighbour only gathers, so the source index of every output pixel is computed once per warp
matrix in float64 and rounded half to even, as OpenCV's nearest warp does (equal to dense_build.warp on every pixel); each frame then
only gathers (1.7 ms for both cameras on a comma four's big core). The indices of a new matrix (the calibration changes about 4 times a
second; 25 ms of maths) are computed on a background thread on another core while the frames go on with the last ones; only the first
frame computes them in line."""
import os
import threading

import numpy as np

INDEX_CORES = {0, 1, 2, 3}   # the little cores: the index maths stays off modeld's core

LUMA = (256, 512)   # output rows, columns
CHROMA = (128, 256)
UV_SCALE = np.array([[1., 1., .5], [1., 1., .5], [2., 2., 1.]])


def source_index(m, out_hw, src_hw, stride, offset=0, channels=1):
  """flat indices into a camera buffer of each output pixel of an inverse-map nearest warp (cv2.warpPerspective INTER_NEAREST |
  WARP_INVERSE_MAP, BORDER_REPLICATE): rows of `stride` bytes from `offset`, `channels` interleaved bytes per source pixel"""
  h, w = out_hw
  y, x = np.mgrid[0:h, 0:w].astype(np.float64)
  m = np.asarray(m, np.float64)
  den = m[2, 0] * x + m[2, 1] * y + m[2, 2]
  den = np.where(den != 0., 1. / np.where(den != 0., den, 1.), 0.)
  sx = np.rint((m[0, 0] * x + m[0, 1] * y + m[0, 2]) * den).clip(0, src_hw[1] - 1).astype(np.int64)
  sy = np.rint((m[1, 0] * x + m[1, 1] * y + m[1, 2]) * den).clip(0, src_hw[0] - 1).astype(np.int64)
  return offset + sy * stride + sx * channels


def plane_indices(key):
  """the 6 planes' gather indices of one camera: key = (width, height, stride, uv_offset, matrix bytes)"""
  w, h, stride, uv_offset, m = key
  m = np.frombuffer(m, np.float32).reshape(3, 3).astype(np.float64)
  luma = source_index(m, LUMA, (h, w), stride)
  u = source_index(m * UV_SCALE, CHROMA, (h // 2, w // 2), stride, uv_offset, 2)
  return (luma[::2, ::2].ravel(), luma[1::2, ::2].ravel(), luma[::2, 1::2].ravel(), luma[1::2, 1::2].ravel(), u.ravel(), u.ravel() + 1)


class Crops:
  """planes(buffers, matrices) -> [2, 6, 128, 256] uint8 for the narrow and wide camera buffers (VisionBuf: width, height, stride,
  uv_offset, data) and their warp matrices (float32 [3, 3]); the gather indices are kept per camera until its matrix or frame layout
  changes. lag(): how many cameras still read the indices of an older matrix (a new one is being computed)"""
  def __init__(self, background=True):
    self.keys = [None, None]
    self.index = [None, None]
    self.wanted = [None, None]
    self.background = background
    self.lock = threading.Lock()
    self.out = np.zeros((2, 6, 128, 256), np.uint8)

  def _rebuild(self, cam, key):
    try:
      os.sched_setaffinity(0, INDEX_CORES)   # this thread only
    except (AttributeError, OSError):
      pass
    index = plane_indices(key)
    with self.lock:
      if self.wanted[cam] == key:
        self.index[cam], self.keys[cam] = index, key
      self.wanted[cam] = None if self.wanted[cam] == key else self.wanted[cam]

  def _indices(self, cam, buf, m):
    key = (buf.width, buf.height, buf.stride, buf.uv_offset, np.ascontiguousarray(m, np.float32).tobytes())
    with self.lock:
      current, wanted = self.keys[cam], self.wanted[cam]
    if key != current:
      # the first frame (or a new frame layout) computes in line; a new matrix is computed beside the frames
      if self.index[cam] is None or not self.background or (current is not None and current[:4] != key[:4]):
        self.index[cam], self.keys[cam] = plane_indices(key), key
      elif wanted is None:
        with self.lock:
          self.wanted[cam] = key
        threading.Thread(target=self._rebuild, args=(cam, key), daemon=True).start()
    return self.index[cam]

  def lag(self):
    with self.lock:
      return sum(w is not None for w in self.wanted)

  def planes(self, buffers, matrices):
    for cam, (buf, m) in enumerate(zip(buffers, matrices, strict=True)):
      data = np.frombuffer(buf.data, dtype=np.uint8)
      for p, ix in enumerate(self._indices(cam, buf, m)):
        np.take(data, ix, out=self.out[cam, p].reshape(-1))
    return self.out


class TwoFrames:
  """a two-frame encoder's input: planes(newest, frame_id) -> [2, 12, 128, 256] uint8, the newest frame's planes, then the planes of
  the frame before it (frame_id - 1), each warped with its own frame's matrix, as the training store holds them. Give it every frame
  that has crops. When the frame before has no crops (a skipped or invalid frame), the newest frame is also the frame before it (a zero
  difference), as training fills a missing previous frame."""
  def __init__(self):
    self.out = np.zeros((2, 12, 128, 256), np.uint8)
    self.last_id = None   # the frame id of the planes in out[:, :6]

  def planes(self, newest, frame_id):
    frame_id = int(frame_id)
    if self.last_id is not None and self.last_id == frame_id - 1:
      self.out[:, 6:] = self.out[:, :6]
    else:
      self.out[:, 6:] = newest
    self.out[:, :6] = newest
    self.last_id = frame_id
    return self.out
