"""N0 offline: the car's per-frame own-vision path, for feeds that are not the car (simulators, the report agents' replays, the rendered
gate). One call per camera frame, in modeld's order and with modeld's own functions: the encoder outputs of the frame before go into
the head's context (n0_carry), this frame's forecast is made from that context (begin), this frame's crops (vision/n0crops.py, the
car's warp) go through the encoder, and the command is the head's (held through a short gap) or the neutral one (n0_step,
parallax_output, n0_fallback). The encoder is the package's ONNX source graph run through tinygrad's ONNX frontend (the car compiles
the same graph with it for the Chestnut) on this machine's device, or any callable planes -> features.

  n0 = N0Offline(ONNX)   # or N0Offline(encoder=callable)
  n0.warps(rpy_calib, narrow_intrinsics, wide_intrinsics)   # modeld's get_warp_matrix, from the calibration
  action, plan, drives = n0.step(frame_id, timestamp_ns, v_ego, curvature, left_blinker, right_blinker, (narrow, wide))
    narrow / wide: camera_buffer(y [h, w], uv [h / 2, w] interleaved) or anything with width, height, stride, uv_offset, data"""
import math
from types import SimpleNamespace

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from openpilot.cereal import log
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.parallax.vision.n0crops import Crops
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info


def camera_buffer(y, uv):
  """a camera buffer as camerad lays it out (nv12_info: stride, padded luma rows), from luma [h, w] and interleaved chroma [h / 2, w]"""
  h, w = y.shape
  stride, y_height, _, size = get_nv12_info(w, h)
  buf = np.zeros(size, np.uint8)
  buf[:stride * h].reshape(h, stride)[:, :w] = y
  buf[stride * y_height:stride * y_height + stride * (h // 2)].reshape(h // 2, stride)[:, :w] = uv
  return SimpleNamespace(width=w, height=h, stride=stride, uv_offset=stride * y_height, data=buf.tobytes())


class TinygradEncoder:
  """the encoder graph through tinygrad's ONNX frontend (as the car compiles it), on this machine's default device: planes -> features"""
  def __init__(self, onnx):
    runner = OnnxRunner(onnx)
    self.run = TinyJit(lambda x: runner({'new_img': x})['features'].realize())

  def __call__(self, planes):
    return self.run(Tensor(np.ascontiguousarray(planes, np.uint8))).numpy()


class N0Offline:
  def __init__(self, onnx=None, encoder=None):
    self.runner = modeld.n0_runner()
    assert self.runner is not None, 'no N0 head in this tree'
    self.crops = Crops(background=False)
    self.encoder = encoder if encoder is not None else TinygradEncoder(onnx)
    self.features = None   # (frame id, grid, early) of the frame before, as the encoder process answers
    self.matrices = None
    self.model_v2 = log.ModelDataV2.new_message()

  def warps(self, rpy_calib, narrow_intrinsics, wide_intrinsics):
    """the crops' warp matrices from the calibration, as modeld makes them"""
    rpy = np.asarray(rpy_calib, np.float32)
    self.matrices = (get_warp_matrix(rpy, narrow_intrinsics, False).astype(np.float32),
                     get_warp_matrix(rpy, wide_intrinsics, True).astype(np.float32))

  def encode(self, buffers, frame_id):
    f = np.asarray(self.encoder(self.crops.planes(buffers, self.matrices)), np.float32)
    return int(frame_id), f[:32].astype(np.float32), f[32:].astype(np.float32)

  def step(self, frame_id, timestamp_ns, v_ego, curvature, left_blinker, right_blinker, buffers, left_blindspot=False,
           right_blindspot=False):
    """one camera frame: (the command: log.ModelDataV2.Action, the head's plan [n, 6] or None, True while the head drives)"""
    assert self.matrices is not None, 'warps() first'
    runner = self.runner
    carried = modeld.n0_carry(runner, self.features)
    speed = max(0., float(v_ego))
    begun, forecast = False, None
    if math.isfinite(speed) and math.isfinite(curvature):
      try:
        runner.set_blindspot(left_blindspot, right_blindspot)
        begun, forecast = True, runner.begin(frame_id, timestamp_ns, speed, curvature, left_blinker, right_blinker)
      except Exception:
        runner.reset()
    self.features = self.encode(buffers, frame_id)
    drives = modeld.n0_step(runner, self.model_v2, (begun, forecast), carried)
    action = modeld.parallax_output(runner, self.model_v2, modeld.n0_fallback(curvature))
    return action, (runner.last_plan if drives else None), drives
