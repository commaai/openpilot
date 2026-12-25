"""N0 offline: the car's per-frame own-vision path, for feeds that are not the car (simulators, the report agents' replays, the rendered
gate). One call per camera frame, in modeld's order and with modeld's own functions: the wide camera's side strips of the frame are cut
and the source frame's pair encoded (prepare_side, for a head with a side view), the encoder outputs of the frame before go into the
head's context (n0_carry), this frame's crops (vision/n0crops.py, the car's warp) go through the encoder, this frame's forecast is made
from the context (begin, with the audio features when given), and the command is the head's (held through a short gap) or the neutral
one (n0_step, parallax_output, n0_fallback). The encoder is the package's ONNX source graph run through tinygrad's ONNX frontend (the
car compiles the same graph with it for the Chestnut) on this machine's device, or any callable planes -> features.
Test switches (never on the car): now_only (True: read the current frame only, also for a package without ctx.now_only), blank (the planes of the narrow
crop's outer thirds, of the wide crop, or both: luma 0, chroma 128, before the encoder), blank_strips (black side strips).

  n0 = N0Offline(ONNX)   # or N0Offline(encoder=callable)
  n0.warps(rpy_calib, narrow_intrinsics, wide_intrinsics)   # modeld's get_warp_matrix and the side strips, from the calibration
  action, plan, drives = n0.step(frame_id, timestamp_ns, v_ego, curvature, left_blinker, right_blinker, (narrow, wide), audio=...)
    narrow / wide: camera_buffer(y [h, w], uv [h / 2, w] interleaved) or anything with width, height, stride, uv_offset, data
    audio: parallax.audio.AudioBuffer.step's output (None: the head runs without audio, as modeld after an audio error)"""
import math
from types import SimpleNamespace

import numpy as np
from tinygrad.engine.jit import TinyJit
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.tensor import Tensor

from openpilot.cereal import log
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.parallax.vision.n0crops import Crops, TwoFrames
from openpilot.selfdrive.modeld.parallax.vision.side import SIZE, WIDE_SIZE, SideStrips
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

BLANKS = (None, 'narrow_outer', 'wide', 'both')


def camera_buffer(y, uv):
  """a camera buffer as camerad lays it out (nv12_info: stride, padded luma rows), from luma [h, w] and interleaved chroma [h / 2, w]"""
  h, w = y.shape
  stride, y_height, _, size = get_nv12_info(w, h)
  buf = np.zeros(size, np.uint8)
  buf[:stride * h].reshape(h, stride)[:, :w] = y
  buf[stride * y_height:stride * y_height + stride * (h // 2)].reshape(h // 2, stride)[:, :w] = uv
  return SimpleNamespace(width=w, height=h, stride=stride, uv_offset=stride * y_height, data=buf.tobytes())


def blank_planes(planes, blank):
  """the planes [2 (narrow, wide), 6 (4 luma, 2 chroma), 128, 256] with a part blanked: luma 0, chroma 128"""
  out = np.array(planes, np.uint8)
  cams = {'narrow_outer': (0,), 'wide': (1,), 'both': (0, 1)}[blank]
  for cam in cams:
    cols = np.r_[0:256 // 3, 256 - 256 // 3:256] if cam == 0 else slice(None)
    out[cam, :4, :, cols] = 0
    out[cam, 4:, :, cols] = 128
  return out


class TinygradEncoder:
  """the encoder graph through tinygrad's ONNX frontend (as the car compiles it), on this machine's default device: planes -> features"""
  def __init__(self, onnx):
    runner = OnnxRunner(onnx)
    self.run = TinyJit(lambda x: runner({'new_img': x})['features'].realize())

  def __call__(self, planes):
    return self.run(Tensor(np.ascontiguousarray(planes, np.uint8))).numpy()


class N0Offline:
  def __init__(self, onnx=None, encoder=None, now_only=False, blank=None, blank_strips=False):
    assert blank in BLANKS, blank
    self.runner = modeld.n0_runner()
    assert self.runner is not None, 'no N0 head in this tree'
    self.runner.context.now_only = self.runner.context.now_only or now_only
    self.crops = Crops(background=False)
    # a two-frame package (ctx.two_frame): the encoder reads this frame's crops and the frame before's, as modeld feeds it
    self.pair = TwoFrames() if modeld.two_frame(modeld.v4_weights()) else None
    self.encoder = encoder if encoder is not None else TinygradEncoder(onnx)
    self.blank, self.blank_strips = blank, blank_strips
    self.features = None   # (frame id, grid, early) of the frame before, as the encoder process answers
    self.matrices = self.rpy = self.side = None
    self.last_forecast = None   # this frame's forecast (heads.Forecast: prediction, plan), None when begin made none
    self.model_v2 = log.ModelDataV2.new_message()

  def warps(self, rpy_calib, narrow_intrinsics, wide_intrinsics):
    """the crops' warp matrices and the side strips from the calibration, as modeld makes them"""
    self.rpy = np.asarray(rpy_calib, np.float32)
    self.matrices = (get_warp_matrix(self.rpy, narrow_intrinsics, False).astype(np.float32),
                     get_warp_matrix(self.rpy, wide_intrinsics, True).astype(np.float32))
    if self.side is None and getattr(self.runner.heads, 'side', None) is not None:
      self.side = SideStrips(wide_intrinsics)

  def encode(self, buffers, frame_id):
    planes = self.crops.planes(buffers, self.matrices)
    if self.blank is not None:
      planes = blank_planes(planes, self.blank)
    if self.pair is not None:
      planes = self.pair.planes(planes, frame_id)
    f = np.asarray(self.encoder(planes), np.float32)
    return int(frame_id), f[:32].astype(np.float32), f[32:].astype(np.float32)

  def step(self, frame_id, timestamp_ns, v_ego, curvature, left_blinker, right_blinker, buffers, left_blindspot=False,
           right_blindspot=False, audio=None, encode=True):
    """one camera frame: (the command: log.ModelDataV2.Action, the head's plan [n, 6] or None, True while the head drives).
    encode=False gives the frame zero features without running the encoder: for a now-only head's warm-up frames, whose features
    no later frame reads"""
    assert self.matrices is not None, 'warps() first'
    runner = self.runner
    if self.side is not None:
      if self.blank_strips:
        self.side.calibrate(self.rpy)
        wide = buffers[1]
        luma = np.frombuffer(wide.data, dtype=np.uint8, count=wide.stride * wide.height).reshape(wide.height, wide.stride)
        black = np.zeros((SIZE, WIDE_SIZE), np.uint8) if runner.side_wide else None
        runner.prepare_side(frame_id, np.zeros_like(self.side.extract(luma[:, :wide.width])), wide=black)
      else:
        modeld.prepare_side(runner, self.side, self.rpy, buffers[1], frame_id)
    carried = modeld.n0_carry(runner, self.features)
    if not encode and self.pair is not None:   # the next frame's encoder input still holds this frame, as on the car
      self.pair.planes(self.crops.planes(buffers, self.matrices), frame_id)
    self.features = self.encode(buffers, frame_id) if encode else (int(frame_id), np.zeros((32, 256), np.float32),
                                                                      np.zeros((128, 256), np.float32))
    speed = float(v_ego)   # negative in reverse, as modeld gives it
    begun, forecast = False, None
    if math.isfinite(speed) and math.isfinite(curvature):
      try:
        runner.set_blindspot(left_blindspot, right_blindspot)
        begun, forecast = True, runner.begin(frame_id, timestamp_ns, speed, curvature, left_blinker, right_blinker, audio=audio)
      except Exception:
        runner.reset()
    self.last_forecast = forecast
    drives = modeld.n0_step(runner, self.model_v2, (begun, forecast), carried)
    action = modeld.parallax_output(runner, self.model_v2, modeld.n0_fallback(curvature))
    return action, (runner.last_plan if drives else None), drives
