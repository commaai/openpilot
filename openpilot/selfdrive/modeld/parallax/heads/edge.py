"""Side-view encoder of the Parallax head, NumPy: a small conv net over the two side strips of one frame (that frame and 10
frames before) -> 50 tokens (5 x 5 per side). Same network as training (W/park54/fov/edgenet.py EdgeEncoder 'conv80t');
25.6k parameters, 8.6 M MACs per frame. The head reads the tokens of its 8 history slots as extra cells (heads/head.py)."""
import numpy as np

C = 32
SIZE = 80
LAYERS = ((5, 2, 2), (3, 2, 1), (3, 2, 1), (3, 2, 1))  # kernel, stride, padding of body.0 / 2 / 4 / 6


def scale(pictures, raw=False):
  """uint8 [..., SIZE, SIZE] -> float32, the same shape. raw: (brightness - 64) / 64, one rule for every picture; else each
  picture by its own mean and spread. The weights say which one they were trained with (side_new.raw)"""
  x = pictures.astype(np.float32)
  if raw:
    x -= 64.
    x /= 64.
    return x
  x = x.reshape(-1, SIZE * SIZE)
  x -= x.mean(axis=-1, keepdims=True)
  var = np.array([row @ row for row in x], np.float32)[:, None] / (SIZE * SIZE - 1)  # torch.std is the unbiased one
  x /= np.sqrt(var) + 4.
  return x.reshape(pictures.shape)


def _silu(x, half):
  """SiLU in place. half is scratch of the same shape. tanh has a NEON loop in NumPy, exp does not."""
  np.multiply(x, .5, out=half)
  np.tanh(half, out=half)
  half += 1.
  x *= half
  x *= .5
  return x


class Conv:
  """Channel-last conv for one input size. Each patch is one row of a matrix, so a layer is one matmul.
  The buffers are kept between calls: no allocation per frame, and no use from two threads at once. size: of a side strip (square, two of
  them at once), or (height, width) of one picture."""
  def __init__(self, weight, bias, stride, pad, size):
    cout, cin, k, _ = weight.shape  # PyTorch layout
    n, h, w = (2, size, size) if isinstance(size, int) else (1, *size)
    oh, ow = ((s + 2 * pad - k) // stride + 1 for s in (h, w))
    self.out_size = oh if isinstance(size, int) else (oh, ow)
    self.weight = np.ascontiguousarray(weight.transpose(2, 3, 1, 0).reshape(k * k * cin, cout))
    self.bias = bias
    # the border stays 0, each call writes only the inside
    self.padded = np.zeros((n, h + 2 * pad, w + 2 * pad, cin), np.float32)
    self.inside = self.padded[:, pad:pad + h, pad:pad + w]
    sn, sh, sw, sc = self.padded.strides
    # the k pixels of one patch line are contiguous in memory: copy them as one run
    self.lines = np.lib.stride_tricks.as_strided(self.padded, (n, oh, ow, k, k * cin), (sn, stride * sh, stride * sw, sh, sc), writeable=False)
    self.patches = np.empty((n * oh * ow, k * k * cin), np.float32)
    self.patches_view = self.patches.reshape(self.lines.shape)
    self.out = np.empty((n * oh * ow, cout), np.float32)
    self.scratch = np.empty_like(self.out)

  def __call__(self):
    """Reads self.inside, returns [2 sides * out * out, cout]. The next call overwrites the result."""
    self.patches_view[...] = self.lines
    np.matmul(self.patches, self.weight, out=self.out)
    self.out += self.bias
    return self.out


class Encoder:
  """Weights: the '<prefix>.*' entries of a training state dict (float32), prefix 'side_enc' (arm C) or 'edge_enc'."""
  def __init__(self, p, prefix="side_enc", raw=False):
    self.raw = raw
    self.convs, size = [], SIZE
    for i, (_, stride, pad) in enumerate(LAYERS):
      self.convs.append(Conv(p[f"{prefix}.body.{2 * i}.weight"], p[f"{prefix}.body.{2 * i}.bias"], stride, pad, size))
      size = self.convs[-1].out_size
    self.position = p[f"{prefix}.position"][0]

  def tokens(self, strips):
    """strips [2 times (now, 0.5 s before), 2 sides (left, right), 80, 80] uint8 -> new array [50, C]."""
    x = scale(strips, self.raw)
    first = self.convs[0].inside  # [2 sides, 80, 80, 2 times]
    for t in range(2):
      first[0, :, :, t] = x[t, 0, :, ::-1]  # left is mirrored
      first[1, :, :, t] = x[t, 1]
    for conv, after in zip(self.convs, self.convs[1:], strict=False):
      after.inside[...] = _silu(conv(), conv.scratch).reshape(after.inside.shape)
    return self.convs[-1]() + self.position


class FrameEncoder:
  """Whole driver-camera frame encoder (W/park54/fov/fixed/armc.py FrameEncoder), NumPy: the frame and the frame 10 before, raw
  luma resized to 96 x 160, per-frame contrast normalisation, 4 stride-2 convs -> 6 x 10 = 60 tokens [60, C]. Weights: 'dcam_enc.*'."""
  H, W = 96, 160

  def __init__(self, p, prefix="dcam_enc"):
    self.layers = []
    h, w = self.H, self.W
    for i, (k, stride, pad) in enumerate(LAYERS):
      weight, bias = p[f"{prefix}.body.{2 * i}.weight"], p[f"{prefix}.body.{2 * i}.bias"]
      cout, cin = weight.shape[:2]
      oh, ow = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
      padded = np.zeros((h + 2 * pad, w + 2 * pad, cin), np.float32)
      sh, sw, sc = padded.strides
      lines = np.lib.stride_tricks.as_strided(padded, (oh, ow, k, k * cin), (stride * sh, stride * sw, sh, sc), writeable=False)
      self.layers.append((padded[pad:pad + h, pad:pad + w], lines, np.empty((oh * ow, k * k * cin), np.float32),
                          np.ascontiguousarray(weight.transpose(2, 3, 1, 0).reshape(k * k * cin, cout)), bias, (oh, ow, cout)))
      h, w = oh, ow
    self.position = p[f"{prefix}.position"][0]

  def tokens(self, frames):
    """frames [2 times (now, 10 frames before), 96, 160] uint8 -> new array [60, C]."""
    x = frames.reshape(2, -1).astype(np.float32)
    x -= x.mean(axis=-1, keepdims=True)
    x /= np.sqrt(np.array([row @ row for row in x], np.float32)[:, None] / (x.shape[1] - 1)) + 4.
    self.layers[0][0][...] = x.reshape(2, self.H, self.W).transpose(1, 2, 0)
    for i, (_, lines, patches, weight, bias, shape) in enumerate(self.layers):
      patches.reshape(lines.shape)[...] = lines
      y = patches @ weight + bias
      if i + 1 < len(self.layers):
        _silu(y, np.empty_like(y))
        self.layers[i + 1][0][...] = y.reshape(shape)
    return y + self.position
