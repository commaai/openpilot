"""Side-view ("edge") input of the Parallax head, NumPy: a small conv net over the two side strips (now and 10 frames
before), read by attention from the head's request vector, added to the root latent. Same network as training
(W/park54/fov/edgenet.py EdgeEncoder 'conv80t' + EdgeWide.edge_term); 25.6k encoder parameters, 8.6 M MACs per frame."""
import numpy as np

C = 32
SIZE = 80
LAYERS = ((5, 2, 2), (3, 2, 1), (3, 2, 1), (3, 2, 1))  # kernel, stride, padding of body.0 / 2 / 4 / 6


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
  The buffers are kept between calls: no allocation per frame, and no use from two threads at once."""
  def __init__(self, weight, bias, stride, pad, size):
    cout, cin, k, _ = weight.shape  # PyTorch layout
    self.out_size = out = (size + 2 * pad - k) // stride + 1
    self.weight = np.ascontiguousarray(weight.transpose(2, 3, 1, 0).reshape(k * k * cin, cout))
    self.bias = bias
    # the border stays 0, each call writes only the inside
    self.padded = np.zeros((2, size + 2 * pad, size + 2 * pad, cin), np.float32)
    self.inside = self.padded[:, pad:pad + size, pad:pad + size]
    sn, sh, sw, sc = self.padded.strides
    # the k pixels of one patch line are contiguous in memory: copy them as one run
    self.lines = np.lib.stride_tricks.as_strided(self.padded, (2, out, out, k, k * cin), (sn, stride * sh, stride * sw, sh, sc), writeable=False)
    self.patches = np.empty((2 * out * out, k * k * cin), np.float32)
    self.patches_view = self.patches.reshape(self.lines.shape)
    self.out = np.empty((2 * out * out, cout), np.float32)
    self.scratch = np.empty_like(self.out)

  def __call__(self):
    """Reads self.inside, returns [2 sides * out * out, cout]. The next call overwrites the result."""
    self.patches_view[...] = self.lines
    np.matmul(self.patches, self.weight, out=self.out)
    self.out += self.bias
    return self.out


class Edge:
  """Weights: the 'edge_*' entries of a training state dict (float32)."""
  def __init__(self, p):
    self.convs, size = [], SIZE
    for i, (_, stride, pad) in enumerate(LAYERS):
      self.convs.append(Conv(p[f"edge_enc.body.{2 * i}.weight"], p[f"edge_enc.body.{2 * i}.bias"], stride, pad, size))
      size = self.convs[-1].out_size
    self.position = p["edge_enc.position"][0]
    self.ask_w, self.ask_b = p["edge_ask.weight"], p["edge_ask.bias"]
    self.out_w = p["edge_out.weight"]

  def tokens(self, strips):
    """strips [2 times (now, 0.5 s before), 2 sides (left, right), 80, 80] uint8 -> [50, C]."""
    x = strips.reshape(4, SIZE * SIZE).astype(np.float32)
    x -= x.mean(axis=-1, keepdims=True)
    var = np.array([row @ row for row in x], np.float32)[:, None] / (SIZE * SIZE - 1)  # torch.std is the unbiased one
    x /= np.sqrt(var) + 4.
    x = x.reshape(2, 2, SIZE, SIZE)
    first = self.convs[0].inside  # [2 sides, 80, 80, 2 times]
    for t in range(2):
      first[0, :, :, t] = x[t, 0, :, ::-1]  # left is mirrored
      first[1, :, :, t] = x[t, 1]
    for conv, after in zip(self.convs, self.convs[1:], strict=False):
      after.inside[...] = _silu(conv(), conv.scratch).reshape(after.inside.shape)
    return self.convs[-1]() + self.position

  def term(self, ask, strips=None, tokens=None):
    """ask [C_ask] (the head's request after SiLU) -> [H] added to the root latent (before the .12 factor). Give the
    strips, or their tokens when they were computed earlier (modeld computes them while the GPU runs Big)."""
    if tokens is None:
      tokens = self.tokens(strips)
    q = (ask @ self.ask_w.T + self.ask_b).reshape(2, C)
    s = q @ tokens.T / np.float32(C ** .5)
    s = np.exp(s - s.max(axis=-1, keepdims=True))
    s /= s.sum(axis=-1, keepdims=True)
    return ((s @ tokens).reshape(-1) @ self.out_w.T).astype(np.float32)
