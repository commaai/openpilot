"""The net of the Reality View in tinygrad, on the default device: the same network as in training, from one weights file (view.npz).
look() puts a moment into the memory: a block of street around the car (80 cells across, 10 heights) that lies still on the road while
the car moves in it, the road alone in finer cells, and a ring of what is far away.
draw() makes the picture from any place: along each of its rays it adds up what stands there. Our own car has a small block of its own.
Both are cut into stages, each jitted by itself."""
import numpy as np
from tinygrad import Tensor, TinyJit

from .lens import BEND as BEND_4, FLAT, ROUND, USUAL, WIDEST, Lens
from .pose import FOCAL, HEIGHT, WIDTH, axes, swung

NY, NZ = 80, 10   # cells of the block: across, up
BEND, CELL = 9., .46   # m: the cells are CELL wide near the car and grow with the distance from it
TOP, TOP_BEND = 10., 1.7   # m
STEPS = np.geomspace(2.5, 95., 48).astype(np.float32)   # m along each ray
RING_W, RING_H = 144, 20   # cells of the ring: 2.5 degrees each, 12 degrees down to 38 up
CROP_W, CROP_H = 128, 64   # cells of what the features say about each of the two pictures (512 x 256) that the driving model sees
CAMERA_UP = 1.22   # m
W, H = WIDTH // 4, HEIGHT // 4   # rays
NEW_LENS = .0017   # radians: the tables for the wide picture are made anew when the calibration has moved so much
NEW_BLOCK_M, NEW_BLOCK_TURN = 6., .35   # the block is laid anew under the car after so many m or radians
FAR = float(np.log(95.))
ROAD_Y, ROAD_CELL = 192, .15   # the road alone, finer: cells across, m
OWN = 40, 20, 9   # cells of our own car, which has a small block of its own: ahead, across, up
WIDER = -W % 8   # empty columns: the comma's chip is three times slower with a width that is no multiple of 8
OWN_STEPS, OWN_RAYS = 14, 4096   # places on each ray in it, and the most rays that go through it


def cell(x, zero):
  return np.arcsinh(x / BEND) * BEND / CELL + zero


def corners(x, y, w, h):
  """places x, y (cells, 0 is the middle of the first) in a table of w x h, held at its edge -> 4 places and their weights"""
  x, y = x.clip(0, w - 1), y.clip(0, h - 1)
  a, b = np.floor(x), np.floor(y)
  i = [np.minimum(b + q, h - 1) * w + np.minimum(a + p, w - 1) for q in (0, 1) for p in (0, 1)]
  v = [(x - a if p else 1 - x + a) * (y - b if q else 1 - y + b) for q in (0, 1) for p in (0, 1)]
  return np.stack(i).astype(np.int32), np.stack(v).astype(np.float32)


def in_flat(ahead, right, down, lens):
  """lens.py in_flat for Tensors"""
  left, low = lens[9], lens[10]
  a, u, v = ahead - left * right + low * down, right + left * ahead, down - low * ahead
  r = (u.square() + v.square() + 1e-9).sqrt().contiguous()
  o = (np.pi / 2 - (a / r).atan()).contiguous()
  o2 = o.square()
  q = ROUND / FLAT * o * (1 + o2 * (BEND_4[0] + o2 * (BEND_4[1] + o2 * (BEND_4[2] + o2 * BEND_4[3])))) / r
  u, v = (u * q).contiguous(), (v * q).contiguous()
  w = [lens[j] + lens[3 + j] * u + lens[6 + j] * v for j in range(3)]
  return (o < WIDEST).where(w[0], -1.), w[1], w[2]


def between(a, b, w, h):
  """places a, b (Tensors: columns and rows, 0 is the middle of the first) in a table of w x h, held at its edge
  -> 4 times the number of a cell of the table and its weight. The chip works them out: on the small cores that took long, and slowed the driving down"""
  a, b = a.clip(0, w - 1), b.clip(0, h - 1)
  a0, b0 = a.cast('int32').contiguous(), b.cast('int32').contiguous()
  fa, fb = (a - a0).contiguous(), (b - b0).contiguous()
  return [((b0 + q).clip(0, h - 1) * w + (a0 + p).clip(0, w - 1), (fa if p else 1 - fa) * (fb if q else 1 - fb)) for q in (0, 1) for p in (0, 1)]


def log_m(x, y, z):
  """log m from the car's camera"""
  return ((x.square() + y.square() + (z - CAMERA_UP).square()).maximum(.05).log() / 2).contiguous()


class View:
  def __init__(self, path):
    f = np.load(path)

    def load(a):
      return Tensor(np.ascontiguousarray(a, np.float32)).realize()
    self.w = {k[2:]: load(f[k]).half().realize() for k in f.files if k.startswith('w.')}
    self.nx, self.car_x, self.road_nx = (int(a) for a in f['conf'][:3])   # cells ahead of the block, the car's among them, and of the road
    self.road_back, self.far_clear = (float(a) for a in f['conf'][3:5])   # m of road behind the car
    self.box = f['box']   # [2, 3] our car: two corners
    self.lens = None
    self.crops = f['crops']   # [2, 3, 3] lens of the two pictures
    self.c, self.c_ring = self.w['gate.weight'].shape[0], self.w['ring_gate.weight'].shape[0]
    self.c_road = self.w['on_road.5.weight'].shape[0] // 2
    self.f = self.w['crops.weight'].shape[0] // 2 - 2
    self.c_look = f['w.think.3.weight'].shape[0] // NZ - 1
    # the cells' places in m
    self.x = BEND * np.sinh((np.arange(self.nx) - self.car_x) * CELL / BEND)
    self.y = BEND * np.sinh((np.arange(NY) - (NY - 1) / 2) * CELL / BEND)
    self.z = TOP * (np.arange(NZ) / (NZ - 1)) ** TOP_BEND
    self.calibrate(USUAL)
    y, x = np.mgrid[:H, :W] + .5
    self.rays = np.stack((np.ones_like(x), (x * 4 - WIDTH / 2) / FOCAL, (y * 4 - HEIGHT / 2) / FOCAL), -1).reshape(-1, 3)
    self.steps = load(STEPS)
    self.thick = load(np.sqrt(np.diff(STEPS, append=STEPS[-1] * 1.08)))
    self.at_x, self.at_y, self.at_z = (load(a) for a in (self.x, self.y, self.z))
    self.road_x, self.road_y = load((np.arange(self.road_nx) + .5) * ROAD_CELL - self.road_back), load((np.arange(ROAD_Y) + .5 - ROAD_Y / 2) * ROAD_CELL)
    y, x = np.mgrid[:2 * H, :2 * W] + .5
    self.rays_2 = load(np.stack((np.ones_like(x), (x * 2 - WIDTH / 2) / FOCAL, (y * 2 - HEIGHT / 2) / FOCAL), -1).reshape(-1, 3))
    self.own_box, cells = f['own_box'], int(np.prod(OWN))   # [2, 3] m of the car's frame
    # the channels last, with some empty cells at the end: the comma's chip only reads a table as a picture, which is much faster, when its size fits
    more = -cells % 256
    self.w['own'] = load(np.pad(f['w.own'].reshape(-1, cells).T, ((0, more), (0, 0))))
    self.w['lamps'] = load(np.pad(f['w.lamps'].reshape(3, -1, cells).transpose(0, 2, 1), ((0, 0), (0, more), (0, 0))))
    # the channels of think's last layer to a multiple of 16, as the chip likes them
    more = -len(f['w.think.3.bias']) % 16
    self.w['think.3.weight'], self.w['think.3.bias'] = (load(np.pad(f['w.think.3.' + k], ((0, more), *[(0, 0)] * n))) for k, n in (('weight', 3), ('bias', 0)))
    self.stages = {name: TinyJit(getattr(self, '_' + name)) for name in (
      'eyes_8', 'eyes_16', 'eyes_32', 'eyes_64', 'after', 'anew', 'anew_road', 'lift', 'keep', 'around', 'lay', 'think',
      'solid', 'march', 'paint', 'own', 'join', 'body', 'up_1', 'up_2')}
    self.stage = ''   # the one that runs
    self.ms = {}   # what each part of its programs takes, by stage and place in it (programs.py)
    self.forget()

  def calibrate(self, rpy):
    """rpy: openpilot's live calibration. From it, the first guess for each cell of the two pictures: log m from the camera to the road"""
    if self.lens is not None and np.abs(rpy - self.lens.rpy).max() < NEW_LENS:
      return
    self.lens, out = Lens(rpy), []
    v, u = np.meshgrid((np.arange(CROP_H) + .5) * 256 / CROP_H, (np.arange(CROP_W) + .5) * 512 / CROP_W, indexing='ij')
    for j, k in enumerate(self.crops):
      d = np.ones_like(u), (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
      ahead, right, down = self.lens.true(*d) if j else d
      out.append(np.log(np.clip(CAMERA_UP / np.maximum(down / ahead, 1e-3), 1, 40) * np.sqrt(1 + (right / ahead) ** 2 + (down / ahead) ** 2)))
    self.flat = Tensor(np.stack(out).reshape(2, -1, 1).astype(np.float32)).realize()
    self.eye_lens = Tensor(np.float32([*self.lens.turned.ravel(), self.lens.left, self.lens.down])).realize()

  def forget(self):
    self.map = Tensor.zeros(1, self.c, self.nx, NY).contiguous().realize()
    self.ring = Tensor.zeros(1, self.c_ring, RING_H, RING_W).contiguous().realize()
    self.road = Tensor.zeros(1, self.c_road, self.road_nx, ROAD_Y).contiguous().realize()
    self.block_now = None
    self.lit = None   # the lamps, and our own car with them
    self.off = np.zeros(3)   # where the car stands in the block: m ahead, m left, radians left
    self.turned = 0.   # radians that the car has turned in the ring

  def run(self, stage, *x):
    self.stage = stage
    return self.stages[stage](*x)

  # layers
  def conv(self, name, x, groups=1):
    w = self.w[name + '.weight']
    return x.conv2d(w, self.w[name + '.bias'], groups=groups, padding=w.shape[-1] // 2)

  def res(self, name, x):
    return x + self.w[name + '.s'] * self.conv(name + '.c', self.conv(name + '.b', self.conv(name + '.a', x, groups=x.shape[1])).silu())

  def double(self, x):
    """twice the size, smooth. Stored, or the next layer would do this work again for each of its places"""
    return x.contiguous().interpolate((2 * x.shape[2], 2 * x.shape[3])).contiguous()

  def up(self, name, x):
    """twice the size, smooth"""
    x = self.conv(name + '.c', x)
    x = self.double(x)
    return x + self.conv(name + '.d', x, groups=x.shape[1])

  def take(self, f, i, w):
    """f [cells, c] at places i [4, p] with weights w [4, p] -> [p, c]. The channels last: the chip reads four of them at once"""
    return self.read(f, zip(i, w, strict=True))

  def read(self, f, cells):
    return sum(f[i] * w.unsqueeze(1) for i, w in cells)

  def in_pictures(self, x, y, z, lens):
    """places of the car's frame (Tensors) -> for each of the two pictures: the cells around each place and their weights, is it inside"""
    out = []
    for j, k in enumerate(self.crops):
      ahead, right, down = in_flat(x, -y, CAMERA_UP - z, lens) if j else (x, -y, CAMERA_UP - z)
      d = ahead.maximum(.02 if j else .1)
      u, v = float(k[0, 0]) * right / d + float(k[0, 2]), float(k[1, 1]) * down / d + float(k[1, 2])
      on = (x > .5) & (ahead > .02) & (u > 0) & (u < 512) & (v > 0) & (v < 256)
      out.append((between(u * CROP_W / 512 - .5, v * CROP_H / 256 - .5, CROP_W, CROP_H), on.cast('float32').contiguous()))
    return out

  def on_road(self, x, y):
    """places of the block's frame (Tensors) -> the road's cells around each and their weights, 0 outside"""
    a, b = (x + self.road_back) / ROAD_CELL - .5, y / ROAD_CELL + ROAD_Y / 2 - .5
    inside = (a > -.5) & (a < self.road_nx - .5) & (b > -.5) & (b < ROAD_Y - .5)
    edge = (1 + a.minimum(self.road_nx - 1 - a)).clip(0, 1) * (1 + b.minimum(ROAD_Y - 1 - b)).clip(0, 1)
    return between(b, a, ROAD_Y, self.road_nx), (inside.cast('float32') * edge).contiguous()

  # the stages of look
  def _eyes_8(self, c, g):
    x = c.transpose(1, 2).reshape(1, 24, 8, 16).cat(g.transpose(1, 2).reshape(1, 512, 4, 8).repeat_interleave(2, 2).repeat_interleave(2, 3), dim=1)
    x = self.conv('pupil.start', ((x - self.w['pupil.mean']) / self.w['pupil.std']).clip(-10, 10)) + self.w['pupil.place']
    for i in range(4):
      x = self.res(f'pupil.up.{i}', x)
    return x.contiguous().realize()

  def _eyes_16(self, x):
    x = self.up('pupil.up.4', x)
    for i in (5, 6, 7):
      x = self.res(f'pupil.up.{i}', x)
    return x.contiguous().realize()

  def _eyes_32(self, x):
    x = self.up('pupil.up.8', x)
    for i in (9, 10, 11):
      x = self.res(f'pupil.up.{i}', x)
    return x.contiguous().realize()

  def _eyes_64(self, x):
    x = self.up('pupil.up.12', x)
    for i in (13, 14):
      x = self.res(f'pupil.up.{i}', x)
    return x.contiguous().realize()

  def _after(self, x, flat):
    """-> [2, cells, f + 2]: what the features say about each cell of the two pictures, how unsure its distance is, and how far it is (both log m)"""
    x = self.res('after.2', self.res('after.1', self.conv('after.0', self.conv('pupil.last', x))))
    x = self.conv('crops', x).reshape(2, self.f + 2, -1).transpose(1, 2)
    # tinygrad: only a flat one can be stored in another order
    return x[..., :-2].cat((x[..., -2:-1] - 2.6).clip(-3, .5), (flat + x[..., -1:]).clip(-.5, 5), dim=2).flatten().contiguous().realize()

  def _anew(self, m, i, w):
    m = m.reshape(self.c, -1)
    return sum(m[:, i[j]] * w[j] for j in range(4)).reshape(1, self.c, self.nx, NY).contiguous().realize()

  def _anew_road(self, m, off):
    m = m.reshape(self.c_road, -1)
    x, y = self.road_x.reshape(-1, 1), self.road_y.reshape(1, -1)
    cells, on = self.on_road((off[0] + off[2] * x - off[3] * y).flatten(), (off[1] + off[3] * x + off[2] * y).flatten())
    return (sum(m[:, i] * w for i, w in cells) * on).reshape(1, self.c_road, self.road_nx, ROAD_Y).contiguous().realize()

  def _lift(self, q, off, lens):
    """each place of the block reads what the two pictures show there. off [x, y, cos, sin] of the car in the block"""
    q, out, sees = q.reshape(2, -1, self.f + 2), [], 0
    x, y = self.at_x.reshape(-1, 1, 1) - off[0], self.at_y.reshape(1, -1, 1) - off[1]
    x, y, z = (a.expand(self.nx, NY, NZ).flatten() for a in (off[2] * x + off[3] * y, off[2] * y - off[3] * x, self.at_z.reshape(1, 1, -1)))
    far = log_m(x, y, z)
    for j, (cells, on) in enumerate(self.in_pictures(x, y, z, lens)):
      on = on.unsqueeze(1)
      y = (self.read(q[j], cells) * on).contiguous()
      gap = far.unsqueeze(1) - y[:, -1:]   # 0: on what is seen there, less: in the air before it, more: hidden behind it
      sees = (on * ((.4 - gap) / .1).sigmoid()).maximum(sees)
      wide = y[:, -2:-1].exp().maximum(.05)
      out += [y[:, :-2], y[:, :-2] * (-(gap / (2 * wide)).square()).exp(), gap.clip(-1, 1) * on, on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, self.nx, NY * NZ)
    y = self.conv('each.2', self.conv('each.0', y).silu()).contiguous()
    y = y.reshape(-1, self.nx, NY, NZ).permute(0, 3, 1, 2).reshape(1, -1, self.nx, NY).contiguous()
    sees = sees.reshape(1, 1, self.nx, NY, NZ).max(-1)   # is any height of the column in view, not behind something
    return self.res('into.1', self.conv('into.0', y)).contiguous().realize(), sees.contiguous().realize()

  def _keep(self, m, new, sees):
    def store(x):   # the channels last: the chip likes it for a layer that takes each channel by itself
      return x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    x = store(m.cat(new, dim=1))
    x = store(x + store(self.conv('near', x, groups=x.shape[1])))
    k, new = (self.conv('gate', x).sigmoid() * sees).contiguous(), self.conv('new', x).tanh().contiguous()
    m.assign((m * (1 - k) + new * k).contiguous()).realize()

  def _around(self, ring, q, i, w, seen):
    q, out = q.reshape(2, -1, self.f + 2), []
    for j in range(2):
      on = seen[j].unsqueeze(1)
      out += [(self.take(q[j], i[j], w[j])[:, :-2] * on).contiguous(), on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, RING_H, RING_W)
    x = ring.cat(self.conv('into_ring.2', self.conv('into_ring.0', y).silu()), dim=1).contiguous()
    k = self.conv('ring_gate', x).sigmoid() * seen.max(0).reshape(1, 1, RING_H, RING_W)
    ring.assign((ring * (1 - k) + self.conv('ring_new', x).tanh() * k).contiguous()).realize()

  def _lay(self, road, q, off, lens):
    """the road's own cells: only where the pictures show the road itself, not something that stands over it"""
    q, out = q.reshape(2, -1, self.f + 2), []
    x, y = self.road_x.reshape(-1, 1) - off[0], self.road_y.reshape(1, -1) - off[1]
    x, y = (off[2] * x + off[3] * y).flatten(), (off[2] * y - off[3] * x).flatten()
    z = Tensor.zeros(1)
    far, pictures = log_m(x, y, z), self.in_pictures(x, y, z, lens)
    for j, (cells, on) in enumerate(pictures):
      on = on.unsqueeze(1)
      y = (self.read(q[j], cells) * on).contiguous()
      k = (-((far.unsqueeze(1) - y[:, -1:]) / (2 * y[:, -2:-1].exp().maximum(.05))).square()).exp() * on
      out += [y[:, :-2] * k, k, on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, self.road_nx, ROAD_Y).cat(road, dim=1)
    y = self.conv('on_road.3', self.conv('on_road.2', self.conv('on_road.0', y).silu(), groups=48)).silu()
    y = self.conv('on_road.5', y)
    k = y[:, self.c_road:].sigmoid() * pictures[0][1].maximum(pictures[1][1]).reshape(1, 1, self.road_nx, ROAD_Y)
    road.assign((road * (1 - k) + y[:, :self.c_road].tanh() * k).contiguous()).realize()

  def _think(self, m):
    for i in range(3):
      m = self.res(f'think.{i}', m)
    m = self.conv('think.3', m).contiguous()[0, :(self.c_look + 1) * NZ].reshape(self.c_look + 1, -1)
    s = m[-1].reshape(NZ, self.nx, NY)
    s = s.stack(s[:, :, 1:].cat(s[:, :, -1:], dim=2), dim=-1)
    s = s.cat(s[1:].cat(s[-1:], dim=0), dim=-1)   # with its neighbours across and up: one read for four corners
    return m[:-1].transpose(0, 1).flatten().contiguous().realize(), s.flatten().contiguous().realize()

  # the stages of draw
  def way(self, eye, d, off):
    """eye [3], d [rays, 3]: the way of each ray, off [x, y, cos, sin] of the car in the block -> two ways to read the block at each step"""
    s = self.steps.reshape(-1, 1)
    px, py, pz = (eye[k] + d[:, k].reshape(1, -1) * s for k in range(3))
    x, y = off[0] + off[2] * px - off[3] * py, off[1] + off[3] * px + off[2] * py

    def back(x):
      return (x / BEND).asinh() * BEND / CELL
    a, b = back(x) + self.car_x, back(y) + (NY - 1) / 2
    c = (pz / TOP).clip(0, 1.2) ** (1 / TOP_BEND) * (NZ - 1)
    inside = ((pz > -.6) & (pz < TOP + .5) & (a > -.5) & (a < self.nx - .5) & (b > -.5) & (b < NY - .5)).cast('float32').contiguous()
    a, b, c = a.clip(0, self.nx - 1), b.clip(0, NY - 1), c.clip(0, NZ - 1)
    a0, b0, c0 = (t.cast('int32').contiguous() for t in (a, b, c))
    fa, fb, fc = (a - a0).contiguous(), (b - b0).contiguous(), (c - c0).contiguous()

    def at(p, f, k):
      """f [cells of the block, channels] times k, between the four cells of the lower or of the upper layer"""
      out = 0
      for q in (0, 1):
        for r in (0, 1):
          j = ((c0 + p).clip(0, NZ - 1) * self.nx + (a0 + q).clip(0, self.nx - 1)) * NY + (b0 + r).clip(0, NY - 1)
          v = (fc if p else 1 - fc) * (fa if q else 1 - fa) * (fb if r else 1 - fb) * k
          out = out + f[j] * v.unsqueeze(-1)
      return out

    def between(f):
      """f [cells of the block, 4], each with its neighbours, between the eight cells"""
      w = Tensor.stack((1 - fc) * (1 - fb), (1 - fc) * fb, fc * (1 - fb), fc * fb, dim=-1).contiguous()
      j = [((c0 * self.nx + (a0 + q).clip(0, self.nx - 1)) * NY + b0).contiguous() for q in (0, 1)]
      return ((f[j[0]] * w).sum(-1) * (1 - fa) + (f[j[1]] * w).sum(-1) * fa).contiguous()
    return at, between, inside, pz

  def _solid(self, solid, eye, d, off, free):
    """-> how much of what is at each step gets to the eye [steps, rays], all of it, and log m to it [rays]"""
    _, between, inside, pz = self.way(eye, d, off)
    solid = between(solid.reshape(-1, 4))
    way = self.steps.reshape(-1, 1) * d.square().sum(1).sqrt().reshape(1, -1)   # m
    clear = (1 - (way - free) / 1.5).clip(0, 1) * ((pz - .5) / .5).clip(0, 1)   # what stands right before the camera is left out
    solid = (solid.maximum(0) + (1 + (-solid.abs()).exp()).log()) * 3 * self.thick.reshape(-1, 1) * inside * (1 - clear)
    solid = solid.contiguous()
    k = ((-(solid.cumsum(0) - solid)).exp() * (1 - (-solid).exp())).contiguous()
    full = k.sum(0).contiguous()
    return k.realize(), full.realize(), ((k * self.steps.log().reshape(-1, 1)).sum(0) + (1 - full) * FAR).contiguous().realize()

  def _march(self, look, k, eye, d, off):
    at, _, _, _ = self.way(eye, d, off)
    look = look.reshape(-1, self.c_look)
    return (at(0, look, k).sum(0).contiguous() + at(1, look, k).sum(0).contiguous()).contiguous().realize()   # [rays, channels]

  def _paint(self, lamps):
    """our own car with these lamps lit"""
    return (self.w['own'][:, :-1] + (self.w['lamps'] * lamps.reshape(3, 1, 1)).sum(0)).contiguous().realize()

  def _own(self, own, eye, d, start, step):
    """our own car. start [rays]: m to its block, step [rays]: m between two places in it, 0: the ray does not meet it
    -> what each ray sees of it [rays, channels], how much of the ray it covers [rays]"""
    t = start.reshape(1, -1) + step.reshape(1, -1) * (Tensor.arange(OWN_STEPS).reshape(-1, 1) + .5)
    i, f = [], []
    for a, n in enumerate(OWN):
      x = (((eye[a] + d[:, a].reshape(1, -1) * t - float(self.own_box[0][a])) / float(self.own_box[1][a] - self.own_box[0][a])) * n - .5).clip(0, n - 1)
      i.append(x.cast('int32').contiguous())
      f.append((x - i[-1]).contiguous())

    def at(p, v, k=1):
      out = 0
      for q in (0, 1):
        for r in (0, 1):
          j = ((i[2] + p).clip(0, OWN[2] - 1) * OWN[1] + (i[1] + q).clip(0, OWN[1] - 1)) * OWN[0] + (i[0] + r).clip(0, OWN[0] - 1)
          w = (f[2] if p else 1 - f[2]) * (f[1] if q else 1 - f[1]) * (f[0] if r else 1 - f[0]) * k
          out = out + v[j] * (w.unsqueeze(-1) if v.ndim == 2 else w)
      return out
    s = self.w['own'][:, -1].contiguous()
    s = at(0, s).contiguous() + at(1, s).contiguous()
    s = ((s.maximum(0) + (1 + (-s.abs()).exp()).log()) * 6 * step.reshape(1, -1) * d.square().sum(1).sqrt().reshape(1, -1)).contiguous()
    k = ((-(s.cumsum(0) - s)).exp() * (1 - (-s).exp())).contiguous()
    return (at(0, own, k).sum(0).contiguous() + at(1, own, k).sum(0).contiguous()).contiguous().realize(), k.sum(0).clip(0, 1).contiguous().realize()

  def _join(self, look, full, depth, own, cover, which, ring, i, w, more):
    """which: the number of each ray among those of our own car"""
    own, cover = own.cat(Tensor.zeros(1, self.c_look))[which].contiguous(), cover.cat(Tensor.zeros(1))[which].contiguous()
    left = (1 - cover).unsqueeze(1)
    far = self.take(ring.reshape(self.c_ring, -1).transpose(0, 1).contiguous(), i, w) * (1 - full).unsqueeze(1)
    x = Tensor.cat(look * left + own, far * left, *(a.unsqueeze(1) for a in (full, *more[:3], depth / 3 - 1, more[3])), dim=1)
    x = x.transpose(0, 1).reshape(1, -1, H, W).pad((0, WIDER, 0, 0))
    return x.contiguous().realize(), cover.realize()

  def _body(self, x):
    inside = (Tensor.arange(W + WIDER) < W).cast('float32').contiguous()
    x = self.conv('see', x) * inside
    for i in range(6):
      x = self.res(f'body.{i}', x) * inside
    return x[..., :W].contiguous().realize()

  def _up_1(self, x, road, eye, turn, off, depth, cover):
    """turn [3, 3]: where the camera looks"""
    def finer(a):
      return self.double(a.reshape(1, 1, H, W)).reshape(-1, 1)
    # where each finer ray meets the road, log m to there
    d = [(self.rays_2 * turn[k]).sum(1).contiguous() for k in range(3)]
    t = (eye[2] / (-d[2]).maximum(1e-3)).contiguous()
    far = t.minimum(400).log()
    px, py = eye[0] + d[0] * t, eye[1] + d[1] * t
    cells, on = self.on_road(off[0] + off[2] * px - off[3] * py, off[1] + off[3] * px + off[2] * py)
    k = (on * (d[2] < -.01)).contiguous()
    q = self.read(road.reshape(self.c_road, -1).transpose(0, 1).contiguous(), [(i, w * k) for i, w in cells])
    on = (k > 0).cast('float32').unsqueeze(1).contiguous()
    q = Tensor.cat(q, on, (far.unsqueeze(1) - finer(depth)).clip(-1, 1) * on, finer(1 - cover), dim=1).transpose(0, 1).reshape(1, -1, 2 * H, 2 * W)
    x = self.up('up.0', x) + self.conv('lay.2', self.conv('lay.0', q).silu())
    return self.res('up.2', self.res('up.1', x)).contiguous().realize()

  def _up_2(self, x, cover):
    """-> colour, and how much our own car covers"""
    x = self.conv('up.6', self.up('up.4', x.silu()).silu()).sigmoid()
    x = x.cat(cover.reshape(1, 1, H, W).interpolate((HEIGHT, WIDTH)), dim=1)
    return (x * 255 + .5).clip(0, 255).cast('uint8')[0].permute(1, 2, 0).flatten().contiguous().realize()

  def _in_pictures(self, x, y, z):
    """places of the car's frame -> their cells in the two pictures and weights [2, 4, n], are they inside [2, n]"""
    out = []
    for j, k in enumerate(self.crops):
      ahead, right, down = self.lens.in_flat(x, -y, CAMERA_UP - z) if j else (x, -y, CAMERA_UP - z)
      d = np.maximum(ahead, .02 if j else .1)
      u, v = k[0, 0] * right / d + k[0, 2], k[1, 1] * down / d + k[1, 2]
      i, w = corners(u * CROP_W / 512 - .5, v * CROP_H / 256 - .5, CROP_W, CROP_H)
      out.append((i, w, np.float32((x > .5) & (ahead > .02) & (u > 0) & (u < 512) & (v > 0) & (v < 256))))
    return [np.stack(a) for a in zip(*out, strict=True)]

  def move(self, motion):
    """the car drove on, by this motion since the last call: m ahead, m left, radians left. What the memory holds stays on the road"""
    s, k = np.sin(self.off[2]), np.cos(self.off[2])
    self.off += k * motion[0] - s * motion[1], s * motion[0] + k * motion[1], motion[2]
    self.turned += motion[2]

  def stands(self):
    """the car in the block: m ahead, m left, cos and sin of its turn to the left"""
    return np.float32([*self.off[:2], np.cos(self.off[2]), np.sin(self.off[2])])

  def look(self, c, g):
    """c [1, 128, 24] and g [1, 32, 512]: the vision features of the frame up to which the car has moved"""
    def put(*a):
      return [Tensor(np.ascontiguousarray(x)).realize() for x in a]
    q = self.run('eyes_8', *put(c, g))
    for stage in ('eyes_16', 'eyes_32', 'eyes_64'):
      q = self.run(stage, q)
    q = self.run('after', q, self.flat)
    if np.hypot(*self.off[:2]) > NEW_BLOCK_M or abs(self.off[2]) > NEW_BLOCK_TURN:
      s, k = np.sin(self.off[2]), np.cos(self.off[2])
      x, y = (a.ravel() for a in np.meshgrid(self.x, self.y, indexing='ij'))
      a, b = cell(self.off[0] + k * x - s * y, self.car_x), cell(self.off[1] + s * x + k * y, (NY - 1) / 2)
      i, w = corners(b, a, NY, self.nx)
      inside = (a > -.5) & (a < self.nx - .5) & (b > -.5) & (b < NY - .5)
      edge = (1 + np.minimum(a, self.nx - 1 - a)).clip(0, 1) * (1 + np.minimum(b, NY - 1 - b)).clip(0, 1)   # nothing lies outside
      self.map.assign(self.run('anew', self.map, *put(i, (w * inside * edge).astype(np.float32)))).realize()
      self.road.assign(self.run('anew_road', self.road, *put(self.stands()))).realize()
      self.off[:] = 0
    off, = put(self.stands())
    new = self.run('lift', q, off, self.eye_lens)
    self.run('keep', self.map, *new)
    az = np.radians((np.arange(RING_W) + .5) * 2.5 - 180)[None] - self.turned
    el = np.radians((np.arange(RING_H) + .5) * 2.5 - 12)[:, None]
    x, y, z = (np.broadcast_to(400 * a, (RING_H, RING_W)).ravel() for a in (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    self.run('around', self.ring, q, *put(*self._in_pictures(x, y, z)))
    self.run('lay', self.road, q, off, self.eye_lens)
    self.block_now = self.run('think', self.map)

  def draw(self, eye, at, lamps=(0, 0, 0)):
    """lamps of our own car: brake, left, right blinker, 0 or 1 -> uint8 [HEIGHT, WIDTH, 4]: colour, and how much our own car covers"""
    d = self.rays @ axes(eye, at).T
    e = d / np.linalg.norm(d, axis=1, keepdims=True)
    x = (np.arctan2(e[:, 1], e[:, 0]) + self.turned) / (2 * np.pi) * RING_W + (RING_W - 1) / 2
    y = ((np.degrees(np.arcsin(e[:, 2].clip(-1, 1))) + 12) / 2.5 - .5).clip(0, RING_H - 1)
    a, b = np.floor(x), np.floor(y)
    i = np.stack([np.minimum(b + q, RING_H - 1) * RING_W + (a + p) % RING_W for q in (0, 1) for p in (0, 1)]).astype(np.int32)
    w = np.stack([(x - a if p else 1 - x + a) * (y - b if q else 1 - y + b) for q in (0, 1) for p in (0, 1)])
    more = np.concatenate((e.T, np.full((1, len(e)), eye[2] / 5)))
    out = np.linalg.norm(eye - np.clip(eye, *self.box))   # m from our car
    # where each ray goes into the block of our own car, and out of it
    p, q = ((b - eye) / np.where(np.abs(d) < 1e-6, 1e-6, d) for b in self.own_box)
    start, end = np.minimum(p, q).max(1).clip(.3), np.maximum(p, q).min(1)
    step = (end - start).clip(0) / OWN_STEPS * (out > 1.5)

    def put(*a):
      return [Tensor(np.ascontiguousarray(x, np.int32 if x.dtype == np.int32 else np.float32)).realize() for x in a]
    rays, place = d, eye
    eye, d, off, w, more, free, i = put(eye, d, self.stands(), w, more, np.array([self.far_clear if out > 15.5 else out - 2.5]), i)
    look, solid = self.block_now
    k, full, depth = self.run('solid', solid, eye, d, off, free)
    theirs = np.flatnonzero(step)[:OWN_RAYS]
    which = np.full(len(step), OWN_RAYS, np.int32)
    which[theirs] = np.arange(len(theirs))
    theirs = np.resize(theirs, OWN_RAYS) if len(theirs) else np.zeros(OWN_RAYS, np.int32)
    if self.lit is None or self.lit[0] != tuple(lamps):
      self.lit = tuple(lamps), self.run('paint', *put(np.array(lamps, np.float32)))
    own = self.run('own', self.lit[1], eye, *put(rays[theirs], start[theirs], step[theirs]))
    x, cover = self.run('join', self.run('march', look, k, eye, d, off), full, depth, *own, *put(which), self.ring, i, w, more)
    x = self.run('up_1', self.run('body', x), self.road, eye, *put(axes(place, at)), off, depth, cover)
    return self.run('up_2', x, cover).numpy().reshape(HEIGHT, WIDTH, 4)

  def warm_up(self, times=3):
    """runs everything, which makes the programs, then forgets"""
    for i in range(times):
      self.move((7., 0., 0.))
      self.look(np.zeros((1, 128, 24), np.float32), np.zeros((1, 32, 512), np.float32))
      self.draw(*swung(0.), lamps=(i, 0, 0))
    self.forget()
