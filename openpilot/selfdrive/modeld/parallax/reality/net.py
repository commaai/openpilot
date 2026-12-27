"""The net of the Reality View in tinygrad, on the default device: the same network as in training, from one weights file (view.npz).
look() puts a moment into the memory: a block of street around the car (80 cells across, 10 heights) that lies still on the road while
the car moves in it, the road alone in finer cells, and a ring of what is far away.
draw() makes the picture from any place: along each of its rays it adds up what stands there. Our own car has a small block of its own.
Both are cut into stages, each jitted by itself."""
import numpy as np
from tinygrad import Tensor, TinyJit

from .lens import BEND as BEND_4, FLAT, USUAL, WIDEST, Lens
from .pose import FOCAL, HEIGHT, WIDTH, axes, swung

NY, NZ = 80, 10   # cells of the block: across, up
BEND, CELL = 9., .46   # m: the cells are CELL wide near the car and grow with the distance from it
TOP, TOP_BEND = 10., 1.7   # m
STEPS = np.geomspace(2.5, 95., 48).astype(np.float32)   # m along each ray
RING_W, RING_H = 144, 20   # cells of the ring: 2.5 degrees each, 12 degrees down to 38 up
CROP_W, CROP_H = 128, 64   # cells of what the features say about each of the two pictures (512 x 256) that the driving model sees
CAMERA_UP = 1.22   # m
W, H = WIDTH // 4, HEIGHT // 4   # rays of a net that draws the full size
NEW_LENS = .0017   # radians: the tables for the wide picture are made anew when the calibration has moved so much
NEW_BLOCK_M, NEW_BLOCK_TURN = 6., .35   # the block is laid anew under the car after so many m or radians
NEW_BLOCK_BACK = 3.   # m. The same when the car goes back
# the two pictures show nothing beyond this wedge ahead of the car, whichever way it nods: m to the side for each m ahead, m
SEEN, SEEN_SIDE = float(np.tan(np.radians(37.))), .6
FAR = float(np.log(95.))
ROAD_Y, ROAD_CELL = 192, .15   # the road alone, finer: cells across, m
OWN = 40, 20, 9   # cells of our own car, which has a small block of its own: ahead, across, up
OWN_STEPS, OWN_RAYS = 14, .51   # places on each ray in it, and the most rays that go through it, as a share of all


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
  q = lens[11] * o * (1 + o2 * (BEND_4[0] + o2 * (BEND_4[1] + o2 * (BEND_4[2] + o2 * BEND_4[3])))) / r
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


def tilt(x, y, z, nod):
  """places of the level car -> where its camera has them that nods and rolls (nod [2], radians, small)"""
  z = z - CAMERA_UP
  return (x + nod[0] * z).contiguous(), (y + nod[1] * (z - nod[0] * x)).contiguous(), (z - nod[0] * x - nod[1] * y + CAMERA_UP).contiguous()


def log_m(x, y, z):
  """log m from the car's camera"""
  return ((x.square() + y.square() + (z - CAMERA_UP).square()).maximum(.05).log() / 2).contiguous()


def stored(*results):
  """results of one stage, worked out together: one after the other the chip would do again what they share"""
  results = [x.contiguous() for x in results]
  Tensor.realize(*results)
  return results


class View:
  def __init__(self, path):
    f = np.load(path)

    def load(a):
      return Tensor(np.ascontiguousarray(a, np.float32)).realize()
    self.w = {k[2:]: load(f[k]).half().realize() for k in f.files if k.startswith('w.')}
    self.nx, self.car_x, self.road_nx = (int(a) for a in f['conf'][:3])   # cells ahead of the block, the car's among them, and of the road
    self.road_back, self.far_clear = (float(a) for a in f['conf'][3:5])   # m of road behind the car
    self.box = f['box']   # [2, 3] our car: two corners
    self.lens, self.wide = None, float(f['wide']) if 'wide' in f.files else 1.
    self.crops = f['crops']   # [2, 3, 3] lens of the two pictures
    self.c, self.c_ring = self.w['gate.weight'].shape[0], self.w['ring_gate.weight'].shape[0]
    self.c_road = self.w['on_road.5.weight'].shape[0] // 2
    self.f = self.w['crops.weight'].shape[0] // 2 - 2
    self.c_look = f['w.think.3.weight'].shape[0] // NZ - 1
    self.looks = int(f['direct']) if 'direct' in f.files else 3 if 'ask.0.weight' in self.w else 0   # so many looks stay as they were seen
    self.quick = 'quick' in f.files and int(f['quick']) > 0   # the search for the distance in a kept look only on every second line of sight each way
    self.front = True   # new things only come where the pictures can show them: the other places of the block need no work
    if 'hush' in f.files and int(f['hush']):   # its colours go through this fixed kernel, else fine lines lie over the picture: what changes from line to line is 0 after it
      k = np.array([1, 2 ** .5, 1]) / (2 + 2 ** .5)
      self.w['hush'] = load(np.broadcast_to(np.outer(k, k), (3, 1, 3, 3))).half().realize()
    self.tint = 'mix.weight' in self.w   # the kept looks also have the colours of the two pictures
    self.kept = self.f + (8 if self.tint else 2)   # of a kept look: colours after the others, then empty ones, as the chip likes multiples of 4
    # the cells' places in m
    self.x = BEND * np.sinh((np.arange(self.nx) - self.car_x) * CELL / BEND)
    self.y = BEND * np.sinh((np.arange(NY) - (NY - 1) / 2) * CELL / BEND)
    self.z = TOP * (np.arange(NZ) / (NZ - 1)) ** TOP_BEND
    # row of the block, and more for the layers that look at neighbours: two away in _keep, three in into.1
    self.first = int(cell(-NEW_BLOCK_BACK, self.car_x)) - 2 - 3 * ('into.1.s' in self.w) if self.front else 0
    self.road_first = int((self.road_back - NEW_BLOCK_BACK) / ROAD_CELL) - 2 if self.front else 0
    most = max(self.in_wedge(x, y, turn).sum() for x in (-NEW_BLOCK_BACK, 0.) for y in (-3., 0., 3.) for turn in (-NEW_BLOCK_TURN, 0., NEW_BLOCK_TURN))
    self.columns = 64 * -int(-(most + 1) // 64) if self.front else self.nx * NY
    self.calibrate(USUAL)
    self.rows = int(f['size']) if 'size' in f.files and int(f['size']) else H   # rays; the picture has 4 x 4 px for each
    self.cols = round(self.rows * W / H)
    self.own_rays = -int(-OWN_RAYS * self.rows * self.cols // 512) * 512
    self.rays = self.lines_of_sight(1)
    self.steps = load(STEPS)
    self.thick = load(np.sqrt(np.diff(STEPS, append=STEPS[-1] * 1.08)))
    self.at_x, self.at_y, self.at_z = (load(a) for a in (self.x, self.y, self.z))
    self.road_x, self.road_y = load((np.arange(self.road_nx) + .5) * ROAD_CELL - self.road_back), load((np.arange(ROAD_Y) + .5 - ROAD_Y / 2) * ROAD_CELL)
    self.rays_2 = load(self.lines_of_sight(2))
    self.own_box, cells = f['own_box'], int(np.prod(OWN))   # [2, 3] m of the car's frame
    # the channels last, with some empty cells at the end: the comma's chip only reads a table as a picture, which is much faster, when its size fits
    more = -cells % 256
    self.w['own'] = load(np.pad(f['w.own'].reshape(-1, cells).T, ((0, more), (0, 0))))
    self.w['lamps'] = load(np.pad(f['w.lamps'].reshape(3, -1, cells).transpose(0, 2, 1), ((0, 0), (0, more), (0, 0))))
    # the channels of think's last layer to a multiple of 16, as the chip likes them
    more = -len(f['w.think.3.bias']) % 16
    self.w['think.3.weight'], self.w['think.3.bias'] = (load(np.pad(f['w.think.3.' + k], ((0, more), *[(0, 0)] * n))) for k, n in (('weight', 3), ('bias', 0)))
    self.stages = {name: TinyJit(getattr(self, '_' + name)) for name in (
      'eyes_8', 'eyes_16', 'eyes_32', 'eyes_64', 'after', 'nods', 'keep_look', 'anew', 'anew_road', 'lift', 'keep', 'around', 'lay', 'think',
      'solid', 'march', 'paint', 'own', 'join', 'body', 'aim', 'look_up', 'tell', 'up_1', 'up_2')}
    unused = ({'keep_look', 'aim', 'look_up', 'tell'} if not self.looks else set()) | ({'nods'} if 'nods.0.weight' not in self.w else set())
    self.stages = {name: stage for name, stage in self.stages.items() if name not in unused}
    self.stage = ''   # the one that runs
    self.ms = {}   # what each part of its programs takes, by stage and place in it (programs.py)
    self.forget()

  def lines_of_sight(self, finer):
    """[rows * cols * finer^2, 3]: ahead 1, right, down"""
    y, x = np.mgrid[:finer * self.rows, :finer * self.cols] + .5
    return np.stack((np.ones_like(x), (x / (finer * self.cols) - .5) * WIDTH / FOCAL, (y / (finer * self.rows) - .5) * HEIGHT / FOCAL), -1).reshape(-1, 3)

  def in_wedge(self, x, y, turn):
    """the columns of the block [nx, NY] that the pictures can show from there"""
    a, b = self.x[:, None] - x, self.y[None] - y
    ahead, left = np.cos(turn) * a + np.sin(turn) * b, np.cos(turn) * b - np.sin(turn) * a
    return (ahead > .5) & (np.abs(left) < SEEN * ahead + SEEN_SIDE)

  def to_read(self):
    """the columns of the block for _lift, the last one stands for all that nobody sees, and for each of the block's columns from row first on its number
    among them"""
    if not self.front:
      return np.arange(self.columns, dtype=np.int32), np.arange(self.columns, dtype=np.int32)
    seen = np.flatnonzero(self.in_wedge(*self.off))
    if len(seen) >= self.columns:   # the nearest
      far = np.hypot(self.x[seen // NY] - self.off[0], self.y[seen % NY] - self.off[1])
      seen = seen[np.argsort(far, kind='stable')[:self.columns - 1]]
    columns, which = np.zeros(self.columns, np.int32), np.full(self.nx * NY, self.columns - 1, np.int32)   # column 0 is behind the car
    columns[:len(seen)], which[seen] = seen, np.arange(len(seen))
    return columns, which[self.first * NY:]

  def calibrate(self, rpy):
    """rpy: openpilot's live calibration. From it, the first guess for each cell of the two pictures: log m from the camera to the road"""
    if self.lens is not None and np.abs(rpy - self.lens.rpy).max() < NEW_LENS:
      return
    self.lens, out = Lens(rpy, self.wide), []
    v, u = np.meshgrid((np.arange(CROP_H) + .5) * 256 / CROP_H, (np.arange(CROP_W) + .5) * 512 / CROP_W, indexing='ij')
    for j, k in enumerate(self.crops):
      d = np.ones_like(u), (u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1]
      ahead, right, down = self.lens.true(*d) if j else d
      out.append(np.log(np.clip(CAMERA_UP / np.maximum(down / ahead, 1e-3), 1, 40) * np.sqrt(1 + (right / ahead) ** 2 + (down / ahead) ** 2)))
    self.flat = Tensor(np.stack(out).reshape(2, -1, 1).astype(np.float32)).realize()
    self.eye_lens = Tensor(np.float32([*self.lens.turned.ravel(), self.lens.left, self.lens.down, self.lens.round / FLAT])).realize()

  def forget(self):
    self.map = Tensor.zeros(1, self.c, self.nx, NY).contiguous().realize()
    self.ring = Tensor.zeros(1, self.c_ring, RING_H, RING_W).contiguous().realize()
    self.road = Tensor.zeros(1, self.c_road, self.road_nx, ROAD_Y).contiguous().realize()
    self.block_now = None
    self.held = {}   # what put and copies gave, by name
    self.lit = None   # the lamps, and our own car with them
    self.off = np.zeros(3)   # where the car stands in the block: m ahead, m left, radians left
    self.off_drawn = np.zeros(3)   # the same in block_now, which stays as it was until a moment is done
    self.since = np.zeros(3)   # the car's way since the newest moment began
    self.own_now = None   # our own car as it was drawn last, and from where
    self.turned = 0.   # radians that the car has turned in the ring
    n = 2 * CROP_W * CROP_H * self.kept
    self.nod = Tensor.zeros(2).contiguous().realize()   # radians: how the camera nodded and rolled at the newest look
    self.seen = [(Tensor.zeros(n).contiguous().realize(), Tensor.zeros(2).contiguous().realize()) for _ in range(self.looks)]   # maps and nods, newest first
    self.where = np.zeros((self.looks, 4))   # the car of now in the frame of then (m ahead, m left, radians left), 1: there is one

  def run(self, stage, *x):
    self.stage = stage
    return self.stages[stage](*x)

  def put(self, name, *arrays):
    """numpy -> Tensors. Those of one name are always the same ones, with other numbers in them: a new Tensor goes through all of tinygrad's scheduler, which
    takes long on the comma's small cores"""
    arrays = [np.ascontiguousarray(a, np.int32 if a.dtype == np.int32 else np.float32) for a in arrays]
    held = self.held.get(name)
    if held is None or [t.shape for t in held] != [a.shape for a in arrays] or held[0]._buffer().get_storage().host is None:   # not on the PC's chip
      held = self.held[name] = [Tensor(a).realize() for a in arrays]
    else:
      held[0]._buffer().allocator.dev.synchronize()   # a program may still read them
      for t, a in zip(held, arrays, strict=True):
        t._buffer().host[:] = memoryview(a).cast('B')
    return held

  def copies(self, name, tensors):
    """of what a jit gave: its results are in the same places each time"""
    held = self.held.get(name)
    if held is None or held[0]._buffer().get_storage().host is None:
      held = self.held[name] = [t.clone().realize() for t in tensors]
    else:
      for new, t in zip(held, tensors, strict=True):
        new._buffer().host[:] = t._buffer().as_memoryview(allow_zero_copy=True)
    return held

  # layers
  def conv(self, name, x, groups=1):
    w = self.w[name + '.weight']
    return x.conv2d(w, self.w[name + '.bias'], groups=groups, padding=w.shape[-1] // 2)

  def alone(self, name, x):
    """a layer that looks at no neighbours. The chip reads rows of 8, 16, .. places much faster than others, so its places go into such rows"""
    c, h, w = x.shape[1:]
    if w % 8 == 0 or h % 2 or w % 2:
      return self.conv(name, x)
    return self.conv(name, x.reshape(1, c, w // 2, 2 * h) if h % 4 == 0 else x).contiguous().reshape(1, -1, h, w)

  def res(self, name, x):
    if name + '.s' not in self.w:   # a slim net leaves it out
      return x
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

  def place_in(self, j, x, y, z, lens):
    """places of the car's frame (Tensors) -> column and row in one of the two pictures (px of 512 x 256), is it inside"""
    k = self.crops[j]
    ahead, right, down = in_flat(x, -y, CAMERA_UP - z, lens) if j else (x, -y, CAMERA_UP - z)
    d = ahead.maximum(.02 if j else .1)
    u, v = float(k[0, 0]) * right / d + float(k[0, 2]), float(k[1, 1]) * down / d + float(k[1, 2])
    return u, v, ((x > .5) & (ahead > .02) & (u > 0) & (u < 512) & (v > 0) & (v < 256)).cast('float32').contiguous()

  def in_picture(self, j, x, y, z, lens):
    """-> the cells around each place in that picture and their weights, is it inside"""
    u, v, on = self.place_in(j, x, y, z, lens)
    return between(u * CROP_W / 512 - .5, v * CROP_H / 256 - .5, CROP_W, CROP_H), on

  def in_pictures(self, x, y, z, lens):
    return [self.in_picture(j, x, y, z, lens) for j in range(2)]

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

  def _nods(self, x):
    """how the camera nods and rolls over a bump, read off the features"""
    x = self.conv('nods.0', x).reshape(8, 32, CROP_H // 32, 8, CROP_W // 8).mean((2, 4)).flatten()
    for name in ('nods.3', 'nods.5'):
      x = (self.w[name + '.weight'] * (x.silu() if name == 'nods.5' else x).reshape(1, -1)).sum(1).contiguous() + self.w[name + '.bias']
    return (x.tanh() * .12).cast('float32').contiguous().realize()

  def _keep_look(self, q, seen, nod, kept, kept_nod):
    if self.tint:
      colour = self.conv('show', seen).contiguous().sigmoid().reshape(2, 3, -1).transpose(1, 2)
      q = q.reshape(2, -1, self.f + 2).cat(colour, Tensor.zeros(2, colour.shape[1], 3), dim=2).flatten().contiguous()
    kept.assign(q).realize()
    kept_nod.assign(nod).realize()

  def _after(self, x, flat):
    """-> [2, cells, f + 2]: what the features say about each cell of the two pictures, how unsure its distance is, and how far it is (both log m)"""
    seen = self.res('after.2', self.res('after.1', self.conv('after.0', self.conv('pupil.last', x)))).contiguous()
    x = self.conv('crops', seen).reshape(2, self.f + 2, -1).transpose(1, 2)
    # tinygrad: only a flat one can be stored in another order
    return stored(x[..., :-2].cat((x[..., -2:-1] - 2.6).clip(-3, .5), (flat + x[..., -1:]).clip(-.5, 5), dim=2).flatten(), seen)

  def _anew(self, m, i, w):
    m = m.reshape(self.c, -1)
    return sum(m[:, i[j]] * w[j] for j in range(4)).reshape(1, self.c, self.nx, NY).contiguous().realize()

  def _anew_road(self, m, off):
    m = m.reshape(self.c_road, -1)
    x, y = self.road_x.reshape(-1, 1), self.road_y.reshape(1, -1)
    cells, on = self.on_road((off[0] + off[2] * x - off[3] * y).flatten(), (off[1] + off[3] * x + off[2] * y).flatten())
    return (sum(m[:, i] * w for i, w in cells) * on).reshape(1, self.c_road, self.road_nx, ROAD_Y).contiguous().realize()

  def _lift(self, q, off, lens, nod, columns, which):
    """each place of the block reads what the two pictures show there. off [x, y, cos, sin] of the car in the block. columns, which: to_read"""
    q, out, sees, n = q.reshape(2, -1, self.f + 2), [], 0, self.columns // 64 if self.front else self.nx
    x, y = (a.contiguous().reshape(-1, 1) - off[k] for k, a in enumerate((self.at_x[columns // NY], self.at_y[columns % NY])))
    x, y, z = (a.expand(self.columns, NZ).flatten() for a in (off[2] * x + off[3] * y, off[2] * y - off[3] * x, self.at_z.reshape(1, -1)))
    far = log_m(x, y, z)
    x, y, z = tilt(x, y, z, nod)
    for j, (cells, on) in enumerate(self.in_pictures(x, y, z, lens)):
      on = on.unsqueeze(1)
      y = (self.read(q[j], cells) * on).contiguous()
      gap = far.unsqueeze(1) - y[:, -1:]   # 0: on what is seen there, less: in the air before it, more: hidden behind it
      sees = (on * ((.4 - gap) / .1).sigmoid()).maximum(sees)
      wide = y[:, -2:-1].exp().maximum(.05)
      out += [y[:, :-2], y[:, :-2] * (-(gap / (2 * wide)).square()).exp(), gap.clip(-1, 1) * on, on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, n, self.columns // n * NZ)
    y = self.conv('each.2', self.conv('each.0', y).silu()).contiguous()
    y = y.reshape(-1, n, self.columns // n, NZ).permute(0, 3, 1, 2).reshape(1, -1, n, self.columns // n).contiguous()
    sees = sees.reshape(1, 1, n, self.columns // n, NZ).max(-1)   # is any height of the column in view, not behind something
    y = self.conv('into.0', y)
    if self.front:   # back to their places
      y, sees = y.reshape(self.c, -1).transpose(0, 1).contiguous()[which], sees.flatten().contiguous()[which]
      y, sees = y.transpose(0, 1).reshape(1, self.c, -1, NY), sees.reshape(1, 1, -1, NY)
      y = y.contiguous()
    return stored(self.res('into.1', y), sees)

  def _keep(self, m, new, sees):
    def store(x):   # the channels last: the chip likes it for a layer that takes each channel by itself
      return x.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    old = m[:, :, self.first:]
    x = store(old.cat(new, dim=1))
    x = store(x + store(self.conv('near', x, groups=x.shape[1])))
    k, new = (self.conv('gate', x).sigmoid() * sees).contiguous(), self.conv('new', x).tanh().contiguous()
    new = old * (1 - k) + new * k
    m.assign((m[:, :, :self.first].cat(new, dim=2) if self.first else new).contiguous()).realize()

  def _around(self, ring, q, place, lens, nod):
    q, out, seen = q.reshape(2, -1, self.f + 2), [], 0
    for j, (cells, on) in enumerate(self.in_pictures(*tilt(*place, nod), lens)):
      on = on.unsqueeze(1)
      seen = on.maximum(seen)
      out += [(self.read(q[j], cells)[:, :-2] * on).contiguous(), on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, RING_H, RING_W)
    x = ring.cat(self.conv('into_ring.2', self.conv('into_ring.0', y).silu()), dim=1).contiguous()
    k = self.conv('ring_gate', x).sigmoid() * seen.reshape(1, 1, RING_H, RING_W)
    ring.assign((ring * (1 - k) + self.conv('ring_new', x).tanh() * k).contiguous()).realize()

  def _lay(self, road, q, off, lens, nod):
    """the road's own cells: only where the pictures show the road itself, not something that stands over it"""
    q, out, old = q.reshape(2, -1, self.f + 2), [], road[:, :, self.road_first:]
    x, y = self.road_x[self.road_first:].reshape(-1, 1) - off[0], self.road_y.reshape(1, -1) - off[1]
    x, y = (off[2] * x + off[3] * y).flatten(), (off[2] * y - off[3] * x).flatten()
    far = log_m(x, y, Tensor.zeros(1))
    pictures = self.in_pictures(*tilt(x, y, Tensor.zeros(1), nod), lens)
    for j, (cells, on) in enumerate(pictures):
      on = on.unsqueeze(1)
      y = (self.read(q[j], cells) * on).contiguous()
      k = (-((far.unsqueeze(1) - y[:, -1:]) / (2 * y[:, -2:-1].exp().maximum(.05))).square()).exp() * on
      out += [y[:, :-2] * k, k, on]
    y = Tensor.cat(*out, dim=1).transpose(0, 1).reshape(1, -1, self.road_nx - self.road_first, ROAD_Y).cat(old, dim=1)
    y = self.conv('on_road.3', self.conv('on_road.2', self.conv('on_road.0', y).silu(), groups=48)).silu()
    y = self.conv('on_road.5', y)
    k = y[:, self.c_road:].sigmoid() * pictures[0][1].maximum(pictures[1][1]).reshape(1, 1, -1, ROAD_Y)
    new = old * (1 - k) + y[:, :self.c_road].tanh() * k
    road.assign((road[:, :, :self.road_first].cat(new, dim=2) if self.road_first else new).contiguous()).realize()

  def _think(self, m):
    for i in range(3):
      m = self.res(f'think.{i}', m)
    m = self.conv('think.3', m).contiguous()[0, :(self.c_look + 1) * NZ].reshape(self.c_look + 1, -1)
    s = m[-1].reshape(NZ, self.nx, NY)
    s = s.stack(s[:, :, 1:].cat(s[:, :, -1:], dim=2), dim=-1)
    s = s.cat(s[1:].cat(s[-1:], dim=0), dim=-1)   # with its neighbours across and up: one read for four corners
    return stored(m[:-1].transpose(0, 1).flatten(), s.flatten())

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

  def odd(self, d):
    """[rays, 3]. When their number is a multiple of 16 a few come with it that see nothing: else the comma's chip reads the table of all steps as a
    picture, and _march takes 39 ms, not 6"""
    return d if len(self.rays) % 16 else d.pad(((0, 8), (0, 0)))

  def _solid(self, solid, eye, d, off, free):
    """-> how much of what is at each step gets to the eye [steps, rays with those of odd()], all of it, and log m to it [rays]"""
    d, n = self.odd(d), d.shape[0]
    _, between, inside, pz = self.way(eye, d, off)
    solid = between(solid.reshape(-1, 4))
    way = self.steps.reshape(-1, 1) * d.square().sum(1).sqrt().reshape(1, -1)   # m
    clear = (1 - (way - free) / 1.5).clip(0, 1) * ((pz - .5) / .5).clip(0, 1)   # what stands right before the camera is left out
    solid = (solid.maximum(0) + (1 + (-solid.abs()).exp()).log()) * 3 * self.thick.reshape(-1, 1) * inside * (1 - clear)
    solid = solid.contiguous()
    k = ((-(solid.cumsum(0) - solid)).exp() * (1 - (-solid).exp())).contiguous()
    full = k.sum(0).contiguous()
    return stored(k, full[:n], ((k * self.steps.log().reshape(-1, 1)).sum(0) + (1 - full) * FAR)[:n])

  def _march(self, look, k, eye, d, off):
    at, _, _, _ = self.way(eye, self.odd(d), off)
    look = look.reshape(-1, self.c_look)
    # with the rays of odd(). _join cuts them off: a cut here makes this slow again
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
          # each corner added up along the rays by itself: five times faster on the comma's chip than all in one program
          out = out + ((v[j] * w.unsqueeze(-1)).sum(0).contiguous() if v.ndim == 2 else v[j] * w)
      return out
    s = self.w['own'][:, -1].contiguous()
    s = at(0, s).contiguous() + at(1, s).contiguous()
    s = ((s.maximum(0) + (1 + (-s.abs()).exp()).log()) * 6 * step.reshape(1, -1) * d.square().sum(1).sqrt().reshape(1, -1)).contiguous()
    k = ((-(s.cumsum(0) - s)).exp() * (1 - (-s).exp())).contiguous()
    return stored(at(0, own, k) + at(1, own, k), k.sum(0).clip(0, 1))

  def _join(self, look, full, depth, own, cover, own_2, cover_2, which, ring, i, w, more):
    """which: the number of each ray among those of our own car"""
    own, cover = own.cat(own_2, Tensor.zeros(1, self.c_look))[which].contiguous(), cover.cat(cover_2, Tensor.zeros(1))[which].contiguous()
    look, left = look[:full.shape[0]], (1 - cover).unsqueeze(1)
    far = self.take(ring.reshape(self.c_ring, -1).transpose(0, 1).contiguous(), i, w) * (1 - full).unsqueeze(1)
    x = Tensor.cat(look * left + own, far * left, *(a.unsqueeze(1) for a in (full, *more[:3], depth / 3 - 1, more[3])), dim=1)
    x = x.transpose(0, 1).reshape(1, -1, self.rows, self.cols).pad((0, -self.cols % 8, 0, 0))
    return stored(x, cover)

  def _body(self, x):
    # empty columns: the comma's chip is three times slower with a width that is no multiple of 8
    inside = (Tensor.arange(x.shape[3]) < self.cols).cast('float32').contiguous()
    x = self.conv('see', x) * inside
    for i in range(6):
      x = self.res(f'body.{i}', x) * inside
    return x[..., :self.cols].contiguous().realize()

  def _aim(self, eye, turn, depth):
    """the finer rays -> their directions [3, rays], how far along them the first thing or the road stands, and log of the thing's alone"""
    near = self.double(depth.reshape(1, 1, self.rows, self.cols)).flatten().contiguous()
    d = Tensor.stack(*[(self.rays_2 * turn[k]).sum(1) for k in range(3)]).contiguous()
    t, road = near.exp(), eye[2] / (-d[2]).maximum(1e-3)
    return stored(d, ((d[2] < -.01) & (road < t * 1.15)).where(road, t), near)

  def _look_up(self, seen, nod, where, eye, d, t, lens):
    """what one of the kept looks saw where the rays end. where: the car of now in the frame of then [ahead, left, cos, sin, is there one]
    -> sums over both pictures: what they say times how sure they are, that alone, and the same for their colours"""
    seen, total, n, colour, dist = seen.reshape(2, -1, self.kept), 0, 0, 0, self.f + 1

    def then(u, d):
      x, y, z = (eye[k] + d[k] * u for k in range(3))
      return tilt(where[0] + where[2] * x - where[3] * y, where[1] + where[3] * x + where[2] * y, z, nod)
    def met(j, u, d):
      """the look says itself how far the thing in that direction was: the place moves along the ray to it"""
      far = seen[j][:, dist].contiguous()
      for _ in range(2):
        x = then(u, d)
        cells, on = self.in_picture(j, *x, lens)
        m = (sum(far[i] * w for i, w in cells).contiguous().exp() - log_m(*x).exp()) * on
        u = (u + .8 * m.maximum(-.25 * u).minimum(.25 * u)).contiguous()
      return u

    def half(a):
      return a.reshape(1, 1, 2 * self.rows, 2 * self.cols).avg_pool2d(2).flatten().contiguous()
    if self.quick:
      d_2, t_2 = [half(d[k]) for k in range(3)], half(t.log()).exp().contiguous()
    for j in range(2):
      u = (t * self.double((met(j, t_2, d_2) / t_2).log().reshape(1, 1, self.rows, self.cols)).flatten().exp()).contiguous() if self.quick else met(j, t, d)
      x = then(u, d)
      a, b, on = self.place_in(j, *x, lens)
      a, b = a.contiguous(), b.contiguous()
      cells = between(a * CROP_W / 512 - .5, b * CROP_H / 256 - .5, CROP_W, CROP_H)
      y = (self.read(seen[j], cells) * on.unsqueeze(1)).contiguous()
      gap = ((log_m(*x) - y[:, dist]).clip(-1, 1) * on).contiguous()
      told = [y[:, self.f], gap, gap.abs(), (u / t).log(), on * where[4], on * 0 + where[0] / 30, on * 0 + j]
      q = y[:, :self.f].cat(*[p.unsqueeze(1) for p in told], dim=1).transpose(0, 1).reshape(1, -1, 2 * self.rows, 2 * self.cols).contiguous()
      q = self.alone('ask.2', self.alone('ask.0', q).silu()).contiguous()
      sure = q[:, -1:]
      if self.tint:   # what is hidden there counts little
        sure = sure - 6 * gap.abs().reshape(1, 1, 2 * self.rows, 2 * self.cols)
      k = (sure.clip(-8, 8).exp() * (on * where[4]).reshape(1, 1, 2 * self.rows, 2 * self.cols)).contiguous()
      total, n = total + q[:, :-1] * k, n + k
      if self.tint:   # 0 at the picture's rim: no seams
        rim = ((1 - (a / 256 - 1).abs().maximum((b / 128 - 1).abs())) / .2).clip(0, 1) * ((x[0] - .5) / 2).clip(0, 1)
        c = y[:, dist + 1:dist + 4].cat(on.unsqueeze(1), dim=1).transpose(0, 1).reshape(1, 4, 2 * self.rows, 2 * self.cols)
        colour = colour + c * (k * rim.reshape(1, 1, 2 * self.rows, 2 * self.cols)).contiguous()
    return stored(total, n, *([colour] if self.tint else []))

  def _tell(self, near, cover, *looks):
    """-> what the kept looks add to the picture, how sure they are, their colours and how sure those are"""
    kinds = len(looks) // self.looks
    total, n, *colour = (sum(looks[i::kinds]).contiguous() for i in range(kinds))
    sure = (n / (n + 1)).contiguous()
    clear = self.double((1 - cover).reshape(1, 1, self.rows, self.cols))
    x = Tensor.cat(total / (n + 1e-3) * sure, sure, near.reshape(1, 1, 2 * self.rows, 2 * self.cols) / 3 - 1, clear, dim=1).contiguous()
    x = self.alone('tell.0', x).silu().contiguous()
    colour = [(c[:, :3] / (c[:, 3:] + 1e-3)).cat(c[:, 3:] / (c[:, 3:] + 1), dim=1) for c in colour]
    return stored(self.conv('tell.3', self.conv('tell.2', x, groups=x.shape[1])), sure, *colour)

  def _up_1(self, x, road, eye, turn, off, depth, cover, near, told):
    """turn [3, 3]: where the camera looks. -> with the kept looks' colours also those, and before them how large a share of the picture they get"""
    def finer(a):
      return self.double(a.reshape(1, 1, self.rows, self.cols)).reshape(-1, 1)
    # where each finer ray meets the road, log m to there
    d = [(self.rays_2 * turn[k]).sum(1).contiguous() for k in range(3)]
    t = (eye[2] / (-d[2]).maximum(1e-3)).contiguous()
    far = t.minimum(400).log()
    px, py = eye[0] + d[0] * t, eye[1] + d[1] * t
    cells, on = self.on_road(off[0] + off[2] * px - off[3] * py, off[1] + off[3] * px + off[2] * py)
    k = (on * (d[2] < -.01)).contiguous()
    q = self.read(road.reshape(self.c_road, -1).transpose(0, 1).contiguous(), [(i, w * k) for i, w in cells])
    on = (k > 0).cast('float32').unsqueeze(1).contiguous()
    clear = finer(1 - cover)
    q = Tensor.cat(q, on, (far.unsqueeze(1) - finer(depth)).clip(-1, 1) * on, clear, dim=1).transpose(0, 1).reshape(1, -1, 2 * self.rows, 2 * self.cols)
    x, mixed = self.up('up.0', x) + self.alone('lay.2', self.alone('lay.0', q).silu()), ()
    if told:
      x = (x + told[0]).contiguous()
    if self.tint:
      sure, colour = told[1:]
      near, clear = (p.reshape(1, 1, 2 * self.rows, 2 * self.cols) for p in (near, clear))
      s = self.conv('mix', x.cat(sure, near / 3 - 1, clear, dim=1)).contiguous()
      mixed = (s[:, :1].sigmoid() * colour[:, 3:] * clear).cat((colour[:, :3] * (1 + s[:, 1:4]) + s[:, 4:]).clip(0, 1), dim=1),
    return stored(self.res('up.2', self.res('up.1', x)), *mixed)

  def _up_2(self, cover, x, mixed=None):
    """-> colour, and how much our own car covers"""
    x = self.conv('up.6', self.up('up.4', x.silu()).silu())
    if 'hush' in self.w:
      x = x.contiguous().pad((1, 1, 1, 1), mode='replicate').conv2d(self.w['hush'], groups=3)
    x = x.sigmoid()
    if mixed is not None:
      mixed = self.double(mixed)
      x = x * (1 - mixed[:, :1]) + mixed[:, 1:] * mixed[:, :1]
    x = x.cat(cover.reshape(1, 1, self.rows, self.cols).interpolate((4 * self.rows, 4 * self.cols)), dim=1)
    return (x * 255 + .5).clip(0, 255).cast('uint8')[0].permute(1, 2, 0).flatten().contiguous().realize()

  def ways(self):
    """where the car stands in each part of the memory"""
    return self.off, self.off_drawn, self.since, *self.where

  def move(self, motion):
    """the car drove on, by this motion since the last call: m ahead, m left, radians left. What the memory holds stays on the road"""
    for way in self.ways():
      s, k = np.sin(way[2]), np.cos(way[2])
      way[:3] += k * motion[0] - s * motion[1], s * motion[0] + k * motion[1], motion[2]
    self.turned += motion[2]

  @staticmethod
  def stands(off):
    """m ahead, m left, cos and sin of the turn to the left"""
    return np.float32([*off[:2], np.cos(off[2]), np.sin(off[2])])

  def look(self, c, g):
    for _ in self.look_in_parts(c, g):
      pass

  def look_in_parts(self, c, g):
    """c [1, 128, 24] and g [1, 32, 512]: the vision features of the frame up to which the car has moved. Between two parts the car may move on and
    pictures may be drawn"""
    self.since[:] = 0
    if np.hypot(*self.off[:2]) > NEW_BLOCK_M or self.off[0] < -NEW_BLOCK_BACK or abs(self.off[2]) > NEW_BLOCK_TURN:
      s, k = np.sin(self.off[2]), np.cos(self.off[2])
      x, y = (a.ravel() for a in np.meshgrid(self.x, self.y, indexing='ij'))
      a, b = cell(self.off[0] + k * x - s * y, self.car_x), cell(self.off[1] + s * x + k * y, (NY - 1) / 2)
      i, w = corners(b, a, NY, self.nx)
      inside = (a > -.5) & (a < self.nx - .5) & (b > -.5) & (b < NY - .5)
      edge = (1 + np.minimum(a, self.nx - 1 - a)).clip(0, 1) * (1 + np.minimum(b, NY - 1 - b)).clip(0, 1)   # nothing lies outside
      self.map.assign(self.run('anew', self.map, *self.put('anew', i, (w * inside * edge).astype(np.float32)))).realize()
      self.road.assign(self.run('anew_road', self.road, *self.put('anew_road', self.stands(self.off)))).realize()
      self.off[:] = 0
    az = np.radians((np.arange(RING_W) + .5) * 2.5 - 180)[None] - self.turned
    el = np.radians((np.arange(RING_H) + .5) * 2.5 - 12)[:, None]
    x, y, z = (np.broadcast_to(400 * a, (RING_H, RING_W)).ravel() for a in (np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)))
    off, far = self.put('look', self.stands(self.off), np.stack((x, y, z)).astype(np.float32))
    to_read = self.put('to_read', *self.to_read())   # now: the car drives on while the parts of this look wait for their turn
    q = self.run('eyes_8', *self.put('features', c, g))
    for stage in ('eyes_16', 'eyes_32', 'eyes_64'):
      q = self.run(stage, q)
      if stage != 'eyes_32':
        yield
    q, seen = self.run('after', q, self.flat)
    if 'nods.0.weight' in self.w:
      self.nod = self.run('nods', seen)
    if self.looks:
      # the newest look moves on only when the car has come 5 m or half a radian since the one before it, so that the kept ones lie apart
      a, b = self.where[0], self.where[min(1, self.looks - 1)]
      if self.looks > 1 and (np.hypot(*(a - b)[:2]) > 5 or abs(a[2] - b[2]) > .5 or not b[3]):
        self.seen, self.where = self.seen[-1:] + self.seen[:-1], np.roll(self.where, 1, 0)
      self.run('keep_look', q, seen, self.nod, *self.seen[0])
      self.where[0] = *self.since, 1
    yield
    new = self.run('lift', q, off, self.eye_lens, self.nod, *to_read)
    yield
    self.run('keep', self.map, *new)
    yield
    self.run('around', self.ring, q, far, self.eye_lens, self.nod)
    self.run('lay', self.road, q, off, self.eye_lens, self.nod)
    yield
    self.block_now = self.run('think', self.map)
    self.off_drawn[:] = self.off

  def draw(self, eye, at, lamps=(0, 0, 0), back=(0., 0., 0.)):
    """back: the car's way from now to where the picture shows it, as in move. A place that it left a while ago has been seen from close by since then, so
    that picture is sharper than one of now, and needs fewer looks"""
    kept, turned = [way.copy() for way in self.ways()], self.turned
    self.move(back)
    try:
      return self.draw_here(eye, at, lamps)
    finally:
      for way, old in zip(self.ways(), kept, strict=True):
        way[:] = old
      self.turned = turned

  def draw_here(self, eye, at, lamps):
    """lamps of our own car: brake, left, right blinker, 0 or 1 -> uint8 [4 rows, 4 cols, 4]: colour, and how much our own car covers"""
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
    rays, place = d, eye
    free = np.array([self.far_clear if out > 15.5 else out - 2.5])
    eye, d, off, off_road, w, more, free, i = self.put('draw', eye, d, self.stands(self.off_drawn), self.stands(self.off), w, more, free, i)
    look, solid = self.block_now
    k, full, depth = self.run('solid', solid, eye, d, off, free)
    seen_from = tuple(np.round(np.concatenate((place, at)), 3)), tuple(lamps)
    if self.own_now is None or self.own_now[0] != seen_from:   # it looks the same as long as nothing turns
      theirs = np.flatnonzero(step)[:self.own_rays]
      which = np.full(len(step), self.own_rays, np.int32)
      which[theirs] = np.arange(len(theirs))
      theirs = np.resize(theirs, self.own_rays) if len(theirs) else np.zeros(self.own_rays, np.int32)
      if self.lit is None or self.lit[0] != tuple(lamps):
        self.lit = tuple(lamps), self.run('paint', *self.put('paint', np.array(lamps, np.float32)))
      halves = []   # each half is short enough for the gap between two of the driving model's frames
      for n, half in enumerate(np.split(theirs, 2)):
        halves.append(self.copies(f'own_{n}', self.run('own', self.lit[1], eye, *self.put('own', rays[half], start[half], step[half]))))
      self.own_now = seen_from, halves, self.put('which', which)
    _, own, which = self.own_now
    x, cover = self.run('join', self.run('march', look, k, eye, d, off), full, depth, *own[0], *own[1], *which, self.ring, i, w, more)
    x, (turn,), near, told = self.run('body', x), self.put('turn', axes(place, at)), None, ()
    if self.looks:
      rays, t, near = self.run('aim', eye, turn, depth)
      wheres = self.put('where', *(np.array([a, b, np.cos(c), np.sin(c), there]) for a, b, c, there in self.where))
      # one by one: a jit does not see what lies in a list of lists
      told = self.run('tell', near, cover, *[p for kept, where in zip(self.seen, wheres, strict=True) for p in self.look_up(*kept, where, eye, rays, t)])
    x = self.run('up_1', x, self.road, eye, turn, off_road, depth, cover, near, told)
    return self.run('up_2', cover, *x).numpy().reshape(4 * self.rows, 4 * self.cols, 4)

  def look_up(self, seen, nod, where, eye, rays, t):
    found = self.run('look_up', seen, nod, where, eye, rays, t, self.eye_lens)
    return found if self.looks == 1 else [a.clone().realize() for a in found]   # the jit has only one place for them

  def warm_up(self, times=3):
    """runs everything, which makes the programs, then forgets"""
    for i in range(times):
      self.move((7., 0., 0.))
      self.look(np.zeros((1, 128, 24), np.float32), np.zeros((1, 32, 512), np.float32))
      self.own_now = None
      self.draw(*swung(0.), lamps=(i, 0, 0))
    self.forget()
