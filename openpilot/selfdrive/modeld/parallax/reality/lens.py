"""Where things really are in the wide camera's picture. modeld cuts its wide picture as if both cameras looked the same way and the wide lens were flat.
In truth the wide one looks a little higher and to the right, and its lens is round. These numbers are measured on drives. Frames: ahead, left, up"""
import numpy as np

FLAT = 567. * .75   # px: focal length of the flat lens
ROUND, BEND = 598. * .75, (-.0143559, -.00558797, .00237681, -.00077131)
USUAL = np.array([0., -.0261799, .0232129])   # rpyCalib of the drives where it was measured
LEFT, DOWN = .0028, .0009   # radians: where the wide camera looked in them
WIDEST = 1.7   # radians from the middle of the lens
ANGLES = np.linspace(0, 1.75, 4001)


class Lens:
  def __init__(self, rpy=USUAL, wide=1.):
    """wide: how much larger the lens really sees than ROUND says"""
    self.rpy, self.round = np.array(rpy), ROUND * wide
    (a, b, c), (d, e, f) = np.cos(rpy), np.sin(rpy)
    # calibrated to device frame, both ahead, right, down
    self.turned = np.array([[b * c, d * e * c - a * f, a * e * c + d * f], [b * f, d * e * f + a * c, a * e * f - d * c], [-e, d * b, a * b]])
    self.left, self.down = LEFT + rpy[2] - USUAL[2], DOWN + rpy[1] - USUAL[1]   # one device: the wide camera turns with it

  def bent(self, o):
    """radians from the middle of the lens -> px"""
    return self.round * o * (1 + sum(k * o ** (2 * i + 2) for i, k in enumerate(BEND)))

  def in_flat(self, ahead, right, down):
    """true directions -> those for which modeld cuts that place of the picture. ahead < 0: not in the picture"""
    a, u, v = ahead - self.left * right + self.down * down, right + self.left * ahead, down - self.down * ahead
    r = np.sqrt(u ** 2 + v ** 2 + 1e-9)
    o = np.arctan2(r, a)
    q = self.bent(o) / FLAT / r
    w = [self.turned[0, j] + self.turned[1, j] * u * q + self.turned[2, j] * v * q for j in range(3)]
    return np.where(o < WIDEST, w[0], -1.), w[1], w[2]

  def true(self, ahead, right, down):
    """the other way round, to directions of length 1"""
    a, u, v = np.moveaxis(np.stack((ahead, right, down), -1) @ self.turned.T, -1, 0)
    u, v = FLAT * u / a, FLAT * v / a
    r = np.hypot(u, v) + 1e-9
    o = np.interp(r, self.bent(ANGLES), ANGLES)
    a, u, v = np.cos(o), u / r * np.sin(o), v / r * np.sin(o)
    q = np.stack((a + self.left * u - self.down * v, u - self.left * a, v + self.down * a))
    return q / np.linalg.norm(q, axis=0)
