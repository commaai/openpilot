"""Where the Reality View looks from. The car's frame: x ahead, y to the left, z up, in m, from the road under the car's camera"""
import numpy as np

WIDTH, HEIGHT = 536, 240
EYE, AT = np.array([-10., 0., 3.7]), np.array([9., 0., .3])
FOCAL = WIDTH / 2 / np.tan(np.radians(65. / 2))
REAR = np.array([-3., 0., .25])   # just behind our car, as low as its bumper


def _down(height, point):
  """radians that the camera at this height, at its usual distance, looks down to a point ahead of it"""
  return np.arctan2(height - point[2], point[0] - EYE[0])


def aim(height):
  """the point that the camera looks at. Higher than usual: nearer to our car, so that its back stays inside the picture"""
  if height <= EYE[2]:
    return AT
  down = _down(EYE[2], AT) + _down(height, REAR) - _down(EYE[2], REAR)
  return np.array([EYE[0] + (height - AT[2]) / np.tan(down), 0., AT[2]])


def swung(angle, height=EYE[2]):
  """the camera swung around the car by angle (radians, positive looks more to the left), at a height over the road -> its place, the point it looks at"""
  c, s = np.cos(angle), np.sin(angle)
  R = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
  return R @ (*EYE[:2], height), R @ aim(height)


def axes(eye, at):
  """columns: the way the camera looks, its right, its down"""
  f = (at - eye) / np.linalg.norm(at - eye)
  r = np.cross(f, (0., 0., 1.))
  r /= np.linalg.norm(r)
  return np.stack((f, r, np.cross(f, r)), 1)


def project(points, eye, at):
  """[n, 3] in the car's frame -> pixels [n, 2] and how far ahead of the camera [n]"""
  v = (points - eye) @ axes(eye, at)
  depth = np.maximum(v[:, 0], .05)
  return np.stack((FOCAL * v[:, 1] / depth + WIDTH / 2, FOCAL * v[:, 2] / depth + HEIGHT / 2), 1), v[:, 0]


def wrap(angle):
  """to -pi .. pi"""
  return (angle + np.pi) % (2 * np.pi) - np.pi
