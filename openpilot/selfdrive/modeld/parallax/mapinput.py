# ruff: noqa: C408
"""The map input of the driving model: ONE file, the same bytes in the training repo and on the car. numpy only.

  made = nav_input(fix, course, moved, roads, route)   (picture, numbers), or None = no map
  feature = encode(p, *made)                           float32 [192]: the slow part, once per new map input
  term = read(p, ask, feature)                         float32 [b, H], added to the head's root; no map = no term

picture  uint8 [3, 256, 256]: 0 = all roads (a bigger road is brighter), 1 = the route ahead, 2 = the next road change marked on the route, or, off the route,
         a disc at the place of the route that is closest to the car
         The car is at column 128, row 192 (3/4 of the height) at its own GPS place, up = the way it points (hold_course), 400 m to the top edge: 2.083 m per
         pixel. The same with a route, without one, on the road and in a lot: the route turns and moves nothing in the picture
numbers  float32 [45]: see numbers()

Everything is in metres in one local flat frame, (east, north), any origin near the car (float64).
"""
import hashlib
from pathlib import Path

import numpy as np

PX, AHEAD_M, CAR_AT = 256, 400., .75
M_PER_PX = AHEAD_M/(PX*CAR_AT)
ROAD_M = 7.                       # the drawn width of every road
SUB = 2                           # the picture is drawn at this many times its size, then averaged down
COURSE_SPEED = 1.5                # m/s: at and below it a GPS course means nothing
COURSE_ACCURACY_M = 20.            # a worse fix gives no course: the first ones of a car that stands can have a speed
STANDS = .1                       # m/s of the wheels: the yaw rate of a car that stands is noise
MARK_TURN, MARK_SPLIT = (40., 60.), (40., 200.)   # m before and after a road change that are marked: a turn; an exit, a keep, a ramp, a merge
PASSED_M = 20.                    # a road change stays the next one until the car is this far behind its first point
# brightness of a road by its class: Valhalla's names, then the names of Mapbox streets tiles. A class that is not here is not drawn
ROAD_LEVEL = dict(motorway=255, trunk=235, primary=215, secondary=195, tertiary=175, unclassified=155, residential=135, service_other=115,
                  street=135, street_limited=135, service=115, track=115)
RAMP_LEVEL = 165                  # every ramp / link road: the two maps do not agree on its class (Valhalla: often that of the smaller road it joins)

GROUPS = ('turn', 'slight', 'keep', 'exit', 'ramp', 'merge', 'roundabout', 'uturn', 'arrive')
PER_CHANGE = len(GROUPS)+7
LIMITS_AT = 2*PER_CHANGE   # the 6 numbers from here on are the speed limits
JOIN_AT = LIMITS_AT+6      # the 7 from here on: the route's closest place, for a car that is not on it
NUMBERS = JOIN_AT+7
DISC_PX = 5                # the radius of the mark at that place, 10 m
FEATURE = 192


def road_level(name, ramp=False):
  """the brightness of a road class of either map, 0 = do not draw it"""
  if name.endswith('_link'):
    name, ramp = name[:-5], True
  level = ROAD_LEVEL.get(name, 0)
  return RAMP_LEVEL if level and ramp else level


def valhalla_kind(name):
  """(group, side) of a road change of parallax/navmap.py (KINDS), None = not a road change. side: -1 left, 1 right, 0 neither"""
  word, _, last = name.rpartition('_')
  side = {'left': -1, 'right': 1}.get(last, 0)
  word = word if side or last in ('straight', 'exit') else name
  group = {'sharp': 'turn'}.get(word, word)
  return (group, side) if group in GROUPS else None


def mapbox_kind(kind, modifier=''):
  """(group, side) of a Mapbox directions maneuver (navInstruction maneuverType, maneuverModifier), None = not a road change"""
  side = -1 if 'left' in modifier else 1 if 'right' in modifier else 0
  if 'arrive' in kind:
    return 'arrive', 0   # only one of the two services gives a side
  if 'uturn' in modifier:
    return 'uturn', side or -1
  if 'roundabout' in kind or 'rotary' in kind:
    return 'roundabout', 0
  if kind in ('off ramp', 'on ramp', 'merge', 'fork'):
    return {'off ramp': 'exit', 'on ramp': 'ramp', 'merge': 'merge', 'fork': 'keep'}[kind], side
  if kind in ('turn', 'end of road', 'continue', 'new name') and side:
    return ('slight' if 'slight' in modifier else 'turn'), side
  return None   # depart, notification, straight on, the road's name changes


# ---------------------------------------------------------------- the route's line
def along(line):
  """m along the line at each of its points"""
  return np.r_[0., np.cumsum(np.hypot(*np.diff(np.asarray(line, float), axis=0).T))]


def at(line, dist, s):
  """the points of the line at s m along it"""
  return np.stack([np.interp(s, dist, line[:, 0]), np.interp(s, dist, line[:, 1])], -1)


def piece(line, dist, lo, hi):
  """the line from lo to hi m with its own corner points"""
  return at(line, dist, np.r_[lo, dist[(dist > lo) & (dist < hi)], hi]) if hi > lo else np.zeros((0, 2))


def turn_angle(line, dist, s, side):
  """degrees, right positive: how much the line's direction changes at the road change at s. A wide junction has a short road inside it: with a side
  known, the largest change to that side over junctions of 0 to 30 m"""
  best = 0.
  for inside in (0, 10, 20, 30) if side else (0,):
    a = at(line, dist, np.clip([s-25, s-5, s+inside+5, s+inside+25], 0, dist[-1]))
    u, v = a[1]-a[0], a[3]-a[2]
    if u.any() and v.any():
      angle = float(-np.degrees(np.arctan2(u[0]*v[1]-u[1]*v[0], u@v)))
      best = angle if not side or angle*side > best*side else best
  return best


def to_car(xy, here, up):
  """local (east, north) -> (m ahead of the car, m to its right); up = the unit vector of the picture's up direction"""
  d = np.asarray(xy, float)-here
  return np.stack([d[..., 0]*up[0]+d[..., 1]*up[1], d[..., 0]*up[1]-d[..., 1]*up[0]], -1)


# ---------------------------------------------------------------- the car's own direction
def hold_course(course, bearing, speed, reverse=False, accuracy=0., turned=0.):
  """degrees from north: where the front of the car points after a GPS fix with this bearing, speed and accuracy (m). The car stands or creeps, or the fix is
  not good: the course before turns with the car; turned = degrees to the right by its yaw rate since that course, only while its wheels turn. None = it did
  not drive yet. In the first second after the gear went to or from reverse the car still rolls the other way: call it with speed 0"""
  if speed > COURSE_SPEED and accuracy <= COURSE_ACCURACY_M:
    return (bearing+180.*bool(reverse)) % 360
  return None if course is None else (course+turned) % 360


# ---------------------------------------------------------------- the picture
def disc(radius):
  k = int(radius)
  return [(y, x) for y in range(-k, k+1) for x in range(-k, k+1) if x*x+y*y <= radius*radius]


def draw(xy, first, level):
  """uint8 [PX, PX]: lines of points xy [n, 2] in the car's frame, line i = xy[first[i]:first[i+1]] with brightness level[i]; the brighter one wins"""
  size, m = PX*SUB, SUB/M_PER_PX
  pad = int(ROAD_M/2*m)+1
  top = size+2*pad
  full = np.zeros((top, top), np.uint8)
  if len(xy) > 1:
    col, row = size/2+xy[:, 1]*m+pad, size*CAR_AT-xy[:, 0]*m+pad
    of = np.repeat(np.arange(len(level)), np.diff(first))   # the line of each point
    a = np.flatnonzero(of[1:] == of[:-1])
    b = a+1
    seen = (np.maximum(col[a], col[b]) >= 0) & (np.minimum(col[a], col[b]) < top) & (np.maximum(row[a], row[b]) >= 0) & (np.minimum(row[a], row[b]) < top)
    a, b = a[seen], b[seen]
    lv = np.asarray(level, np.uint8)[of[a]]
    order = np.argsort(lv, kind='stable')   # the brightest last: it stays
    a, b, lv = a[order], b[order], lv[order]
    # the part of every segment inside the picture, then points at most one small pixel apart
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for v in (col, row):
      d = v[b]-v[a]
      flat = np.abs(d) < 1e-9
      d = np.where(flat, 1., d)
      t0, t1 = (0-v[a])/d, (top-1-v[a])/d
      lo, hi = np.where(flat, lo, np.maximum(lo, np.minimum(t0, t1))), np.where(flat, hi, np.minimum(hi, np.maximum(t0, t1)))
    keep = hi >= lo
    a, b, lv, lo, hi = a[keep], b[keep], lv[keep], lo[keep], hi[keep]
    if len(a):
      n = np.ceil(np.hypot(col[b]-col[a], row[b]-row[a])*(hi-lo)).astype(int)+1
      seg = np.repeat(np.arange(len(n)), n)
      step = np.arange(len(seg))-np.repeat(np.cumsum(n)-n, n)
      t = lo[seg]+(hi-lo)[seg]*step/np.maximum(n-1, 1)[seg]
      c = np.clip(np.floor(col[a[seg]]+(col[b]-col[a])[seg]*t).astype(int), 0, top-1)
      r = np.clip(np.floor(row[a[seg]]+(row[b]-row[a])[seg]*t).astype(int), 0, top-1)
      full[r, c] = lv[seg]
  wide = np.zeros((size, size), np.uint8)
  for y, x in disc(ROAD_M/2*m):
    np.maximum(wide, full[pad+y:pad+y+size, pad+x:pad+x+size], out=wide)
  return (wide.reshape(PX, SUB, PX, SUB).sum((1, 3), dtype=np.uint16)//SUB**2).astype(np.uint8)


# ---------------------------------------------------------------- the numbers
def near(d):
  """a distance as four numbers between 0 and 1: fine close to the car, coarse far away"""
  d = float(np.clip(d, 0, 1e4))
  return [min(d, 1000.)/1000, np.exp(-d/30), np.exp(-d/100), np.exp(-d/300)]


def numbers(two=(), limit=0., next_limit=0., next_limit_m=0., join=None):
  """float32 [45]. two: up to two road changes (group, side, angle in degrees, m to it). For each: one-hot of GROUPS [9], side, angle / 90, known,
  distance (near). Then the limit now / 100 km/h, known; the next limit / 100 km/h, known, exp(-m / 100), exp(-m / 300). Then join = (m ahead, m to the
  right) of the route's closest place, off the route only: known, distance (near), sin, cos of its direction against the car's (right positive).
  Unknown = zeros"""
  out = np.zeros(NUMBERS, np.float32)
  for i, (group, side, angle, m) in enumerate(two[:2]):
    k = i*PER_CHANGE
    out[k+GROUPS.index(group)] = 1
    out[k+len(GROUPS):k+PER_CHANGE] = [side, np.clip(angle/90, -2, 2), 1, *near(m)]
  k = LIMITS_AT
  if 0 < limit < 200:
    out[k:k+2] = limit/100, 1
  if 0 < next_limit < 200 and np.isfinite(next_limit_m):
    m = max(float(next_limit_m), 0.)
    out[k+2:k+6] = next_limit/100, 1, np.exp(-m/100), np.exp(-m/300)
  if join is not None:
    m = float(np.hypot(*join))
    out[JOIN_AT:] = [1, *near(m), join[1]/max(m, 1e-9), join[0]/max(m, 1e-9)]
  return out


def closest(line, here):
  """the place on the line that is closest to HERE"""
  a, ab = line[:-1], np.diff(line, axis=0)
  u = np.clip(((here-a)*ab).sum(1)/np.maximum((ab**2).sum(1), 1e-12), 0, 1)
  spots = a+u[:, None]*ab
  return spots[np.hypot(*(spots-here).T).argmin()]


def mark_place(ahead, right):
  """the mark channel with a disc at a place in the car's frame; a place outside the picture: at the picture's edge in its direction"""
  at_car, d = np.array([PX/2, PX*CAR_AT]), np.array([right, -ahead])/M_PER_PX   # (column, row)
  lo, hi = np.full(2, DISC_PX+1.), np.full(2, PX-DISC_PX-1.)
  with np.errstate(divide='ignore', invalid='ignore'):
    room = np.where(d > 0, (hi-at_car)/d, np.where(d < 0, (lo-at_car)/d, np.inf))
  col, row = at_car+d*min(1., room.min())
  y, x = np.mgrid[:PX, :PX]+.5
  return np.where((x-col)**2+(y-row)**2 <= DISC_PX**2, 255, 0).astype(np.uint8)


def nav_input(fix, course, moved, roads, route=None):
  """fix     (east, north) of the car's own GPS fix, NOT snapped to a road
  course  hold_course after that fix
  moved   m the car drove since the moment the fix measures, below 0 in reverse: the place is carried straight along the course
  roads   (xy [m, 2] local points, first [k+1], level [k]): road i = xy[first[i]:first[i+1]] with brightness level[i] (road_level)
  route   None = no destination, or the route is not to be shown (the car left it: a missed turn, the trip's end), else
          (line, s, changes, limit, next_limit, next_limit_m):
    line     [n, 2] the route's line, local (east, north) m, from at least 30 m behind s (or the route's start) to 1,000 m ahead of it (or the route's
             end: the line ends only there)
    s        m along the line where the car is (snapped to it, at the picture's time). None = the car is not on the line and did not join it yet (a lot,
             a driveway): the route is drawn from the line's start at its true place beside the car, with the disc and join in place of the road changes
    changes  the road changes on the line in order: (m along the line where it begins, group, side); the one just passed too, when it is on the line
    limit, next_limit   km/h, 0 = not known; next_limit_m = m from the car to where the next one begins. Not read where s is None
  (picture, numbers). None = no map: the course is not known, or nothing is in the picture"""
  if course is None or not np.isfinite([*fix, course, moved]).all():
    return None
  up = np.array([np.sin(np.radians(course)), np.cos(np.radians(course))])
  here = np.asarray(fix, float)+moved*up
  picture = np.zeros((3, PX, PX), np.uint8)
  xy, first, level = roads
  if len(level):
    picture[0] = draw(to_car(xy, here, up), first, level)
  told = numbers()
  line, s = (np.zeros((0, 2)), None) if route is None else (np.asarray(route[0], float).reshape(-1, 2), route[1])
  dist = along(line) if len(line) > 1 else np.zeros(1)
  if dist[-1] > 0 and (s is None or 0 <= s < dist[-1]):
    way = piece(line, dist, s or 0., min(dist[-1], (s or 0.)+1000))
    picture[1] = draw(to_car(way, here, up), [0, len(way)], [255])
    if s is None:
      join = to_car(closest(way, here), here, up)
      picture[2], told = mark_place(*join), numbers(join=join)
    else:
      picture[2], told = on_route(line, dist, s, here, up, *route[2:])
  return (picture, told) if picture.any() else None


def on_route(line, dist, s, here, up, changes, limit, next_limit, next_limit_m):
  """(the mark channel, the numbers) of a car on the route"""
  changes = [c for c in changes if c[0] <= min(dist[-1], s+1000)+1]   # farther ones are not known
  behind = 0
  while behind < len(changes) and changes[behind][0]+PASSED_M <= s:
    behind += 1
  two = []
  for start, group, side in changes[behind:behind+2]:
    angle = turn_angle(line, dist, start, side)
    if group == 'arrive':
      side, angle = 0, 0.
    elif group == 'ramp' and angle*side >= 45:   # a ramp that begins with a real turn off a street
      group = 'turn'
    two.append((group, side, angle, start-s))
  # the mark: around the next road change, and what is left of the one before it (a map splits an exit where its lane begins, some seconds before
  # the roads part)
  parts = []
  for start, group, _ in changes[max(behind-1, 0):behind+1]:
    if group != 'arrive':
      before, after = MARK_TURN if group in ('turn', 'uturn') else MARK_SPLIT
      parts.append(to_car(piece(line, dist, max(s, start-before), min(dist[-1], start+after)), here, up))
  parts = [q for q in parts if len(q)]
  mark = draw(np.concatenate(parts), np.r_[0, np.cumsum([len(q) for q in parts])], [255]*len(parts)) if parts else np.zeros((PX, PX), np.uint8)
  return mark, numbers(two, limit, next_limit, next_limit_m)


def drawn_by():
  """the version of the picture and the numbers: a hash of this file above the network part"""
  return hashlib.sha1(Path(__file__).read_text().split('# '+'-'*64+' the network')[0].encode()).hexdigest()


# ---------------------------------------------------------------- the network (torch twin: park54/v4/v4nav.py NavRead)
CONVS = (('c1', 4, 0), ('c2', 2, 1), ('c3', 2, 1), ('c4', 2, 1))   # name, stride, padding: 3 x 256 x 256 -> 16 x 64 x 64 -> 32 -> 48 -> 32 x 8 x 8
# every layer: out = max(y, slope * y); the picture times gain; each of the two parts of the feature (picture 128, numbers 64) with mean 0 and size 1.
# A package says so in nav.branch = [gain, slope]. One without it is from V4N to V4NM: [1, 0] and the parts as they are; there whole layers died in training
# (every picture gave the same feature, and after the base stage the whole term was near 0)
GAIN, SLOPE = 4., .1


def conv(x, w, b, stride, pad):
  """[c, h, w] -> [k, h', w'], as torch conv2d"""
  k = w.shape[-1]
  x = np.pad(x, ((0, 0), (pad, pad), (pad, pad))) if pad else x
  cut = np.lib.stride_tricks.sliding_window_view(x, (k, k), (1, 2))[:, ::stride, ::stride]
  c, h, v = cut.shape[:3]
  flat = cut.transpose(1, 2, 0, 3, 4).reshape(h*v, c*k*k)
  return (flat @ w.reshape(len(w), -1).T+b).T.reshape(len(w), h, v)


def encode(p, picture, numbers):
  """float32 [192] from the picture and the numbers. p: the package's weights, names nav.*, each with the leading ensemble axis of 1"""
  g = lambda name: np.asarray(p['nav.'+name][0], np.float32)   # noqa: E731
  gain, slope = g('branch') if 'nav.branch' in p else (np.float32(1), np.float32(0))
  leaky = lambda x: np.maximum(x, slope*x if slope else 0)   # noqa: E731
  x = picture.astype(np.float32)/255
  if gain != 1:
    x = x*gain
  for name, stride, pad in CONVS:
    x = leaky(conv(x, g(name+'.weight'), g(name+'.bias'), stride, pad))
  seen = leaky(g('seen.weight') @ x.reshape(-1)+g('seen.bias'))
  told = leaky(g('told.weight') @ numbers+g('told.bias'))
  parts = [seen, leaky(g('told2.weight') @ told+g('told2.bias'))]
  if 'nav.branch' in p:
    parts = [(x-x.mean())/np.sqrt(x.var()+1e-5) for x in parts]
  return np.concatenate(parts).astype(np.float32)


def read(p, ask, feature):
  """float32 [b, H]: the term added to the head's root. ask [b, 32]: the head's request"""
  g = lambda name: np.asarray(p['nav.'+name][0], np.float32)   # noqa: E731
  x = np.concatenate([np.broadcast_to(feature, (len(ask), FEATURE)), ask], 1)
  y = x @ g('mix.weight').T+g('mix.bias')
  slope = g('branch')[1] if 'nav.branch' in p else 0
  return np.maximum(y, slope*y if slope else 0) @ g('out.weight').T
