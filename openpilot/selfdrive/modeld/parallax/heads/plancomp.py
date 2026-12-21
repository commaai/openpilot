"""The composed multi-hypothesis plan of a V4 head (the trainer's park54/v4/genreg.py PlanComp, the same maths in NumPy). Weights: the
package's plan_hyp.* arrays (prefix removed). K_lat lateral slots (the path's heading along its arc length) and K_long longitudinal slots
(the speed plan relative to the head's own speed estimate v0), each with a probability; the plan = one of each, composed. No measured car
value is read.
Pick rules, per axis: Picker holds the slot in use unless another slot's probability leads it by MARGIN for HOLD frames in a row, or
the held slot's probability falls below FLOOR (then the most probable at once). ClusterPicker holds a CLUSTER of near anchors the same
way (on each cluster's probability mass) and drives on the probability-weighted mean of the slots in the held cluster. Both picks and
both probability vectors are kept for logging."""
import numpy as np

TT = np.array([.25, .5, 1., 1.5, 2., 3., 4., 6., 8., 10.], np.float32)
DIST = np.array([5., 10., 20., 30., 45., 60., 80., 100., 150., 200.], np.float32)
MARGIN = .2   # BANC16 takeover rows at 10 Hz: top-1 flips 75 per minute raw, 13 per minute with this margin over 0.5 s
HOLD = 10     # frames at 20 Hz (0.5 s)
FLOOR = .05   # a slot below this is never held, shown or averaged


def layer_norm(x, w, b, eps=1e-5):
  m = x.mean(-1, keepdims=True)
  v = ((x-m)**2).mean(-1, keepdims=True)
  return (x-m)/np.sqrt(v+eps)*w+b


def softmax(x):
  e = np.exp(x-x.max(-1, keepdims=True))
  return e/e.sum(-1, keepdims=True)


def interp_ext(xq, xp, fp):
  """linear interpolation that extends the end segments past the ends (as genreg.interp without hold)"""
  i = np.clip(np.searchsorted(xp, xq), 1, len(xp)-1)
  x0, x1, f0, f1 = xp[i-1], xp[i], fp[i-1], fp[i]
  return f0+(f1-f0)*(xq-x0)/np.maximum(x1-x0, 1e-6)


class Picker:
  """the hysteresis pick of one axis"""
  def __init__(self):
    self.held, self.ahead, self.leader = None, 0, None

  def __call__(self, p):
    best = int(p.argmax())
    if self.held is None or p[self.held] < FLOOR:
      self.held, self.ahead, self.leader = best, 0, None
      return self.held
    if best != self.held and p[best] >= p[self.held]+MARGIN:
      self.ahead = self.ahead+1 if self.leader == best else 1
      self.leader = best
      if self.ahead >= HOLD:
        self.held, self.ahead, self.leader = best, 0, None
    else:
      self.ahead, self.leader = 0, None
    return self.held


def near_anchors(anchor):
  """[K, K] True where two anchors are closer than twice the median distance of an anchor to its nearest other anchor (a cluster)"""
  d2 = ((anchor[:, None]-anchor[None])**2).mean(-1)
  return d2 <= 2*np.median(np.sort(d2, 1)[:, 1])


class ClusterPicker:
  """the cluster pick of one axis: the held cluster (Picker on the clusters' probability mass) -> the weights of the slots in it"""
  def __init__(self, near):
    self.near = np.asarray(near, bool)
    self.picker = Picker()

  def __call__(self, p):
    held = self.picker(self.near.astype(np.float32)@p)
    return p*self.near[held]


class PlanCompNP:
  def __init__(self, w):
    g = lambda k: np.asarray(w[k], np.float32)  # noqa: E731
    self.w = {k: g(k) for k in w}
    self.k_lat, self.k_long = len(self.w['lat_anchor']), len(self.w['long_anchor'])
    self.n_grid = len(self.w['grid'])
    # use_v: the fit places its plan with the MEASURED speed (output side only); without it with its own estimate v0
    self.use_v = bool(self.w['use_v']) if 'use_v' in self.w else False

  def slots(self, latent):
    w = self.w
    h = layer_norm(latent, w['body.0.weight'], w['body.0.bias'])@w['body.1.weight'].T+w['body.1.bias']
    h = h/(1.+np.exp(-h))   # SiLU
    lat = w['lat_anchor']+(h@w['out_lat.weight'].T+w['out_lat.bias']).reshape(self.k_lat, -1)
    lon = w['long_anchor']+(h@w['out_long.weight'].T+w['out_long.bias']).reshape(self.k_long, -1)
    v0 = float(np.log1p(np.exp((h@w['speed_now.weight'].T+w['speed_now.bias'])[0])))
    return lat, lon, softmax(h@w['pick_lat.weight'].T+w['pick_lat.bias']), softmax(h@w['pick_long.weight'].T+w['pick_long.bias']), v0

  def compose(self, lat, lon, v0):
    """one lateral slot [nG] and one longitudinal slot [30] (standardised), v0 -> time path [10, 5] (x, y, speed, accel, heading deg),
    distance part [10, 3]"""
    w = self.w
    lp = lon*w['long_std']+w['long_mean']
    sg = np.r_[0., w['grid']]
    hg = np.r_[0., np.deg2rad(lat*w['lat_std']+w['lat_mean'])]
    ds, hm = np.diff(sg), (hg[1:]+hg[:-1])/2
    xg, yg = np.r_[0., np.cumsum(ds*np.cos(hm))], np.r_[0., np.cumsum(ds*np.sin(hm))]
    s_t = np.maximum.accumulate(np.maximum(v0*TT+lp[:10], 0.))
    far = np.maximum(s_t-sg[-1], 0.)
    x = np.interp(s_t, sg, xg)+far*np.cos(hg[-1])
    y = np.interp(s_t, sg, yg)+far*np.sin(hg[-1])
    hd = np.rad2deg(np.interp(s_t, sg, hg))
    speed, accel = np.maximum(v0+lp[10:20], 0.), lp[20:30]
    reach = interp_ext(DIST, s_t+np.arange(10)*1e-4, TT)
    dist = np.stack([np.interp(DIST, sg, yg), np.rad2deg(np.interp(DIST, sg, hg)), np.log1p(np.maximum(reach, 0.))], -1)
    return np.stack([x, y, speed, accel, hd], -1), dist

  def forward(self, latent, direct, pick_lat=None, pick_long=None, speed=None):
    """latent [width], direct [6] (the head's direct outputs: only k2, column 2, is used), speed: the measured speed (m/s; required when
    use_v, else not read) -> dict: the composed time path [10, 5], distance part [10, 3], the action [6] (accel, yaw deg/s, k2, side 2 s,
    speed change 2 s, heading 2 s), v0, both probability vectors and picks"""
    lat, lon, pl, pg, v0 = self.slots(np.asarray(latent, np.float32))
    sel_l = pick_lat(pl) if pick_lat is not None else int(pl.argmax())
    sel_g = pick_long(pg) if pick_long is not None else int(pg.argmax())
    # a picker gives one slot (int) or the weights of the slots to average (ClusterPicker)
    lat_s = lat[sel_l] if isinstance(sel_l, int) else (sel_l[:, None]*lat).sum(0)/sel_l.sum()
    lon_s = lon[sel_g] if isinstance(sel_g, int) else (sel_g[:, None]*lon).sum(0)/sel_g.sum()
    il = sel_l if isinstance(sel_l, int) else int(sel_l.argmax())
    ig = sel_g if isinstance(sel_g, int) else int(sel_g.argmax())
    if self.use_v:
      if speed is None or not np.isfinite(speed):
        raise ValueError('the composed plan needs the measured speed')
      v = max(float(speed), 0.)
    else:
      v = v0
    time, dist = self.compose(lat_s, lon_s, v)
    yaw = float(time[:4, 4]@self.w['yaw_w'])   # the heading rate at 0.25 s from the headings at 0.25 / 0.5 / 1 / 1.5 s
    action = np.array([time[0, 3], yaw, direct[2], time[4, 1], time[4, 2]-v, time[4, 4]], np.float32)
    return {"time": time, "dist": dist, "action": action, "v0": v0, "p_lat": pl, "p_long": pg, "pick_lat": il, "pick_long": ig}
