import colorsys
import numpy as np
import raylib_nb as rl
from dataclasses import dataclass, field
from openpilot.selfdrive.locationd.calibrationd import HEIGHT_INIT
from openpilot.selfdrive.modeld.parallax.plan_view import PlanView
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.polygon import draw_polygon, Gradient
from openpilot.system.ui.widgets import Widget

CLIP_MARGIN = 500
MIN_DRAW_DISTANCE = 10.0
MAX_DRAW_DISTANCE = 100.0
PARALLAX_PATH_POINTS = 33  # the Parallax plan is drawn with as many points as Big's path

DISTANCE_VIEW_TIME = 6.0  # s, the distance plan is drawn as far as the car gets in this time
DISTANCE_VIEW_MIN = 20.0  # m, and at least this far, also when stopped

STOCK_PATH_GRADIENT = Gradient(
  start=(0.0, 1.0),
  end=(0.0, 0.0),
  colors=[rl.Color(13, 248, 122, 102), rl.Color(114, 255, 92, 89), rl.Color(114, 255, 92, 0)],
  stops=[0.0, 0.5, 1.0],
)


def monotone_cubic(t: np.ndarray, values: np.ndarray, t_new: np.ndarray) -> np.ndarray:
  """Fritsch-Carlson monotone cubic through (t, values) at t_new. It does not overshoot between the points."""
  h = np.diff(t)
  secant = np.diff(values) / h
  slopes = np.empty_like(values)
  slopes[0], slopes[-1] = secant[0], secant[-1]
  # inside: a weighted harmonic mean of the two secants, zero where they change sign
  w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
  same_sign = secant[:-1] * secant[1:] > 0
  with np.errstate(divide='ignore', invalid='ignore'):
    slopes[1:-1] = np.where(same_sign, (w1 + w2) / (w1 / secant[:-1] + w2 / secant[1:]), 0.)
  i = np.clip(np.searchsorted(t, t_new, side='right') - 1, 0, len(h) - 1)
  s = (t_new - t[i]) / h[i]
  return ((2 * s**3 - 3 * s**2 + 1) * values[i] + (s**3 - 2 * s**2 + s) * h[i] * slopes[i] +
          (-2 * s**3 + 3 * s**2) * values[i + 1] + (s**3 - s**2) * h[i] * slopes[i + 1])


def path_meters(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """How far along the path each point is, from the first one"""
  return np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]


@dataclass
class ModelPoints:
  raw_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
  projected_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=np.float32))


@dataclass
class LeadVehicle:
  glow: list[tuple[float, float]] = field(default_factory=list)
  chevron: list[tuple[float, float]] = field(default_factory=list)
  fill_alpha: int = 0


class ModelRenderer(Widget):
  LANE_LINE_WIDTHS = (0.025, 0.025, 0.025, 0.025)
  ROAD_EDGE_WIDTH = 0.025

  def __init__(self):
    super().__init__()
    self._lane_line_probs = np.zeros(4, dtype=np.float32)
    self._road_edge_stds = np.zeros(2, dtype=np.float32)
    self._lead_vehicles = [LeadVehicle(), LeadVehicle()]
    self._path_offset_z = HEIGHT_INIT[0]

    # Initialize ModelPoints objects
    self._path = ModelPoints()
    self._lane_lines = [ModelPoints() for _ in range(4)]
    self._road_edges = [ModelPoints() for _ in range(2)]
    self._acceleration_x = np.empty((0,), dtype=np.float32)
    self._lane_draw_distance = 0.
    self._plan_view = PlanView.TIME

    # Transform matrix (3x3 for car space to screen space)
    self._car_space_transform = np.zeros((3, 3), dtype=np.float32)
    self._transform_dirty = True
    self._clip_region = rl.Rectangle(0, 0, 0, 0)

    self._path_gradient = Gradient(
      start=(0.0, 1.0),  # Bottom of path
      end=(0.0, 0.0),  # Top of path
      colors=[],
      stops=[],
    )

  def set_transform(self, transform: np.ndarray):
    self._car_space_transform = transform.astype(np.float32)
    self._transform_dirty = True

  def _draw_offset(self) -> np.ndarray:
    return np.zeros(2, dtype=np.float32)

  def _render(self, rect: rl.Rectangle):
    sm = ui_state.sm

    # Check if data is up-to-date
    if not ui_state.received_since_started("extrinsicsCalibration") or not ui_state.received_since_started("modelV2"):
      return

    # Set up clipping region
    self._clip_region = rl.Rectangle(
      rect.x - CLIP_MARGIN, rect.y - CLIP_MARGIN, rect.width + 2 * CLIP_MARGIN, rect.height + 2 * CLIP_MARGIN
    )

    # Update state
    extrinsics_calibration = sm['extrinsicsCalibration']
    self._path_offset_z = extrinsics_calibration.height[0] if extrinsics_calibration.height else HEIGHT_INIT[0]

    model = sm['modelV2']
    radar_state = sm['radarState'] if sm.valid['radarState'] else None
    lead_one = radar_state.leadOne if radar_state else None
    render_lead_indicator = ui_state.has_longitudinal_control and radar_state is not None

    # Update model data when needed
    model_updated = sm.updated['modelV2']
    if model_updated or sm.updated['radarState'] or self._transform_dirty:
      if model_updated:
        self._update_raw_points(model)

      path_x_array = self._path.raw_points[:, 0]
      if path_x_array.size == 0:
        return

      self._update_model(lead_one, path_x_array)
      if render_lead_indicator:
        self._update_leads(radar_state, path_x_array)
      self._transform_dirty = False

    # Draw elements
    self._draw_lane_lines()
    self._draw_path()

    if render_lead_indicator and radar_state:
      self._draw_lead_indicator()

  def _update_raw_points(self, model):
    """Update raw 3D points from model data"""
    self._path.raw_points = np.array([model.position.x, model.position.y, model.position.z], dtype=np.float32).T

    for i, lane_line in enumerate(model.laneLines):
      self._lane_lines[i].raw_points = np.array([lane_line.x, lane_line.y, lane_line.z], dtype=np.float32).T

    for i, road_edge in enumerate(model.roadEdges):
      self._road_edges[i].raw_points = np.array([road_edge.x, road_edge.y, road_edge.z], dtype=np.float32).T

    self._lane_line_probs = np.array(model.laneLineProbs, dtype=np.float32)
    self._road_edge_stds = np.array(model.roadEdgeStds, dtype=np.float32)
    if ui_state.parallax_scene:
      self._use_parallax_scene(model.parallaxScene)
    self._acceleration_x = np.array(model.acceleration.x, dtype=np.float32)
    self._lane_draw_distance = float(model.position.x[-1]) if len(model.position.x) else 0.
    # the settings can change the view while driving
    self._plan_view = ui_state.parallax_plan_view
    self._use_parallax_plan(model.parallaxPlan)

  def _use_parallax_scene(self, scene):
    """Draw the Parallax head's lane lines and road edges instead of the driving model's when modeld sends them. The heights
    stay the driving model's (the head has no z): each point takes the z of the driving model's line at that distance."""
    x = np.array(scene.x, dtype=np.float32)
    n = len(x)
    lanes, lane_std = np.array(scene.laneLinesY, dtype=np.float32), np.array(scene.laneLineStds, dtype=np.float32)
    edges, edge_std = np.array(scene.roadEdgesY, dtype=np.float32), np.array(scene.roadEdgeStds, dtype=np.float32)
    probs = np.array(scene.laneLineProbs, dtype=np.float32)
    if n < 2 or lanes.size != 4 * n or edges.size != 2 * n or probs.size != 4 or lane_std.size != 4 * n or edge_std.size != 2 * n:
      return
    if not np.isfinite(np.r_[x, lanes, edges, probs, edge_std]).all() or not (np.diff(x) > 0).all():
      return

    def points(line, y):
      ref = line.raw_points
      z = np.interp(x, ref[:, 0], ref[:, 2]) if ref.ndim == 2 and len(ref) else np.zeros(n, np.float32)
      return np.column_stack((x, y, z)).astype(np.float32)

    for i, y in enumerate(lanes.reshape(4, n)):
      self._lane_lines[i].raw_points = points(self._lane_lines[i], y)
    for i, y in enumerate(edges.reshape(2, n)):
      self._road_edges[i].raw_points = points(self._road_edges[i], y)
    self._lane_line_probs = probs
    # one std per edge, as the driving model's roadEdgeStds: the nearest point's
    self._road_edge_stds = edge_std.reshape(2, n)[:, 0]

  def _use_parallax_plan(self, plan):
    """Draw the Parallax head's own plan instead of Big's path when modeld sends one. Only the drawing changes."""
    if len(plan.x) == 0 or not (len(plan.t) == len(plan.x) == len(plan.y) == len(plan.accel)) or self._path.raw_points.shape[0] == 0:
      return
    t = np.r_[0., plan.t]
    x = np.maximum.accumulate(np.r_[0., plan.x])
    y = np.r_[0., plan.y]
    accel = np.r_[plan.accel[0], plan.accel]
    if not np.isfinite(np.r_[t, x, y, accel]).all() or not (np.diff(t) > 0).all():
      return
    # the metre path when it is chosen and the model has one, else the whole time plan
    if self._plan_view == PlanView.DISTANCE and self._use_distance_plan(plan, t, accel):
      return
    # a smooth curve through the plan's points instead of straight segments, denser near the car like Big's
    t_draw = t[-1] * np.linspace(0., 1., PARALLAX_PATH_POINTS) ** 2
    x_draw = np.maximum.accumulate(monotone_cubic(t, x, t_draw))
    y_draw = monotone_cubic(t, y, t_draw)
    self._set_parallax_path(x_draw, y_draw, np.interp(t_draw, t, accel))

  def _use_distance_plan(self, plan, t, accel) -> bool:
    """Draw the distance plan: points along the path by distance, so it also shows where the model wants to go when stopped."""
    n = len(plan.distance)
    if n == 0 or not (len(plan.distanceX) == len(plan.distanceY) == len(plan.distanceTime) == n):
      return False
    s = np.r_[0., plan.distance]
    x = np.maximum.accumulate(np.r_[0., plan.distanceX])
    y = np.r_[0., plan.distanceY]
    time_to = np.maximum.accumulate(np.r_[0., plan.distanceTime])
    if not np.isfinite(np.r_[s, x, y, time_to]).all() or not (np.diff(s) > 0).all():
      return False
    # as far as the car gets in DISTANCE_VIEW_TIME, at least DISTANCE_VIEW_MIN and at most MAX_DRAW_DISTANCE
    reach = float(np.interp(DISTANCE_VIEW_TIME, time_to, s)) if time_to[-1] > DISTANCE_VIEW_TIME else s[-1]
    s_end = min(max(reach, DISTANCE_VIEW_MIN), MAX_DRAW_DISTANCE, s[-1])
    s_draw = s_end * np.linspace(0., 1., PARALLAX_PATH_POINTS) ** 2
    x_draw = np.maximum.accumulate(monotone_cubic(s, x, s_draw))
    y_draw = monotone_cubic(s, y, s_draw)
    # the color shows the time plan's acceleration at the time the car gets to each point
    self._set_parallax_path(x_draw, y_draw, np.interp(np.interp(s_draw, s, time_to), t, accel))
    return True

  def _set_parallax_path(self, x_draw, y_draw, accel_draw):
    # the head has no height, use Big's road height after the same meters along the path. x can go back in a tight turn
    big = self._path.raw_points
    z_draw = np.interp(path_meters(x_draw, y_draw), path_meters(big[:, 0], big[:, 1]), big[:, 2])
    self._path.raw_points = np.column_stack((x_draw, y_draw, z_draw)).astype(np.float32)
    self._acceleration_x = accel_draw.astype(np.float32)

  def _update_leads(self, radar_state, path_x_array):
    """Update positions of lead vehicles"""
    self._lead_vehicles = [LeadVehicle(), LeadVehicle()]
    leads = [radar_state.leadOne, radar_state.leadTwo]

    for i, lead_data in enumerate(leads):
      if lead_data and lead_data.present:
        d_rel, y_rel, v_rel = lead_data.dRel, lead_data.yRel, lead_data.vRel
        idx = self._get_path_length_idx(path_x_array, d_rel)

        # Get z-coordinate from path at the lead vehicle position
        z = self._path.raw_points[idx, 2] if idx < len(self._path.raw_points) else 0.0
        point = self._map_to_screen(d_rel, -y_rel, z + self._path_offset_z)
        if point:
          self._lead_vehicles[i] = self._update_lead_vehicle(d_rel, v_rel, point, self._rect)

  def _update_model(self, lead, path_x_array):
    """Update model visualization data based on model message"""
    # lane lines keep Big's path length when the path drawn is the Parallax plan
    max_distance = np.clip(max(path_x_array[-1], self._lane_draw_distance), MIN_DRAW_DISTANCE, MAX_DRAW_DISTANCE)
    max_idx = self._get_path_length_idx(self._lane_lines[0].raw_points[:, 0], max_distance)

    # Update lane lines using raw points
    for i, lane_line in enumerate(self._lane_lines):
      lane_line.projected_points = self._map_line_to_polygon(
        lane_line.raw_points, self.LANE_LINE_WIDTHS[i] * self._lane_line_probs[i], 0.0, max_idx, max_distance
      )

    # Update road edges using raw points
    for road_edge in self._road_edges:
      road_edge.projected_points = self._map_line_to_polygon(road_edge.raw_points, self.ROAD_EDGE_WIDTH, 0.0, max_idx, max_distance)

    # Update path using raw points
    if lead and lead.present:
      lead_d = lead.dRel * 2.0
      max_distance = np.clip(lead_d - min(lead_d * 0.35, 10.0), 0.0, max_distance)

    max_idx = self._get_path_length_idx(path_x_array, max_distance)
    self._path.projected_points = self._map_line_to_polygon(
      self._path.raw_points, 0.9, self._path_offset_z, max_idx, max_distance, allow_invert=False
    )

    self._update_path_gradient()

  def _update_path_gradient(self):
    if not ui_state.has_longitudinal_control:
      return

    path_pts = self._path.projected_points + self._draw_offset()
    max_len = min(len(path_pts) // 2, len(self._acceleration_x))

    segment_colors = []
    gradient_stops = []

    i = 0
    while i < max_len:
      # Some points (screen space) are out of frame (rect space)
      track_y = path_pts[i][1]
      if track_y < self._rect.y or track_y > (self._rect.y + self._rect.height):
        i += 1
        continue

      # Calculate color based on acceleration (0 is bottom, 1 is top)
      lin_grad_point = 1 - (track_y - self._rect.y) / self._rect.height

      # speed up: 120, slow down: 0
      path_hue = np.clip(60 + self._acceleration_x[i] * 35, 0, 120)

      saturation = min(abs(self._acceleration_x[i] * 1.5), 1)
      lightness = np.interp(saturation, [0.0, 1.0], [0.95, 0.62])
      alpha = np.interp(lin_grad_point, [0.75 / 2.0, 0.75], [0.4, 0.0])

      # Use HSL to RGB conversion
      color = self._hsla_to_color(path_hue / 360.0, saturation, lightness, alpha)

      gradient_stops.append(lin_grad_point)
      segment_colors.append(color)

      # Skip a point, unless next is last
      i += 1 + (1 if (i + 2) < max_len else 0)

    # Store the gradient in the path object
    self._path_gradient = Gradient(
      start=(0.0, 1.0),  # Bottom of path
      end=(0.0, 0.0),  # Top of path
      colors=segment_colors,
      stops=gradient_stops,
    )

  def _update_lead_vehicle(self, d_rel, v_rel, point, rect):
    speed_buff, lead_buff = 10.0, 40.0

    # Calculate fill alpha
    fill_alpha = 0
    if d_rel < lead_buff:
      fill_alpha = 255 * (1.0 - (d_rel / lead_buff))
      if v_rel < 0:
        fill_alpha += 255 * (-1 * (v_rel / speed_buff))
      fill_alpha = min(fill_alpha, 255)

    # Calculate size and position
    sz = np.clip((25 * 30) / (d_rel / 3 + 30), 15.0, 30.0) * 2.35
    x = np.clip(point[0], 0.0, rect.width - sz / 2)
    y = min(point[1], rect.height - sz * 0.6)

    g_xo = sz / 5
    g_yo = sz / 10

    glow = [(x + (sz * 1.35) + g_xo, y + sz + g_yo), (x, y - g_yo), (x - (sz * 1.35) - g_xo, y + sz + g_yo)]
    chevron = [(x + (sz * 1.25), y + sz), (x, y), (x - (sz * 1.25), y + sz)]

    return LeadVehicle(glow=glow, chevron=chevron, fill_alpha=int(fill_alpha))

  def _draw_lane_lines(self):
    """Draw lane lines and road edges"""
    for i, lane_line in enumerate(self._lane_lines):
      if lane_line.projected_points.size == 0:
        continue

      alpha = np.clip(self._lane_line_probs[i], 0.0, 0.7)
      color = rl.Color(255, 255, 255, int(alpha * 255))
      draw_polygon(self._rect, lane_line.projected_points, color)

    for i, road_edge in enumerate(self._road_edges):
      if road_edge.projected_points.size == 0:
        continue

      alpha = np.clip(1.0 - self._road_edge_stds[i], 0.0, 1.0)
      color = rl.Color(255, 0, 0, int(alpha * 255))
      draw_polygon(self._rect, road_edge.projected_points, color)

  def _draw_path(self):
    if not self._path.projected_points.size:
      return

    if not ui_state.has_longitudinal_control:
      draw_polygon(self._rect, self._path.projected_points, gradient=STOCK_PATH_GRADIENT)
    elif len(self._path_gradient.colors) > 1:
      draw_polygon(self._rect, self._path.projected_points, gradient=self._path_gradient)
    else:
      draw_polygon(self._rect, self._path.projected_points, rl.Color(255, 255, 255, 30))

  def _draw_lead_indicator(self):
    # Draw lead vehicles if available
    for lead in self._lead_vehicles:
      if not lead.glow or not lead.chevron:
        continue

      rl.draw_triangle_fan(lead.glow, len(lead.glow), rl.Color(218, 202, 37, 255))
      rl.draw_triangle_fan(lead.chevron, len(lead.chevron), rl.Color(201, 34, 49, lead.fill_alpha))

  @staticmethod
  def _get_path_length_idx(pos_x_array: np.ndarray, path_distance: float) -> int:
    """Get the index corresponding to the given path distance"""
    if len(pos_x_array) == 0:
      return 0
    indices = np.where(pos_x_array <= path_distance)[0]
    return indices[-1] if indices.size > 0 else 0

  def _map_to_screen(self, in_x, in_y, in_z):
    """Project a point in car space to screen space"""
    input_pt = np.array([in_x, in_y, in_z])
    pt = self._car_space_transform @ input_pt

    if abs(pt[2]) < 1e-6:
      return None

    x, y = pt[0] / pt[2], pt[1] / pt[2]

    clip = self._clip_region
    if not (clip.x <= x <= clip.x + clip.width and clip.y <= y <= clip.y + clip.height):
      return None

    return (x, y)

  def _map_line_to_polygon(self, line: np.ndarray, y_off: float, z_off: float, max_idx: int, max_distance: float, allow_invert: bool = True) -> np.ndarray:
    """Convert 3D line to 2D polygon for rendering."""
    if line.shape[0] == 0:
      return np.empty((0, 2), dtype=np.float32)

    # Slice points and filter non-negative x-coordinates
    points = line[:max_idx + 1]

    # Interpolate around max_idx so path end is smooth (max_distance is always >= p0.x)
    if 0 < max_idx < line.shape[0] - 1:
      p0 = line[max_idx]
      p1 = line[max_idx + 1]
      x0, x1 = p0[0], p1[0]
      interp_y = np.interp(max_distance, [x0, x1], [p0[1], p1[1]])
      interp_z = np.interp(max_distance, [x0, x1], [p0[2], p1[2]])
      interp_point = np.array([max_distance, interp_y, interp_z], dtype=points.dtype)
      points = np.concatenate((points, interp_point[None, :]), axis=0)

    points = points[points[:, 0] >= 0]
    if points.shape[0] == 0:
      return np.empty((0, 2), dtype=np.float32)

    N = points.shape[0]
    # Generate left and right 3D points in one array using broadcasting
    offsets = np.array([[0, -y_off, z_off], [0, y_off, z_off]], dtype=np.float32)
    points_3d = points[None, :, :] + offsets[:, None, :]  # Shape: 2xNx3
    points_3d = points_3d.reshape(2 * N, 3)  # Shape: (2*N)x3

    # Transform all points to projected space in one operation
    proj = self._car_space_transform @ points_3d.T  # Shape: 3x(2*N)
    proj = proj.reshape(3, 2, N)
    left_proj = proj[:, 0, :]
    right_proj = proj[:, 1, :]

    # Filter points where z is sufficiently large
    valid_proj = (np.abs(left_proj[2]) >= 1e-6) & (np.abs(right_proj[2]) >= 1e-6)
    if not np.any(valid_proj):
      return np.empty((0, 2), dtype=np.float32)

    # Compute screen coordinates
    left_screen = left_proj[:2, valid_proj] / left_proj[2, valid_proj][None, :]
    right_screen = right_proj[:2, valid_proj] / right_proj[2, valid_proj][None, :]

    # Define clip region bounds
    clip = self._clip_region
    x_min, x_max = clip.x, clip.x + clip.width
    y_min, y_max = clip.y, clip.y + clip.height

    # Filter points within clip region
    left_in_clip = (
      (left_screen[0] >= x_min) & (left_screen[0] <= x_max) &
      (left_screen[1] >= y_min) & (left_screen[1] <= y_max)
    )
    right_in_clip = (
      (right_screen[0] >= x_min) & (right_screen[0] <= x_max) &
      (right_screen[1] >= y_min) & (right_screen[1] <= y_max)
    )
    both_in_clip = left_in_clip & right_in_clip

    if not np.any(both_in_clip):
      return np.empty((0, 2), dtype=np.float32)

    # Select valid and clipped points
    left_screen = left_screen[:, both_in_clip]
    right_screen = right_screen[:, both_in_clip]

    # Handle Y-coordinate inversion on hills
    if not allow_invert and left_screen.shape[1] > 1:
      y = left_screen[1, :]  # y-coordinates
      keep = y == np.minimum.accumulate(y)
      if not np.any(keep):
        return np.empty((0, 2), dtype=np.float32)
      left_screen = left_screen[:, keep]
      right_screen = right_screen[:, keep]

    return np.vstack((left_screen.T, right_screen[:, ::-1].T)).astype(np.float32)

  @staticmethod
  def _hsla_to_color(h, s, l, a):
    rgb = colorsys.hls_to_rgb(h, l, s)
    return rl.Color(
      int(rgb[0] * 255),
      int(rgb[1] * 255),
      int(rgb[2] * 255),
      int(a * 255)
    )
