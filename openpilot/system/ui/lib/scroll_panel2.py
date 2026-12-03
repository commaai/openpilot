import os
import math
import raylib_nb as rl
from collections.abc import Callable
from enum import Enum
from typing import cast
from openpilot.system.ui.lib.application import gui_app, MouseEvent
from openpilot.common.hardware import COMMA_HARDWARE
from collections import deque

MIN_VELOCITY = 10  # px/s, changes from auto scroll to steady state
MIN_VELOCITY_FOR_CLICKING = 2 * 60  # px/s, accepts clicks while auto scrolling below this velocity
MIN_DRAG_PIXELS = 12
AUTO_SCROLL_TC = 0.18
BOUNCE_RETURN_RATE = 10.0
SNAP_FLING_VELOCITY = 300  # px/s, a faster release goes to the next snap point in that direction
SNAP_TIME = 0.25  # s, plus SNAP_TIME_PER_WIDTH per viewport width of travel
SNAP_TIME_PER_WIDTH = 0.2
REJECT_DECELERATION_FACTOR = 3
MAX_SPEED = 10000.0  # px/s
FLING_VELOCITY_SAMPLES = 6  # ~50ms of touch on mici

DEBUG = os.getenv("DEBUG_SCROLL", "0") == "1"


# Fling velocity is the slope of a best fit line through the last few touch positions.
# Touch timestamps are a bit noisy, and a fit smooths that out much better than the last few velocities.
def fit_velocity(samples: deque[tuple[float, float]]) -> float:
  if len(samples) < 2:
    return 0.0
  mean_t = sum(t for t, _ in samples) / len(samples)
  mean_pos = sum(pos for _, pos in samples) / len(samples)
  var_t = sum((t - mean_t) ** 2 for t, _ in samples)
  if var_t == 0.0:
    return 0.0
  return sum((t - mean_t) * (pos - mean_pos) for t, pos in samples) / var_t


# from https://ariya.io/2011/10/flick-list-with-its-momentum-scrolling-and-deceleration
class ScrollState(Enum):
  STEADY = 0
  PRESSED = 1
  MANUAL_SCROLL = 2
  AUTO_SCROLL = 3


class GuiScrollPanel2:
  def __init__(self, horizontal: bool = True) -> None:
    self._horizontal = horizontal
    self._state = ScrollState.STEADY
    self._offset: rl.Vector2 = rl.Vector2(0, 0)
    self._initial_click_event: MouseEvent | None = None
    self._previous_mouse_event: MouseEvent | None = None
    self._velocity = 0.0  # pixels per second
    self._velocity_buffer: deque[float] = deque(maxlen=12 if COMMA_HARDWARE else 6)
    self._position_buffer: deque[tuple[float, float]] = deque(maxlen=FLING_VELOCITY_SAMPLES)  # (t, pos)
    self._enabled: bool | Callable[[], bool] = True
    self._snap_target: float | None = None  # set by snap_to, else picked on release
    self._snap: tuple[float, float, float, float] | None = None  # (target, start offset from target, start velocity, duration)
    self._snap_t = 0.0

  def set_enabled(self, enabled: bool | Callable[[], bool]) -> None:
    self._enabled = enabled

  @property
  def enabled(self) -> bool:
    return self._enabled() if callable(self._enabled) else self._enabled

  def update(self, bounds: rl.Rectangle, content_size: float, snap_target: float | None = None,
             snap_points: list[float] | None = None) -> float:
    if DEBUG:
      print('Old state:', self._state)

    bounds_size = bounds.width if self._horizontal else bounds.height

    for mouse_event in gui_app.mouse_events:
      # ignore additional fingers to avoid jumping
      if mouse_event.slot == 0:
        self._handle_mouse_event(mouse_event, bounds, bounds_size, content_size)
        self._previous_mouse_event = mouse_event

    if snap_target is not None and snap_target != self._snap_target and self._state not in (ScrollState.PRESSED, ScrollState.MANUAL_SCROLL):
      self.snap_to(snap_target)  # a target the caller holds
    if snap_points or self._snap_target is not None:
      self._update_snap(bounds_size, content_size, snap_points or [])
    else:
      self._snap = None
      self._update_state(bounds_size, content_size)

    if DEBUG:
      print('Velocity:', self._velocity)
      print('Offset X:', self._offset.x, 'Y:', self._offset.y)
      print('New state:', self._state)
      print()
    return self.get_offset()

  def _get_offset_bounds(self, bounds_size: float, content_size: float) -> tuple[float, float]:
    """Returns (max_offset, min_offset) for the given bounds and content size."""
    return 0.0, min(0.0, bounds_size - content_size)

  def snap_to(self, target: float) -> None:
    self._snap_target, self._snap = target, None
    self._state = ScrollState.AUTO_SCROLL

  def _update_snap(self, bounds_size: float, content_size: float, snap_points: list[float]) -> None:
    if self._state in (ScrollState.PRESSED, ScrollState.MANUAL_SCROLL):
      self._snap = self._snap_target = None
      return

    if self._snap is None:
      # a fling goes to the next snap point it's heading to, else the closest
      offset, v0 = self.get_offset(), self._velocity
      if self._snap_target is not None:
        snap_points = [self._snap_target]
      elif abs(v0) > SNAP_FLING_VELOCITY:
        snap_points = [p for p in snap_points if (p - offset) * v0 > 0] or snap_points
      max_offset, min_offset = self._get_offset_bounds(bounds_size, content_size)
      target = max(min_offset, min(max_offset, min(snap_points, key=lambda p: abs(p - offset))))
      x0 = offset - target
      duration = SNAP_TIME + SNAP_TIME_PER_WIDTH * abs(x0) / bounds_size
      if abs(x0) < 0.5 and abs(v0) < MIN_VELOCITY:
        self.set_offset(target)
        self._snap_target = None
        self._state = ScrollState.STEADY
        return
      if x0 * v0 < 0:
        # heading there: brake from the release velocity, without overshooting
        duration = max(min(duration, 2 * abs(x0) / abs(v0)), 0.1)
        v0 = math.copysign(min(abs(v0), 2 * abs(x0) / duration), v0)
      else:
        v0 = 0.0
      self._snap, self._snap_t = (target, x0, v0, duration), 0.0

    # quartic ease from the release velocity to rest, with zero end velocity and acceleration
    target, x0, v0, duration = self._snap
    self._snap_t += rl.get_frame_time()
    s = min(self._snap_t / duration, 1.0)
    p, q = -(x0 + v0 * duration), -v0 * duration
    a2, a3, a4 = 6 * p - 3 * q, -8 * p + 5 * q, 3 * p - 2 * q
    self.set_offset(target + x0 + v0 * duration * s + a2 * s**2 + a3 * s**3 + a4 * s**4)
    self._velocity = (v0 * duration + 2 * a2 * s + 3 * a3 * s**2 + 4 * a4 * s**3) / duration
    self._state = ScrollState.AUTO_SCROLL
    if s == 1.0:
      self._snap = self._snap_target = None
      self._velocity = 0.0
      self._state = ScrollState.STEADY

  def _update_state(self, bounds_size: float, content_size: float) -> None:
    """Runs per render frame, independent of mouse events. Updates auto-scrolling state and velocity."""
    max_offset, min_offset = self._get_offset_bounds(bounds_size, content_size)

    if self._state == ScrollState.STEADY:
      # if we find ourselves out of bounds, scroll back in (from external layout dimension changes, etc.)
      if self.get_offset() > max_offset or self.get_offset() < min_offset:
        self._state = ScrollState.AUTO_SCROLL

    elif self._state == ScrollState.AUTO_SCROLL:
      # simple exponential return if out of bounds
      out_of_bounds = self.get_offset() > max_offset or self.get_offset() < min_offset
      if out_of_bounds:
        target = max_offset if self.get_offset() > max_offset else min_offset

        dt = rl.get_frame_time() or 1e-6
        factor = 1.0 - math.exp(-BOUNCE_RETURN_RATE * dt)

        dist = target - self.get_offset()
        self.set_offset(self.get_offset() + dist * factor)  # ease toward the edge
        self._velocity *= (1.0 - factor)  # damp any leftover fling

        # Steady once we are close enough to the target
        if abs(dist) < 1 and abs(self._velocity) < MIN_VELOCITY:
          self.set_offset(target)
          self._velocity = 0.0
          self._state = ScrollState.STEADY

      elif abs(self._velocity) < MIN_VELOCITY:
        self._velocity = 0.0
        self._state = ScrollState.STEADY

      # Update the offset based on the current velocity
      dt = rl.get_frame_time()
      self.set_offset(self.get_offset() + self._velocity * dt)  # Adjust the offset based on velocity
      alpha = 1 - (dt / (AUTO_SCROLL_TC + dt))
      self._velocity *= alpha

  def _handle_mouse_event(self, mouse_event: MouseEvent, bounds: rl.Rectangle, bounds_size: float,
                          content_size: float) -> None:
    max_offset, min_offset = self._get_offset_bounds(bounds_size, content_size)
    # simple exponential return if out of bounds
    out_of_bounds = self.get_offset() > max_offset or self.get_offset() < min_offset
    if DEBUG:
      print('Mouse event:', mouse_event)

    mouse_pos = self._get_mouse_pos(mouse_event)

    if not self.enabled:
      # Reset state if not enabled
      self._state = ScrollState.STEADY
      self._velocity = 0.0
      self._velocity_buffer.clear()
      self._position_buffer.clear()

    elif self._state == ScrollState.STEADY:
      if rl.check_collision_point_rec(rl.Vector2(mouse_event.pos.x, mouse_event.pos.y), bounds):
        if mouse_event.left_pressed:
          self._state = ScrollState.PRESSED
          self._initial_click_event = mouse_event

    elif self._state == ScrollState.PRESSED:
      initial_click_pos = self._get_mouse_pos(cast(MouseEvent, self._initial_click_event))
      diff = abs(mouse_pos - initial_click_pos)
      if mouse_event.left_released:
        # Special handling for down and up clicks across two frames
        # TODO: not sure what that means or if it's accurate anymore
        if out_of_bounds:
          self._state = ScrollState.AUTO_SCROLL
        elif diff <= MIN_DRAG_PIXELS:
          self._state = ScrollState.STEADY
        else:
          self._state = ScrollState.MANUAL_SCROLL
      elif diff > MIN_DRAG_PIXELS:
        self._state = ScrollState.MANUAL_SCROLL

    elif self._state == ScrollState.MANUAL_SCROLL:
      if mouse_event.left_released:
        # Touch rejection: when releasing finger after swiping and stopping, panel
        # reports a few erroneous touch events with high velocity, try to ignore.

        # If velocity decelerates very quickly, assume user doesn't intend to auto scroll.
        # Catches two cases: 1) swipe, stop finger, then lift (stale high velocity in buffer)
        # 2) dirty finger lift where finger rotates/slides producing spurious velocity spike.
        # Uses px moved per touch sample, not velocity, since noisy timestamps make steady swipes look like a sudden stop.
        high_decel = False
        if len(self._velocity_buffer) > 2:
          # We limit max to first half since final few velocities can surpass first few
          abs_velocity_buffer = [(abs(v), i) for i, v in enumerate(self._velocity_buffer)]
          max_idx = max(abs_velocity_buffer[:len(abs_velocity_buffer) // 2])[1]
          min_idx = min(abs_velocity_buffer)[1]
          if DEBUG:
            print('min_idx:', min_idx, 'max_idx:', max_idx, 'velocity buffer:', self._velocity_buffer)
          if (abs(self._velocity_buffer[min_idx]) * REJECT_DECELERATION_FACTOR < abs(self._velocity_buffer[max_idx]) and
              max_idx < min_idx):
            if DEBUG:
              print('deceleration too high, going to STEADY')
            high_decel = True

        self._velocity = max(-MAX_SPEED, min(MAX_SPEED, fit_velocity(self._position_buffer)))

        # If final velocity is below some threshold, switch to steady state too
        low_speed = abs(self._velocity) <= MIN_VELOCITY_FOR_CLICKING * 1.5  # plus some margin

        if out_of_bounds or not (high_decel or low_speed):
          self._state = ScrollState.AUTO_SCROLL
        else:
          # TODO: we should just set velocity and let autoscroll go back to steady. delays one frame but who cares
          self._velocity = 0.0
          self._state = ScrollState.STEADY
        self._velocity_buffer.clear()
        self._position_buffer.clear()
      else:
        # Update velocity for when we release the mouse button.
        # Do not update velocity on the same frame the mouse was released
        previous_mouse_pos = self._get_mouse_pos(cast(MouseEvent, self._previous_mouse_event))
        delta_x = mouse_pos - previous_mouse_pos
        delta_t = max((mouse_event.t - cast(MouseEvent, self._previous_mouse_event).t), 1e-6)
        self._velocity = delta_x / delta_t
        self._velocity = max(-MAX_SPEED, min(MAX_SPEED, self._velocity))
        self._velocity_buffer.append(delta_x)

        # start from the touch before the first drag sample, like the velocity buffer
        if len(self._position_buffer) == 0:
          self._position_buffer.append((cast(MouseEvent, self._previous_mouse_event).t, previous_mouse_pos))
        self._position_buffer.append((mouse_event.t, mouse_pos))

        # rubber-banding: reduce dragging when out of bounds
        # TODO: this drifts when dragging quickly
        if out_of_bounds:
          delta_x *= 0.25

        # Update the offset based on the mouse movement
        # Use internal _offset directly to preserve precision (don't round via get_offset())
        # TODO: make get_offset return float
        current_offset = self._offset.x if self._horizontal else self._offset.y
        self.set_offset(current_offset + delta_x)

    elif self._state == ScrollState.AUTO_SCROLL:
      if mouse_event.left_pressed:
        # Decide whether to click or scroll (block click if moving too fast)
        if abs(self._velocity) <= MIN_VELOCITY_FOR_CLICKING:
          # Traveling slow enough, click
          self._state = ScrollState.PRESSED
          self._initial_click_event = mouse_event
        else:
          # Go straight into manual scrolling to block erroneous input
          self._state = ScrollState.MANUAL_SCROLL
          # Reset velocity for touch down and up events that happen in back-to-back frames
          self._velocity = 0.0

  def _get_mouse_pos(self, mouse_event: MouseEvent) -> float:
    return mouse_event.pos.x if self._horizontal else mouse_event.pos.y

  def get_offset(self) -> float:
    return self._offset.x if self._horizontal else self._offset.y

  def set_offset(self, value: float) -> None:
    if self._horizontal:
      self._offset.x = value
    else:
      self._offset.y = value

  @property
  def state(self) -> ScrollState:
    return self._state

  @property
  def velocity(self) -> float:
    return self._velocity

  def is_touch_valid(self) -> bool:
    # MIN_VELOCITY_FOR_CLICKING is checked in auto-scroll state
    return bool(self._state != ScrollState.MANUAL_SCROLL)
