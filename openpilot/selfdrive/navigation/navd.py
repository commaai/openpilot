#!/usr/bin/env python3
import os
import time
from collections.abc import Callable

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.helpers import DrivenDistance, latest_gps_source
from openpilot.selfdrive.navigation.route import RouteTracker, local_meters

UPDATE_FREQ = 10.0  # Hz; matches GPS cadence and avoids 1 Hz maneuverDistance lag
REROUTE_DISTANCE = 25.0  # meters from the destination, once reached, before the route ends
MANEUVER_TRANSITION_THRESHOLD = 15.0  # meters past maneuver anchor, matching training hold_past_m
REROUTE_TIME_MIN = 1.0  # seconds continuously off-route before triggering a reroute; mapsd hides the old route meanwhile
ROUTE_RESEND_PERIOD = 10.0  # seconds; a restarted mapsd gets the route within this
RECOMPUTE_HOLD = 10.0  # seconds between route requests


def set_banner(instruction, banners, distance_to_maneuver):
  """Fill the banner fields from the banner to show now: the last one still ahead of the ego, else the first."""
  if not banners:
    return
  banner = next((b for b in reversed(banners) if distance_to_maneuver < b['distanceAlongGeometry']), banners[0])
  instruction.showFull = distance_to_maneuver < banner['distanceAlongGeometry']
  primary = banner['primary']
  instruction.maneuverPrimaryText = primary.get('text') or ''
  instruction.maneuverType = primary.get('type') or ''
  instruction.maneuverModifier = primary.get('modifier') or ''
  if banner.get('secondary') is not None:
    instruction.maneuverSecondaryText = banner['secondary']['text']


class RouteEngine:
  def __init__(self, sm, pm, params=None, clock: Callable[[], float] = time.monotonic):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()
    self.clock = clock

    self.last_position = None  # (longitude, latitude)
    self.last_bearing = None
    self.last_speed = 0.0
    self.driven = DrivenDistance()
    self.driven_at_fix: float | None = None  # meters
    self.driven_since_fix = 0.0  # meters

    self.nav_destination = None
    self.step_idx = None
    self.route = None
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step
    self.tracker: RouteTracker | None = None
    self.step_start_distances: np.ndarray | None = None
    self.step_end_distances: np.ndarray | None = None

    self.recompute_hold_until = -np.inf
    self.off_route_since: float | None = None
    self.last_route_send = -np.inf

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def set_route(self, steps: list[dict]):
    self.route = steps
    self.route_geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in self.route]
    self.step_idx = 0
    self.tracker = None
    self.step_start_distances = None
    self.step_end_distances = None
    self._ensure_tracker()

  def _ensure_tracker(self):
    if self.tracker is not None or self.route_geometry is None:
      return
    counts = [len(g) for g in self.route_geometry]
    coords = np.concatenate(self.route_geometry) if self.route_geometry else np.empty((0, 2))
    if len(coords) == 1:
      coords = np.repeat(coords, 2, axis=0)
    self.tracker = RouteTracker(coords)
    starts = np.cumsum([0, *counts[:-1]])
    ends = np.cumsum(counts) - 1
    self.step_start_distances = self.tracker.distance[np.minimum(starts, len(self.tracker.distance) - 1)]
    self.step_end_distances = self.tracker.distance[np.minimum(ends, len(self.tracker.distance) - 1)]

  def update(self):
    self.sm.update(0)

    self.driven.update(self.sm['carState'].vEgo)
    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      self.last_position, self.last_bearing = (gps.longitude, gps.latitude), gps.bearingDeg
      self.last_speed = gps.speed
      self.driven_at_fix = self.driven.at_fix(self.sm.recv_time[source])
      self.driven_since_fix = self.driven.since_fix(self.sm.recv_time[source])
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    now = self.clock()
    if self.route is not route or (now - self.last_route_send) >= ROUTE_RESEND_PERIOD:
      self.send_route()
      self.last_route_send = now

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      self.recompute_hold_until = -np.inf
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # Don't recompute when GPS drifts in tunnels
    if not gps_ok and self.step_idx is not None:
      return

    now = self.clock()
    if (self.should_recompute() or new_destination != self.nav_destination) and now >= self.recompute_hold_until:
      self.recompute_hold_until = now + RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.off_route_since = None

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning(f"Calculating route {self.last_position} -> {destination}")
    self.nav_destination = destination

    lang = self.params.get('LanguageSetting')
    if lang is not None:
      lang = lang.replace('main_', '')

    token = self.mapbox_token
    if self.api is not None:
      token = self.api.get_token()

    params = {
      'access_token': token,
      'geometries': 'geojson',
      'overview': 'full',
      'steps': 'true',
      'banner_instructions': 'true',
      'alternatives': 'false',
      'language': lang,
    }
    if self.last_bearing is not None:
      params['bearings'] = f"{(self.last_bearing + 360) % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (self.last_position, destination))
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, text=resp.text, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        self.set_route(r['routes'][0]['legs'][0]['steps'])
      else:
        cloudlog.warning("Got empty route response")
        self.clear_route()

    except requests.exceptions.RequestException:
      cloudlog.exception("failed to get route")
      self.clear_route()

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)

    if self.step_idx is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    self._ensure_tracker()
    assert self.tracker is not None and self.step_start_distances is not None and self.step_end_distances is not None

    progress = self.tracker.project(*self.last_position, driven=self.driven_at_fix) + self.driven_since_fix

    # Advance past maneuvers whose hold window has cleared before publishing the instruction.
    while self.step_idx + 1 < len(self.route) and (self.step_end_distances[self.step_idx] - progress) < -MANEUVER_TRANSITION_THRESHOLD:
      self.step_idx += 1
      self.recompute_hold_until = -np.inf

    # Check destination reached and driving away on the final approach/arrive step.
    on_final = self.step_idx == len(self.route) - 1 or self.step_end_distances[self.step_idx] >= self.step_end_distances[-1] - 1.0
    if on_final and self.nav_destination is not None and progress >= self.step_end_distances[-1] - 1.0:
      dist_to_dest = float(np.linalg.norm(local_meters(self.last_position, self.nav_destination)))
      if dist_to_dest > MANEUVER_TRANSITION_THRESHOLD:
        cloudlog.warning("Destination reached")
        if dist_to_dest > REROUTE_DISTANCE:
          self.params.remove("NavDestination")
          self.clear_route()
          msg.valid = False
          self.pm.send('navInstruction', msg)
          return

    step = self.route[self.step_idx]
    step_start = float(self.step_start_distances[self.step_idx])
    step_end = float(self.step_end_distances[self.step_idx])
    distance_to_maneuver_along_geometry = float(step_end - progress)

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    if not len(banner_step['bannerInstructions']) and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banner_step['bannerInstructions'], distance_to_maneuver_along_geometry)

    # Total remaining distance and time: the rest of this step, then every step after it
    step_len = step_end - step_start
    remaining = float(np.clip(distance_to_maneuver_along_geometry / step_len, 0.0, 1.0)) if step_len > 1e-6 else 0.0
    future = self.route[self.step_idx + 1:]
    msg.navInstruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    if self.route is not None and self.route_geometry is not None:
      starts = np.cumsum([0, *(len(g) for g in self.route_geometry[:-1])]).tolist()
      maneuvers = [step.get('maneuver', {}) for step in self.route]
      msg.navRoute.maneuvers = [{'index': start, 'type': m.get('type') or '', 'modifier': m.get('modifier') or ''}
                                for start, m in zip(starts, maneuvers, strict=True)]
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.step_idx = None
    self.nav_destination = None
    self.tracker = None
    self.step_start_distances = None
    self.step_end_distances = None
    self.off_route_since = None

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    self._ensure_tracker()
    assert self.tracker is not None
    _, off_route = self.tracker.locate(*self.last_position, self.last_bearing or 0.0, self.last_speed, self.driven_at_fix)
    now = self.clock()
    if off_route:
      if self.off_route_since is None:
        self.off_route_since = now
      return (now - self.off_route_since) >= REROUTE_TIME_MIN - 1e-6
    self.off_route_since = None
    return False


def main():
  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'carState'])

  rk = Ratekeeper(UPDATE_FREQ)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
