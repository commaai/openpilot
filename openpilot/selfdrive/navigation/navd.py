#!/usr/bin/env python3
import os

import numpy as np
import requests

import openpilot.cereal.messaging as messaging
from openpilot.common.api import API_HOST, Api
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.course import CarCourse
from openpilot.selfdrive.navigation.helpers import latest_gps_source
from openpilot.selfdrive.navigation.route import along_path, goes_along, local_meters

REROUTE_DISTANCE = 25
LEFT_DISTANCE = 15  # model_map.OFF_ROUTE_M: from here on the model has no route
LEFT_GROWS = 3  # meters farther off than at the update before
LEFT_COUNTER = 2  # updates (seconds) in a row
MANEUVER_TRANSITION_THRESHOLD = 10
REROUTE_COUNTER_MIN = 3
WRONG_WAY_DEG = 120  # farther than this from the direction of the route = against it. A car that crosses it is not
WRONG_WAY_SPEED = 3  # m/s
UTURN_DISTANCE = 50  # meters from the end of a step: a car that drives back here along the next step made its U-turn
ROUTE_RESEND_PERIOD = 10  # updates (seconds); a restarted mapsd gets the route within this
REROUTE_MOVED = 50  # meters from the place of the last route request: a car parked off the road does not ask for the same route again and again
RECOMPUTE_HOLD = 10  # updates (seconds) between route requests
POSITION_SAVE_PERIOD = 30  # updates (seconds); the place search needs a position while the car is off
ARRIVED_DISTANCE = 200  # meters; from here on the trip does not come back at the next start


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


def route_speed_limits(leg) -> list[int]:
  """km/h from each coordinate of the steps to the next one, 0 where unknown. Empty when the service gives none that fit the steps."""
  given = [round(m['speed'] * (CV.MPH_TO_KPH if m.get('unit') == 'mph' else 1)) if m and m.get('speed') else 0
           for m in leg.get('annotation', {}).get('maxspeed') or []]
  steps = [len(step['geometry']['coordinates']) for step in leg['steps']]
  if len(given) != sum(n - 1 for n in steps[:-1]):  # the last step is the destination, a point
    return []
  limits, at = [], 0
  for n in steps[:-1]:
    limits += given[at:at + n - 1] + [0]  # a step starts at the last coordinate of the one before
    at += n - 1
  return [min(limit, 255) for limit in limits] + [0] * steps[-1]


class RouteEngine:
  def __init__(self, sm, pm, params=None):
    self.sm = sm
    self.pm = pm
    self.params = params if params is not None else Params()

    self.last_position = None  # (longitude, latitude)
    self.last_speed = 0.
    self.course = CarCourse()

    self.nav_destination = None
    self.wanted_destination = None  # the last one from the param, also when there is no route to it
    self.step_idx = None
    self.route = None
    self.requested_at = None  # (longitude, latitude) where the route begins
    self.route_geometry = None  # an (n, 2) array of (longitude, latitude) per step
    self.speed_limits: list[int] = []  # km/h, see route_speed_limits

    self.recompute_hold = 0
    self.reroute_counter = 0
    self.left_counter = 0
    self.off = 0.  # meters from the route at the last update

    self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
    self.api = Api(self.params.get("DongleId")) if self.mapbox_token is None else None
    self.mapbox_host = "https://api.mapbox.com" if self.mapbox_token is not None else API_HOST.rstrip('/') + '/v1/nav'

  def update(self):
    self.sm.update(0)

    source = latest_gps_source(self.sm)
    if source is not None:
      gps = self.sm[source]
      first_position = self.last_position is None
      self.last_position, self.last_speed = (gps.longitude, gps.latitude), gps.speed
      self.course.look(self.sm)
      if first_position:
        self.drop_reached_default()
      if self.sm.frame % POSITION_SAVE_PERIOD == 0:
        self.params.put("NavLastPosition", {'latitude': gps.latitude, 'longitude': gps.longitude})
    route = self.route
    try:
      self.recompute_route(gps_ok=source is not None)
      self.send_instruction()
    except Exception:
      cloudlog.exception("navd.failed_to_compute")
    # mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route
    if self.route is not route or self.sm.frame % ROUTE_RESEND_PERIOD == 0:
      self.send_route()

  def recompute_route(self, gps_ok: bool):
    if self.last_position is None:
      return

    destination = self.params.get("NavDestination")
    if destination is None:
      self.clear_route()
      self.wanted_destination = None
      self.recompute_hold = 0
      return
    new_destination = (destination['longitude'], destination['latitude'])

    # another destination: the old route ends now, and the request for the new one does not wait
    if new_destination != self.wanted_destination:
      self.recompute_hold = 0
      if self.route is not None:
        self.clear_route()
        self.send_route()

    # Don't recompute when GPS drifts in tunnels
    if not gps_ok and self.step_idx is not None:
      return

    self.recompute_hold -= 1
    if (self.should_recompute() or new_destination != self.nav_destination) and self.recompute_hold <= 0:
      self.recompute_hold = RECOMPUTE_HOLD
      self.calculate_route(new_destination)
      self.reroute_counter = 0

  def calculate_route(self, destination):
    assert self.last_position is not None
    cloudlog.warning("navd: calculating a route")
    new_destination = destination != self.nav_destination
    self.nav_destination = self.wanted_destination = destination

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
    if self.course.degrees is not None:  # else the car did not drive yet, and the route may begin either way
      params['bearings'] = f"{self.course.degrees % 360:.0f},90;"

    coords_str = ';'.join(f'{lon},{lat}' for lon, lat in (self.last_position, destination))
    url = self.mapbox_host + '/directions/v5/mapbox/driving-traffic/' + coords_str
    try:
      resp = requests.get(url, params=params | {'annotations': 'maxspeed'}, timeout=10)
      if 400 <= resp.status_code < 500:  # the speed limits are extra: a route without them is better than none
        cloudlog.warning(f"navd: route request with speed limits refused ({resp.status_code}), trying without")
        resp = requests.get(url, params=params, timeout=10)
      if resp.status_code != 200:
        cloudlog.event("API request failed", status_code=resp.status_code, error=True)
      resp.raise_for_status()

      r = resp.json()
      if len(r['routes']):
        leg = r['routes'][0]['legs'][0]
        self.route = leg['steps']
        self.speed_limits = route_speed_limits(leg)
        self.route_geometry = [np.array(step['geometry']['coordinates'], dtype=np.float64).reshape((-1, 2)) for step in self.route]
        self.step_idx = 0
        self.requested_at = self.last_position
        cloudlog.warning(f"navd: got a route, {len(self.route)} steps, speed limits {'yes' if any(self.speed_limits) else 'no'}")
      else:
        cloudlog.warning("Got empty route response")
        if new_destination:
          self.clear_route()

    except requests.exceptions.RequestException as e:  # its text has the address, with the place and the token
      cloudlog.error(f"navd: failed to get route: {type(e).__name__}")
      if new_destination:  # else the old route stays until there is a new one
        self.clear_route()

  def send_instruction(self):
    msg = messaging.new_message('navInstruction', valid=True)

    if self.step_idx is None:
      msg.valid = False
      self.pm.send('navInstruction', msg)
      return

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    step = self.route[self.step_idx]
    along_geometry, _ = along_path(self.route_geometry[self.step_idx], self.last_position)
    distance_to_maneuver_along_geometry = step['distance'] - along_geometry

    # Banner instructions are for the following maneuver step, don't use empty last step
    banner_step = step
    if not len(banner_step['bannerInstructions']) and self.step_idx == len(self.route) - 1:
      banner_step = self.route[max(self.step_idx - 1, 0)]

    # Current instruction
    msg.navInstruction.maneuverDistance = distance_to_maneuver_along_geometry
    set_banner(msg.navInstruction, banner_step['bannerInstructions'], distance_to_maneuver_along_geometry)

    # Total remaining distance and time: the rest of this step, then every step after it
    remaining = 1.0 - along_geometry / max(step['distance'], 1)
    future = self.route[self.step_idx + 1:]
    msg.navInstruction.distanceRemaining = step['distance'] * remaining + sum(s['distance'] for s in future)
    msg.navInstruction.timeRemaining = step['duration'] * remaining + sum(s['duration'] for s in future)

    self.pm.send('navInstruction', msg)

    if msg.navInstruction.distanceRemaining < ARRIVED_DISTANCE:
      self.forget_default()

    # Transition to next route segment
    if distance_to_maneuver_along_geometry < -MANEUVER_TRANSITION_THRESHOLD:
      if self.step_idx + 1 < len(self.route):
        self.step_idx += 1
        self.recompute_hold = 0
      else:
        cloudlog.warning("Destination reached")

        # Clear route if driving away from destination
        if np.linalg.norm(local_meters(self.last_position, self.nav_destination)) > REROUTE_DISTANCE:
          self.finish_trip()

  def send_route(self):
    coords = np.concatenate(self.route_geometry) if self.route_geometry is not None else np.empty((0, 2))
    msg = messaging.new_message('navRoute', valid=True)
    msg.navRoute.coordinates = [{'longitude': lon, 'latitude': lat} for lon, lat in coords.tolist()]
    if self.route is not None and self.route_geometry is not None:
      starts = np.cumsum([0] + [len(path) for path in self.route_geometry[:-1]]).tolist()
      maneuvers = [step.get('maneuver', {}) for step in self.route]
      msg.navRoute.maneuvers = [{'index': start, 'type': m.get('type') or '', 'modifier': m.get('modifier') or ''}
                                for start, m in zip(starts, maneuvers, strict=True)]
      msg.navRoute.speedLimits = self.speed_limits
    self.pm.send('navRoute', msg)

  def clear_route(self):
    self.route = None
    self.route_geometry = None
    self.speed_limits = []
    self.step_idx = None
    self.nav_destination = None

  def forget_default(self):
    """The next drive does not go there again. Another default than this destination stays."""
    default = self.params.get("NavDefaultDestination")
    if default is not None and default == self.params.get("NavDestination"):
      self.params.remove("NavDefaultDestination")

  def finish_trip(self):
    self.forget_default()
    self.params.remove("NavDestination")
    self.clear_route()

  def drop_reached_default(self):
    """The car was parked at the last destination: that trip is over."""
    default = self.params.get("NavDefaultDestination")
    if default is not None and default == self.params.get("NavDestination"):
      if np.linalg.norm(local_meters(self.last_position, (default['longitude'], default['latitude']))) < ARRIVED_DISTANCE:
        self.finish_trip()

  def wrong_way(self):
    """The car drives against the current step. A step that comes back on the same road has a stretch in the direction of the car too."""
    assert self.step_idx is not None and self.route_geometry is not None and self.last_position is not None
    if self.course.degrees is None or self.last_speed < WRONG_WAY_SPEED:
      return False
    along = [goes_along(path, self.last_position, self.course.degrees, REROUTE_DISTANCE, WRONG_WAY_DEG)
             for path in self.route_geometry[self.step_idx:self.step_idx + 2]]
    if not along[0] and along[1] and np.linalg.norm(local_meters(self.last_position, self.route_geometry[self.step_idx][-1])) < UTURN_DISTANCE:
      self.step_idx += 1  # a U-turn: the car never drives past the end of the step before it
      return False
    return not along[0]

  def should_recompute(self):
    if self.step_idx is None:
      return True

    assert self.route is not None and self.route_geometry is not None and self.last_position is not None
    # Don't recompute in last segment, assume destination is reached
    if self.step_idx == len(self.route) - 1:
      return False

    # A missed turn or fork: beside the route and farther off every second. GPS that is off stays at its distance.
    # Measured to the whole rest of the route: step_idx can stay behind for some seconds after a turn.
    before, self.off = self.off, min(along_path(path, self.last_position)[1] for path in self.route_geometry[self.step_idx:-1])
    self.left_counter = self.left_counter + 1 if self.off > LEFT_DISTANCE and self.off > before + LEFT_GROWS else 0

    if along_path(self.route_geometry[self.step_idx], self.last_position)[1] > REROUTE_DISTANCE or self.wrong_way():
      self.reroute_counter += 1
    else:
      self.reroute_counter = 0
    moved = np.linalg.norm(local_meters(self.last_position, self.requested_at)) > REROUTE_MOVED
    return bool(moved and (self.reroute_counter > REROUTE_COUNTER_MIN or self.left_counter >= LEFT_COUNTER))


def set_default_destination(params):
  """Every drive starts with the default destination, if there is one, until another one is set."""
  default = params.get("NavDefaultDestination")
  if default is not None and params.get("NavDestination") is None:
    params.put("NavDestination", default, block=True)


def main():
  set_default_destination(Params())

  pm = messaging.PubMaster(['navInstruction', 'navRoute'])
  sm = messaging.SubMaster(['gpsLocation', 'gpsLocationExternal', 'carState', 'deviceMotion'])

  rk = Ratekeeper(1.0)
  route_engine = RouteEngine(sm, pm)
  while True:
    route_engine.update()
    rk.keep_time()


if __name__ == "__main__":
  main()
