"""Search for addresses and businesses near the car, by the service that also gives navd its routes.
The text, the position and the token are in the request's address: neither it nor an exception's text goes into a log."""
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import requests

from openpilot.common.api import API_HOST
from openpilot.common.params import Params
from openpilot.common.realtime import drop_realtime
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.lib.api_helpers import get_token

SEARCH_URL = API_HOST.rstrip('/') + '/v1/nav/search/searchbox/v1/forward'
MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 256  # more is refused
MAX_PLACES = 5
MAX_ANSWERS = 10  # the most that the service gives
NEAR_DEG = 1.  # half the height of the box around the car that is searched for businesses, about 70 miles
TIMEOUT = 10  # seconds
TYPING_PAUSE = 0.4  # seconds without a new letter before a search

NO_NETWORK = 'no internet connection'
NOT_ALLOWED = 'not allowed, search needs comma prime'
TOO_MANY = 'too many searches, wait a moment'
FAILED = 'search failed'

Position = tuple[float, float]  # (longitude, latitude)


class SearchError(Exception):
  """Its text is for the driver."""


def parse_places(response: dict) -> list[dict]:
  places = []
  for feature in response['features']:
    properties = feature['properties']
    coordinates = properties['coordinates']
    # the place on the street where a car stops, if there is one, not the middle of the building
    points = coordinates.get('routable_points') or [coordinates]
    point = next((p for p in points if p.get('name') == 'default'), points[0])
    name = properties['name']
    address = [part for part in (properties.get('address'), properties.get('place_formatted')) if part and part != name]
    places.append({
      'name': name,
      'address': ', '.join(address),
      'latitude': float(point['latitude']),
      'longitude': float(point['longitude']),
      'distance': properties.get('distance'),  # meters in a straight line, None without a position
      'business': properties.get('feature_type') == 'poi',
    })
  return places


def letters(text: str) -> str:
  """Buc-ee's and bucees are the same name."""
  return ''.join(c for c in text.casefold() if c.isalnum())


def nearest_first(query: str, places: list[dict], near: list[dict]) -> list[dict]:
  """The service does not order by distance: a chain's store 250 miles away can come before the one in the next town.
  When it takes the text for a business, the ones with that name come first, the nearest at the top. Addresses and cities keep its order."""
  name = letters(query)
  if name and len(places) and places[0]['business']:
    named = {(p['latitude'], p['longitude']): p for p in places + near if p['business'] and name in letters(p['name']) and p['distance'] is not None}
    places = sorted(named.values(), key=lambda p: p['distance']) + [p for p in places if (p['latitude'], p['longitude']) not in named]
  return places


def ask(request: dict) -> list[dict]:
  response = requests.get(SEARCH_URL, params=request, timeout=TIMEOUT)
  status = response.status_code
  if status in (401, 403):
    raise SearchError(NOT_ALLOWED)
  if status == 429:
    raise SearchError(TOO_MANY)
  if status != 200:
    cloudlog.error(f"place search failed, status {status}")
    raise SearchError(f'{FAILED} ({status})')
  return parse_places(response.json())


def ask_near(request: dict, position: Position) -> list[dict]:
  """The businesses around the car, or none: the search works without them."""
  longitude, latitude = position
  wide = NEAR_DEG / max(math.cos(math.radians(latitude)), 0.1)
  box = longitude - wide, latitude - NEAR_DEG, longitude + wide, latitude + NEAR_DEG
  try:
    return ask(request | {'types': 'poi', 'bbox': ','.join(f'{x:.4f}' for x in box)})
  except (SearchError, requests.RequestException, KeyError, IndexError, TypeError, ValueError, AttributeError):
    return []


def search_places(query: str, position: Position | None, params: Params) -> list[dict]:
  try:
    request = {
      'access_token': get_token(params.get("DongleId") or ''),
      'q': query[:MAX_QUERY_LENGTH],
      'auto_complete': 'true',
      'limit': str(MAX_ANSWERS),
      'types': 'poi,address,street,place',
      'language': (params.get("LanguageSetting") or 'en').replace('main_', '').split('-')[0],
    }
    if position is None:
      return ask(request)[:MAX_PLACES]
    request['proximity'] = f'{position[0]},{position[1]}'
    with ThreadPoolExecutor(1) as pool:
      near = pool.submit(ask_near, request, position)
      places = ask(request)
      return nearest_first(query, places, near.result())[:MAX_PLACES]
  except requests.JSONDecodeError:  # also a RequestException, but the network works
    raise SearchError(FAILED) from None
  except requests.RequestException:
    raise SearchError(NO_NETWORK) from None
  except (KeyError, IndexError, TypeError, ValueError, AttributeError, RuntimeError) as e:  # an unexpected reply, or no token
    cloudlog.error(f"place search failed, {type(e).__name__}")
    raise SearchError(FAILED) from None


@dataclass(frozen=True)
class SearchResult:
  query: str = ''
  places: list[dict] = field(default_factory=list)
  error: str = ''


class PlaceSearch:
  """Searches in its own thread, after a pause in the typing. An answer to an older text is dropped."""

  def __init__(self, params: Params, search: Callable[[str, Position | None, Params], list[dict]] = search_places):
    self._params = params
    self._search = search
    self._thread: threading.Thread | None = None
    self._wake = threading.Event()
    self._pause = TYPING_PAUSE
    self._request: tuple[str, Position | None] = '', None
    self.result = SearchResult()

  @property
  def query(self) -> str:
    return self._request[0]

  @property
  def searching(self) -> bool:
    return len(self.query) >= MIN_QUERY_LENGTH and self.result.query != self.query

  def set_text(self, text: str, position: Position | None, typing: bool = True):
    """Without a position, the last one that navd saved is used."""
    query = text.strip()
    if query != self.query:
      self._pause = TYPING_PAUSE if typing else 0
      self._start(query, position)

  def retry(self, position: Position | None):
    self._start(self.query, position)

  def locate(self, position: Position | None):
    """The first GPS fix after a search without one: search again, near the car."""
    if position is not None and self._request[1] is None and len(self.query) >= MIN_QUERY_LENGTH:
      self.retry(position)

  def _start(self, query: str, position: Position | None):
    self.result = SearchResult()  # the car moved since an older answer to the same text
    self._request = query, position
    if self._thread is None:  # not in __init__: threads do not survive the manager's fork
      self._thread = threading.Thread(target=self._run, daemon=True)
      self._thread.start()
    self._wake.set()

  def _run(self):
    drop_realtime()
    while True:
      self._wake.wait()
      while self._wake.is_set():
        self._wake.clear()
        self._wake.wait(self._pause)
      self.update()

  def update(self):
    request = self._request
    query, position = request
    if len(query) < MIN_QUERY_LENGTH or query == self.result.query:
      return
    if position is None:
      last = self._params.get("NavLastPosition")
      position = (last['longitude'], last['latitude']) if last is not None else None
    try:
      places = self._search(query, position, self._params)
      if position is None:  # the service guesses a place, its distances are not from the car
        places = [place | {'distance': None} for place in places]
      result = SearchResult(query, places)
    except SearchError as e:
      result = SearchResult(query, error=str(e))
    if request is self._request:
      self.result = result
