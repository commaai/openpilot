import json
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

import requests

from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.navigation import search
from openpilot.selfdrive.navigation.destination import MAX_RECENTS, get_destination, get_recents, set_destination, stop_navigation
from openpilot.selfdrive.navigation.search import PlaceSearch, SearchError, parse_places, search_places

CITY_HALL = {
  'type': 'Feature',
  'geometry': {'type': 'Point', 'coordinates': [-122.4193, 37.7793]},
  'properties': {
    'name': 'San Francisco City Hall', 'feature_type': 'poi', 'address': '1 Dr Carlton B Goodlett Pl',
    'place_formatted': 'San Francisco, California 94102, United States', 'distance': 25,
    'coordinates': {'latitude': 37.7793, 'longitude': -122.4193, 'routable_points': [
      {'name': 'entrance', 'latitude': 1, 'longitude': 1}, {'name': 'default', 'latitude': 37.7792, 'longitude': -122.4186}]},
  },
}


def params_with(values):
  params = MagicMock()
  params.get.side_effect = values.get
  return params


def reply(status=200, body=None):
  response = requests.Response()
  response.status_code = status
  response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
  return response


def place(name, latitude):
  return {'name': name, 'address': 'street', 'latitude': latitude, 'longitude': 0., 'distance': 5.}


class TestSearch(unittest.TestCase):
  def setUp(self):
    self.enterContext(patch.object(search, 'get_token', return_value='test-token'))
    self.log = self.enterContext(patch.object(search, 'cloudlog'))

  def test_parse_places(self):
    street = {'properties': {'name': 'Coffee Rd', 'place_formatted': 'Modesto', 'coordinates': {'latitude': 37, 'longitude': -120}}}
    self.assertEqual(parse_places({'features': [CITY_HALL, street]}), [
      # the car goes to the street in front of the building
      {'name': 'San Francisco City Hall', 'address': '1 Dr Carlton B Goodlett Pl, San Francisco, California 94102, United States',
       'latitude': 37.7792, 'longitude': -122.4186, 'distance': 25, 'business': True},
      {'name': 'Coffee Rd', 'address': 'Modesto', 'latitude': 37, 'longitude': -120, 'distance': None, 'business': False},
    ])
    self.assertEqual(parse_places({'features': []}), [])

  def test_request(self):
    params = params_with({'DongleId': 'test', 'LanguageSetting': 'main_pt-BR'})
    with patch('requests.get', return_value=reply(body={'features': [CITY_HALL]})) as get:
      self.assertEqual(search_places('city hall', (-122.4, 37.8), params)[0]['name'], 'San Francisco City Hall')
      sent = get.call_args.kwargs['params']
      self.assertEqual((sent['q'], sent['proximity'], sent['language'], sent['access_token']), ('city hall', '-122.4,37.8', 'pt', 'test-token'))
      self.assertTrue(get.call_args.args[0].endswith('/v1/nav/search/searchbox/v1/forward'))  # the proxy that navd uses
      get.reset_mock()
      search_places('city hall', None, params)
      self.assertNotIn('proximity', get.call_args.kwargs['params'])
      get.assert_called_once()
      get.return_value = reply(body={'features': [CITY_HALL] * 9})
      self.assertEqual(len(search_places('city hall', None, params)), search.MAX_PLACES)

  def answers(self, query, far, near):
    def get(url, params, timeout):
      found = near if 'bbox' in params else far
      return found if isinstance(found, requests.Response) else reply(body={'features': found})
    with patch('requests.get', side_effect=get):
      return [(p['name'], p['distance']) for p in search_places(query, (-97., 32.), params_with({}))]

  def test_nearest_first(self):
    def found(name, km, kind='poi'):
      return {'properties': {'name': name, 'feature_type': kind, 'distance': km * 1000, 'coordinates': {'latitude': 32 + km / 111, 'longitude': -97}}}

    far, middle, near = (found("Buc-ee's", km) for km in (400, 120, 30))
    other = found('Beaver Gifts', 5)
    for text in ("Buc-ee's", 'bucees', 'BUC EE'):
      self.assertEqual(self.answers(text, [far, other, middle], [near, middle, other]),
                       [("Buc-ee's", 30e3), ("Buc-ee's", 120e3), ("Buc-ee's", 400e3), ('Beaver Gifts', 5e3)])
    # the search around the car fails: the order is right with what is there
    self.assertEqual(self.answers('bucees', [far, middle], reply(500, {})), [("Buc-ee's", 120e3), ("Buc-ee's", 400e3)])
    # a city or an address is not pushed down by a shop of that name
    city, shop = found('Austin', 300, 'place'), found('Austin Shoes', 2)
    self.assertEqual(self.answers('austin', [city, shop], [shop]), [('Austin', 300e3), ('Austin Shoes', 2e3)])

  def test_messages(self):
    """Each way to fail has its own text, and no text, place or token goes into the log."""
    secret = 'secret text'
    for answer, message in (
      (requests.ConnectionError(secret), search.NO_NETWORK),
      (requests.Timeout(secret), search.NO_NETWORK),
      (reply(401, {}), search.NOT_ALLOWED),
      (reply(403, {}), search.NOT_ALLOWED),
      (reply(429, {}), search.TOO_MANY),
      (reply(500, {}), 'search failed (500)'),
      (reply(200, b'<html>'), search.FAILED),
      (reply(200, {'message': secret}), search.FAILED),
      (reply(200, []), search.FAILED),
    ):
      with self.subTest(message=message), patch('requests.get', side_effect=[answer, answer]), self.assertRaises(SearchError) as error:
        search_places(secret, (12.345, 54.321), params_with({}))
      self.assertEqual(str(error.exception), message)
    for word in ('secret', '12.345', '54.321', 'test-token'):
      self.assertNotIn(word, str(self.log.mock_calls))


class TestPlaceSearch(unittest.TestCase):
  def wait(self, condition):
    end = time.monotonic() + 5
    while not condition():
      self.assertLess(time.monotonic(), end)
      time.sleep(0.005)

  def test_typing(self):
    """One search after a pause, not one per letter."""
    lookup = MagicMock(return_value=[place('a', 1.)])
    params = params_with({'NavLastPosition': {'latitude': 2, 'longitude': 3}})
    places = PlaceSearch(params, lookup)
    with patch.object(search, 'TYPING_PAUSE', 0.1):
      for text in ('c', 'co', 'cof', 'coff', 'coff '):
        places.set_text(text, None)
        self.assertEqual(places.searching, len(text) >= 3)
      self.wait(lambda: not places.searching)
      lookup.assert_called_once_with('coff', (3, 2), params)  # near the last position while the car is off
      self.assertEqual(places.result.places, [place('a', 1.)])
      places.set_text('', None)
      self.assertFalse(places.searching)
      places.set_text('coffee', (4, 5))
      self.wait(lambda: not places.searching)
      lookup.assert_called_with('coffee', (4, 5), params)
      places.set_text('', None)
      places.set_text('coffee', (6, 7))  # the same text at another place
      self.assertTrue(places.searching)
      self.wait(lambda: not places.searching)
      lookup.assert_called_with('coffee', (6, 7), params)

  def test_late_answer(self):
    """An answer that comes after the text changed is not shown."""
    started, go_on = threading.Event(), threading.Event()

    def lookup(query, position, params):
      started.set()
      go_on.wait(5)
      return [place(query, 1.)]

    places = PlaceSearch(params_with({}), lookup)
    with patch.object(search, 'TYPING_PAUSE', 0.01):
      places.set_text('first', None)
      self.assertTrue(started.wait(5))
      places.set_text('second', None)
      go_on.set()
      self.wait(lambda: not places.searching)
    self.assertEqual(places.result.places[0]['name'], 'second')

  def test_spoken(self):
    """Spoken text is complete, it doesn't wait for more letters."""
    places = PlaceSearch(params_with({}), MagicMock(return_value=[place('a', 1.)]))
    with patch.object(search, 'TYPING_PAUSE', 60):
      places.set_text('coffee', None, typing=False)
      self.wait(lambda: not places.searching)
    self.assertEqual(places.result.places[0]['name'], 'a')

  def test_first_fix(self):
    """Without a position the service guesses one: no distances then, and a new search at the first fix."""
    lookup = MagicMock(side_effect=lambda *_: [place('a', 1.) | {'distance': 640.}])
    places = PlaceSearch(params_with({}), lookup)
    with patch.object(search, 'TYPING_PAUSE', 0.01):
      places.set_text('pancakes', None)
      self.wait(lambda: not places.searching)
      self.assertIsNone(places.result.places[0]['distance'])
      places.locate(None)
      self.assertFalse(places.searching)
      places.locate((3, 4))
      self.wait(lambda: not places.searching)
      self.assertEqual(places.result.places[0]['distance'], 640.)
      places.locate((3, 5))
      self.assertFalse(places.searching)
    self.assertEqual([call.args[1] for call in lookup.call_args_list], [None, (3, 4)])

  def test_retry(self):
    lookup = MagicMock(side_effect=[SearchError('broken'), [place('a', 1.)]])
    places = PlaceSearch(params_with({}), lookup)
    with patch.object(search, 'TYPING_PAUSE', 0.01):
      places.set_text('coffee', None)
      self.wait(lambda: not places.searching)
      self.assertEqual((places.result.error, places.result.places), ('broken', []))
      places.retry(None)
      self.wait(lambda: not places.searching)
    self.assertEqual((places.result.error, len(places.result.places)), ('', 1))


class TestDestination(unittest.TestCase):
  def setUp(self):
    self.enterContext(OpenpilotPrefix())
    self.params = Params()

  def wait(self, key, value):
    end = time.monotonic() + 5
    while self.params.get(key) != value:
      self.assertLess(time.monotonic(), end)
      time.sleep(0.005)

  def test_set_and_stop(self):
    self.params.put('NavDefaultDestination', {'latitude': 7., 'longitude': 0.}, block=True)  # set from outside, without a name
    self.assertIsNone(get_destination(self.params, onroad=True))
    self.assertEqual(get_destination(self.params, onroad=False), {'latitude': 7., 'longitude': 0.})
    set_destination(self.params, place('a', 1.))
    stored = {'name': 'a', 'address': 'street', 'latitude': 1., 'longitude': 0.}  # the distance is only true for the search
    self.wait('NavDestination', stored)
    self.wait('NavDefaultDestination', stored)
    set_destination(self.params, place('b', 2.))  # another pick replaces both
    self.wait('NavDestination', {'name': 'b', 'address': 'street', 'latitude': 2., 'longitude': 0.})
    self.wait('NavDefaultDestination', {'name': 'b', 'address': 'street', 'latitude': 2., 'longitude': 0.})
    self.assertEqual([recent['name'] for recent in get_recents(self.params)], ['b', 'a', 'last destination'])
    stop_navigation(self.params)
    self.assertIsNone(self.params.get('NavDestination'))
    self.assertIsNone(self.params.get('NavDefaultDestination'))
    self.assertEqual(len(get_recents(self.params)), 3)

  def test_recents(self):
    for i in [*range(MAX_RECENTS + 3), 5]:
      set_destination(self.params, place(str(i), float(i)))
      self.wait('NavDestination', {'name': str(i), 'address': 'street', 'latitude': float(i), 'longitude': 0.})
    self.assertEqual([recent['name'] for recent in get_recents(self.params)], ['5', '10', '9', '8', '7', '6', '4', '3'])
