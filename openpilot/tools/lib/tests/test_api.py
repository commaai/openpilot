from io import BytesIO
import unittest
from unittest.mock import patch

from requests import Response

from openpilot.tools.lib.api import APIError, CommaApi, UnauthorizedError


class TestCommaApi(unittest.TestCase):
  def request(self, status_code, body):
    response = Response()
    response.status_code = status_code
    response.raw = BytesIO(body)
    api = CommaApi()
    with patch.object(api.session, 'request', return_value=response):
      return api.get('test-endpoint')

  def test_auth_error_with_html_response(self):
    with self.assertRaisesRegex(UnauthorizedError, 'Authenticate with op auth'):
      self.request(401, b'<html>Unauthorized</html>')

  def test_auth_error_with_empty_response(self):
    with self.assertRaisesRegex(UnauthorizedError, 'Authenticate with op auth'):
      self.request(403, b'')

  def test_auth_error_with_json_response(self):
    with self.assertRaisesRegex(UnauthorizedError, 'Authenticate with op auth'):
      self.request(401, b'{"error":"Unauthorized"}')

  def test_success_with_json_response(self):
    self.assertEqual(self.request(200, b'{"result":"ok"}'), {'result': 'ok'})

  def test_other_api_error(self):
    with self.assertRaisesRegex(APIError, '404:Not found') as error:
      self.request(404, b'{"error":"Not found"}')

    self.assertEqual(error.exception.status_code, 404)
