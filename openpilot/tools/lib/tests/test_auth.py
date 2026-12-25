import threading
from urllib.parse import parse_qs, urlsplit

import requests

from openpilot.common.test import OpenpilotTestCase
from openpilot.tools.lib import auth


class TestAuth(OpenpilotTestCase):
  def setup_method(self):
    self.server = auth.ClientRedirectServer(('localhost', 0), auth.ClientRedirectHandler)
    self.server.expected_state = auth.auth_state(self.server.server_port)
    self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
    self.thread.start()

  def teardown_method(self):
    self.server.shutdown()
    self.server.server_close()
    self.thread.join()

  def _get(self, path):
    return requests.get(f'http://localhost:{self.server.server_port}{path}', timeout=5)

  def test_redirect_link_state(self):
    for method in ('google', 'apple', 'github'):
      query = parse_qs(urlsplit(auth.auth_redirect_link(method, 12345)).query)
      assert query['state'] == ['service,localhost:12345']

  def test_callback_accepts_matching_state(self):
    state = self.server.expected_state
    resp = self._get(f'/auth?code=abc&provider=g&state={state}')
    assert resp.status_code == 200
    assert self.server.query_params['code'] == ['abc']
    assert self.server.query_params['provider'] == ['g']
    assert self.server.query_params['state'] == [state]

  def test_callback_rejects_missing_or_wrong_state(self):
    for query in ('code=abc&provider=g', 'code=abc&provider=g&state=wrong'):
      resp = self._get(f'/auth?{query}')
      assert resp.status_code == 400
      assert self.server.query_params == {}

  def test_error_callback_requires_state(self):
    resp = self._get('/auth?error=access_denied')
    assert resp.status_code == 400
    assert self.server.query_params == {}

    resp = self._get(f'/auth?error=access_denied&state={self.server.expected_state}')
    assert resp.status_code == 200
    assert self.server.query_params['error'] == ['access_denied']

  def test_callback_without_code_or_error_is_ignored(self):
    resp = self._get('/auth')
    assert resp.status_code == 200
    assert self.server.query_params == {}

  def test_login_ignores_callback_with_wrong_state(self, mocker):
    class FakeBrowser:
      def __init__(self, args, **kwargs):
        port = int(parse_qs(urlsplit(args[-1]).query)['state'][0].split(':')[-1])

        def send():
          requests.get(f'http://localhost:{port}/auth?code=bad&provider=g&state=wrong', timeout=5)
          requests.get(f'http://localhost:{port}/auth?code=good&provider=g&state=service,localhost:{port}', timeout=5)

        threading.Thread(target=send, daemon=True).start()

      def poll(self):
        return None

    mocker.patch.object(auth.subprocess, 'Popen', FakeBrowser)
    api = mocker.MagicMock()
    api.post.return_value = {'access_token': 'token'}
    api.get.return_value = {}
    mocker.patch.object(auth, 'CommaApi', return_value=api)
    set_token = mocker.patch.object(auth, 'set_token')

    assert auth.login('google', timeout=5) == {'success': True}
    assert api.post.call_args.kwargs['data']['code'] == ['good']
    set_token.assert_called_once_with('token')
