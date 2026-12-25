import asyncio
import json
import os
import socket
import stat
import threading
import time

import capnp
import requests
from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import messaging, log
from teleoprtc.tracks import VIDEO_CLOCK_RATE

from openpilot.system.webrtc import helpers
from openpilot.system.webrtc.device.messaging import CerealOutgoingMessageProxy, CerealIncomingMessageProxy
from openpilot.system.webrtc.webrtcd import MAX_BODY_SIZE, ServerState, WebrtcdHandler, WebrtcdHTTPServer, handle_get_stream
from openpilot.system.webrtc.device.video import LiveStreamVideoStreamTrack


class TestStreamSession(OpenpilotTestCase):
  def setup_method(self):
    self.loop = asyncio.new_event_loop()

  def teardown_method(self):
    self.loop.stop()
    self.loop.close()

  def test_outgoing_proxy(self, mocker):
    test_msg = log.Event.new_message()
    test_msg.logMonoTime = 123
    test_msg.valid = True
    test_msg.customReservedRawData0 = b"test"
    expected_dict = {"type": "customReservedRawData0", "logMonoTime": 123, "valid": True, "data": "test"}
    expected_json = json.dumps(expected_dict).encode()

    channel = mocker.Mock()
    channel.is_open.return_value = True
    proxy = CerealOutgoingMessageProxy(["customReservedRawData0"])
    def mocked_update(t):
      proxy.sm.update_msgs(0, [test_msg])

    mocker.patch.object(messaging.SubMaster, "update", side_effect=mocked_update)
    proxy.add_channel(channel)

    proxy.update()

    channel.send.assert_called_once_with(expected_json)

  def test_outgoing_proxy_raw(self, mocker):
    pm = messaging.PubMaster(["customReservedRawData0"])
    proxy = CerealOutgoingMessageProxy(["customReservedRawData0"], raw=True)
    channel = mocker.Mock()
    channel.is_open.return_value = True
    channel.max_message_size.return_value = 1024
    proxy.add_channel(channel)

    small = messaging.new_message(None, customReservedRawData0=b"test").to_bytes()
    big = messaging.new_message(None, customReservedRawData0=bytes(2048)).to_bytes()
    pm.send("customReservedRawData0", small)
    pm.send("customReservedRawData0", big)
    proxy.update()

    # raw capnp bytes are passed through, messages bigger than the channel's max are dropped
    channel.send.assert_called_once_with(small)

  def test_incoming_proxy(self, mocker):
    tested_msgs = [
      {"type": "customReservedRawData0", "data": "test"}, # primitive
      {"type": "can", "data": [{"address": 0, "dat": "", "src": 0}]}, # list
      {"type": "testJoystick", "data": {"axes": [0, 0], "buttons": [False]}}, # dict
    ]

    mocked_pubmaster = mocker.MagicMock(spec=messaging.PubMaster)

    proxy = CerealIncomingMessageProxy(mocked_pubmaster)

    for msg in tested_msgs:
      proxy.send(json.dumps(msg).encode())

      mocked_pubmaster.send.assert_called_once()
      mt, md = mocked_pubmaster.send.call_args.args
      msg_type = msg["type"]
      assert isinstance(msg_type, str)
      assert mt == msg_type
      assert isinstance(md, capnp._DynamicStructBuilder)
      assert hasattr(md, msg_type)

      mocked_pubmaster.reset_mock()

  def test_livestream_track(self, mocker):
    fake_msg = messaging.new_message("livestreamCabinEncodeData")

    config = {"receive.return_value": fake_msg.to_bytes()}
    mocker.patch("msgq.SubSocket", spec=True, **config)
    track = LiveStreamVideoStreamTrack("driver")

    assert track.id.startswith("driver")

    for i in range(5):
      packet = self.loop.run_until_complete(track.recv())
      if i == 0:
        start_ns = time.monotonic_ns()
        start_pts = packet.pts
      assert abs(i + packet.pts - (start_pts + (((time.monotonic_ns() - start_ns) * VIDEO_CLOCK_RATE) // 1_000_000_000))) < 450 #5ms
      assert bytes(packet) == b""

  def test_stream_rejects_non_json_content_type(self):
    response = self.loop.run_until_complete(handle_get_stream(ServerState(), b"{}", "text/plain"))

    assert response == (415, b'{"error": "unsupported media type"}', "application/json; charset=utf-8")


class TestWebrtcdHTTP(OpenpilotTestCase):
  def setup_method(self):
    self.loop = asyncio.new_event_loop()
    self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
    self.loop_thread.start()
    self.server = WebrtcdHTTPServer(("127.0.0.1", 0), WebrtcdHandler)
    self.server.state = ServerState()
    self.server.loop = self.loop
    self.server.token = "test-token"
    self.port = self.server.server_address[1]
    self.http_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
    self.http_thread.start()

  def teardown_method(self):
    self.server.shutdown()
    self.server.server_close()
    self.http_thread.join()
    self.loop.call_soon_threadsafe(self.loop.stop)
    self.loop_thread.join()
    self.loop.close()

  def _request(self, method, path, headers=None, **kwargs):
    return requests.request(method, f"http://127.0.0.1:{self.port}{path}", headers=headers, timeout=5, **kwargs)

  def test_auth_required(self):
    assert self._request("GET", "/schema").status_code == 401
    assert self._request("GET", "/schema", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert self._request("GET", "/schema", headers={"Authorization": "Bearer test-token"}).status_code == 200
    assert self._request("POST", "/notify", headers={"Authorization": "Bearer test-token"}, json={}).status_code == 200
    assert self._request("POST", "/notify", json={}).status_code == 401

  def test_host_and_origin_checks(self):
    auth = {"Authorization": "Bearer test-token"}
    assert self._request("GET", "/schema", headers={**auth, "Host": "evil.com"}).status_code == 403
    assert self._request("GET", "/schema", headers={**auth, "Host": f"localhost:{self.port + 1}"}).status_code == 403
    assert self._request("GET", "/schema", headers={**auth, "Host": f"localhost:{self.port}"}).status_code == 200
    assert self._request("GET", "/schema", headers={**auth, "Host": f"127.0.0.1:{self.port}"}).status_code == 200
    assert self._request("GET", "/schema", headers={**auth, "Host": f"[::1]:{self.port}"}).status_code == 200
    assert self._request("GET", "/schema", headers={**auth, "Origin": "http://evil.com"}).status_code == 403
    assert self._request("GET", "/schema", headers={**auth, "Origin": f"http://localhost:{self.port}"}).status_code == 200

  def test_body_size_cap(self):
    request = f"POST /notify HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\nAuthorization: Bearer test-token\r\nContent-Length: {MAX_BODY_SIZE + 1}\r\n\r\n"
    with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
      s.sendall(request.encode())
      data = s.recv(4096)
    assert data.startswith(b"HTTP/1.1 413")

  def test_stream_rejects_non_json_content_type(self):
    headers = {"Authorization": "Bearer test-token", "Content-Type": "text/plain"}
    assert self._request("POST", "/stream", headers=headers, data="{}").status_code == 415

  def test_token_file_permissions(self):
    token = helpers.write_webrtcd_token()
    path = helpers.webrtcd_token_path()
    assert helpers.read_webrtcd_token() == token
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    os.unlink(path)
    assert helpers.read_webrtcd_token() is None

  def test_post_stream_request_sends_token(self, mocker):
    mocker.patch.object(helpers, "read_webrtcd_token", return_value="tok")
    post = mocker.patch.object(helpers.requests, "post")
    post.return_value.json.return_value = {"sdp": "sdp", "type": "answer"}
    helpers.post_stream_request(helpers.StreamRequestBody("sdp", [], True))
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer tok"}

  def test_wait_for_webrtcd_sends_token(self, mocker):
    mocker.patch.object(helpers, "read_webrtcd_token", return_value="tok")
    get = mocker.patch.object(helpers.requests, "get")
    get.return_value.ok = True
    helpers.wait_for_webrtcd()
    assert get.call_args.kwargs["headers"] == {"Authorization": "Bearer tok"}
