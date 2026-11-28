from functools import wraps
import json
import multiprocessing
import os
import requests
import shutil
import socket
import time
import threading
import queue
from dataclasses import asdict, replace
from datetime import datetime, timedelta
from unittest import mock

from websocket import ABNF
from websocket._exceptions import WebSocketConnectionClosedException

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.cereal import log, messaging

from openpilot.common.params import Params
from openpilot.common.timeout import Timeout
from openpilot.system.athena import athenad
from openpilot.system.athena.athenad import MAX_RETRY_COUNT, UPLOAD_SESS, dispatcher
from openpilot.system.athena.tests.helpers import HTTPRequestHandler, MockWebsocket, MockApi, EchoSocket
from openpilot.selfdrive.test.helpers import http_server_context
from openpilot.common.hardware.hw import Paths


def seed_athena_server(host, port):
  with Timeout(2, 'HTTP Server seeding failed'):
    while True:
      try:
        UPLOAD_SESS.put(f'http://{host}:{port}/qlog.zst', data='', timeout=10)
        break
      except requests.exceptions.ConnectionError:
        time.sleep(0.1)

def with_upload_handler(func):
  @wraps(func)
  def wrapper(*args, **kwargs):
    end_event = threading.Event()
    thread = threading.Thread(target=athenad.upload_handler, args=(end_event,))
    thread.start()
    try:
      return func(*args, **kwargs)
    finally:
      end_event.set()
      # wake the handler from its blocking queue get
      athenad.cancelled_uploads.add('wakeup')
      athenad.upload_queue.put_nowait(athenad.UploadItem(path='', url='', headers={}, created_at=0, id='wakeup'))
      thread.join()
  return wrapper

def mock_create_connection(mocker):
  return mocker.patch('openpilot.system.athena.athenad.create_connection')

def host():
  with http_server_context(handler=HTTPRequestHandler, setup=seed_athena_server) as (host, port):
    yield f"http://{host}:{port}"

class TestAthenadMethods(OpenpilotTestCase):
  def setup_method(self):
    athenad.Api = MockApi  # ty: ignore[invalid-assignment]  # test double
    self.default_params = {
      "DongleId": "0000000000000000",
      "GithubSshKeys": "ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQC307aE+nuHzTAgaJhzSf5v7ZZQW9gaperjhCmyPyl4PzY7T1mDGenTlVTN7yoVFZ9UfO9oMQqo0n1OwDIiqbIFxqnhrHU0cYfj88rI85m5BEKlNu5RdaVTj1tcbaPpQc5kZEolaI1nDDjzV0lwS7jo5VYDHseiJHlik3HH1SgtdtsuamGR2T80q1SyW+5rHoMOJG73IH2553NnWuikKiuikGHUYBd00K1ilVAK2xSiMWJp55tQfZ0ecr9QjEsJ+J/efL4HqGNXhffxvypCXvbUYAFSddOwXUPo5BTKevpxMtH+2YrkpSjocWA04VnTYFiPG6U4ItKmbLOTFZtPzoez private", # noqa: E501
      "GithubUsername": "commaci",
      "AthenadUploadQueue": [],
    }

    self.params = Params()
    for k, v in self.default_params.items():
      self.params.put(k, v, block=True)
    self.params.put_bool("GsmMetered", True, block=True)

    athenad.upload_queue = queue.PriorityQueue()
    athenad.cur_upload_items.clear()
    athenad.cancelled_uploads.clear()

    for i in os.listdir(Paths.log_root()):
      p = os.path.join(Paths.log_root(), i)
      if os.path.isdir(p):
        shutil.rmtree(p)
      else:
        os.unlink(p)

  # *** test helpers ***

  @staticmethod
  def _wait_for_upload():
    now = time.monotonic()
    while time.monotonic() - now < 5:
      if athenad.upload_queue.qsize() == 0:
        break

  @staticmethod
  def _create_file(file: str, parent: str | None = None, data: bytes = b'') -> str:
    fn = os.path.join(Paths.log_root() if parent is None else parent, file)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with open(fn, 'wb') as f:
      f.write(data)
    return fn


  # *** test cases ***

  def test_nav_destination(self):
    set_destination = dispatcher["setNavDestination"]
    destination = {"latitude": 32.875134, "longitude": -117.209777}
    assert set_destination(**destination) == {"success": 1}
    assert self.params.get("NavDestination") == destination

    # out of range and non-finite coordinates are rejected without touching the destination
    for latitude, longitude in [(91, 0), (0, -181), (float('nan'), 0), (0, float('inf'))]:
      with self.assertRaises(TypeError):
        set_destination(latitude, longitude)
      assert self.params.get("NavDestination") == destination

    assert dispatcher["clearNavDestination"]() == {"success": 1}
    assert dispatcher["clearNavDestination"]() == {"success": 1}
    assert self.params.get("NavDestination") is None

  def test_get_message(self):
    with self.assertRaises(TimeoutError) as _:
      dispatcher["getMessage"]("controlsState", timeout=100)

    end_event = multiprocessing.Event()

    pub_sock = messaging.pub_sock("deviceState")

    def send_deviceState():
      while not end_event.is_set():
        msg = messaging.new_message('deviceState')
        pub_sock.send(msg.to_bytes())
        time.sleep(0.01)

    p = multiprocessing.Process(target=send_deviceState)
    p.start()
    time.sleep(0.1)
    try:
      deviceState = dispatcher["getMessage"]("deviceState")
      assert deviceState['deviceState']
    finally:
      end_event.set()
      p.join()

  def test_list_data_directory(self):
    route = '2021-03-29--13-32-47'
    segments = [0, 1, 2, 3, 11]

    filenames = ['qlog.zst', 'qcamera.ts', 'rlog.zst', 'fcamera.hevc', 'ecamera.hevc', 'dcamera.hevc']
    files = [f'{route}--{s}/{f}' for s in segments for f in filenames]
    for file in files:
      self._create_file(file)

    resp = dispatcher["listDataDirectory"]()
    assert resp, 'list empty!'
    assert len(resp) == len(files)

    resp = dispatcher["listDataDirectory"](f'{route}--123')
    assert len(resp) == 0

    prefix = f'{route}'
    expected = list(filter(lambda f: f.startswith(prefix), files))
    resp = dispatcher["listDataDirectory"](prefix)
    assert resp, 'list empty!'
    assert len(resp) == len(expected)

    prefix = f'{route}--1'
    expected = list(filter(lambda f: f.startswith(prefix), files))
    resp = dispatcher["listDataDirectory"](prefix)
    assert resp, 'list empty!'
    assert len(resp) == len(expected)

    prefix = f'{route}--1/'
    expected = list(filter(lambda f: f.startswith(prefix), files))
    resp = dispatcher["listDataDirectory"](prefix)
    assert resp, 'list empty!'
    assert len(resp) == len(expected)

    prefix = f'{route}--1/q'
    expected = list(filter(lambda f: f.startswith(prefix), files))
    resp = dispatcher["listDataDirectory"](prefix)
    assert resp, 'list empty!'
    assert len(resp) == len(expected)

  def test_video_clip_hardware_encoder(self, mocker):
    clip = athenad.VideoClips.Clip("route", "fcamera.hevc", 10, 130, 2, 4, "clip.mp4", 123)
    clips = athenad.VideoClips()
    process = mocker.Mock(stdin=None, returncode=0)
    process.poll.return_value = 0
    popen = mocker.patch("openpilot.system.athena.athenad.subprocess.Popen", return_value=process)
    mocker.patch.object(athenad, "PC", False)

    clips._encode(clip, ["segment0", "segment1"], "output.mp4", 10, 120)

    metadata = json.dumps(asdict(clip), separators=(',', ':'))
    assert popen.call_args.args[0] == [
      os.path.join(athenad.BASEDIR, "openpilot/system/loggerd/encoderd"), "--clip", "output.mp4", "10", "120",
      "--bitrate", "2000000", "--speedup", "4", "--metadata", metadata, "--", "segment0", "segment1",
    ]
    assert popen.call_args.kwargs["stdin"] == athenad.subprocess.DEVNULL

  def test_video_clip_hardware_encoder_failure(self, mocker):
    clip = athenad.VideoClips.Clip("route", "fcamera.hevc", 0, 60, 1, 1, "clip.mp4", 123)
    clips = athenad.VideoClips()
    process = mocker.Mock(stdin=None, returncode=1)
    process.poll.return_value = 1
    mocker.patch("openpilot.system.athena.athenad.subprocess.Popen", return_value=process)
    mocker.patch.object(athenad, "PC", False)

    with self.assertRaisesRegex(RuntimeError, "clip encoder exited with code 1"):
      clips._encode(clip, ["segment"], "output.mp4", 0, 60)

  def test_video_clip_software_fallback(self, mocker):
    clip = athenad.VideoClips.Clip("route", "fcamera.hevc", 10, 30, 3, 2, "clip.mp4", 123)
    clips = athenad.VideoClips()
    stdin = mocker.Mock()
    process = mocker.Mock(stdin=stdin, returncode=0)
    process.poll.return_value = 0
    popen = mocker.patch("openpilot.system.athena.athenad.subprocess.Popen", return_value=process)
    mocker.patch.object(athenad, "PC", True)

    clips._encode(clip, ["segment'0", "segment1"], "output.mp4", 10, 20)

    command = popen.call_args.args[0]
    assert ["-r", "40"] == command[command.index("-r"):command.index("-r") + 2]
    assert ["-ss", "5.0"] == command[command.index("-ss"):command.index("-ss") + 2]
    assert ["-t", "10.0"] == command[command.index("-t"):command.index("-t") + 2]
    assert ["-b:v", "3M"] == command[command.index("-b:v"):command.index("-b:v") + 2]
    writes = [call.args[0] for call in stdin.write.call_args_list]
    assert "file 'file:segment'\\''0'\n" in writes[1]
    assert writes[-1].startswith("file 'file:segment1'")

  def test_video_clip_queue(self, mocker):
    def encode(self, clip, inputs, output_path, start_time, duration):
      with open(output_path, "w") as f:
        f.write(clip.filename)
    mocker.patch.object(athenad.VideoClips, "_encode", encode)
    clips = athenad.VideoClips()
    for filename in ("a.mp4", "b.mp4"):
      clips.createClip("0000000000000000|2021-03-29--13-32-47", 0, 60, {"camera": "fcamera.hevc", "filename": filename, "bitrate": 1, "speedup": 1})
    clips.deleteClip("b.mp4")
    assert [clip.filename for clip in clips._requests()] == ["a.mp4"]

    # requests survive the process that made them
    worker = athenad.fork(clips.worker)
    try:
      with Timeout(5, "clip not encoded"):
        while clips._requests():
          time.sleep(0.01)
    finally:
      worker.kill()
    assert sorted(os.listdir(clips.clip_path)) == [".queue", "a.mp4"]

  def test_video_clip_replaced_while_encoding(self, mocker):
    class Done(BaseException):
      pass
    clips = athenad.VideoClips()
    route = "0000000000000000|2021-03-29--13-32-47"
    def encode(self, clip, inputs, output_path, start_time, duration):
      if clip.source_end_time == 120:
        raise Done  # the worker moved on to the replacement
      clips.createClip(route, 0, 120, {"camera": "fcamera.hevc", "filename": "a.mp4", "bitrate": 1, "speedup": 1})
      with open(output_path, "w") as f:
        f.write("stale")
    mocker.patch.object(athenad.VideoClips, "_encode", encode)
    mocker.patch.object(athenad, "die_with_parent")
    mocker.patch.object(athenad.time, "sleep", side_effect=Done)  # or the queue went idle
    clips.createClip(route, 0, 60, {"camera": "fcamera.hevc", "filename": "a.mp4", "bitrate": 1, "speedup": 1})
    with self.assertRaises(Done):
      clips.worker()
    assert not os.path.exists(os.path.join(clips.clip_path, "a.mp4"))
    assert [clip.source_end_time for clip in clips._requests()] == [120]

  def test_upload_cb_rechecks_stale_metered(self, mocker):
    sm = mocker.MagicMock(recv_time={'deviceState': 0})
    sm['deviceState'].networkMetered = True  # lags a switch to wifi
    item = athenad.UploadItem(path="qlog", url="http://localhost", headers={}, created_at=0, id='0' * 40)
    mocker.patch.object(athenad, "network_metered", return_value=False)
    athenad.cb(sm, item, 0, 10, 5)
    mocker.patch.object(athenad, "network_metered", return_value=True)
    with self.assertRaises(athenad.AbortTransferException):
      athenad.cb(sm, item, 0, 10, 5)

  def test_strip_extension(self):
    # any requested log file with an invalid extension won't return as existing
    fn = self._create_file('qlog.bz2')
    if fn.endswith('.bz2'):
      assert athenad.strip_zst_extension(fn) == fn

    fn = self._create_file('qlog.zst')
    if fn.endswith('.zst'):
      assert athenad.strip_zst_extension(fn) == fn[:-4]

  @parameterized.expand([True, False], names=("compress",))
  def test_do_upload(self, host, compress):
    # random bytes to ensure rather large object post-compression
    fn = self._create_file('qlog', data=os.urandom(10000 * 1024))

    upload_fn = fn + ('.zst' if compress else '')
    item = athenad.UploadItem(path=upload_fn, url="http://localhost:1238", headers={}, created_at=int(time.time()*1000), id='')  # noqa: TID251
    with self.assertRaises(requests.exceptions.ConnectionError):
      athenad._do_upload(item)

    item = athenad.UploadItem(path=upload_fn, url=f"{host}/qlog.zst", headers={}, created_at=int(time.time()*1000), id='')  # noqa: TID251
    resp = athenad._do_upload(item)
    assert resp.status_code == 201

  def test_upload_file_to_url(self, host):
    fn = self._create_file('qlog.zst')

    resp = dispatcher["uploadFileToUrl"]("qlog.zst", f"{host}/qlog.zst", {})
    assert resp['enqueued'] == 1
    assert 'failed' not in resp
    assert {"path": fn, "url": f"{host}/qlog.zst", "headers": {}}.items() <= resp['items'][0].items()
    assert resp['items'][0].get('id') is not None
    assert athenad.upload_queue.qsize() == 1

  def test_upload_file_to_url_duplicate(self, host):
    self._create_file('qlog.zst')

    url1 = f"{host}/qlog.zst?sig=sig1"
    dispatcher["uploadFileToUrl"]("qlog.zst", url1, {})

    # Upload same file again, but with different signature
    url2 = f"{host}/qlog.zst?sig=sig2"
    resp = dispatcher["uploadFileToUrl"]("qlog.zst", url2, {})
    assert resp == {'enqueued': 0, 'items': []}

  def test_upload_file_to_url_does_not_exist(self, host):
    not_exists_resp = dispatcher["uploadFileToUrl"]("does_not_exist.zst", "http://localhost:1238", {})
    assert not_exists_resp == {'enqueued': 0, 'items': [], 'failed': ['does_not_exist.zst']}

  @with_upload_handler
  def test_upload_handler(self, host):
    fn = self._create_file('qlog.zst')
    item = athenad.UploadItem(path=fn, url=f"{host}/qlog.zst", headers={}, created_at=int(time.time()*1000), id='', allow_cellular=True)  # noqa: TID251

    athenad.upload_queue.put_nowait(item)
    self._wait_for_upload()
    time.sleep(0.1)

    # TODO: verify that upload actually succeeded
    # TODO: also check that metered network raises AbortTransferException
    assert athenad.upload_queue.qsize() == 0

  @parameterized.expand([(500,True), (412,False)], names=("status", "retry"))
  @with_upload_handler
  def test_upload_handler_retry(self, mocker, host, status, retry):
    mock_put = mocker.patch('openpilot.system.athena.athenad.UPLOAD_SESS.put')
    mock_put.return_value.__enter__.return_value.status_code = status
    fn = self._create_file('qlog.zst')
    item = athenad.UploadItem(path=fn, url=f"{host}/qlog.zst", headers={}, created_at=int(time.time()*1000), id='', allow_cellular=True)  # noqa: TID251

    athenad.upload_queue.put_nowait(item)
    self._wait_for_upload()
    time.sleep(0.1)

    assert athenad.upload_queue.qsize() == (1 if retry else 0)

    if retry:
      assert athenad.upload_queue.get().retry_count == 1

  @with_upload_handler
  def test_upload_handler_timeout(self):
    """When an upload times out or fails to connect it should be placed back in the queue"""
    fn = self._create_file('qlog.zst')
    item = athenad.UploadItem(path=fn, url="http://localhost:44444/qlog.zst", headers={}, created_at=int(time.time()*1000), id='', allow_cellular=True)  # noqa: TID251
    item_no_retry = replace(item, retry_count=MAX_RETRY_COUNT)

    athenad.upload_queue.put_nowait(item_no_retry)
    self._wait_for_upload()
    time.sleep(0.1)

    # Check that upload with retry count exceeded is not put back
    assert athenad.upload_queue.qsize() == 0

    athenad.upload_queue.put_nowait(item)
    self._wait_for_upload()
    time.sleep(0.1)

    # Check that upload item was put back in the queue with incremented retry count
    assert athenad.upload_queue.qsize() == 1
    assert athenad.upload_queue.get().retry_count == 1

  @with_upload_handler
  def test_cancel_upload(self):
    item = athenad.UploadItem(path="qlog.zst", url="http://localhost:44444/qlog.zst", headers={},
                              created_at=int(time.time()*1000), id='0' * 40, allow_cellular=True)  # noqa: TID251
    athenad.upload_queue.put_nowait(item)
    assert dispatcher["cancelUpload"](item.id) == {"success": 1}
    assert self.params.get("AthenadUploadQueue") == []

    self._wait_for_upload()
    time.sleep(0.1)

    assert athenad.upload_queue.qsize() == 0
    assert len(athenad.cancelled_uploads) == 0

  @with_upload_handler
  def test_cancel_expiry(self):
    t_future = datetime.now() - timedelta(days=40)
    ts = int(t_future.strftime("%s")) * 1000

    # Item that would time out if actually uploaded
    fn = self._create_file('qlog.zst')
    item = athenad.UploadItem(path=fn, url="http://localhost:44444/qlog.zst", headers={}, created_at=ts, id='', allow_cellular=True)

    athenad.upload_queue.put_nowait(item)
    athenad.UploadQueueCache.cache(athenad.upload_queue)
    self._wait_for_upload()
    time.sleep(0.1)

    assert athenad.upload_queue.qsize() == 0
    assert self.params.get("AthenadUploadQueue") == []  # not restored by the next session

  def test_list_upload_queue_empty(self):
    items = dispatcher["listUploadQueue"]()
    assert len(items) == 0

  @with_upload_handler
  def test_list_upload_queue_current(self, host: str):
    fn = self._create_file('qlog.zst')
    item = athenad.UploadItem(path=fn, url=f"{host}/qlog.zst", headers={}, created_at=int(time.time()*1000), id='', allow_cellular=True)  # noqa: TID251

    athenad.upload_queue.put_nowait(item)
    self._wait_for_upload()

    items = dispatcher["listUploadQueue"]()
    assert len(items) == 1
    assert items[0]['current']

  def test_list_upload_queue_priority(self):
    priorities = (25, 50, 99, 75, 0)

    for i in priorities:
      fn = f'qlog_{i}.zst'
      fp = self._create_file(fn)
      item = athenad.UploadItem(
        path=fp,
        url=f"http://localhost:44444/{fn}",
        headers={},
        created_at=int(time.time()*1000),  # noqa: TID251
        id='',
        allow_cellular=True,
        priority=i
      )
      athenad.upload_queue.put_nowait(item)

    for i in sorted(priorities):
      assert athenad.upload_queue.get_nowait().priority == i

  def test_list_upload_queue(self):
    item = athenad.UploadItem(path="qlog.zst", url="http://localhost:44444/qlog.zst", headers={},
                              created_at=int(time.time()*1000), id='id', allow_cellular=True)  # noqa: TID251
    athenad.upload_queue.put_nowait(item)

    items = dispatcher["listUploadQueue"]()
    assert len(items) == 1
    assert items[0] == asdict(item)
    assert not items[0]['current']

    assert item.id is not None
    athenad.cancelled_uploads.add(item.id)
    items = dispatcher["listUploadQueue"]()
    assert len(items) == 0

  def test_upload_queue_persistence(self):
    item1 = athenad.UploadItem(path="_", url="_", headers={}, created_at=int(time.time()), id='id1')  # noqa: TID251
    item2 = athenad.UploadItem(path="_", url="_", headers={}, created_at=int(time.time()), id='id2')  # noqa: TID251

    athenad.upload_queue.put_nowait(item1)
    athenad.upload_queue.put_nowait(item2)

    # Ensure canceled items are not persisted
    assert item2.id is not None
    athenad.cancelled_uploads.add(item2.id)

    # serialize item
    athenad.UploadQueueCache.cache(athenad.upload_queue)

    # deserialize item
    athenad.upload_queue.queue.clear()
    athenad.UploadQueueCache.initialize(athenad.upload_queue)

    assert athenad.upload_queue.qsize() == 1
    assert asdict(athenad.upload_queue.queue[-1]) == asdict(item1)

  def test_start_local_proxy(self, mock_create_connection, mocker):
    ws_recv = queue.Queue()
    ws_send = queue.Queue()
    mock_ws = MockWebsocket(ws_recv, ws_send)
    mock_create_connection.return_value = mock_ws

    echo_socket = EchoSocket(0)
    port = echo_socket.socket.getsockname()[1]
    mocker.patch('openpilot.system.athena.athenad.LOCAL_PORT_WHITELIST', {port})
    socket_thread = threading.Thread(target=echo_socket.run)
    socket_thread.start()

    athenad.startLocalProxy('ws://localhost:1234', port)

    ws_recv.put_nowait(b'ping')
    try:
      recv = ws_send.get(timeout=5)
      assert recv == (b'ping', ABNF.OPCODE_BINARY), recv
    finally:
      # signal websocket close to athenad.ws_proxy_recv
      ws_recv.put_nowait(WebSocketConnectionClosedException())
      socket_thread.join()

  def test_get_ssh_authorized_keys(self):
    keys = dispatcher["getSshAuthorizedKeys"]()
    assert keys == self.default_params["GithubSshKeys"]

  def test_get_github_username(self):
    keys = dispatcher["getGithubUsername"]()
    assert keys == self.default_params["GithubUsername"]

  def test_get_version(self):
    resp = dispatcher["getVersion"]()
    keys = ["version", "remote", "branch", "commit", "commit_date"]
    assert list(resp.keys()) == keys
    for k in keys:
      assert isinstance(resp[k], str), f"{k} is not a string"
      assert len(resp[k]) > 0, f"{k} has no value"

  def test_jsonrpc_handler(self, mocker):
    # private queues, so the shutdown wakeup below can't leak into other tests
    for q in ('recv_queue', 'send_queue', 'log_recv_queue'):
      mocker.patch.object(athenad, q, type(getattr(athenad, q))())
    end_event = threading.Event()
    thread = threading.Thread(target=athenad.jsonrpc_handler, args=(end_event,))
    thread.daemon = True
    thread.start()
    try:
      # with params
      athenad.recv_queue.put_nowait(json.dumps({"method": "cancelUpload", "params": ["0" * 40], "jsonrpc": "2.0", "id": 0}))
      _, _, resp = athenad.send_queue.get(timeout=3)
      assert json.loads(resp) == {'result': {'success': 0, 'error': 'not found'}, 'id': 0, 'jsonrpc': '2.0'}
      # without params
      athenad.recv_queue.put_nowait(json.dumps({"method": "getNetworkType", "jsonrpc": "2.0", "id": 0}))
      _, _, resp = athenad.send_queue.get(timeout=3)
      assert json.loads(resp) == {'result': 1, 'id': 0, 'jsonrpc': '2.0'}
      # log forwarding
      athenad.recv_queue.put_nowait(json.dumps({'result': {'success': 1}, 'id': 0, 'jsonrpc': '2.0'}))
      resp = athenad.log_recv_queue.get(timeout=3)
      assert json.loads(resp) == {'result': {'success': 1}, 'id': 0, 'jsonrpc': '2.0'}
    finally:
      end_event.set()
      # wake the handler from its blocking queue get
      athenad.recv_queue.put_nowait(json.dumps({'result': None, 'id': 0, 'jsonrpc': '2.0'}))
      thread.join()

  def test_get_logs_to_send_sorted(self):
    fl = []
    for i in range(10):
      file = f'swaglog.{i:010}'
      self._create_file(file, Paths.swaglog_root())
      fl.append(file)

    # ensure the list is all logs except most recent
    sl = athenad.get_logs_to_send_sorted()
    assert sl == fl[:-1]


class TestAthenadSleep(OpenpilotTestCase):
  def setup_method(self):
    athenad.Api = MockApi  # ty: ignore[invalid-assignment]  # test double
    self.params = Params()
    self.params.put("DongleId", "0000000000000000", block=True)
    self._reset()
    def modem_state():
      self.seen.append(self.params.get("ModemDoorbell"))
      return dict(self.modem)
    for name, fn in (("get_modem_state", modem_state), ("get_network_type", lambda: self.network_type),
                     ("get_network_metered", lambda _: self.metered)):
      patcher = mock.patch.object(athenad.HARDWARE, name, side_effect=fn)
      patcher.start()
      self.addCleanup(patcher.stop)

  def _reset(self):  # everything allows sleep
    self.params.put_bool("IsOffroad", True, block=True)
    self.params.remove("IsLiveStreaming")
    self.params.remove("ModemDoorbell")
    self.modem = {"doorbell": True, "doorbell_rings": 0}
    self.network_type, self.metered, self.seen = log.DeviceState.NetworkType.cell4G, True, []
    athenad.upload_queue = queue.PriorityQueue()
    athenad.cur_upload_items.clear()
    self.sleep_rings, self.retry_at = multiprocessing.Value('q', -1), multiprocessing.Value('d', 0.0)

  def test_can_sleep(self):
    item = athenad.UploadItem(path='', url='', headers={}, created_at=0, id='')
    blockers = {
      "onroad": lambda: self.params.put_bool("IsOffroad", False, block=True),
      "wifi": lambda: setattr(self, "network_type", log.DeviceState.NetworkType.wifi),
      "old AGNOS": lambda: self.modem.clear(),
      "ssh": lambda: threading.Thread(target=proxy_end.wait, name="ws_proxy", daemon=True).start(),
      "livestream": lambda: self.params.put_bool("IsLiveStreaming", True, block=True),
      "uploading": lambda: athenad.cur_upload_items.update({0: item}),
      "cellular upload queued": lambda: athenad.upload_queue.put(replace(item, allow_cellular=True)),
      "upload queued, unmetered": lambda: (athenad.upload_queue.put(item), setattr(self, "metered", False)),
    }
    athenad.upload_queue.put(item)  # can wait for wifi
    assert athenad.can_sleep()
    for name, block in blockers.items():
      with self.subTest(name):
        self._reset()
        proxy_end = threading.Event()
        block()
        assert not athenad.can_sleep()
        proxy_end.set()

  def test_hang_up_to_sleep(self, mocker):
    mocker.patch.object(athenad, "SLEEP_IDLE_S", 0)
    self.modem["doorbell_rings"] = 3
    server = socket.create_server(("127.0.0.1", 0))
    sock = socket.create_connection(server.getsockname())
    athena, _ = server.accept()
    athena.settimeout(5)
    try:
      end_event = threading.Event()
      athenad.ws_manage(mock.Mock(sock=sock), end_event, self.sleep_rings, self.retry_at)
      assert athena.recv(1) == b''  # hung up
      assert end_event.is_set() and self.sleep_rings.value == 3
      assert self.params.get("ModemDoorbell") == f"{athenad.ATHENA_HOST}/ws/v2/0000000000000000/doorbell fake-token"
    finally:
      for s in (server, sock, athena):
        s.close()

  def test_sleep_until_ring(self):
    self.params.remove("LastAthenaPingTime")
    thread = threading.Thread(target=athenad.sleep_until_woken, args=(0, threading.Event()))
    thread.start()
    with Timeout(5, "asleep is not offline"):
      while self.params.get("LastAthenaPingTime") is None:
        time.sleep(0.1)
    assert thread.is_alive()
    self.modem["doorbell_rings"] = 1
    thread.join(5)
    assert not thread.is_alive()

  def test_doorbell_fails(self, mocker):
    mocker.patch.object(athenad, "SLEEP_IDLE_S", 0)
    mocker.patch.object(athenad, "DOORBELL_WAIT_S", 1)
    self.modem["doorbell"] = False
    ws, end_event = mock.Mock(), threading.Event()
    thread = threading.Thread(target=athenad.ws_manage, args=(ws, end_event, self.sleep_rings, self.retry_at))
    thread.start()
    with Timeout(5, "doorbell never gave up"):
      while self.retry_at.value == 0:
        time.sleep(0.01)
    end_event.set()
    thread.join()
    assert any(self.seen) and self.params.get("ModemDoorbell") is None
    assert self.retry_at.value > time.monotonic() + 3500 and self.sleep_rings.value == -1
    ws.sock.shutdown.assert_not_called()
