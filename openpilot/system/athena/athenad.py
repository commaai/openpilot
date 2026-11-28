#!/usr/bin/env python3
from __future__ import annotations

import base64
import ctypes
import fcntl
import hashlib
import itertools
import json
import math
import multiprocessing
import os
import queue
import random
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from functools import partial, total_ordering
from queue import Queue
from typing import cast
from collections.abc import Callable, Iterable

import requests
from requests.adapters import HTTPAdapter, DEFAULT_POOLBLOCK
from websocket import (ABNF, WebSocket, WebSocketException, WebSocketTimeoutException,
                       create_connection)

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.api import Api, get_key_pair
from openpilot.common.basedir import BASEDIR
from openpilot.common.utils import CallbackReader, get_upload_stream
from openpilot.common.params import Params
from openpilot.common.realtime import set_core_affinity
from openpilot.common.hardware import HARDWARE, PC
from openpilot.system.loggerd.config import CAMERA_FPS, SEGMENT_LENGTH
from openpilot.system.loggerd.xattr_cache import getxattr, setxattr
from openpilot.tools.lib.helpers import RE
from openpilot.common.swaglog import cloudlog
from openpilot.common.version import get_build_metadata
from openpilot.common.hardware.hw import Paths
from openpilot.system.athena.rpc import (boolean, dict_of, dispatcher, dumps_call, either, handle, integer, is_call, is_response,
                                         list_of, loads, number, one_of, regex, struct)


ATHENA_HOST = os.getenv('ATHENA_HOST', 'wss://athena.comma.ai')
HANDLER_THREADS = int(os.getenv('HANDLER_THREADS', "4"))
LOCAL_PORT_WHITELIST = {22, }  # SSH

LOG_ATTR_NAME = 'user.upload'
LOG_ATTR_VALUE_MAX_UNIX_TIME = int.to_bytes(2147483647, 4, sys.byteorder)
RECONNECT_TIMEOUT_S = 70
# idle offroad on cellular, hang up and let the modem sleep; athena wakes us via a doorbell the modem holds (ModemDoorbell)
SLEEP_IDLE_S = 60
DOORBELL_WAIT_S = 30
DOORBELL_RETRY_S = 3600

RETRY_DELAY = 10  # seconds
MAX_RETRY_COUNT = 30  # Try for at most 5 minutes if upload fails immediately
MAX_AGE = 31 * 24 * 3600  # seconds
WS_FRAME_SIZE = 4096
DEVICE_STATE_UPDATE_INTERVAL = 1.0  # in seconds
DEFAULT_UPLOAD_PRIORITY = 99  # higher number = lower priority
CLIP_CHUNK_SIZE = 512 * 1024

SEND_PRIORITY_HIGH = 0
SEND_PRIORITY_LOW = 1

# https://bytesolutions.com/dscp-tos-cos-precedence-conversion-chart,
# https://en.wikipedia.org/wiki/Differentiated_services
UPLOAD_TOS = 0x20  # CS1, low priority background traffic
SSH_TOS = 0x90  # AF42, DSCP of 36/HDD_LINUX_AC_VI with the minimum delay flag

NetworkType = log.DeviceState.NetworkType
CELL_NETWORK_TYPES = (NetworkType.cell2G, NetworkType.cell3G, NetworkType.cell4G, NetworkType.cell5G)

UploadFileDict = dict[str, str | int | float | bool]
UploadItemDict = dict[str, str | bool | int | float | dict[str, str]]

UploadFilesToUrlResponse = dict[str, int | list[UploadItemDict] | list[str]]

# param validators for RPC inputs
DATA_PATH = r'(?!.*\.\.)[\w\-.][\w\-./]*'  # relative to log root
UPLOAD_URL = regex(r'https?://[\x21-\x7e]+')
UPLOAD_HEADERS = dict_of(regex(r'[\w\-]+'), regex(r'[\x20-\x7e]*'))
UPLOAD_ID = regex(r'[0-9a-f]{40}')
CLIP_FILENAME = regex(r'[\w\-][\w\-.]*')
UPLOAD_FILE = struct({"fn": regex(DATA_PATH), "url": UPLOAD_URL, "headers": UPLOAD_HEADERS},
                     {"allow_cellular": boolean, "priority": integer(0, DEFAULT_UPLOAD_PRIORITY)})


class UploadTOSAdapter(HTTPAdapter):
  def init_poolmanager(self, connections, maxsize, block=DEFAULT_POOLBLOCK, **pool_kwargs):
    pool_kwargs["socket_options"] = [(socket.IPPROTO_IP, socket.IP_TOS, UPLOAD_TOS)]
    super().init_poolmanager(connections, maxsize, block, **pool_kwargs)


UPLOAD_SESS = requests.Session()
UPLOAD_SESS.mount("http://", UploadTOSAdapter())
UPLOAD_SESS.mount("https://", UploadTOSAdapter())


@dataclass
class UploadFile:
  fn: str
  url: str
  headers: dict[str, str]
  allow_cellular: bool
  priority: int = DEFAULT_UPLOAD_PRIORITY

  @classmethod
  def from_dict(cls, d: dict) -> UploadFile:
    return cls(d.get("fn", ""), d.get("url", ""), d.get("headers", {}), d.get("allow_cellular", False), d.get("priority", DEFAULT_UPLOAD_PRIORITY))


@dataclass
@total_ordering
class UploadItem:
  path: str
  url: str
  headers: dict[str, str]
  created_at: int
  id: str | None
  retry_count: int = 0
  current: bool = False
  progress: float = 0
  allow_cellular: bool = False
  priority: int = DEFAULT_UPLOAD_PRIORITY

  @classmethod
  def from_dict(cls, d: dict) -> UploadItem:
    return cls(d["path"], d["url"], d["headers"], d["created_at"], d["id"], d["retry_count"], d["current"],
               d["progress"], d["allow_cellular"], d["priority"])

  def __lt__(self, other):
    if not isinstance(other, UploadItem):
      return NotImplemented
    return self.priority < other.priority

  def __eq__(self, other):
    if not isinstance(other, UploadItem):
      return NotImplemented
    return self.priority == other.priority


recv_queue: Queue[str] = queue.Queue()
send_queue: Queue[tuple[int, int, str]] = queue.PriorityQueue()
upload_queue: Queue[UploadItem] = queue.PriorityQueue()
log_recv_queue: Queue[str] = queue.Queue()
cancelled_uploads: set[str] = set()

cur_upload_items: dict[int, UploadItem | None] = {}
last_active = 0.0  # last RPC from athena, or last time we couldn't sleep

send_seq = itertools.count()
def send_queue_push(data: str, priority: int) -> None:
  assert priority is not None, "send queue priority must be specified"
  send_queue.put_nowait((priority, next(send_seq), data)) # tie-break with a monotonic counter


def strip_zst_extension(fn: str) -> str:
  if fn.endswith('.zst'):
    return fn[:-4]
  return fn


class AbortTransferException(Exception):
  pass


class UploadQueueCache:
  lock = threading.Lock()

  @staticmethod
  def initialize(upload_queue: Queue[UploadItem]) -> None:
    try:
      upload_queue_json = Params().get("AthenadUploadQueue")
      if upload_queue_json is not None:
        for item in upload_queue_json:
          upload_queue.put(UploadItem.from_dict(item))
    except Exception:
      cloudlog.exception("athena.UploadQueueCache.initialize.exception")

  @staticmethod
  def cache(upload_queue: Queue[UploadItem]) -> None:
    try:
      with UploadQueueCache.lock:  # so an older snapshot can't overwrite a newer one
        # in-flight uploads too, the session can be killed at any time
        items = [{**item, "current": False, "progress": 0} for item in listUploadQueue()]
        Params().put("AthenadUploadQueue", items, block=True)
    except Exception:
      cloudlog.exception("athena.UploadQueueCache.cache.exception")


def get_route_source() -> str | None:
  # local address of the default route. connecting a UDP socket does the route lookup without sending anything
  try:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
      sock.connect(("8.8.8.8", 443))
      return sock.getsockname()[0]
  except OSError:
    return None


def can_sleep() -> bool:
  params = Params()
  network_type = HARDWARE.get_network_type()
  # old AGNOS has no doorbell, and never sleeps
  if not (params.get_bool("IsOffroad") and network_type in CELL_NETWORK_TYPES and "doorbell" in HARDWARE.get_modem_state()):
    return False
  metered = HARDWARE.get_network_metered(network_type)
  return not (any(t.name == "ws_proxy" for t in threading.enumerate()) or params.get_bool("IsLiveStreaming") or
              any(list(cur_upload_items.values())) or any(i.allow_cellular or not metered for i in list(upload_queue.queue)))


def sleep_until_woken(rings: int, exit_event: threading.Event) -> None:
  params = Params()
  route_source = get_route_source()
  for i in itertools.count():  # the ring often, the rest every 5 s
    if i % 150 == 0:  # asleep is not offline
      params.put("LastAthenaPingTime", int(time.monotonic() * 1e9))
    if exit_event.wait(0.2):
      break
    state = HARDWARE.get_modem_state()
    if (state.get("doorbell_rings") != rings or state.get("doorbell") is not True or
        (i % 25 == 0 and (not can_sleep() or get_route_source() != route_source))):
      break
  cloudlog.event("athenad.wake")


def die_with_parent() -> None:
  if sys.platform == "linux":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def fork(target: Callable, *args) -> multiprocessing.process.BaseProcess:
  process = multiprocessing.get_context("fork").Process(target=target, args=args, daemon=True)
  process.start()
  return process


def run_session(ws_uri: str, dongle_id: str, retries: int, sleep_rings, doorbell_retry_at) -> None:
  # each connection gets a fresh process. killing it, like on a network change, drops all of its sockets and threads at once
  die_with_parent()
  start = time.monotonic()
  cloudlog.event("athenad.main.connecting_ws", ws_uri=ws_uri, retries=retries)
  try:
    ws = create_connection(ws_uri, cookie="jwt=" + Api(dongle_id).get_token(), enable_multithread=True, timeout=30.0)
  except (ConnectionError, TimeoutError, WebSocketException):
    sys.exit(1)
  except Exception:
    cloudlog.exception("athenad.main.exception")
    sys.exit(1)
  cloudlog.event("athenad.main.connected_ws", ws_uri=ws_uri, retries=retries, duration=time.monotonic() - start)
  UploadQueueCache.initialize(upload_queue)

  end_event = threading.Event()
  threads = [
    threading.Thread(target=ws_manage, args=(ws, end_event, sleep_rings, doorbell_retry_at), name='ws_manage'),
    threading.Thread(target=ws_recv, args=(ws, end_event), name='ws_recv'),
    threading.Thread(target=ws_send, args=(ws, end_event), name='ws_send'),
    threading.Thread(target=upload_handler, args=(end_event,), name='upload_handler'),
    threading.Thread(target=upload_handler, args=(end_event,), name='upload_handler2'),
    threading.Thread(target=upload_handler, args=(end_event,), name='upload_handler3'),
    threading.Thread(target=upload_handler, args=(end_event,), name='upload_handler4'),
    threading.Thread(target=log_handler, args=(end_event,), name='log_handler'),
  ] + [
    threading.Thread(target=jsonrpc_handler, args=(end_event,), name=f'worker_{x}')
    for x in range(HANDLER_THREADS)
  ]

  for thread in threads:
    thread.daemon = True
    thread.start()
  end_event.wait()  # any thread ending the session ends the process


def jsonrpc_handler(end_event: threading.Event) -> None:
  global last_active
  while not end_event.is_set():
    try:
      data = recv_queue.get(timeout=1)
      msg = loads(data)
      if is_call(msg):
        cloudlog.event("athena.jsonrpc_handler.call_method", data=data)
        last_active = time.monotonic()
        send_queue_push(handle(msg, dispatcher), SEND_PRIORITY_HIGH)
        last_active = time.monotonic()
      elif is_response(msg):
        log_recv_queue.put_nowait(data)
      else:
        raise Exception("not a valid request or response")
    except queue.Empty:
      pass
    except Exception as e:
      cloudlog.exception("athena jsonrpc handler failed")
      send_queue_push(json.dumps({"error": str(e)}), SEND_PRIORITY_HIGH)


def finish_upload(tid: int) -> None:
  cur_upload_items[tid] = None
  UploadQueueCache.cache(upload_queue)


def retry_upload(tid: int, end_event: threading.Event, increase_count: bool = True) -> None:
  item = cur_upload_items[tid]
  retry = item is not None and item.retry_count < MAX_RETRY_COUNT
  with UploadQueueCache.lock:  # move it back atomically
    if retry:
      upload_queue.put_nowait(replace(item, retry_count=item.retry_count + increase_count, progress=0, current=False))
    cur_upload_items[tid] = None
  UploadQueueCache.cache(upload_queue)
  if retry:
    end_event.wait(RETRY_DELAY)


def network_metered() -> bool:
  # not deviceState, it lags a network change by up to 10 s. unknown might be a modem that hasn't reported in yet
  network_type = HARDWARE.get_network_type()
  return network_type == NetworkType.none or HARDWARE.get_network_metered(network_type)


def cb(sm, item, tid, sz: int, cur: int) -> None:
  # Abort transfer if connection changed to metered after starting upload
  if not item.allow_cellular:
    if (time.monotonic() - sm.recv_time['deviceState']) > DEVICE_STATE_UPDATE_INTERVAL:
      sm.update(0)
      if sm['deviceState'].networkMetered and network_metered():
        raise AbortTransferException

  cur_upload_items[tid] = replace(item, progress=cur / sz if sz else 1)


def upload_handler(end_event: threading.Event) -> None:
  sm = messaging.SubMaster(['deviceState'])
  tid = threading.get_ident()

  while not end_event.is_set():
    cur_upload_items[tid] = None

    try:
      with upload_queue.not_empty:  # wait for work without taking it
        upload_queue.not_empty.wait_for(lambda: upload_queue.queue, timeout=1)
      with UploadQueueCache.lock:  # so a cache snapshot sees the item either queued or in flight
        cur_upload_items[tid] = item = replace(upload_queue.get_nowait(), current=True)

      if item.id in cancelled_uploads:
        with UploadQueueCache.lock:  # so a cache snapshot never saves it
          cur_upload_items[tid] = None
          cancelled_uploads.remove(item.id)
        continue

      # Remove item if too old
      age = datetime.now() - datetime.fromtimestamp(item.created_at / 1000)
      if age.total_seconds() > MAX_AGE:
        cloudlog.event("athena.upload_handler.expired", item=item, error=True)
        finish_upload(tid)
        continue

      # Check if uploading over metered connection is allowed
      sm.update(0)
      metered = network_metered()
      network_type = sm['deviceState'].networkType.raw
      if metered and (not item.allow_cellular):
        retry_upload(tid, end_event, False)
        continue

      try:
        fn = item.path
        try:
          sz = os.path.getsize(fn)
        except OSError:
          sz = -1

        cloudlog.event("athena.upload_handler.upload_start", fn=fn, sz=sz, network_type=network_type, metered=metered, retry_count=item.retry_count)

        with _do_upload(item, partial(cb, sm, item, tid)) as response:
          if response.status_code not in (200, 201, 401, 403, 412):
            cloudlog.event("athena.upload_handler.retry", status_code=response.status_code, fn=fn, sz=sz, network_type=network_type, metered=metered)
            retry_upload(tid, end_event)
          else:
            cloudlog.event("athena.upload_handler.success", fn=fn, sz=sz, network_type=network_type, metered=metered)
            finish_upload(tid)
      except (requests.exceptions.Timeout, requests.exceptions.ConnectionError, requests.exceptions.SSLError):
        cloudlog.event("athena.upload_handler.timeout", fn=fn, sz=sz, network_type=network_type, metered=metered)
        retry_upload(tid, end_event)
      except AbortTransferException:
        cloudlog.event("athena.upload_handler.abort", fn=fn, sz=sz, network_type=network_type, metered=metered)
        retry_upload(tid, end_event, False)

    except queue.Empty:
      pass
    except Exception:
      cloudlog.exception("athena.upload_handler.exception")
      finish_upload(tid)


def _do_upload(upload_item: UploadItem, callback: Callable | None = None) -> requests.Response:
  path = upload_item.path
  compress = False

  # If file does not exist, but does exist without the .zst extension we will compress on the fly
  if not os.path.exists(path) and os.path.exists(strip_zst_extension(path)):
    path = strip_zst_extension(path)
    compress = True

  stream = None
  try:
    stream, content_length = get_upload_stream(path, compress)
    response = UPLOAD_SESS.put(upload_item.url,
                               data=CallbackReader(stream, callback, content_length) if callback else stream,
                               headers={**upload_item.headers, 'Content-Length': str(content_length)},
                               timeout=30)
    return response
  finally:
    if stream:
      stream.close()


# security: user should be able to request any message from their car
@dispatcher.add_method(service=one_of(*SERVICE_LIST), timeout=integer(0, 10_000))
def getMessage(service: str, timeout: int = 1000) -> dict:
  socket = messaging.sub_sock(service, timeout=timeout)
  try:
    ret = messaging.recv_one(socket)

    if ret is None:
      raise TimeoutError

    # this is because capnp._DynamicStructReader doesn't have typing information
    return cast(dict, ret.to_dict())
  finally:
    del socket


@dispatcher.add_method
def getVersion() -> dict[str, str]:
  build_metadata = get_build_metadata()
  return {
    "version": build_metadata.openpilot.version,
    "remote": build_metadata.openpilot.git_normalized_origin,
    "branch": build_metadata.channel,
    "commit": build_metadata.openpilot.git_commit,
    "commit_date": build_metadata.openpilot.git_commit_date.strip("'").split()[0],
  }


def scan_dir(path: str, prefix: str) -> list[str]:
  files = []
  # only walk directories that match the prefix
  # (glob and friends traverse entire dir tree)
  with os.scandir(path) as i:
    for e in i:
      rel_path = os.path.relpath(e.path, Paths.log_root())
      if e.is_dir(follow_symlinks=False):
        # add trailing slash
        rel_path = os.path.join(rel_path, '')
        # if prefix is a partial dir name, current dir will start with prefix
        # if prefix is a partial file name, prefix with start with dir name
        if rel_path.startswith(prefix) or prefix.startswith(rel_path):
          files.extend(scan_dir(e.path, prefix))
      else:
        if rel_path.startswith(prefix):
          files.append(rel_path)
  return files

@dispatcher.add_method(prefix=either(one_of(''), regex(DATA_PATH)))
def listDataDirectory(prefix='') -> list[str]:
  return scan_dir(Paths.log_root(), prefix)


class VideoClips:
  """Clip requests are files in clips/.queue, so they outlive the session process. A worker process encodes them oldest first."""
  @dataclass
  class Clip:
    route: str
    camera: str
    source_start_time: float
    source_end_time: float
    bitrate: int
    speedup: int
    filename: str
    requested_at: float

  def __init__(self):
    self.clip_path = os.path.join(Paths.log_root(), "clips")
    self.queue_path = os.path.join(self.clip_path, ".queue")

  @contextmanager
  def _locked(self):
    # requests are created and deleted by the session process, finished by the worker process
    os.makedirs(self.queue_path, exist_ok=True)
    fd = os.open(self.queue_path, os.O_RDONLY)  # the directory itself, no request name can collide with it
    try:
      fcntl.flock(fd, fcntl.LOCK_EX)
      yield
    finally:
      os.close(fd)

  def _request_path(self, filename: str) -> str:
    return os.path.join(self.queue_path, filename)

  def _requests(self) -> list[Clip]:
    with suppress(FileNotFoundError):
      clips = [clip for name in os.listdir(self.queue_path) if not name.startswith(".") and (clip := self._request(name))]
      return sorted(clips, key=lambda clip: clip.requested_at)
    return []

  def _request(self, filename: str) -> Clip | None:
    with suppress(OSError, TypeError, ValueError), open(self._request_path(filename)) as f:
      return self.Clip(**json.load(f))
    return None

  def _encode(self, clip: Clip, inputs: Iterable[str], output_path: str, start_time: float, duration: float) -> None:
    inputs = list(inputs)
    metadata = json.dumps(asdict(clip), separators=(',', ':'))
    if PC:
      command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-r", str(CAMERA_FPS * clip.speedup), "-f", "concat", "-safe", "0", "-protocol_whitelist", "file,pipe", "-c:v", "hevc",
        "-i", "pipe:0", "-ss", str(start_time / clip.speedup), "-t", str(duration / clip.speedup),
        "-map", "0:v:0", "-an", "-r", str(CAMERA_FPS), "-c:v", "libx264", "-preset", "veryfast",
        "-b:v", f"{clip.bitrate}M", "-pix_fmt", "yuv420p", "-movflags", "+faststart+use_metadata_tags",
        "-metadata", f"ai.comma.clip.settings={metadata}", output_path,
      ]
    else:
      command = [os.path.join(BASEDIR, "openpilot/system/loggerd/encoderd"), "--clip", output_path,
                 str(start_time), str(duration), "--bitrate", str(clip.bitrate * 1_000_000),
                 "--speedup", str(clip.speedup), "--metadata", metadata, "--", *inputs]

    process = subprocess.Popen(command, stdin=subprocess.PIPE if PC else subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True, preexec_fn=die_with_parent)
    try:
      if PC:
        if process.stdin is None:
          raise RuntimeError("ffmpeg stdin is unavailable")
        process.stdin.write("ffconcat version 1.0\n")
        for path in inputs:
          escaped_path = path.replace("'", "'\\''")
          process.stdin.write(f"file 'file:{escaped_path}'\noption framerate {CAMERA_FPS}\nduration {SEGMENT_LENGTH}\n")
        process.stdin.close()
      while process.poll() is None:
        if self._request(clip.filename) != clip:  # deleted or replaced
          process.kill()  # encoderd ignores SIGTERM
        time.sleep(0.5)
      if process.returncode != 0:
        raise RuntimeError(f"clip encoder exited with code {process.returncode}")
    finally:
      with suppress(OSError):
        if process.stdin is not None:
          process.stdin.close()
      if process.poll() is None:
        process.kill()
        process.wait()

  def worker(self) -> None:
    die_with_parent()
    with suppress(FileNotFoundError), os.scandir(self.clip_path) as entries:
      for entry in entries:
        if entry.name.startswith(".") and entry.is_file():
          os.unlink(entry.path)  # left over from a killed encode, including encoderd's lock that blocks the deleter
    while True:
      if not (queued := self._requests()):
        time.sleep(1)
        continue
      clip = queued[0]
      temporary_path = os.path.join(self.clip_path, f".{clip.filename}")
      output_path = os.path.join(self.clip_path, clip.filename)
      try:
        first_segment = math.floor(clip.source_start_time / SEGMENT_LENGTH)
        inputs = (
          os.path.join(Paths.log_root(), f"{clip.route}--{segment}", clip.camera)
          for segment in range(first_segment, math.ceil(clip.source_end_time / SEGMENT_LENGTH))
        )
        self._encode(clip, inputs, temporary_path, clip.source_start_time - first_segment * SEGMENT_LENGTH,
                     clip.source_end_time - clip.source_start_time)
        with self._locked():
          if self._request(clip.filename) == clip:
            os.replace(temporary_path, output_path)
            os.unlink(self._request_path(clip.filename))
      except Exception:
        with self._locked():
          if self._request(clip.filename) == clip:
            os.unlink(self._request_path(clip.filename))
            cloudlog.exception("athena.video_clip.failed")
      finally:
        for path in (temporary_path, f"{temporary_path}.lock"):  # encoderd leaves its lock when killed
          with suppress(OSError):
            os.unlink(path)

  def _on_disk(self) -> dict[str, dict]:
    clips = {}
    try:
      entries = os.scandir(self.clip_path)
    except FileNotFoundError:
      return clips
    with entries:
      for entry in entries:
        if entry.name.startswith(".") or not entry.is_file():
          continue
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags=ai.comma.clip.settings",
                                "-of", "json", entry.path], capture_output=True, text=True)
        if probe.returncode != 0:
          continue
        try:
          metadata = json.loads(json.loads(probe.stdout)["format"]["tags"]["ai.comma.clip.settings"])
          size = entry.stat().st_size
        except (FileNotFoundError, KeyError, TypeError, json.JSONDecodeError):
          continue
        if not isinstance(metadata, dict) or not isinstance(metadata.get("requested_at"), (int, float)):
          continue
        clips[entry.name] = {**metadata, "filename": entry.name, "status": "ready",
                             "fn": os.path.relpath(entry.path, Paths.log_root()), "size": size}
    return clips

  def _available_ranges(self, route: str) -> dict:
    cameras: dict[str, list[int]] = {}
    try:
      with os.scandir(Paths.log_root()) as entries:
        for entry in entries:
          entry_route, _, segment = entry.name.rpartition("--")
          if entry_route != route or not segment.isdigit() or not entry.is_dir():
            continue
          with os.scandir(entry.path) as files:
            for camera in files:
              if camera.is_file() and camera.name.endswith("camera.hevc"):
                cameras.setdefault(camera.name, []).append(int(segment))
    except OSError:
      return {}

    available = {}
    for camera, camera_segments in cameras.items():
      ranges: list[list[int]] = []
      for segment in sorted(camera_segments):
        if ranges and ranges[-1][1] == segment * SEGMENT_LENGTH:
          ranges[-1][1] += SEGMENT_LENGTH
        else:
          ranges.append([segment * SEGMENT_LENGTH, (segment + 1) * SEGMENT_LENGTH])
      available[camera] = {"available_ranges": ranges}
    return available

  def createClip(self, route: str, source_start_time: float, source_end_time: float, clip: dict):
    if not PC and not Params().get_bool("IsOffroad"):
      raise RuntimeError("video clips can only be created while offroad")
    route_match = re.fullmatch(RE.ROUTE_NAME, route)
    assert route_match is not None, "invalid route"
    route_name = route_match.group("log_id")
    camera = clip["camera"]
    filename = clip["filename"]
    assert camera == os.path.basename(camera) and camera.endswith("camera.hevc"), "invalid camera filename"
    assert filename == os.path.basename(filename), "invalid filename"
    request = self.Clip(route_name, camera, source_start_time, source_end_time, clip["bitrate"], clip["speedup"],
                        filename, datetime.now().timestamp())
    temporary_path = self._request_path(f".{filename}")
    with self._locked():
      with open(temporary_path, "w") as f:
        json.dump(asdict(request), f)
      os.replace(temporary_path, self._request_path(filename))

  def getClipState(self, route: str | None = None) -> dict:
    route_match = re.search(RE.ROUTE_NAME, route or "")
    requests = self._requests()  # before the disk, so a clip finishing in between isn't missed
    clips = self._on_disk()
    for request in requests:
      encoding = os.path.exists(os.path.join(self.clip_path, f".{request.filename}"))
      clips[request.filename] = {**asdict(request), "status": "encoding" if encoding else "queued"}
    state = {"clips": sorted(clips.values(), key=lambda clip: clip["requested_at"], reverse=True)}
    if route_match is not None:
      route_name = route_match.group("log_id")
      state.update({"route": route_name, "cameras": self._available_ranges(route_name)})
    return state

  def deleteClip(self, filename: str) -> None:
    assert filename == os.path.basename(filename), "invalid filename"
    with self._locked():
      for path in (self._request_path(filename), os.path.join(self.clip_path, filename)):
        with suppress(FileNotFoundError):
          os.unlink(path)  # the worker stops encoding it

  def getClipChunk(self, filename: str, offset: int) -> dict:
    assert filename == os.path.basename(filename) and not filename.startswith("."), "invalid filename"
    assert isinstance(offset, int) and offset >= 0, "invalid offset"
    path = os.path.join(self.clip_path, filename)
    size = os.path.getsize(path)
    assert offset <= size, "offset past end of file"
    with open(path, "rb") as f:
      f.seek(offset)
      data = f.read(CLIP_CHUNK_SIZE)
    return {"data": base64.b64encode(data).decode(), "offset": offset, "size": size}


video_clips = VideoClips()
dispatcher.add_method(video_clips.createClip, route=regex(RE.ROUTE_NAME),
                      source_start_time=number(0, 24*3600), source_end_time=number(0, 24*3600),
                      clip=struct({"camera": regex(r'[a-z]*camera\.hevc'), "filename": CLIP_FILENAME, "bitrate": number(1, 20),
                                   "speedup": integer(1, 10)}))
dispatcher.add_method(video_clips.getClipState, route=regex(RE.ROUTE_NAME))
dispatcher.add_method(video_clips.deleteClip, filename=CLIP_FILENAME)
dispatcher.add_method(video_clips.getClipChunk, filename=CLIP_FILENAME, offset=integer(0, 2**32))


@dispatcher.add_method(fn=regex(DATA_PATH), url=UPLOAD_URL, headers=UPLOAD_HEADERS)
def uploadFileToUrl(fn: str, url: str, headers: dict[str, str]) -> UploadFilesToUrlResponse:
  # this is because mypy doesn't understand that the decorator doesn't change the return type
  response: UploadFilesToUrlResponse = uploadFilesToUrls([{
    "fn": fn,
    "url": url,
    "headers": headers,
  }])
  return response


@dispatcher.add_method(files_data=list_of(UPLOAD_FILE))
def uploadFilesToUrls(files_data: list[UploadFileDict]) -> UploadFilesToUrlResponse:
  files = map(UploadFile.from_dict, files_data)

  items: list[UploadItemDict] = []
  failed: list[str] = []
  for file in files:
    path = os.path.join(Paths.log_root(), file.fn)
    if not os.path.exists(path) and not os.path.exists(strip_zst_extension(path)):
      failed.append(file.fn)
      continue

    # Skip item if already in queue
    url = file.url.split('?')[0]
    if any(url == item['url'].split('?')[0] for item in listUploadQueue()):
      continue

    item = UploadItem(
      path=path,
      url=file.url,
      headers=file.headers,
      created_at=int(time.time() * 1000),  # noqa: TID251
      id=None,
      allow_cellular=file.allow_cellular,
      priority=file.priority,
    )
    upload_id = hashlib.sha1(str(item).encode()).hexdigest()
    item = replace(item, id=upload_id)
    upload_queue.put_nowait(item)
    items.append(asdict(item))

  UploadQueueCache.cache(upload_queue)

  resp: UploadFilesToUrlResponse = {"enqueued": len(items), "items": items}
  if failed:
    cloudlog.event("athena.uploadFilesToUrls.failed", failed=failed, error=True)
    resp["failed"] = failed

  return resp


@dispatcher.add_method
def listUploadQueue() -> list[UploadItemDict]:
  items = list(upload_queue.queue) + list(cur_upload_items.values())
  return [asdict(i) for i in items if (i is not None) and (i.id not in cancelled_uploads)]


@dispatcher.add_method(upload_id=either(UPLOAD_ID, list_of(UPLOAD_ID)))
def cancelUpload(upload_id: str | list[str]) -> dict[str, int | str]:
  if not isinstance(upload_id, list):
    upload_id = [upload_id]

  uploading_ids = {item.id for item in list(upload_queue.queue)}
  cancelled_ids = uploading_ids.intersection(upload_id)
  if len(cancelled_ids) == 0:
    return {"success": 0, "error": "not found"}

  cancelled_uploads.update(cancelled_ids)
  UploadQueueCache.cache(upload_queue)
  return {"success": 1}

@dispatcher.add_method(latitude=number(-90, 90), longitude=number(-180, 180))
def setNavDestination(latitude: float, longitude: float) -> dict[str, int | str]:
  Params().put("NavDestination", {"latitude": latitude, "longitude": longitude}, block=True)
  return {"success": 1}


@dispatcher.add_method
def clearNavDestination() -> dict[str, int]:
  Params().remove("NavDestination")
  return {"success": 1}


@dispatcher.add_method(route=regex(RE.ROUTE_NAME))
def setRouteViewed(route: str) -> dict[str, int | str]:
  # maintain a list of the last 10 routes viewed in connect
  params = Params()

  r = params.get("AthenadRecentlyViewedRoutes")
  routes = [] if r is None else r.split(",")
  routes.append(route)

  # remove duplicates
  routes = list(dict.fromkeys(routes))

  params.put("AthenadRecentlyViewedRoutes", ",".join(routes[-10:]), block=True)
  return {"success": 1}


@dispatcher.add_method(remote_ws_uri=regex(r'wss://ssh\.comma\.ai(:(443|8443))?/[0-9a-f]{16}'), local_port=one_of(8022, *LOCAL_PORT_WHITELIST))
def startLocalProxy(remote_ws_uri: str, local_port: int) -> dict[str, int]:
  try:
    # migration, can be removed once 0.9.8 is out for a while
    if local_port == 8022:
      local_port = 22

    cloudlog.debug("athena.startLocalProxy.starting")

    dongle_id = Params().get("DongleId")
    identity_token = Api(dongle_id).get_token()
    ws = create_connection(remote_ws_uri,
                           cookie="jwt=" + identity_token,
                           redirect_limit=0,
                           enable_multithread=True)

    # Set TOS to keep connection responsive while under load.
    ws.sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, SSH_TOS)

    ssock, csock = socket.socketpair()
    local_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    local_sock.connect(('127.0.0.1', local_port))
    local_sock.setblocking(False)

    proxy_end_event = threading.Event()
    threads = [
      threading.Thread(target=ws_proxy_recv, args=(ws, local_sock, ssock, proxy_end_event), name="ws_proxy"),
      threading.Thread(target=ws_proxy_send, args=(ws, local_sock, csock, proxy_end_event), name="ws_proxy"),
    ]
    for thread in threads:
      thread.start()

    cloudlog.debug("athena.startLocalProxy.started")
    return {"success": 1}
  except Exception as e:
    cloudlog.exception("athenad.startLocalProxy.exception")
    raise e


@dispatcher.add_method
def getPublicKey() -> str | None:
  _, _, public_key = get_key_pair()
  return public_key


@dispatcher.add_method
def getSshAuthorizedKeys() -> str:
  return cast(str, Params().get("GithubSshKeys") or "")


@dispatcher.add_method
def getGithubUsername() -> str:
  return cast(str, Params().get("GithubUsername") or "")


@dispatcher.add_method
def getNotCar() -> bool:
  cp_bytes = Params().get("CarParamsPersistent")
  if cp_bytes is not None:
    with car.CarParams.from_bytes(cp_bytes) as CP:
      return CP.notCar
  return False


@dispatcher.add_method
def getSimInfo():
  return HARDWARE.get_sim_info()


@dispatcher.add_method
def getNetworkType():
  return HARDWARE.get_network_type()


@dispatcher.add_method
def getNetworkMetered() -> bool:
  network_type = HARDWARE.get_network_type()
  return HARDWARE.get_network_metered(network_type)


@dispatcher.add_method(sdp=regex(r'[\x20-\x7e\r\n]*'), enabled=boolean)
def startStream(sdp: str, enabled: bool) -> dict:
  from openpilot.system.webrtc.helpers import StreamRequestBody, post_stream_request, wait_for_webrtcd
  params = Params()
  bridge_services_in = []

  # stale car params case taken care of by webrtcd being shut off on ignition
  cp_bytes = params.get("CarParamsPersistent")
  if cp_bytes is not None:
    with car.CarParams.from_bytes(cp_bytes) as CP:
      if CP.notCar:
        bridge_services_in.append("testJoystick")

  if params.get_bool("IsOffroad"):
    # manager owns camerad/stream_encoderd/webrtcd; flip the param and let it bring them up.
    # webrtcd clears IsLiveStreaming when the session ends
    params.put_bool("IsLiveStreaming", True)
    # wait for webrtcd end points to wake up
    try:
      wait_for_webrtcd()
    except TimeoutError:
      cloudlog.event("athena.startStream.webrtcd_offroad_start_timeout", error=True)
      raise

  return post_stream_request(StreamRequestBody(sdp, ["wideRoad"], enabled, bridge_services_in, ["carState", "deviceState"]))


def get_logs_to_send_sorted() -> list[str]:
  # TODO: scan once then use inotify to detect file creation/deletion
  curr_time = int(time.time())  # noqa: TID251
  logs = []
  for log_entry in os.listdir(Paths.swaglog_root()):
    log_path = os.path.join(Paths.swaglog_root(), log_entry)
    time_sent = 0
    try:
      value = getxattr(log_path, LOG_ATTR_NAME)
      if value is not None:
        time_sent = int.from_bytes(value, sys.byteorder)
    except (ValueError, TypeError):
      pass
    # assume send failed and we lost the response if sent more than one hour ago
    if not time_sent or curr_time - time_sent > 3600:
      logs.append(log_entry)
  # excluding most recent (active) log file
  return sorted(logs)[:-1]


def log_handler(end_event: threading.Event) -> None:
  if PC:
    return

  log_files = []
  last_scan = 0.
  while not end_event.is_set():
    try:
      curr_scan = time.monotonic()
      if curr_scan - last_scan > 10:
        log_files = get_logs_to_send_sorted()
        last_scan = curr_scan

      # send one log
      curr_log = None
      if len(log_files) > 0:
        log_entry = log_files.pop() # newest log file
        cloudlog.debug(f"athena.log_handler.forward_request {log_entry}")
        try:
          curr_time = int(time.time())  # noqa: TID251
          log_path = os.path.join(Paths.swaglog_root(), log_entry)
          setxattr(log_path, LOG_ATTR_NAME, int.to_bytes(curr_time, 4, sys.byteorder))
          with open(log_path) as f:
            send_queue_push(dumps_call("forwardLogs", {"logs": f.read()}, request_id=log_entry), SEND_PRIORITY_LOW)
            curr_log = log_entry
        except OSError:
          pass  # file could be deleted by log rotation

      # wait for response up to ~100 seconds
      # always read queue at least once to process any old responses that arrive
      for _ in range(100):
        if end_event.is_set():
          break
        try:
          log_resp = json.loads(log_recv_queue.get(timeout=1))
          log_entry = log_resp.get("id")
          log_success = "result" in log_resp and log_resp["result"].get("success")
          cloudlog.debug(f"athena.log_handler.forward_response {log_entry} {log_success}")
          if log_entry and log_success:
            log_path = os.path.join(Paths.swaglog_root(), log_entry)
            try:
              setxattr(log_path, LOG_ATTR_NAME, LOG_ATTR_VALUE_MAX_UNIX_TIME)
            except OSError:
              pass  # file could be deleted by log rotation
          if curr_log == log_entry:
            break
        except queue.Empty:
          if curr_log is None:
            break

    except Exception:
      cloudlog.exception("athena.log_handler.exception")


def ws_proxy_recv(ws: WebSocket, local_sock: socket.socket, ssock: socket.socket, end_event: threading.Event) -> None:
  while not end_event.is_set():
    try:
      sock = ws.sock
      if sock is None:
        return
      r = select.select((sock,), (), (), 30)
      if r[0]:
        data = ws.recv()
        if isinstance(data, str):
          data = data.encode("utf-8")
        local_sock.sendall(data)
    except WebSocketTimeoutException:
      pass
    except Exception:
      cloudlog.exception("athenad.ws_proxy_recv.exception")
      break

  cloudlog.debug("athena.ws_proxy_recv closing sockets")
  ssock.close()
  local_sock.close()
  ws.close()
  cloudlog.debug("athena.ws_proxy_recv done closing sockets")

  end_event.set()


def ws_proxy_send(ws: WebSocket, local_sock: socket.socket, signal_sock: socket.socket, end_event: threading.Event) -> None:
  while not end_event.is_set():
    try:
      r, _, _ = select.select((local_sock, signal_sock), (), ())
      if r:
        if r[0].fileno() == signal_sock.fileno():
          # got end signal from ws_proxy_recv
          end_event.set()
          break
        data = local_sock.recv(4096)
        if not data:
          # local_sock is dead
          end_event.set()
          break

        ws.send(data, ABNF.OPCODE_BINARY)
    except Exception:
      cloudlog.exception("athenad.ws_proxy_send.exception")
      end_event.set()

  cloudlog.debug("athena.ws_proxy_send closing sockets")
  signal_sock.close()
  cloudlog.debug("athena.ws_proxy_send done closing sockets")


def ws_recv(ws: WebSocket, end_event: threading.Event) -> None:
  last_ping = int(time.monotonic() * 1e9)
  while not end_event.is_set():
    try:
      opcode, data = ws.recv_data(control_frame=True)
      if opcode in (ABNF.OPCODE_TEXT, ABNF.OPCODE_BINARY):
        if opcode == ABNF.OPCODE_TEXT:
          data = data.decode("utf-8")
        recv_queue.put_nowait(data)
      elif opcode == ABNF.OPCODE_PING:
        last_ping = int(time.monotonic() * 1e9)
        Params().put("LastAthenaPingTime", last_ping, block=True)
    except WebSocketTimeoutException:
      ns_since_last_ping = int(time.monotonic() * 1e9) - last_ping
      if ns_since_last_ping > RECONNECT_TIMEOUT_S * 1e9:
        cloudlog.exception("athenad.ws_recv.timeout")
        end_event.set()
    except Exception:
      cloudlog.exception("athenad.ws_recv.exception")
      end_event.set()


def ws_send(ws: WebSocket, end_event: threading.Event) -> None:
  while not end_event.is_set():
    try:
      _, _, data = send_queue.get(timeout=1)
      for i in range(0, len(data), WS_FRAME_SIZE):
        frame = data[i:i+WS_FRAME_SIZE]
        last = i + WS_FRAME_SIZE >= len(data)
        opcode = ABNF.OPCODE_TEXT if i == 0 else ABNF.OPCODE_CONT
        ws.send_frame(ABNF.create_frame(frame, opcode, last))
    except queue.Empty:
      pass
    except Exception:
      cloudlog.exception("athenad.ws_send.exception")
      end_event.set()


def ws_manage(ws: WebSocket, end_event: threading.Event, sleep_rings, doorbell_retry_at) -> None:
  """sleep_rings and doorbell_retry_at are shared with main: when it hangs up to sleep, sleep_rings is the doorbell's
  ring count at that point."""
  global last_active
  params = Params()
  onroad_prev = None
  sock = ws.sock
  last_active = time.monotonic()

  while True:
    onroad = not params.get_bool("IsOffroad")
    if onroad != onroad_prev:
      onroad_prev = onroad

      if sock is not None:
        # While not sending data, onroad, we can expect to time out in 7 + (7 * 2) = 21s
        #                         offroad, we can expect to time out in 30 + (10 * 3) = 60s
        # FIXME: TCP_USER_TIMEOUT is effectively 2x for some reason (32s), so it's mostly unused
        if sys.platform == 'linux':
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT, 16000 if onroad else 0)
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 7 if onroad else 30)
        elif sys.platform == 'darwin':
          sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 7 if onroad else 30)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 7 if onroad else 10)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 2 if onroad else 3)

    if not can_sleep():
      last_active = time.monotonic()
    elif time.monotonic() >= max(last_active + SLEEP_IDLE_S, doorbell_retry_at.value):
      dongle_id = params.get("DongleId")
      token = Api(dongle_id).get_token({'identity': f'{dongle_id}/doorbell'}, expiry_hours=7*24)
      params.put("ModemDoorbell", f"{ATHENA_HOST}/ws/v2/{dongle_id}/doorbell {token}", block=True)
      state: dict = {}
      asked = time.monotonic()
      for _ in range(DOORBELL_WAIT_S):  # still connected while AGNOS opens it
        if (state := HARDWARE.get_modem_state()).get("doorbell") is True or end_event.wait(1):
          break
      if state.get("doorbell") is True and last_active < asked and not end_event.is_set():
        sleep_rings.value = state.get("doorbell_rings", 0)
        cloudlog.event("athenad.sleep", rings=sleep_rings.value)
        end_event.set()
        with suppress(OSError):
          sock.shutdown(socket.SHUT_RDWR)  # athena must not send to a sleeping modem
        break
      params.remove("ModemDoorbell")
      if state.get("doorbell") is not True and not end_event.is_set():  # not just athena going away, or an RPC
        cloudlog.event("athenad.doorbell_failed", error=True)
        doorbell_retry_at.value = time.monotonic() + DOORBELL_RETRY_S

    if end_event.wait(5):
      break


def backoff(retries: int) -> int:
  return random.randrange(0, min(128, int(2 ** retries)))


def main(exit_event: threading.Event | None = None):
  exit_event = exit_event or threading.Event()
  try:
    set_core_affinity([0, 1, 2, 3])
  except Exception:
    cloudlog.exception("failed to set core affinity")

  params = Params()
  dongle_id = params.get("DongleId")
  ws_uri = ATHENA_HOST + "/ws/v2/" + dongle_id
  sleep_rings = multiprocessing.Value('q', -1)  # set by a session that hung up to sleep
  params.remove("ModemDoorbell")  # in case we died asleep
  doorbell_retry_at = multiprocessing.Value('d', 0.0)

  # this process only supervises, it has no threads so forking is safe
  session = route_source = None
  conn_retries = 0
  clip_worker = fork(video_clips.worker)
  try:
    while not exit_event.is_set():
      if (new_source := get_route_source()) != route_source:
        route_source, conn_retries = new_source, 0  # a new network starts over without backoff

      session, started = fork(run_session, ws_uri, dongle_id, conn_retries, sleep_rings, doorbell_retry_at), time.monotonic()
      retry_at = math.inf
      # back off once the session ends, but reconnect right away when the network changes
      while time.monotonic() < retry_at and get_route_source() == route_source and not exit_event.wait(0.1):
        if not clip_worker.is_alive():
          clip_worker = fork(video_clips.worker)
        if retry_at == math.inf and not session.is_alive():
          if sleep_rings.value >= 0:
            break
          # a connection that ends right away, like the server closing it, still backs off
          conn_retries = 0 if session.exitcode == 0 and time.monotonic() - started > 10 else conn_retries + 1
          if conn_retries:
            params.remove("LastAthenaPingTime")
          retry_at = time.monotonic() + backoff(conn_retries)
      session.kill()
      session.join()
      if sleep_rings.value >= 0:
        sleep_until_woken(sleep_rings.value, exit_event)
        sleep_rings.value = -1
      params.remove("ModemDoorbell")  # also after a session that died while asking for it
  finally:
    for process in (session, clip_worker):
      if process is not None:
        process.kill()


if __name__ == "__main__":
  main()
