# must be built with scons
from msgq import fake_event_handle, drain_sock_raw, MultiplePublishersError, IpcError, \
                 Poller, SubSocket, PubSocket, SocketEventHandle, toggle_fake_events, \
                 set_fake_prefix, get_fake_prefix, delete_fake_prefix, wait_for_one_event
import msgq
import os
import fastcapnp as capnp
import time

from typing import Union

from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.moving_average import MovingAverage

__all__ = (
  "NO_TRAVERSAL_LIMIT",
  "FrequencyTracker",
  "IpcError",
  "MultiplePublishersError",
  "Poller",
  "PubMaster",
  "PubSocket",
  "SocketEventHandle",
  "SubMaster",
  "SubSocket",
  "delete_fake_prefix",
  "drain_sock",
  "drain_sock_raw",
  "fake_event_handle",
  "get_fake_prefix",
  "log_from_bytes",
  "new_message",
  "pub_sock",
  "recv_one",
  "recv_one_or_none",
  "recv_one_retry",
  "recv_sock",
  "set_fake_prefix",
  "sub_sock",
  "toggle_fake_events",
  "wait_for_one_event",
)

NO_TRAVERSAL_LIMIT = 2**64-1


def pub_sock(endpoint: str) -> PubSocket:
  service = SERVICE_LIST.get(endpoint)
  segment_size = service.queue_size if service else 0
  return msgq.pub_sock(endpoint, segment_size)


def sub_sock(endpoint: str, poller: Poller | None = None,
             conflate: bool = False, timeout: int | None = None) -> SubSocket:
  service = SERVICE_LIST.get(endpoint)
  segment_size = service.queue_size if service else 0
  return msgq.sub_sock(endpoint, poller=poller, conflate=conflate,
                       timeout=timeout, segment_size=segment_size)


def log_from_bytes(dat: bytes, struct: capnp.lib.capnp._StructModule = log.Event) -> capnp.lib.capnp._DynamicStructReader:
  # no `with`: a fastcapnp reader keeps its buffer alive by itself
  return struct.from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT)


_event_from_bytes = log.Event.from_bytes


def new_message(service: str | None, size: int | None = None, **kwargs) -> capnp.lib.capnp._DynamicStructBuilder:
  args = {
    'valid': False,
    'logMonoTime': int(time.monotonic() * 1e9),
    **kwargs
  }
  dat = log.Event.new_message(**args)
  if service is not None:
    if size is None:
      dat.init(service)
    else:
      dat.init(service, size)
  return dat


def drain_sock(sock: SubSocket, wait_for_one: bool = False) -> list[capnp.lib.capnp._DynamicStructReader]:
  """Receive all message currently available on the queue"""
  msgs = drain_sock_raw(sock, wait_for_one=wait_for_one)
  return [log_from_bytes(m) for m in msgs]


# TODO: print when we drop packets?
def recv_sock(sock: SubSocket, wait: bool = False) -> capnp.lib.capnp._DynamicStructReader | None:
  """Same as drain sock, but only returns latest message. Consider using conflate instead."""
  dat = None

  while 1:
    if wait and dat is None:
      recv = sock.receive()
    else:
      recv = sock.receive(non_blocking=True)

    if recv is None:  # Timeout hit
      break

    dat = recv

  if dat is not None:
    dat = log_from_bytes(dat)

  return dat


def recv_one(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader | None:
  dat = sock.receive()
  if dat is not None:
    dat = log_from_bytes(dat)
  return dat


def recv_one_or_none(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader | None:
  dat = sock.receive(non_blocking=True)
  if dat is not None:
    dat = log_from_bytes(dat)
  return dat


def recv_one_retry(sock: SubSocket) -> capnp.lib.capnp._DynamicStructReader:
  """Keep receiving until we get a message"""
  while True:
    dat = sock.receive()
    if dat is not None:
      return log_from_bytes(dat)


class FrequencyTracker:
  def __init__(self, service_freq: float, update_freq: float, is_poll: bool):
    freq = max(min(service_freq, update_freq), 1.)
    if is_poll:
      min_freq = max_freq = freq
    else:
      max_freq = min(freq, update_freq)
      if service_freq >= 2 * update_freq:
        min_freq = update_freq
      elif update_freq >= 2* service_freq:
        min_freq = freq
      else:
        min_freq = min(freq, freq / 2.)

    self.min_freq = min_freq * 0.8
    self.max_freq = max_freq * 1.2
    self.avg_dt = MovingAverage(int(10 * freq))
    self.recent_avg_dt = MovingAverage(int(freq))
    self.prev_time = 0.0

  def record_recv_time(self, cur_time: float) -> None:
    # TODO: Handle case where cur_time is less than prev_time
    prev_time = self.prev_time
    if prev_time > 1e-5:
      dt = cur_time - prev_time

      self.avg_dt.add_value(dt)
      self.recent_avg_dt.add_value(dt)

    self.prev_time = cur_time

  @property
  def valid(self) -> bool:
    avg_dt = self.avg_dt
    if avg_dt.count == 0:
      return False

    avg_freq = 1.0 / (avg_dt.sum / avg_dt.count)
    if self.min_freq <= avg_freq <= self.max_freq:
      return True

    avg_freq_recent = 1.0 / self.recent_avg_dt.get_average()
    return self.min_freq <= avg_freq_recent <= self.max_freq


class SubMaster:
  def __init__(self, services: list[str], poll: str | None = None,
               ignore_alive: list[str] | None = None, ignore_avg_freq: list[str] | None = None,
               ignore_valid: list[str] | None = None, frequency: float | None = None):
    self.frame = -1
    self.services = services
    self.seen = dict.fromkeys(services, False)
    self.updated = dict.fromkeys(services, False)
    self.recv_time = dict.fromkeys(services, 0.0)
    self.recv_frame = dict.fromkeys(services, 0)
    self.sock = {}
    self.data = {}
    self.logMonoTime = dict.fromkeys(services, 0)

    # zero-frequency / on-demand services are always alive and presumed valid; all others must pass checks
    on_demand = {s: SERVICE_LIST[s].frequency <= 1e-5 for s in services}
    self.static_freq_services = {s for s in services if not on_demand[s]}
    self.alive = {s: on_demand[s] for s in services}
    self.freq_ok = {s: on_demand[s] for s in services}
    self.valid = {s: on_demand[s] for s in services}

    self.freq_tracker: dict[str, FrequencyTracker] = {}
    self.poller = Poller()
    polled_services = set([poll, ] if poll is not None else services)
    self.non_polled_services = set(services) - polled_services

    self.ignore_average_freq = [] if ignore_avg_freq is None else ignore_avg_freq
    self.ignore_alive = [] if ignore_alive is None else ignore_alive
    self.ignore_valid = [] if ignore_valid is None else ignore_valid

    self.simulation = bool(int(os.getenv("SIMULATION", "0")))

    # if freq and poll aren't specified, assume the max to be conservative
    assert frequency is None or poll is None, "Do not specify 'frequency' - frequency of the polled service will be used."
    self.update_freq = frequency or max([SERVICE_LIST[s].frequency for s in polled_services])

    # for update_msgs(): what is constant per service
    self._alive_limits = [(s, 10. / SERVICE_LIST[s].frequency) for s in self.static_freq_services]
    self._freq_ok_unset = True
    self._check_cache: dict = {}

    for s in services:
      p = self.poller if s not in self.non_polled_services else None
      self.sock[s] = sub_sock(s, poller=p, conflate=True)

      try:
        data = new_message(s)
      except capnp.lib.capnp.KjException:
        data = new_message(s, 0) # lists

      self.data[s] = getattr(data.as_reader(), s)
      self.freq_tracker[s] = FrequencyTracker(SERVICE_LIST[s].frequency, self.update_freq, s == poll)

  def __getitem__(self, s: str) -> capnp.lib.capnp._DynamicStructReader:
    return self.data[s]

  def _check_avg_freq(self, s: str) -> bool:
    return SERVICE_LIST[s].frequency > 0.99 and (s not in self.ignore_average_freq) and (s not in self.ignore_alive)

  def update(self, timeout: int = 100) -> None:
    msgs = []
    for sock in self.poller.poll(timeout):
      dat = sock.receive(True)
      if dat is not None:
        msgs.append(_event_from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT))

    # non-blocking receive for non-polled sockets
    socks = self.sock
    for s in self.non_polled_services:
      dat = socks[s].receive(True)
      if dat is not None:
        msgs.append(_event_from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT))
    self.update_msgs(time.monotonic(), msgs)

  def update_msgs(self, cur_time: float, msgs: list[capnp.lib.capnp._DynamicStructReader]) -> None:
    self.frame = frame = self.frame + 1
    self.updated = updated = dict.fromkeys(self.services, False)
    seen, recv_time, simulation = self.seen, self.recv_time, self.simulation
    static, freq_ok = self.static_freq_services, self.freq_ok
    for msg in msgs:
      if msg is None:
        continue

      s = msg.which()
      seen[s] = True
      updated[s] = True

      tracker = self.freq_tracker[s]
      tracker.record_recv_time(cur_time)
      recv_time[s] = cur_time
      self.recv_frame[s] = frame
      self.data[s] = getattr(msg, s)
      self.logMonoTime[s] = msg.logMonoTime
      self.valid[s] = msg.valid
      if s in static:
        # a tracker only changes when its service is received
        freq_ok[s] = tracker.valid or simulation

    # alive if delay is within 10x the expected frequency; checks relaxed in simulator
    alive = self.alive
    for s, limit in self._alive_limits:
      alive[s] = (cur_time - recv_time[s]) < limit or (seen[s] and simulation)

    if self._freq_ok_unset:
      self._freq_ok_unset = False
      for s in static:
        freq_ok[s] = self.freq_tracker[s].valid or simulation

  def _checked(self, kind: int, service_list: list[str] | None) -> list[str]:
    # the services a check applies to. The ignore lists may be changed by the owner, so the cache is keyed on their content
    ignore = self.ignore_valid if kind == 2 else self.ignore_alive
    if kind == 1:
      key: tuple = (kind, tuple(service_list or ()), tuple(ignore), tuple(self.ignore_average_freq))
    else:
      key = (kind, tuple(service_list or ()), tuple(ignore))
    ret = self._check_cache.get(key)
    if ret is None:
      if len(self._check_cache) > 64:
        self._check_cache.clear()
      services = service_list or self.services
      if kind == 1:
        ret = [s for s in services if self._check_avg_freq(s)]
      else:
        ret = [s for s in services if s not in ignore]
      self._check_cache[key] = ret
    return ret

  def all_alive(self, service_list: list[str] | None = None) -> bool:
    d = self.alive
    for s in self._checked(0, service_list):
      if not d[s]:
        return False
    return True

  def all_freq_ok(self, service_list: list[str] | None = None) -> bool:
    d = self.freq_ok
    for s in self._checked(1, service_list):
      if not d[s]:
        return False
    return True

  def all_valid(self, service_list: list[str] | None = None) -> bool:
    d = self.valid
    for s in self._checked(2, service_list):
      if not d[s]:
        return False
    return True

  def all_checks(self, service_list: list[str] | None = None) -> bool:
    return self.all_alive(service_list) and self.all_freq_ok(service_list) and self.all_valid(service_list)


class PubMaster:
  def __init__(self, services: list[str]):
    self.sock = {}
    for s in services:
      self.sock[s] = pub_sock(s)

  def send(self, s: str, dat: Union[bytes, capnp.lib.capnp._DynamicStructBuilder]) -> None:
    if not isinstance(dat, bytes):
      dat = dat.to_bytes()
    self.sock[s].send(dat)

  def wait_for_readers_to_update(self, s: str, timeout: int, dt: float = 0.05) -> bool:
    try:
      self.sock[s].wait_for_readers(timeout=timeout, interval=dt)
      return True
    except TimeoutError:
      return False

  def all_readers_updated(self, s: str) -> bool:
    return self.sock[s].all_readers_updated()
