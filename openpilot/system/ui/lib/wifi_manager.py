import atexit
import configparser
import os
import queue
import re
import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING

from openpilot.common.swaglog import cloudlog
from openpilot.system import networkd

if TYPE_CHECKING:
  from openpilot.common.params import Params
else:
  try:
    from openpilot.common.params import Params
  except (ImportError, OSError):
    Params = None

DEFAULT_TETHERING_PASSWORD = "swagswagcomma"
SCAN_PERIOD_SECONDS = 5
CONNECT_TIMEOUT_SECONDS = 30
TETHERING_FREQUENCY = 2437


def normalize_ssid(ssid: str) -> str:
  return ssid.replace("’", "'")  # for iPhone hotspots


class SecurityType(IntEnum):
  OPEN = 0
  WPA = 1
  WPA2 = 2
  WPA3 = 3
  UNSUPPORTED = 4


class MeteredType(IntEnum):
  UNKNOWN = 0
  YES = 1
  NO = 2


@dataclass(frozen=True)
class Network:
  ssid: str
  strength: int
  security_type: SecurityType
  is_tethering: bool


class ConnectStatus(IntEnum):
  DISCONNECTED = 0
  CONNECTING = 1
  CONNECTED = 2


@dataclass(frozen=True)
class WifiState:
  ssid: str | None = None
  status: ConnectStatus = ConnectStatus.DISCONNECTED


@dataclass(frozen=True)
class Attempt:
  """What the user picked last, until it's joined or fails"""
  ssid: str
  nid: int
  deadline: float
  keyfile: configparser.ConfigParser | None = None  # to save it with, if it's new


def get_security_type(flags: str) -> SecurityType:
  if "PSK" in flags.replace("FT/PSK", ""):  # the driver can't do only 802.11r
    return SecurityType.WPA
  flags = flags.replace("[OWE-TRANS-OPEN]", "")  # an open network, whose encrypted twin has another name
  return SecurityType.UNSUPPORTED if "WPA" in flags or "RSN" in flags or "WEP" in flags or "OWE" in flags else SecurityType.OPEN


def parse_scan_results(results: list[tuple[str, ...]], tethering_ssid: str) -> list[Network]:
  """The strongest access point of each network"""
  networks: dict[str, Network] = {}
  for _, dbm, flags, ssid in results:
    ssid = networkd.decode_ssid(ssid)
    strength = round((max(-100, min(-40, int(dbm))) + 100) / 60 * 100)  # NetworkManager's scale
    if ssid.strip("\0") and (ssid not in networks or strength > networks[ssid].strength):
      networks[ssid] = Network(ssid, strength, get_security_type(flags), ssid == tethering_ssid)
  return list(networks.values())


class WifiManager:
  """networkd runs Wi-Fi. This picks networks on wpa_supplicant's control socket, and saves the ones that work."""
  def __init__(self):
    self._networks: list[Network] = []  # an unsorted list of available Networks. a Network can be comprised of multiple APs
    self._active = True  # used to not run when not in settings
    self._exit = False

    # State for the UI
    self._wifi_state = WifiState()
    self._saved: set[str] = set()
    self._ipv4_address = ""
    self._current_network_metered = MeteredType.UNKNOWN
    self._tethering_password = ""
    self._ipv4_forward = False
    self._callback_queue: list[Callable] = []

    self._tethering_ssid = "weedle"
    if Params is not None:
      dongle_id = Params().get("DongleId")
      if dongle_id:
        self._tethering_ssid += "-" + dongle_id[:4]

    # Callbacks
    self._need_auth: list[Callable[[str], None]] = []
    self._activated: list[Callable[[], None]] = []
    self._forgotten: list[Callable[[str | None], None]] = []
    self._networks_updated: list[Callable[[list[Network]], None]] = []
    self._disconnected: list[Callable[[], None]] = []

    # one thread talks to wpa_supplicant
    self._ctrl: networkd.WpaCtrl
    self._attempt: Attempt | None = None
    self._last_scan = 0.
    self._requests: queue.Queue[Callable[[], None]] = queue.Queue()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()
    atexit.register(self.stop)

  def add_callbacks(self, need_auth: Callable[[str], None] | None = None,
                    activated: Callable[[], None] | None = None,
                    forgotten: Callable[[str | None], None] | None = None,
                    networks_updated: Callable[[list[Network]], None] | None = None,
                    disconnected: Callable[[], None] | None = None):
    if need_auth is not None:
      self._need_auth.append(need_auth)
    if activated is not None:
      self._activated.append(activated)
    if forgotten is not None:
      self._forgotten.append(forgotten)
    if networks_updated is not None:
      self._networks_updated.append(networks_updated)
    if disconnected is not None:
      self._disconnected.append(disconnected)

  @property
  def networks(self) -> list[Network]:
    # Sort by connected/connecting, then known, then strength, then alphabetically. This is a pure UI ordering and should not affect underlying state.
    return sorted(self._networks, key=lambda n: (n.ssid != self._wifi_state.ssid, not self.is_connection_saved(n.ssid), -n.strength, n.ssid.lower()))

  @property
  def wifi_state(self) -> WifiState:
    return self._wifi_state

  @property
  def ipv4_address(self) -> str:
    return self._ipv4_address

  @property
  def current_network_metered(self) -> MeteredType:
    return self._current_network_metered

  @property
  def connecting_to_ssid(self) -> str | None:
    wifi_state = self._wifi_state
    return wifi_state.ssid if wifi_state.status == ConnectStatus.CONNECTING else None

  @property
  def connected_ssid(self) -> str | None:
    wifi_state = self._wifi_state
    return wifi_state.ssid if wifi_state.status == ConnectStatus.CONNECTED else None

  @property
  def tethering_password(self) -> str:
    return self._tethering_password

  def is_tethering_active(self) -> bool:
    # Check ssid, not connected_ssid, to also catch connecting state
    return self._wifi_state.ssid == self._tethering_ssid

  def is_connection_saved(self, ssid: str) -> bool:
    return ssid in self._saved

  def _enqueue_callbacks(self, cbs: list[Callable], *args):
    for cb in cbs:
      self._callback_queue.append(lambda _cb=cb: _cb(*args))

  def process_callbacks(self):
    # Call from UI thread to run any pending callbacks
    to_run, self._callback_queue = self._callback_queue, []
    for cb in to_run:
      cb()

  def set_active(self, active: bool):
    self._active = active
    if active:
      self._request(self._update_networks)

  def set_ipv4_forward(self, enabled: bool):
    self._ipv4_forward = enabled

  # *** requests ***

  def _request(self, request: Callable[[], None], state: WifiState | None = None):
    self._requests.put(request)
    if state is not None:  # stands until the request has run
      self._wifi_state, self._ipv4_address = state, ""

  def connect_to_network(self, ssid: str, password: str, hidden: bool = False):
    self._request(lambda: self._connect(ssid, password, hidden), WifiState(ssid, ConnectStatus.CONNECTING))

  def activate_connection(self, ssid: str):
    self._request(lambda: self._activate(ssid), WifiState(ssid, ConnectStatus.CONNECTING))

  def forget_connection(self, ssid: str):
    self._request(lambda: self._forget(ssid))

  def set_tethering_active(self, active: bool):
    if active:
      self._request(self._start_tethering, WifiState(self._tethering_ssid, ConnectStatus.CONNECTING))
    else:
      self._request(self._clean_up, WifiState())

  def set_tethering_password(self, password: str):
    self._request(lambda: self._save_tethering_password(password))

  def set_current_network_metered(self, metered: MeteredType):
    self._request(lambda: self._set_metered(metered))

  # *** the thread ***

  def _run(self):
    error = ""
    while not self._exit:
      try:
        self._ctrl = networkd.WpaCtrl(networkd.UI_SOCKET)
        self._attempt = None
        status = self._ctrl.status()
        try:
          self._sync_with_keyfiles(status)
        except subprocess.CalledProcessError:
          cloudlog.exception("can't read the saved networks")  # leave them as they are
        if status.get("mode") != "AP":
          self._clean_up()
        self._load_saved()
        try:
          self._tethering_password = networkd.get_password(self._hotspot()[1])
        except subprocess.CalledProcessError:
          self._tethering_password = ""  # tried again before it's needed
        while not self._exit:
          self._step()
      except Exception as e:
        # networkd hasn't started wpa_supplicant yet, or is starting it again
        if repr(e) != error:
          error = repr(e)
          cloudlog.warning(f"no wpa_supplicant: {error}")
        self._publish(WifiState())
        time.sleep(0.5)

  def _step(self):
    try:
      self._requests.get(timeout=0.1 if self._active or self._attempt is not None else 1)()
    except queue.Empty:
      pass
    except ValueError:  # wpa_supplicant said no
      cloudlog.exception("Wi-Fi request failed")
      self._clean_up()

    for event in self._ctrl.events():
      attempt = self._attempt
      if attempt is not None and re.match(rf"CTRL-EVENT-SSID-TEMP-DISABLED id={attempt.nid} .*reason=WRONG_KEY", event):
        self._clean_up()
        if self._requests.empty():  # not if the user has done something else since
          self._enqueue_callbacks(self._need_auth, attempt.ssid)
      elif event.startswith("CTRL-EVENT-CONNECTED"):
        self._last_scan = time.monotonic()  # it would lose DHCP's packets
      elif event.startswith("CTRL-EVENT-SCAN-RESULTS") and self._active:
        self._update_networks()

    network = networkd.JOINED.read_text()  # before the status, or that one could still have the address of the last network
    status = self._ctrl.status()
    self._follow(status, network)
    if self._active and time.monotonic() - self._last_scan > SCAN_PERIOD_SECONDS:
      self._last_scan = time.monotonic()
      if status.get("mode") == "AP":
        self._update_networks()  # scanning takes the hotspot off its channel
      else:
        # once connected, only look: a plain SCAN may also switch to another access point
        self._ctrl.request("SCAN TYPE=ONLY" if status.get("wpa_state") == "COMPLETED" else "SCAN")

  def _follow(self, status: dict[str, str], network: str):
    joined = status.get("wpa_state") == "COMPLETED" and "ip_address" in status and network == f"{status.get('id')} {status.get('ssid')}"
    attempt, prev = self._attempt, self._wifi_state
    done = attempt is not None and joined and status.get("id") == str(attempt.nid)
    if attempt is not None and done:
      if attempt.ssid != self._tethering_ssid:
        self._joined(attempt)
        self._ctrl.ok("ENABLE_NETWORK all")
      self._attempt = attempt = None
    elif attempt is not None and time.monotonic() > attempt.deadline:
      cloudlog.warning(f"timed out connecting to {attempt.ssid}")
      self._clean_up()
      attempt = None

    ssid = attempt.ssid if attempt is not None else networkd.decode_ssid(status.get("ssid", ""))
    if attempt is None and joined:
      metered = {"1": MeteredType.YES, "2": MeteredType.NO}.get(status.get("id_str", ""), MeteredType.UNKNOWN)
      self._publish(WifiState(ssid, ConnectStatus.CONNECTED), status["ip_address"], metered)
      if done or self._wifi_state != prev:
        self._update_networks()  # the UI waits for it with the hotspot's toggle and the forget button. The next scan is up to 10 s away
    else:
      self._publish(WifiState(ssid, ConnectStatus.CONNECTING) if ssid else WifiState())

  def _publish(self, state: WifiState, ip: str = "", metered: MeteredType = MeteredType.UNKNOWN):
    if not self._requests.empty():
      return
    prev, self._wifi_state = self._wifi_state, state
    self._ipv4_address, self._current_network_metered = ip, metered
    if state != prev and state.status == ConnectStatus.CONNECTED:
      self._enqueue_callbacks(self._activated)
    elif state != prev and state.status == ConnectStatus.DISCONNECTED:
      self._enqueue_callbacks(self._disconnected)

  def _update_networks(self):
    self._networks = parse_scan_results(self._ctrl.scan_results(), self._tethering_ssid)
    if self.is_tethering_active():
      self._networks.append(Network(self._tethering_ssid, 100, SecurityType.WPA, True))
    self._enqueue_callbacks(self._networks_updated, self.networks)  # sorted

  def _id_str(self, nid: int) -> str:
    return self._ctrl.request(f"GET_NETWORK {nid} id_str")

  def _sync_with_keyfiles(self, status: dict[str, str]):
    """The last UI may have died between changing a keyfile and wpa_supplicant's network"""
    joined = status.get("id") if status.get("wpa_state") == "COMPLETED" else None
    saved = [(networkd.keyfile_ssid(cp), networkd.keyfile_id_str(cp)) for cp in networkd.read_keyfiles(strict=True).values() if not networkd.is_hotspot(cp)]
    nets = self._ctrl.networks()
    for nid, ssid in nets.items():
      # with a new password for a saved one there are two of that name, and as many files if it was written
      written = str(nid) == joined and list(nets.values()).count(ssid) <= [s for s, _ in saved].count(ssid)
      if self._id_str(nid) in ('"0"', '"1"', '"2"') or written:
        self._ctrl.ok(f"SET_NETWORK {nid} id_str {dict(saved).get(ssid, networkd.UNSAVED)}")

  def _load_saved(self):
    self._saved = {ssid for nid, ssid in self._ctrl.networks().items() if self._id_str(nid) != networkd.UNSAVED}

  def _clean_up(self):
    self._attempt = None
    self._ctrl.clean_up()

  def _select(self, attempt: Attempt):
    # disables the others until _clean_up()
    self._ctrl.events()  # those of a network that had this id before
    self._attempt = attempt
    self._ctrl.ok(f"SELECT_NETWORK {attempt.nid}")

  def _connect(self, ssid: str, password: str, hidden: bool):
    self._clean_up()
    nid = self._ctrl.add_network({"id_str": networkd.UNSAVED, **networkd.client_settings(ssid, password, hidden)})
    self._select(Attempt(ssid, nid, time.monotonic() + CONNECT_TIMEOUT_SECONDS, networkd.new_keyfile(ssid, password, hidden)))

  def _activate(self, ssid: str):
    self._clean_up()
    nid = next((nid for nid, s in reversed(self._ctrl.networks().items()) if s == ssid), None)  # the newest
    if nid is None:
      raise ValueError(f"{ssid} isn't saved")
    self._select(Attempt(ssid, nid, time.monotonic() + CONNECT_TIMEOUT_SECONDS))

  def _joined(self, attempt: Attempt):
    """It works: save it, and prefer it from now on"""
    if attempt.keyfile is not None:
      try:
        path = networkd.write_keyfile(attempt.keyfile)
      except (OSError, subprocess.CalledProcessError):
        cloudlog.exception("couldn't save the network")  # /data is full. It works until the next one
        return
      self._ctrl.ok(f'SET_NETWORK {attempt.nid} id_str "0"')
      self._remove(attempt.ssid, keep=(path, attempt.nid))
      self._load_saved()
    else:
      path = [p for p, cp in networkd.read_keyfiles().items() if networkd.keyfile_ssid(cp) == attempt.ssid][-1]
    # the last used first, also when the clock is behind, as it is until we're online
    priority = max([int(time.time()), *(int(os.path.getmtime(p)) + 1 for p in networkd.read_keyfiles() if p != path)])  # noqa: TID251
    networkd.sudo("touch", "-d", f"@{priority}", path)
    self._ctrl.ok(f"SET_NETWORK {attempt.nid} priority {priority}")

  def _remove(self, ssid: str, keep: tuple[str, int] = ("", -1)):
    for path, cp in networkd.read_keyfiles().items():
      if networkd.keyfile_ssid(cp) == ssid and path != keep[0]:
        networkd.sudo("rm", path)
    for nid, s in self._ctrl.networks().items():
      if s == ssid and nid != keep[1]:
        self._ctrl.ok(f"REMOVE_NETWORK {nid}")

  def _forget(self, ssid: str):
    try:
      if self._attempt is not None and self._attempt.ssid == ssid:
        self._clean_up()
      self._remove(ssid)
      self._load_saved()
      if self._attempt is None and self._ctrl.status().get("wpa_state") != "COMPLETED":
        self._ctrl.ok("REASSOCIATE")  # with the last scan's results. By itself it scans again first
    finally:
      self._enqueue_callbacks(self._forgotten, ssid)

  def _set_metered(self, metered: MeteredType):
    status = self._ctrl.status()
    for path, cp in networkd.read_keyfiles().items():
      if not networkd.is_hotspot(cp) and networkd.keyfile_ssid(cp) == networkd.decode_ssid(status.get("ssid", "")):
        cp["connection"]["metered"] = str(int(metered))
        networkd.write_keyfile(cp, path)
        self._ctrl.ok(f'SET_NETWORK {status["id"]} id_str "{int(metered)}"')

  def _hotspot(self) -> tuple[str, configparser.ConfigParser]:
    for strict in (False, True):  # one that can't be read only matters if ours isn't among the others
      hotspots = {networkd.keyfile_ssid(cp): (path, cp) for path, cp in networkd.read_keyfiles(strict).items() if networkd.is_hotspot(cp)}
      if self._tethering_ssid in hotspots:
        return hotspots[self._tethering_ssid]
    # everyone knows the default, so it's only for when there was no other. The name changes with the DongleId
    others = [p for ssid, (_, cp) in hotspots.items() if ssid and (p := networkd.get_password(cp)) != DEFAULT_TETHERING_PASSWORD]
    password = others[-1] if others else secrets.token_hex(8) if "" in hotspots else DEFAULT_TETHERING_PASSWORD
    return "", networkd.new_keyfile(self._tethering_ssid, password, hotspot=True)

  def _start_tethering(self):
    if not self._tethering_password:
      self._tethering_password = networkd.get_password(self._hotspot()[1])
    self._clean_up()
    nid = self._ctrl.add_network({"ssid": self._tethering_ssid.encode().hex(), "mode": "2", "frequency": str(TETHERING_FREQUENCY),
                                  "key_mgmt": "WPA-PSK", "proto": "RSN", "pairwise": "CCMP",
                                  "psk": networkd.wpa_psk(self._tethering_ssid, self._tethering_password),
                                  "id_str": '"share"' if self._ipv4_forward else '"local"'})
    self._select(Attempt(self._tethering_ssid, nid, time.monotonic() + CONNECT_TIMEOUT_SECONDS))

  def _save_tethering_password(self, password: str):
    if not 8 <= len(password.encode()) <= 63:
      cloudlog.error("bad hotspot password")
      return
    path, cp = self._hotspot()
    networkd.set_password(cp, password)
    # wifi_state is empty for a moment after a late reply
    if active := self.is_tethering_active() or self._ctrl.status().get("mode") == "AP":
      self._clean_up()  # or it could stay on with the old password
    try:
      networkd.write_keyfile(cp, path)
      self._tethering_password = password
    except (OSError, subprocess.CalledProcessError):
      cloudlog.exception("couldn't save the hotspot's password")
    if active:
      self._start_tethering()

  def stop(self):
    self._exit = True
    self._thread.join()
