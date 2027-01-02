import json
import socket
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any

try:
  from openpilot.common.params import Params
except (ImportError, OSError):
  Params = None

SOCKET = Path("/run/networkd/socket")  # networkd is in AGNOS

# what networkd sends
NO_STATE = {"ssid": None, "connected": False, "ip": "", "metered": 0, "networks": [], "saved": [], "wrong_password": None,
            "hotspot": False, "hotspot_password": "", "seen": 0}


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


def get_security_type(flags: str) -> SecurityType:
  if "PSK" in flags.replace("FT/PSK", ""):  # the driver can't do only 802.11r
    return SecurityType.WPA
  flags = flags.replace("[OWE-TRANS-OPEN]", "")  # an open network, whose encrypted twin has another name
  return SecurityType.UNSUPPORTED if "WPA" in flags or "RSN" in flags or "WEP" in flags or "OWE" in flags else SecurityType.OPEN


def parse_scan_results(results: list[list[str]], tethering_ssid: str | None) -> list[Network]:
  """The strongest access point of each network"""
  networks: dict[str, Network] = {}
  for _, dbm, flags, ssid in sorted(results, key=lambda r: int(r[1])):  # the strongest of a name last
    strength = round((max(-100, min(-40, int(dbm))) + 100) / 60 * 100)  # NetworkManager's scale
    if ssid.strip("\0"):
      networks[ssid] = Network(ssid, strength, get_security_type(flags), False)
  if tethering_ssid is not None:  # a scan doesn't show it
    networks[tethering_ssid] = Network(tethering_ssid, 100, SecurityType.WPA, True)
  return list(networks.values())


class WifiManager:
  """networkd runs Wi-Fi. This sends it what the user wants, and shows the state it sends back"""
  def __init__(self):
    self._active = True  # networkd scans while this is on
    self._ipv4_forward = False

    self._sock: socket.socket | None = None
    self._sent = 0
    self._state: dict[str, Any] = NO_STATE  # what the user just picked is in here at once
    self._networks: list[Network] = []  # an unsorted list of available Networks. a Network can be comprised of multiple APs
    self._forgetting: list[str] = []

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
    ssid = self.wifi_state.ssid
    return sorted(self._networks, key=lambda n: (n.ssid != ssid, not self.is_connection_saved(n.ssid), -n.strength, n.ssid.lower()))

  @property
  def wifi_state(self) -> WifiState:
    ssid = self._tethering_ssid if self._state["hotspot"] else self._state["ssid"]
    if ssid is None:
      return WifiState()
    return WifiState(ssid, ConnectStatus.CONNECTED if self._state["connected"] else ConnectStatus.CONNECTING)

  @property
  def ipv4_address(self) -> str:
    return self._state["ip"]

  @property
  def current_network_metered(self) -> MeteredType:
    return MeteredType(self._state["metered"])

  @property
  def connecting_to_ssid(self) -> str | None:
    wifi_state = self.wifi_state
    return wifi_state.ssid if wifi_state.status == ConnectStatus.CONNECTING else None

  @property
  def connected_ssid(self) -> str | None:
    wifi_state = self.wifi_state
    return wifi_state.ssid if wifi_state.status == ConnectStatus.CONNECTED else None

  @property
  def tethering_password(self) -> str:
    return self._state["hotspot_password"]

  def is_tethering_active(self) -> bool:
    return self._state["hotspot"]

  def is_connection_saved(self, ssid: str) -> bool:
    return ssid in self._state["saved"]

  # *** requests ***

  def _request(self, *request, **state):
    self._state = {**self._state, **state}
    self._send(*request)
    if self._sock is None:  # networkd hangs up when nobody reads for minutes, like under the big screen's keyboard
      self._connect()
      self._send(*request)

  def _send(self, *request):
    self._sent += 1
    try:
      if self._sock is not None:
        self._sock.send(json.dumps(request).encode())
    except OSError:
      self._disconnect()

  def set_active(self, active: bool):
    self._active = active
    self._request("active", active, **({} if active else {"wrong_password": None}))  # no dialog when it's opened hours later

  def set_ipv4_forward(self, enabled: bool):
    self._ipv4_forward = enabled

  def connect_to_network(self, ssid: str, password: str, hidden: bool = False):
    self._request("connect", ssid, password, hidden, ssid=ssid, connected=False, ip="", hotspot=False, wrong_password="")

  def activate_connection(self, ssid: str):
    self._request("activate", ssid, ssid=ssid, connected=False, ip="", hotspot=False, wrong_password="")

  def forget_connection(self, ssid: str):
    self._forgetting.append(ssid)
    self._request("forget", ssid)

  def set_tethering_active(self, active: bool):
    self._request("hotspot", active, self._tethering_ssid, self._ipv4_forward, ssid=None, connected=False, ip="", hotspot=active)

  def set_tethering_password(self, password: str):
    self._request("hotspot_password", self._tethering_ssid, password)

  def set_current_network_metered(self, metered: MeteredType):
    self._request("metered", self.wifi_state.ssid, int(metered))

  # *** networkd's state ***

  def _connect(self):
    if not SOCKET.exists():  # like on a PC
      return
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET | socket.SOCK_NONBLOCK)
    try:
      sock.connect(str(SOCKET))
    except OSError:  # it isn't up yet
      sock.close()
      return
    self._sock, self._sent = sock, 0
    self._send("active", self._active)

  def _disconnect(self):
    if self._sock is not None:
      self._sock.close()
      self._sock = None

  def process_callbacks(self):
    # Call from UI thread to follow networkd and run any pending callbacks
    if self._sock is None:
      self._connect()
    latest = None
    try:
      while self._sock is not None:
        if not (data := self._sock.recv(1 << 20)):
          raise ConnectionResetError
        state = {**NO_STATE, **json.loads(data)}
        if state["seen"] == self._sent:  # or it's from before our last request
          latest = state
    except BlockingIOError:
      pass
    except OSError:
      self._disconnect()
    if latest is not None:
      self._update(latest)
    elif self._sock is None and (self.wifi_state != WifiState() or self._forgetting):
      self._update({**self._state, "ssid": None, "connected": False, "ip": "", "hotspot": False})

  def _update(self, state: dict[str, Any]):
    prev, prev_wrong = self.wifi_state, self._state["wrong_password"]
    self._state = state
    self._networks = parse_scan_results(state["networks"], state["ssid"] if state["hotspot"] else None)
    self._call(self._networks_updated, self.networks)
    if state["wrong_password"] and prev_wrong == "":  # not from before we were started
      self._call(self._need_auth, state["wrong_password"])
    # also if it's what the user wanted, or if it's trying another one by now
    if self.wifi_state.status == ConnectStatus.DISCONNECTED or (self.wifi_state.status == ConnectStatus.CONNECTING and self.wifi_state.ssid != prev.ssid):
      self._call(self._disconnected)
    elif self.wifi_state != prev and self.wifi_state.status == ConnectStatus.CONNECTED:
      self._call(self._activated)
    forgetting, self._forgetting = self._forgetting, []
    for ssid in forgetting:
      self._call(self._forgotten, ssid)

  def _call(self, callbacks: list[Callable], *args):
    for cb in callbacks:
      cb(*args)
