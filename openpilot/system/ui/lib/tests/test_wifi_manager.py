import contextlib
import fcntl
import os
import re
import signal
import socket
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.system import networkd
from openpilot.system.ui.lib.wifi_manager import MeteredType, Network, SecurityType, WifiManager, WifiState, get_security_type, \
                                                    parse_scan_results

HOTSPOT = "weedle"


class FakeSupplicant:
  """The parts of wpa_supplicant's control interface that networkd uses. SELECT_NETWORK joins if the psk is right"""
  def __init__(self, path: str, psks: dict[str, str]):
    self.psks = psks
    self.nets: dict[int, dict[str, str]] = {}
    self.current: int | None = None
    self.commands: list[str] = []
    self.clients: set[bytes] = set()
    self.wpa_state = "COMPLETED"
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.sock.bind(path)
    threading.Thread(target=self.serve, daemon=True).start()

  def serve(self):
    while True:
      cmd, addr = self.sock.recvfrom(4096)
      if addr is None:  # stopped
        self.sock.close()
        return
      if cmd == b"ATTACH":
        self.clients.add(addr)
      reply = self.handle(cmd.decode())
      with contextlib.suppress(OSError):  # it gave up
        self.sock.sendto(reply.encode(), addr)

  def stop(self):
    os.unlink(self.sock.getsockname())
    self.sock.shutdown(socket.SHUT_RDWR)

  def event(self, text: str):
    for c in self.clients:
      self.sock.sendto(f"<3>{text}".encode(), c)

  def ssid(self, nid: int) -> str:
    return bytes.fromhex(self.nets[nid].get("ssid", "")).decode()

  @staticmethod
  def escape(ssid: str) -> str:  # printf_encode()
    return "".join("\\" + chr(b) if b in b'"\\' else chr(b) if 32 <= b < 127 else f"\\x{b:02x}" for b in ssid.encode())

  def works(self, nid: int) -> bool:
    return self.nets[nid].get("mode") == "2" or self.nets[nid].get("psk") == networkd.wpa_psk(self.ssid(nid), self.psks.get(self.ssid(nid), ""))

  def handle(self, cmd: str) -> str:
    if cmd not in ("PING", "STATUS") and not cmd.startswith("BSS "):
      self.commands.append(cmd)
    name, *args = cmd.split(" ", 3)
    if name == "PING":
      return "PONG\n"
    elif name == "STATUS":
      if self.current is None:
        return "wpa_state=DISCONNECTED\n"
      net = self.nets[self.current]
      return f"ssid={self.escape(self.ssid(self.current))}\nid={self.current}\nid_str={net.get('id_str', '').strip(chr(34))}\nwpa_state={self.wpa_state}\n" + \
             f"mode={'AP' if net.get('mode') == '2' else 'station'}\n"
    elif name == "ADD_NETWORK":
      self.nets[nid := max(self.nets, default=-1) + 1] = {"off": "1"}  # it reuses them too
      return f"{nid}\n"
    elif name == "SET_NETWORK":
      if args[1] == "ssid" and len(args[2]) > 64:
        return "FAIL\n"
      self.nets[int(args[0])][args[1]] = args[2]
    elif name == "REMOVE_NETWORK":
      del self.nets[int(args[0])]
      if self.current == int(args[0]):
        self.current = None
    elif name == "DISABLE_NETWORK":
      self.nets[int(args[0])]["off"] = "1"
      self.current = None
    elif name == "ENABLE_NETWORK":
      for net in self.nets.values():
        net.pop("off", None)
    elif name == "REASSOCIATE":
      good = [n for n in self.nets if self.works(n) and "off" not in self.nets[n]]
      self.current = max(good, key=lambda n: int(self.nets[n].get("priority", 0)), default=None)
    elif name == "SELECT_NETWORK":
      nid = int(args[0])
      for n, net in self.nets.items():
        net.pop("off", None) if n == nid else net.update(off="1")
      self.current = nid if self.works(nid) else None
      if self.current is None and self.ssid(nid) in self.psks:
        self.event(f'CTRL-EVENT-SSID-TEMP-DISABLED id={nid} ssid="{self.ssid(nid)}" auth_failures=1 duration=10 reason=WRONG_KEY')
    elif name == "BSS":  # 4 KB at most, and it writes over the end of the one before when a WPA3 network doesn't fit
      first, _, last = args[0].removeprefix("RANGE=").replace("ALL", "0-").partition("-")
      page = ""
      for i, s in list(enumerate(self.psks))[int(first):int(last or 9999) + 1]:
        ap = f"id={i}\n" + (args[1] != "MASK=0x1") * f"level=-50\nflags=[WPA2-PSK+SAE-CCMP][SAE-H2E][ESS]\nssid={self.escape(s)}\n"
        page = page + ap if len(page + ap) < 4096 else page[:-1]
      return page
    return "OK\n"


class TestWifi(OpenpilotTestCase):
  """WifiManager and networkd together. The kernel, wpa_supplicant and DHCP are fake"""
  def setup_method(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.dir = Path(d.name)
    self.keyfiles = self.dir / "keyfiles"
    self.keyfiles.mkdir()
    (self.dir / "flags").write_text("0x1003\n")  # up
    (self.dir / "carrier").write_text("1\n")
    self.ifaces = [(1, "lo"), (3, "wlan0")]
    self.now = 1000.
    self.dhcp = True  # if there's a server
    self.wpa: FakeSupplicant | None = None
    self.psks = {"home": "password-home", "cafe": "password-cafe"}
    self.run_calls: list[tuple[str, ...]] = []
    self.expected: tuple[type[Exception], ...] = ()  # what a step may raise, main() goes on after it
    self.dnsmasq = mock.Mock(poll=lambda: None)
    self.flush, self.stop_hotspot, self.start_hotspot = mock.Mock(), mock.Mock(), mock.Mock(return_value=self.dnsmasq)
    self.dhcp_starts: list[str] = []
    self.asked_for: list[str] = []
    real_select = networkd.select.select

    def dhcp(iface, ip):
      self.asked_for.append(ip)
      sock, other = socket.socketpair()
      other.shutdown(socket.SHUT_RD)
      self.addCleanup(other.close)
      return mock.Mock(bound=self.dhcp * "10.0.0.5", expires=1e9, next_send=self.now + 1, sock=sock, start=self.dhcp_starts.append)

    for name, value in (("KEYFILE_DIR", str(self.keyfiles)), ("CTRL_PATH", str(self.dir / "wlan0")), ("RUN", self.dir), ("SOCKET", self.dir / "socket"),
                        ("run", self.run_cmd), ("flush", self.flush),
                        ("Dhcp", dhcp), ("start_hotspot", self.start_hotspot), ("stop_hotspot", self.stop_hotspot),
                        ("Path", lambda p: self.dir / Path(p).name if str(p).startswith("/sys/") else Path(p))):
      p = mock.patch.object(networkd, name, value)
      p.start()
      self.addCleanup(p.stop)
    for p in (mock.patch.object(networkd.shutil, "chown"), mock.patch.object(networkd.socket, "if_nameindex", lambda: self.ifaces),
              mock.patch.object(networkd.select, "select", lambda r, w, x, _: real_select(r, w, x, 0)),
              mock.patch.object(networkd.time, "monotonic", lambda: self.now), mock.patch("openpilot.system.ui.lib.wifi_manager.Params", None)):
      p.start()
      self.addCleanup(p.stop)
    self.addCleanup(lambda: self.wpa and self.wpa.stop())
    self.start_networkd()
    self.start_ui()

  def run_cmd(self, *cmd, may_fail=False):
    self.run_calls.append(cmd)
    if cmd[0] == "pkill" and "wpa_supplicant" in cmd and self.wpa is not None:
      self.wpa.stop()
      self.wpa = None
    elif cmd[0] == "wpa_supplicant":
      self.wpa = FakeSupplicant(networkd.CTRL_PATH, self.psks)
    return True

  def start_networkd(self):
    if hasattr(self, "networkd"):
      for s in (self.networkd.server, *self.networkd.clients):
        s.close()
    self.networkd = networkd.Networkd()

  def start_ui(self):
    self.calls: list[tuple] = []
    self.wm = WifiManager()
    self.wm.add_callbacks(need_auth=lambda s: self.calls.append(("need_auth", s)), activated=lambda: self.calls.append(("activated",)),
                          forgotten=lambda s: self.calls.append(("forgotten", s)), disconnected=lambda: self.calls.append(("disconnected",)),
                          networks_updated=lambda n: self.calls.append(("networks_updated",)))
    self.run_for()

  def run_for(self, steps: int = 5, ui: bool = True):
    for _ in range(steps):
      with contextlib.suppress(*self.expected):
        self.networkd.step()
      if ui:
        self.wm.process_callbacks()

  def connect(self, ssid: str, password: str = ""):
    self.wm.connect_to_network(ssid, password or f"password-{ssid}")
    assert self.wm.connecting_to_ssid == ssid  # at once
    self.run_for()

  def files(self) -> dict[str, str]:
    return {networkd.keyfile_ssid(cp): networkd.get_password(cp) for _, cp in networkd.read_keyfiles() if cp is not None}

  @property
  def fake(self) -> FakeSupplicant:
    assert self.wpa is not None
    return self.wpa

  def test_connect_saves(self):
    for _ in range(2):  # the second one takes the place of the first
      self.connect("home")
    assert self.wm.connected_ssid == "home" and self.wm.ipv4_address == "10.0.0.5" and {("activated",), ("networks_updated",)} <= set(self.calls)
    assert self.files() == {"home": "password-home"} and self.wm.is_connection_saved("home")
    self.connect("cafe")
    self.wm.activate_connection("home")
    self.run_for()
    assert self.wm.connected_ssid == "home" and len(self.fake.nets) == 2 and not any("off" in n for n in self.fake.nets.values())
    self.start_networkd()  # the last used one is first after a restart
    self.run_for()
    nets = self.fake.nets
    assert {self.fake.ssid(n) for n in nets} == {"home", "cafe"} and max(nets, key=lambda n: int(nets[n]["priority"])) == next(
      n for n in nets if self.fake.ssid(n) == "home")
    assert not any("off" in n for n in nets.values())

  def test_wrong_password(self):
    self.expected = (KeyError,)
    self.connect("home")
    for i in range(1, 3):  # the second time on the same network too
      self.connect("cafe", "wrong password")
      assert self.calls.count(("need_auth", "cafe")) == i
    assert self.files() == {"home": "password-home"} and list(self.fake.nets) == [0] and "off" not in self.fake.nets[0]
    self.wm.activate_connection("nobody")  # it can't even try that
    self.run_for()
    assert self.calls.count(("need_auth", "cafe")) == 2
    self.connect("cafe", "wrong password")
    self.start_ui()  # this one hasn't asked
    assert ("need_auth", "cafe") not in self.calls

  def test_timeout(self):
    self.connect("home")
    self.dhcp = False
    self.connect("cafe")
    self.calls.clear()
    self.fake.commands.clear()
    self.now += 29
    self.run_for()
    assert self.wm.connecting_to_ssid == "cafe" and ("disconnected",) not in self.calls
    assert not any(c.startswith("SCAN") for c in self.fake.commands)  # it would lose DHCP's packets
    self.now += 2
    self.run_for()
    assert self.wm.connecting_to_ssid is None and ("disconnected",) in self.calls and self.files() == {"home": "password-home"}

  def test_ui_dies(self):  # at any point: networkd finishes by itself
    for steps in range(5):
      self.wm.connect_to_network("home", "password-home")
      self.run_for(steps, ui=False)
      self.wm._disconnect()
      self.run_for(ui=False)
      self.start_ui()
      assert self.wm.connected_ssid == "home" and self.wm.is_connection_saved("home")
      self.wm.forget_connection("home")
      self.run_for()
    assert not self.files()

  def test_forget(self):  # also one that is being joined. The hotspot's password and a damaged file stay
    (self.keyfiles / "damaged.nmconnection").write_text("damaged")
    self.wm.set_tethering_password("new password")
    self.run_for()
    self.connect("home")
    self.connect("cafe")
    self.wm.forget_connection("cafe")
    self.run_for()
    assert ("forgotten", "cafe") in self.calls and self.wm.connected_ssid == "home"
    self.dhcp = False
    self.connect("cafe")
    self.wm.forget_connection("cafe")
    self.wm.forget_connection(HOTSPOT)
    self.run_for()
    assert self.networkd.attempt is None and self.files() == {"home": "password-home", HOTSPOT: "new password"}

  def test_metered(self):
    self.connect("home")
    path = next(self.keyfiles.iterdir())
    os.utime(path, (5, 5))
    self.wm.set_current_network_metered(MeteredType.YES)
    self.run_for()
    assert self.wm.current_network_metered == MeteredType.YES and path.stat().st_mtime == 5  # it isn't used more recently
    self.start_networkd()
    self.run_for()
    assert next(iter(self.fake.nets.values()))["id_str"] == '"1"'  # hardware.py reads it there

  def test_hotspot(self):
    self.expected = (ValueError,)
    self.connect("home")
    self.wm.set_ipv4_forward(True)
    self.wm.set_tethering_active(True)
    assert self.wm.is_tethering_active()  # at once
    self.run_for()
    assert self.wm.connected_ssid == HOTSPOT and self.wm.ipv4_address == networkd.HOTSPOT_IP
    self.start_hotspot.assert_called_once_with(True)
    assert self.wm.networks[0].ssid == HOTSPOT and self.wm.networks[0].is_tethering  # the screens show it in the list
    self.start_ui()  # a UI restart leaves it on
    assert self.wm.is_tethering_active() and not self.wm.is_connection_saved(HOTSPOT)
    self.wm.forget_connection(HOTSPOT)
    self.run_for()
    assert self.wm.is_tethering_active()
    for password in ("short", "new password"):  # a bad one changes nothing
      self.wm.set_tethering_password(password)
      self.run_for()
      expected = password if len(password) >= 8 else networkd.DEFAULT_HOTSPOT_PASSWORD
      assert self.wm.tethering_password == networkd.hotspot_password() == expected and self.wm.connected_ssid == HOTSPOT
      assert networkd.wpa_psk(HOTSPOT, expected) in [n["psk"] for n in self.fake.nets.values()]
    self.wm.set_tethering_active(False)
    self.run_for()
    assert not self.wm.is_tethering_active() and len(self.fake.nets) == 1 and self.networkd.dnsmasq is None

  def test_hotspot_name(self):  # phones know it by that
    with mock.patch("openpilot.system.ui.lib.wifi_manager.Params", lambda: {"DongleId": "0123456789abcdef"}):
      self.start_ui()
    self.wm.set_tethering_active(True)
    self.run_for()
    assert self.wm.connected_ssid == self.fake.ssid(0) == "weedle-0123" and self.scans() == []  # and would lose it during a scan

  def test_hotspot_password_power_cut(self):  # at any point, with the clock behind: the old one or the new one
    for cut in range(6):
      for f in self.keyfiles.iterdir():
        f.unlink()
      for used, password in ((1000, "older password"), (2000, "old password"), (3000, networkd.DEFAULT_HOTSPOT_PASSWORD)):
        networkd.write_keyfile(networkd.new_keyfile(f"weedle-{used}", password, hotspot=True), str(self.keyfiles / f"{used}.nmconnection"), used)
      self.start_networkd()
      self.networkd.step()
      real = {"rename": os.rename, "unlink": os.unlink}
      done: list[str] = []

      def step(name, *args, real=real, done=done, cut=cut):
        if len(done) == cut:
          raise KeyboardInterrupt
        real[name](*args)
        done.append(name)

      with mock.patch.object(networkd.time, "time", return_value=5.), mock.patch.object(networkd.os, "rename", lambda *a, step=step: step("rename", *a)), \
           mock.patch.object(networkd.os, "unlink", lambda *a, step=step: step("unlink", *a)), contextlib.suppress(KeyboardInterrupt):
        self.networkd.do_hotspot_password("weedle", "new password")
      assert networkd.hotspot_password() == ("new password" if done else "old password"), done
    assert done == ["rename", "unlink", "unlink"]

  def test_bad_pick_leaves_the_hotspot_on(self):
    self.expected = (ValueError, KeyError)
    self.wm.set_tethering_active(True)
    self.run_for()
    for pick in (lambda: self.wm.connect_to_network("x" * 33, "password"), lambda: self.wm.activate_connection("nobody"),
                 lambda: self.wm.connect_to_network("home", "x" * 64)):  # only a key may be that long
      pick()
      self.run_for()
      assert self.wm.is_tethering_active() and self.wm.connected_ssid == HOTSPOT and len(self.fake.nets) == 1

  def test_interface_replaced_between_two_polls(self):
    self.ifaces.append((4, "eth0"))
    self.connect("home")
    leases = dict(self.networkd.leases)
    self.ifaces = [(5, "wlan0"), (6, "eth0")]
    self.now += 2
    self.run_for()
    self.connect("home")
    assert self.networkd.leases["eth0"] is not leases["eth0"] and self.networkd.leases["wlan0"] is not leases["wlan0"]

  def test_supplicant_dies(self):
    self.connect("home")
    self.fake.stop()
    self.wpa = None
    self.now += 2
    self.run_calls.clear()
    self.run_for()
    assert [self.fake.ssid(n) for n in self.fake.nets] == ["home"]
    # with the link down, or a driver whose hotspot was killed never starts another one
    assert [c[0] for c in self.run_calls[:3]] == ["pkill", "ip", "wpa_supplicant"] and self.run_calls[1][-1] == "down"

  def test_supplicant_never_starts(self):  # broken hardware: one try a second, and LTE takes over
    with mock.patch.object(networkd, "WpaCtrl", side_effect=OSError):
      self.start_networkd()
      self.run_calls.clear()
      self.run_for(10)
      assert sum(c[0] == "wpa_supplicant" for c in self.run_calls) == 1
    self.flush.assert_called_with("wlan0")

  def test_wlan0_is_down(self):
    (self.dir / "flags").write_text("0x1002\n")
    self.run_for(1)
    assert ("ip", "link", "set", "wlan0", "up") in self.run_calls

  def test_nobody_reads(self):  # for minutes, under the big screen's keyboard: networkd hangs up
    self.connect("home")
    self.connect("cafe", "wrong password")
    for request, done in ((lambda: self.wm.connect_to_network("cafe", "password-cafe"), lambda: self.wm.connected_ssid == "cafe"),
                          (lambda: self.wm.set_tethering_password("new password"), lambda: self.wm.tethering_password == "new password"),
                          (lambda: self.wm.forget_connection("home"), lambda: "home" not in self.files())):
      while self.networkd.clients:
        self.psks[f"{len(self.psks)} {'x' * 28}"] = ""
        self.fake.event("CTRL-EVENT-SCAN-RESULTS ")
        self.run_for(ui=False)
      self.calls.clear()
      request()
      self.run_for()
      assert done() and ("need_auth", "cafe") not in self.calls

  def test_networkd_restarts(self):
    self.connect("home")
    self.start_networkd()
    self.wm.process_callbacks()
    assert self.wm.wifi_state == WifiState()
    self.networkd.step()
    self.fake.current = 0
    self.run_for()
    assert self.wm.connected_ssid == "home"

  def test_two_without_an_address(self):  # not back and forth between them: the third one works
    self.psks["phone"] = "password-phone"
    for ssid in ("phone", "cafe", "home"):
      self.connect(ssid)
    self.dhcp = False
    self.fake.current = None
    self.run_for()
    self.fake.handle("REASSOCIATE")
    self.run_for()
    joined = []
    for _ in range(30):
      assert self.fake.current is not None
      if (ssid := self.fake.ssid(self.fake.current)) not in joined[-1:]:
        joined.append(ssid)
      self.dhcp = "cafe" in joined  # for the next one
      self.now += 5
      self.run_for()
    assert joined == ["home", "cafe", "phone"] and self.wm.connected_ssid == "phone"
    assert not any("off" in n for n in self.fake.nets.values())

  def test_roamed(self):  # maybe to an access point whose router is gone
    self.connect("home")
    lease = self.networkd.leases["wlan0"]
    self.fake.event("CTRL-EVENT-CONNECTED - Connection to 02:00:00:00:00:02 completed")
    self.networkd.last_scan = 0.
    self.fake.commands.clear()
    self.run_for()
    assert self.dhcp_starts == ["10.0.0.5"] and lease.expires == self.now + 45
    assert not any("SCAN" in c for c in self.fake.commands)  # that would lose DHCP's packets
    lease.bound = ""  # and before there was an address: ask here at once
    self.fake.event("CTRL-EVENT-CONNECTED - Connection to 02:00:00:00:00:03 completed")
    self.run_for()
    assert self.dhcp_starts == ["10.0.0.5", ""]

  def test_dhcp_gets_its_packets(self):  # and its next try isn't late
    self.dhcp = False
    self.connect("home")
    sock, server = socket.socketpair()
    self.addCleanup(server.close)
    server.send(b"offer")
    lease = self.networkd.leases["wlan0"] = mock.Mock(sock=sock, bound="", next_send=self.now + 0.3)
    with mock.patch.object(networkd.select, "select", side_effect=networkd.select.select) as select:
      self.networkd.step()
    assert lease.receive.called and lease.step.called and 0.2 < select.call_args.args[3] < 0.4

  def test_ethernet(self):
    self.expected = (OSError,)
    self.ifaces.append((4, "eth0"))
    self.ifaces.append((5, "eth0.100"))  # somebody's VLAN
    self.run_for()
    lease = self.networkd.leases["eth0"]
    self.run_for()
    assert self.networkd.leases == {"eth0": lease}
    (self.dir / "carrier").write_text("0\n")
    self.flush.reset_mock(side_effect=True)
    self.flush.side_effect = [OSError, None]  # its address would stay for good
    self.run_for()
    assert not self.networkd.leases and self.flush.mock_calls == [mock.call("eth0")] * 2
    (self.dir / "carrier").unlink()  # it's down, as at boot
    self.run_for()
    assert ("ip", "link", "set", "eth0", "up") in self.run_calls

  def scans(self) -> list[str]:
    self.fake.commands.clear()
    self.now += 6
    self.run_for()
    return [c for c in self.fake.commands if c.startswith("SCAN")]

  def test_scans(self):
    assert [n.ssid for n in self.wm.networks] == ["cafe", "home"] and self.scans() == ["SCAN"]
    self.connect("home")
    assert self.scans() == ["SCAN TYPE=ONLY"]
    self.wm.set_active(False)
    self.run_for()
    assert self.scans() == []
    self.start_networkd()
    self.run_for()
    assert self.scans() == []
    self.connect("home")
    self.wm.set_active(True)
    self.run_for()
    assert self.scans() == ["SCAN TYPE=ONLY"]
    self.wm._disconnect()  # it died with the page open
    self.run_for(ui=False)
    self.fake.commands.clear()
    self.now += 6
    self.run_for(ui=False)
    assert not self.fake.commands

  def test_scan_results(self):
    wpa2 = "[WPA2-PSK-CCMP][ESS]"
    results = [["0", "-90", wpa2, "x"], ["1", "-40", wpa2, "x"], ["4", "-80", wpa2, "x"], ["2", "-100", "[ESS]", "open"], ["3", "-50", "[ESS]", "\0\0"]]
    nets = {n.ssid: (n.strength, n.security_type) for n in parse_scan_results(results, None)}
    assert nets == {"x": (100, SecurityType.WPA), "open": (0, SecurityType.OPEN)}
    both = [["0", "-39", "[RSN-SAE-CCMP][ESS]", "x"], ["1", "-26", wpa2, "x"]]  # both at 100
    assert all(parse_scan_results(b, None)[0].security_type == SecurityType.WPA for b in (both, both[::-1]))
    assert parse_scan_results([], HOTSPOT) == [Network(HOTSPOT, 100, SecurityType.WPA, True)]  # with a lock
    for flags, expected in (("[WPA2-EAP-CCMP][ESS]", SecurityType.UNSUPPORTED), ("[RSN-SAE-CCMP][ESS]", SecurityType.UNSUPPORTED),
                            ("[RSN-PSK+SAE-CCMP][ESS]", SecurityType.WPA),
                            ("[RSN-SAE+PSK-SHA256-CCMP][ESS]", SecurityType.WPA), ("[WPA2-FT/PSK-CCMP][ESS]", SecurityType.UNSUPPORTED),
                            ("[WPA2-PSK+FT/PSK-CCMP][ESS]", SecurityType.WPA), ("[OWE-TRANS-OPEN][ESS]", SecurityType.OPEN),
                            ("[RSN-OWE-CCMP][OWE-TRANS][ESS]", SecurityType.UNSUPPORTED), ("[WEP][ESS]", SecurityType.UNSUPPORTED),
                            ("[WPS][ESS]", SecurityType.OPEN)):
      assert get_security_type(flags) == expected, re.escape(flags)


class TestMain(OpenpilotTestCase):
  def test_openpilots_own(self):  # in a scope, so it stays when openpilot stops
    with mock.patch.object(networkd.os, "getuid", return_value=1000), mock.patch.object(networkd.os, "execvp", side_effect=SystemExit) as run:
      self.assertRaises(SystemExit, networkd.main)
    cmd = run.call_args.args[1]
    assert cmd[:3] == ["sudo", "systemd-run", "--scope"] and "After=wifi.service" in cmd and cmd[-1] == "openpilot"

  def test_goes_on_waits_and_restarts(self):
    with tempfile.TemporaryDirectory() as d:
      code = f"""if 1:
        import sys; from pathlib import Path; from unittest import mock; from openpilot.system import networkd as n
        n.RUN, n.os.getuid, n.logging.handlers.SysLogHandler = Path("{d}"), lambda: 0, lambda _: n.logging.NullHandler()
        n.take_from_networkmanager = Path("{d}/up").touch
        n.Networkd = lambda: mock.Mock(step=mock.Mock(side_effect=[KeyError, SystemExit(3)]))
        n.main()"""
      cmd = [networkd.sys.executable, "-c", code]
      assert networkd.subprocess.run([*cmd, "openpilot"]).returncode == 3  # so the launch script starts it again
      Path(d, "up").unlink()
      with open(f"{d}/lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = networkd.subprocess.Popen(cmd)  # AGNOS's
        self.addCleanup(p.kill)
        self.assertRaises(networkd.subprocess.TimeoutExpired, p.wait, 1)
        assert not Path(d, "up").exists()
      assert p.wait(10) == 3 and Path(d, "up").exists()

  def test_same_code_waits_and_other_code_replaces(self):
    code = Path(networkd.__file__).read_text().replace("os.getuid() != 0", "False").replace('[logging.handlers.SysLogHandler("/dev/log")]', "[]")
    for change in ("", "# another version\n"):
      with self.subTest(change), tempfile.TemporaryDirectory() as d:
        started = [Path(d, "0"), Path(d, "1")]
        procs = []
        for i, extra in enumerate(("", change)):
          script = Path(d, f"{i}.py")
          script.write_text(code.replace('Path("/run/networkd")', f'Path("{d}")').replace(
            "  take_from_networkmanager()", f'  Path("{d}", sys.argv[1]).touch(); time.sleep(60)') + extra)
          procs.append(networkd.subprocess.Popen([networkd.sys.executable, script, str(i)]))
          self.addCleanup(procs[-1].kill)
          self.wait_for(started[i], 5 if i == 0 or change else 0.5)
        assert started[0].exists() and started[1].exists() == bool(change)
        if change:
          assert procs[0].wait(5) == 0  # so its launch script doesn't start it again
        else:
          os.kill(int(Path(d, "lock").read_text().split()[0]), signal.SIGKILL)
          self.wait_for(started[1], 5)
          assert started[1].exists()
        os.kill(int(Path(d, "lock").read_text().split()[0]), signal.SIGKILL)

  @staticmethod
  def wait_for(path: Path, seconds: float):
    end = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < end:
      time.sleep(0.02)
