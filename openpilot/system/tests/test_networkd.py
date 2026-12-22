import contextlib
import os
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.system import networkd
from openpilot.system.ui.lib.wifi_manager import MeteredType, SecurityType, WifiManager, WifiState, get_security_type


class NetworkdTestCase(OpenpilotTestCase):
  def setup_method(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.dir = Path(d.name)
    self.now = 1000.
    self.run_cmd = self.patch("run", mock.Mock(return_value=True))
    self.patch("KEYFILE_DIR", d.name)
    self.patch("time.monotonic", lambda: self.now)

  def patch(self, name: str, value):
    p = mock.patch(f"openpilot.system.networkd.{name}", value)
    self.addCleanup(p.stop)
    return p.start()

  def saved(self) -> dict[str, str]:
    return {networkd.keyfile_ssid(cp): networkd.get_password(cp) for _, cp in networkd.read_keyfiles() if cp is not None}

  def save(self, ssid: str, password: str, hotspot: bool = False, used: int | None = None) -> Path:
    path = self.dir / f"{len(list(self.dir.iterdir()))}.nmconnection"
    networkd.write_keyfile(networkd.new_keyfile(ssid, password, hotspot=hotspot), str(path), used)
    return path


class TestKeyfiles(NetworkdTestCase):
  def test_round_trip(self):
    networks = {"home": "hunter2hunter2", "someone’s iPhone": " a b\\s;#\"' ", "123;": "0" * 64, "open": ""}
    for ssid, password in networks.items():
      self.save(ssid, password)
    assert self.saved() == networks

  def test_networkmanagers(self):
    (self.dir / "a.nmconnection").write_text(
      "[connection]\ntype=802-11-wireless\n[802-11-wireless]\nssid=\\sa\\\\;b \n[802-11-wireless-security]\npsk=password\n")
    (self.dir / "b.nmconnection").write_text("[connection]\ntype=wifi\n[wifi]\nssid=work\n[wifi-security]\nkey-mgmt=wpa-eap\n")  # not supported
    assert self.saved() == {" a;b ": "password"}

  def test_cut_off_anywhere(self):  # a WPA network never becomes an open one, and the hotspot never gets the password everyone knows
    assert networkd.hotspot_password() == networkd.DEFAULT_HOTSPOT_PASSWORD
    for hotspot in (False, True):
      path = self.save("home", "password", hotspot)
      data = path.read_bytes()
      for end in range(data.index(b"[ipv4]")):
        path.write_bytes(data[:end])
        assert "" not in self.saved().values()
        if hotspot:
          password = networkd.hotspot_password()
          assert password != networkd.DEFAULT_HOTSPOT_PASSWORD and networkd.hotspot_password() == password  # the same after a restart
          (self.dir / "hotspot.nmconnection").unlink(missing_ok=True)
      path.unlink()

  def test_import_from_netplan(self):
    name = "NM-0b0e8f7e-0000-0000-0000-000000000000"
    (self.dir / "run").mkdir()
    (self.dir / f"90-{name}.yaml").touch()
    (self.dir / "run" / f"netplan-{name}-home.nmconnection").write_text(
      "[connection]\ntype=wifi\n[ipv4]\nmethod=auto\n[wifi]\nssid=home\n[wifi-security]\npsk=password\n")
    self.patch("NETPLAN", self.dir)
    self.patch("NETPLAN_KEYFILES", self.dir / "run")
    networkd.take_from_networkmanager()
    assert self.saved() == {"home": "password"} and not any(self.dir.glob("*.yaml")) and not any((self.dir / "run").iterdir())


class TestDhcp(NetworkdTestCase):
  def setup_method(self):
    super().openpilot_setup_method()
    self.sent: list[bytes] = []
    self.flush, self.set_dns = self.patch("flush", mock.Mock()), self.patch("set_dns", mock.Mock())
    self.dhcp = networkd.Dhcp.__new__(networkd.Dhcp)
    self.dhcp.iface, self.dhcp.metric, self.dhcp.mac, self.dhcp.bound, self.dhcp.expires = "wlan0", "600", bytes([2, 0, 0, 0, 0, 0]), "", 0.
    self.dhcp.sock = self.sock = mock.Mock(sendto=lambda p, _: self.sent.append(p))

  def wait(self, seconds: float):
    for _ in range(int(seconds * 10)):
      self.now += 0.1
      self.dhcp.step()

  def asks(self) -> int:
    return self.sent[-1][20 + 8 + 240 + 2]

  def reply(self, kind: int, server: int = 1, xid: bytes = b"") -> bytes:
    options = {53: bytes([kind]), 54: bytes([10, 0, 0, server]), 51: struct.pack("!I", 100), 1: b"\xff\xff\xff\0", 3: b"\x0a\0\0\1", 6: b"\x0a\0\0\1"}
    p = struct.pack("!B8xB12xH4x4x4s8x4s8x6s202x4s", 0x45, 17, 68, xid or self.dhcp.xid, bytes([10, 0, 0, 5]), self.dhcp.mac, b"\x63\x82\x53\x63") + \
        b"".join(bytes([k, len(v)]) + v for k, v in options.items()) + b"\xff"
    self.sock.recvfrom.return_value = (p, ("wlan0", 0x0800, 0, 1, bytes(6)))
    self.dhcp.receive()
    self.dhcp.step()
    return p

  def test_lease(self):
    self.dhcp.start("")
    self.wait(0.1)
    assert self.asks() == networkd.DISCOVER and sum(struct.unpack("!10H", self.sent[0][:20])) % 0xffff == 0
    self.reply(networkd.OFFER, xid=b"else")  # somebody else's
    assert self.asks() == networkd.DISCOVER
    self.reply(networkd.OFFER)
    assert self.asks() == networkd.REQUEST
    self.reply(networkd.NAK, server=2)  # another router didn't offer that
    self.reply(networkd.ACK)
    assert self.dhcp.bound == "10.0.0.5"
    self.run_cmd.assert_any_call("ip", "addr", "replace", "10.0.0.5/24", "broadcast", "+", "dev", "wlan0", "noprefixroute")
    self.run_cmd.assert_any_call("ip", "route", "replace", "default", "via", "10.0.0.1", "dev", "wlan0", "src", "10.0.0.5", "metric", "600", "onlink")
    self.set_dns.assert_called_with("wlan0", ["10.0.0.1"])
    sent = len(self.sent)
    self.wait(49)
    assert len(self.sent) == sent
    self.wait(1.5)
    assert self.asks() == networkd.REQUEST and len(self.sent) > sent and self.flush.call_count == 0
    self.wait(50)
    assert self.asks() == networkd.DISCOVER and self.flush.called

  def test_known_address(self):
    for answer in (networkd.ACK, networkd.NAK, None):
      self.dhcp.start("10.0.0.5")
      self.wait(0.1)
      assert self.asks() == networkd.REQUEST
      if answer is not None:
        self.reply(answer)
      self.wait(2)
      assert self.dhcp.bound == ("10.0.0.5" if answer == networkd.ACK else "") and (self.asks() == networkd.DISCOVER) == (answer != networkd.ACK)
      self.dhcp.bound = ""

  def test_filter(self):  # in the kernel: only our packets wake us
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    b.setblocking(False)
    networkd.attach_filter(b, self.dhcp.mac)
    self.dhcp.start("")
    offer = self.reply(networkd.OFFER)
    for wrong in (None, 9, 23, 20 + 8 + 28, 20 + 8 + 33):  # protocol, port, MAC
      p = bytes(byte ^ (i == wrong) for i, byte in enumerate(offer))
      got = b""
      with contextlib.suppress(PermissionError, BlockingIOError):
        a.send(p)
        got = b.recv(2048)
      assert got == (p if wrong is None else b""), wrong


class FakeWpa(networkd.WpaCtrl):
  """wpa_supplicant. It joins the enabled network with the highest priority and the right key"""
  def __init__(self, psks: dict[str, str]):
    self.unread, self.psks, self.commands, self.dead = [], psks, [], False
    self.nets: dict[str, dict[str, str]] = {}
    self.current: str | None = None
    self.sock = socket.socketpair()[0]

  def name(self, nid: str) -> str:
    return bytes.fromhex(self.nets[nid]["ssid"]).decode()

  def join(self):
    good = [n for n, net in self.nets.items() if "off" not in net and (net.get("mode") == "2" or net.get("psk") == self.psks.get(self.name(n)))]
    self.current = max(good, key=lambda n: int(self.nets[n].get("priority", 0)), default=None)

  def request(self, cmd: str) -> str:
    if self.dead:
      raise OSError
    self.commands.append(cmd)
    name, nid, key, value = (cmd.split(" ", 3) + [""] * 3)[:4]
    if name == "STATUS" and self.current is not None:
      net = self.nets[self.current]
      return f"wpa_state=COMPLETED\nid={self.current}\nssid={self.name(self.current)}\nid_str={net.get('id_str', '').strip(chr(34))}\n" + \
             f"mode={'AP' if 'mode' in net else 'station'}"
    elif name == "BSS":
      return "\n".join(f"id={i}\n" + ("level=-50\nflags=[WPA2-PSK-CCMP]\nssid=" + s) * (key != "MASK=0x1") for i, s in enumerate(self.psks))
    elif name == "ADD_NETWORK":
      nid = str(max(map(int, self.nets), default=-1) + 1)
      self.nets[nid] = {"off": "1"}
      return nid
    elif name == "SET_NETWORK":
      self.nets[nid][key] = value
    elif name == "REMOVE_NETWORK":
      del self.nets[nid]
      self.current = None if self.current == nid else self.current
    elif name == "DISABLE_NETWORK":
      self.nets[nid]["off"], self.current = "1", None
    elif name in ("ENABLE_NETWORK", "SELECT_NETWORK"):
      for n, net in self.nets.items():
        net.pop("off", None) if nid in ("all", n) else net.update(off="1")
      if name == "SELECT_NETWORK" or self.current is None:
        self.join()
      if name == "SELECT_NETWORK" and self.current is None:
        self.unread.append(f'CTRL-EVENT-SSID-TEMP-DISABLED id={nid} ssid="" auth_failures=1 duration=10 reason=WRONG_KEY')
    elif name == "REASSOCIATE":
      self.join()
    return "OK"


class TestWifi(NetworkdTestCase):
  """WifiManager and networkd together. The kernel, wpa_supplicant and DHCP are fake"""
  def setup_method(self):
    super().openpilot_setup_method()
    self.psks = {ssid: networkd.wpa_psk(ssid, "password") for ssid in ("home", "cafe")}
    self.no_dhcp: tuple[str, ...] = ()
    self.dhcp_start = mock.Mock()
    self.ifaces = [(3, "wlan0")]
    (self.dir / "flags").write_text("0x1003\n")
    (self.dir / "carrier").write_text("1\n")
    self.stop_hotspot, self.start_hotspot = mock.Mock(), mock.Mock(return_value=mock.Mock(poll=lambda: None))
    real_select = select.select
    for name, value in (("RUN", self.dir), ("SOCKET", self.dir / "socket"), ("WpaCtrl", lambda: FakeWpa(self.psks)), ("Dhcp", self.dhcp),
                        ("flush", mock.Mock()), ("stop_hotspot", self.stop_hotspot), ("start_hotspot", self.start_hotspot), ("shutil.chown", mock.Mock()),
                        ("Path", lambda p: self.dir / Path(p).name if str(p).startswith("/sys/") else Path(p)),
                        ("socket.if_nameindex", lambda: self.ifaces), ("select.select", lambda r, w, x, _: real_select(r, w, x, 0))):
      self.patch(name, value)
    self.start_networkd()
    self.start_ui()

  def dhcp(self, iface: str, ip: str):
    bound = "" if iface == "wlan0" and self.wpa.name(self.wpa.current) in self.no_dhcp else "10.0.0.5"
    return mock.Mock(start=self.dhcp_start, bound=bound, expires=1e9, next_send=1e9, sock=socket.socketpair()[0])

  @property
  def wpa(self):
    return self.networkd.ctrl

  def start_networkd(self):
    if hasattr(self, "networkd"):
      for s in (self.networkd.server, *self.networkd.clients):
        s.close()
    self.networkd = networkd.Networkd()

  def start_ui(self):
    self.calls: list[tuple] = []
    with mock.patch("openpilot.system.ui.lib.wifi_manager.Params", lambda: {"DongleId": "0123456789abcdef"}):
      self.wm = WifiManager()
    self.wm.add_callbacks(**{name: lambda *args, name=name: self.calls.append((name, *args))
                             for name in ("need_auth", "activated", "forgotten", "disconnected")})
    self.steps()

  def steps(self, seconds: float = 0):
    self.now += seconds
    for _ in range(5):
      with contextlib.suppress(KeyError, ValueError):  # main() goes on after a bad request
        self.networkd.step()
      self.wm.process_callbacks()

  def connect(self, ssid: str, password: str = "password"):
    self.wm.connect_to_network(ssid, password)
    assert self.wm.connecting_to_ssid == ssid  # at once
    self.steps()

  def test_connect(self):
    for ssid in ("home", "cafe", "home"):  # the last one takes the place of the first
      self.connect(ssid)
      assert self.wm.connected_ssid == ssid and self.wm.ipv4_address == "10.0.0.5" and ("activated",) in self.calls
    assert self.saved() == self.saved() | {"home": "password", "cafe": "password"} and len(self.wpa.nets) == 2
    self.wm.activate_connection("cafe")
    self.steps()
    self.start_networkd()
    self.wm.process_callbacks()
    assert self.wm.wifi_state == WifiState()
    self.steps()
    assert self.wm.connected_ssid == "cafe"  # the last used one
    self.wm.forget_connection("cafe")
    self.steps()
    assert self.wm.connected_ssid == "home" and ("forgotten", "cafe") in self.calls and self.saved() == {"home": "password"}

  def test_failed_picks(self):
    self.connect("home")
    self.connect("cafe", "wrong password")
    assert self.calls.count(("need_auth", "cafe")) == 1 and self.wm.connected_ssid == "home"
    self.no_dhcp = ("cafe",)
    self.connect("cafe")
    self.steps(29)
    assert self.wm.connecting_to_ssid == "cafe"
    self.steps(2)
    assert self.wm.connecting_to_ssid is None and ("disconnected",) in self.calls
    self.steps()
    for pick in (lambda: self.wm.connect_to_network("home", "short"), lambda: self.wm.activate_connection("nobody")):
      pick()
      self.steps()
      assert self.wm.connected_ssid == "home"
    assert self.saved() == {"home": "password"} and len(self.wpa.nets) == 1 and self.calls.count(("need_auth", "cafe")) == 1

  def test_no_address(self):  # it tries the next one
    for ssid in ("cafe", "home"):
      self.connect(ssid)
    self.no_dhcp = ("home",)
    self.start_networkd()
    self.steps()
    assert self.wm.connecting_to_ssid == "home"
    self.steps(46)
    assert self.wm.connected_ssid == "cafe"
    self.steps(16)
    assert not any("off" in net for net in self.wpa.nets.values())

  def test_hotspot(self):
    self.connect("home")
    self.wm.set_ipv4_forward(True)
    self.wm.set_tethering_active(True)
    self.steps()
    self.start_hotspot.assert_called_once_with(True)
    self.start_ui()  # a UI restart leaves it on
    for password, expected in (("short", networkd.DEFAULT_HOTSPOT_PASSWORD), ("new password", "new password")):
      self.wm.set_tethering_password(password)
      self.steps()
      assert self.wm.connected_ssid == "weedle-0123" and self.wm.ipv4_address == networkd.HOTSPOT_IP
      assert self.wm.tethering_password == networkd.hotspot_password() == expected
      assert self.wpa.nets[self.wpa.current]["psk"] == networkd.wpa_psk("weedle-0123", expected)
    self.wm.forget_connection("weedle-0123")  # not the password
    self.wm.set_tethering_active(False)
    self.steps()
    assert networkd.hotspot_password() == "new password" and self.stop_hotspot.called
    assert not self.wm.is_tethering_active() and self.wm.connected_ssid == "home" and len(self.wpa.nets) == 1

  def test_hotspot_password_power_cut(self):  # at any point, with the clock behind: the old one or the new one
    disk, rename, unlink = mock.Mock(), os.rename, os.unlink
    for cut in range(4):
      for path in self.dir.glob("*.nmconnection"):
        path.unlink()
      for used, password in ((1000, "older password"), (2000, "old password"), (3000, networkd.DEFAULT_HOTSPOT_PASSWORD)):
        self.save(f"weedle-{used}", password, hotspot=True, used=used)
      disk.side_effect = [mock.DEFAULT] * cut + [KeyboardInterrupt]
      with mock.patch("os.rename", lambda *a: (disk(), rename(*a))), mock.patch("os.unlink", lambda *a: (disk(), unlink(*a))), \
           mock.patch("time.time", return_value=5.), contextlib.suppress(KeyboardInterrupt):
        self.networkd.do_hotspot_password("weedle", "new password")
      assert networkd.hotspot_password() == ("new password" if cut else "old password"), cut

  def test_metered(self):
    self.connect("home")
    self.wm.set_current_network_metered(MeteredType.YES)
    self.steps()
    self.start_networkd()
    self.steps()
    assert self.wm.current_network_metered == MeteredType.YES and self.wpa.nets["0"]["id_str"] == '"1"'  # hardware.py reads it there

  def test_scans(self):
    def scans():
      self.wpa.commands.clear()
      self.steps(6)
      return [c for c in self.wpa.commands if c.startswith("SCAN")]
    assert {n.ssid for n in self.wm.networks} == {"home", "cafe"} and scans() == ["SCAN"]
    self.connect("home")
    assert scans() == ["SCAN TYPE=ONLY"]
    self.wm.set_active(False)
    self.steps()
    assert scans() == []
    self.wm.set_active(True)
    self.wm.set_tethering_active(True)
    self.steps()
    assert scans() == []  # phones would lose it

  def test_security_types(self):
    for flags, expected in (("[WPA2-PSK-CCMP][ESS]", SecurityType.WPA), ("[RSN-PSK+SAE-CCMP]", SecurityType.WPA), ("[ESS]", SecurityType.OPEN),
                            ("[RSN-SAE-CCMP]", SecurityType.UNSUPPORTED), ("[WPA2-EAP-CCMP]", SecurityType.UNSUPPORTED), ("[WEP]", SecurityType.UNSUPPORTED)):
      assert get_security_type(flags) == expected, flags

  def test_supplicant_dies(self):
    self.connect("home")
    self.wpa.dead = True
    self.run_cmd.reset_mock()
    self.steps(2)
    assert not self.wpa.dead and self.wm.connected_ssid == "home"
    # with the link down, or a driver whose hotspot was killed never starts another one
    assert [c.args[0] for c in self.run_cmd.mock_calls] == ["pkill", "ip", "wpa_supplicant"]

  def test_roamed(self):  # is the address still ours there?
    self.connect("home")
    self.wpa.unread.append("CTRL-EVENT-CONNECTED - Connection to 02:00:00:00:00:02 completed")
    self.steps()
    self.dhcp_start.assert_called_once_with("10.0.0.5")
    assert self.networkd.leases["wlan0"].expires == self.now + 45

  def test_ethernet(self):
    self.ifaces.append((4, "eth0"))
    self.steps()
    assert self.networkd.leases.keys() == {"eth0"}
    (self.dir / "carrier").write_text("0\n")
    self.steps()
    assert not self.networkd.leases


class TestSystem(NetworkdTestCase):
  def test_hotspot_needs_the_firewall(self):
    popen = self.patch("subprocess.Popen", mock.Mock())
    forward = mock.call("sysctl", "net.ipv4.ip_forward=1")
    for broken in ("nat", "filter", None):
      self.run_cmd.side_effect = lambda *cmd, broken=broken, **_: not (broken in cmd and "-A" in cmd)
      networkd.start_hotspot(share=True)
      assert popen.called == (forward in self.run_cmd.mock_calls) == (broken is None)
    self.run_cmd.reset_mock()
    networkd.stop_hotspot()
    commands = [" ".join(c.args) for c in self.run_cmd.mock_calls]
    assert commands[0] == "sysctl net.ipv4.ip_forward=0" and sum(" -D " in c for c in commands) == len(networkd.HOTSPOT_RULES)

  def test_control_socket(self):
    self.patch("CTRL_PATH", str(self.dir / "wlan0"))
    server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    server.bind(networkd.CTRL_PATH)

    def serve():
      for replies in (["OK\n"], ["<3>CTRL-EVENT-CONNECTED ", "id=3\n"], ["id=3\nlevel=-50\nflags=[ESS]\nssid=a\\xe2\\x80\\x99\\\\x41\n"], ["FAIL\n"]):
        _, addr = server.recvfrom(4096)
        for reply in replies:
          server.sendto(reply.encode(), addr)
    threading.Thread(target=serve, daemon=True).start()
    ctrl = networkd.WpaCtrl()
    assert ctrl.scan_results() == [("3", "-50", "[ESS]", "a’\\x41")] and ctrl.unread == ["CTRL-EVENT-CONNECTED "]
    self.assertRaises(ValueError, ctrl.ok, "SAVE")

  def test_dns(self):  # Ethernet's, Wi-Fi's, or cellular's from systemd-resolved
    self.patch("_dns", {})
    self.patch("RESOLV_CONF", self.dir / "resolv.conf")
    for iface, servers, used in (("wlan0", ["1.1.1.1"], "1.1.1.1"), ("eth0", ["2.2.2.2"], "2.2.2.2"), ("eth0", [], "1.1.1.1"), ("wlan0", [], "127.0.0.53")):
      networkd.set_dns(iface, servers)
      assert networkd.RESOLV_CONF.read_text().split()[1] == used

  @staticmethod
  def kill(p: subprocess.Popen):  # and its fork
    with contextlib.suppress(ProcessLookupError):
      os.killpg(p.pid, signal.SIGKILL)
    p.communicate()

  def test_one_at_a_time(self):  # also when what sudo started is gone
    code = Path(networkd.__file__).read_text()
    for old, new in (("os.getuid() != 0", "False"), ('[logging.handlers.SysLogHandler("/dev/log")]', "[]"), ('Path("/run/networkd")', f'Path("{self.dir}")'),
                     ("  take_from_networkmanager()", "  (RUN / str(os.getpid())).touch(); time.sleep(60)")):
      assert old in code
      code = code.replace(old, new)
    (self.dir / "networkd.py").write_text(code)

    def running(n: int) -> list[int]:
      end = time.monotonic() + 5
      while len(pids := [int(p.name) for p in self.dir.iterdir() if p.name.isdigit()]) < n and time.monotonic() < end:
        time.sleep(0.02)
      return pids

    for n in (1, 2):
      p = subprocess.Popen([sys.executable, self.dir / "networkd.py"], start_new_session=True)
      self.addCleanup(self.kill, p)
      if n == 1:
        pid, = running(1)
        p.terminate()
        p.wait(5)
    time.sleep(0.5)
    assert running(1) == [pid]
    os.kill(pid, signal.SIGKILL)
    assert len(running(2)) == 2
