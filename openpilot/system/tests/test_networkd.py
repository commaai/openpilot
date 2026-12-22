import configparser
import re
import socket
import struct
import tempfile
import time
from pathlib import Path
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.system import networkd


class TestKeyfiles(OpenpilotTestCase):
  def test_round_trip(self):
    for ssid, password in (("home", "hunter2hunter2"), ("someone’s iPhone", " a b\\s;#\"' "), ("123;", "0" * 64), ("open", "")):
      with tempfile.NamedTemporaryFile("w+") as f:
        networkd.new_keyfile(ssid, password).write(f, space_around_delimiters=False)
        f.seek(0)
        cp = configparser.ConfigParser(interpolation=None, strict=False)
        cp.read_file(f)
      assert (networkd.keyfile_ssid(cp), networkd.get_password(cp)) == (ssid, password)

  def test_reads_networkmanagers(self):
    cp = configparser.ConfigParser(interpolation=None)
    for value, ssid in (("home", "home"), ("226;128;153;", "’"), (r"\sa\\;b", " a;b")):
      cp.read_string(f"[wifi]\nssid={value}\n")
      assert networkd.keyfile_ssid(cp) == ssid

  def test_decode_ssid(self):
    assert networkd.decode_ssid(r"a\xe2\x80\x99\\x41\"") == "a’\\x41\""

  def test_psk(self):  # IEEE 802.11i, annex H.4
    assert networkd.wpa_psk("IEEE", "password") == "f42c6fc52df0ebef9ebb4b90b38a5f902e83fe1b135a70e23aed762e9710a12e"
    assert networkd.wpa_psk("IEEE", "0aF" * 21 + "0") == "0aF" * 21 + "0"  # the key itself


class TestKeyfileDir(OpenpilotTestCase):
  def setup_method(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.dir = Path(d.name)
    p = mock.patch.object(networkd, "KEYFILE_DIR", d.name)
    p.start()
    self.addCleanup(p.stop)

  def saved(self, *keyfiles: bytes) -> dict[str, str]:
    """name: password of the client networks"""
    for i, data in enumerate(keyfiles):
      (self.dir / f"{i}.nmconnection").write_bytes(data)
    return {networkd.keyfile_ssid(cp): networkd.get_password(cp) for _, cp in networkd.read_keyfiles() if cp is not None and not networkd.is_hotspot(cp)}

  def test_bad_ones_are_skipped(self):
    good = b"[connection]\ntype=wifi\n[wifi]\nssid=home\n[wifi-security]\npsk=password\n"
    assert self.saved(good, good.replace(b"home", b"x" * 33), good.replace(b"psk=password", b"key-mgmt=wpa-eap"), b"not a keyfile", b"", bytes(100),
                      b"\xff") == {"home": "password"}
    (self.dir / "dead.nmconnection").symlink_to("/nowhere")
    (self.dir / "1.nmconnection").chmod(0)
    assert self.saved() == {"home": "password"}

  def test_skipped_ones_are_logged(self):
    self.saved(b"[connection]\ntype=wifi\n[wifi]\nssid=work\n[wifi-security]\nkey-mgmt=wpa-eap\n[ipv4]\nmethod=auto\n",
               b"[connection]\ntype=gsm\n[ipv4]\nmethod=auto\n", b"")
    with self.assertLogs(networkd.log) as logs:
      networkd.read_keyfiles()
    assert [line.split("/")[-1].split(".")[0] for line in logs.output] == ["0", "2"]

  def test_wpa_never_becomes_open(self):
    path = self.dir / "0.nmconnection"
    networkd.write_keyfile(networkd.new_keyfile("home", "password"), str(path))
    assert path.stat().st_mode & 0o777 == 0o600 and list(self.dir.iterdir()) == [path]
    data = path.read_bytes()
    for end in range(len(data)):  # cut off anywhere
      assert "" not in self.saved(data[:end]).values()
    assert self.saved(data) == {"home": "password"}
    assert self.saved(data.replace(b"psk=password", b"psk=")) == {}

  def test_long_names(self):  # NetworkManager reads them too
    for hotspot in (False, True):
      path = self.dir / "0.nmconnection"
      networkd.write_keyfile(networkd.new_keyfile("home", "password", hotspot=hotspot), str(path))
      data = path.read_bytes().replace(b"[wifi", b"[802-11-wireless").replace(b"type=wifi", b"type=802-11-wireless")
      assert self.saved(data) == ({} if hotspot else {"home": "password"})
    assert networkd.hotspot_password() == "password"

  def test_trailing_spaces(self):  # as NetworkManager writes them
    assert self.saved(b"[connection]\ntype=wifi\n[wifi]\nssid=home \n[wifi-security]\npsk=\\s password  \n") == {"home ": "  password  "}

  def test_many_spaces(self):
    start = time.monotonic()
    assert self.saved(b"[wifi]\nssid=" + b" " * 20000 + b"x\n") == {} and time.monotonic() - start < 1

  def test_open(self):
    networkd.write_keyfile(networkd.new_keyfile("home", ""), str(self.dir / "0.nmconnection"))
    assert self.saved() == {"home": ""} and networkd.client_settings("home", "", False)["key_mgmt"] == "NONE"

  def hotspot(self, name: str, password: str, used: int):
    networkd.write_keyfile(networkd.new_keyfile(name, password, hotspot=True), str(self.dir / f"{name}.nmconnection"), used)

  def test_hotspot_password(self):  # the default only if there was never another
    default = networkd.DEFAULT_HOTSPOT_PASSWORD
    assert networkd.hotspot_password() == default
    self.hotspot("weedle-0123", default, 1)
    assert networkd.hotspot_password() == default
    self.hotspot("weedle-4567", "password", 2)
    self.hotspot("weedle-89ab", "new password", 3)  # the name has the DongleId
    self.hotspot("weedle", default, 4)
    assert networkd.hotspot_password() == "new password"

  def test_damaged_hotspot_file(self):  # not the default, which everyone knows
    path, default = self.dir / "a.nmconnection", networkd.DEFAULT_HOTSPOT_PASSWORD
    networkd.write_keyfile(networkd.new_keyfile("weedle", "password", hotspot=True), str(path))
    data = path.read_bytes()
    for bad in [data[:end] for end in range(data.index(b"[ipv4]") + 1)] + \
               [bytes(len(data)), b"\xff" + data, b"what\n" + data, data.replace(b"[wifi]", b"[wi"), data.replace(b"mode=ap", b"mode"),
                data.replace(b"psk=password", b"psk="), data.replace(b"ssid=", b"sid=")]:
      for p in self.dir.iterdir():
        p.unlink()
      path.write_bytes(bad)
      password = networkd.hotspot_password()
      assert password != default and networkd.hotspot_password() == password, bad  # the same one after a restart
    with mock.patch.object(networkd, "write_keyfile", side_effect=OSError):  # /data is full
      for p in self.dir.iterdir():
        p.unlink()
      path.touch()
      assert networkd.hotspot_password() != default
    for p in self.dir.iterdir():
      p.unlink()
    lte = b"[connection]\ntype=gsm\n[gsm]\napn=\n[ipv4]\nmethod=auto\n"
    eap = b"[connection]\ntype=wifi\n[wifi]\nmode=infrastructure\nssid=work\n[wifi-security]\nkey-mgmt=wpa-eap\n[ipv4]\nmethod=auto\n"
    for other in (lte, eap, eap[:-30]):
      path.write_bytes(other)
      assert networkd.hotspot_password() == default, other

  def test_import_from_netplan(self):  # it writes [ipv4] first. We need it last
    (self.dir / "netplan").mkdir()
    netplan = self.dir / "netplan" / "netplan-NM-0b0e8f7e-0000-0000-0000-000000000000-home.nmconnection"
    netplan.write_text("[connection]\ntype=wifi\n[ipv4]\nmethod=auto\n[wifi]\nssid=home \nmode=infrastructure\n[wifi-security]\npsk=password\n")
    yaml = self.dir / "90-NM-0b0e8f7e-0000-0000-0000-000000000000.yaml"
    yaml.touch()
    with mock.patch.object(networkd, "NETPLAN", self.dir), mock.patch.object(networkd, "NETPLAN_KEYFILES", netplan.parent), \
         mock.patch.object(networkd, "run"):
      networkd.take_from_networkmanager()
    data = (self.dir / netplan.name).read_text()
    assert not yaml.exists()  # or it's back after it was forgotten
    assert not netplan.exists() and self.saved() == {"home ": "password"} and data.index("[ipv4]") > data.index("[wifi-security]")

  def test_cut_off_import(self):  # the original stays
    (self.dir / "netplan").mkdir()
    netplan = self.dir / "netplan" / "netplan-NM-0b0e8f7e-0000-0000-0000-000000000000-home.nmconnection"
    for data in ("", "[connection]\ntype=wifi\n"):
      netplan.write_text(data)
      with mock.patch.object(networkd, "NETPLAN", self.dir / "none"), mock.patch.object(networkd, "NETPLAN_KEYFILES", netplan.parent), \
           mock.patch.object(networkd, "run"):
        networkd.take_from_networkmanager()
      assert netplan.exists() and not (self.dir / netplan.name).exists()

  def test_networkmanager_stops_first(self):  # or it writes a file again that we've just taken
    with mock.patch.object(networkd.os.path, "exists", return_value=True), mock.patch.object(networkd, "NETPLAN", self.dir), \
         mock.patch.object(networkd, "NETPLAN_KEYFILES", self.dir), mock.patch.object(networkd, "run") as run:
      (self.dir / "a.yaml").touch()
      networkd.take_from_networkmanager()
      assert [c.args[0] for c in run.call_args_list] == ["systemctl", "netplan"]
      assert "--runtime" in run.call_args_list[0].args  # an older openpilot has it back after a reboot


class TestDhcp(OpenpilotTestCase):
  def setup_method(self):
    self.sent: list[bytes] = []
    self.now = 100.
    self.dhcp = networkd.Dhcp.__new__(networkd.Dhcp)
    self.dhcp.iface, self.dhcp.metric = "wlan0", "600"
    self.to: list[bytes] = []
    self.dhcp.sock = mock.Mock(sendto=lambda p, to: (self.sent.append(p), self.to.append(to[4])), recvfrom=lambda _: self.received)
    self.dhcp.mac = bytes([2, 0, 0, 0, 0, 0])
    self.dhcp.expires, self.dhcp.bound = float("inf"), ""
    self.cmd = self.patch("run")
    self.flush = self.patch("flush")
    self.set_dns = self.patch("set_dns")
    self.patch("time").monotonic = lambda: self.now

  def patch(self, name):
    p = mock.patch.object(networkd, name)
    self.addCleanup(p.stop)
    return p.start()

  def options(self) -> dict[int, bytes]:
    p, i, opts = self.sent[-1], 20 + 248, {}
    while p[i] != 255:
      opts[p[i]] = p[i + 2:i + 2 + p[i + 1]]
      i += 2 + p[i + 1]
    return opts

  def reply(self, kind: int, ip: str = "10.0.0.5", xid: bytes | None = None, lease: int = 3600, server: int = 1, options: dict[int, bytes] | None = None):
    options = {53: bytes([kind]), 54: bytes([10, 0, 0, server]), 51: struct.pack("!I", lease), 1: b"\xff\xff\xff\0",
               3: bytes([10, 0, 0, 1]), 6: bytes([10, 0, 0, 1])} | (options or {})
    bootp = bytes([2, 1, 6, 0]) + (xid or self.dhcp.xid) + bytes(8) + socket.inet_aton(ip) + bytes(8) + self.dhcp.mac + bytes(202) + b"\x63\x82\x53\x63"
    packet = bytes([0x45]) + bytes(19) + bytes(8) + bootp + b"\0" + b"".join(bytes([k, len(v)]) + v for k, v in options.items()) + b"\xff"
    self.received = packet, ("wlan0", 0x0800, 0, 1, bytes([2, 0, 0, 0, 0, server]))
    self.dhcp.receive()
    self.dhcp.step()

  def join(self, ip=""):
    self.dhcp.start(ip)
    self.dhcp.step()

  def test_lease(self):
    self.join()
    assert self.options()[53] == bytes([networkd.DISCOVER])
    self.reply(networkd.OFFER)
    assert self.options()[53] == bytes([networkd.REQUEST]) and self.options()[50] == bytes([10, 0, 0, 5]) and 54 in self.options()
    self.reply(networkd.ACK)
    assert self.dhcp.bound == "10.0.0.5"
    self.cmd.assert_any_call("ip", "addr", "replace", "10.0.0.5/24", "broadcast", "+", "dev", "wlan0", "noprefixroute")

  def test_dns_without_a_router(self):  # a car or a lab on Ethernet: names are asked on Wi-Fi
    for router, servers in ((b"", []), (bytes([10, 0, 0, 1]), ["10.0.0.1"])):
      self.dhcp.apply("10.0.0.5", {1: b"\xff\xff\xff\0", 3: router, 6: bytes([10, 0, 0, 1])})
      self.set_dns.assert_called_with("wlan0", servers)

  def test_router_goes_away(self):  # a renewal without one: other interfaces have the default route then
    for router, gone in ((bytes([10, 0, 0, 1]), False), (b"", True)):
      self.dhcp.apply("10.0.0.5", {1: b"\xff\xff\xff\0", 3: router})
      assert (mock.call("ip", "route", "del", "default", "dev", "wlan0", "metric", "600", may_fail=True) in self.cmd.mock_calls) == gone

  def test_other_subnet_after_a_renewal(self):
    self.dhcp.apply("10.0.0.5", {})
    self.dhcp.apply("10.1.0.6", {1: b"\xff\xff\0\0"})
    self.flush.assert_called_once_with("wlan0")
    self.cmd.assert_any_call("ip", "route", "replace", "10.1.0.0/16", "dev", "wlan0", "src", "10.1.0.6", "metric", "600")

  def test_socket(self):
    with mock.patch.object(networkd.socket, "socket") as sock, mock.patch.object(networkd, "attach_filter") as attach, \
         mock.patch.object(networkd.Path, "read_text", return_value="02:00:00:00:00:00\n"):
      assert [networkd.Dhcp(iface, "").metric for iface in ("eth0", "wlan0")] == ["100", "600"]  # Ethernet first
    attach.assert_called_with(sock.return_value, self.dhcp.mac)
    sock.return_value.bind.assert_called_with(("wlan0", 0x0800))

  def test_packet_is_valid(self):
    self.join()
    ip = self.sent[-1][:20]
    assert sum(struct.unpack("!10H", ip)) % 0xffff == 0
    assert struct.unpack("!H", ip[2:4])[0] == len(self.sent[-1])
    assert struct.unpack("!4H", self.sent[-1][20:28]) == (68, 67, len(self.sent[-1]) - 20, 0)
    assert {1, 3, 6} <= set(self.options()[55])  # some servers only send what was asked for

  def test_identity(self):  # as NetworkManager's: its address and reservations stay ours. Some servers ignore 0 seconds
    self.join()
    assert self.options()[61] == b"\x01" + self.dhcp.mac and self.sent[-1][36:38] == b"\0\x01"

  def test_seconds(self):  # a failover server only answers if nobody else has for some
    self.join()
    self.reply(networkd.OFFER)
    self.now += 5
    self.dhcp.step()
    assert self.sent[-1][36:38] == b"\0\x05"

  def test_ignores_other_clients(self):
    self.join()
    self.reply(networkd.OFFER, xid=b"nope")
    self.reply(networkd.ACK, xid=b"nope")
    assert len(self.sent) == 1 and self.dhcp.bound == ""

  def test_filter(self):  # only what's for us wakes us
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.addCleanup(a.close)
    self.addCleanup(b.close)
    networkd.attach_filter(b, self.dhcp.mac)
    b.setblocking(False)
    self.join()
    self.reply(networkd.OFFER)
    offer = bytearray(self.received[0])
    offer[9], offer[22:24] = 17, struct.pack("!H", 68)
    for at, options in ((None, b""), (None, bytes(8)), (9, b""), (23, b""), (20 + 8 + 28, b""), (20 + 8 + 33, b"")):
      p = bytearray(offer)
      if at is not None:
        p[at] ^= 1
      p[0] += len(options) // 4  # a longer IP header
      p[20:20] = options
      try:
        a.send(p)
        got = b.recv(2048)
      except (PermissionError, BlockingIOError):
        got = b""
      assert got == (bytes(p) if at is None else b""), at

  def test_known_address_refused(self):
    self.join("10.0.0.9")
    assert self.options()[53] == bytes([networkd.REQUEST])
    self.reply(networkd.NAK)
    self.dhcp.step()
    assert self.options()[53] == bytes([networkd.DISCOVER])

  def test_known_address_unanswered(self):
    self.join("10.0.0.5")
    for _ in range(15):
      self.now += 0.1
      self.dhcp.step()
    assert self.options()[53] == bytes([networkd.DISCOVER]) and len(self.sent) == 3
    self.reply(networkd.ACK)  # it was only slow
    assert self.dhcp.bound == "10.0.0.5"

  def test_late_ack_after_another_offer(self):
    self.join("10.0.0.5")
    self.now += 1.5
    for _ in range(3):
      self.dhcp.step()
      self.now += 1
    self.reply(networkd.OFFER, "10.0.0.99")
    self.reply(networkd.ACK, "10.0.0.5")
    assert self.dhcp.bound == ""
    self.reply(networkd.ACK, "10.0.0.99")
    assert self.dhcp.bound == "10.0.0.99"

  def test_offer_without_an_address(self):  # the other server's counts
    self.join()
    self.reply(networkd.OFFER, "0.0.0.0")
    self.reply(networkd.OFFER)
    self.reply(networkd.ACK)
    assert self.dhcp.bound == "10.0.0.5"

  def test_offers_then_refuses(self):
    self.join()
    answered, end = 0, self.now + 10
    while self.now < end:
      while answered < len(self.sent):
        answered = len(self.sent)
        self.reply(networkd.OFFER if self.options()[53] == bytes([networkd.DISCOVER]) else networkd.NAK)
      self.now += 0.05
      self.dhcp.step()
    assert len(self.sent) < 40

  def test_new_router_after_a_roam(self):
    self.join("10.0.0.5")
    self.reply(networkd.ACK)
    self.cmd.reset_mock()
    self.dhcp.start("10.0.0.5")
    self.reply(networkd.ACK)
    assert any("default" in c.args for c in self.cmd.call_args_list)
    self.flush.assert_not_called()

  def test_slow_server(self):
    # takes 6 s for each packet, one at a time, like dnsmasq --dhcp-reply-delay=6. With 8 s it's 32 s, as
    # NetworkManager: two lost packets are more common than such a server
    self.join()
    queue, seen, busy = [], 0, self.now
    end = self.now + 28  # the UI gives up at 30
    while self.dhcp.bound == "":
      assert self.now < end
      for p in self.sent[seen:]:
        busy = max(busy, self.now) + 6
        queue.append((busy, p[20 + 248 + 2], self.dhcp.xid))
      seen = len(self.sent)
      if queue and queue[0][0] <= self.now:
        _, kind, xid = queue.pop(0)
        self.reply(networkd.OFFER if kind == networkd.DISCOVER else networkd.ACK, xid=xid)
      self.now += 0.5
      self.dhcp.step()

  def test_two_routers(self):  # both with DHCP on one network, and the other one refuses whatever it didn't give
    ours, any_server = (bytes([10, 0, 0, 1]), bytes([2, 0, 0, 0, 0, 1])), (b"\xff" * 4, b"\xff" * 6)
    self.join()
    self.reply(networkd.OFFER)
    self.reply(networkd.NAK, server=2)
    assert self.options()[53] == bytes([networkd.REQUEST])
    self.reply(networkd.ACK)
    sent = len(self.sent)
    self.now += 1800
    while len(self.sent) < sent + 6:
      self.now += 0.1
      self.dhcp.step()
    assert [(p[16:20], to) for p, to in zip(self.sent, self.to, strict=True)][sent:] == [ours] * 5 + [any_server]
    self.reply(networkd.NAK, server=2)  # ours is gone
    assert self.dhcp.bound == ""

  def test_two_packets_lost(self):
    self.join()
    self.now += 0.3
    self.dhcp.step()
    self.now += 2
    self.dhcp.step()
    assert len(self.sent) == 3

  def test_renewal_without_an_address(self):
    self.join("10.0.0.5")
    self.reply(networkd.ACK)
    self.reply(networkd.ACK, ip="0.0.0.0")
    assert self.dhcp.bound == "10.0.0.5"

  def test_flush_fails(self):  # /run is full
    self.join("10.0.0.5")
    self.reply(networkd.ACK)
    self.flush.side_effect = OSError
    self.now += 3601
    self.assertRaises(OSError, self.dhcp.step)
    self.dhcp.step()
    assert self.dhcp.bound == "" and self.options()[53] == bytes([networkd.DISCOVER])

  def test_lease_length(self):
    for lease, expected in ((0, 10), (30, 30), (3600, 3600)):
      self.join("10.0.0.5")
      self.reply(networkd.ACK, lease=lease)
      assert self.dhcp.expires == self.now + expected

  def test_bad_lease_and_mask(self):  # an exception stops everything for a second
    for lease, expected in ((b"", 10), (b"\x0e\x10", 3600), (b"\0\0\x0e\x10\0", 3600), (b"\xff" * 255, 2**32 - 1)):
      self.join("10.0.0.5")
      self.reply(networkd.ACK, options={51: lease})
      assert self.dhcp.expires == self.now + expected
    for mask, bits in ((b"", 24), (bytes(4), 24), (b"\xff\xff\xff", 24), (b"\xff\0\xff\0", 16), (b"\xff" * 255, 32), (b"\xff\xff\xff\x80\0", 25)):
      self.join("10.0.0.5")
      self.reply(networkd.ACK, options={1: mask})
      self.cmd.assert_any_call("ip", "addr", "replace", f"10.0.0.5/{bits}", "broadcast", "+", "dev", "wlan0", "noprefixroute")
      self.cmd.reset_mock()

  def test_renews_then_expires(self):
    self.join("10.0.0.5")
    self.reply(networkd.ACK, lease=100)
    self.now += 49
    self.dhcp.step()
    assert len(self.sent) == 1
    self.now += 2
    self.dhcp.step()
    assert self.sent[-1][12:16] == self.sent[-1][40:44] == bytes([10, 0, 0, 5]) and len(self.sent) == 2
    self.flush.assert_not_called()
    self.now += 50
    self.dhcp.step()
    self.flush.assert_called_once_with("wlan0")
    assert self.dhcp.bound == "" and self.options()[53] == bytes([networkd.DISCOVER])

  def test_server_back_before_the_lease_ends(self):
    self.join("10.0.0.5")
    self.reply(networkd.ACK, lease=100)
    self.now += 50
    for _ in range(10):  # gone for the first 10 s of renewing
      self.dhcp.step()
      self.now += 1
    sent = len(self.sent)
    for _ in range(35):
      self.dhcp.step()
      self.now += 1
    assert len(self.sent) > sent


class TestFlush(OpenpilotTestCase):
  def test_run_is_full(self):  # DHCP and the UI go on
    with mock.patch.object(networkd, "run"), mock.patch.object(networkd, "set_dns", side_effect=OSError):
      networkd.flush("wlan0")

  def test_dns(self):
    with tempfile.TemporaryDirectory() as d, mock.patch.object(networkd, "RESOLV_CONF", Path(d, "conf")) as conf, \
         mock.patch.object(networkd, "_dns", {}), mock.patch.object(networkd, "run") as run, \
         mock.patch.object(networkd.socket, "if_nameindex", return_value=[(3, "wlan0"), (4, "eth0")]):
      for iface, servers, used in (("wlan0", ["1.1.1.1"], "1.1.1.1"), ("eth0", ["2.2.2.2"], "2.2.2.2"), ("eth0", [], "1.1.1.1")):
        networkd.set_dns(iface, servers)
        assert conf.read_text().split()[:2] == ["nameserver", used]
        assert mock.call("sysctl", "net.ipv6.conf.wlan0.accept_ra=1", f"net.ipv6.conf.wlan0.disable_ipv6={int(used == '2.2.2.2')}") in run.mock_calls
        run.assert_any_call("mount", "--bind", str(conf), mock.ANY)
        run.reset_mock()
      networkd.flush("wlan0")
      assert conf.read_text() == "nameserver 127.0.0.53\n"  # systemd-resolved, for LTE
      run.assert_any_call("ip", "-4", "addr", "flush", "dev", "wlan0")


class TestHotspot(OpenpilotTestCase):
  def test_not_without_the_firewall(self):
    for broken in ("nat", "filter", None):
      with mock.patch.object(networkd, "run", side_effect=lambda *cmd, broken=broken, **_: not (broken in cmd and "-A" in cmd)) as run, \
           mock.patch.object(networkd.subprocess, "Popen") as dnsmasq:
        assert (networkd.start_hotspot(share=True) is None) == (broken is not None) == (not dnsmasq.called)
      assert (mock.call("sysctl", "net.ipv4.ip_forward=1") in run.mock_calls) == (broken is None)
    assert "--dhcp-authoritative" in dnsmasq.call_args.args[0]  # phones come back at once after a reboot

  def test_shares_only_if_wanted_and_stops(self):
    with mock.patch.object(networkd, "run", return_value=True) as run, mock.patch.object(networkd.subprocess, "Popen") as dnsmasq:
      networkd.start_hotspot(share=False)
      assert mock.call("sysctl", "net.ipv4.ip_forward=1") not in run.mock_calls
      run.reset_mock()
      networkd.stop_hotspot()
    forward, kill, *rules = (c.args for c in run.call_args_list)
    assert forward == ("sysctl", "net.ipv4.ip_forward=0") and kill[0] == "pkill" and re.search(kill[-1], " ".join(dnsmasq.call_args.args[0]))
    assert {(*rule[:2], *rule[4:]) for rule in rules} == {("iptables", "-t", *rule) for rule in networkd.HOTSPOT_RULES.values()}
    assert networkd.run("true") and not networkd.run("false")  # it's what says if the firewall is there
