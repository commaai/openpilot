import configparser
import fnmatch
import os
import socket
import struct
import tempfile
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


class TestSupplicantConfig(OpenpilotTestCase):
  """Whatever is on /data, wpa_supplicant has to start: one line it doesn't like and it doesn't"""
  def setup_method(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.dir = Path(d.name)
    Path(d.name, "sudo").write_text('#!/bin/sh\nexec "$@"\n')
    Path(d.name, "sudo").chmod(0o755)
    for p in (mock.patch.object(networkd, "KEYFILE_DIR", d.name), mock.patch.object(networkd, "RUN", self.dir), mock.patch.object(networkd, "run"),
              mock.patch.dict(os.environ, {"PATH": f"{d.name}:{os.environ['PATH']}"})):
      p.start()
      self.addCleanup(p.stop)

  def config(self, *keyfiles: bytes) -> str:
    for i, data in enumerate(keyfiles):
      (self.dir / f"{i}.nmconnection").write_bytes(data)
    networkd.start_supplicant()
    conf = self.dir / "wpa_supplicant.conf"
    assert conf.stat().st_mode & 0o777 == 0o600
    return conf.read_text()

  def test_bad_keyfiles_are_skipped(self):
    good = b"[connection]\ntype=wifi\n[wifi]\nssid=home\n[wifi-security]\npsk=password\n"
    conf = self.config(good, good.replace(b"home", b"x" * 33), good.replace(b"psk=password", b"key-mgmt=wpa-eap"), b"not a keyfile", b"", bytes(100), b"\xff")
    assert conf.count("network={") == 1 and "ssid=" + b"home".hex() in conf
    conf = self.config(good.replace(b"type=wifi", b'type=wifi\nmetered="').replace(b"home", b"home\nhidden=maybe"))
    assert 'id_str="0"' in conf and "scan_ssid=0" in conf

  def test_wpa_never_becomes_open(self):
    p = networkd.write_keyfile(networkd.new_keyfile("home", "password"), str(self.dir / "0.nmconnection"))
    data = Path(p).read_bytes()
    for end in range(len(data)):  # cut off anywhere
      assert "key_mgmt=NONE" not in self.config(data[:end])
    assert "psk=" in self.config(data)
    for bad in (data.replace(b"psk=password", b"psk="), data.replace(b"[wifi-security]", b"[802-11-wireless-security]")):
      assert "network={" not in self.config(bad)

  def test_odd_files(self):
    (self.dir / "dead.nmconnection").symlink_to("/nowhere")
    assert "network={" in self.config(b"[connection]\ntype=wifi\n[wifi]\nssid=home\n[wifi-security]\npsk=password\n")

  def test_networkmanager_stops_first(self):  # or it writes a file again that we've just taken
    with mock.patch.object(networkd.os.path, "exists", return_value=True), mock.patch.object(networkd, "NETPLAN", self.dir), \
         mock.patch.object(networkd, "NETPLAN_KEYFILES", self.dir), mock.patch.object(networkd, "run") as run:
      (self.dir / "a.yaml").touch()
      networkd.take_from_networkmanager()
      assert [c.args[0] for c in run.call_args_list] == ["systemctl", "netplan"]

  def test_trailing_spaces(self):  # as NetworkManager writes them
    conf = self.config(b"[connection]\ntype=wifi\n[wifi]\nssid=home \n[wifi-security]\npsk=\\s password  \n")
    assert b"home ".hex() in conf and networkd.wpa_psk("home ", "  password  ") in conf

  def test_open(self):
    networkd.write_keyfile(networkd.new_keyfile("home", ""), str(self.dir / "0.nmconnection"))
    assert "key_mgmt=NONE" in self.config()


class TestNetworkd(OpenpilotTestCase):
  def setup_method(self):
    self.state = {"wpa_state": "DISCONNECTED"}
    self.ctrl = mock.Mock(events=list, status=lambda: self.state)
    self.ctrl.list_networks.return_value = [["0", "home", "any", "[DISABLED]"]]
    self.patches = {}
    self.unix = "@openpilot-wifi-ui-12-0"
    self.flags = "0x1003\n"  # up
    for name, value in (("run", None), ("set_hotspot", None), ("dnsmasq_running", lambda: False), ("flush", None),
                        ("Dhcp", None), ("time", None), ("JOINED", None), ("FORWARDING", None), ("WpaCtrl", lambda: self.ctrl),
                        ("address", lambda _: self.addr), ("Path", lambda _: mock.Mock(read_bytes=lambda: self.unix.encode() + b"\xff",
                                                                                         read_text=lambda: self.flags))):
      p = mock.patch.object(networkd, name, side_effect=value)
      self.patches[name] = p.start()
      self.addCleanup(p.stop)
    self.patches["time"].monotonic.return_value = 100
    self.patches["JOINED"].read_text.return_value = "0 home"
    self.patches["FORWARDING"].read_text.return_value = "0\n"
    self.addr = ""
    self.networkd = networkd.Networkd()

  def test_ui_dies_while_connecting(self):
    self.networkd.wifi()
    self.ctrl.clean_up.assert_not_called()  # it's trying a network
    self.unix = ""
    self.networkd.wifi()
    self.ctrl.clean_up.assert_called_once()

  def test_event_with_a_reply(self):
    self.networkd.ctrl = self.ctrl
    with mock.patch.object(self.networkd, "ethernet"), mock.patch.object(self.networkd, "wifi"), \
         mock.patch.object(networkd.os.path, "exists", return_value=True), mock.patch.object(networkd.select, "select", return_value=([], [], [])) as select:
      for self.ctrl.unread, timeout in ([], 1), (["CTRL-EVENT-CONNECTED"], 0):
        self.networkd.step()
        self.assertEqual(select.call_args.args[3], timeout)

  def test_wlan0_is_down(self):
    with mock.patch.object(self.networkd, "ethernet"), mock.patch.object(networkd.os.path, "exists", return_value=True), \
         mock.patch.object(self.networkd, "wifi"), mock.patch.object(networkd.select, "select", return_value=([], [], [])):
      self.networkd.step()
      self.patches["run"].assert_not_called()
      self.flags = "0x1002\n"
      self.networkd.step()
    self.patches["run"].assert_called_once_with("ip", "link", "set", "wlan0", "up", check=False)

  def test_lte_takes_over(self):
    for wlan0, self.addr, why in ((False, "", "gone"), (True, "", "just gone"), (True, "10.0.0.5", "wpa_supplicant doesn't start")):
      self.networkd.leases["wlan0"] = mock.Mock(next_send=200)
      self.patches["flush"].reset_mock()
      with self.subTest(why), mock.patch.object(self.networkd, "ethernet"), mock.patch.object(networkd.os.path, "exists", return_value=wlan0), \
           mock.patch.object(self.networkd, "wifi", side_effect=OSError), mock.patch.object(networkd, "start_supplicant", return_value=False), \
           mock.patch.dict(networkd._dns, {"wlan0": ["10.0.0.1"]}), mock.patch.object(networkd.select, "select", return_value=([], [], [])):
        self.networkd.step()
        self.patches["flush"].assert_called_once_with("wlan0")
        self.assertEqual(self.networkd.leases, {})

  def test_supplicant_dies_at_once(self):  # broken hardware: not as fast as it can
    with mock.patch.object(self.networkd, "ethernet"), mock.patch.object(networkd.os.path, "exists", return_value=True), \
         mock.patch.object(self.networkd, "wifi", side_effect=OSError), mock.patch.object(networkd, "start_supplicant", return_value=True), \
         mock.patch.object(networkd.select, "select", return_value=([], [], [])) as select:
      for pauses in (0, 1, 2):  # the first time it's just not running yet
        self.networkd.step()
        assert select.call_count == pauses
      self.patches["time"].monotonic.return_value += 60
      self.networkd.step()
      assert select.call_count == 2

  def test_no_address(self):
    self.state = {"wpa_state": "COMPLETED", "id": "0", "ssid": "home", "mode": "station", "bssid": "02:00:00:00:00:01"}
    for flags, cleaned_up, moved in (("", False, True), ("[DISABLED][TEMP-DISABLED]", True, False)):  # a saved network, or one that a hung UI tries
      self.ctrl.reset_mock()
      self.ctrl.list_networks.return_value = [["0", "home", "any", "[CURRENT]"], ["1", "[DISABLED]", "any", flags]]
      self.networkd.wifi()
      self.patches["time"].monotonic.return_value += 44
      self.networkd.wifi()
      assert not self.ctrl.clean_up.called and not self.ctrl.ok.called
      self.patches["time"].monotonic.return_value += 2
      self.networkd.wifi()
      assert self.ctrl.clean_up.called == cleaned_up
      assert (mock.call("BSSID_IGNORE 02:00:00:00:00:01") in self.ctrl.request.mock_calls) == self.ctrl.ok.called == moved

  def test_roamed(self):  # maybe to an access point whose router is gone
    self.state = {"wpa_state": "COMPLETED", "id": "0", "ssid": "home", "mode": "station"}
    self.networkd.wifi()
    dhcp = self.networkd.leases["wlan0"] = mock.Mock(bound="10.0.0.5", expires=86400)
    self.ctrl.events = lambda: ["CTRL-EVENT-CONNECTED - Connection to 02:00:00:00:00:02 completed"]
    self.networkd.wifi()
    dhcp.start.assert_called_once_with("10.0.0.5")
    assert dhcp.expires == 145

  def test_not_late_yet(self):
    self.state = {"wpa_state": "COMPLETED", "id": "0", "ssid": "home", "mode": "station"}
    self.ctrl.list_networks.return_value = [["0", "home", "any", "[CURRENT]"]]
    self.networkd.wifi()
    self.addr = "10.0.0.5"
    self.networkd.wifi()
    self.patches["time"].monotonic.return_value += 3600
    self.addr = ""  # refused
    self.networkd.wifi()
    self.ctrl.ok.assert_not_called()
    self.state = {"wpa_state": "SCANNING"}
    for _ in range(2):  # the UI tries the same one again
      for flags in ("[DISABLED]", ""):
        self.ctrl.list_networks.return_value = [["0", "home", "any", flags], ["1", "cafe", "any", ""]]
        self.networkd.wifi()
        self.patches["time"].monotonic.return_value += 40
    self.patches["time"].monotonic.return_value += 60  # out of range, then the UI adds a network, disabled at first
    self.ctrl.list_networks.return_value.append(["2", "new", "any", "[DISABLED]"])
    self.networkd.wifi()
    self.ctrl.clean_up.assert_not_called()

  def test_adopts(self):
    self.addr = "10.0.0.5"
    self.state = {"wpa_state": "COMPLETED", "id": "0", "ssid": "home", "mode": "station"}
    self.networkd.wifi()
    self.networkd.wifi()
    self.patches["flush"].assert_not_called()
    self.patches["Dhcp"].assert_called_once_with("wlan0", "10.0.0.5")
    dhcp = self.networkd.leases["wlan0"]
    assert (dhcp.bound, dhcp.expires) == ("10.0.0.5", 145)  # if the server is gone

  def test_does_not_adopt_the_last_networks_address(self):
    self.addr = "10.0.0.5"
    self.state = {"wpa_state": "COMPLETED", "id": "1", "ssid": "cafe", "mode": "station"}
    self.networkd.wifi()
    self.patches["flush"].assert_called_once_with("wlan0")
    self.patches["JOINED"].write_text.assert_called_once_with("1 cafe")

  def test_another_network_of_that_name(self):
    self.addr = "10.0.0.5"
    self.state = {"wpa_state": "COMPLETED", "id": "0", "ssid": "home", "mode": "station"}
    self.networkd.wifi()
    self.state["id"] = "1"
    self.networkd.wifi()
    self.patches["flush"].assert_called_once_with("wlan0")
    self.patches["JOINED"].write_text.assert_called_with("1 home")

  def test_hotspot_goes_away(self):
    self.networkd.wifi()
    self.state = {"wpa_state": "COMPLETED", "id": "2", "ssid": "hotspot", "mode": "AP", "id_str": "share"}
    self.networkd.wifi()
    self.patches["set_hotspot"].assert_called_once_with(True, True)
    self.state = {"wpa_state": "SCANNING"}
    self.networkd.wifi()
    self.patches["set_hotspot"].assert_called_with(False)

  def test_hotspot_stops_sharing(self):
    self.patches["dnsmasq_running"].side_effect = lambda: True
    self.state = {"wpa_state": "COMPLETED", "id": "2", "ssid": "hotspot", "mode": "AP", "id_str": "local"}
    self.networkd.wifi()
    self.patches["set_hotspot"].assert_not_called()
    self.patches["FORWARDING"].read_text.return_value = "1\n"
    self.networkd.wifi()
    self.patches["set_hotspot"].assert_called_once_with(True, False)

  def test_ethernet_unplugged_while_networkd_was_gone(self):
    self.addr = "10.0.0.5"
    self.patches["Path"].side_effect = lambda _: mock.Mock(read_text=lambda: "0\n")
    with mock.patch.object(networkd.glob, "glob", return_value=["/sys/class/net/eth0"]):
      self.networkd.ethernet()
    self.patches["flush"].assert_called_once_with("eth0")

  def test_vlan(self):  # somebody made eth0.100
    with mock.patch.object(networkd.glob, "glob", lambda p: fnmatch.filter(["/sys/class/net/eth0", "/sys/class/net/eth0.100"], p)), \
         mock.patch.object(networkd, "Path", return_value=mock.Mock(read_text=lambda: "1\n")):
      self.networkd.ethernet()
    assert list(self.networkd.leases) == ["eth0"]

  def test_hotspot_left_by_a_dead_supplicant(self):
    self.addr = networkd.HOTSPOT_IP
    self.networkd.wifi()
    self.patches["set_hotspot"].assert_called_once_with(False)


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
    self.patch("address").return_value = ""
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

  def reply(self, kind: int, ip: str = "10.0.0.5", xid: bytes | None = None, lease: int = 3600, server: int = 1):
    options = {53: bytes([kind]),
               54: bytes([10, 0, 0, server]), 51: struct.pack("!I", lease), 1: b"\xff\xff\xff\0", 3: bytes([10, 0, 0, 1]), 6: bytes([10, 0, 0, 1])}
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

  def test_packet_is_valid(self):
    self.join()
    ip = self.sent[-1][:20]
    assert sum(struct.unpack("!10H", ip)) % 0xffff == 0
    assert struct.unpack("!H", ip[2:4])[0] == len(self.sent[-1])

  def test_identity(self):  # as NetworkManager's: its address and reservations stay ours. Some servers ignore 0 seconds
    self.join()
    assert self.options()[61] == b"\x01" + self.dhcp.mac and self.sent[-1][36:38] == b"\0\x01"

  def test_ignores_other_clients(self):
    self.join()
    self.reply(networkd.OFFER, xid=b"nope")
    self.reply(networkd.ACK, xid=b"nope")
    assert len(self.sent) == 1 and self.dhcp.bound == ""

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


class TestHotspot(OpenpilotTestCase):
  def test_not_without_the_firewall(self):
    for broken in ("nat", "filter", None):
      with mock.patch.object(networkd, "run", side_effect=lambda *cmd, broken=broken, **_: not (broken in cmd and "-A" in cmd)) as run, \
           mock.patch.object(networkd, "flush"), mock.patch.object(networkd, "DNSMASQ_PID"):
        networkd.set_hotspot(True, share=True)
      started = {c.args[0] for c in run.mock_calls} | {c.args[1] for c in run.mock_calls}
      assert ("dnsmasq" in started) == ("net.ipv4.ip_forward=1" in started) == (broken is None)
