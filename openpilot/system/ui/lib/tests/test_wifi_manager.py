import os
import re
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

from openpilot.common.test import OpenpilotTestCase
from openpilot.system import networkd
from openpilot.system.ui.lib import wifi_manager
from openpilot.system.ui.lib.wifi_manager import ConnectStatus, MeteredType, SecurityType, WifiManager, WifiState, get_security_type, parse_scan_results


class FakeSupplicant:
  """The parts of wpa_supplicant's control interface that WifiManager uses. SELECT_NETWORK joins if the psk is right"""
  def __init__(self, path: str, psks: dict[str, str]):
    self.psks = psks
    self.nets: dict[int, dict[str, str]] = {}
    self.current: int | None = None
    self.dhcp = True
    self.stale = False  # wlan0 still has the address of the last network
    self.commands: list[str] = []
    self.clients: set[bytes] = set()
    self.next_id = 0
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.sock.bind(path)
    threading.Thread(target=self.serve, daemon=True).start()

  def serve(self):
    while True:
      cmd, addr = self.sock.recvfrom(4096)
      if addr is None:  # stopped
        self.sock.close()
        return
      self.clients.add(addr)
      self.sock.sendto(self.handle(cmd.decode()).encode(), addr)

  def stop(self):
    os.unlink(self.sock.getsockname())
    self.sock.shutdown(socket.SHUT_RDWR)

  def event(self, text: str):
    for c in self.clients:
      self.sock.sendto(f"<3>{text}".encode(), c)

  def ssid(self, nid: int) -> str:
    return bytes.fromhex(self.nets[nid].get("ssid", "")).decode()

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
      status = {"ssid": self.ssid(self.current), "id": self.current, "id_str": net["id_str"].strip('"'), "wpa_state": "COMPLETED",
                "mode": "AP" if net.get("mode") == "2" else "station", **({"ip_address": "10.0.0.5"} if self.dhcp else {})}
      return "".join(f"{k}={v}\n" for k, v in status.items())
    elif name == "LIST_NETWORKS":
      last = int(args[0].split("=")[1])
      return "network id / ssid / bssid / flags\n" + "".join(f"{n}\t{self.ssid(n)}\tany\t\n" for n in self.nets if n > last)
    elif name == "ADD_NETWORK":
      self.nets[self.next_id] = {}
      self.next_id += 1
      return f"{self.next_id - 1}\n"
    elif name == "SET_NETWORK":
      self.nets[int(args[0])][args[1]] = args[2]
    elif name == "GET_NETWORK":
      return self.nets[int(args[0])].get(args[1], "FAIL\n")
    elif name == "REMOVE_NETWORK":
      del self.nets[int(args[0])]
      if self.current == int(args[0]):
        self.current = None
    elif name == "REASSOCIATE" and self.nets:  # only this joins at once, otherwise the next scan does
      self.current = next(iter(self.nets))
      networkd.JOINED.write_text(f"{self.current} {self.ssid(self.current)}")
    elif name == "SELECT_NETWORK":
      nid = int(args[0])
      ssid = self.ssid(nid)
      self.current = None
      if self.nets[nid].get("mode") == "2" or self.nets[nid].get("psk") == networkd.wpa_psk(ssid, self.psks.get(ssid, "")):
        self.current = nid
        if not self.stale:
          networkd.JOINED.write_text(f"{nid} {ssid}")
      elif ssid in self.psks:
        self.event(f'CTRL-EVENT-SSID-TEMP-DISABLED id={nid} ssid="{ssid}" auth_failures=1 duration=10 reason=WRONG_KEY')
    elif name == "BSS":  # two to a page
      first = int(args[0].removeprefix("RANGE=").removesuffix("-"))
      return "".join(f"id={i}\nlevel=-50\nflags=[WPA2-PSK-CCMP][ESS]\nssid={s}\n" for i, s in list(enumerate(self.psks))[first:first + 2])
    return "OK\n"


class TestWifiManager(OpenpilotTestCase):
  def setup_method(self):
    d = tempfile.TemporaryDirectory()
    self.addCleanup(d.cleanup)
    self.keyfiles = os.path.join(d.name, "keyfiles")
    os.mkdir(self.keyfiles)
    self.path = os.path.join(d.name, "wlan0")
    bin_dir = os.path.join(d.name, "bin")  # sudo, for the files
    os.mkdir(bin_dir)
    with open(os.path.join(bin_dir, "sudo"), "w") as f:
      f.write('#!/bin/sh\nexec "$@"\n')
    os.chmod(f.name, 0o755)
    joined = Path(d.name, "joined")
    joined.touch()
    for p in (mock.patch.object(networkd, "CTRL_PATH", self.path), mock.patch.object(networkd, "JOINED", joined),
              mock.patch.object(networkd, "KEYFILE_DIR", self.keyfiles),
              mock.patch.dict(os.environ, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})):
      p.start()
      self.addCleanup(p.stop)
    self.wpa = FakeSupplicant(self.path, {"home": "password-home", "cafe": "password-cafe"})
    self.addCleanup(lambda: self.wpa.stop())
    self.start()

  def start(self):
    self.calls: list[tuple] = []
    self.wm = WifiManager()
    self.addCleanup(self.wm.stop)
    self.wm.add_callbacks(need_auth=lambda s: self.calls.append(("need_auth", s)), activated=lambda: self.calls.append(("activated",)),
                          forgotten=lambda s: self.calls.append(("forgotten", s)), disconnected=lambda: self.calls.append(("disconnected",)))

  def wait(self, cond):
    end = time.monotonic() + 5
    while not cond():
      assert time.monotonic() < end, (self.wm.wifi_state, self.calls, self.wpa.commands[-10:])
      self.wm.process_callbacks()
      time.sleep(0.01)

  def saved_ssids(self) -> list[str]:
    return sorted(networkd.keyfile_ssid(cp) for cp in networkd.read_keyfiles().values())

  def connect(self, ssid):
    self.wm.connect_to_network(ssid, f"password-{ssid}")
    assert self.wm.connecting_to_ssid == ssid  # at once
    self.wait(lambda: self.wm.connected_ssid == ssid)

  def test_connect_saves(self):
    self.connect("home")
    self.wait(lambda: ("activated",) in self.calls)
    assert self.saved_ssids() == ["home"] and self.wm.is_connection_saved("home")
    self.connect("cafe")
    assert self.wpa.commands[-1] == "ENABLE_NETWORK all"
    self.wm.activate_connection("home")
    self.wait(lambda: self.wm.connected_ssid == "home")
    assert self.saved_ssids() == ["cafe", "home"]

  def test_wrong_password(self):
    self.connect("cafe")
    self.wm.connect_to_network("home", "wrong-password")
    self.wait(lambda: ("need_auth", "home") in self.calls)
    self.wait(lambda: self.wm.connecting_to_ssid is None)
    assert self.saved_ssids() == ["cafe"] and not self.wm.is_connection_saved("home")
    assert len(self.wpa.nets) == 1 and self.wpa.commands[-1] == "ENABLE_NETWORK all"

  def test_wrong_password_keeps_saved(self):
    self.connect("home")
    self.wm.connect_to_network("home", "wrong-password")
    self.wait(lambda: ("need_auth", "home") in self.calls)
    self.wm.activate_connection("home")
    self.wait(lambda: self.wm.connected_ssid == "home")
    self.connect("home")  # a new password that works replaces it
    assert self.saved_ssids() == ["home"] and len(self.wpa.nets) == 1

  def test_newest_request_wins(self):
    self.wm.connect_to_network("home", "password-home")
    self.wm.connect_to_network("cafe", "password-cafe")
    self.wait(lambda: self.wm.connected_ssid == "cafe")
    assert self.wm._attempt is None

  def test_timeout(self):
    with mock.patch.object(wifi_manager, "CONNECT_TIMEOUT_SECONDS", 0.2):
      self.wm.connect_to_network("gone", "password-gone")
      self.wait(lambda: self.wpa.nets != {})
      self.wait(lambda: self.wpa.nets == {} and self.wm.wifi_state.status == ConnectStatus.DISCONNECTED)

  def test_no_address(self):
    self.connect("home")
    self.wpa.dhcp = False
    with mock.patch.object(wifi_manager, "CONNECT_TIMEOUT_SECONDS", 0.2):
      self.wm.connect_to_network("cafe", "password-cafe")
      self.wait(lambda: len(self.wpa.nets) == 2)
      self.wait(lambda: len(self.wpa.nets) == 1 and self.wm.connecting_to_ssid is None)
    assert self.saved_ssids() == ["home"]

  def test_failed_save_keeps_the_old_one(self):
    self.connect("home")
    for error in (subprocess.CalledProcessError(1, "install"), OSError(28, "No space left on device")):
      with mock.patch.object(networkd, "install_keyfile", side_effect=error) as install:
        self.wm.connect_to_network("home", "password-home")
        self.wait(lambda: install.called and self.wm.connected_ssid == "home" and self.wpa.commands[-1] == "ENABLE_NETWORK all")
        assert self.wpa.current is not None and self.wpa.nets[self.wpa.current]["id_str"] == networkd.UNSAVED
    assert self.saved_ssids() == ["home"]

  def test_address_of_the_last_network(self):
    self.connect("home")
    self.wpa.stale = True
    self.wm.connect_to_network("cafe", "password-cafe")
    self.wait(lambda: self.wpa.commands[-1].startswith("SELECT_NETWORK"))
    time.sleep(0.3)
    assert self.saved_ssids() == ["home"] and self.wm.connecting_to_ssid == "cafe"

  def test_address_of_a_network_with_the_same_name(self):
    self.connect("home")
    old = networkd.read_keyfiles().keys()
    self.wpa.stale = True
    self.wm.connect_to_network("home", "password-home", hidden=True)
    self.wait(lambda: self.wpa.commands[-1].startswith("SELECT_NETWORK"))
    time.sleep(0.3)
    assert networkd.read_keyfiles().keys() == old and self.wm.connecting_to_ssid == "home"

  def test_status_from_before_the_flush(self):  # and networkd is done with the switch before we look at its file
    self.connect("home")
    self.wpa.stale = True
    real = networkd.WpaCtrl.status
    def status(ctrl):
      s = real(ctrl)
      if s.get("ssid") == "cafe" and self.wpa.dhcp:
        self.wpa.dhcp = False
        networkd.JOINED.write_text(f"{s['id']} cafe")
      return s
    with mock.patch.object(networkd.WpaCtrl, "status", status):
      self.wm.connect_to_network("cafe", "password-cafe")
      self.wait(lambda: not self.wpa.dhcp)
      time.sleep(0.3)
    assert self.saved_ssids() == ["home"]

  def test_killed_halfway(self):
    self.connect("home")
    self.connect("cafe")
    self.wm.stop()
    for path, cp in networkd.read_keyfiles().items():  # one was set to metered, the other forgotten, but only on disk
      if networkd.keyfile_ssid(cp) == "cafe":
        cp["connection"]["metered"] = "1"
        networkd.write_keyfile(cp, path)
      else:
        os.unlink(path)
    self.start()
    self.wait(lambda: self.wm.current_network_metered == MeteredType.YES)
    assert not self.wm.is_connection_saved("home") and self.wm.is_connection_saved("cafe")

  def test_timeouts(self):
    self.connect("cafe")
    real = networkd.WpaCtrl.ok
    for request, cmd, done in ((lambda: self.wm.connect_to_network("home", "password-home"), 'id_str "0"', lambda: self.wm.connected_ssid == "home"),
                               (lambda: self.wm.forget_connection("home"), "REMOVE_NETWORK", lambda: ("forgotten", "home") in self.calls)):
      late: list[str] = []
      def ok(ctrl, c, late=late, cmd=cmd):
        if cmd in c and not late:
          late.append(c)
          ctrl.sock.send(c.encode())
          time.sleep(0.1)  # the reply is there now, but nobody waited for it
          raise TimeoutError
        real(ctrl, c)
      with mock.patch.object(networkd.WpaCtrl, "ok", ok):
        request()
        self.wait(lambda late=late, done=done: late and done())
    assert self.saved_ssids() == ["cafe"]

  def test_forget_while_joining_without_an_answer(self):
    self.wpa.dhcp = False
    self.wm.connect_to_network("cafe", "password-cafe")
    self.wait(lambda: self.wm._attempt is not None and self.wpa.current is not None)
    with mock.patch.object(networkd.WpaCtrl, "networks", side_effect=TimeoutError):
      self.wm.forget_connection("cafe")
      self.wait(lambda: ("forgotten", "cafe") in self.calls)

  def test_killed_with_a_new_password(self):
    self.connect("home")
    self.wpa.psks["home"] = "changed"
    for written in (False, True):  # the file, when it dies
      with mock.patch.object(WifiManager, *(("_remove",) if written else ("_joined",)), side_effect=SystemExit):
        self.wm.connect_to_network("home", "changed")
        self.wait(lambda: not self.wm._thread.is_alive())
      self.start()
      self.wait(lambda: self.wm.is_connection_saved("home"))
      assert (self.wpa.current is not None) == written

  def test_killed_while_changing_the_hotspots_password(self):
    self.wm.set_tethering_active(True)
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
    with mock.patch.object(WifiManager, "_start_tethering", side_effect=SystemExit):
      self.wm.set_tethering_password("new password")
      self.wait(lambda: not self.wm._thread.is_alive())
    assert self.wpa.current is None  # it doesn't stay on with the old one

  def test_wrong_password_then_another(self):
    self.wm.connect_to_network("home", "wrong-password")
    self.connect("cafe")
    assert ("need_auth", "home") not in self.calls

  def test_wrong_password_then_the_right_one(self):
    for then in (lambda: self.wm.connect_to_network("home", "password-home"), lambda: self.wm.forget_connection("home")):
      self.wm.connect_to_network("home", "wrong password")
      then()
      self.wait(lambda: self.wm.connected_ssid == "home" or ("forgotten", "home") in self.calls)
      assert ("need_auth", "home") not in self.calls

  def test_all_pages_of_the_networks(self):
    ctrl = networkd.WpaCtrl()
    pages = {"-1": "0\thome\tany\t[CURRENT]\n1\tcaf\\xc3\\xa9\tany\t", "1": "2\tx\tany\t[DISABLED]", "2": ""}
    with mock.patch.object(networkd.WpaCtrl, "request", lambda _, cmd: "network id / ssid / bssid / flags\n" + pages[cmd.split("=")[1]]):
      assert [n[-1] for n in ctrl.list_networks()] == ["[CURRENT]", "", "[DISABLED]"]
      assert ctrl.networks() == {0: "home", 1: "café", 2: "x"}

  def test_all_pages_of_a_scan(self):
    self.wpa.psks |= dict.fromkeys(("a", "b", "c"), "")
    self.wm.set_active(True)
    self.wait(lambda: {n.ssid for n in self.wm.networks} == set(self.wpa.psks))

  def test_newest_first_with_the_clock_behind(self):
    self.connect("cafe")
    os.utime(next(iter(networkd.read_keyfiles())), (2**31 - 10, 2**31 - 10))
    self.connect("home")
    self.wait(lambda: list(self.saved_ssids()) == ["cafe", "home"])
    assert networkd.keyfile_ssid(list(networkd.read_keyfiles().values())[-1]) == "home"

  def test_forget(self):
    self.connect("home")
    self.wm.forget_connection("home")
    self.wait(lambda: ("forgotten", "home") in self.calls and self.wm.wifi_state.ssid is None)
    assert self.saved_ssids() == [] and self.wpa.nets == {} and not self.wm.is_connection_saved("home")

  def test_forget_joins_the_next_one(self):
    self.connect("cafe")
    self.connect("home")
    self.wm.forget_connection("home")
    self.wait(lambda: self.wm.connected_ssid == "cafe")

  def test_list_comes_when_connected(self):
    # it makes the hotspot's toggle and password usable again. This fake never finishes a scan
    updates: list[int] = []
    self.wm.add_callbacks(networks_updated=lambda n: updates.append(len(n)))
    with mock.patch.object(wifi_manager, "SCAN_PERIOD_SECONDS", 1000):
      self.connect("home")
      self.wait(lambda: updates)
      for change in (lambda: self.wm.set_tethering_active(True), lambda: self.wm.set_tethering_password("another password")):
        updates.clear()
        change()
        self.wait(lambda: updates)
      self.wm.set_tethering_active(False)
      self.wait(lambda: self.wm.wifi_state.ssid is None)
      updates.clear()
      networkd.JOINED.write_text("0 home")
      self.wpa.current = 0  # by itself
      self.wait(lambda: updates)

  def test_metered(self):
    self.connect("home")
    self.wm.set_current_network_metered(MeteredType.YES)
    self.wait(lambda: self.wm.current_network_metered == MeteredType.YES)
    assert next(iter(networkd.read_keyfiles().values()))["connection"]["metered"] == "1"

  def test_hotspot(self):
    self.connect("home")
    self.wm.set_tethering_password("new password")
    self.wait(lambda: self.wm.tethering_password == "new password")
    self.wm.set_tethering_active(True)
    assert self.wm.is_tethering_active()
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
    assert self.wpa.current is not None
    ap = self.wpa.nets[self.wpa.current]
    assert ap["psk"] == networkd.wpa_psk(self.wm._tethering_ssid, "new password") and ap["id_str"] == '"local"'

    self.wm.stop()  # a UI restart leaves it on
    self.start()
    self.wait(lambda: self.wm.is_tethering_active() and self.wm.tethering_password == "new password")
    assert self.wpa.current is not None and self.wm.is_connection_saved("home")
    self.wm.set_tethering_active(False)
    self.wait(lambda: len(self.wpa.nets) == 1)
    assert not self.wm.is_tethering_active()

  def test_hotspot_password_while_reconnecting(self):
    self.wm.set_tethering_active(True)
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
    real, late = networkd.WpaCtrl.events, []
    def events(ctrl):  # a late reply, once: wifi_state is empty until the next status
      if late:
        return real(ctrl)
      late.append(True)
      self.wm._publish(WifiState())
      self.wm._save_tethering_password("new password")
      raise TimeoutError
    with mock.patch.object(networkd.WpaCtrl, "events", side_effect=events, autospec=True):
      self.wait(lambda: self.wm.tethering_password == "new password")
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid or self.wpa.current is None)
    assert self.wpa.current is None or self.wpa.nets[self.wpa.current]["psk"] == networkd.wpa_psk(self.wm._tethering_ssid, "new password")

  def test_unreadable_keyfile(self):  # sudo failed. It isn't forgotten
    self.connect("home")
    self.wm.stop()
    real, failed = networkd.sudo, []
    def sudo(*cmd):
      if cmd[0] == "cat" and not failed:
        failed.append(cmd)
        raise subprocess.CalledProcessError(1, cmd)
      return real(*cmd)
    with mock.patch.object(networkd, "sudo", sudo):
      self.start()
      self.wait(lambda: self.wm.connected_ssid == "home")
    assert failed and self.wm.is_connection_saved("home")

  def test_unreadable_hotspot_file(self):
    self.wm.set_tethering_password("old password")
    self.wait(lambda: self.wm.tethering_password == "old password")
    self.wm.set_tethering_active(True)
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
    real, left = networkd.sudo, []
    def sudo(*cmd):
      if cmd[0] == "cat" and left:
        raise subprocess.CalledProcessError(left.pop(), cmd)
      return real(*cmd)
    with mock.patch.object(networkd, "sudo", sudo):
      left += [1, 1]  # it reads them twice
      self.wm.set_tethering_password("new password")
      self.wait(lambda: not left)
      self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
      assert self.wm.tethering_password == "old password" and self.wpa.current is not None
      for n in (1, 2):  # any of the reads at the start
        self.wm.stop()
        left += [1] * n
        self.start()
        self.wait(lambda: self.wm.tethering_password)
        assert self.wm.tethering_password == "old password" and not left
    self.wm.set_tethering_password("new password")
    self.wait(lambda: self.wm.tethering_password == "new password")
    assert [networkd.get_password(cp) for cp in networkd.read_keyfiles().values()] == ["new password"]

  def test_hotspot_password_not_saved(self):  # it stays on with the old one
    self.wm.set_tethering_active(True)
    self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
    old, nid = self.wm.tethering_password, self.wpa.current
    for bad in ("", "short", "x" * 64, "€" * 22):
      self.wm.set_tethering_password(bad)
    self.wait(self.wm._requests.empty)
    assert self.wm.tethering_password == old and self.wpa.current == nid and not networkd.read_keyfiles()
    with mock.patch.object(networkd, "write_keyfile", side_effect=OSError) as write:  # /data is full
      self.wm.set_tethering_password("new password")
      self.wait(lambda: write.called)
      self.wait(lambda: self.wpa.current not in (None, nid) and self.wm.connected_ssid == self.wm._tethering_ssid)
    assert self.wm.tethering_password == old and self.wpa.current is not None
    assert self.wpa.nets[self.wpa.current]["psk"] == networkd.wpa_psk(self.wm._tethering_ssid, old)

  def test_damaged_hotspot_file(self):  # never the default password, which everyone knows
    networkd.write_keyfile(networkd.new_keyfile(self.wm._tethering_ssid, "€" * 22, hotspot=True))
    self.wm.stop()
    self.start()
    self.wait(lambda: self.wm.tethering_password)
    assert self.wm.tethering_password != wifi_manager.DEFAULT_TETHERING_PASSWORD
    self.wm.set_tethering_password("new password")
    self.wait(lambda: self.wm.tethering_password == "new password")
    self.wm.stop()
    self.start()
    self.wait(lambda: self.wm.tethering_password)
    assert self.wm.tethering_password == "new password"

  def test_hotspot_password_with_new_dongle_id(self):  # it's in the name
    self.wm.stop()
    default, ssid = wifi_manager.DEFAULT_TETHERING_PASSWORD, self.wm._tethering_ssid
    for files, password in (([("weedle-0123", "password")], "password"), ([("weedle-0123", "older one"), ("weedle-4567", "password")], "password"),
                            ([("weedle-0123", "password"), ("weedle-4567", default)], "password"), ([("weedle-0123", default)], default),
                            ([(ssid, "password"), ("weedle-0123", "newer one")], "password")):
      with self.subTest(files):
        for i, (name, pw) in enumerate(files):
          path = networkd.write_keyfile(networkd.new_keyfile(name, pw, hotspot=True), f"{self.keyfiles}/{i}.nmconnection")
          os.utime(path, (i, i))
        cp = self.wm._hotspot()[1]
        assert (networkd.keyfile_ssid(cp), networkd.get_password(cp)) == (ssid, password)
        for file in Path(self.keyfiles).glob("*"):
          file.unlink()
    networkd.write_keyfile(networkd.new_keyfile("weedle-0123", default, hotspot=True))
    Path(self.keyfiles, "damaged.nmconnection").touch()
    assert networkd.get_password(self.wm._hotspot()[1]) != default

  def test_keyfile_never_readable(self):  # a client's or the hotspot's, we don't know. Wi-Fi works
    self.connect("home")
    self.wm.stop()
    bad = networkd.write_keyfile(networkd.new_keyfile("cafe", "password-cafe"))
    real, broken = networkd.sudo, [True]
    def sudo(*cmd):
      if broken and cmd == ("cat", bad):
        raise subprocess.CalledProcessError(1, cmd)
      return real(*cmd)
    with mock.patch.object(networkd, "sudo", sudo):
      self.start()
      self.wait(lambda: self.wm.connected_ssid == "home")
      assert self.wm.is_connection_saved("home") and self.wm.tethering_password == ""
      self.wm.set_tethering_active(True)  # not with the default
      self.wait(lambda: not self.wm.is_tethering_active())
      self.wait(lambda: self.wm.connected_ssid == "home")
      assert not any(n.get("mode") == "2" for n in self.wpa.nets.values())
      broken.clear()
      self.wm.set_tethering_active(True)
      self.wait(lambda: self.wm.connected_ssid == self.wm._tethering_ssid)
      self.wm.set_tethering_password("new password")
      self.wait(lambda: self.wm.tethering_password == "new password")
      broken.append(True)
      self.wm.stop()  # the hotspot's own can be read
      self.start()
      self.wait(lambda: self.wm.tethering_password == "new password")

  def test_default_hotspot_password(self):  # only without a hotspot's file
    path = Path(self.keyfiles, "a.nmconnection")
    def is_default() -> bool:
      return networkd.get_password(self.wm._hotspot()[1]) == wifi_manager.DEFAULT_TETHERING_PASSWORD
    self.wm.stop()
    assert is_default()
    data = Path(networkd.write_keyfile(networkd.new_keyfile(self.wm._tethering_ssid, "password", hotspot=True), str(path))).read_bytes()
    for end in range(data.index(b"[ipv4]") + 1):  # cut off anywhere
      path.write_bytes(data[:end])
      assert not is_default(), data[:end]
    for bad in (bytes(len(data)), b"\xff" + data, b"what\n" + data, data.replace(b"[wifi]", b"[wi"), data.replace(b"mode=ap", b"mode"),
                data.replace(b"psk=password", b"psk="), data.replace(b"ssid=", b"sid=")):
      path.write_bytes(bad)
      assert not is_default(), bad
    lte = b"[connection]\ntype=gsm\n[gsm]\napn=\n[ipv4]\nmethod=auto\n"
    eap = b"[connection]\ntype=wifi\n[wifi]\nmode=infrastructure\nssid=work\n[wifi-security]\nkey-mgmt=wpa-eap\n[ipv4]\nmethod=auto\n"
    for other in (lte, eap, eap[:-30]):
      path.write_bytes(other)
      assert is_default(), other

  def test_leftover_attempt(self):
    self.wpa.psks["slow"] = "password-slow"
    self.wm.connect_to_network("slow", "password-slow")
    self.wm.stop()
    self.wpa.nets[99] = {"ssid": b"slow".hex(), "id_str": networkd.UNSAVED}
    self.start()
    self.wait(lambda: 99 not in self.wpa.nets)

  def test_killed_right_after_saving(self):
    with mock.patch.object(WifiManager, "_remove", side_effect=SystemExit):  # the thread is gone, as is
      self.wm.connect_to_network("home", "password-home")
      self.wait(lambda: self.saved_ssids() == ["home"] and not self.wm._thread.is_alive())
    self.start()
    self.wait(lambda: self.wm.connected_ssid == "home" and self.wm.is_connection_saved("home"))

  def test_newest_of_two_files(self):
    for password, t in (("old password", 1000), ("password-home", 2000)):
      os.utime(networkd.write_keyfile(networkd.new_keyfile("home", password)), (t, t))
      networkd.WpaCtrl().add_network({"id_str": '"0"', **networkd.client_settings("home", password, False)})
    self.wm.activate_connection("home")
    self.wait(lambda: self.wm.connected_ssid == "home")
    assert networkd.get_password(list(networkd.read_keyfiles().values())[-1]) == "password-home"

  def test_supplicant_restarts(self):
    self.connect("home")
    self.wpa.stop()
    self.wait(lambda: self.wm.wifi_state.status == ConnectStatus.DISCONNECTED)
    self.wpa = FakeSupplicant(self.path, self.wpa.psks)
    self.connect("cafe")

  def test_scan_results(self):
    bss = ((-80, "[WPA2-PSK-CCMP]", "x"), (-40, "[WPA2-PSK-CCMP]", "x"), (-100, "[ESS]", "open"), (-50, "[ESS]", "\\x00\\x00"), (-50, "[ESS]", ""))
    results: list[tuple[str, ...]] = [("0", str(dbm), flags, ssid) for dbm, flags, ssid in bss]
    nets = {n.ssid: (n.strength, n.security_type) for n in parse_scan_results(results, "hotspot")}
    assert nets == {"x": (100, SecurityType.WPA), "open": (0, SecurityType.OPEN)}
    for flags, expected in (("[WPA2-EAP-CCMP][ESS]", SecurityType.UNSUPPORTED), ("[RSN-SAE-CCMP][ESS]", SecurityType.UNSUPPORTED),
                            ("[RSN-PSK+SAE-CCMP][ESS]", SecurityType.WPA),
                            ("[RSN-SAE+PSK-SHA256-CCMP][ESS]", SecurityType.WPA), ("[WPA2-FT/PSK-CCMP][ESS]", SecurityType.UNSUPPORTED),
                            ("[WPA2-PSK+FT/PSK-CCMP][ESS]", SecurityType.WPA), ("[OWE-TRANS-OPEN][ESS]", SecurityType.OPEN),
                            ("[RSN-OWE-CCMP][OWE-TRANS][ESS]", SecurityType.UNSUPPORTED), ("[WEP][ESS]", SecurityType.UNSUPPORTED),
                            ("[WPS][ESS]", SecurityType.OPEN)):
      assert get_security_type(flags) == expected, re.escape(flags)
