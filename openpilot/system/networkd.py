#!/usr/bin/env python3
"""
Owns Wi-Fi and Ethernet: runs wpa_supplicant with the saved networks, DHCP, and the hotspot. The UI sends it requests on a socket and
gets the whole state back. Nobody else changes wpa_supplicant's networks or the keyfiles (hardware.py reads its STATUS), and every start is from scratch.

Only the standard library, since AGNOS also ships this file by itself, as a service: for its setup, reset and updater, and for when
openpilot doesn't start. If openpilot's copy is another version, it replaces AGNOS's for as long as it runs.
"""
import configparser
import contextlib
import ctypes
import fcntl
import glob
import hashlib
import ipaddress
import json
import logging
import logging.handlers
import os
import re
import secrets
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

IFACE = "wlan0"
METRICS = {"eth": 100, "wlan": 600}  # cellular is 1000
CTRL_PATH = f"/run/wpa_supplicant/{IFACE}"
KEYFILE_DIR = "/data/etc/NetworkManager/system-connections"
NETPLAN = Path("/data/etc/netplan")
NETPLAN_KEYFILES = Path("/run/NetworkManager/system-connections")
RUN = Path("/run/networkd")
RESOLV_CONF = RUN / "resolv.conf"
SOCKET = RUN / "socket"

CONNECT_TIMEOUT = 30
ADDRESS_TIMEOUT = 45
SCAN_PERIOD = 5  # while the UI shows the networks

DEFAULT_HOTSPOT_PASSWORD = "swagswagcomma"
HOTSPOT_FREQUENCY = "2437"
HOTSPOT_IP = "192.168.43.1"
HOTSPOT_RULES = [  # (table, rule). Phones can connect out with their own addresses, and nobody in
  ("nat", ["POSTROUTING", "-s", f"{HOTSPOT_IP}/24", "!", "-d", f"{HOTSPOT_IP}/24", "-j", "MASQUERADE"]),
  ("filter", ["FORWARD", "-o", IFACE, "-m", "conntrack", "!", "--ctstate", "ESTABLISHED,RELATED", "-j", "DROP"]),
  ("filter", ["FORWARD", "-i", IFACE, "!", "-s", f"{HOTSPOT_IP}/24", "-j", "DROP"]),
]

SO_ATTACH_FILTER = 26
DISCOVER, OFFER, REQUEST, ACK, NAK = 1, 2, 3, 5, 6


_ESCAPES = {"\\": "\\", "s": " ", "n": "\n", "t": "\t", "r": "\r"}

log = logging.getLogger("networkd")


class WpaCtrl:
  """One connection to wpa_supplicant. Any OSError (a timeout too) means it's gone, along with its network ids."""
  def __init__(self):
    self.unread: list[str] = []
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    self.sock.bind("")  # Linux finds a free name
    self.sock.connect(CTRL_PATH)
    self.sock.settimeout(5)
    self.ok("ATTACH")

  def request(self, cmd: str) -> str:
    try:
      self.sock.send(cmd.encode())
      while (reply := self.sock.recv(65536).decode("utf-8", "replace")).startswith("<"):
        self.unread.append(reply[3:])
    except OSError:
      self.sock.close()  # a late reply would be taken for the next one's
      raise
    return reply.strip("\n")

  def ok(self, cmd: str) -> None:
    if (reply := self.request(cmd)) != "OK":
      raise ValueError(f"{' '.join(cmd.split()[:3])}: {reply}")

  def status(self) -> dict[str, str]:
    return dict(line.split("=", 1) for line in self.request("STATUS").splitlines() if "=" in line)

  def scan_results(self) -> list[tuple[str, ...]]:
    """(id, signal level, flags, ssid) of all access points in range. By tens: replies end at 4 KB, some in the middle of a network"""
    ids = re.findall(r"\d+", self.request("BSS RANGE=ALL MASK=0x1"))
    found: list[tuple[str, ...]] = []
    for tens in (ids[i:i + 10] for i in range(0, len(ids), 10)):
      found += re.findall(r"^id=(\d+)\nlevel=(.*)\nflags=(.*)\nssid=(.*)$", self.request(f"BSS RANGE={tens[0]}-{tens[-1]} MASK=0x1881"), flags=re.M)
    return [(*ap, decode_ssid(ssid)) for *ap, ssid in found]

  def add_network(self, settings: dict[str, str]) -> int:
    nid = int(self.request("ADD_NETWORK"))
    try:
      for key, value in settings.items():
        self.ok(f"SET_NETWORK {nid} {key} {value}")
    except ValueError:
      self.request(f"REMOVE_NETWORK {nid}")
      raise
    return nid


def decode_ssid(text: str) -> str:
  """Undo wpa_supplicant's printf_encode()"""
  special = {"n": b"\n", "r": b"\r", "t": b"\t", "e": b"\x1b"}
  raw = re.sub(rb'\\(x[0-9a-f]{2}|.)', lambda m: bytes.fromhex(m[1][1:].decode()) if len(m[1]) == 3 else special.get(m[1].decode(), m[1]), text.encode())
  return raw.decode("utf-8", "replace")


# *** keyfiles ***

def parse_keyfile(cp: configparser.ConfigParser, path: str) -> None:
  text = re.sub(r"^(\[|type=)802-11-wireless", r"\1wifi", Path(path).read_text(), flags=re.M)  # its other name
  cp.read_string(re.sub(r"(?<! ) +$", lambda m: r"\s" * len(m[0]), text, flags=re.M))  # NetworkManager only escapes leading spaces


def read_keyfiles() -> list[tuple[str, configparser.ConfigParser | None]]:
  """The saved Wi-Fi networks and hotspots, the last used last. None: it's damaged, and may have been the hotspot's"""
  keyfiles: list[tuple[str, configparser.ConfigParser | None]] = []
  for path in sorted(filter(os.path.isfile, glob.glob(f"{KEYFILE_DIR}/*.nmconnection")), key=os.path.getmtime):
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    damaged = True
    try:
      parse_keyfile(cp, path)
      damaged = is_hotspot(cp) or "ipv4" not in cp  # that comes last
      if cp.get("connection", "type", fallback="") == "wifi" and 0 < len(keyfile_ssid(cp).encode()) <= 32:
        get_password(cp)
        keyfiles.append((path, cp))
        continue
    except (OSError, configparser.Error, KeyError, ValueError):
      pass
    if cp.get("connection", "type", fallback="wifi") == "wifi":
      log.warning("skipping %s: it's damaged or not supported, like WPA-Enterprise", path)
    if damaged and cp.get("wifi", "mode", fallback="") != "infrastructure":
      keyfiles.append((path, None))
  return keyfiles


def hotspot_password() -> str:
  # everyone knows the default, so it's only for when there was no other
  hotspots = [cp for _, cp in read_keyfiles() if cp is None or is_hotspot(cp)]
  own = [p for cp in hotspots if cp is not None and (p := get_password(cp)) != DEFAULT_HOTSPOT_PASSWORD]
  if own or None not in hotspots:
    return own[-1] if own else DEFAULT_HOTSPOT_PASSWORD
  password = secrets.token_hex(8)
  with contextlib.suppress(OSError):  # /data is full
    write_keyfile(new_keyfile("weedle", password, hotspot=True), f"{KEYFILE_DIR}/hotspot.nmconnection")
  return password


def _unescape(value: str) -> str:
  return re.sub(r"\\([\\sntr])", lambda m: _ESCAPES[m[1]], value)


def keyfile_ssid(cp: configparser.ConfigParser) -> str:
  value = cp.get("wifi", "ssid", fallback="")
  if re.fullmatch(r"(\d+;)+", value):  # not ASCII: a list of its bytes
    return bytes(int(b) & 0xff for b in value[:-1].split(";")).decode("utf-8", "replace")
  return _unescape(value).replace("\\;", ";")


def is_hotspot(cp: configparser.ConfigParser) -> bool:
  return cp.get("wifi", "mode", fallback="") == "ap"


def new_keyfile(ssid: str, password: str, hidden: bool = False, hotspot: bool = False) -> configparser.ConfigParser:
  cp = configparser.ConfigParser(interpolation=None)
  cp["connection"] = {"id": "Hotspot" if hotspot else f"openpilot connection {quote(ssid)}", "uuid": str(uuid.uuid4()), "type": "wifi",
                      "autoconnect": str(not hotspot).lower(), "autoconnect-retries": "0"}
  cp["wifi"] = {"ssid": "".join(f"{b};" for b in ssid.encode()), "mode": "ap" if hotspot else "infrastructure", "hidden": str(hidden).lower()}
  if password:
    cp["wifi-security"] = {"key-mgmt": "wpa-psk", "psk": password.replace("\\", "\\\\").replace(" ", "\\s")}
  if hotspot:
    cp["wifi"]["band"] = "bg"
    cp["wifi-security"].update({"group": "ccmp;", "pairwise": "ccmp;", "proto": "rsn;"})
  # after the security: get_password() relies on it
  cp["ipv4"] = {"method": "shared", "address1": f"{HOTSPOT_IP}/24", "never-default": "true"} if hotspot else {"method": "auto", "dns-priority": "600"}
  cp["ipv6"] = {"method": "ignore"}
  return cp


def get_password(cp: configparser.ConfigParser) -> str:
  """"" if it's open. Never for a WPA network whose file is damaged, or we'd join anyone's open network of that name"""
  if "ipv4" in cp and "wifi-security" not in cp:
    return ""
  password = _unescape(cp["wifi-security"]["psk"])
  if not 8 <= len(password.encode()) <= 63 and not re.fullmatch(r"[0-9a-fA-F]{64}", password):
    raise ValueError("bad psk")
  return password


def write_keyfile(cp: configparser.ConfigParser, path: str, used: int | None = None) -> None:
  # a rename, so a power cut leaves the old one or the new one. NetworkManager ignores hidden files
  dirname, name = os.path.split(path)
  tmp = f"{dirname}/.{name}"
  with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
    cp.write(f, space_around_delimiters=False)
    f.flush()
    os.utime(f.fileno(), (used, used) if used is not None else None)
    os.fsync(f.fileno())
  os.rename(tmp, path)
  fd = os.open(dirname, os.O_RDONLY)
  os.fsync(fd)
  os.close(fd)


def client_settings(ssid: str, password: str, hidden: bool) -> dict[str, str]:
  """A network for wpa_supplicant"""
  security = {"key_mgmt": "WPA-PSK WPA-PSK-SHA256", "ieee80211w": "1", "psk": wpa_psk(ssid, password)} if password else {"key_mgmt": "NONE"}
  return {"ssid": ssid.encode().hex(), "scan_ssid": str(int(hidden)), **security}


def wpa_psk(ssid: str, password: str) -> str:
  # the key and not the passphrase, so there's nothing to quote
  if re.fullmatch(r"[0-9a-fA-F]{64}", password):
    return password
  return hashlib.pbkdf2_hmac("sha1", password.encode(), ssid.encode(), 4096, 32).hex()


# *** the daemon ***

def run(*cmd: str, may_fail: bool = False) -> bool:
  p = subprocess.run(cmd, capture_output=True, text=True)
  if p.returncode != 0 and not may_fail:
    log.error("%s: %s", " ".join(cmd), p.stderr.strip())
  return p.returncode == 0


def attach_filter(sock: socket.socket, mac: bytes):
  """BPF, so the rest of the traffic doesn't wake us: is it UDP, to port 68, about our MAC?"""
  high, low = struct.unpack("!IH", mac)
  ops = [(0x30, 0, 0, 9), (0x15, 0, 8, 17), (0xb1, 0, 0, 0), (0x48, 0, 0, 2), (0x15, 0, 5, 68), (0x40, 0, 0, 36), (0x15, 0, 3, high),
         (0x48, 0, 0, 40), (0x15, 0, 1, low), (0x06, 0, 0, 0xffff), (0x06, 0, 0, 0)]
  prog = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *op) for op in ops))
  sock.setsockopt(socket.SOL_SOCKET, SO_ATTACH_FILTER, struct.pack("HP", len(ops), ctypes.addressof(prog)))


class Dhcp:
  """A DHCP client (RFC 2131) for one association. On packet sockets, since the kernel has no address to send from yet."""
  def __init__(self, iface: str, ip: str):
    self.iface, self.metric = iface, str(METRICS[iface.rstrip("0123456789")])
    self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM)
    self.mac = bytes.fromhex(Path(f"/sys/class/net/{iface}/address").read_text().strip().replace(":", ""))
    attach_filter(self.sock, self.mac)
    self.sock.bind((iface, 0x0800))
    self.bound, self.expires = "", 0.
    self.start(ip)

  def start(self, ip: str):
    """Ask for the address we had here, or for any"""
    self.ask(REQUEST if ip else DISCOVER, {50: socket.inet_aton(ip)} if ip else {})

  def ask(self, kind: int, options: dict[int, bytes], ip: str = "0.0.0.0", xid: bytes = b"", delay: float = 0):
    self.message = kind, options, ip
    self.xid = xid or secrets.token_bytes(4)
    self.tries = 0
    self.next_send = time.monotonic() + delay
    self.started = self.started if xid else self.next_send

  def send(self):
    kind, options, ip = self.message
    options = {53: bytes([kind]), **options, 12: socket.gethostname().encode(), 61: b"\x01" + self.mac, 55: bytes([1, 3, 6, 51])}
    opts = b"".join(bytes([k, len(v)]) + v for k, v in options.items())
    secs = max(1, min(int(time.monotonic() - self.started), 0xffff))  # some servers ignore 0, and a second one waits for a few
    bootp = struct.pack("!4B4sH2x4s12x16s192x4s", 1, 1, 6, 0, self.xid, secs, socket.inet_aton(ip), self.mac, b"\x63\x82\x53\x63") + opts + b"\xff"
    bootp = bootp.ljust(300, b"\0")  # some relays drop shorter ones
    udp = struct.pack("!4H", 68, 67, 8 + len(bootp), 0) + bootp
    # renewals go to the server that gave the address: another router on the network may refuse it. Then to any, if ours is gone
    server, mac = self.server if ip != "0.0.0.0" and self.tries < 5 else (b"\xff" * 4, b"\xff" * 6)
    header = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 0, 0, 64, 17, 0, socket.inet_aton(ip), server)
    checksum = 0xffff - sum(struct.unpack("!10H", header)) % 0xffff
    now = time.monotonic()
    # the first packet after joining is often lost. Not many more: a slow server works them off one by one
    wait = (0.3, 2, 8, 16)[min(self.tries, 3)]
    if kind == REQUEST and 54 not in options:  # about an address we had
      wait = min(wait, 1) if self.tries < 4 else max(1, (self.expires - now) / 2)
    self.next_send = now + wait
    self.tries += 1
    self.sock.sendto(header[:10] + struct.pack("!H", checksum) + header[12:] + udp, (self.iface, 0x0800, 0, 0, mac))

  def step(self):
    if self.bound and time.monotonic() > self.expires:
      self.lose("expired")
    if time.monotonic() >= self.next_send:
      kind, options, ip = self.message
      if kind == REQUEST and ip == "0.0.0.0" and self.tries >= (3 if 54 in options else 2):
        self.ask(DISCOVER, {}, xid=self.xid)  # servers that don't know the address say nothing. A late ACK is still good
      self.send()

  def lose(self, why: str):
    log.warning("%s: lease %s", self.iface, why)
    self.bound = ""
    self.start("")
    flush(self.iface)

  def receive(self):
    p, sender = self.sock.recvfrom(2048)
    p = p[(p[0] & 0xf) * 4 + 8:]
    if p[4:8] != self.xid:
      return
    i, opts = 240, {}
    while i + 1 < len(p) and p[i] != 255:
      if p[i] == 0:
        i += 1
        continue
      opts[p[i]] = p[i + 2:i + 2 + p[i + 1]]
      i += 2 + p[i + 1]

    kind, ip = opts.get(53), socket.inet_ntoa(p[16:20])
    asked, options, _ = self.message
    if kind == bytes([OFFER]) and asked == DISCOVER and 54 in opts and any(p[16:20]):
      self.ask(REQUEST, {50: p[16:20], 54: opts[54]}, xid=self.xid)
    elif kind == bytes([ACK]) and any(p[16:20]) and options.get(50, p[16:20]) == p[16:20]:
      lease = max(10, int.from_bytes(opts.get(51, b"\0\0\x0e\x10")[:4], "big"))
      self.apply(ip, opts)
      self.expires = time.monotonic() + lease
      self.server = opts.get(54, b"\xff" * 4), sender[4]
      self.ask(REQUEST, {}, ip, delay=lease / 2)  # renews it
    elif kind == bytes([NAK]) and 54 in options:
      if opts.get(54) == options[54]:  # and not another router
        self.ask(DISCOVER, {}, delay=1)  # it offered that. It may go on like this
    elif kind == bytes([NAK]) and asked == REQUEST:
      self.lose("refused")

  def apply(self, ip: str, opts: dict[int, bytes]):
    routers, dns = ([socket.inet_ntoa(a) for a in re.findall(b"(?s)....", opts.get(k, b"")) if any(a)] for k in (3, 6))
    net = ipaddress.ip_interface(f"{ip}/{int.from_bytes(opts.get(1, b'')[:4], 'big').bit_count() or 24}")
    if self.bound not in ("", ip):
      flush(self.iface)
    # the kernel's own route for the subnet would be at metric 0, ahead of all others
    run("ip", "addr", "replace", str(net), "broadcast", "+", "dev", self.iface, "noprefixroute")
    run("ip", "route", "replace", str(net.network), "dev", self.iface, "src", ip, "metric", self.metric)
    if routers:
      run("ip", "route", "replace", "default", "via", routers[0], "dev", self.iface, "src", ip, "metric", self.metric, "onlink")
    else:
      run("ip", "route", "del", "default", "dev", self.iface, "metric", self.metric, may_fail=True)  # a renewal may take it away
    set_dns(self.iface, dns if routers else [])  # a car's or lab's Ethernet doesn't know the internet's names
    if ip != self.bound:
      log.info("%s has %s", self.iface, ip)
    self.bound = ip


_dns: dict[str, list[str]] = {}


def set_dns(iface: str, servers: list[str]):
  _dns[iface] = servers
  best = next((i for i in sorted(_dns) if _dns[i]), None)  # eth before wlan
  for _, i in socket.if_nameindex():
    if i in _dns:
      # its routes have the same metric everywhere, so only the best one has IPv6. Turning it on also starts it over for a new network
      run("sysctl", f"net.ipv6.conf.{i}.accept_ra=1", f"net.ipv6.conf.{i}.disable_ipv6={int(i != best)}")
  # without us it's systemd-resolved, which has cellular's servers from modem.py
  RESOLV_CONF.write_text("".join(f"nameserver {s}\n" for s in _dns[best]) + "options timeout:2\n" if best else "nameserver 127.0.0.53\n")
  target = Path("/etc/resolv.conf").resolve()
  if not target.exists():  # it's resolved's, which isn't up yet
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
  if not target.samefile(RESOLV_CONF):
    run("mount", "--bind", str(RESOLV_CONF), str(target))  # / is read-only


def flush(iface: str):
  run("ip", "-4", "addr", "flush", "dev", iface)
  with contextlib.suppress(OSError):  # /run is full. Everything else has to go on
    set_dns(iface, [])


def take_from_networkmanager():
  if os.path.exists("/usr/lib/systemd/system/NetworkManager.service"):
    # until the next boot, so an older openpilot has it back then, with the same keyfiles
    run("systemctl", "mask", "--runtime", "--now", "NetworkManager", "wpa_supplicant")
  if any(NETPLAN.glob("*.yaml")):
    run("netplan", "generate")
  for netplan in NETPLAN_KEYFILES.glob("netplan-NM-*.nmconnection"):
    # AGNOS's NetworkManager keeps networks as netplan YAML, which only becomes keyfiles in /run
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
      parse_keyfile(cp, str(netplan))
      ipv4 = dict(cp["ipv4"])  # last, so we see if a file was cut off
      del cp["ipv4"]
      cp["ipv4"] = ipv4
      write_keyfile(cp, f"{KEYFILE_DIR}/{netplan.name}")
    except (OSError, KeyError, ValueError, configparser.Error) as e:
      log.warning("%s stays with netplan: %r", netplan, e)
      continue
    netplan.unlink()
    (NETPLAN / f"90-NM-{netplan.name[11:47]}.yaml").unlink(missing_ok=True)  # by UUID


def stop_hotspot():
  run("sysctl", "net.ipv4.ip_forward=0")  # first: never without the rules
  run("pkill", "-f", f"^dnsmasq .*--interface={IFACE} ", may_fail=True)
  for table, rule in HOTSPOT_RULES:
    run("iptables", "-t", table, "-D", *rule, may_fail=True)


def start_hotspot(share: bool) -> subprocess.Popen | None:
  stop_hotspot()
  if not all(run("iptables", "-t", table, "-A", *rule) for table, rule in HOTSPOT_RULES):
    return None
  run("ip", "addr", "replace", f"{HOTSPOT_IP}/24", "dev", IFACE)
  if share:
    run("sysctl", "net.ipv4.ip_forward=1")
  return subprocess.Popen(["dnsmasq", "--keep-in-foreground", "--conf-file=/dev/null", "--bind-interfaces", f"--interface={IFACE}", "--except-interface=lo",
                           "--no-ping", "--clear-on-reload", "--dhcp-range=192.168.43.2,192.168.43.254,1h", f"--dhcp-leasefile={RUN}/dnsmasq.leases",
                           "--dhcp-authoritative",  # phones ask for the address they had before we rebooted, and wait long if nobody says yes
                           f"--resolv-file={RESOLV_CONF}"])  # it watches the directory for changes


@dataclass
class Client:
  """A UI"""
  seen: int = 0  # its requests. It ignores states from before its last one
  active: bool = False
  sent: bytes = b""


@dataclass
class Saved:
  nid: int
  path: str
  cp: configparser.ConfigParser
  address: str = ""


@dataclass
class Attempt:
  """What the user picked last, until it's joined or fails. The other networks are disabled"""
  ssid: str
  nid: int
  deadline: float
  cp: configparser.ConfigParser | None = None  # to save it with, if it's new


class Networkd:
  def __init__(self):
    self.ifindex = {IFACE: -1}
    self.leases: dict[str, Dhcp] = {}
    self.dnsmasq: subprocess.Popen | None = None
    self.hotspot_password = hotspot_password()
    self.used = 0  # when the last used network was
    self.networks: list[tuple[str, ...]] = []
    self.next_start = 0.
    self.last_scan = 0.

    SOCKET.unlink(missing_ok=True)
    self.server = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    self.server.bind(str(SOCKET))
    shutil.chown(SOCKET, "comma")  # 0755, and connecting needs w: only for it and root
    self.server.listen()
    self.clients: dict[socket.socket, Client] = {}

  # *** interfaces ***

  def drop(self, iface: str):
    flush(iface)  # first: if it fails, the next step tries again
    if (dhcp := self.leases.pop(iface, None)) is not None:
      dhcp.sock.close()
    if iface == IFACE and self.dnsmasq is not None:
      stop_hotspot()
      self.dnsmasq = None

  def reset(self, iface: str):
    """It's new or gone, or we've just started, or wpa_supplicant died"""
    if iface == IFACE:
      self.ctrl: WpaCtrl
      self.running = False
      self.saved: dict[str, Saved] = {}
      self.attempt: Attempt | None = None
      self.hotspot: tuple[str, bool] | None = None
      self.temporary: int | None = None  # the network of a new attempt or the hotspot
      self.network = ""  # the id of the one we're on
      self.ssid: str | None = None
      self.ip = ""
      self.metered = 0
      self.wrong_password = ""
      self.only_looked = False
      self.enable_at = float("inf")
      stop_hotspot()
    self.drop(iface)

  def ethernet(self, iface: str):
    try:
      carrier = Path(f"/sys/class/net/{iface}/carrier").read_text() == "1\n"
    except OSError:
      carrier = False  # it's down
      run("ip", "link", "set", iface, "up", may_fail=True)
    if carrier and iface not in self.leases:
      self.leases[iface] = Dhcp(iface, "")
    elif not carrier and iface in self.leases:
      self.drop(iface)

  def start_supplicant(self):
    run("pkill", "-9", "-x", "wpa_supplicant", may_fail=True)  # it may be stuck
    run("ip", "link", "set", IFACE, "down", may_fail=True)  # after a killed hotspot, the driver starts no other one before this
    conf = RUN / "wpa_supplicant.conf"
    # when nothing is found, scan again after 2, 4, 8, 10 s. Don't leave that to the firmware: if it crashes, nobody scans anymore.
    # Join what the last scan of the UI found without another one
    conf.write_text(f"ctrl_interface=DIR={os.path.dirname(CTRL_PATH)} GROUP=netdev\np2p_disabled=1\n" +
                    "autoscan=exponential:2:10\ndisable_scan_offload=1\nscan_res_valid_for_connect=15\n")
    run("wpa_supplicant", "-B", "-s", "-D", "nl80211", "-i", IFACE, "-c", str(conf))  # -s: to the journal
    self.ctrl = WpaCtrl()
    self.running = True
    for ssid, (path, cp) in {keyfile_ssid(cp): (path, cp) for path, cp in read_keyfiles() if cp is not None and not is_hotspot(cp)}.items():
      self.used = max(self.used, int(os.path.getmtime(path)))
      settings = client_settings(ssid, get_password(cp), cp.get("wifi", "hidden", fallback="") == "true")
      metered = cp.get("connection", "metered", fallback="")  # hardware.py reads it from id_str
      settings |= {"priority": str(int(os.path.getmtime(path)) - 2**31), "id_str": f'"{metered if metered in ("1", "2") else 0}"'}
      try:
        self.saved[ssid] = Saved(self.ctrl.add_network(settings), path, cp)
      except ValueError as e:
        log.warning("skipping %s: %r", path, e)
    self.ctrl.ok("ENABLE_NETWORK all")

  def wifi(self):
    ctrl = self.ctrl
    status = ctrl.status()
    events, ctrl.unread = ctrl.unread, []  # events come before the STATUS reply
    now = time.monotonic()
    state = status.get("wpa_state")
    up = state == "COMPLETED" or (state == "4WAY_HANDSHAKE" and status.get("id") == self.network)  # the access point wants a new key
    ap = status.get("mode") == "AP"
    network = status["id"] if up else ""
    self.ssid = decode_ssid(status["ssid"]) if "ssid" in status else None
    saved = self.saved.get(self.ssid or "")
    if network != self.network:
      log.info("%s %s %s", state, network, status.get("ssid"))
      self.drop(IFACE)
      self.network, self.no_address_since, self.last_scan = network, now, now
      if up and not ap:
        self.leases[IFACE] = Dhcp(IFACE, saved.address if saved else "")
    elif IFACE in self.leases and any(e.startswith("CTRL-EVENT-CONNECTED") for e in events):
      dhcp = self.leases[IFACE]
      dhcp.start(dhcp.bound)  # roamed: is it still ours? If nobody says so, it isn't: this access point may have no router
      dhcp.expires, self.last_scan = min(dhcp.expires, now + ADDRESS_TIMEOUT), now
    dhcp = self.leases.get(IFACE)
    if saved and dhcp:
      saved.address = dhcp.bound
    if up and ap and self.hotspot is not None and (self.dnsmasq is None or self.dnsmasq.poll() is not None):
      self.dnsmasq = start_hotspot(self.hotspot[1])

    self.ip = HOTSPOT_IP if self.dnsmasq is not None else dhcp.bound if dhcp is not None else ""
    self.metered = int(status.get("id_str") or 0)
    if self.ip:
      self.no_address_since = now
    attempt = self.attempt
    if attempt is not None:
      wrong = any(re.match(rf"CTRL-EVENT-SSID-TEMP-DISABLED id={attempt.nid} .*reason=WRONG_KEY", e) for e in events)
      if self.ip and network == str(attempt.nid):
        self.joined(attempt)
      elif wrong or now > attempt.deadline:
        log.warning("%s: %s", attempt.ssid, "wrong password" if wrong else "timeout")
        self.cancel()
        self.wrong_password = attempt.ssid if wrong else ""
        self.ssid, self.ip, self.no_address_since = None, "", float("-inf")  # if it's a saved one without an address, leave it now
      else:
        self.ssid, self.ip = attempt.ssid, ""
    elif network and now > self.no_address_since + ADDRESS_TIMEOUT:
      log.warning("%s gives no address, trying others", self.ssid)
      ctrl.ok(f"DISABLE_NETWORK {network}")
      ctrl.ok("REASSOCIATE")
      self.enable_at = now + 15
    elif now > self.enable_at and (not network or self.ip):  # while the next one is tried, a third would never get its turn
      ctrl.ok("ENABLE_NETWORK all")
      self.enable_at = float("inf")

    active = any(c.active for c in self.clients.values())
    if active and any(e.startswith("CTRL-EVENT-SCAN-RESULTS") for e in events):
      self.networks = ctrl.scan_results()
    if not up and any(e.startswith("CTRL-EVENT-SCAN-FAILED") for e in events):  # at a start: the last wpa_supplicant's still runs
      self.only_looked, self.last_scan = True, now - SCAN_PERIOD + 1
    if now > self.last_scan + SCAN_PERIOD and self.hotspot is None and (not up or self.ip) and (active or (self.only_looked and not up)):
      self.last_scan = now  # not with the hotspot on or during DHCP: a scan leaves the channel, and packets get lost
      # once connected, only look: a plain SCAN may also switch to another access point. If the connection drops during that,
      # wpa_supplicant doesn't scan by itself anymore
      reply = ctrl.request("SCAN TYPE=ONLY" if up else "SCAN")
      self.only_looked = up or (self.only_looked and reply != "OK")

  # *** networks ***

  def cancel(self, enable: bool = True):
    """Back to the saved networks. Turns the hotspot off. Before a selection, don't enable them: while it joins one, wpa_supplicant may ignore it"""
    if self.temporary is not None:
      self.ctrl.request(f"REMOVE_NETWORK {self.temporary}")
      self.network = "?"  # the next one may get the same id, and be up at once
    self.attempt = self.hotspot = self.temporary = None
    self.enable_at = float("inf")
    if enable:
      self.ctrl.ok("ENABLE_NETWORK all")

  def select(self, ssid: str, nid: int, cp: configparser.ConfigParser | None = None):
    self.cancel(enable=False)
    self.ctrl.request("PING")  # discard events from before this selection, even if the id is reused
    self.ctrl.unread.clear()
    self.attempt = Attempt(ssid, nid, time.monotonic() + CONNECT_TIMEOUT, cp)
    self.ctrl.ok(f"SELECT_NETWORK {nid}")

  def joined(self, attempt: Attempt):
    self.attempt = None
    if self.hotspot is not None:
      return
    self.temporary = None
    self.ctrl.ok("ENABLE_NETWORK all")
    # the last used first, also when the clock is behind, as it is until we're online
    self.used = max(int(time.time()), self.used + 1)  # noqa: TID251
    self.ctrl.ok(f"SET_NETWORK {attempt.nid} priority {self.used - 2**31}")
    if attempt.cp is not None:
      old = self.saved.get(attempt.ssid)
      path = old.path if old is not None else f"{KEYFILE_DIR}/{attempt.cp['connection']['uuid']}.nmconnection"
      self.saved[attempt.ssid] = Saved(attempt.nid, path, attempt.cp, self.ip)
      if old is not None:
        self.ctrl.ok(f"REMOVE_NETWORK {old.nid}")
    saved = self.saved[attempt.ssid]
    try:
      write_keyfile(saved.cp, saved.path, self.used)
    except OSError as e:
      log.warning("couldn't save %s: %r", attempt.ssid, e)  # /data is full. It works until the next start

  # *** the UI ***

  def do_connect(self, ssid: str, password: str, hidden: bool):
    cp = new_keyfile(ssid, password, hidden)
    get_password(cp)  # a bad one or a bad name doesn't cost the network we're on
    nid = self.ctrl.add_network({"id_str": '"0"', **client_settings(ssid, password, hidden)})
    self.select(ssid, nid, cp)
    self.temporary = nid

  def do_activate(self, ssid: str):
    self.select(ssid, self.saved[ssid].nid)

  def do_forget(self, ssid: str):
    for path, cp in read_keyfiles():
      if cp is not None and not is_hotspot(cp) and keyfile_ssid(cp) == ssid:
        os.unlink(path)
    if self.attempt is not None and self.attempt.ssid == ssid:
      self.cancel()
    if ssid in self.saved:
      self.ctrl.ok(f"REMOVE_NETWORK {self.saved.pop(ssid).nid}")
    if self.running and self.attempt is None and self.ctrl.status().get("wpa_state") != "COMPLETED":
      self.ctrl.ok("REASSOCIATE")  # with the last scan's results. By itself it scans again first

  def do_metered(self, ssid: str, metered: int):
    if (saved := self.saved.get(ssid)) is not None:
      saved.cp["connection"]["metered"] = f"{metered:d}"
      self.ctrl.ok(f'SET_NETWORK {saved.nid} id_str "{metered}"')
      write_keyfile(saved.cp, saved.path, int(os.path.getmtime(saved.path)))  # fails if /data is full. It works until the next start

  def do_hotspot(self, on: bool, ssid: str, share: bool):
    if not on:
      return self.cancel()
    nid = self.ctrl.add_network({"ssid": ssid.encode().hex(), "mode": "2", "frequency": HOTSPOT_FREQUENCY, "key_mgmt": "WPA-PSK",
                                 "proto": "RSN", "pairwise": "CCMP", "psk": wpa_psk(ssid, self.hotspot_password)})
    self.select(ssid, nid)
    self.temporary, self.hotspot = nid, (ssid, share)

  def do_hotspot_password(self, ssid: str, password: str):
    if not 8 <= len(password.encode()) <= 63:
      raise ValueError("bad hotspot password")
    old = [path for path, cp in read_keyfiles() if cp is not None and is_hotspot(cp)]
    cp = new_keyfile(ssid, password, hotspot=True)
    # over the oldest, and newer than the others also when the clock is behind: if the power goes now, it's the old password or this one
    used = max([int(time.time()), *(int(os.path.getmtime(path)) + 1 for path in old)])  # noqa: TID251
    write_keyfile(cp, old.pop(0) if old else f"{KEYFILE_DIR}/{cp['connection']['uuid']}.nmconnection", used)
    self.hotspot_password = password
    for path in old:
      os.unlink(path)
    if self.hotspot is not None:
      self.do_hotspot(True, *self.hotspot)

  def receive(self, sock: socket.socket):
    client = self.clients[sock]
    try:
      data = sock.recv(65536)
    except OSError:
      data = b""
    if not data:
      sock.close()
      del self.clients[sock]
      return
    client.seen += 1
    name, *args = json.loads(data)
    if name == "active":
      client.active = args[0]
      if client.active and self.running:
        self.networks = self.ctrl.scan_results()
    elif self.running or name in ("forget", "hotspot_password"):
      self.wrong_password = ""  # that was for an earlier one
      getattr(self, f"do_{name}")(*args)

  def publish(self):
    state = {"ssid": self.ssid, "connected": bool(self.ip), "ip": self.ip, "metered": self.metered,
             "networks": self.networks, "saved": list(self.saved), "wrong_password": self.wrong_password,
             "hotspot": self.hotspot is not None, "hotspot_password": self.hotspot_password}
    for sock, client in list(self.clients.items()):
      data = json.dumps({**state, "seen": client.seen}).encode()
      if data != client.sent:
        client.sent = data
        try:
          sock.send(data)
        except OSError:  # it hangs, or is gone. It connects again and gets everything
          sock.close()
          del self.clients[sock]

  def step(self):
    ifindex = {name: i for i, name in socket.if_nameindex() if re.fullmatch(f"{IFACE}|eth[0-9]", name)}
    for iface in ifindex | self.ifindex:
      if ifindex.get(iface) != self.ifindex.get(iface):
        self.reset(iface)
    self.ifindex = ifindex
    for iface in ifindex.keys() - {IFACE}:
      self.ethernet(iface)
    if IFACE in ifindex:
      try:
        if not int(Path(f"/sys/class/net/{IFACE}/flags").read_text(), 16) & 1:
          run("ip", "link", "set", IFACE, "up", may_fail=True)  # the driver took it down, or it was away
        if not self.running and time.monotonic() > self.next_start:
          self.next_start = time.monotonic() + 1
          self.start_supplicant()
        if self.running:
          self.wifi()
      except (OSError, ValueError) as e:
        log.warning("wpa_supplicant: %r", e)
        self.reset(IFACE)
    self.publish()

    socks = [self.server, *self.clients, *(d.sock for d in self.leases.values())]
    timeout = min([1. if IFACE in ifindex else 0.1] + [d.next_send - time.monotonic() for d in self.leases.values()])
    if self.running:
      socks.append(self.ctrl.sock)
      if self.ctrl.unread:
        timeout = 0  # they came with a reply, so the socket doesn't have them anymore
    ready = select.select(socks, [], [], max(0., timeout))[0]
    if self.server in ready:
      sock = self.server.accept()[0]
      sock.setblocking(False)
      self.clients[sock] = Client()
    for sock in self.clients.keys() & set(ready):
      self.receive(sock)
    for dhcp in list(self.leases.values()):
      if dhcp.sock in ready:
        dhcp.receive()
      dhcp.step()


def version() -> str:
  return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
  if os.getuid() != 0:  # openpilot's
    # systemd would stop wpa_supplicant and dnsmasq along with openpilot. At shutdown it has to be before the modem turns off, so access
    # points hear that we left. They refuse us at first after the reboot otherwise
    scope = ["systemd-run", "--scope", "--collect", "--quiet", "-p", "After=wifi.service"]
    os.execvp("sudo", ["sudo", *scope, sys.executable, "-IB", os.path.abspath(__file__), "openpilot"])
  # another one takes over, so the launch script shouldn't start this one again. That one repeats the signal, which would interrupt the exit
  signal.signal(signal.SIGTERM, lambda *_: (signal.signal(signal.SIGTERM, signal.SIG_IGN), sys.exit(0)))
  logging.basicConfig(level=logging.INFO, format="networkd: %(message)s", handlers=[logging.handlers.SysLogHandler("/dev/log")])

  RUN.mkdir(exist_ok=True)
  own = version()
  lock = open(RUN / "lock", "a+")
  if len(sys.argv) == 1:
    fcntl.flock(lock, fcntl.LOCK_EX)  # AGNOS's waits until openpilot's is gone
  while len(sys.argv) > 1:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
      break
    except BlockingIOError:
      lock.seek(0)
      pid, *running = lock.read().split() or ["", own]
      if running == [own] or own != version():  # it's as good as this one, or this one is old by now. The network stays up
        time.sleep(1)
        continue
      with contextlib.suppress(ProcessLookupError):
        os.kill(int(pid), signal.SIGTERM)
      time.sleep(0.05)  # AGNOS's may get the lock first, then that one has to go too
  if len(sys.argv) > 1 and (child := os.fork()):  # sudo passes on the SIGTERM it gets when openpilot stops. That ends here
    os._exit(os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]))
  lock.truncate(0)
  lock.write(f"{os.getpid()} {own}")
  lock.flush()

  take_from_networkmanager()
  networkd = Networkd()
  while True:
    try:
      networkd.step()
    except Exception:  # a bad request, packet or file. A start would drop the network
      log.exception("going on")
      time.sleep(1)


if __name__ == "__main__":
  main()
