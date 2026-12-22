#!/usr/bin/env python3
"""
Runs Wi-Fi and Ethernet: starts wpa_supplicant with the saved networks and follows its state, with DHCP while it's a client, and an
address, dnsmasq and NAT while it's the hotspot. Ethernet only needs DHCP. The UI talks to wpa_supplicant, not to this.

Only the standard library, since AGNOS also ships this file by itself, as a service: for its setup, reset and updater, and for when
openpilot doesn't start. openpilot's copy takes over from that one, and that one again when openpilot's is gone. wpa_supplicant and
dnsmasq outlive both: a new networkd picks up where the last one was, and the network stays up.
"""
import configparser
import ctypes
import fcntl
import glob
import hashlib
import ipaddress
import itertools
import logging
import logging.handlers
import os
import re
import secrets
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import quote

IFACE = "wlan0"
METRICS = {"eth": 100, "wlan": 600}  # cellular is 1000
CTRL_PATH = f"/run/wpa_supplicant/{IFACE}"
UI_SOCKET = "openpilot-wifi-ui"
UNSAVED = '"new"'  # id_str of a network that hasn't worked yet. The saved ones have their metered setting there
KEYFILE_DIR = "/data/etc/NetworkManager/system-connections"
NETPLAN = Path("/data/etc/netplan")
NETPLAN_KEYFILES = Path("/run/NetworkManager/system-connections")
RUN = Path("/run/networkd")
DNSMASQ_PID = RUN / "dnsmasq.pid"
RESOLV_CONF = RUN / "resolv.conf"
JOINED = RUN / "ssid"  # the network that wlan0's address belongs to
FORWARDING = Path("/proc/sys/net/ipv4/ip_forward")

HOTSPOT_IP = "192.168.43.1"
HOTSPOT_RULES = {  # by table. Phones can connect out, and nobody in
  "nat": ["POSTROUTING", "-s", f"{HOTSPOT_IP}/24", "!", "-d", f"{HOTSPOT_IP}/24", "-j", "MASQUERADE"],
  "filter": ["FORWARD", "-o", IFACE, "-m", "conntrack", "!", "--ctstate", "ESTABLISHED,RELATED", "-j", "DROP"],
}

SO_ATTACH_FILTER = 26
UDP_68 = [  # BPF, so the rest of the traffic doesn't wake us: is it UDP, to port 68?
  (0x30, 0, 0, 9), (0x15, 0, 4, 17), (0xb1, 0, 0, 0), (0x48, 0, 0, 2), (0x15, 0, 1, 68), (0x06, 0, 0, 0xffff), (0x06, 0, 0, 0),
]
DISCOVER, OFFER, REQUEST, ACK, NAK = 1, 2, 3, 5, 6


_ESCAPES = {"\\": "\\", "s": " ", "n": "\n", "t": "\t", "r": "\r"}
_sock_ids = itertools.count()

log = logging.getLogger("networkd")


class WpaCtrl:
  """One connection to wpa_supplicant. Any OSError (a timeout too) means it's gone, along with its network ids."""
  def __init__(self, name: str = "networkd"):
    self.unread: list[str] = []
    self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
      self.sock.bind(f"\0{name}-{os.getpid()}-{next(_sock_ids)}")
      self.sock.connect(CTRL_PATH)
      self.sock.settimeout(5)
      self.ok("ATTACH")
    except OSError:
      self.sock.close()
      raise

  def request(self, cmd: str) -> str:
    self.sock.send(cmd.encode())
    while (reply := self.sock.recv(65536).decode("utf-8", "replace")).startswith("<"):
      self.unread.append(reply[3:])
    return reply.strip("\n")

  def events(self) -> list[str]:
    self.request("PING")  # they come before its reply
    events, self.unread = self.unread, []
    return events

  def ok(self, cmd: str) -> None:
    if (reply := self.request(cmd)) != "OK":
      raise ValueError(f"{' '.join(cmd.split()[:3])}: {reply}")

  def status(self) -> dict[str, str]:
    return dict(line.split("=", 1) for line in self.request("STATUS").splitlines() if "=" in line)

  def list_networks(self) -> list[list[str]]:
    """(id, ssid, bssid, flags) each. A reply holds 4 KB, so ask for more until there are none."""
    nets: list[list[str]] = []
    while page := self.request(f"LIST_NETWORKS LAST_ID={nets[-1][0] if nets else -1}").splitlines()[1:]:
      nets += [line.split("\t") for line in page]
    return nets

  def networks(self) -> dict[int, str]:
    return {int(n[0]): decode_ssid(n[1]) for n in self.list_networks()}

  def clean_up(self) -> None:
    """Back to the saved networks, all enabled: turns the hotspot off, and forgets what was only being tried"""
    for nid in self.networks():
      if self.request(f"GET_NETWORK {nid} id_str") == UNSAVED or self.request(f"GET_NETWORK {nid} mode") == "2":
        self.request(f"REMOVE_NETWORK {nid}")  # the UI may be at it too
    self.ok("ENABLE_NETWORK all")

  def scan_results(self) -> list[tuple[str, ...]]:
    """(id, signal level, flags, ssid) of all access points in range. Also paged: SCAN_RESULTS stops at 4 KB"""
    found: list[tuple[str, ...]] = []
    while page := re.findall(r"^id=(\d+)\nlevel=(.*)\nflags=(.*)\nssid=(.*)$",
                             self.request(f"BSS RANGE={int(found[-1][0]) + 1 if found else 0}- MASK=0x1881"), flags=re.M):
      found += page
    return found

  def add_network(self, settings: dict[str, str]) -> int:
    nid = int(self.request("ADD_NETWORK"))
    for key, value in settings.items():
      self.ok(f"SET_NETWORK {nid} {key} {value}")
    return nid


def decode_ssid(text: str) -> str:
  """Undo wpa_supplicant's printf_encode()"""
  special = {"n": b"\n", "r": b"\r", "t": b"\t", "e": b"\x1b"}
  raw = re.sub(rb'\\(x[0-9a-f]{2}|.)', lambda m: bytes.fromhex(m[1][1:].decode()) if len(m[1]) == 3 else special.get(m[1].decode(), m[1]), text.encode())
  return raw.decode("utf-8", "replace")


# *** keyfiles ***

def sudo(*cmd: str) -> str:
  """For the UI, which isn't root. NetworkManager only takes keyfiles that belong to root"""
  return subprocess.run(["sudo", *cmd], capture_output=True, check=True).stdout.decode()


def read_keyfiles(strict: bool = False) -> dict[str, configparser.ConfigParser]:
  """The saved Wi-Fi networks by path, the last used last. Strict: raises CalledProcessError if one can't be read.
  A damaged file that may have been the hotspot's is a hotspot without a name"""
  keyfiles = {}
  for path in sorted(filter(os.path.isfile, glob.glob(f"{KEYFILE_DIR}/*.nmconnection")), key=os.path.getmtime):
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    damaged = True
    try:
      text = sudo("cat", path)
      cp.read_string(re.sub(r" +$", lambda m: r"\s" * len(m[0]), text, flags=re.M))  # NetworkManager only escapes leading spaces
      damaged = is_hotspot(cp) or "ipv4" not in cp  # that comes last
      if cp.get("connection", "type", fallback="") == "wifi" and 0 < len(keyfile_ssid(cp).encode()) <= 32:
        get_password(cp)
        keyfiles[path] = cp
        continue
    except subprocess.CalledProcessError:
      if strict:
        raise
      continue
    except (configparser.Error, KeyError, ValueError):
      pass  # damaged, or for something else, like WPA-Enterprise
    if damaged and cp.get("wifi", "mode", fallback="") != "infrastructure":
      keyfiles[path] = configparser.ConfigParser()
      keyfiles[path]["wifi"] = {"mode": "ap"}
  return keyfiles


def _unescape(value: str) -> str:
  return re.sub(r"\\([\\sntr])", lambda m: _ESCAPES[m[1]], value)


def keyfile_ssid(cp: configparser.ConfigParser) -> str:
  value = cp.get("wifi", "ssid", fallback="")
  if re.fullmatch(r"(\d+;)+", value):  # not ASCII: a list of its bytes
    return bytes(int(b) & 0xff for b in value[:-1].split(";")).decode("utf-8", "replace")
  return _unescape(value).replace("\\;", ";")


def keyfile_id_str(cp: configparser.ConfigParser) -> str:
  metered = cp.get("connection", "metered", fallback="")
  return f'"{metered if metered in ("1", "2") else 0}"'


def is_hotspot(cp: configparser.ConfigParser) -> bool:
  return cp.get("wifi", "mode", fallback="") == "ap"


def new_keyfile(ssid: str, password: str, hidden: bool = False, hotspot: bool = False) -> configparser.ConfigParser:
  cp = configparser.ConfigParser(interpolation=None)
  cp["connection"] = {"id": "Hotspot" if hotspot else f"openpilot connection {quote(ssid)}", "uuid": str(uuid.uuid4()), "type": "wifi",
                      "autoconnect": str(not hotspot).lower(), "autoconnect-retries": "0"}
  cp["wifi"] = {"ssid": "".join(f"{b};" for b in ssid.encode()), "mode": "ap" if hotspot else "infrastructure", "hidden": str(hidden).lower()}
  if password:
    cp["wifi-security"] = {"key-mgmt": "wpa-psk"}
    set_password(cp, password)
  if hotspot:
    cp["wifi"]["band"] = "bg"
    cp["wifi-security"].update({"group": "ccmp;", "pairwise": "ccmp;", "proto": "rsn;"})
  # after the security: get_password() relies on it
  cp["ipv4"] = {"method": "shared", "address1": f"{HOTSPOT_IP}/24", "never-default": "true"} if hotspot else {"method": "auto", "dns-priority": "600"}
  cp["ipv6"] = {"method": "ignore"}
  return cp


def get_password(cp: configparser.ConfigParser) -> str:
  """"" if it's open. Never for a WPA network whose file is damaged, or we'd join anyone's open network of that name"""
  if "ipv4" in cp and not any(s.endswith("security") for s in cp.sections()):  # it also has a long name
    return ""
  password = _unescape(cp["wifi-security"]["psk"])
  if not 8 <= len(password.encode()) <= 64:
    raise ValueError("bad psk")
  return password


def set_password(cp: configparser.ConfigParser, password: str) -> None:
  cp["wifi-security"]["psk"] = password.replace("\\", "\\\\").replace(" ", "\\s")


def write_keyfile(cp: configparser.ConfigParser, path: str = "") -> str:
  with tempfile.NamedTemporaryFile("w") as f:
    cp.write(f, space_around_delimiters=False)
    f.flush()
    path = path or f"{KEYFILE_DIR}/{cp['connection']['uuid']}.nmconnection"
    install_keyfile(f.name, path)
  return path


def install_keyfile(src: str, path: str) -> None:
  # a rename, so a power cut leaves the old one or the new one. NetworkManager ignores hidden files
  dirname, name = os.path.split(path)
  cmd = 'install -m 600 "$0" "$1/.$2" && sync "$1/.$2" && mv "$1/.$2" "$1/$2" && sync "$1"'
  sudo("sh", "-c", cmd, src, dirname, name)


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

def run(*cmd: str, check: bool = True) -> bool:
  p = subprocess.run(cmd, capture_output=True, text=True)
  if check and p.returncode != 0:
    log.error("%s: %s", " ".join(cmd), p.stderr.strip())
  return p.returncode == 0


class Dhcp:
  """A DHCP client (RFC 2131) for one association. On packet sockets, since the kernel has no address to send from yet."""
  def __init__(self, iface: str, ip: str = ""):
    self.iface, self.metric = iface, str(METRICS[iface.rstrip("0123456789")])
    self.sock = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM)
    prog = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *op) for op in UDP_68))
    self.sock.setsockopt(socket.SOL_SOCKET, SO_ATTACH_FILTER, struct.pack("HP", len(UDP_68), ctypes.addressof(prog)))
    self.sock.bind((iface, 0x0800))
    self.mac = bytes.fromhex(Path(f"/sys/class/net/{iface}/address").read_text().strip().replace(":", ""))
    self.bound = ""
    self.start(ip)

  def start(self, ip: str = ""):
    """Ask for the address we had here, or for any"""
    self.ask(REQUEST if ip else DISCOVER, {50: socket.inet_aton(ip)} if ip else {})

  def ask(self, kind: int, options: dict[int, bytes], ip: str = "0.0.0.0", xid: bytes = b"", delay: float = 0):
    self.message = kind, options, ip
    self.xid = xid or secrets.token_bytes(4)
    self.tries = 0
    self.next_send = time.monotonic() + delay

  def send(self):
    kind, options, ip = self.message
    options = {53: bytes([kind]), **options, 12: socket.gethostname().encode(), 61: b"\x01" + self.mac, 55: bytes([1, 3, 6, 51])}
    opts = b"".join(bytes([k, len(v)]) + v for k, v in options.items())
    bootp = struct.pack("!4B4sH2x4s12x16s192x4s", 1, 1, 6, 0, self.xid, 1, socket.inet_aton(ip), self.mac, b"\x63\x82\x53\x63") + opts + b"\xff"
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
    self.start()
    flush(self.iface)

  def receive(self):
    p, sender = self.sock.recvfrom(2048)
    p = p[(p[0] & 0xf) * 4 + 8:]
    if p[4:8] != self.xid or p[28:34] != self.mac:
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
    if kind == bytes([OFFER]) and asked == DISCOVER and 54 in opts:
      self.ask(REQUEST, {50: p[16:20], 54: opts[54]}, xid=self.xid)
    elif kind == bytes([ACK]) and any(p[16:20]) and options.get(50, p[16:20]) == p[16:20]:
      lease = max(10, struct.unpack("!I", opts.get(51, b"\0\0\x0e\x10"))[0])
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
    masks, routers, dns = ([socket.inet_ntoa(a) for a in re.findall(b"(?s)....", opts.get(k, b"")) if any(a)] for k in (1, 3, 6))
    net = ipaddress.ip_interface(f"{ip}/{masks[0] if masks else 24}")
    if address(self.iface) not in ("", ip):
      flush(self.iface)
    # the kernel's own route for the subnet would be at metric 0, ahead of all others
    run("ip", "addr", "replace", str(net), "broadcast", "+", "dev", self.iface, "noprefixroute")
    run("ip", "route", "replace", str(net.network), "dev", self.iface, "src", ip, "metric", self.metric)
    if routers:
      run("ip", "route", "replace", "default", "via", routers[0], "dev", self.iface, "src", ip, "metric", self.metric, "onlink")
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


def address(iface: str) -> str:
  with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
    try:
      return socket.inet_ntoa(fcntl.ioctl(s, 0x8915, struct.pack("256s", iface.encode()))[20:24])  # SIOCGIFADDR
    except OSError:
      return ""


def flush(iface: str):
  run("ip", "-4", "addr", "flush", "dev", iface)
  set_dns(iface, [])


def take_from_networkmanager():
  if os.path.exists("/usr/lib/systemd/system/NetworkManager.service"):
    # until the next boot, so an older openpilot has it back then, with the same keyfiles
    run("systemctl", "mask", "--runtime", "--now", "NetworkManager", "wpa_supplicant")
  if any(NETPLAN.glob("*.yaml")):
    run("netplan", "generate")
  for netplan in NETPLAN_KEYFILES.glob("netplan-NM-*.nmconnection"):
    # AGNOS's NetworkManager keeps networks as netplan YAML, which only becomes keyfiles in /run
    try:
      install_keyfile(str(netplan), f"{KEYFILE_DIR}/{netplan.name}")
    except subprocess.CalledProcessError as e:
      log.warning("%s stays with netplan: %r", netplan, e)
      continue
    netplan.unlink()
    if (m := re.match(r"netplan-NM-([0-9a-f-]{36})", netplan.name)):
      (NETPLAN / f"90-NM-{m[1]}.yaml").unlink(missing_ok=True)


def start_supplicant() -> bool:
  run("pkill", "-9", "-x", "wpa_supplicant", check=False)  # it may be stuck
  networks = []
  for path, cp in read_keyfiles().items():
    if is_hotspot(cp):
      continue
    settings = client_settings(keyfile_ssid(cp), get_password(cp), cp.get("wifi", "hidden", fallback="") == "true")
    # nothing unchecked: one bad line and wpa_supplicant doesn't start
    settings |= {"id_str": keyfile_id_str(cp), "priority": str(int(os.path.getmtime(path)))}
    networks.append("network={\n" + "\n".join(f"{k}={v}" for k, v in settings.items()) + "\n}\n")
  conf = RUN / "wpa_supplicant.conf"
  conf.touch(mode=0o600)
  conf.write_text(f"ctrl_interface=DIR={os.path.dirname(CTRL_PATH)} GROUP=netdev\np2p_disabled=1\n" +
                  # when nothing is found, scan again after 2, 4, 8, 10 s. Join what the last scan of the UI found without another one
                  "autoscan=exponential:2:10\nscan_res_valid_for_connect=15\n" + "".join(networks))
  # -s: to the journal
  return run("wpa_supplicant", "-B", "-s", "-D", "nl80211", "-i", IFACE, "-c", str(conf))


def dnsmasq_running() -> bool:
  return run("pkill", "-0", "-F", str(DNSMASQ_PID), "-x", "dnsmasq", check=False)


def set_hotspot(on: bool, share: bool = False):
  run("sysctl", "net.ipv4.ip_forward=0")  # first: never without the rules
  run("pkill", "-F", str(DNSMASQ_PID), "-x", "dnsmasq", check=False)
  DNSMASQ_PID.unlink(missing_ok=True)
  for table, rule in HOTSPOT_RULES.items():
    run("iptables", "-t", table, "-D", *rule, check=False)
  flush(IFACE)
  if on and all(run("iptables", "-t", table, "-A", *rule) for table, rule in HOTSPOT_RULES.items()):
    run("ip", "addr", "add", f"{HOTSPOT_IP}/24", "dev", IFACE)
    if share:
      run("sysctl", "net.ipv4.ip_forward=1")
    # last: if it runs, the rest is there too
    run("dnsmasq", "--conf-file=/dev/null", "--bind-interfaces", f"--interface={IFACE}", "--except-interface=lo", "--no-ping",
        "--dhcp-range=192.168.43.2,192.168.43.254,1h", f"--dhcp-leasefile={RUN}/dnsmasq.leases", f"--pid-file={DNSMASQ_PID}",
        f"--resolv-file={RESOLV_CONF}")  # it watches the directory for changes


class Networkd:
  def __init__(self):
    self.ctrl: WpaCtrl | None = None
    self.leases: dict[str, Dhcp] = {}
    self.addresses: dict[str, str] = {}  # the last by network
    self.network, self.mode = JOINED.read_text() if JOINED.exists() else "", ""
    self.trying: tuple[str, bool, list[list[str]]] = "", False, []  # while there's no address: joined this one, out of these
    self.trying_since = time.monotonic()
    self.started = float("-inf")  # wpa_supplicant

  def drop(self, iface: str):
    if (dhcp := self.leases.pop(iface, None)) is not None:
      dhcp.sock.close()
      if iface == IFACE:
        self.addresses[self.network] = dhcp.bound

  def ethernet(self):
    ifaces = {os.path.basename(p) for p in glob.glob("/sys/class/net/eth[0-9]")}
    for iface in ifaces | {i for i in self.leases if i != IFACE}:
      try:
        carrier = Path(f"/sys/class/net/{iface}/carrier").read_text() == "1\n"
        if carrier and iface not in self.leases:
          self.leases[iface] = Dhcp(iface, address(iface))
      except OSError:
        carrier = False  # it's down, or unplugged
        run("ip", "link", "set", iface, "up", check=False)
      if not carrier and (iface in self.leases or address(iface)):
        self.drop(iface)
        flush(iface)

  def wifi(self):
    adopted = self.ctrl is None
    ctrl = self.ctrl = self.ctrl or WpaCtrl()
    dhcp = self.leases.get(IFACE)
    events = ctrl.events()
    if any(e.startswith("CTRL-EVENT-CONNECTED") for e in events) and dhcp is not None and dhcp.bound:
      dhcp.start(dhcp.bound)  # roamed: is it still ours? If nobody says so, it isn't: this access point may have no router
      dhcp.expires = min(dhcp.expires, time.monotonic() + 45)
    if any(e.startswith("CTRL-EVENT-SSID-TEMP-DISABLED") and e.endswith("WRONG_KEY") for e in events):
      self.trying_since = min(self.trying_since, time.monotonic() - 40)  # a UI that's alive gives up by itself
    status = ctrl.status()
    up = status.get("wpa_state") == "COMPLETED"
    network, mode = (f"{status.get('id')} {status.get('ssid')}", status.get("mode", "")) if up else ("", "")
    if adopted or (network, mode) != (self.network, self.mode):
      log.info("%s %s", status.get("wpa_state"), network)
      self.drop(IFACE)
      if mode != "AP" and (self.mode == "AP" or address(IFACE) == HOTSPOT_IP):
        set_hotspot(False)
      elif not (adopted and up and network == self.network):
        flush(IFACE)
      if mode == "station":
        ip = address(IFACE)
        dhcp = self.leases[IFACE] = Dhcp(IFACE, ip or self.addresses.get(network, ""))
        dhcp.bound, dhcp.expires = ip, time.monotonic() + 45  # an adopted one has to be confirmed too
      self.network, self.mode = network, mode
      JOINED.write_text(network)
    share = status.get("id_str") == "share"
    if mode == "AP" and not (dnsmasq_running() and FORWARDING.read_text() == f"{int(share)}\n"):
      set_hotspot(True, share)

    if mode == "AP" or address(IFACE):
      self.trying = "", False, []
      return
    networks = ctrl.list_networks()
    enabled = [n[:2] for n in networks if "[DISABLED]" not in n[-1]]
    # the UI disables the saved networks while it tries one, for 30 s at most
    by_ui = len(enabled) < len(networks)
    trying = self.network, by_ui, enabled
    if (by_ui and trying != self.trying) or self.network != self.trying[0]:
      self.trying_since = time.monotonic()
    self.trying = trying
    late = time.monotonic() > self.trying_since + 45
    if by_ui and (late or UI_SOCKET.encode() not in Path("/proc/net/unix").read_bytes()):
      log.warning("the UI is gone, back to the saved networks")  # it died or hangs. Nobody else would enable them
      ctrl.clean_up()
    elif late and self.network:
      log.warning("%s gives no address, trying others", self.network)
      ctrl.request(f"BSSID_IGNORE {status.get('bssid')}")
      ctrl.ok("REASSOCIATE")
      self.trying_since = time.monotonic()

  def step(self):
    self.ethernet()
    has_wifi = os.path.exists(f"/sys/class/net/{IFACE}")
    if has_wifi:
      try:
        if not int(Path(f"/sys/class/net/{IFACE}/flags").read_text(), 16) & 1:
          run("ip", "link", "set", IFACE, "up", check=False)  # the driver took it down, or it was away
        self.wifi()
      except (OSError, ValueError) as e:
        log.warning("starting wpa_supplicant: %r", e)
        self.ctrl = None
        self.drop(IFACE)
        if start_supplicant() and time.monotonic() > self.started + 5:  # or it dies each time, then take a break
          self.started = time.monotonic()
          return
        if address(IFACE) or _dns.get(IFACE):
          flush(IFACE)  # so LTE takes over
    elif IFACE in self.leases:
      self.ctrl = None
      self.drop(IFACE)
      flush(IFACE)

    now = time.monotonic()
    socks = [d.sock for d in self.leases.values()] + ([self.ctrl.sock] if has_wifi and self.ctrl is not None else [])
    timeout = max(0., min([1. if has_wifi else 0.1] + [d.next_send - now for d in self.leases.values()]))
    if has_wifi and self.ctrl is not None and self.ctrl.unread:
      timeout = 0  # they came with a reply, so the socket doesn't have them anymore
    ready = select.select(socks, [], [], timeout)[0]
    for iface, dhcp in list(self.leases.items()):
      try:
        if dhcp.sock in ready:
          dhcp.receive()
        dhcp.step()
      except (IndexError, ValueError, struct.error) as e:
        log.warning("bad DHCP reply: %r", e)
      except OSError as e:
        log.warning("%s: %r", iface, e)  # it's going away


def main():
  if os.getuid() != 0:  # openpilot's
    # systemd would stop wpa_supplicant and dnsmasq along with openpilot. At shutdown it has to be before the modem turns off, so access
    # points hear that we left. They refuse us at first after the reboot otherwise
    scope = ["systemd-run", "--scope", "--collect", "--quiet", "-p", "After=wifi.service"]
    os.execvp("sudo", ["sudo", *scope, sys.executable, "-IB", os.path.abspath(__file__), "openpilot"])
  signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # another one takes over, so the launch script shouldn't start this one again
  logging.basicConfig(level=logging.INFO, format="networkd: %(message)s", handlers=[logging.handlers.SysLogHandler("/dev/log")])

  RUN.mkdir(exist_ok=True)
  lock = open(RUN / "lock", "a+")
  if len(sys.argv) > 1:
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      lock.seek(0)
      os.kill(int(lock.read()), signal.SIGTERM)  # AGNOS starts its own again, which waits here
  fcntl.flock(lock, fcntl.LOCK_EX)
  lock.truncate(0)
  lock.write(str(os.getpid()))
  lock.flush()

  try:
    take_from_networkmanager()
    networkd = Networkd()
    while True:
      networkd.step()
  except Exception:
    log.exception("exiting")
    raise


if __name__ == "__main__":
  main()
