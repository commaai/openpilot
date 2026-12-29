from openpilot.system.networkd import Dhcp, DISCOVER, REQUEST, OFFER

XID = b"\x12\x34\x56\x78"


def ip_udp_wrap(bootp: bytes) -> bytes:
  # 20-byte IPv4 header (IHL=5 in the first nibble) + 8-byte UDP header, which Dhcp.receive strips off
  return b"\x45" + b"\x00" * 19 + b"\x00" * 8 + bootp


class FakeSock:
  def __init__(self, raw: bytes):
    self.raw = raw

  def recvfrom(self, _n: int):
    return self.raw, ("wlan0", 0x0800, 0, 0, b"\x00" * 6)


def make_dhcp(bootp: bytes) -> Dhcp:
  # skip __init__ so no AF_PACKET socket or root is needed; receive() only touches these
  d = object.__new__(Dhcp)
  d.sock = FakeSock(ip_udp_wrap(bootp))
  d.xid = XID
  d.started = 0.0
  d.message = (DISCOVER, {}, "0.0.0.0")
  return d


class TestDhcpReceive:
  def test_truncated_reply_matching_xid_is_ignored(self):
    # regression: a reply echoing our xid but cut off before yiaddr used to reach
    # socket.inet_ntoa(p[16:20]) with < 4 bytes and raise, killing the networkd loop for a second.
    bootp = b"\x00" * 4 + XID + b"\x00" * 8  # 16 bytes: xid present, nothing at offset 16
    assert make_dhcp(bootp).receive() is None

  def test_tiny_reply_matching_xid_is_ignored(self):
    bootp = b"\x00" * 4 + XID  # 8 bytes
    assert make_dhcp(bootp).receive() is None

  def test_just_under_options_threshold_is_ignored(self):
    bootp = bytearray(239)
    bootp[4:8] = XID
    assert make_dhcp(bytes(bootp)).receive() is None

  def test_wrong_xid_is_ignored(self):
    bootp = bytearray(260)
    bootp[4:8] = b"\xde\xad\xbe\xef"
    assert make_dhcp(bytes(bootp)).receive() is None

  def test_malformed_option_length_does_not_raise(self):
    # option 3 claims 255 bytes but the packet ends; the parser must not overrun or raise
    bootp = bytearray(240)
    bootp[4:8] = XID
    bootp += b"\x35\x01\x01" + b"\x03\xff" + b"\x00" * 2  # type=DISCOVER (not a reply), then a truncated option, no 0xff terminator
    assert make_dhcp(bytes(bootp)).receive() is None

  def test_valid_offer_is_parsed(self):
    # a well-formed OFFER (exactly at the 240-byte boundary) still drives the DISCOVER -> REQUEST step
    yiaddr = b"\x0a\x00\x00\x02"
    server = b"\x0a\x00\x00\x01"
    bootp = bytearray(240)
    bootp[4:8] = XID
    bootp[16:20] = yiaddr
    bootp += bytes([53, 1, OFFER]) + bytes([54, 4]) + server + b"\xff"

    d = make_dhcp(bytes(bootp))
    assert d.receive() is None
    kind, options, _ = d.message
    assert kind == REQUEST
    assert options[50] == yiaddr
    assert options[54] == server
