import usb1

from openpilot.system.hardware.chestnut import monitoring

VID, PID, PRODUCT = 0x3801, 0x0001, "chestnut"
NO_DEVICE = -4  # LIBUSB_ERROR_NO_DEVICE (usb1 creates its error constants and subclasses at import time)


class Bus:
  """libusb as it behaves without udev: no hotplug events, so a context knows only the devices present when it was
  opened, and forgets one for good after an open of it fails with NO_DEVICE"""
  def __init__(self, devnum, changes=()):
    self.t = 0.
    self.devnum = devnum  # address of the bridge on the bus, None = not enumerated
    self.changes = sorted(changes)  # (time, devnum or None)
    self.sent = []  # (time, valid)
    self.contexts_opened = 0
    self.contexts_live = 0
    self.handles_live = 0

  def advance(self, dt):
    self.t += dt
    while self.changes and self.changes[0][0] <= self.t + 1e-9:
      self.devnum = self.changes.pop(0)[1]


def run(monkeypatch, bus, seconds):
  class Handle:
    def __init__(self, devnum):
      self.devnum, self.closed = devnum, False
      bus.handles_live += 1

    def controlRead(self, request_type, request, value, index, length, timeout=0):
      if self.closed or bus.devnum != self.devnum:
        raise usb1.USBError(NO_DEVICE)
      return bytes([0x10, 0x30, 0xd0, 0x07, 0]) if request == 0xC0 else bytes([0x78])

    def close(self):
      if not self.closed:
        self.closed = True
        bus.handles_live -= 1

  class Context:
    def __init__(self):
      self.known = set()
      self.is_open = False

    def open(self):
      self.known = set() if bus.devnum is None else {bus.devnum}
      self.is_open = True
      bus.contexts_opened += 1
      bus.contexts_live += 1
      return self

    def close(self):
      if self.is_open:
        self.is_open = False
        bus.contexts_live -= 1

    def __enter__(self):
      return self.open()

    def __exit__(self, *args):
      self.close()

    def openByVendorIDAndProductID(self, vendor_id, product_id, skip_on_error=False):
      for devnum in list(self.known):
        if devnum != bus.devnum:
          self.known.discard(devnum)
          raise usb1.USBError(NO_DEVICE)
        return Handle(devnum)
      return None

  class PubMaster:
    def __init__(self, services):
      pass

    def send(self, service, msg):
      bus.sent.append((bus.t, msg.valid))

  class SubMaster:
    def __init__(self, services):
      self.alive = self.valid = self.seen = dict.fromkeys(services, False)

    def update(self, timeout):
      pass

  class EndEvent:
    def is_set(self):
      return bus.t >= seconds - 1e-9

    def wait(self, dt):
      bus.advance(dt)
      return self.is_set()

  def usb_state():
    return [] if bus.devnum is None else [{'vendorId': VID, 'productId': PID, 'product': PRODUCT, 'busnum': 4, 'devnum': bus.devnum}]

  monkeypatch.setattr(monitoring.usb1, "USBContext", Context)
  monkeypatch.setattr(monitoring.messaging, "PubMaster", PubMaster)
  monkeypatch.setattr(monitoring.messaging, "SubMaster", SubMaster)
  monkeypatch.setattr(monitoring, "get_usb_state", usb_state)
  monkeypatch.setattr(monitoring, "is_chestnut_usb_id", lambda vid, pid, *args, **kwargs: (vid, pid) == (VID, PID))
  monkeypatch.setattr(monitoring, "CHESTNUT_USB_PRODUCT", PRODUCT)
  monitoring.chestnut_state_thread(EndEvent())
  return bus


def sent_after(bus, t):
  return [valid for (sent_t, valid) in bus.sent if sent_t >= t]


def test_steady_bridge(monkeypatch):
  bus = run(monkeypatch, Bus(2), 10.)
  assert len(bus.sent) >= 99 and all(valid for _, valid in bus.sent)
  assert bus.contexts_opened == 1


def test_bridge_enumerates_after_start(monkeypatch):
  bus = run(monkeypatch, Bus(None, [(3., 2)]), 10.)
  after = sent_after(bus, 5.)
  assert len(after) >= 45 and all(after)


def test_bridge_reenumerates(monkeypatch):
  bus = run(monkeypatch, Bus(2, [(3., None), (4., 3)]), 10.)
  after = sent_after(bus, 6.)
  assert len(after) >= 35 and all(after)


def test_exit_closes_handle_and_context(monkeypatch):
  bus = run(monkeypatch, Bus(None, [(2., 2), (2.5, None), (6., 4)]), 9.)
  assert bus.handles_live == 0 and bus.contexts_live == 0
