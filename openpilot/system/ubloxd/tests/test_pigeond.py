from datetime import UTC, datetime
import struct
import time

from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.gpio import gpio_read
from openpilot.selfdrive.test.helpers import with_processes
from openpilot.system.manager.process_config import managed_processes
from openpilot.system.ubloxd import pigeond
from openpilot.common.hardware.comma.pins import GPIO


# TODO: test TTFF when we have good A-GNSS
class TestPigeond(OpenpilotTestCase):
  COMMA_HARDWARE_TEST = True

  def teardown_method(self):
    managed_processes['pigeond'].stop()

  @with_processes(['pigeond'])
  def test_frequency(self):
    sm = messaging.SubMaster(['ubloxRaw'])

    # setup time
    for _ in range(int(5 * SERVICE_LIST['ubloxRaw'].frequency)):
      sm.update()

    for _ in range(int(10 * SERVICE_LIST['ubloxRaw'].frequency)):
      sm.update()
      assert sm.all_checks()

  def test_startup_time(self):
    for _ in range(5):
      sm = messaging.SubMaster(['ubloxRaw'])
      managed_processes['pigeond'].start()

      start_time = time.monotonic()
      for __ in range(10):
        sm.update(1 * 1000)
        if sm.updated['ubloxRaw']:
          break
      assert sm.recv_frame['ubloxRaw'] > 0, "pigeond didn't start outputting messages in time"

      et = time.monotonic() - start_time
      assert et < 5, f"pigeond took {et:.1f}s to start"
      managed_processes['pigeond'].stop()

  def test_turns_off_ublox(self):
    for s in (0.1, 0.5, 1, 5):
      managed_processes['pigeond'].start()
      time.sleep(s)
      managed_processes['pigeond'].stop()

      assert gpio_read(GPIO.UBLOX_RST_N) == 0
      assert gpio_read(GPIO.GNSS_PWR_EN) == 0


DAY = 24 * 3600
UBX_MGA_INI = b"\xB5\x62\x13\x40"
INI_POSITION, INI_TIME = 0x01, 0x10
ASSIST_MESSAGE = pigeond.add_ubx_checksum(b"\xB5\x62\x13\x00\x01\x00\x00")


class FakePigeon:
  def __init__(self):
    self.sent: list[bytes] = []

  def send_with_ack(self, dat, ack=None, nack=None):
    self.sent.append(dat)

  def receive(self):
    return b""

  @property
  def aid(self) -> list[int]:
    """the kinds of the time and position messages, in order"""
    return [dat[6] for dat in self.sent if dat.startswith(UBX_MGA_INI)]


def put_last_position(age: float):
  msg = messaging.new_message('gpsLocationExternal', valid=True)
  msg.gpsLocationExternal.latitude = 12.5
  msg.gpsLocationExternal.longitude = -34.25
  msg.gpsLocationExternal.altitude = 10.
  msg.gpsLocationExternal.unixTimestampMillis = int((datetime.now(UTC).timestamp() - age) * 1000)
  Params().put("LastGPSPosition", msg.to_bytes(), block=True)


class TestPigeondAiding(OpenpilotTestCase):
  """What the receiver gets at the start, without a receiver"""

  def _run(self, monkeypatch, clock_valid: list[bool]) -> FakePigeon:
    """clock_valid: whether the clock is valid at the start and when the AssistNow data is there"""
    pigeon = FakePigeon()
    clock = iter(clock_valid)
    valid = False

    def init(p):
      nonlocal valid
      valid = next(clock)
      real_init(p)
      valid = next(clock)

    class NetworkSM(dict):
      def __init__(self, _):
        super().__init__(deviceState=log.DeviceState.new_message(networkType='wifi'))

      def update(self, _):
        pass

    real_init = pigeond.init
    monkeypatch.setattr(pigeond, "TTYPigeon", lambda: pigeon)
    monkeypatch.setattr(pigeond, "init", init)
    for name in ("set_power", "init_baudrate", "init_pigeon"):
      monkeypatch.setattr(pigeond, name, lambda _: None)
    monkeypatch.setattr(pigeond.signal, "signal", lambda *_: None)
    monkeypatch.setattr(pigeond, "system_time_valid", lambda: valid)
    monkeypatch.setattr(pigeond, "get_assistnow_messages", lambda: [ASSIST_MESSAGE])
    monkeypatch.setattr(pigeond.messaging, "SubMaster", NetworkSM)
    pigeond.run_receiving(duration=1)
    return pigeon

  def test_clock_valid_after_start(self, monkeypatch):
    # after a power loss the clock is not valid until the network gives the time
    put_last_position(age=60)
    pigeon = self._run(monkeypatch, [False, True])
    assert pigeon.sent[0] == ASSIST_MESSAGE
    assert pigeon.aid == [INI_TIME, INI_POSITION]
    latitude, longitude, altitude = struct.unpack("<iii", pigeon.sent[-1][10:22])
    assert (latitude, longitude, altitude) == (125000000, -342500000, 1000)

  def test_clock_valid_at_start(self, monkeypatch):
    put_last_position(age=60)
    pigeon = self._run(monkeypatch, [True, True])
    assert pigeon.aid == [INI_TIME, INI_POSITION] * 2

  def test_clock_never_valid(self, monkeypatch):
    put_last_position(age=60)
    assert self._run(monkeypatch, [False, False]).sent == []

  def test_no_position(self, monkeypatch):
    assert self._run(monkeypatch, [False, True]).aid == [INI_TIME]

  def test_old_position(self, monkeypatch):
    put_last_position(age=8 * DAY)
    assert self._run(monkeypatch, [False, True]).aid == [INI_TIME]

  def test_broken_position(self, monkeypatch):
    Params().put("LastGPSPosition", b"not a message", block=True)
    assert self._run(monkeypatch, [False, True]).aid == [INI_TIME]
