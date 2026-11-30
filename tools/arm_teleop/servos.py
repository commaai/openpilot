import fcntl

from serial.tools import list_ports
import scservo_sdk as scs

JOINTS = ("Shoulder pan", "Shoulder lift", "Elbow", "Wrist flex", "Wrist roll", "Gripper")
IDS = tuple(range(1, 7))


def signed_position(value):
  return -(value & 0x7FFF) if value & 0x8000 else value


class Arm:
  def __init__(self, serial):
    self.serial = serial
    self.path = next(p.device for p in list_ports.comports() if (p.vid, p.pid, p.serial_number) == (0x1A86, 0x55D3, serial))
    self.port = scs.PortHandler(self.path)
    self.packet = scs.PacketHandler(0)
    self.error_codes = {}
    if not self.port.openPort():
      raise OSError(f"Could not open {self.path}")
    try:
      fcntl.flock(self.port.ser.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
      self.models = [self.read(i, 3, 2) for i in IDS]
      self.limits = [(self.read(i, 9, 2), self.read(i, 11, 2)) for i in IDS]
      self.modes = [self.read(i, 33, 1) for i in IDS]
      groups: dict[int, list[int]] = {}
      for i in IDS:
        groups.setdefault(self.read(i, 0, 2), []).append(i)
      self.readers = []
      for group in groups.values():
        reader = scs.GroupSyncRead(self.port, self.packet, 56, 2)
        for i in group:
          reader.addParam(i)
        self.readers.append((group, reader))
    except Exception:
      self.close()
      raise

  def check(self, result, error=0):
    if result != scs.COMM_SUCCESS:
      raise OSError(f"{self.serial}: {self.packet.getTxRxResult(result)}")
    if error:
      raise OSError(f"{self.serial}: {self.packet.getRxPacketError(error)}")

  def read(self, motor, address, size):
    fn = self.packet.read1ByteTxRx if size == 1 else self.packet.read2ByteTxRx
    value, result, error = fn(self.port, motor, address)
    self.check(result)
    return value

  @property
  def errors(self):
    return {JOINTS[i - 1]: self.packet.getRxPacketError(code) for i, code in self.error_codes.items()}

  @property
  def gripper_overload_only(self):
    return self.error_codes == {IDS[-1]: scs.ERRBIT_OVERLOAD}

  def positions(self):
    by_id = {}
    errors = {}
    for group, reader in self.readers:
      self.check(reader.txPacket())
      for i in group:
        data, result, error = self.packet.readRx(self.port, i, 2)
        self.check(result)
        if error:
          errors[i] = error
        by_id[i] = signed_position(data[0] | data[1] << 8)
    self.error_codes = errors
    return [by_id[i] for i in IDS]

  def write(self, motor, address, value, size=1):
    fn = self.packet.write1ByteTxRx if size == 1 else self.packet.write2ByteTxRx
    result, error = fn(self.port, motor, address, value)
    self.check(result, 0 if address == 40 and value == 0 else error)

  def torque(self, enabled):
    for i in IDS:
      self.write(i, 40, int(enabled))

  def torque_limits(self, limits):
    writer = scs.GroupSyncWrite(self.port, self.packet, 48, 2)
    for i, value in zip(IDS, limits, strict=True):
      value = int(value)
      writer.addParam(i, [value & 255, value >> 8])
    self.check(writer.txPacket())

  def targets(self, positions, *, gripper=True):
    writer = scs.GroupSyncWrite(self.port, self.packet, 42, 2)
    for i, value in zip(IDS, positions, strict=True):
      if i == IDS[-1] and not gripper:
        continue
      value = int(round(value))
      if not 0 <= value <= 4095:
        raise ValueError(f"Invalid target for motor {i}: {value}")
      writer.addParam(i, [value & 255, value >> 8])
    self.check(writer.txPacket())

  def close(self):
    self.port.closePort()
