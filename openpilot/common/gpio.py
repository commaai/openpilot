import glob
import os
import fcntl
import ctypes
from functools import cache

@cache
def _tlmm_gpio_base() -> int:
  for chip in sorted(glob.glob("/sys/class/gpio/gpiochip*")):
    try:
      with open(os.path.join(chip, "label")) as f:
        label = f.read().strip()
      if "pinctrl" in label or "3400000" in label:
        with open(os.path.join(chip, "base")) as f:
          return int(f.read().strip())
    except OSError:
      continue
  return 0

@cache
def _tlmm_gpiochip_id() -> int:
  for dev in sorted(glob.glob("/sys/bus/gpio/devices/gpiochip*")):
    try:
      compat_path = os.path.join(dev, "of_node", "compatible")
      if os.path.exists(compat_path):
        with open(compat_path, "rb") as f:
          compat = f.read()
        if b"sdm845-pinctrl" in compat or b"tlmm" in compat:
          return int(os.path.basename(dev).removeprefix("gpiochip"))
    except (OSError, ValueError):
      continue
  return 0

def _resolve_sysfs_pin(pin: int) -> int:
  if os.path.exists(f"/sys/class/gpio/gpio{pin}"):
    return pin
  base = _tlmm_gpio_base()
  resolved = pin + base
  if not os.path.exists(f"/sys/class/gpio/gpio{resolved}"):
    try:
      with open("/sys/class/gpio/export", "wb") as f:
        f.write(str(resolved).encode())
    except OSError:
      pass
  return resolved

def gpio_init(pin: int, output: bool) -> None:
  try:
    rpin = _resolve_sysfs_pin(pin)
    with open(f"/sys/class/gpio/gpio{rpin}/direction", 'wb') as f:
      f.write(b"out" if output else b"in")
  except Exception as e:
    print(f"Failed to set gpio {pin} direction: {e}")

def gpio_set(pin: int, high: bool) -> None:
  try:
    rpin = _resolve_sysfs_pin(pin)
    with open(f"/sys/class/gpio/gpio{rpin}/value", 'wb') as f:
      f.write(b"1" if high else b"0")
  except Exception as e:
    print(f"Failed to set gpio {pin} value: {e}")

def gpio_read(pin: int) -> bool | None:
  val = None
  try:
    rpin = _resolve_sysfs_pin(pin)
    with open(f"/sys/class/gpio/gpio{rpin}/value", 'rb') as f:
      val = bool(int(f.read().strip()))
  except Exception as e:
    print(f"Failed to set gpio {pin} value: {e}")

  return val

@cache
def get_irq_action(irq: int) -> list[str]:
  try:
    with open(f"/sys/kernel/irq/{irq}/actions") as f:
      actions = f.read().strip().split(',')
      return actions
  except FileNotFoundError:
    return []

def get_irqs_for_action(action: str) -> list[str]:
  ret = []
  with open("/proc/interrupts") as f:
    for l in f.readlines():
      irq = l.split(':')[0].strip()
      if irq.isdigit() and action in get_irq_action(irq):
        ret.append(irq)
  return ret

# *** gpiochip ***

class gpioevent_data(ctypes.Structure):
  _fields_ = [
    ("timestamp", ctypes.c_uint64),
    ("id", ctypes.c_uint32),
  ]

class gpioevent_request(ctypes.Structure):
  _fields_ = [
    ("lineoffset", ctypes.c_uint32),
    ("handleflags", ctypes.c_uint32),
    ("eventflags", ctypes.c_uint32),
    ("label", ctypes.c_char * 32),
    ("fd", ctypes.c_int)
  ]

def gpiochip_get_ro_value_fd(label: str, gpiochip_id: int, pin: int) -> int:
  GPIOEVENT_REQUEST_BOTH_EDGES = 0x3
  GPIOHANDLE_REQUEST_INPUT = 0x1
  GPIO_GET_LINEEVENT_IOCTL = 0xc030b404

  if gpiochip_id == 0:
    gpiochip_id = _tlmm_gpiochip_id()

  rq = gpioevent_request()
  rq.lineoffset = pin
  rq.handleflags = GPIOHANDLE_REQUEST_INPUT
  rq.eventflags = GPIOEVENT_REQUEST_BOTH_EDGES
  rq.label = label.encode('utf-8')[:31] + b'\0'

  fd = os.open(f"/dev/gpiochip{gpiochip_id}", os.O_RDONLY)
  fcntl.ioctl(fd, GPIO_GET_LINEEVENT_IOCTL, rq)
  os.close(fd)
  return int(rq.fd)
