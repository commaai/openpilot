import configparser
import glob
import json
import os
import socket
import subprocess
import time
from functools import cached_property, lru_cache
from pathlib import Path

from openpilot.cereal import log
from openpilot.common.esim.base import WEBBING_ICCID_PREFIX
from openpilot.common.utils import sudo_read, sudo_write
from openpilot.common.gpio import gpio_set, gpio_init, get_irqs_for_action
from openpilot.common.esim.base import LPABase
from openpilot.common.hardware.base import HardwareBase, ThermalConfig, ThermalZone
from openpilot.common.hardware.comma.pins import GPIO
from openpilot.common.hardware.comma.amplifier import Amplifier

MODEM_STATE_PATH = "/dev/shm/modem"

NetworkType = log.DeviceState.NetworkType
NetworkStrength = log.DeviceState.NetworkStrength


def _write_if_exists(val: str, path: str) -> None:
  if os.path.exists(path):
    sudo_write(val, path)


def _configure_mainline_gpu_devfreq(powersave_enabled: bool) -> None:
  devfreq_dir = "/sys/class/devfreq/5000000.gpu"
  gov_path = f"{devfreq_dir}/governor"
  if not os.path.exists(gov_path):
    return

  avail_gov_path = f"{devfreq_dir}/available_governors"
  avail_govs = Path(avail_gov_path).read_text().split() if os.path.exists(avail_gov_path) else []
  desired_gov = "simple_ondemand" if powersave_enabled else os.environ.get("QCOM_GPU_GOV", "simple_ondemand").strip()
  if avail_govs and desired_gov not in avail_govs:
    desired_gov = "simple_ondemand" if "simple_ondemand" in avail_govs else avail_govs[0]
  _write_if_exists(desired_gov, gov_path)

  max_freq_path = f"{devfreq_dir}/max_freq"
  if not os.path.exists(max_freq_path):
    return

  env_max = os.environ.get("QCOM_GPU_MAX_FREQ", "").strip()
  if env_max.isdigit():
    freq_hz = int(env_max)
    if freq_hz < 10000:
      freq_hz *= 1_000_000
    _write_if_exists(str(freq_hz), max_freq_path)
  else:
    avail_freq_path = f"{devfreq_dir}/available_frequencies"
    if os.path.exists(avail_freq_path):
      freqs = [int(f) for f in Path(avail_freq_path).read_text().split() if f.isdigit()]
      if freqs:
        _write_if_exists(str(max(freqs)), max_freq_path)


class _DrmGpuUsageTracker:
  def __init__(self, proc_root: str = "/proc", full_rescan_s: float = 10.0):
    self.proc_root = proc_root
    self.full_rescan_s = full_rescan_s
    self._drm_fds: set[tuple[str, str]] = set()
    self._seen_fds: dict[str, set[str]] = {}
    self._unreadable_pids: set[str] = set()
    self._last_full_scan: float = -full_rescan_s
    self._prev_clients: dict[str, int] = {}
    self._prev_ns: int | None = None

  def _scan_pid_fds(self, pid: str, force: bool = False) -> None:
    fd_dir = f"{self.proc_root}/{pid}/fd"
    try:
      cur_fds = set(os.listdir(fd_dir))
    except PermissionError:
      self._unreadable_pids.add(pid)
      return
    except OSError:
      self._seen_fds.pop(pid, None)
      return

    prev_fds = set() if force else self._seen_fds.get(pid, set())
    for fd in cur_fds - prev_fds:
      try:
        if os.readlink(f"{fd_dir}/{fd}").startswith("/dev/dri/"):
          self._drm_fds.add((pid, fd))
      except OSError:
        continue
    closed_fds = prev_fds - cur_fds
    for fd in closed_fds:
      self._drm_fds.discard((pid, fd))
    self._seen_fds[pid] = cur_fds

  def _read_clients(self, now_s: float) -> dict[str, int]:
    try:
      cur_pids = {p for p in os.listdir(self.proc_root) if p.isdigit()}
    except OSError:
      return {}

    force = (now_s - self._last_full_scan) >= self.full_rescan_s
    if force:
      self._drm_fds.clear()
      self._seen_fds.clear()
      self._unreadable_pids.clear()
      self._last_full_scan = now_s
    else:
      self._unreadable_pids.intersection_update(cur_pids)
      dead_pids = [pid for pid in self._seen_fds if pid not in cur_pids]
      for pid in dead_pids:
        del self._seen_fds[pid]
      if dead_pids:
        self._drm_fds = {(pid, fd) for pid, fd in self._drm_fds if pid in cur_pids}

    for pid in cur_pids:
      if pid in self._unreadable_pids:
        continue
      self._scan_pid_fds(pid, force=force)

    clients: dict[str, int] = {}
    stale: list[tuple[str, str]] = []
    for pid, fd in self._drm_fds:
      try:
        with open(f"{self.proc_root}/{pid}/fdinfo/{fd}") as f:
          cid = None
          ns = None
          for line in f:
            if line.startswith("drm-client-id:"):
              cid = line.split(":", 1)[1].strip()
            elif line.startswith("drm-engine-gpu:"):
              ns = int(line.split(":", 1)[1].strip().split()[0])
          if cid is not None and ns is not None:
            clients[cid] = max(clients.get(cid, 0), ns)
          else:
            stale.append((pid, fd))
      except (OSError, ValueError):
        stale.append((pid, fd))
    for item in stale:
      self._drm_fds.discard(item)
    return clients

  def sample(self) -> float:
    now_ns = time.monotonic_ns()
    clients = self._read_clients(now_ns * 1e-9)
    if self._prev_ns is None:
      self._prev_ns = now_ns
      self._prev_clients = clients
      return 0.0
    dt_ns = now_ns - self._prev_ns
    if dt_ns <= 0:
      return 0.0
    busy_ns = 0
    for cid, ns in clients.items():
      prev = self._prev_clients.get(cid)
      if prev is None:
        if ns <= dt_ns:
          busy_ns += ns
      elif ns > prev:
        busy_ns += ns - prev
    self._prev_ns = now_ns
    self._prev_clients = clients
    return min(100.0, max(0.0, 100.0 * busy_ns / dt_ns))


def affine_irq(val, action, quiet: bool = False):
  irqs = get_irqs_for_action(action)
  if len(irqs) == 0:
    if not quiet:
      print(f"No IRQs found for '{action}'")
    return 0

  # power save takes the big cores offline; their IRQs stay where the kernel moved them until the cores come back
  # and the IRQs are affined again
  online = Path(f"/sys/devices/system/cpu/cpu{val}/online")
  if online.exists() and online.read_text().strip() == "0":
    return 0

  for i in irqs:
    sudo_write(str(val), f"/proc/irq/{i}/smp_affinity_list")
  return len(irqs)


def affine_irqs(val, actions: tuple[str, ...]) -> None:
  found = 0
  for action in actions:
    found += affine_irq(val, action, quiet=True)
  if found == 0:
    print(f"No IRQs found for {actions}")

_hwmon: dict[str, tuple[Path | None, float]] = {}
def hwmon(name: str) -> Path | None:
  """the hwmon device with this name, hwmon numbering depends on probe order. None until its driver has probed, or on
  devices without it (the comma four has no INA231): the scan costs ~3 ms, so a miss is only scanned again after 10 s"""
  path, scanned = _hwmon.get(name, (None, -10.))
  if path is None and time.monotonic() - scanned >= 10.:
    path = next((Path(p).parent for p in sorted(glob.glob("/sys/class/hwmon/hwmon*/name")) if Path(p).read_text().strip() == name), None)
    _hwmon[name] = (path, time.monotonic())
  return path

@lru_cache
def get_device_type():
  # lru_cache and cache can cause memory leaks when used in classes
  with open("/sys/firmware/devicetree/base/model") as f:
    model = f.read().strip('\x00')
  return model.split('comma ')[-1]

def wpa_supplicant_cmd(cmd: str, timeout: float = 0.2) -> dict[str, str]:
  with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
    sock.settimeout(timeout)
    sock.bind(f"\0openpilot-wpa-{os.getpid()}-{time.monotonic_ns()}")
    sock.connect("/run/wpa_supplicant/wlan0")
    sock.send(cmd.encode())

    while True:
      out = sock.recv(8192).decode("utf-8", "replace")
      if out.startswith("<"):
        continue
      if out.startswith("FAIL"):
        return {}
      return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)

def get_default_route_iface():
  with open("/proc/net/route") as f:
    routes = [(int(route[6]), route[0]) for line in f.readlines()[1:] if (route := line.split())[1] == "00000000" and int(route[3], 16) & 0x1]
  return min(routes)[1] if routes else None

class HardwareComma(HardwareBase):
  """
    This platform covers the Snapdragon 845-based comma devices:
    - tici = comma three
    - tizi = comma 3X
    - mici = comma four

    We strictly use only the device codenames in this codebase for
    consistency, though all user-facing UI should use the product names.
  """

  @cached_property
  def amplifier(self):
    if self.get_device_type() == "mici":
      return None
    return Amplifier()

  def get_modem_state(self) -> dict:
    try:
      with open(MODEM_STATE_PATH) as f:
        return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
      return {}

  def get_os_version(self):
    with open("/VERSION") as f:
      return f.read().strip()

  def get_device_type(self):
    return get_device_type()

  def reboot(self, reason=None):
    subprocess.check_output(["sudo", "reboot"])

  def uninstall(self):
    Path("/data/__system_reset__").touch()
    os.sync()
    self.reboot()

  def get_serial(self):
    return self.get_cmdline()['androidboot.serialno']

  def get_voltage(self):
    with open(f"{hwmon('ina231')}/in1_input") as f:
      return int(f.read())

  def get_current(self):
    with open(f"{hwmon('ina231')}/curr1_input") as f:
      return int(f.read())

  def set_ir_power(self, percent: int):
    if self.get_device_type() == "tizi":
      return

    if os.path.exists("/sys/class/leds/ir:torch/brightness"):
      try:
        with open("/sys/class/leds/ir:torch/max_brightness") as f:
          max_b = int(f.read().strip())
      except OSError:
        max_b = 255
      value = int((percent / 100) * max_b)
      _write_if_exists(f"{value}\n", "/sys/class/leds/ir:torch/brightness")
      return

    value = int((percent / 100) * 300)
    with open("/sys/class/leds/led:switch_2/brightness", "w") as f:
      f.write("0\n")
    with open("/sys/class/leds/led:torch_2/brightness", "w") as f:
      f.write(f"{value}\n")
    with open("/sys/class/leds/led:switch_2/brightness", "w") as f:
      f.write(f"{value}\n")

  def get_network_type(self):
    try:
      if (iface := get_default_route_iface()):
        if iface.startswith('wlan'):
          return NetworkType.wifi
        if iface.startswith('eth'):
          return NetworkType.ethernet
    except Exception:
      pass

    ms = self.get_modem_state()
    if ms.get('connected'):
      nt = ms.get('network_type', '')
      if nt == 'nr':
        return NetworkType.cell5G
      elif nt == 'lte':
        return NetworkType.cell4G
      elif nt in ('utran', 'umts'):
        return NetworkType.cell3G
      elif nt == 'gsm':
        return NetworkType.cell2G
    return NetworkType.none

  def get_sim_info(self):
    ms = self.get_modem_state()
    sim_id = ms.get('iccid', '')
    return {
      'sim_id': sim_id,
      'mcc_mnc': ms.get('mcc_mnc') or None,
      'network_type': ["Unknown"],
      'sim_state': ["ABSENT"] if not sim_id else ["READY"],
      'data_connected': ms.get('connected', False),
    }

  def get_sim_lpa(self) -> LPABase:
    from openpilot.common.esim.lpa import LPA
    return LPA()

  def get_imei(self):
    return self.get_modem_state().get('imei', '')

  def get_network_info(self):
    if self.get_device_type() == "mici":
      return None

    ms = self.get_modem_state()
    return {
      'technology': ms.get('network_type', '').upper() if ms.get('network_type') else '',
      'operator': ms.get('operator', ''),
      'band': ms.get('band', ''),
      'channel': ms.get('channel', 0),
      'extra': ms.get('extra', ''),
      'state': ms.get('state', 'UNKNOWN'),
    }

  def parse_strength(self, percentage):
    if percentage < 25:
      return NetworkStrength.poor
    elif percentage < 50:
      return NetworkStrength.moderate
    elif percentage < 75:
      return NetworkStrength.good
    else:
      return NetworkStrength.great

  def get_network_strength(self, network_type):
    network_strength = NetworkStrength.unknown

    try:
      if network_type == NetworkType.none:
        pass
      elif network_type == NetworkType.ethernet:
        network_strength = NetworkStrength.great
      elif network_type == NetworkType.wifi:
        rssi = wpa_supplicant_cmd("SIGNAL_POLL").get("RSSI")
        if rssi is not None:
          dbm = int(rssi)
          if -100 < dbm <= 0:
            network_strength = self.parse_strength(120 + max(-100, min(-20, dbm)))
      else:  # Cellular
        network_strength = self.parse_strength(self.get_modem_state().get('signal_quality', 0))
    except Exception:
      pass

    return network_strength

  def get_network_metered(self, network_type) -> bool:
    if network_type in (NetworkType.cell2G, NetworkType.cell3G, NetworkType.cell4G, NetworkType.cell5G):
      if self.get_modem_state().get("iccid", "").startswith(WEBBING_ICCID_PREFIX):
        return True
      from openpilot.common.params import Params
      return Params().get_bool("GsmMetered")
    try:
      if network_type == NetworkType.wifi:
        ssid = wpa_supplicant_cmd("STATUS").get("ssid", "")
        if ssid:
          # wpa_supplicant escapes non-printable bytes as \xNN; NM keyfile stores ASCII SSIDs as a literal and others as a byte;byte; list
          ssid_bytes = ssid.encode().decode('unicode_escape').encode('latin-1')
          ssid_keyfile_list = ';'.join(str(b) for b in ssid_bytes) + ';'

          nm_dirs = ("/run/NetworkManager/system-connections", "/data/etc/NetworkManager/system-connections")
          for fpath in (p for d in nm_dirs for p in Path(d).glob("*.nmconnection")):
            raw = sudo_read(str(fpath))
            if not raw:
              continue
            cp = configparser.ConfigParser(interpolation=None)
            try:
              cp.read_string(raw)
              keyfile_ssid = cp.get("wifi", "ssid", fallback="")
              if keyfile_ssid != ssid and keyfile_ssid != ssid_keyfile_list:
                continue
              metered = cp.getint("connection", "metered", fallback=0)
            except (configparser.Error, ValueError):
              continue
            if metered == 1:  # NM_METERED_YES
              return True
            if metered == 2:  # NM_METERED_NO
              return False
            break
    except Exception:
      pass

    return super().get_network_metered(network_type)

  def get_modem_temperatures(self):
    return self.get_modem_state().get('temperatures', [])

  def get_current_power_draw(self):
    return (self.read_param_file(f"{hwmon('ina231')}/power1_input", int) / 1e6)

  def get_som_power_draw(self):
    return (self.read_param_file("/sys/class/power_supply/bms/voltage_now", int) * self.read_param_file("/sys/class/power_supply/bms/current_now", int) / 1e12)

  def shutdown(self):
    subprocess.run("sudo poweroff", shell=True)

  def get_thermal_config(self):
    intake, exhaust, gnss, bottomSoc = None, None, None, None
    if self.get_device_type() == "mici":
      gnss = ThermalZone("gnss")
      intake = ThermalZone("intake")
      exhaust = ThermalZone("exhaust")
      bottomSoc = ThermalZone("bottom_soc")

    zone_types = set()
    try:
      for p in glob.glob("/sys/devices/virtual/thermal/thermal_zone*/type"):
        zone_types.add(Path(p).read_text().strip())
    except OSError:
      pass

    if "cpu0-thermal" in zone_types:
      pmic_zones = [ThermalZone("pm8998-thermal")]
      if "pm8005-thermal" in zone_types:
        pmic_zones.append(ThermalZone("pm8005-thermal"))
      return ThermalConfig(cpu=[ThermalZone(f"cpu{i}-thermal") for i in range(8)],
                           gpu=[ThermalZone("gpu-top-thermal"), ThermalZone("gpu-bottom-thermal")],
                           dsp=ThermalZone("q6-hvx-thermal"),
                           memory=ThermalZone("mem-thermal"),
                           pmic=pmic_zones,
                           intake=intake,
                           exhaust=exhaust,
                           gnss=gnss,
                           bottomSoc=bottomSoc)

    return ThermalConfig(cpu=[ThermalZone(f"cpu{i}-silver-usr") for i in range(4)] +
                             [ThermalZone(f"cpu{i}-gold-usr") for i in range(4)],
                         gpu=[ThermalZone("gpu0-usr"), ThermalZone("gpu1-usr")],
                         dsp=ThermalZone("compute-hvx-usr"),
                         memory=ThermalZone("ddr-usr"),
                         pmic=[ThermalZone("pm8998_tz"), ThermalZone("pm8005_tz")],
                         intake=intake,
                         exhaust=exhaust,
                         gnss=gnss,
                         bottomSoc=bottomSoc)

  def set_display_power(self, on):
    try:
      with open("/sys/class/backlight/panel0-backlight/bl_power", "w") as f:
        f.write("0" if on else "4")
    except Exception:
      pass

  def set_screen_brightness(self, percentage):
    try:
      with open("/sys/class/backlight/panel0-backlight/max_brightness") as f:
        max_brightness = float(f.read().strip())

      val = int(percentage * (max_brightness / 100.))
      with open("/sys/class/backlight/panel0-backlight/brightness", "w") as f:
        f.write(str(val))
    except Exception:
      pass

  def get_screen_brightness(self):
    try:
      with open("/sys/class/backlight/panel0-backlight/max_brightness") as f:
        max_brightness = float(f.read().strip())

      with open("/sys/class/backlight/panel0-backlight/brightness") as f:
        return int(float(f.read()) / (max_brightness / 100.))
    except Exception:
      return 0

  def set_power_save(self, powersave_enabled):
    # amplifier, 100mW at idle
    if self.amplifier is not None:
      self.amplifier.set_global_shutdown(amp_disabled=powersave_enabled)
      if not powersave_enabled:
        self.amplifier.initialize_configuration()

    # *** CPU config ***

    # offline big cluster
    for i in range(4, 8):
      val = '0' if powersave_enabled else '1'
      sudo_write(val, f'/sys/devices/system/cpu/cpu{i}/online')

    for n in ('0', '4'):
      if powersave_enabled and n == '4':
        continue
      avail_path = f'/sys/devices/system/cpu/cpufreq/policy{n}/scaling_available_governors'
      avail = Path(avail_path).read_text().split() if os.path.exists(avail_path) else []
      if powersave_enabled:
        gov = 'ondemand' if ('ondemand' in avail or not avail) else ('schedutil' if 'schedutil' in avail else avail[0])
      else:
        desired_gov = os.environ.get('QCOM_CPU_GOV', 'schedutil').strip() or 'schedutil'
        if not avail or desired_gov in avail:
          gov = desired_gov
        elif 'schedutil' in avail:
          gov = 'schedutil'
        elif 'performance' in avail:
          gov = 'performance'
        else:
          gov = avail[0]
      _write_if_exists(gov, f'/sys/devices/system/cpu/cpufreq/policy{n}/scaling_governor')
      if not powersave_enabled:
        if gov == 'schedutil':
          rate_limit_us = os.environ.get('QCOM_CPU_RATE_LIMIT_US', '500').strip() or '500'
          _write_if_exists(rate_limit_us, f'/sys/devices/system/cpu/cpufreq/policy{n}/schedutil/rate_limit_us')
        # cap max core freq to 1689 Mhz
        _write_if_exists('1689600', f'/sys/devices/system/cpu/cpufreq/policy{n}/scaling_max_freq')

    _configure_mainline_gpu_devfreq(powersave_enabled)

    # *** IRQ config ***

    # GPU, modeld core
    affine_irqs(7, ("kgsl-3d0", "gpu-irq"))

    # camerad core
    camera_irqs = (
      "a5", "cci", "cpas_camnoc", "cpas-cdm", "csid", "ife", "csid-lite", "ife-lite",
      "camss", "csid0", "csid1", "csid2", "vfe0", "vfe1", "vfe_lite",
      "ac4a000.cci",
      "acb3000.camss_msm_csiphy0", "acb3000.camss_msm_csiphy1", "acb3000.camss_msm_csiphy2",
      "acb3000.camss_msm_vfe0", "acb3000.camss_msm_vfe1", "acb3000.camss_msm_vfe2",
      "acb3000.camss_msm_csid0", "acb3000.camss_msm_csid1", "acb3000.camss_msm_csid2",
    )
    affine_irqs(6, camera_irqs)

  def get_gpu_usage_percent(self):
    try:
      if os.path.exists('/sys/class/kgsl/kgsl-3d0/gpubusy'):
        with open('/sys/class/kgsl/kgsl-3d0/gpubusy') as f:
          used, total = f.read().strip().split()
        return 100.0 * int(used) / int(total)
      if os.path.exists('/sys/class/drm/renderD128'):
        if not hasattr(self, '_drm_gpu_tracker'):
          self._drm_gpu_tracker = _DrmGpuUsageTracker()
        return self._drm_gpu_tracker.sample()
    except Exception:
      pass
    return 0

  def initialize_hardware(self):
    if self.amplifier is not None:
      self.amplifier.initialize_configuration()

    # Allow hardwared to write engagement status to kmsg
    subprocess.run("sudo chmod a+w /dev/kmsg", shell=True)

    # Ensure fan gpio is enabled so fan runs until shutdown, also turned on at boot by the ABL
    gpio_init(GPIO.SOM_ST_IO, True)
    gpio_set(GPIO.SOM_ST_IO, True)

    # *** IRQ config ***

    # move these off the default core, and off the cores AGNOS keeps for everything but openpilot
    affine_irqs(2, ("msm_vidc", "venus"))                    # encoders
    affine_irqs(2, ("i2c_geni", "890000.i2c", "894000.i2c")) # sensors

    # *** GPU config ***
    # https://github.com/commaai/agnos-kernel-sdm845/blob/master/arch/arm64/boot/dts/qcom/sdm845-gpu.dtsi#L216
    affine_irqs(5, ("fts_ts", "ft6336u"))                    # touch
    affine_irq(5, "msm_drm", quiet=True)                     # display
    _write_if_exists("1", "/sys/class/kgsl/kgsl-3d0/min_pwrlevel")
    _write_if_exists("1", "/sys/class/kgsl/kgsl-3d0/max_pwrlevel")
    _write_if_exists("1", "/sys/class/kgsl/kgsl-3d0/force_bus_on")
    _write_if_exists("1", "/sys/class/kgsl/kgsl-3d0/force_clk_on")
    _write_if_exists("1", "/sys/class/kgsl/kgsl-3d0/force_rail_on")
    _write_if_exists("1000", "/sys/class/kgsl/kgsl-3d0/idle_timer")
    _write_if_exists("performance", "/sys/class/kgsl/kgsl-3d0/devfreq/governor")
    _write_if_exists("710", "/sys/class/kgsl/kgsl-3d0/max_clock_mhz")
    _configure_mainline_gpu_devfreq(powersave_enabled=False)

    # setup governors
    _write_if_exists("performance", "/sys/class/devfreq/soc:qcom,cpubw/governor")
    _write_if_exists("performance", "/sys/class/devfreq/soc:qcom,memlat-cpu0/governor")
    _write_if_exists("performance", "/sys/class/devfreq/soc:qcom,memlat-cpu4/governor")

    # *** VIDC (encoder) config ***
    _write_if_exists("N", "/sys/kernel/debug/msm_vidc/clock_scaling")
    _write_if_exists("Y", "/sys/kernel/debug/msm_vidc/disable_thermal_mitigation")

    # pandad core
    affine_irqs(3, ("spi_geni", "880000.spi"))                # SPI
    try:
      pid = subprocess.check_output(["pgrep", "-f", "spi0"], encoding='utf8').strip()
      subprocess.call(["sudo", "chrt", "-f", "-p", "1", pid])
      subprocess.call(["sudo", "taskset", "-pc", "3", pid])
    except subprocess.CalledProcessError as e:
      print(str(e))

  def get_modem_data_usage(self):
    ms = self.get_modem_state()
    return ms.get('tx_bytes', -1), ms.get('rx_bytes', -1)

  def reset_internal_panda(self):
    gpio_init(GPIO.STM_RST_N, True)
    gpio_init(GPIO.STM_BOOT0, True)

    gpio_set(GPIO.STM_RST_N, True)
    gpio_set(GPIO.STM_BOOT0, False)
    time.sleep(0.01)
    gpio_set(GPIO.STM_RST_N, False)

  def recover_internal_panda(self):
    gpio_init(GPIO.STM_RST_N, True)
    gpio_init(GPIO.STM_BOOT0, True)

    gpio_set(GPIO.STM_RST_N, True)
    gpio_set(GPIO.STM_BOOT0, True)
    time.sleep(0.01)
    gpio_set(GPIO.STM_RST_N, False)
    time.sleep(0.01)
    gpio_set(GPIO.STM_BOOT0, False)

if __name__ == "__main__":
  t = HardwareComma()
  t.initialize_hardware()
  t.set_power_save(False)
  print(t.get_sim_info())
