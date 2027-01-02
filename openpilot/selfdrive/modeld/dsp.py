"""Springbok's vision on the compute DSP (cDSP) through stock tinygrad ops_dsp.

Boots the cDSP and mounts its firmware partition if needed (AGNOS >= 21.1), ensures testsig, opens the DSP, verifies a known answer, and runs frames.
"""
import contextlib
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Any, NamedTuple

import numpy as np
from tinygrad.device import BufferSpec, Compiled
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.helpers import round_up
from tinygrad.renderer import TinyELF
from tinygrad.runtime import ops_dsp
from tinygrad.runtime.autogen import qcom_dsp

from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.helpers import load_arrays

SHELL_PATHS = (Path("/dsp/cdsp/fastrpc_shell_3"), Path("/tmp/dsp_firmware/cdsp/fastrpc_shell_3"))
SIGNATURE_DIR = Path("/data/dsp_signature")
TESTSIG_SIZE = 0x60d0  # deterministic byte size of generate_testsig._sign()
INPUT_SHAPE = (128, 256, 24)  # uint8, channels: narrow 0.2 s ago, narrow now, wide 0.2 s ago, wide now
INPUT_BYTES = 128 * 256 * 24
OUTPUT_BYTES = 32 * 512 * 2  # uint16
READY_TIMEOUT = 20.
NOLRU = BufferSpec(nolru=True)
SIG = ((None, AddrSpace.ALU, dtypes.int32, None), (None, AddrSpace.GLOBAL, None, None), (None, AddrSpace.GLOBAL, None, None))


class VisionResult(NamedTuple):
  tag: Any         # what came with the image
  raw: np.ndarray  # [32, 512] uint16 with one scale and zero (Vision.scale, Vision.zero)
  dsp_time: float


def ensure_dsp() -> Path:
  """Boot cDSP and mount its firmware partition if needed (AGNOS >= 21.1, agnos-builder #814)."""
  if Path("/sys/kernel/boot_cdsp/boot").exists():
    state = next((p.with_name("state") for p in Path("/sys/bus/msm_subsys/devices").glob("*/name") if p.read_text().strip() == "cdsp"), None)
    if state is not None and state.read_text().strip() != "ONLINE":
      subprocess.run(["sudo", "tee", "/sys/kernel/boot_cdsp/boot"], input=b"1\n", stdout=subprocess.DEVNULL, check=True)
      for _ in range(500):
        if state.read_text().strip() == "ONLINE":
          break
        time.sleep(0.02)
      else:
        raise RuntimeError(f"cDSP failed to come online (state={state.read_text().strip()!r})")
  if (shell := next((p for p in SHELL_PATHS if p.is_file()), None)) is None:
    mnt = SHELL_PATHS[1].parents[1]
    mnt.mkdir(parents=True, exist_ok=True)
    slots = ("_b", "_a") if "androidboot.slot_suffix=_b" in Path("/proc/cmdline").read_text() else ("_a", "_b")
    for s in slots:
      dev = next((f"/dev/{p.parent.name}" for p in Path("/sys/class/block").glob("sd*/uevent") if f"PARTNAME=dsp{s}" in p.read_text().splitlines()), None)
      if dev and subprocess.run(["sudo", "mount", "-t", "ext4", "-o", "ro,noload,nosuid,nodev", dev, str(mnt)], check=False).returncode == 0:
        if SHELL_PATHS[1].is_file():
          break
        subprocess.run(["sudo", "umount", str(mnt)], check=False)
    shell = next((p for p in SHELL_PATHS if p.is_file()), None)
  if shell is None:
    raise RuntimeError("DSP firmware not found (expected /dsp or /tmp/dsp_firmware)")
  return shell


def ensure_testsig() -> Path:
  """Ensure testsig-0x<serial>.so (no zero padding) exists and is complete in SIGNATURE_DIR."""
  serial = int(Path("/sys/devices/soc0/serial_number").read_text())
  path = SIGNATURE_DIR / f"testsig-0x{serial:x}.so"
  if path.is_file() and path.stat().st_size >= TESTSIG_SIZE:
    return path
  from tinygrad_repo.extra.testsig.generate_testsig import _sign
  SIGNATURE_DIR.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=SIGNATURE_DIR) as tmp:
    made = _sign(serial, tmp)
    with open(made, "rb+") as f:
      os.fsync(f.fileno())
    os.replace(made, path)  # atomic, and drops %08x zero padding which the DSP does not ask for
  return path


class DSP(ops_dsp.DSPDevice):
  """tinygrad's DSP device with /tmp/dsp_firmware fallback (AGNOS >= 21.1) and a cached lib handle."""
  def __init__(self, shell: Path):
    self.ion_fd = os.open('/dev/ion', os.O_RDONLY)
    Compiled.__init__(self, "DSP", ops_dsp.DSPAllocator(self), ops_dsp.DSPProgram)
    self.handle: int | None = None
    raw = shell.read_bytes()
    self.shell_st, _ = self.alloc(round_up(len(raw), 0x1000), np.frombuffer(raw, np.uint8))
    self.shell_buf = self.shell_st.buf
    self.init_dsp()
    ops_dsp.RPCListener(self).start()

  def alloc(self, n: int, data: np.ndarray | None = None):
    st = self.allocator.alloc(n, NOLRU)
    mv = np.frombuffer(self.allocator._as_buffer(st.buf), np.uint8)
    if data is not None:
      mv[:data.nbytes] = data
    return st, mv

  def exec_lib(self, lib, sc, args, fds, attrs):
    assert self.handle is not None
    qcom_dsp.FASTRPC_IOCTL_INVOKE_ATTRS(self.rpc_fd, fds=fds, attrs=attrs,
                                        inv=qcom_dsp.struct_fastrpc_ioctl_invoke(handle=self.handle, sc=sc, pra=args))


class Vision:
  """Runs Springbok's vision on a dedicated thread (FastRPC ioctl releases the GIL). put() and get() may be called from two threads."""
  def __init__(self):
    self.arrays, meta = load_arrays('springbok_vision_dsp')
    assert meta["input"] == {"shape": list(INPUT_SHAPE), "dtype": "uint8"} and meta["output"]["shape"] == [1, 32, 512] and meta["output"]["dtype"] == "uint16"
    self.scale, self.zero = meta["output"]["scale"], meta["output"]["zero"]
    self._cv = threading.Condition()
    self._pending: tuple[np.ndarray, Any] | None = None
    self._result: VisionResult | None = None
    self._ready = False
    self._stop = False
    self._error: BaseException | None = None
    self._thread = threading.Thread(target=self._worker, name="dsp_vision", daemon=True)

  def _worker(self) -> None:
    dev, program, inited = None, None, False
    try:
      t = time.monotonic()
      shell = ensure_dsp()
      sig = ensure_testsig()
      dev = DSP(shell)
      lib = self.arrays["lib"].tobytes()
      program = dev.runtime(TinyELF(lib, "entry", None, SIG))
      with contextlib.chdir(sig.parent):
        dev.handle = dev.open_lib(lib)  # keeps the program and its resident 343 MB weights loaded between calls
      w_st, _ = dev.alloc(self.arrays["weights"].nbytes, self.arrays["weights"])
      p_st, _ = dev.alloc(self.arrays["program"].nbytes, self.arrays["program"])
      try:
        end = time.monotonic() + 1.0
        while True:
          try:
            if not program(0, w_st.buf, p_st.buf):
              raise RuntimeError("DSP model init failed")
            inited = True
            break
          except PermissionError:  # FastRPC can briefly return EPERM right after a 343 MB process was killed
            if time.monotonic() > end:
              raise
            time.sleep(0.05)
      finally:
        dev.allocator.free(w_st, w_st.buf.size, NOLRU)
        dev.allocator.free(p_st, p_st.buf.size, NOLRU)

      x_st, x_mv = dev.alloc(INPUT_BYTES)
      out_st, out_mv = dev.alloc(OUTPUT_BYTES)
      # warm-up with a known answer: the first run is slower, and a wrong DSP must not drive
      x_mv[:] = self.arrays["test_input"]
      for _ in range(3):
        out_mv[:] = 0
        if not program(1, out_st.buf, x_st.buf):
          raise RuntimeError("DSP warm-up failed")
        if not np.array_equal(out_mv, self.arrays["test_output"]):
          raise RuntimeError("the DSP computes a wrong result")
      self.arrays.clear()
      config_realtime_process(7, 55)
      cloudlog.warning(f"vision ready after {time.monotonic() - t:.2f} s ({shell}, {sig.name})")
      with self._cv:
        self._ready = True
        self._cv.notify_all()
      while True:
        with self._cv:
          self._cv.wait_for(lambda: self._pending is not None or self._stop)
          if self._stop:
            return
          pending, self._pending = self._pending, None
        assert pending is not None
        x, tag = pending
        x_mv[:] = x.ravel()
        dt = program(1, out_st.buf, x_st.buf)
        if not dt:
          raise RuntimeError("DSP model run failed")
        res = VisionResult(tag, out_mv.view(np.uint16).reshape(32, 512).copy(), dt)
        with self._cv:
          self._result = res
          self._cv.notify_all()
    except BaseException as e:
      with self._cv:
        self._error = e
        self._cv.notify_all()
    finally:
      if inited and program is not None:
        with contextlib.suppress(Exception):
          program(2)  # joins DSP threads, releases VTCM & 343 MB heap
      if dev is not None and dev.handle is not None:
        with contextlib.suppress(Exception):
          dev.close_lib(dev.handle)

  def _check_error(self) -> None:
    if self._error is not None:
      raise RuntimeError(f"{type(self._error).__name__}: {self._error}") from self._error

  def start(self) -> None:
    self.started = time.monotonic()
    self._thread.start()

  def wait_ready(self) -> None:
    with self._cv:
      if not self._cv.wait_for(lambda: self._ready or self._error is not None, max(READY_TIMEOUT - (time.monotonic() - self.started), 0.)):
        raise RuntimeError(f"the DSP is not ready after {READY_TIMEOUT:.0f} s")
      self._check_error()

  def put(self, x: np.ndarray, tag: Any) -> None:
    with self._cv:
      self._check_error()
      self._pending = (x, tag)
      self._cv.notify_all()

  def get(self, timeout: float) -> VisionResult | None:
    """None: nothing yet. Raises when the DSP fails."""
    with self._cv:
      self._cv.wait_for(lambda: self._result is not None or self._error is not None, timeout)
      self._check_error()
      res, self._result = self._result, None
      return res

  def stop(self) -> None:
    with self._cv:
      self._stop = True
      self._cv.notify_all()
    if self._thread.is_alive():
      self._thread.join(2)
