import importlib
import os
import signal
import time
import subprocess
from collections.abc import Callable, ValuesView
from abc import ABC, abstractmethod
from multiprocessing import Process

from setproctitle import setproctitle

from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog


def launcher(proc: str, name: str) -> None:
  try:
    os.setpgrp()
    for sig in (signal.SIGTERM, signal.SIGHUP):
      signal.signal(sig, signal.SIG_DFL)

    # import the process
    mod = importlib.import_module(proc)

    # rename the process
    setproctitle(proc)

    # add daemon name tag to logs
    cloudlog.bind(daemon=name)

    # exec the process
    mod.main()
  except KeyboardInterrupt:
    cloudlog.warning(f"child {proc} got SIGINT")
  except Exception:
    # can't install the crash handler because sys.excepthook doesn't play nice
    # with threads, so catch it here.
    cloudlog.exception("crash")
    raise


def nativelauncher(pargs: list[str], cwd: str, name: str) -> None:
  os.setpgrp()
  os.environ['MANAGER_DAEMON'] = name

  # exec the process
  os.chdir(cwd)
  os.execvp(pargs[0], pargs)


def _pgid_alive(pgid: int) -> bool:
  try:
    os.killpg(pgid, 0)
  except ProcessLookupError:
    return False
  except PermissionError:
    pass

  if not os.path.isdir("/proc"):
    return True

  for entry in os.listdir("/proc"):
    if not entry.isdigit():
      continue
    try:
      with open(f"/proc/{entry}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
      if int(fields[2]) == pgid and fields[0] != "Z":
        return True
    except (FileNotFoundError, ProcessLookupError, PermissionError, IndexError, ValueError):
      continue
  return False


def join_process(process: Process, timeout: float, pgid: int | None = None) -> None:
  # Process().join(timeout) will hang due to a python 3 bug: https://bugs.python.org/issue28382
  # We have to poll the exitcode instead
  t = time.monotonic()
  while time.monotonic() - t < timeout:
    if process.exitcode is not None:
      if pgid is None or not _pgid_alive(pgid):
        break
      time.sleep(0.05)
    else:
      time.sleep(0.001)


class ManagerProcess(ABC):
  daemon = False
  should_run: Callable[[bool, Params, car.CarParams], bool]
  proc: Process | None = None
  pgid: int | None = None
  enabled = True
  name = ""
  shutting_down = False

  @abstractmethod
  def start(self) -> None:
    pass

  def _set_process_group(self) -> None:
    if self.proc is None or self.proc.pid is None:
      return
    pid = self.proc.pid
    try:
      os.setpgid(pid, pid)
    except (ProcessLookupError, PermissionError):
      pass
    self.pgid = pid

  def _is_group_alive(self) -> bool:
    if self.proc is None:
      return False
    return self.proc.exitcode is None or (self.pgid is not None and _pgid_alive(self.pgid))

  def stop(self, retry: bool = True, block: bool = True, sig: signal.Signals | None = None) -> int | None:
    if self.proc is None:
      return None

    if self._is_group_alive():
      if not self.shutting_down:
        cloudlog.info(f"killing {self.name}")
        if sig is None:
          sig = signal.SIGINT
        self.signal(sig)
        self.shutting_down = True

        if not block:
          return None

      join_process(self.proc, 5, pgid=self.pgid)

      # If process or any child in its group failed to die, send SIGKILL
      if self._is_group_alive() and retry:
        cloudlog.info(f"killing {self.name} with SIGKILL")
        self.signal(signal.SIGKILL)
        if self.proc.exitcode is None:
          self.proc.join()
        if self.pgid is not None:
          join_process(self.proc, 5, pgid=self.pgid)

    ret = self.proc.exitcode
    cloudlog.info(f"{self.name} is dead with {ret}")

    if not self._is_group_alive():
      self.shutting_down = False
      self.proc = None
      self.pgid = None

    return ret

  def signal(self, sig: int) -> None:
    if self.proc is None:
      return

    # Can't signal if we don't have a pid
    if self.proc.pid is None:
      return

    # Don't signal if leader and process group already exited
    if not self._is_group_alive():
      return

    cloudlog.info(f"sending signal {sig} to {self.name}")
    try:
      if self.pgid is not None:
        os.killpg(self.pgid, sig)
      else:
        os.kill(self.proc.pid, sig)
    except ProcessLookupError:
      pass

  def get_process_state_msg(self):
    state = log.ManagerState.ProcessState.new_message()
    state.name = self.name
    if self.proc:
      state.running = self.proc.is_alive()
      state.shouldBeRunning = self.proc is not None and not self.shutting_down
      state.pid = self.proc.pid or 0
      state.exitCode = self.proc.exitcode or 0
    return state


class NativeProcess(ManagerProcess):
  launcher: Callable[..., None]

  def __init__(self, name, cwd, cmdline, should_run, enabled=True):
    self.name = name
    self.cwd = cwd
    self.cmdline = cmdline
    self.should_run = should_run
    self.enabled = enabled
    self.launcher = nativelauncher

  def start(self) -> None:
    # In case we only tried a non blocking stop we need to stop it before restarting
    if self.shutting_down:
      self.stop()

    if self.proc is not None:
      return

    cwd = os.path.join(BASEDIR, self.cwd)
    cloudlog.info(f"starting process {self.name}")
    self.proc = Process(name=self.name, target=self.launcher, args=(self.cmdline, cwd, self.name))
    self.proc.start()
    self._set_process_group()
    self.shutting_down = False


class PythonProcess(ManagerProcess):
  launcher: Callable[..., None]

  def __init__(self, name, module, should_run, enabled=True):
    self.name = name
    self.module = module
    self.should_run = should_run
    self.enabled = enabled
    self.launcher = launcher

  def start(self) -> None:
    # In case we only tried a non blocking stop we need to stop it before restarting
    if self.shutting_down:
      self.stop()

    if self.proc is not None:
      return

    cloudlog.info(f"starting python {self.module}")
    self.proc = Process(name=self.name, target=self.launcher, args=(self.module, self.name))
    self.proc.start()
    self._set_process_group()
    self.shutting_down = False


class DaemonProcess(ManagerProcess):
  """Python process that has to stay running across manager restart.
  This is used for athena so you don't lose SSH access when restarting manager."""
  def __init__(self, name, module, param_name, should_run, enabled=True):
    self.name = name
    self.module = module
    self.param_name = param_name
    self.enabled = enabled
    self.params = None
    self.should_run = should_run

  def start(self) -> None:
    if self.params is None:
      self.params = Params()

    pid = self.params.get(self.param_name)
    if pid is not None:
      try:
        os.kill(int(pid), 0)
        with open(f'/proc/{pid}/cmdline') as f:
          if self.module in f.read():
            # daemon is running
            return
      except (OSError, FileNotFoundError):
        # process is dead
        pass

    cloudlog.info(f"starting daemon {self.name}")
    proc = subprocess.Popen(['python', '-m', self.module],
                               stdin=open('/dev/null'),
                               stdout=open('/dev/null', 'w'),
                               stderr=open('/dev/null', 'w'),
                               process_group=0)

    self.params.put(self.param_name, proc.pid, block=True)

  def stop(self, retry=True, block=True, sig=None) -> None:
    pass


def ensure_running(procs: ValuesView[ManagerProcess], started: bool, params: Params, CP: car.CarParams,
                   not_run: list[str] | None=None) -> list[ManagerProcess]:
  if not_run is None:
    not_run = []

  running = []
  for p in procs:
    if p.enabled and p.name not in not_run and p.should_run(started, params, CP):
      running.append(p)
    else:
      p.stop(block=False)

  for p in running:
    p.start()

  return running
