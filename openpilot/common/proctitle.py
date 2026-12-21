import ctypes
import os
import sys

_title: str | None = None


def getproctitle() -> str:
  return _title if _title is not None else " ".join(sys.orig_argv)


def setproctitle(title: str) -> None:
  """Set the name shown by ps, top, pkill -f, etc. Only has a visible effect on Linux."""
  global _title
  first_call = _title is None
  _title = title

  if sys.platform != "linux":
    return

  # the kernel truncates this to 15 characters
  with open("/proc/self/comm", "wb") as f:
    f.write(title.encode())

  # /proc/<pid>/cmdline is read straight from our argv memory. if argv's last byte isn't NUL,
  # the kernel keeps reading into the environment, which directly follows argv, until the first NUL.
  with open("/proc/self/stat") as f:
    arg_start, arg_end, _, env_end = map(int, f.read().rpartition(")")[2].split()[45:49])

  if first_call:
    # getenv() returns pointers into the memory we're about to overwrite, so move all variables to the heap
    for k, v in os.environ.items():
      os.putenv(k, v)

  buf = title.encode()[:env_end - arg_start - 1] + b"\0"
  buf = buf.ljust(arg_end - arg_start, b"\0")
  ctypes.memmove(arg_start, buf, len(buf))
