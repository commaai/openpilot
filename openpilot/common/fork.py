"""Import this where processes are started with multiprocessing, to keep using fork on Linux.

Children inherit state from their parent, like manager's environment and logging context. Python 3.14 changed
the default to forkserver, where they don't. This isn't in openpilot/__init__.py since multiprocessing is slow to import.
"""
import multiprocessing
import sys

if sys.platform == "linux":
  multiprocessing.set_start_method("fork", force=True)
