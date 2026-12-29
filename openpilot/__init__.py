import multiprocessing
import sys

# Our processes inherit state from their parent, like manager's environment and logging context.
# Python 3.14 changed the default on Linux from fork to forkserver, where they don't.
if sys.platform == "linux":
  multiprocessing.set_start_method("fork", force=True)
