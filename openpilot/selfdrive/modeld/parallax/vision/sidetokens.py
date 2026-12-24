"""The small encoder of the side view (heads/edge.py) in a process of its own. It takes 4.7 ms per frame and has no place on modeld's
core: that work comes after the big model is started and makes a frame of 50 ms longer by as much.

modeld sends the pair of pictures of frame f in frame f and reads the tokens in frame f + 1, whose forecast is the first to read them
(SOURCE_LAG). Tokens that are late or a process that died change nothing: the runner then makes the tokens of that frame itself. The
process is started again once."""
import os
import threading
from pathlib import Path

import numpy as np

from openpilot.common.swaglog import cloudlog
from .n0worker import FrameWorker, N0WorkerError
from ..heads import v4
from ..heads.edge import C, SIZE, Encoder

PAIR = (2, 2, SIZE, SIZE)   # the frame and the one .5 s before, 2 sides
TOKENS = (50, C)
CORES = (0, 1, 2, 3)   # the small cores
RESTARTS = 1
MODULE = 'openpilot.selfdrive.modeld.parallax.vision.sidetokens'


class SideTokens:
  """run(pair) -> the tokens, as the head's own encoder makes them"""
  def __init__(self, path: Path, sha256: str, shape: tuple = PAIR):
    v4.use_package(path, path.with_suffix('.json'))   # checked against the manifest there
    self.encoder = Encoder({k: w[0] for k, w in v4.weights().items() if k.startswith('side_enc.')})

  def run(self, pair):
    return self.encoder.tokens(pair)


class SideProcess:
  """SideTokens in a process of its own; it never raises and never makes modeld wait"""
  def __init__(self, encoder=MODULE + ':SideTokens', path=None):
    self.args = Path(v4.WEIGHTS if path is None else path), '', encoder, PAIR, TOKENS, CORES
    self.worker, self.starts = None, 0
    self.start(None)

  def start(self, old):
    def run():
      try:   # modeld's frame thread is realtime on a core of its own: the process must be an ordinary one
        os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
        os.sched_setaffinity(0, CORES)
      except OSError:
        pass
      if old is not None:
        old.close()
      if self.starts > RESTARTS:
        return
      self.starts += 1
      try:
        self.worker = FrameWorker(*self.args)
      except Exception:
        cloudlog.exception('side view process did not start')
    self.thread = threading.Thread(target=run, daemon=True)
    self.thread.start()

  def failed(self, why):
    cloudlog.error(f'side view process failed: {why}')
    old, self.worker = self.worker, None
    self.start(old)

  def enqueue(self, pair, frame_id):
    try:
      if self.worker is not None and self.worker.free():
        self.worker.enqueue(np.asarray(pair), frame_id)
    except N0WorkerError as e:
      self.failed(e)

  def collect(self):
    """(frame id, tokens) of the newest frame that has its tokens, or None"""
    try:
      return None if self.worker is None else self.worker.collect(0.)
    except N0WorkerError as e:
      self.failed(e)
      return None

  def close(self):
    self.starts = RESTARTS + 1
    self.thread.join()
    if self.worker is not None:
      self.worker.close()
      self.worker = None
