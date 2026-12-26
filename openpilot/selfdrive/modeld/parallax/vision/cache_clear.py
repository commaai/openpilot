"""The Chestnut's GPU caches are cleared only when no kernel is running.

The tinygrad that compiled the big model clears them before each kernel, also while the kernel before still runs. That now and then gives a
kernel wrong inputs (tinygrad #19933, 3 of 400,000 runs of the big model). The fix there clears them at the start and after each wait for the
running kernels. The queue commands are stored in the compiled model, so here the clears without a wait before them become empty commands."""
import struct

import tinygrad.runtime.autogen.am.pm4_nv as pm4
from tinygrad.uop.ops import Ops, UOp

WAIT_FOR_KERNELS = 0x407  # the event CS_PARTIAL_FLUSH as tinygrad's exec_barrier writes it


def clear_when_idle(commands: bytes) -> bytes:
  words = list(struct.unpack(f'<{len(commands) // 4}I', commands))
  running = False  # a kernel can still run
  i = 0
  while i < len(words):
    if words[i] >> 30 != 3:
      raise ValueError(f'not a PM4 type 3 command at word {i}')
    op, count = (words[i] >> 8) & 0xff, (words[i] >> 16) & 0x3fff
    if op == pm4.PACKET3_DISPATCH_DIRECT:
      running = True
    elif op == pm4.PACKET3_EVENT_WRITE and words[i + 1] == WAIT_FOR_KERNELS:
      running = False
    elif op == pm4.PACKET3_ACQUIRE_MEM and running:
      words[i:i + count + 2] = [pm4.PACKET3(pm4.PACKET3_NOP, count)] + [0] * (count + 1)
    i += count + 2
  if i != len(words):
    raise ValueError('the last PM4 command is cut off')
  return struct.pack(f'<{len(words)}I', *words)


def clear_caches_when_idle(linear: UOp) -> UOp:
  """linear: a compiled program of the Chestnut. Only its stored queue commands change, not their length"""
  new = {}
  for store in linear.toposort():
    if store.op is not Ops.STORE:
      continue
    buffer, commands = store.src
    while buffer.op is not Ops.ALLOC and buffer.src:
      buffer = buffer.src[0]
    while commands.op is Ops.BITCAST:
      commands = commands.src[0]
    if buffer.op is Ops.ALLOC and str(buffer.arg.name).startswith('cmdbuf_compute') and commands.op is Ops.BINARY:
      new[commands] = commands.replace(arg=clear_when_idle(commands.arg))
  if not new:
    raise ValueError('no compute commands in the program')
  return linear.substitute(new, walk=True)
