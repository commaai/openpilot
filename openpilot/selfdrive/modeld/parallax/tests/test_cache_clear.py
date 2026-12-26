import struct

import pytest

import tinygrad.runtime.autogen.am.pm4_nv as pm4
from openpilot.selfdrive.modeld.parallax.vision.cache_clear import WAIT_FOR_KERNELS, clear_when_idle

CLEAR = [pm4.PACKET3(pm4.PACKET3_ACQUIRE_MEM, 6), 0, 0xffffffff, 0xffffffff, 0, 0, 0, 0x3f0]
EMPTY = [pm4.PACKET3(pm4.PACKET3_NOP, 6)] + [0] * 7
KERNEL = [pm4.PACKET3(pm4.PACKET3_DISPATCH_DIRECT, 3), 8, 1, 1, 0x8005]
WAIT = [pm4.PACKET3(pm4.PACKET3_EVENT_WRITE, 0), WAIT_FOR_KERNELS]


def pack(*commands):
  words = [w for command in commands for w in command]
  return struct.pack(f'<{len(words)}I', *words)


def test_clears_only_when_no_kernel_runs():
  before = pack(CLEAR, CLEAR, KERNEL, CLEAR, KERNEL, WAIT, CLEAR, KERNEL, WAIT, WAIT, CLEAR, KERNEL, CLEAR, KERNEL)
  after = pack(CLEAR, CLEAR, KERNEL, EMPTY, KERNEL, WAIT, CLEAR, KERNEL, WAIT, WAIT, CLEAR, KERNEL, EMPTY, KERNEL)
  assert clear_when_idle(before) == after
  assert clear_when_idle(after) == after


def test_unknown_commands_are_refused():
  with pytest.raises(ValueError):
    clear_when_idle(struct.pack('<2I', 0x12345678, 0))
  with pytest.raises(ValueError):
    clear_when_idle(pack(KERNEL)[:-4])
