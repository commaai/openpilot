#!/usr/bin/env python3
"""Make the file for the one launch (launch.py): the upload, the warp from the window and the big model as one queue program. Run it on a comma with a
Chestnut, in tinygrad_repo, with the settings of the big model's own file:
  GMMU=0 AM_POWER_LIMIT=100 DEV=USB+AMD:LLVM FLOAT16=1 JIT_BATCH_SIZE=0 HCQ2=1 TC_OPT=2 TC_MIN_GLOBALS=32
  compile_launch.py BIG.onnx big_driving_parallax_tinygrad.pkl 1344 760 big_launch_1344x760_tinygrad.pkl
The weights are not stored again: the file names their places in the big model's own file, and a weight that is not there is an error."""
import dataclasses
import hashlib
import io
import math
import pickle
import runpy
import struct
import sys
from pathlib import Path

import numpy as np
import tinygrad.codegen.compile as compiler
from examples.openpilot.helpers import allocate_inputs, benchmark, pm_retargetable
from tinygrad import Device, Tensor, TinyJit, dtypes
from tinygrad.device import Buffer
from tinygrad.dtype import AddrSpace, _to_np_dtype
from tinygrad.helpers import round_up
from tinygrad.nn.onnx import OnnxRunner
from tinygrad.uop.ops import Ops, UOp, graph_rewrite

from openpilot.selfdrive.modeld.parallax.vision.window import SIZES, window_bytes

SEEN = []
queue_program = compiler.hcq_compile


def keep_kernels(linear, profile):
  # tinygrad calls this with the compiled kernels of a program to make its queue program
  if any('AMD' in str(place.device) for call in linear.src for place in call.src[1:] if place.op.name != 'CONST'):
    SEEN.append(linear)
  return queue_program(linear, profile)


def kernels_of(run):
  count = len(run.captured._linear.src[0].without_after.arg.hcq.kernels)
  # the captured program gets its inputs as parameters, the runs before the capture do not
  return [seen for seen in SEEN if len(seen.src) == count and any(u.op.name == 'PARAM' and u.arg.slot == 0 for u in seen.toposort())][-1]


def model_kernels(path):
  runner = OnnxRunner(path)

  def specs_of(tensors):
    return {name: (t.shape, np.dtype(_to_np_dtype(t.dtype)).name, Device.DEFAULT) for name, t in tensors.items()}
  specs = specs_of(runner.graph_inputs)
  output_specs = specs_of(runner(allocate_inputs(specs)))

  def fill(arrays):
    rng = np.random.default_rng(42)
    for name, value in arrays.items():
      dtype = runner.graph_inputs[name].dtype
      value[...] = rng.standard_normal(value.shape) if dtypes.is_float(dtype) else rng.integers(0, 256 if dtype == dtypes.uint8 else 2, value.shape)
  inputs = allocate_inputs(specs, fill) | {'output_buffers': allocate_inputs(output_specs)}

  @TinyJit(prune=True)
  def run(output_buffers, **inputs):
    outputs = runner({name: t.to(Device.DEFAULT) for name, t in inputs.items()})
    Tensor.realize(*(output_buffers[name].assign(t) for name, t in outputs.items()))
  expected = benchmark(run, **inputs)
  for _ in range(3):
    np.testing.assert_equal(benchmark(run, **inputs), expected)
  return {'kernels': kernels_of(run), 'externs': run.captured._externs, 'names': [*run.captured.expected_names, *output_specs]}, {**specs, **output_specs}


def weight_places(path):
  """size and checksum of each buffer in the big model's file -> its place there"""
  asked = []

  class Places(pickle.Unpickler):
    def persistent_load(self, pid):
      asked.append(pid)
      return Buffer(Device.DEFAULT, pid[0])
  with open(path, 'rb') as f:
    opcodes = f.read(struct.unpack('<q', f.read(8))[0])
    start = f.tell()
    Places(io.BytesIO(opcodes)).load()
    places = {}
    for size, offset in asked:
      f.seek(start + offset)
      places.setdefault((size, hashlib.sha256(f.read(size)).digest()), (size, offset))
  return places


def fuse(parts: list[tuple[UOp, list]]) -> tuple[UOp, tuple[UOp, ...]]:
  """parts: the kernels of a program and the place of each of its buffers, a buffer or (buffer, first byte). The kernels stay as they are, only
  the addresses they get change.
  A part of a buffer stays a part of it in the graph, so tinygrad sees that the warp reads what the upload writes."""
  slots: dict[UOp, int] = {}
  calls = []
  for linear, places in parts:
    new = {}
    for u in linear.toposort():
      if u.addrspace is not AddrSpace.GLOBAL or u.op not in (Ops.PARAM, Ops.EXTERN, Ops.ALLOC) or u.arg.name is not None or u.device is None:
        continue
      if u.op is Ops.ALLOC:  # working memory, each program has its own
        new[u] = u.replace(arg=dataclasses.replace(u.arg, slot=next(UOp.unique_num)))
        continue
      place = places[u.arg.slot]
      base, offset = place if isinstance(place, tuple) else (place, None)
      extern = base.as_extern(slots.setdefault(base, len(slots)))
      new[u] = extern if offset is None else extern[offset:offset + u.max_numel() * u.dtype.itemsize].bitcast(u.dtype)
    for call in linear.src:
      calls.append(call.replace(src=(call.src[0], *UOp.sink(*call.src[1:]).substitute(new, walk=True).src)))
  return UOp(Ops.LINEAR, src=tuple(calls)), tuple(slots)


def input_offsets(specs):
  """The byte where each input starts in modeld's upload (ModelState.pack_inputs): the transforms, the small inputs, the windows' starts, the pictures"""
  offsets, end = {}, 0
  small = {'M_inv': (2, 3, 3)} | {name: shape for name, (shape, _, _) in specs.items() if f'next_{name}' not in specs and not name.startswith('next_')
                                  and name not in ('new_img', 'outputs')} | {'start': (2, 2)}
  for name, shape in small.items():
    offsets[name] = end
    end += round_up(math.prod(shape) * 4, 128)
  return offsets | {'input_frame': end}, end + sum(window_bytes(size) for size in SIZES)


def one_program(warp, model, specs, offsets, upload_size):
  """Everything that belongs to modeld gets a name, in modeld its own buffers take these places"""
  named = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize().uop.base for name, (shape, dtype, device) in specs.items()
           if name not in offsets and name != 'new_img'} | {'new_img': warp['image']}
  named['upload'] = UOp.new_buffer(Device.DEFAULT, upload_size, dtypes.uint8)
  named['upload_host'] = UOp.new_buffer('NPY', upload_size, dtypes.uint8)
  held = named | {name: (named['upload'], offset) for name, offset in offsets.items()}
  copy = UOp.param(0, dtypes.uint8, upload_size, Device.DEFAULT).store_call(UOp.param(1, dtypes.uint8, upload_size, 'NPY'))
  linear, places = fuse([(UOp(Ops.LINEAR, src=(copy,)), [named['upload'], named['upload_host']]),
                         *((part['kernels'], [held[name] for name in part['names']] + list(part['externs'])) for part in (warp, model))])
  names = {place: name for name, place in named.items()}
  linear = graph_rewrite(queue_program(linear, False), pm_retargetable, walk=True, enter_calls=True)  # the comma compiles its own part at load
  return {'linear': linear, 'places': [names.get(place, place) for place in places], 'offsets': offsets}


def save(program, path, places, own):
  """own: the small constants of the warp, they are not in the big model's file and go into this one"""
  def place(obj):
    if not isinstance(obj, Buffer) or obj.device != Device.DEFAULT or any(obj is buffer for buffer in own):
      return None
    return places[obj.nbytes, hashlib.sha256(bytes(obj.as_memoryview())).digest()]
  data = io.BytesIO()
  pickler = pickle.Pickler(data, protocol=5)
  pickler.persistent_id = place
  pickler.dump(program)
  Path(path).write_bytes(data.getvalue())


if __name__ == '__main__':
  onnx, weights, width, height, output = sys.argv[1:]
  compiler.hcq_compile = keep_kernels
  model, specs = model_kernels(Path(onnx))
  script = Path(__file__).with_name('compile_window_warp.py')
  sys.argv = [str(script), width, height, '/dev/null']
  run = runpy.run_path(str(script), run_name='__main__')['run']
  warp = {'kernels': kernels_of(run), 'externs': run.captured._externs, 'names': run.captured.expected_names, 'image': run.captured.ret.uop.base}
  own = [buffer for u in warp['externs'] for buffer in (u.buffer, u.buffer._base)]
  save(one_program(warp, model, specs, *input_offsets(specs)), output, weight_places(weights), own)
