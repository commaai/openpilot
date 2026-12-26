"""Shared compilation and input allocation for model and warp artifacts."""
import json, time
import numpy as np
from typing import Callable
from tinygrad import Tensor, Device, Context
from tinygrad.engine.jit import jit_save, jit_load
from tinygrad.uop.ops import PatternMatcher, UPat, Ops, graph_rewrite
from tinygrad.nn.state import get_parameters, safe_load_metadata
from tinygrad.codegen.compile import lower_and_compile

def allocate_inputs(input_specs, initialize=None):
  """Initialize inputs before copying to devices."""
  arrays = {name: np.zeros(shape, dtype=dtype) for name, (shape, dtype, _) in input_specs.items()}
  if initialize is not None: initialize(arrays)
  return {name: Tensor(arrays[name], device=device).realize() for name, (_, _, device) in input_specs.items()}

def save_artifact(path, run, **metadata): jit_save(run, path, metadata={k:json.dumps(v) for k,v in metadata.items()})

def load_artifact(path):
  metadata = safe_load_metadata(path)[2]['__metadata__']
  return {'run': jit_load(path)} | {k:json.loads(v) for k,v in metadata.items() if k != 'jit'}

@Context(OPENPILOT_HACKS=1, **{'AMD': {'TC_OPT': 2, 'TC_MIN_GLOBALS': 32}}.get(Device.DEFAULT, {}))
def benchmark(fxn:Callable, cb=None, **kwargs):
  Device.default.synchronize()
  start = time.perf_counter()
  if (output := fxn(**kwargs)) is not None: output.realize()
  Device.default.synchronize()
  end = time.perf_counter()
  if cb: cb(end-start)
  return [t.numpy().copy() for t in get_parameters(kwargs.get('output_buffers', output))]

pm_retargetable = PatternMatcher([
  (UPat(Ops.PROGRAM, src=(UPat(), UPat(), UPat(), UPat()), name="p"), lambda p: p.replace(src=p.src[:-1]) if p.arg.target.device == "CPU" else None)
])

def make_retargetable(jit): jit.captured = graph_rewrite(jit.captured, pm_retargetable, walk=True, enter_calls=True)

def retarget(jit): jit.captured = jit.captured.replace(src=(lower_and_compile(jit.captured.src[0]), *jit.captured.src[1:]))
