from __future__ import annotations
from typing import cast, Iterator, Any, Sequence
import decimal, struct
from dataclasses import dataclass, field
from tinygrad.helpers import colored, DEBUG, GlobalCounters, ansipad, Context, to_tuple, unwrap, dedup, pluralize, to_name
from tinygrad.helpers import time_to_str, PROFILE, ProfilePointEvent, cpu_events, perf_counter_us, cpu_profile
from tinygrad.uop.ops import Ops, PatternMatcher, UOp, UPat, sym_infer, GroupOp, graph_rewrite, exec_alu, rewrite_group
from tinygrad.device import Device, Buffer, ProfileGraphEntry, HOST_DEVS, BufferSpec, Compiled, host_of, last_host
from tinygrad.dtype import AddrSpace, dtypes, truncate
from tinygrad.renderer import TinyELF
from tinygrad.codegen import to_program
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen.hcq2 import unwrap_lane, get_call_arg_uops, get_call_outs_ins, get_call_name, estimate_uop

# **************** Helpers ****************

def get_call_kernels(call:UOp) -> list[tuple[str, tuple|None]]:
  if call.arg.hcq is not None: # the submitter itself, then every kernel it enqueues
    kernels:list[tuple[str, tuple|None]] = [(last_host(call.arg.hcq.device[0]), None)]
    return kernels + [(d, (name, estimates, key, bufs, io)) for d,name,estimates,_,key,bufs,io in call.arg.hcq.kernels]
  ast = call.body
  if ast.op is Ops.NATIVE and ast.arg.code == "validate": return []
  return [(d, None) for d in to_tuple(call.device if ast.op is Ops.STORE else get_call_arg_uops(call)[0].device)]

# **************** Stat ****************

first_run_cache:set[bytes] = set()
def track_stats(ctx:ExecContext, call:UOp, st:decimal.Decimal, ets:list[float|None]):
  if ctx.update_stats:
    is_hcq = call.arg.hcq is not None
    estimates, n = estimate_uop(call), 1 if is_hcq else len(get_call_kernels(call))
    GlobalCounters.kernel_count += len(call.arg.hcq.kernels) if is_hcq else n
    GlobalCounters.global_ops += n*sym_infer(estimates.ops, ctx.var_vals)
    GlobalCounters.global_mem += n*sym_infer(estimates.mem, ctx.var_vals)
    GlobalCounters.time_sum_s += sum(et for et in ets if et is not None)
  if DEBUG < 2 and not PROFILE: return

  kernels = get_call_kernels(call) # everything below is the per kernel display: exec events for the profiler and DEBUG=2 lines
  args = [] if call.arg.hcq is not None else get_call_arg_uops(call)
  if args and call.body.op is Ops.PROGRAM: args = [call.src[1+g] for g in call.body.arg.globals]
  for i, (device, stats) in enumerate(kernels):
    et = ets[i] if i < len(ets) else None
    bufs = [_buffer(b, ctx.input_uops) for b in args] if stats is None else [cast(Buffer, ctx.input_uops[s].buffer) for s in stats[3]]
    display_name, estimates, key = (get_call_name(call, ctx.var_vals), estimate_uop(call), call.body.key) if stats is None else stats[:3]
    op_est, mem_est, lds_est = (sym_infer(x, ctx.var_vals) for x in (estimates.ops, estimates.mem, estimates.lds))
    if PROFILE: # backdate the event to the start of the call, the viz matches a device range with the exec event before it
      outputs, inputs = get_call_outs_ins(call) if stats is None else stats[4]
      cpu_events.append(ProfilePointEvent(device, "exec", len(cpu_events), {"program": key, "estimates": (op_est, mem_est, lds_est),
        "bufs": [b.trace_num for b in bufs], "name": display_name, "outputs": outputs, "inputs": inputs}, ts=st))
    if DEBUG < (3 if stats is None and call.arg.hcq is not None else 2) or not ctx.update_stats: continue
    if et is None:
      Device[device].synchronize()
      et, st = float(perf_counter_us() - st)*1e-6, perf_counter_us()
      GlobalCounters.time_sum_s += et

    header_color = 'magenta' if ctx.jit else ('green' if key not in first_run_cache else None)
    ptm = colored(time_to_str(et, w=9), "yellow" if et > 0.01 else None) if et is not None else ""
    flops, membw, ldsbw = op_est/(et or 1e-20), mem_est/(et or 1e-20), lds_est/(et or 1e-20)
    flops_str = f"{flops*1e-9:7.0f} GFLOPS" if flops < 1e14 else colored(f"{flops*1e-12:7.0f} TFLOPS", 'green')
    mem_str = f"{membw*1e-9:4.0f}|{ldsbw*1e-9:<6.0f} GB/s" if membw < 1e13 and ldsbw < 1e15 else \
      colored(f"{membw*1e-12:4.0f}|{ldsbw*1e-12:<6.0f} TB/s", 'green')
    print(f"{colored(f'*** {device[:7]:7s} {GlobalCounters.kernel_count:4d}', header_color)}"+
      f" {ansipad(display_name, 46)} arg {len(bufs):2d} mem {GlobalCounters.mem_used/1e9:6.2f} GB"+
      ("" if et is None else f" tm {ptm}/{GlobalCounters.time_sum_s*1e3:9.2f}ms ({flops_str} {mem_str})"))
    first_run_cache.add(key)

# **************** runtime cache ****************

runtime_cache: dict[tuple[bytes, str], Any] = {}
def get_runtime(device:str, ast:UOp, cache=True):
  if (runtime:=runtime_cache.get(key:=(ast.key, device))) is None:
    links = {call.body.src[0].arg.function_name:get_runtime(device, call.body, cache)
             for call in ast.src[1].src if call.op is Ops.CALL and call.body.op is Ops.PROGRAM}
    runtime = Device[device].runtime(TinyELF.from_program(ast), links=links)
    if cache: runtime_cache[key] = runtime
  return runtime

# **************** run linear ****************

capturing: list = []  # put classes with an add_export method in here

@dataclass
class ExecContext:
  var_vals: dict[str, int] = field(default_factory=dict)
  input_uops: tuple[UOp, ...] = ()
  update_stats: bool = True
  jit: bool = False
  wait: bool = False
  timeout: int|None = None
  cache: bool = True

def _resolve(b:UOp, inputs:tuple[UOp, ...]) -> UOp:
  if b.op in (Ops.MSELECT, Ops.SHRINK, Ops.BITCAST, Ops.GETADDR): return b.replace(src=(_resolve(b.src[0], inputs), *b.src[1:]))
  return inputs[b.arg.slot] if b.op is Ops.PARAM else b
def _buffer(b:UOp, inputs:tuple[UOp, ...]) -> Buffer: return cast(Buffer, _resolve(b, inputs).buffer)

def exec_copy(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  dest, src = [_buffer(b, ctx.input_uops).ensure_allocated() for b in get_call_arg_uops(call)[:2]]
  if dest.get_storage().host is not None and src.get_storage().host is not None:
    for b in (dest, src): b.allocator.dev.synchronize()
    with cpu_profile(f"{src.device} -> {dest.device}", f"{src.device}:COPY"): dest.host[:] = src.host[:]
  elif dest._host_mv() is not None: src.allocator._copyout(dest.as_memoryview(allow_zero_copy=True), src._buf)
  else: dest.allocator._copyin(dest._buf, src.as_memoryview(allow_zero_copy=True))
  return []

def exec_kernel(ctx:ExecContext, call:UOp, ast:UOp, device:str|None=None) -> list[float|None]:
  if device is None:
    device = to_tuple(get_call_arg_uops(call)[0].device)[0]
    if device.split(":")[0] in HOST_DEVS: Device[device].synchronize(ctx.timeout)
  prg_bufs = {i:_buffer(call.src[1+i], ctx.input_uops).ensure_allocated() for i in ast.arg.globals}
  rt = get_runtime(device, ast, cache=ctx.cache)
  def scalar(a:UOp): return ctx.var_vals[a.expr] if a.is_variable else _resolve(a, ctx.input_uops).val
  try:
    args = [scalar(call.scalar_arg(p)) if p.addrspace is AddrSpace.ALU else prg_bufs[p.arg.slot].get_buf(device) for p in ast.kernel_params]
    global_sz, local_sz = (tuple(sym_infer(x, ctx.var_vals) for x in dims) for dims in ast.arg.launch_dims(call))
  except KeyError as e: raise RuntimeError(f"unbound Variable {e}") from None
  return [rt(*args, global_size=global_sz, local_size=local_sz, wait=ctx.wait, timeout=ctx.timeout)]

def exec_validate(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  import numpy as np
  from tinygrad.dtype import _to_np_dtype
  Device["CPU"].synchronize(ctx.timeout)
  exec_kernel(ctx, call, prg:=to_program(ast.src[0], Device["CPU"].renderer)) # the shadows sit at the call's slots, so it runs like any call
  pos = [k for k, s in enumerate(call.src[1:]) if s.addrspace is not AddrSpace.ALU]
  args = [_buffer(b, ctx.input_uops) for b in get_call_arg_uops(call)]
  bufs, dev_bufs = dict(zip(pos, args[:len(args)//2])), dict(zip(pos, args[len(args)//2:]))
  for i in prg.arg.outs:
    dt = _to_np_dtype(call.src[1+i].dtype)
    assert dt is not None, f"no np dtype for {call.src[1+i].dtype}"
    np.testing.assert_allclose(np.frombuffer(dev_bufs[i].ensure_allocated().as_memoryview(), dt),
                               np.frombuffer(bufs[i].as_memoryview(), dt), rtol=1e-3, atol=1e-3)
  return []

def exec_hcq(ctx:ExecContext, call:UOp, ast:UOp) -> list[float|None]:
  info = call.arg.hcq
  slots = {d: cast(Buffer, s.buffer) for d, s in zip(info.device, call.src[1:])} if info.kernels and info.kernels[0][3] else {}
  if PROFILE:
    for d in {d for d, _, _, prof, *_ in info.kernels if prof and (slots[d], prof[0]) in Device[d].prof_ents}: Device[d].synchronize()
  ets = exec_kernel(ctx, call, ast, device=last_host(info.device[0]))
  if not (ctx.wait or PROFILE): return ets

  for d, name, _, prof, pkey, *_ in info.kernels:
    if prof: Device[d].prof_ents[(slots[d], prof[0])] = ProfileGraphEntry(d, name, prof[0], prof[1], pkey)
  if not ctx.wait: return ets + [None for k in info.kernels if k[3]]
  for device in info.device: Device[device].synchronize(timeout=ctx.timeout)
  mvs = {d: b.host.view(fmt='Q') for d, b in slots.items()}
  return ets + [float(mvs[d][prof[1]] - mvs[d][prof[0]]) / Device[d].timestamp_divider / 1e6 for d, _, _, prof, *_ in info.kernels if prof]

pm_exec = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.STORE, name="ast"),), name="call", allow_any_len=True), exec_copy),
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="ast"),), name="call", allow_any_len=True),
   lambda ctx, call, ast: exec_hcq(ctx, call, ast) if call.arg.hcq is not None else exec_kernel(ctx, call, ast)),
  (UPat(Ops.CALL, src=(UPat.native("validate", name="ast"),), name="call", allow_any_len=True), exec_validate),
])

def devices_of(linear:UOp) -> list[str]:
  return sorted({d for u in linear.toposort() if u.op in {Ops.BUFFER, Ops.PARAM, Ops.ALLOC, Ops.EXTERN} for d in to_tuple(u.device) if d is not None})

# **** link: allocs to buffers, addresses to consts

@dataclass
class LinkCtx: inputs:list[UOp]; refs:list[UOp] = field(default_factory=list) # noqa: E702

def bufferize_buf(ctx:LinkCtx, b:UOp) -> UOp:
  if b.arg.name is None: return UOp.new_buffer(b.device, b.max_numel(), b.dtype)
  dev, spec = Device[b.device], b.arg.spec or BufferSpec(cpu_access=True)
  r = Buffer(dev.device, max(b.max_numel(), 1) * b.dtype.itemsize, options=spec, preallocate=True)
  return UOp.from_buffer(r, b.dtype, host_of())

def resolve_extern(ctx:LinkCtx, b:UOp) -> UOp:
  if b.arg.name is None:
    if (i:=b.arg.slot) >= len(ctx.inputs) or (a:=ctx.inputs[i]).as_extern(i) is not b:
      raise RuntimeError(f"extern {i} must match its EXTERN, {b.dtype} {b.shape} on {b.device}, got {ctx.inputs[i:i+1] or 'nothing'}")
    return UOp.const(a.arg.val, b.dtype) if a.is_bound_var else a

  if (owned:=Compiled.link_bufs.get(b.arg.name)) is None: owned = Compiled.link_bufs[to_name(b.device, b.arg.name)]
  if callable(owned): owned = owned(b)
  return UOp.const(owned, b.dtype) if isinstance(owned, int) else UOp.from_buffer(owned, b.dtype, host_of())

def resolve_getaddr(ctx:LinkCtx, g:UOp) -> UOp|None:
  if (base:=unwrap_lane(g.src[0])[0]).op is not Ops.BUFFER: return None # input address, resolved per run
  ctx.refs.append(base) # add to refs
  return UOp.const(g.val, dtypes.u64)

def _write_host(buf:UOp, writes:list[tuple[int, bytes]]) -> UOp:
  base, off = buf.buffer_view
  mv = cast(Buffer, base.buffer).ensure_allocated().host.view(fmt='B')
  for o, data in writes: mv[off + o:off + o + len(data)] = data
  return UOp(Ops.NOOP)

def fold_words(buf:UOp, offs:UOp, ws:UOp) -> UOp:
  return _write_host(buf, [(o.val * w.dtype.itemsize, struct.pack(w.dtype.fmt, truncate[w.dtype](w.val))) for o, w in zip(offs.src, ws.src)])

def resolve_after(a:UOp) -> UOp:
  if a.without_after.op is Ops.CALL: return a.src[0].after(*(s for s in a.src[1:] if s.op is not Ops.NOOP))
  if all(s.op is Ops.NOOP for s in a.src[1:]): return a.src[0]
  raise RuntimeError(f"unresolved link words on {a.src[0].op}")

pm_resolve_link = PatternMatcher([
  # collapse committed const conversions
  (UPat(Ops.CAST, src=(UPat(Ops.CAST, src=(UPat.cvar(),), name="inner"),), name="c"),
   lambda c, inner: UOp.const(inner.dtype.const(inner.src[0].val), c.dtype)),
  # an alloc and an extern become buffers
  (UPat(Ops.ALLOC, name="b"), bufferize_buf),
  (UPat(Ops.EXTERN, name="b"), resolve_extern),
  # the address of a buffer is a const
  (UPat(Ops.GETADDR, name="g"), resolve_getaddr),
  # math on consts is a const
  (UPat(GroupOp.ALU, src=UPat.cvar().or_casted(), name="a"), lambda a: UOp.const(exec_alu(a.op, a.dtype, [s.val for s in a.src]), a.dtype)),
  # fold rules
  (UPat(name="buf").store(UPat(Ops.BINARY, name="blob").or_bitcasted()), lambda buf, blob: _write_host(buf, [(0, blob.arg)])),
  (UPat(name="buf").index(UPat(Ops.STACK, src=UPat.cvar(), name="offs")).store(UPat(Ops.STACK, src=UPat.cvar().or_casted(), name="ws")), fold_words),
  (UPat(name="buf").index(UPat.cvar("off")).store(UPat.cvar().or_casted("w")), lambda buf, off, w: fold_words(buf, UOp.stack(off), UOp.stack(w))),
  # a call keeps the deps that are not written yet
  (UPat(Ops.AFTER, name="a"), resolve_after),
])

@rewrite_group(lambda _,input_uops=None,ret=None: f"Link {pluralize('Kernel', len(ret.src))}")
def link_linear(linear:UOp, input_uops:list[UOp]|None=None) -> UOp:
  # link opens the devices the linear uses, opening a device registers its link buffers and rules
  for d in devices_of(linear): Device[d]
  linked = graph_rewrite(linear, Compiled.pm_link, walk=True, name="link programs") if Compiled.pm_link.patterns else linear
  ctx = LinkCtx(input_uops or [])
  linked = graph_rewrite(linked, pm_resolve_link+Compiled.pm_link, ctx=ctx, walk=True, name="link")
  if ctx.refs: linked = linked.replace(src=(linked.src[0].after(*dedup(ctx.refs)), *linked.src[1:])) # attach refs to linear
  return linked

def run_linear(linear:UOp, var_vals:dict[str, int]|None=None, input_uops:Sequence[UOp]=(), update_stats=True, jit=False, wait=False):
  assert linear.op is Ops.LINEAR, f"run_linear calls on {linear.op}"
  if len(linear.src) == 0: return
  var_vals = {f"e{i}": x.arg.val for i,x in enumerate(input_uops) if x.is_bound_var} | (var_vals or {})
  ctx = ExecContext(var_vals, tuple(input_uops), update_stats, jit, wait or DEBUG>=2)
  for call in linear.src: track_stats(ctx, call.without_after, perf_counter_us(), pm_exec.rewrite(call.without_after, ctx))

def time_call(call:UOp, var_vals:dict[str, int]|None=None, timeout:int|None=None, clear_l2:bool=False) -> Iterator[float]:
  ctx = ExecContext(var_vals or {}, update_stats=False, wait=True, timeout=timeout, cache=False)
  linear = link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, profile=True))
  while True:
    if clear_l2:
      if hasattr(dev:=Device[call.device], 'invalidate_caches'): dev.invalidate_caches()
      else:
        from tinygrad.tensor import Tensor
        with Context(DEBUG=0, BEAM=0, CAPTURING=0, TRACK_MATCH_STATS=0): Tensor.ones(1024, 1024).contiguous().realize(do_update_stats=False)
    yield max(map(unwrap, pm_exec.rewrite(c:=linear.src[0].without_after, ctx)[c.arg.hcq is not None:]))
