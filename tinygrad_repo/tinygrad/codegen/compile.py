from dataclasses import replace
from tinygrad.helpers import CAPTURE_PROCESS_REPLAY, DEBUG, ansipad, Context, to_tuple, tqdm, BEAM, PROFILE, pluralize, SCACHE
from tinygrad.helpers import srccache_get, srccache_put, NO_MEMORY_PLANNER, Target, VIZ, dedup
from tinygrad.uop.ops import get_process_replay_loc, Ops, PatternMatcher, UOp, UPat, graph_rewrite, ProgramInfo, KernelInfo
from tinygrad.uop.ops import pm_flatten_linear, rewrite_group
from tinygrad.device import Device, DEV, host_of, Compiled
from tinygrad.dtype import AddrSpace
from tinygrad.renderer import Renderer
from tinygrad.codegen import to_program, to_program_cache, to_program_key, to_program_context, to_program_config, schedule_config, schedule_cache
from tinygrad.codegen import create_linear
from tinygrad.codegen.hcq2 import pm_unwrap_multi, pm_insert_copy_staging, sched_batches, pm_hoist_links, pm_lift, lift
from tinygrad.engine.worker import get_worker_pool, terminate_worker_pool

# **** parallel lowering + compilation

def _compile_kernel(x:tuple[int, tuple[UOp, Renderer], dict]) -> tuple[int, UOp]:
  with Context(**x[2]): return x[0], to_program(*x[1])

def _has_links(body:UOp) -> bool:
  return any(u.op in {Ops.EXTERN, Ops.ALLOC} and u.addrspace is AddrSpace.GLOBAL for u in body.toposort(enter_calls=True))

def _get_call_to_compile(c:UOp) -> tuple[UOp, Renderer]|None:
  ast = c.body
  # a PROGRAM with a ProgramInfo and a BINARY is already compiled
  if (ast.op is Ops.SINK and isinstance(ast.arg, KernelInfo) and not _has_links(ast)) or \
     (ast.op is Ops.PROGRAM and not (isinstance(ast.arg, ProgramInfo) and ast.src[-1].op is Ops.BINARY)):
    return ast, Device.renderer_for(host_of() if c.arg.hcq is not None else Device.canonicalize(to_tuple(c.device)[0]), c.arg.hcq is not None)
  return None

def lower_and_compile(linear:UOp, verbose=True) -> UOp:
  # collect the kernels to lower and compile, deduped by their compile cache key
  if not len(ar:={c: a for c in linear.toposort() if c.op is Ops.CALL and (a:=_get_call_to_compile(c)) is not None}): return linear

  # lower and compile what's not cached, in parallel if there's a worker pool
  keys = {c: to_program_key(*a) for c, a in ar.items()}
  todo = list({keys[c]: a for c, a in ar.items() if keys[c] not in to_program_cache}.items())
  if len(todo):
    # kernels that beam search must compile in the parent, beam needs device access to time candidates
    pool = None if len(todo) == 1 or any(getattr(ast.arg, "beam", 0) for _, (ast, _) in todo) else get_worker_pool()
    ctx = {v.key: v.value for v in to_program_context}
    if CAPTURE_PROCESS_REPLAY: ctx["PROCESS_REPLAY_LOC"] = get_process_replay_loc()
    tasks = ((i, ast_ren, ctx) for i, (_, ast_ren) in enumerate(todo))
    try:
      with tqdm(total=len(todo), desc="compiling", disable=DEBUG<1 or not verbose) as pbar:
        for i, prg in (map if pool is None else pool.imap_unordered)(_compile_kernel, tasks):
          pbar.set_description(f"compiling {ansipad(prg.src[0].arg.name, 40)}")
          to_program_cache[todo[i][0]] = prg
          pbar.update(1)
    except KeyboardInterrupt:
      if pool is not None: terminate_worker_pool()
      raise

  # swap the compiled PROGRAMs into the calls
  return linear.substitute({c: c.replace(src=(to_program_cache[keys[c]], *c.src[1:])) for c in ar},
                           name="precompile kernels")

# **** compile linear

def _validate(call:UOp, sink:UOp) -> UOp:
  shadows = tuple(p if p.addrspace is AddrSpace.ALU else UOp.alloc((p.max_numel(),), p.dtype,
                  device=("CPU",)*len(p.device) if isinstance(p.device, tuple) else "CPU") for p in call.src[1:])
  copies = tuple(s.store_call(p) for s, p in zip(shadows, call.src[1:]) if p.addrspace is not AddrSpace.ALU)
  return UOp(Ops.LINEAR, src=copies + (call, UOp.native("validate", sink).call(*shadows, *call.src[1:])))
pm_validate = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.SINK, name="sink"),), name="call", allow_any_len=True), _validate)]) + pm_flatten_linear

# ctx is beam value
pm_beam = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.SINK, name="sink"),), name="call", allow_any_len=True),
   lambda ctx,call,sink: call.replace(src=(sink.replace(arg=replace(sink.arg, beam=ctx)), *call.src[1:])) if sink.arg.beam == 0 else None),
])

def lower_call(call:UOp) -> UOp|None:
  # encode bodies
  body = graph_rewrite(call.body, Compiled.pm_encode, ctx=(lt_patches:=list[UOp]()), bpm=pm_hoist_links, name="encode")
  body = graph_rewrite(body, Compiled.pm_lower, ctx=lt_patches, bpm=pm_hoist_links, enter_calls=True, name="lower")
  body = graph_rewrite(body, pm_lift, walk=True, enter_calls=True, name="lift")

  if VIZ: graph_rewrite(UOp.sink(*dedup(lt_patches)), PatternMatcher([]), name="View Link-Time Patches")

  # batch args, link patches wait after the call
  return lift(call.replace(src=(body, *call.src[1:])), root=True).after(*dedup(lt_patches))
pm_lower_call = PatternMatcher([(UPat(Ops.CALL, src=(UPat(Ops.SINK),), name="call", allow_any_len=True), lower_call)])

@rewrite_group(lambda linear,profile,ret=None: f"Compile {pluralize('Kernel', len(ret.src))}")
def lower_linear(linear:UOp, profile:bool) -> UOp:
  linear = lower_and_compile(graph_rewrite(linear, pm_unwrap_multi+pm_insert_copy_staging+pm_flatten_linear, name="prep calls"))
  lin = graph_rewrite(sched_batches(linear, profile), pm_lower_call, walk=True, name="lower call")
  with Context(EMULATED_DTYPES=""): return lower_and_compile(lin, verbose=DEBUG>=3)

def get_targets(u:UOp) -> list[Target]:
  devs = {d for x in u.toposort(enter_calls=True) for d in to_tuple(x.device) if d is not None}
  return [Device.target_for(d) for d in sorted({*devs, *map(host_of, devs), host_of()})]

# the storage a linear allocates gets canonical slots, so the linear only depends on what made it. link binds each to fresh storage
def canonical_alloc_slots(linear:UOp) -> UOp:
  allocs = [u for u in linear.toposort() if u.op is Ops.ALLOC and u.addrspace is AddrSpace.GLOBAL]
  return linear.substitute({b:b.replace(arg=replace(b.arg, slot=-1-i)) for i,b in enumerate(allocs)}, walk=True, name="canonical alloc slots")

def compile_linear(linear:UOp, beam:int|None=None, validate=False, profile:bool|None=None, cache=False) -> UOp:
  beam, profile = BEAM.value if beam is None else beam, bool(PROFILE or DEBUG >= 2) if profile is None else profile
  if linear.op is Ops.LINEAR: linear = canonical_alloc_slots(linear)

  # cache lookup
  key = (linear, beam, bool(validate), profile, tuple(DEV.value), NO_MEMORY_PLANNER.value,
         *[x.value for x in to_program_config+schedule_config])
  if cache and SCACHE and (hit:=schedule_cache.get(key)) is not None: return hit
  disk_key = {"key": linear.key + repr((key[1:], get_targets(linear))).encode()} if cache and SCACHE >= 2 and not profile else None
  if disk_key is not None and (hit:=srccache_get("linear_cache", disk_key)) is not None: return schedule_cache.setdefault(key, hit)

  # schedule
  ret = create_linear(linear) if linear.op is Ops.SINK else linear
  if validate: ret = graph_rewrite(ret, pm_validate, name="validate", walk=True)
  if beam >= 1: ret = graph_rewrite(ret, pm_beam, ctx=beam, walk=True, name="set beam width")

  # compile
  ret = canonical_alloc_slots(lower_linear(ret, profile))
  if cache and SCACHE and ret is not linear: schedule_cache[key] = ret if disk_key is None else srccache_put("linear_cache", disk_key, ret)
  return ret
