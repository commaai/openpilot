"""Architecture-neutral helpers for instruction emulators lowered to tinygrad UOps."""
import itertools
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import dedup
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc, graph_rewrite, PatternMatcher, UPat, AxisType

def emit_instruction(impl:UOp) -> UOp:
  """Emit an instruction implementation as a CALL with renumbered local PARAM slots."""
  bufs = [u for u in impl.toposort() if u.op is Ops.PARAM]
  body = impl.substitute({b:UOp.param(i, b.dtype, b.shape, name=b.arg.name, addrspace=b.addrspace) for i,b in enumerate(bufs)}, walk=True)
  return body.call(*bufs)

def emit_block(instructions:list[UOp], values:dict[UOp, int], buffers:dict[UOp, UOp], route:UOp) -> UOp:
  """Emit instruction CALLs as one basic block in a masked parallel loop.

  vals: maps ALU params to compile time constants.
  bufs: maps GLOBAL params to storage. Equal shapes share storage, different shapes split storage evenly across parallel loop iterations.
  """
  bufs = dedup([b for call in instructions for b in call.src_without_body if b.op is Ops.PARAM or b.addrspace is AddrSpace.ALU])
  block_params = {b:UOp.param(i, b.dtype, b.shape, addrspace=b.addrspace) for i,b in enumerate(bufs)}
  linear = list(block_params.values())
  for call in instructions: linear.append(call.replace(src=(call.body, *(block_params[b] for b in call.src_without_body))))
  block = UOp(Ops.PROGRAM, src=(sink:=UOp.sink(*linear, arg=KernelInfo("emu_block")), UOp(Ops.LINEAR, src=(*linear, sink))))
  block_args = [UOp.const(values[b], b.dtype) if b.op is Ops.PARAM and b.addrspace is AddrSpace.ALU else b for b in bufs]
  bufs = [b if b.addrspace is AddrSpace.ALU else buffers[b] for b in block_args]
  bufs.append(UOp.param(-1, route.dtype, addrspace=AddrSpace.ALU))
  params = [UOp.param(i, a.dtype, a.shape, addrspace=b.addrspace) for i,(a,b) in enumerate(zip(bufs, block_args))]
  params.append(UOp.param(len(block_args), route.dtype, addrspace=AddrSpace.ALU))
  # add gate and parallel range to the basic block CALL; downstream emit_dispatch binds the final block PC argument.
  n_waves = buffers[route].shape[0]
  w = UOp.range(n_waves, 0, AxisType.WEAK, dtype=dtypes.int)
  gate = (UOp.range(params[block_args.index(route)][w].load().eq(params[-1]).cast(route.dtype), 1, dtype=dtypes.int),) if route in block_args else ()
  call_args = [p if b.addrspace is AddrSpace.ALU else p.after(*gate, w).shrink(((w*stride, (w+1)*stride),))
               if (stride:=0 if b.shape == buffers[b].shape else buffers[b].shape[0]//n_waves) else p.after(*gate, w)
               for b,p in zip(block_args, params)]
  body = UOp.group(block.call(*call_args), *gate, w).end(*gate).end(w).sink(arg=KernelInfo("emu_waves"))
  return body.call(*bufs)

@uopfunc
def emu_loop_active(routes:UOp, active:UOp, header:UOp, count:UOp):
  w = UOp.range(count, 0, dtype=dtypes.int)
  return active[0].store(routes[w].load().eq(header).cast(dtypes.u32).reduce(w, arg=Ops.MAX).ne(0)).sink()

# a block has an empty body; a loop contains its header block and the rest of its iteration.
CFGRegion = tuple[int, list["CFGRegion"]]

def cfg_regions(paths:dict[int, dict[int, int]], entry:int) -> list[CFGRegion]:
  """Partition a CFG into sequential regions and nested loops in execution order."""
  # number the reachable blocks in DFS postorder, without recursion on long instruction streams.
  order:dict[int, int] = {}
  seen, pending = set(), [(entry, False)]
  while pending:
    pc, visited = pending.pop()
    if visited: order[pc] = len(order)
    elif pc not in seen:
      seen.add(pc)
      pending.append((pc, True))
      pending.extend((dst, False) for dst in sorted(paths[pc], reverse=True))
  preds:dict[int, set[int]] = {pc:set() for pc in order}
  for pc in order:
    for dst in paths[pc]: preds[dst].add(pc)
  def build(remaining:set[int]) -> list[CFGRegion]:
    regions: list[CFGRegion] = []
    # reverse postorder and predecessor walks partition this region into SCCs in execution order.
    for pc in sorted(remaining, key=order.__getitem__, reverse=True):
      if pc not in remaining: continue
      component, todo = set(), [pc]
      while todo:
        if (dst:=todo.pop()) not in remaining: continue
        remaining.remove(dst)
        component.add(dst)
        todo.extend(preds[dst])
      body:list[CFGRegion] = []
      if len(component) > 1 or pc in paths[pc]:
        # Bourdoncle WTO: removing the max-postorder head exposes nested loops; the original DFS order still applies,
        # and after one pass through body every wave still in component is guaranteed to be at pc.
        body = [(pc, [])] + build(component - {pc})
      regions.append((pc, body))
    return regions
  return build(set(order))

def call_post_lift(call:UOp):
  body = graph_rewrite(call.body, pm_post_lift, name="post lift", walk=True, init_ctx=itertools.count)
  return call.replace(src=(body,)+call.src_without_body)

pm_post_lift = PatternMatcher([
  # remove NATIVE
  (UPat(Ops.NATIVE, name="native"), lambda native: native.src[0]),
  # renumber ALLOC
  (UPat(Ops.ALLOC, name="x"), lambda ctx,x: UOp.alloc(x.shape, x.dtype, next(ctx), x.addrspace)),
  # recursively call post lift
  (UPat(Ops.CALL, name="call"), call_post_lift),
])
