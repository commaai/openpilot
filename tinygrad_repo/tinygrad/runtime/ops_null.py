import inspect, functools, itertools
from tinygrad.device import BufferStorage, BufferSpec, Buffer, Compiled, HostAllocator, MMIOInterface, Program, ProfileGraphEntry, ProfileGraphEvent
from tinygrad.renderer import Renderer, cstyle, nir, ptx, llvmir, wgsl, x86
from tinygrad.renderer.cstyle import CStyleLanguage
from tinygrad.uop.ops import UOp, Ops, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.helpers import getenv, dedup, prod, panic, cpu_events, perf_counter_us, NULL_ALLOW_COPYOUT, PROFILE
from tinygrad.codegen.hcq2 import QueueRenderer, assemble, layout_args, pack_args, get_call_kernel_args

class NullRenderer(CStyleLanguage):
  has_local = False
  float4 = "float4"
  barrier = {**CStyleLanguage.barrier, None: "// BARRIER"}
  type_map = {**CStyleLanguage.type_map, **{dt:dt.name for dt in dtypes.fp8s}}
  code_for_op = {**CStyleLanguage.code_for_op, Ops.THREEFRY: lambda a,b,dtype: f"threefry({a},{b})", Ops.MAX: lambda a,b,dtype: f"max({a},{b})"}
  def asm(self, prg: UOp) -> bytes:
    assert self.target.arch.startswith("gfx"), "only amd supports assembly"
    from tinygrad.renderer.amd.elf import assemble_linear
    return assemble_linear(prg, self.target.arch)

EXEC, COPY, WAIT, STORE, TIMESTAMP = range(5)
null_events:dict[tuple[str, str, bytes|None], int] = {}

@uopfunc
def null_submit(cmdbuf:UOp, doorbell:UOp) -> UOp: return doorbell.index(0).store(cmdbuf.index(0).load()).sink()

def null_cmd(devs:tuple[str, ...], op:int, *args:UOp|int) -> list[UOp]:
  return [a.getaddr(devs) if isinstance(a, UOp) else UOp.const(a, dtypes.uint64) for a in (op, *args, 0, 0, 0)][:4]
def null_event(device:str, name:str, key:bytes|None=None) -> int: return null_events.setdefault((device, name, key), len(null_events))

def null_exec(ctx:tuple[str, ...], call:UOp, prg:UOp) -> list[UOp]:
  args = get_call_kernel_args(call, prg, ctx)
  kernargs = UOp(Ops.LINEAR, src=tuple(pack_args(layout_args(args), 8 * max(len(args), 1))), arg="kernargs")
  return null_cmd(ctx, EXEC, kernargs, len(args), null_event(ctx[0], prg.src[0].arg.function_name, prg.key))

pm_null = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.PROGRAM, name="prg"),), name="call", allow_any_len=True), null_exec),
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), allow_any_len=True),
   lambda ctx, dst, src: null_cmd(ctx, COPY, dst, src, null_event(f"{src.device}:SDMA:0", f"{src.device} -> {dst.device}"))),
  (UPat.var("sig").after(UPat(Ops.RANGE, name="r")).index(UPat.const(0)).load(name="x").backedge(UPat.var("r"), UPat.var("x") < UPat.var("val")),
   lambda ctx, sig, x, r, val: null_cmd(ctx, WAIT, sig, val)),
  (UPat.var("sig").index(UPat.const(0)).store(UPat.var("val")), lambda ctx, sig, val: null_cmd(ctx, STORE, sig, val)),
  (UPat.native("timestamp").call(UPat.var("sig")), lambda ctx, sig: null_cmd(ctx, TIMESTAMP, sig.getaddr(ctx) + UOp.const(8, dtypes.uint64))),
])

class NullQueueRenderer(QueueRenderer): isel_matcher = pm_null
def null_queue_submit(s:UOp, q:UOp) -> UOp:
  return null_submit(assemble(s, NullQueueRenderer), UOp.alloc((1,), dtypes.uint8, device=q.device, name="doorbell"))

class NullProgram(Program['NullDevice']):
  def __init__(self, dev, obj, links=None): self.streams = [(i,prod(s)) for i,(n,_,_,s) in enumerate(obj.signature) if (n or "").startswith("cmdbuf")]
  def __call__(self, *args, **kwargs):
    st, words = perf_counter_us(), [w for i, n in self.streams for w in MMIOInterface(args[i], n, fmt='Q')[:]]
    # timestamps are emulated: every exec and copy takes 1us
    for op, addr, done in zip(words[0::4], words[1::4], itertools.accumulate(op in (EXEC, COPY) for op in words[0::4])):
      if op == TIMESTAMP: MMIOInterface(addr, 8, fmt='Q')[0] = int((st + done) * 1000)
    descs = [list(null_events)[event] for op, event in zip(words[0::4], words[3::4]) if op in (EXEC, COPY)] if PROFILE else []
    sigs = [st + sum(x[0] == d[0] for x in descs[:i]) + k for i, d in enumerate(descs) for k in (0, 1)]
    if descs: cpu_events.append(ProfileGraphEvent([ProfileGraphEntry(d, n, 2*i, 2*i+1, k) for i, (d, n, k) in enumerate(descs)], sigs))

class NullAllocator(HostAllocator):
  def _alloc(self, size:int, options, va=itertools.count(1 << 40, 1 << 32)) -> BufferStorage:
    return super()._alloc(size, options) if options.host or options.cpu_access else BufferStorage(next(va))
  def _copyin(self, dest, src:memoryview): pass
  def _copyout(self, dest:memoryview, src): NULL_ALLOW_COPYOUT or panic(RuntimeError, "no copyout on NULL")
  def _map(self, buf:Buffer) -> BufferStorage: return BufferStorage(buf._buf if buf.device.startswith("NULL") else buf.host.addr)

Compiled.pm_encode += PatternMatcher([
  (UPat.sink(arg=KernelInfo("null_compute_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"), null_queue_submit),
  (UPat.sink(arg=KernelInfo("null_copy_submit")).call(UPat(name="q")).after(allow_any_len=True, name="s"), null_queue_submit),
])

class NullDevice(Compiled):
  renderers = dedup([NullRenderer] + [r for m in [cstyle, nir, ptx, llvmir, wgsl, x86] for r in m.__dict__.values()
                                      if inspect.isclass(r) and issubclass(r, Renderer)])
  timeline = functools.cached_property(lambda self: self.host_buffer(16))
  error_state = functools.cached_property(lambda self: self.host_buffer(8))

  def __init__(self, device:str):
    assert (emu:=getenv("EMULATE", "")) == "", \
      "EMULATE is deprecated, use DEV=NULL:HIP:"+{"AMD":"gfx1100", "AMD_RDNA4":"gfx1201", "AMD_CDNA4":"gfx950"}.get(emu, "<arch>")
    super().__init__(device, NullAllocator(self), NullProgram)

  # its memory is fake: every placeholder on it gets host memory
  def host_buffer(self, n:int) -> Buffer: return Buffer(self.device, n, opaque=memoryview(bytearray(n)), options=BufferSpec(external_ptr=1))
