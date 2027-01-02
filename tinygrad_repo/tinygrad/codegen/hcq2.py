from typing import Any, Sequence
import itertools, ctypes, struct, time
from dataclasses import replace, dataclass
from collections import defaultdict, Counter
from tinygrad.helpers import dedup, unwrap, to_tuple, partition, to_name, VIZ, ALL2ALL, PROFILE, colored, size_to_str, prod
from tinygrad.device import Device, BufferSpec, Compiled, HCQ_DEVS, HOST_DEVS, UVM_DEVS, ProfileProgramEvent, is_iface_usb, host_of, last_host
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, graph_rewrite, uopfunc, sym_infer
from tinygrad.uop.ops import pm_renumber_slots, AxisType
from tinygrad.dtype import dtypes, AddrSpace, truncate
from tinygrad.renderer import Estimates, TinyELF, Renderer
from tinygrad.runtime.support.c import Struct

# **** calls

@dataclass(frozen=True)
class HCQInfo:
  device:tuple[str, ...]

  kernels:tuple[tuple, ...] = () # (device, name, estimates, timestamp slots, profile key, input slots of the buffers, (outs, ins))
  estimates:Estimates = Estimates()
  def __add__(self, o:"HCQInfo"): return HCQInfo(self.device + o.device, self.kernels + o.kernels, (self.estimates + o.estimates).simplify())

def get_call_arg_uops(call:UOp) -> tuple[UOp, ...]: return tuple(s for s in call.src[1:] if s.addrspace is not AddrSpace.ALU)

def get_call_outs_ins(call:UOp) -> tuple[tuple[int, ...], tuple[int, ...]]:
  ast = call.body
  if call.arg.hcq is not None: return (), ()
  if ast.op is Ops.PROGRAM: return tuple(ast.arg.outs), tuple(ast.arg.ins)
  if ast.op is Ops.STORE: return (0,), (1,)
  if ast.op is Ops.NATIVE and ast.arg.code == "encdec": return (0,), tuple(range(1, len(get_call_arg_uops(call))))
  return (), ()

def get_call_name(call:UOp, var_vals:dict[str, int]|None=None) -> str:
  def _uop_sz_to_str(uop:UOp) -> str: return size_to_str(sym_infer(prod(uop.shape) * uop.dtype.itemsize, var_vals or {}))
  def _dev_str(uop:UOp) -> str: return ', '.join(d[:7] for d in to_tuple(uop.device))

  ast, args = call.body, get_call_arg_uops(call)
  if ast.op is Ops.PROGRAM: return ast.src[0].arg.name
  if ast.op is Ops.STORE: return colored(f"copy {_uop_sz_to_str(args[0]):>10}, {_dev_str(args[0]):>7s} <- {_dev_str(args[1]):7s}", "yellow")
  if ast.op is Ops.NATIVE and ast.arg.code == "encdec": return colored(f"enc/dec {_uop_sz_to_str(args[0])}", "yellow")
  raise NotImplementedError("get_call_name is not implemented")

def estimate_uop(call:UOp) -> Estimates:
  call = call.without_after
  if call.arg.hcq is not None: return call.arg.hcq.estimates
  if (ast:=call.body).op is Ops.PROGRAM and (est:=ast.src[0].arg.estimates): return Estimates(*map(call.bind_symbols, (est.ops, est.lds, est.mem)))
  if ast.op is Ops.STORE or (ast.op is Ops.NATIVE and ast.arg.code == "encdec"):
    return Estimates(lds=(nbytes:=prod(call.src[1].shape) * call.src[1].dtype.itemsize), mem=nbytes)
  return Estimates()

def get_enqueue_dev(call:UOp) -> str|None:
  if call.op is not Ops.CALL or call.arg.hcq is not None: return None
  if call.body.op not in (Ops.PROGRAM, Ops.STORE) and not (call.body.op is Ops.NATIVE and call.body.arg.code == "encdec"): return None
  if call.body.op is Ops.STORE and (d:=Device.canonicalize(to_tuple(call.device)[0])).split(":")[0] in HCQ_DEVS - UVM_DEVS: return d
  dev = Device.canonicalize(to_tuple(get_call_arg_uops(call)[0].device)[0])
  return None if dev.split(":")[0] not in HCQ_DEVS or (call.body.op is Ops.STORE and dev.split(":")[0] in UVM_DEVS) else dev

def unwrap_lane(v:UOp) -> tuple[UOp, int|None, int]: # look through views and a lane select to (base, lane, byte offset)
  sel, off = v.buffer_view
  if sel.op is not Ops.MSELECT: return sel, None, off
  return (inner:=sel.src[0].buffer_view)[0], sel.arg, off + inner[1]

# **** commands

def timeline(dev:str) -> UOp: return UOp.extern((2,), dtypes.u64, dev, "timeline")
def timeline_value(dev:str) -> UOp: return timeline(dev).index(1).load()

def make_program(prg:UOp, size:int, device:str) -> UOp:
  slot = int.from_bytes(prg.key[:8], "little")
  if PROFILE: Compiled.profile_events.append(ProfileProgramEvent(device, prg.src[0].arg.function_name, prg.src[3].arg, slot, prg.key))
  return UOp.alloc((size,), dtypes.u8, slot, device=device, name="program")

def queue_param(dev:str, queue:str) -> UOp: return UOp.param(0, dtypes.u8, 1, dev, name=queue) # the queue instance: its device and name
def make_submit(*cmds:UOp, q:UOp, deps:tuple[UOp, ...]) -> UOp: # a submit calls its commands on a queue, after deps
  kind = to_name(Device.get_class(q.device).__name__[:-6], q.arg.name.split(":")[0], "submit") # nv_compute_submit: the backend matches the kind
  return UOp.sink(*cmds, arg=KernelInfo(kind)).call(q).after(*deps)

@uopfunc
def do_get_time_ms(ms:UOp) -> UOp:
  ts = UOp.placeholder((2,), dtypes.u64, addrspace=AddrSpace.REG)
  ts = ts.after(UOp.native("clock_gettime", dtype=dtypes.i32).call(UOp.const(time.CLOCK_MONOTONIC, dtypes.i32), ts.index(0)))
  return ms.index(0).store(ts[0] * 1000 + ts[1] // 1000000).sink()
def get_time_ms(dep:UOp) -> UOp: return (ms:=UOp.placeholder((1,), dtypes.u64, addrspace=AddrSpace.REG)).after(do_get_time_ms(ms.after(dep)))[0]

@uopfunc
def hcq_fence(slot:UOp, tl:UOp) -> UOp: # wait for the previous run of this schedule
  tl = tl.replace(arg=replace(tl.arg, volatile=True)) # make it volatile, since it's polled

  loop = UOp.loop(next(UOp.unique_num), start:=get_time_ms(target:=slot.index(0).load()))
  done = tl.after(target, loop).index(0).load()
  return done.backedge(loop, (done < target) & (get_time_ms(done) - start < int(Compiled.wait_timeout_ms))).sink()

def make_fence(slots:dict[str, UOp], num_queues:dict[str, int]) -> UOp:
  fences = [hcq_fence(patch(b, [], bytes(b.nbytes())).shrink(((i:=2 * num_queues[dev], i + 1),)), timeline(dev)) for dev, b in slots.items()]
  rearmed = [slots[dev].after(*fences).index(2 * i).store(0) for dev, n in num_queues.items() for i in range(n)]
  return UOp.group(*rearmed).barrier()

def announce(slots:dict[str, UOp], num_queues:dict[str, int], dep:UOp) -> list[UOp]: # bump the timeline and record it for the next run's fence
  bumped = [timeline(dev).after(dep).index(1).store(timeline_value(dev) + 1) for dev in slots]
  return bumped + [buf.after(dep).index(2 * num_queues[dev]).store(timeline_value(dev) + 1) for dev, buf in slots.items()]

def poll(buf:UOp, value:UOp) -> UOp:
  x = buf.after(loop:=UOp.loop(next(UOp.unique_num))).index(0).load()
  return x.backedge(loop, x < value)
def copy_bytes(dst:UOp, src:UOp, n:int) -> UOp: return UOp.param(0, dtypes.u8, n).store(UOp.param(1, dtypes.u8, n)).call(dst, src)

# **** patchers

def _is_link_patch(w:UOp) -> bool:
  if w.op is Ops.GETADDR: return unwrap_lane(w.src[0])[0].op is not Ops.PARAM # an input's is runtime
  if w.op is Ops.BUFFER: return w.addrspace is AddrSpace.GLOBAL # a register is written at runtime
  if w.op in {Ops.LOAD, Ops.CALL, Ops.PARAM}: return False
  if w.op is Ops.PROGRAM: return True
  return all(_is_link_patch(s) for s in w.src)

def patch(buf:UOp, rows:Sequence[tuple[int|UOp, UOp]], blob:bytes|None=None) -> UOp:
  # group into stacks based on dtype, alignment, is_link (rt/lt can't share a store) and ranges (a ranged offset is a loop)
  groups:dict[tuple, list[tuple[int|UOp, UOp]]] = defaultdict(list)
  for o, w in rows:
    phase, rngs = (o % w.dtype.itemsize, ()) if isinstance(o, int) else (o.vmin % w.dtype.itemsize, tuple(o.ranges))
    groups[(w.dtype, phase, _is_link_patch(w), rngs)].append((o, w))

  # a link patch writes the bare buffer after the blob, a runtime patch writes it after its deps
  dep = [buf.without_after.store(UOp(Ops.BINARY, arg=blob).bitcast(buf.dtype))] if blob is not None else []
  base, stores = buf.after(*dep), []
  for (dt, phase, link, rngs), grp in groups.items():
    view = (buf.without_after.after(*dep) if link else base)[phase:phase + (buf.max_numel() - phase) // dt.itemsize * dt.itemsize].bitcast(dt)
    offs = [UOp.const(i) if isinstance(i:=(o - phase) // dt.itemsize, int) else i for o, _ in grp]
    stores.append(view.index(UOp.stack(*offs)).store(UOp.stack(*[w for _, w in grp])).end(*rngs))
  return buf.after(*dep, *stores)

def get_call_kernel_args(call:UOp, prg:UOp, devs:tuple[str, ...]) -> list[UOp]:
  return [call.scalar_arg(p).ccast(p.dtype) if p.addrspace is AddrSpace.ALU else
          call.src[1+p.arg.slot].getaddr(devs) for p in prg.kernel_params]

def layout_args(args:Sequence[UOp|int], offset:int=0) -> list[tuple[int, UOp]]:
  words = [a if isinstance(a, UOp) else UOp.const(a, dtypes.u32) for a in args]
  return [(offset + o, w) for (o, _), w in zip(TinyELF.iter_sig(tuple((None, AddrSpace.ALU, w.dtype, ()) for w in words)), words)]

def pack_args(args:list[tuple[int, UOp]], size:int, base:bytes=b"") -> list[UOp]:
  words, end, base = [], 0, base.ljust(size, b"\0")
  for offset, arg in sorted(args, key=lambda x: x[0]):
    assert end <= offset <= size - arg.dtype.itemsize, f"args overlap or overrun at {offset}"
    words += [UOp(Ops.BINARY, arg=base[end:offset]), arg] if offset != end else [arg]
    end = offset + arg.dtype.itemsize
  return words + [UOp(Ops.BINARY, arg=base[end:])]

def ccall(fn:Any, *args:UOp|int) -> UOp:
  ret = dtypes.void if fn.restype is None else getattr(dtypes, fn.restype.__name__[2:], dtypes.u64) # void, c_int -> int, pointers -> u64
  return UOp.native(fn.__name__, dtype=ret).call(*[UOp.const(a, dtypes.i32) if isinstance(a, int) else a for a in args])

def cstruct(struct_t:type[Struct], **fields:UOp|int) -> UOp:
  rows = [((f:=getattr(struct_t, n)).offset, UOp.const(v, {d.itemsize: d for d in dtypes.uints}[f.size])) for n, v in fields.items()]
  buf = UOp.alloc((ctypes.sizeof(struct_t),), dtypes.u8, device=host_of(), name=struct_t.__name__)
  return patch(buf, rows, bytes(ctypes.sizeof(struct_t)))

# **** prep: unwrap multi, staging copies

def unwrap_call(call:UOp) -> UOp|None:
  if (n:=max([len(to_tuple(a.device)) for a in get_call_arg_uops(call)], default=1)) == 1: return None
  # each device gets its lane of the args, the device number is bound to it
  return UOp(Ops.LINEAR, src=tuple(call.replace(src=(call.body, *[a.bind(i) if a.is_variable and a.arg.name == "_device_num" else a.src[i]
                                                                   if a.op is Ops.MSTACK else a.mselect(i) if len(to_tuple(a.device)) > 1
                                                                   else a for a in call.src[1:]])) for i in range(n)))
pm_unwrap_multi = PatternMatcher([(UPat(Ops.CALL, name="call"), unwrap_call)])

def split_rdma(dst:UOp, src:UOp) -> UOp|None:
  devs = [to_tuple(b.device)[0] for b in (dst, src)]
  if host_of(devs[0]) == host_of(devs[1]): return None # not 2 nodes

  if not all(Device.target_for(d).interface.endswith("PCI") for d in devs): return None
  from tinygrad.runtime.ops_rdma import rdma_nic_for, rdma_copy
  if None in (nics:=[rdma_nic_for(Device[d], Device[min(devs)]) for d in devs]): return None
  pair = (min(devs), max(devs))
  return UOp(Ops.LINEAR, src=(rdma_copy(src, unwrap(nics[1]), pair, False), rdma_copy(dst, unwrap(nics[0]), pair, True)))

def stage_copy(call:UOp, dst:UOp, src:UOp) -> UOp|None:
  devs = [Device.canonicalize(to_tuple(b.device)[0]) for b in (dst, src)]
  if any(d.startswith("RDMA") for d in devs): return None # over the nic
  if not (device:=get_enqueue_dev(call)): return None

  from tinygrad.runtime.ops_disk import is_disk_read
  host, peer, iface = host_of(device), devs[device == devs[0]], (t:=Device.target_for(device)).interface or t.device
  reach = {"PYTHON", "NPY", "DISK"} if iface.endswith("USB") else {iface, "PYTHON"} | ({"DISK"} if is_disk_read(call) else set()) # ops_disk stages it
  if t.device != host and peer not in (device, host) and (host_of(peer) != host or ((o:=Device.target_for(peer)).interface or o.device) not in reach):
    stage = UOp.alloc(src.max_shape, src.dtype, device=host)
    return UOp(Ops.LINEAR, src=(stage.store_call(src), dst.store_call(stage)))

  for d in devs: Device.get_class(d)
  if (ret:=Compiled.pm_prep.rewrite(call)) is not None or t.get("copy", 1): return ret
  # A kernel runs on its first buffer's device. For a push, slot 0 must be the source, not the destination.
  push = device != devs[0]
  args = (src, dst) if push else (dst, src)
  out = UOp.param(1 if push else 0, dtypes.u8, dst.max_numel() * dst.dtype.itemsize, device=device)
  inp = UOp.param(0 if push else 1, dtypes.u8, sz:=src.max_numel() * src.dtype.itemsize, device=device)
  ast = out.index(r:=UOp.range(sz, 0, AxisType.WEAK)).store(inp.index(r).load()).end(r).sink(arg=KernelInfo())
  return call.replace(src=(ast, *args))

pm_insert_copy_staging = PatternMatcher([
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), allow_any_len=True), split_rdma),
  (UPat(Ops.CALL, src=(UPat(Ops.STORE), UPat(name="dst"), UPat(name="src")), name="call", allow_any_len=True), stage_copy),
])

# **** 1. enqueue

class DepsTracker:
  def __init__(self, queue_of:Sequence[Any]):
    self.queue_of = queue_of
    self.ranges:dict[tuple[UOp, int|None], list[tuple[int, int, bool, int]]] = defaultdict(list) # per (base, lane): (start, end, is_write, tag)

  def access_resources(self, accesses:Sequence[tuple[UOp, bool]], tag:int) -> list[int]: # (buffer, is_write) accesses -> earlier tags to wait on
    lanes = [(*unwrap_lane(b), b, is_write) for b, is_write in accesses]
    spans = [((base, lane), off, off + b.max_numel() * b.dtype.itemsize, is_write) for base, lane, off, b, is_write in lanes]

    # a write waits for the overlapping reads and writes, a read for the overlapping writes
    waits = [t for key, start, end, is_write in spans for lo, hi, was_write, t in self.ranges[key]
             if lo < end and start < hi and (is_write or was_write)]

    # a write owns its span: the earlier accesses keep only the parts outside it.
    for key, start, end, is_write in spans:
      if is_write:
        self.ranges[key] = [(lo, hi, w, t) for a, b, w, t in self.ranges[key] for lo, hi in ((a, min(b, start)), (max(a, end), b)) if lo < hi]
      else: self.ranges[key] = [r for r in self.ranges[key] if r[:3] != (start, end, False) or self.queue_of[r[3]] != self.queue_of[tag]]
      self.ranges[key].append((start, end, is_write, tag))
    return dedup(waits)

def enqueue_batch(batch:list[tuple[UOp, str, str]]) -> UOp: # (call, device, queue) per call
  tracker, subs = DepsTracker([(dev, queue) for _, dev, queue in batch]), list[UOp]()
  qs = {q: queue_param(*q) for q in dedup(tracker.queue_of)}
  for tag, (c, dev, queue) in enumerate(batch):
    outs, ins = get_call_outs_ins(c)
    deps = tracker.access_resources([(s, k in outs or k not in ins) for k, s in enumerate(c.src[1:]) if s.addrspace is not AddrSpace.ALU], tag)
    subs.append(make_submit(c, q=qs[dev, queue], deps=tuple(subs[t] for t in deps)))
  return UOp(Ops.LINEAR, src=tuple(subs))

def enqueue(l:UOp) -> UOp: # the calls of a batch run without the host: a LINEAR of them stands where they were
  copies = [c for c in l.src if c.op is Ops.CALL and c.body.op is Ops.STORE]
  ring = sorted({Device.canonicalize(d) for c in copies for b in get_call_arg_uops(c) for d in to_tuple(b.device) if d.split(":")[0] in HCQ_DEVS})
  # TODO: handle max queue amt better
  num_copy = max(1, min(len(ring), 8 if {d.split(":")[0] for d in ring} == {"AMD"} else 1) if ALL2ALL >= 1 else 1)
  copy_of = {(dst, src): (i - j - 1) % len(ring) % num_copy for i, dst in enumerate(ring) for j, src in enumerate(ring)}

  def queue_for(c:UOp) -> str:
    if c.body.op is Ops.PROGRAM: return "COMPUTE:0"
    if c.body.op is Ops.NATIVE: return "ENCDEC:0"
    return f"COPY:{copy_of.get((Device.canonicalize(to_tuple(c.src[1].device)[0]), Device.canonicalize(to_tuple(c.src[2].device)[0])), 0)}"

  srcs:list[UOp] = []
  for host, grp in itertools.groupby(((c, get_enqueue_dev(c)) for c in l.src), key=lambda e: e[1] and last_host(e[1])):
    if host is None: srcs += [c for c, _ in grp]
    else:
      run = [(c, unwrap(d)) for c, d in grp]
      groups = {d: (host_of(d), d if is_iface_usb(d) else (t:=Device.target_for(d)).interface or t.device) for d in dedup(d for _, d in run)}
      srcs.append(UOp(Ops.LINEAR, src=tuple(enqueue_batch([(c, d, queue_for(c)) for c, d in run if groups[d] == g]) for g in dedup(groups.values()))))
  return l.replace(src=tuple(srcs))

# **** 2. merge

def merge_batch(batch:UOp, profile:bool) -> UOp:
  subs, tag_of = [s.without_after for s in batch.src], {s: tag for tag, s in enumerate(batch.src)}
  calls, queue_of = [s.body.src[0] for s in subs], [(s.src[1].device, s.src[1].arg.name) for s in subs]
  deps = [[tag_of[d] for d in s.src[1:]] if s.op is Ops.AFTER else [] for s in batch.src]

  # the other devices whose memory a call touches: a usb gpu can't reach host memory
  reach = {dev: HCQ_DEVS if is_iface_usb(dev) else HCQ_DEVS | HOST_DEVS for dev, _ in dedup(queue_of)}
  arg_devs = [{Device.canonicalize(x) for b in get_call_arg_uops(c) for x in to_tuple(b.device)} for c in calls]
  touched = [{x for x in xs if x.split(":")[0] in reach[dev]} - {dev} for xs, (dev, _) in zip(arg_devs, queue_of)]

  # queues and devices in first-use order, a call's own device then the peers it touches: a peer may have no queue of its own
  tags = {q: [tag for tag, x in enumerate(queue_of) if x == q] for q in dedup(queue_of)}
  peers = {q: {dev for tag in ts for dev in touched[tag]} for q, ts in tags.items()}
  queues = {dev: [queue for d, queue in tags if d == dev] for dev in dedup([x for (d, _), t in zip(queue_of, touched) for x in [d, *sorted(t)]])}

  # a slot is [signal][timestamp], 16 bytes: the queue signals, the timeline, then two per call if profiling
  slots = {dev: UOp.alloc((2 * (len(qs) + 1 + (2 * len(calls) if profile else 0)),), dtypes.u64, device=dev,
                          spec=BufferSpec(host=True, uncached=True, cpu_access=True), name="slots") for dev, qs in queues.items()}
  def slot(dev:str, i:int) -> UOp: return slots[dev].shrink(((2 * i, 2 * i + 2),)) # not a slice: 10x the cost
  def signal(dev:str, queue:str) -> UOp: return slot(dev, queues[dev].index(queue))
  def stamps(dev:str, tag:int) -> tuple[int, ...]: return (st:=len(queues[dev]) + 1 + 2 * tag, st + 1) if profile else ()
  def waits(on:dict[tuple[str, str], int]) -> list[UOp]: return [poll(signal(*q), UOp.const(tag + 1, dtypes.u64)) for q, tag in on.items()]

  # another queue: wait for its latest dep
  call_waits = [{queue_of[t]: t for t in sorted(deps[tag]) if queue_of[t] != q} for tag, q in enumerate(queue_of)]

  # NV waits break QMD chaining, so a call on an NV compute queue that waits also waits for the previous launch there
  # TODO: can we handle that better for nv?
  prev = {tag: p for q, ts in tags.items() if q[0].split(":")[0] == "NV" and q[1].startswith("COMPUTE") for p, tag in itertools.pairwise(ts)}
  call_waits = [on | {queue_of[tag]: prev[tag]} if on and tag in prev else on for tag, on in enumerate(call_waits)]

  # a device's closer advances its timeline, after the last call of every other queue that touches its memory
  users = {dev: sorted(q for q, ps in peers.items() if dev == q[0] or dev in ps) for dev in queues}
  closers = {dev: users[dev][0] if dev.split(":")[0] in HOST_DEVS else (dev, qs[0] if len(qs) == 1 else "COMPUTE:0") for dev, qs in queues.items()}
  close_waits = {dev: {q: tags[q][-1] for q in users[dev] if q != closers[dev]} for dev in queues}
  signals = {tag for on in [*call_waits, *close_waits.values()] for tag in on.values()}

  # a queue starts behind the previous batch on its device and its peers
  lines:dict[tuple[str, str], list[UOp]] = {}
  for q in dedup(queue_of + list(closers.values())):
    lines[q] = [poll(timeline(d), timeline_value(d)) for d in [q[0], *sorted(peers.get(q, ()))]] if q in tags or not queues[q[0]] else []
    if lines[q]: lines[q].append(UOp(Ops.BARRIER, arg="system"))
  for q, ts in tags.items():
    barrier = 0
    for tag in ts:
      stamp = [UOp.native("timestamp").call(slot(q[0], i)) for i in stamps(q[0], tag)]
      if any(queue_of[t] == q and t >= barrier for t in deps[tag]): # same queue: a barrier, unless one since the dep covers it
        barrier = tag
        lines[q].append(UOp(Ops.BARRIER))
      if call_waits[tag]: lines[q] += waits(call_waits[tag]) + [UOp(Ops.BARRIER, arg="system")]
      lines[q] += stamp[:1] + list(subs[tag].body.src) + stamp[1:]
      if tag in signals: lines[q].append(signal(*q).index(0).store(UOp.const(tag + 1, dtypes.u64)))
  for dev in queues: lines[closers[dev]] += waits(close_waits[dev]) + [timeline(dev).index(0).store(timeline_value(dev) + 1)]

  # the host submits the queues one after another, behind the previous run of this batch
  fence = make_fence(slots, num_queues:={dev: len(qs) for dev, qs in queues.items()})
  submits:list[UOp] = []
  for q, cmds in lines.items(): submits.append(make_submit(*cmds, q=queue_param(*q), deps=(fence, *submits[-1:])))
  sink = UOp.sink(submits[-1], *announce(slots, num_queues, submits[-1]), arg=KernelInfo("hcq_submit", estimates=Estimates(), optimized=True))

  # per call metadata
  estimates = [estimate_uop(c) for c in calls]
  args = [[c.src[1 + g].storage_base for g in getattr(c.body.arg, "globals", range(len(c.src) - 1))] for c in calls]
  bufs = [tuple(b.arg.slot for b in a) if all(b.op in (Ops.PARAM, Ops.EXTERN) for b in a) else () for a in args]
  kerns = tuple(zip([dev for dev, _ in queue_of], map(get_call_name, calls), estimates,
                    [tuple(2 * s + 1 for s in stamps(dev, tag)) for tag, (dev, _) in enumerate(queue_of)],
                    [c.body.key if c.body.op is Ops.PROGRAM else None for c in calls], bufs, map(get_call_outs_ins, calls)))
  info = HCQInfo(tuple(queues), kernels=kerns,
                 estimates=Estimates(*[sum(x*n for x, n in Counter(t).items()) for t in zip(*[vars(e).values() for e in estimates])]).simplify())
  call, host = sink.call(*(slots.values() if profile else ()), hcq=info), host_of(queue_of[0][0])
  while host_of(host) != host:
    call, host = UOp.sink(make_submit(call, q=queue_param(host, "COMPUTE:0"), deps=()), arg=sink.arg).call(*call.src[1:], hcq=info), host_of(host)
  return call

def merge_run(run:UOp, profile:bool) -> UOp: # the batches of a run are one call: no batch of an rdma copy between nodes waits alone
  calls = [merge_batch(b, profile) for b in run.src]
  sink = UOp.sink(*[s for c in calls for s in c.body.src], arg=calls[0].body.arg)
  return sink.call(*[a for c in calls for a in c.src[1:]], hcq=sum([c.arg.hcq for c in calls[1:]], calls[0].arg.hcq))

def merge(l:UOp, profile:bool) -> UOp: return l.replace(src=tuple(merge_run(r, profile) if r.op is Ops.LINEAR else r for r in l.src))

def sched_batches(l:UOp, profile:bool) -> UOp:
  l = enqueue(l)
  if VIZ: graph_rewrite(l, PatternMatcher([]), name="View Enqueued Calls")
  l = merge(l, profile)
  if VIZ: graph_rewrite(l, PatternMatcher([]), name="View Queue Programs")
  return l

# **** 3. encode

class QueueRenderer(Renderer):
  isel_matcher: PatternMatcher
  def ctx(self, q:UOp) -> Any: return (q.device,)
  def select_line(self, u:UOp, ctx:Any) -> list[UOp|int]:
    if (words:=self.isel_matcher.rewrite(u, ctx)) is not None: return words
    if u.op in {Ops.PARAM, Ops.BARRIER}: return [] # nothing to start or flush
    raise RuntimeError(f"cannot lower {u.op} to queue words:\n{u.render_uir()}")
  def select(self, q:UOp, lines:tuple[UOp, ...]) -> list[UOp|int]:
    # the queue is the first line
    ctx = self.ctx(q)
    return [w for u in (q, *lines) for w in self.select_line(u, ctx)]

def encode_words(words:Sequence[UOp|int]) -> tuple[bytes, list[tuple[int, UOp]]]:
  blob, patches = bytearray(), list[tuple[int, UOp]]()
  for w in words:
    if isinstance(w, int): blob += struct.pack("I", truncate[dtypes.u32](w))
    else:
      # look through casts
      inner = w
      while inner.op is Ops.CAST: inner = inner.src[0]
      if inner.op is Ops.BINARY: blob += inner.arg
      elif inner.op is Ops.CONST: blob += struct.pack(unwrap(w.dtype.fmt), truncate[w.dtype](inner.val))
      else:
        patches.append((len(blob), w))
        blob += bytes(w.dtype.itemsize)
  return bytes(blob), patches

def loopify_patches(patches:Sequence[tuple[int, UOp]]) -> list[tuple[int|UOp, UOp]]: # loop over patches with the same value
  # aligned runtime words can loop
  loopable, rest = partition(patches, lambda p: p[0] % 4 == 0 and p[1].dtype.itemsize in (4, 8) and not _is_link_patch(p[1]))
  uses = {w: [o for o, _ in grp] for w, grp in itertools.groupby(sorted(loopable, key=lambda p: p[1].key), key=lambda p: p[1])}

  # a repeated word loops over a table of its offsets
  tables = {w: UOp(Ops.BINARY, arg=struct.pack(f"<{len(offs)}I", *offs)).bitcast(dtypes.u32) for w, offs in uses.items() if len(offs) > 1}
  looped = {w: table.index(UOp.range(len(uses[w]), next(UOp.unique_num))).load() for w, table in tables.items()}
  dwords = [(off + 4 * k, (w >> 32 * k).cast(dtypes.u32)) for w, off in looped.items() for k in range(w.dtype.itemsize // 4)]
  return rest + [(o, w) for o, w in loopable if w not in looped] + dwords

def assemble(s:UOp, renderer:type[QueueRenderer], device:str|None=None) -> UOp:
  # submit(lines) -> patched cmdbuf
  q, lines, deps = s.without_after.src[1], s.without_after.body.src, s.src[1:]
  blob, patches = encode_words(renderer(Device.target_for(q.device)).select(q, lines))
  cmdbuf = UOp.alloc((len(blob),), dtypes.u8, device=device or q.device, name=to_name("cmdbuf", q.arg.name)).after(*deps)
  stream = patch(cmdbuf, loopify_patches(patches), blob)

  # nested linears (like kernargs) merge into a buffer, patched before the stream
  lins = dedup([g.src[0] for g in UOp.sink(*[w for _, w in patches]).toposort() if g.op is Ops.GETADDR and g.src[0].op is Ops.LINEAR])
  if not lins: return stream

  nested, nested_patches, spans = bytearray(), list[tuple[int, UOp]](), dict[UOp, tuple[int, int]]()
  for lin in lins:
    nested += bytes(-len(nested) % 128) # each is 128 aligned in the buffer
    lin_blob, lin_patches = encode_words(lin.src)
    spans[lin] = (len(nested), len(nested) + len(lin_blob))
    nested_patches += [(len(nested) + o, w) for o, w in lin_patches]
    nested += lin_blob

  # a nested linear is its view of the buffer
  buf = UOp.alloc((len(nested),), dtypes.u8, device=q.device, name=to_name(lins[0].arg, q.arg.name))
  views = {lin: buf.shrink(((start, end),)) for lin, (start, end) in spans.items()}
  return stream.after(patch(buf.after(*deps), loopify_patches(nested_patches), bytes(nested))).substitute(views)

# **** 4. lift

def hoist_links(ctx:list[UOp], a:UOp) -> UOp|None:
  links, rest = partition(a.src[1:], lambda s: s.op is Ops.STORE and _is_link_patch(s))
  if not links: return None
  ctx.extend(links)
  return a.src[0].after(*rest)
pm_hoist_links = PatternMatcher([(UPat(Ops.AFTER, name="a"), hoist_links)])

pm_lift_deps = PatternMatcher([
  # f(x.after(dep)) -> f(x).after(dep)
  (UPat((Ops.SHRINK, Ops.BITCAST, Ops.MSELECT, Ops.GETADDR), src=(UPat(Ops.AFTER, name="a"),), allow_any_len=True, name="u"),
   lambda a, u: u.replace(src=(a.src[0], *u.src[1:])).after(*a.src[1:])),

  # x.after(a).after(b) -> x.after(a, b)
  (UPat(Ops.AFTER, src=(UPat(Ops.AFTER, name="a"),), allow_any_len=True, name="u"), lambda a, u: a.src[0].after(*dedup([*a.src[1:], *u.src[1:]]))),
])

def _needs_arg(u:UOp, root:bool) -> bool:
  if u.op in (Ops.BUFFER, Ops.ALLOC, Ops.EXTERN): return u.addrspace is AddrSpace.GLOBAL or u.is_variable
  # every Variable is an arg, the root also takes the inputs
  return u.op is Ops.PARAM and (u.is_variable or root)

def _param_for(u:UOp, slot:int) -> UOp:
  if u.op is Ops.GETADDR or u.is_variable:
    return UOp.param(slot, u.commit_dtype(dtypes.i32), name=u.arg.name if u.is_variable else None, addrspace=AddrSpace.ALU).cast(u.dtype)
  name = f"{u.arg.name}_{slot}" if u.op in (Ops.ALLOC, Ops.EXTERN) and u.arg.name else None
  return UOp.param(slot, u.dtype, u.max_numel(), host_of(), name=name)

def lift(call:UOp, root:bool=False) -> UOp: # callees are lifted already
  body, args = graph_rewrite(call.body, pm_lift_deps + pm_renumber_slots, init_ctx=itertools.count, walk=True, name="lift deps"), list(call.src[1:])
  nodes = body.toposort(gate=lambda u: u.op is not Ops.GETADDR)
  leaves = dedup([u for u in nodes if _needs_arg(u, root)] + [g for u in nodes for g in u.src if g.op is Ops.GETADDR])
  slots = args + (new:=[u for u in leaves if u not in args])
  body = body.substitute({u: _param_for(u, slots.index(u)) for u in leaves}, walk=True)

  # new args in the caller
  own = {p: args[p.arg.slot].without_after for u in new for p in u.toposort() if p.op is Ops.PARAM and p.arg.name and not _needs_arg(p, root)}
  return call.replace(src=(body, *args, *UOp.sink(*new).substitute(own, walk=True).src))

pm_lift = PatternMatcher([
  # a param of a lowered function
  (UPat(Ops.PARAM, name="u"), lambda u: u.replace(arg=replace(u.arg, device=None)) if u.arg.name is not None else None),
  (UPat(Ops.CALL, src=(UPat(Ops.SINK),), allow_any_len=True, name="call"), lift), # lift allocs and getaddrs
])
