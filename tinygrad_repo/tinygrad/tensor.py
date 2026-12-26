# inspired by https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py
from __future__ import annotations
import time, functools, sys, inspect, pathlib, hashlib, weakref
from dataclasses import dataclass, field, replace
from typing import Callable, cast, ParamSpec, TypeVar, TYPE_CHECKING
if TYPE_CHECKING: import numpy
from tinygrad.dtype import DType, DTypeLike, dtypes, ConstType, least_upper_dtype, to_dtype, _from_np_dtype, _to_np_dtype, PyConst, AddrSpace
from tinygrad.helpers import all_int, getenv, fetch, PROFILE, TracingKey, is_numpy_ndarray, prod, canonicalize_device_name, VALIDATE_WITH_CPU
from tinygrad.helpers import Context, cpu_profile, disable_gc, VIZ, CAPTURING, is_disk_device, canonicalize_device
from tinygrad.uop.ops import UOp, Ops, Variable, ConstLike, PatternMatcher, UPat, GroupOp, graph_rewrite, rewrite_group, pm_drop_after
from tinygrad.uop.ops import KernelInfo, AxisType
from tinygrad.mixin import Mixin
from tinygrad.codegen import create_linear, contiguous_mops_to_view
from tinygrad.engine.realize import run_linear, capturing, link_linear
from tinygrad.codegen.compile import compile_linear, get_targets
from tinygrad.device import Buffer

# **** export: storage becomes EXTERN(slot), bound Variables lose their value and ALLOCs get canonical slots. ctx.externs is what it's linked to

@dataclass
class ExportCtx:
  externs: dict[UOp, UOp] = field(default_factory=dict)
  allocs: dict[UOp, UOp] = field(default_factory=dict)
  calls: dict[tuple[UOp, int], UOp] = field(default_factory=dict)

def to_extern(ctx:ExportCtx, x:UOp) -> UOp|None:
  # realized storage and bound Variables are runtime state
  if not (x.is_bound_var or (x.op is Ops.BUFFER and x.addrspace is AddrSpace.GLOBAL)): return None
  return ctx.externs.setdefault(x, x.as_extern(len(ctx.externs)))

# ALLOCs get canonical scope-local id slots so structurally identical calls hash identically for the schedule cache
# (fresh slots are all positive from the global counter; negative slots are already canonical)
def canonicalize_alloc(ctx:ExportCtx, b:UOp) -> UOp|None:
  if b.arg.slot >= 0 and b not in ctx.allocs: ctx.allocs[b] = b.replace(arg=replace(b.arg, slot=-1-len(ctx.allocs)))
  return ctx.allocs.get(b)

def export_call(ctx:ExportCtx, c:UOp) -> UOp:
  if (e:=ctx.calls.get(key:=(c.body, len(c.src)))) is not None: return c.replace(src=(e.body, *c.src[1:], *e.src[len(c.src):]))
  # a call body is its own scope for ALLOC slots, the EXTERNs are shared
  c = c.replace(src=(graph_rewrite(c.body, pm_export, ExportCtx(ctx.externs, calls=ctx.calls), bottom_up=True, name="export call body"),)+c.src[1:])
  # what it reads from the enclosing scope, the EXTERNs, the free Variables and a kernel's device number, are its args. nested calls are done
  kernel = isinstance(c.body.arg, KernelInfo)
  return ctx.calls.setdefault(key, c.lift_args([u for u in c.body.toposort() if u.op is Ops.EXTERN or (u.is_variable and u.arg.slot == -1) or
                                                (kernel and u.op is Ops.RANGE and u.axis_type is AxisType.DEVICE)]))

pm_export: PatternMatcher = PatternMatcher([
  (UPat((Ops.BUFFER, Ops.PARAM), name="x"), to_extern),
  (UPat(Ops.ALLOC, name="b"), canonicalize_alloc),
  (UPat(Ops.CALL, name="c"), export_call),
  (UPat((Ops.DETACH, Ops.CONTIGUOUS_BACKWARD), name="x"), lambda x: x.src[0]),
])

# *** all in scope Tensors are here. this gets relevant UOps ***

all_tensors: dict[weakref.ref[Tensor], None] = {}
def _apply_map_to_tensors(applied_map:dict[UOp, UOp], name:str) -> None:
  with cpu_profile(TracingKey(name), "TINY"):
    # get tensors in scope
    in_scope: dict[UOp, bool] = dict.fromkeys(applied_map, True)
    def visitor(node: UOp) -> bool: return any(map(in_scope.get, node.src))
    scope_tensors: list[Tensor] = [t for tref in list(all_tensors) if (t:=tref()) is not None and t.uop.topovisit(visitor, in_scope)]

    # get all Tensors and apply the map. always walk: replace exactly the nodes the map names, values are final
    sink = UOp.sink(*[t.uop for t in scope_tensors])
    new_sink = sink.substitute(applied_map, name=f"substitute {name}", walk=True)

    # set the relevant uop to the realized UOps
    for t,ns in zip(scope_tensors, new_sink.src):
      t.uop = ns

def _tensor_holds(u:UOp) -> bool: return any((t:=tref()) is not None and t.uop is u for tref in list(all_tensors))

# **** Tensor helper functions ****

def _fromnp(x: 'numpy.ndarray') -> UOp:
  x = x.astype(x.dtype.newbyteorder("="), copy=False)
  ret = UOp.new_buffer("NPY", x.size, _from_np_dtype(x.dtype))
  # fake realize
  ret.buffer.allocate(x)
  return ret.reshape(x.shape)

class Tensor(Mixin):
  """
  A `Tensor` is a multi-dimensional matrix containing elements of a single data type.

  ```python exec="true" session="tensor"
  from tinygrad import Tensor, dtypes, nn, Context
  import numpy as np
  import math
  np.set_printoptions(precision=4)
  ```
  """
  __slots__ = "uop", "is_param", "grad"

  def __init__(self, data:ConstType|bytes|list|tuple|UOp|'numpy.ndarray'|pathlib.Path|None,
               device:str|tuple|list|None=None, dtype:DTypeLike|None=None):
    if device is None:
      if isinstance(data, pathlib.Path): device = f"DISK:{data.resolve()}"  # keep it on the disk if device is None
      elif isinstance(data, UOp): device = data.device
    _dtype:DType|None = to_dtype(dtype) if dtype is not None else None
    del dtype

    # tensors can have gradients if you have called .backward
    self.grad:Tensor|None = None

    self.is_param:bool = True

    # create a UOp from the different types of inputs
    if data is None:
      data = UOp.const(0.0, _dtype)
    elif isinstance(data, ConstType):
      data = UOp.const(data, _dtype)
    elif is_numpy_ndarray(data) and data.shape == ():
      data = UOp.const(data.item(), _dtype or _from_np_dtype(data.dtype))
    elif not isinstance(data, UOp):
      if _dtype in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {_dtype}")
      if isinstance(data, bytes):
        data = UOp._frompy(data, _dtype or dtypes.uint8)
      elif isinstance(data, (list, tuple)):
        data = UOp._frompy(data, _dtype or dtypes.from_py(data))
      elif is_numpy_ndarray(data):
        data = _fromnp(data.astype(npdtype) if _dtype is not None and (npdtype:=_to_np_dtype(_dtype)) is not None else data)
      elif isinstance(data, pathlib.Path):
        _dtype = _dtype or dtypes.uint8
        data = UOp.new_buffer(f"DISK:{data.resolve()}", data.stat().st_size // _dtype.itemsize, _dtype)

    # by this point, it has to be a UOp
    if not isinstance(data, UOp): raise RuntimeError(f"can't create Tensor from {data!r} with type {type(data)}")

    # data might be on a different device. NOTE: a const has no device, it doesn't need to look up the default device
    self.uop:UOp = data if data.device is None or data.device == (_device:=canonicalize_device(device)) else data.copy_to_device(_device)
    # cast on the target device, the source may not hold the dtype (numpy has no fp8/bfloat16) or be able to compute it (DISK)
    if _dtype is not None: self.uop = self.uop.cast(_dtype)

    # add to all_tensors after construction succeeds
    all_tensors[weakref.ref(self, all_tensors.pop)] = None

  def _apply_uop(self, new_uop:UOp) -> Tensor:
    if new_uop is self.uop: return self
    # directly create the Tensor
    ret = Tensor.__new__(Tensor)
    ret.uop, ret.grad, ret.is_param = new_uop, None, True
    # add to all_tensors after construction succeeds
    all_tensors[weakref.ref(ret, all_tensors.pop)] = None
    return ret

  # alu, _uop, _wrap_uop and const are used by the mixins
  def alu(self, op: Ops, *src: Tensor) -> Tensor: return self._apply_uop(self.uop.alu(op, *(t.uop for t in src)))
  @property
  def _uop(self) -> UOp: return self.uop
  @classmethod
  def _wrap_uop(cls, u:UOp) -> Tensor: return cls(u)
  @staticmethod
  def const(b:ConstLike, dtype:DType|None=None) -> Tensor: return Tensor(UOp.const(b, dtype))

  def is_param_(self, is_param:bool=True) -> Tensor:
    self.is_param = is_param
    return self

  def __repr__(self):
    ld = self.uop
    ld_repr = f"<UOp {ld.device} {ld.shape} {str(ld.dtype)[7:]}>"
    return f"<Tensor {ld_repr} on {self.device} with grad {(self.grad.uop if self.grad is not None else None)!r}>"

  # Python has a non moving GC, so this should be okay
  def __hash__(self): return id(self)

  def __bool__(self): raise TypeError("__bool__ on Tensor is not defined")

  def __len__(self):
    if not self.shape: raise TypeError("len() of a 0-d tensor")
    return self.shape[0]

  # ***** data handlers ****

  def as_param(self, slot:int):
    return Tensor(self.uop.param_like(slot))

  def call(self, *lst:Tensor, fxn:Tensor|UOp, grad_fxn:Callable|None=None) -> Tensor:
    return Tensor(fxn._uop.call_with_output(*[t.uop for t in (self,)+lst], grad_fxn=grad_fxn))

  def custom_kernel(self, *lst:Tensor, fxn:Callable, grad_fxn:Callable|None=None) -> list[Tensor]:
    """
    Call into a custom kernel written in UOps. Returns the Tensors after the Kernel has been applied.

    This API is alpha and may change.
    """
    return [Tensor(u) for u in UOp.custom_kernel(*[t.uop for t in (self,)+lst], fxn=fxn, grad_fxn=grad_fxn)]

  @rewrite_group(lambda *tensors,ret,**_: f"Export {len(tensors)} -> {len(ret[1])} externs")
  def export(self, *lst:Tensor) -> tuple[UOp, tuple[UOp, ...]]:
    """
    Gives these Tensor(s) storage and exports the stores into it as a function with no runtime state.
    Returns the function and, for each EXTERN slot, its storage or bound Variable.
    The Tensors now reference the storage, it holds their values once the compiled function is passed to `Tensor.run`.
    """
    sink = UOp.sink(*[t.uop for t in (self,)+lst])
    if VIZ: graph_rewrite(sink, PatternMatcher([]), name="View Tensor Graph")
    # weakness ends where storage begins
    if any(u.dtype in dtypes.weaks and u.device is not None for u in sink.src):
      raise RuntimeError("cannot realize a weak dtype; cast to a concrete dtype first")
    # The outputs and the ALLOCs beneath their wrappers get bound storage, so all aliases share storage and call dependencies.
    bases = {x.base for x in sink.src}
    for x in list(bases):
      while x.op in {Ops.STAGE, Ops.DETACH, Ops.CONTIGUOUS_BACKWARD}: x = x.src[0].base
      if (b:=x.storage_base).op is Ops.ALLOC: bases.add(b)

    # Rebuild in dependency order: replacement values already reference the other outputs' storage.
    tensor_map:dict[UOp, UOp] = {}
    for x in sink.toposort():
      u = x.replace(src=tuple(tensor_map.get(s, s) for s in x.src))
      if x.op is Ops.ALLOC and (x.arg.bind_on_realize or x in bases): u = UOp.new_buffer(x.device, x.max_numel(), x.dtype)
      elif x in bases and u.needs_storage():
        # unwrap the rebuilt output to the compute; a STAGE means a contiguous view was requested
        src, contiguous = u, False
        while src.op in {Ops.STAGE, Ops.DETACH, Ops.CONTIGUOUS_BACKWARD}:
          contiguous |= src.op is Ops.STAGE
          src = src.src[0]
        if src.is_virtual or src.on_disk() or 0 in src.shape or src.has_buffer_identity(after_ok=True): u = src
        elif src.op is Ops.AFTER and (src.src[1].op is Ops.STORE or (not contiguous and src.storage_base.has_buffer_identity())): u = src
        elif contiguous and (view := contiguous_mops_to_view(None, u, src)) is not None: u = view
        else:  # allocate fresh storage and store the compute into it
          buf = UOp.new_buffer(src.device, prod(src.max_shard_shape), src.dtype).reshape(src.max_shard_shape).shrink_to(src.shard_shape)
          if isinstance(src.device, tuple) and src.axis is not None: buf = buf.unshard(src.axis)
          u = buf.after(buf.store(src))
      if u is not x: tensor_map[x] = u

    sink = tensor_map.get(sink, sink)
    # Realized outputs become the storage their AFTER sequenced a store into. Compose with tensor_map before updating
    # Tensors so map values reference final storage.
    # the stores are the AFTERs into storage: an AFTER on a BUFFER (an assign) or a STORE into an ALLOC. an ALLOC after a CALL is a call output
    stores = UOp.sink(*(u for u in sink.toposort()
                        if u.op is Ops.AFTER and (u.src[0].unsharded_base.op is not Ops.ALLOC or u.src[1].op is Ops.STORE)))
    storage = graph_rewrite(stores, pm_drop_after, bottom_up=True, name="drop after")
    becomes_map = {u:s.shrink_to(u.shape) for u,s in zip(stores.src, storage.src)}
    assert not any(x in becomes_map for x in becomes_map.values())
    tensor_map = dict(zip(tensor_map, UOp.sink(*tensor_map.values()).substitute(becomes_map, walk=True).src))
    _apply_map_to_tensors(becomes_map | tensor_map, name="bufferize")
    fn = graph_rewrite(stores, pm_export, ctx=(ctx:=ExportCtx()), bottom_up=True, name="export")
    if len(names:=[v.expr for v in ctx.externs if v.is_bound_var]) != len(set(names)): raise RuntimeError(f"bind mismatch on a Variable in {names}")
    return fn, tuple(ctx.externs)

  def linear_with_externs(self, *lst:Tensor) -> tuple[UOp, tuple[UOp, ...]]:
    """Creates the LINEAR UOp needed to realize these Tensor(s), with its externs."""
    fn, externs = self.export(*lst)
    return create_linear(fn), externs

  def schedule_linear(self, *lst:Tensor) -> UOp:
    """Creates the schedule needed to realize these Tensor(s)."""
    return self.linear_with_externs(*lst)[0]

  @staticmethod
  def compile(fn:UOp) -> UOp:
    """Compile a function from `Tensor.export` to a LINEAR of compiled calls without binding its externs. It reads the targets in DEV."""

    # validate all targets are set
    get_targets(fn)

    with Context(ALLOW_DEVICE_USAGE=0): return compile_linear(fn, validate=VALIDATE_WITH_CPU, cache=True)

  @staticmethod
  def link(linear:UOp, externs:tuple[UOp, ...]) -> UOp:
    """Links a LINEAR from `Tensor.compile` to the externs from `Tensor.export`, it opens their devices."""
    return link_linear(linear, list(externs))

  @staticmethod
  def run(linear:UOp, externs:tuple[UOp, ...], do_update_stats=True) -> None:
    """Links a LINEAR from `Tensor.compile` to the externs from `Tensor.export` and runs it."""
    run_linear(Tensor.link(linear, externs), input_uops=externs, update_stats=do_update_stats)

  @disable_gc()
  def realize(self, *lst:Tensor, do_update_stats=True) -> Tensor:
    """Triggers the computation needed to create these Tensor(s)."""
    to_realize = [x for x in (self,)+lst if x.uop.base.needs_storage()]
    if len(to_realize):
      fn, externs = Tensor.export(*to_realize)
      # a capturing jit compiles and runs its captured exports later
      if capturing and CAPTURING: capturing[0].add_export(fn, externs)
      else: Tensor.run(Tensor.compile(fn), externs, do_update_stats=do_update_stats)
    return self

  def replace(self, x:Tensor) -> Tensor:
    """
    Replaces the data of this tensor with the data of another tensor. Only the shape of the tensors must match.
    """
    # used for replacing a Tensor with a new version of it (potentially with a different device and dtype)
    assert self.shape == x.shape, f"replace shape mismatch {self.shape} != {x.shape}"
    self.uop = x.uop
    return self

  def assign(self, x:Tensor|PyConst|list|tuple) -> Tensor:
    if self.dtype in dtypes.weaks: raise RuntimeError("cannot assign into a weak tensor; it has no storage")
    is_disk = self.uop.on_disk()
    if not isinstance(x, Tensor): x = Tensor(x, device="CPU" if is_disk else self.device, dtype=self.dtype)
    if self.uop is x.uop: return self  # a self assign is a NOOP
    # broadcast x (shape only, dtype must match)
    x = x._broadcast_to(self.shape)
    if x.dtype in dtypes.weaks: x = x.cast(least_upper_dtype(self.dtype, x.dtype))
    if x.dtype != self.dtype: raise RuntimeError(f"assign dtype mismatch {self.dtype} != {x.dtype}")
    if isinstance(self.device, tuple) and x.uop.device is not None and self.uop.axis != x.uop.axis:
      raise RuntimeError(f"multi axis mismatch {self.uop.axis} != {x.uop.axis}")

    # TODO: this is a hack for writing to DISK. remove with working assign
    if is_disk:
      b = cast(Buffer, self.uop.buffer).ensure_allocated() if self.uop.storage_base.op is Ops.BUFFER else self._buffer()
      b.copy_from(Buffer("PYTHON", b.nbytes, opaque=x._data()))
      return self
    if isinstance(self.device, str) or x.uop.on_disk(): x = Tensor(x.uop, device=self.device)
    assigned_to = self.uop.storage_base
    views = [self.uop]
    while views[-1].op in GroupOp.Movement|{Ops.BITCAST, Ops.DETACH}: views.append(views[-1].src[0])
    # assigning to a pending value that views no other live tensor is initialization, not a write: the whole tensor is
    # overwritten, so the pending value is dead. (a broadcast const like `const_like` is EXPAND(CONST) but views nothing)
    if not assigned_to.has_buffer_identity() and not any(_tensor_holds(u) for u in views[1:]):
      self.uop = (x.uop.src[0] if x.uop.op is Ops.STAGE else x.uop).clone()
      return self
    # TODO: this is a proxy for one to one mapping
    # an EXPAND with more elements than its source repeats storage cells, so a write through it has many sources for one cell
    if any(u.op is Ops.EXPAND and u.max_numel() > u.src[0].max_numel() for u in views):
      raise RuntimeError("cannot assign through an expanded view; assign to the tensor before expand")
    # STORE+AFTER: STORE is the write effect (void), AFTER wraps the view for correct shape/ranging
    ib = next((u for u in reversed(views) if u.has_buffer_identity() and (u is self.uop or _tensor_holds(u))), views[-1])
    if ib is not self.uop:
      # a partial write needs storage to land in: a pending value gets explicit storage (a clone)
      target = ib if ib.has_buffer_identity(after_ok=True) else ib.clone()
      store = self.uop.substitute({ib: target}, walk=True).store(x.uop)
      # view assign: the base reads "after the store into the view" (one AFTER level). replace the node under the
      # views (e.g. RESHAPE(BUFFER)) so @function's substitution catches it
      for t in [t for tref in list(all_tensors) if (t:=tref()) is not None and t.uop.storage_base is assigned_to]:
        t.uop = t.uop.substitute({ib: target.after(store)}, walk=True)
    else:
      # simple assign
      self.uop = self.uop.after(self.uop.store(x.uop))
    return self

  def _buffer(self) -> Buffer:
    if capturing and not getenv("UNSAFE_ALLOW_JIT_BUFFER"):
      from tinygrad.engine.jit import JitError
      raise JitError("cannot access tensor data during JIT capture, the value will be baked in")
    x = self.contiguous()
    if self.uop.device is None or isinstance(self.device, tuple): x = x.clone("CPU")
    return cast(Buffer, x.realize().uop.buffer).ensure_allocated()

  def _data(self) -> memoryview: return self._buffer().as_memoryview()

  def data(self) -> memoryview:
    """
    Returns the data of this tensor as a memoryview.

    ```python exec="true" source="above" session="tensor" result="python"
    t = Tensor([1, 2, 3, 4])
    print(np.frombuffer(t.data(), dtype=np.int32))
    ```
    """
    if self.dtype in dtypes.weaks: return self.cast(self.commit_dtype()).data()
    if 0 in self.shape: return memoryview(bytearray(0)).cast(self.dtype.fmt)  # type: ignore[arg-type,return-value]
    assert all_int(self.shape), f"no data if shape is symbolic, {self.shape=}"
    buf = self._buffer()
    fmt = self.dtype.fmt
    assert fmt is not None, f"no fmt dtype for {self.dtype}"
    assert fmt != "e" or sys.version_info >= (3, 12)
    return buf.as_memoryview().cast(fmt, self.shape)  # type: ignore[arg-type,return-value]

  def numpy(self) -> 'numpy.ndarray':
    """
    Returns the value of this tensor as a `numpy.ndarray`.

    ```python exec="true" source="above" session="tensor" result="python"
    t = Tensor([1, 2, 3, 4])
    print(repr(t.numpy()))
    ```
    """
    if self.dtype in dtypes.weaks: return self.cast(self.commit_dtype()).numpy()
    assert all_int(self.shape), f"no data if shape is symbolic, {self.shape=}"
    import numpy as np
    if self.dtype in { dtypes.bfloat16, *dtypes.fp8s }: return self.float().numpy()
    if 0 in self.shape: return np.empty(self.shape, dtype=_to_np_dtype(self.dtype))
    np_dtype = _to_np_dtype(self.dtype)
    assert np_dtype is not None, f"no np dtype for {self.dtype}"
    return np.frombuffer(self._data(), dtype=np_dtype).reshape(self.shape)

  def clone(self, device:str|tuple[str, ...]|None=None) -> Tensor:
    """
    Creates a clone of this tensor allocating a separate buffer for the data.
    If `device` is specified, the clone is placed on that device.
    """
    ret = Tensor(self.uop.clone(device=device))
    if self.grad is not None: ret.grad = self.grad.clone(device=device)
    return ret.is_param_(self.is_param)

  def to(self, device:str|tuple[str, ...]|None, force:bool=False) -> Tensor:
    """
    Moves the tensor to the given device. `force=True` inserts a transfer even for device-less values.
    """
    if self.uop.device is None and not force: return self
    if (device:=canonicalize_device(device)) == self.device: return self
    if isinstance(device, str) and is_disk_device(device):
      if isinstance(self.device, tuple): raise RuntimeError("gather to a single device before storing to DISK")
      if self.grad is not None: raise RuntimeError("tensor and gradient need separate DISK destinations; use explicit STOREs")
      dst = self.uop.empty_like(device=device)
      ret = Tensor(dst.after(dst.store(self.uop.cast(dst.dtype))))
    elif self.uop.on_creation_device(): ret = Tensor(self.uop.clone(device))
    else: ret = Tensor(self.uop.copy_to_device(device))
    if self.grad is not None: ret.grad = self.grad.to(device, force=force)
    return ret.is_param_(self.is_param)

  def to_(self, device:str|tuple[str, ...]|None) -> Tensor:
    """
    Moves the tensor to the given device in place.
    """
    real = self.to(device)
    if self.grad is not None and real.grad is not None: self.grad.replace(real.grad)
    return self.replace(real)

  def shard(self, devices:tuple[str, ...], axis:int|None=None) -> Tensor:
    """
    Shards the tensor across the given devices. Optionally specify which axis to shard on.

    ```python exec="true" source="above" session="tensor" result="python"
    t = Tensor.empty(2, 4)
    print(t.shard((t.device, t.device), axis=1).uop)
    ```
    """
    if self.uop.device is None: return self
    if not isinstance(self.device, str): raise RuntimeError("can't shard a multi-device tensor")
    if len(devices) == 1: return self.to(devices[0])
    devices = tuple(canonicalize_device_name(d) for d in devices)
    # a shard of a load from a creation device (disk/npy/python) wants the copy to persist, so it inserts a clone
    src = self.uop.clone(devices) if self.uop.on_creation_device() else self.uop
    uop = src.shard(devices, None if axis is None else self._resolve_dim(axis))
    return Tensor(uop).is_param_(self.is_param)

  def shard_(self, devices:tuple[str, ...], axis:int|None=None) -> Tensor:
    """
    Shards the tensor across the given devices in place.
    """
    return self.replace(self.shard(devices, axis))

  def shard_like(self, y:Tensor) -> Tensor:
    """
    Shards the tensor the same way as `y` (same devices and axis).
    """
    if y.device is None: return self
    if isinstance(y.device, str): return self.to(y.device)
    return self if isinstance(self.device, tuple) and (y.device, y.uop.axis) == (self.device, self.uop.axis) else self.shard(y.device, y.uop.axis)

  # ***** creation entrypoint *****

  @staticmethod
  def from_blob(ptr:int, shape:tuple[int, ...], **kwargs) -> Tensor:
    """
    Exposes the pointer as a Tensor without taking ownership of the original data.
    The pointer must remain valid for the entire lifetime of the created Tensor.

    You can pass in `dtype` and `device` keyword arguments to control the data type and device of the tensor.
    Additionally, all other keyword arguments are passed to the constructor of the tensor.
    """
    r = Tensor.empty(*shape, **kwargs)
    assert isinstance(r.device, str)
    cast(Buffer, r.realize().uop.buffer).allocate(external_ptr=ptr)
    return r

  @staticmethod
  def from_url(url:str, gunzip:bool=False, **kwargs) -> Tensor:
    """
    Creates a Tensor from a URL.

    This is the preferred way to access Internet resources.
    It currently returns a DISK Tensor, but in the future it may return an HTTP Tensor.
    This also will soon become lazy (when possible) and not print progress without DEBUG.

    The `gunzip` flag will gzip extract the resource and return an extracted Tensor.
    """
    return Tensor(fetch(url, gunzip=gunzip), **kwargs)

  _seed: int = int(time.time())
  _device_seeds: dict[str, Tensor] = {}
  _device_rng_counters: dict[str, Tensor] = {}
  @staticmethod
  def manual_seed(seed=0) -> None:
    """
    Sets the seed for random operations.

    ```python exec="true" source="above" session="tensor" result="python"
    Tensor.manual_seed(42)
    print(Tensor.rand(5).numpy())
    print(Tensor.rand(5).numpy())
    ```
    ```python exec="true" source="above" session="tensor" result="python"
    Tensor.manual_seed(42)  # reset to the same seed
    print(Tensor.rand(5).numpy())
    print(Tensor.rand(5).numpy())
    ```
    """
    Tensor._seed, Tensor._device_seeds, Tensor._device_rng_counters = seed, {}, {}

  @staticmethod
  def _next_counter(device:str, num:int) -> tuple[Tensor, Tensor]:
    if device not in Tensor._device_seeds:
      seed = [int.from_bytes(hashlib.sha256(len(Tensor._device_seeds).to_bytes(4, "big")).digest(), "big"), Tensor._seed]
      Tensor._device_seeds[device] = Tensor(seed, device=device, dtype=dtypes.uint32)
      Tensor._device_rng_counters[device] = Tensor([0], device=device, dtype=dtypes.uint64)
    counter = Tensor._device_rng_counters[device]
    counter.assign(counter + num)
    return Tensor._device_seeds[device], (counter - num).bitcast(dtypes.uint32)

  # ***** toposort and backward pass *****

  def backward(self, gradient:Tensor|None=None) -> Tensor:
    """
    Propagates the gradient of a tensor backwards through the computation graph.
    If the 'gradient' argument is not provided, the tensor must be a scalar, and the gradient is implicitly set to 1.0.
    ```python exec="true" source="above" session="tensor" result="python"
    t = Tensor([1.0, 2.0, 3.0, 4.0])
    t.sum().backward()
    print(t.grad.numpy())
    ```
    """
    all_uops = self.uop.toposort()
    # backward fills .grad for every in-scope float tensor on a device that can hold it (DISK cannot)
    tensors_need_grad: list[Tensor] = [t for tref in list(all_tensors) if (t:=tref()) is not None and \
                                       t.uop in all_uops and t.is_floating_point() and t.device is not None and not t.uop.on_disk()]
    for t,g in zip(tensors_need_grad, self.gradient(*tensors_need_grad, gradient=gradient)):
      assert g.shape == t.shape, f"grad shape must match tensor shape, {g.shape!r} != {t.shape!r}"
      if g.device is None: g = g.clone(device=t.device)
      if t.grad is None: t.grad = g
      else: t.grad.assign(t.grad + g.to(t.grad.device))
    return self

  # ***** movement ops *****

  def _mop(self, op:Ops, arg) -> Tensor: return self._apply_uop(self.uop._mop(op, arg))
  def _rop(self, op:Ops, axis:tuple[int, ...]) -> Tensor: return self._apply_uop(self.uop._rop(op, axis))

  def __setitem__(self, indices, v:Tensor|PyConst|list|tuple) -> None:
    if self.dtype in dtypes.weaks: raise RuntimeError("cannot setitem into a weak tensor; it has no storage")
    if isinstance(v, Tensor):
      if v.dtype in dtypes.weaks: v = v.cast(least_upper_dtype(self.dtype, v.dtype))
      if v.dtype != self.dtype: raise RuntimeError(f"setitem dtype mismatch: {self.dtype=} != {v.dtype=}")
    # raise if mutation would diverge from eager (allow only pure views of a realized buffer; exclude +=/-= RHS via v_uop/v_bw)
    v_uop, v_bw = (v.uop, v.uop.backward_slice) if isinstance(v, Tensor) else (None, {})
    if self.uop.op_in_backward_slice_with_self(Ops.BUFFER, Ops.ALLOC):
      shared = self.uop.base if self.uop.base.is_realized else None
      if any(self.uop in t.uop.backward_slice_with_self and t.uop.base is not shared for tref in list(all_tensors)
             if (t:=tref()) is not None and t is not self and t.uop is not v_uop and t.uop not in v_bw):
        raise RuntimeError("can't setitem on a tensor with other uses")
    idx = [indices] if (isinstance(indices, list) and all_int(indices)) or not isinstance(indices, (tuple, list)) else list(indices)
    is_disk = self.uop.on_disk()
    advanced = any(isinstance(i, (Tensor, list, tuple)) for i in idx)
    realized = is_disk or self.uop.base.op in {Ops.BUFFER, Ops.ALLOC} or self.uop.base.without_after.is_realized
    if not realized and (self.is_floating_point() or not advanced):
      if not isinstance(v, Tensor): v = Tensor(v, device=self.device, dtype=self.dtype)
      self.replace(self._getitem(indices, v))
    elif advanced: # advanced setitem
      if is_disk: raise RuntimeError("advanced setitem is not supported for DISK tensors")
      if not isinstance(v, Tensor): v = Tensor(v, device=self.device, dtype=self.dtype)
      self.assign(self._getitem(indices, v))
    else: # basic setitem
      self[indices].assign(v)

  def __delitem__(self, indices) -> None:
    raise TypeError("Tensor does not support deleting items")

  # ***** op wrappers *****

  # unlike Tensors, UOps are immutable, so these don't go in mixin
  def __iadd__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.add(x))
  def __isub__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.sub(x))
  def __imul__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.mul(x))
  def __itruediv__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.div(x))
  def __ifloordiv__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.__floordiv__(x))
  def __ipow__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.pow(x))
  def __iand__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.bitwise_and(x))
  def __ior__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.bitwise_or(x))
  def __ixor__(self, x:Tensor|ConstType) -> Tensor: return self.assign(self.bitwise_xor(x))
  def __ilshift__(self, x:Tensor|int) -> Tensor: return self.assign(self.lshift(x))
  def __irshift__(self, x:Tensor|int) -> Tensor: return self.assign(self.rshift(x))
  def __imatmul__(self, x:Tensor) -> Tensor: return self.assign(self.matmul(x))

  def __eq__(self, x) -> Tensor: return self.eq(x)                      # type: ignore[override]

  # ***** encoding/decoding ops *****

  def decode_hevc_frame(self, frame_pos:Variable, shape:tuple[int,...], state:Tensor, ref_frames:list[Tensor]|None=None) -> Tensor:
    """
    Creates a Tensor by decoding an HEVC frame chunk.

    You must provide the output shape of the decoded data (`shape`), the HEVC context (`vstate`), and, if required by the chunk,
    the reference frames (`ref_frames`).
    """
    ref_frames = [x.contiguous() for x in ref_frames or []]
    assert frame_pos.is_bound_var, "frame_pos must be a bound Variable"
    srcs = (out:=Tensor.empty(*shape, device=self.device, dtype=self.dtype), self.contiguous(), state.contiguous(), *ref_frames)
    fn = UOp.native("encdec", frame_pos.unbound().after(*[UOp.const(s) for s in shape]))
    return Tensor(out.uop.after(fn.call(*[s.uop for s in srcs], frame_pos)))

P = ParamSpec("P")
T = TypeVar("T")

def _profile_wrapper(fn: Callable[P, T]) -> Callable[P, T]:
  @functools.wraps(fn)
  def _wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
    if not PROFILE: return fn(*args, **kwargs)
    with cpu_profile(TracingKey(fn.__name__), "USER"):
      return fn(*args, **kwargs)
  return _wrapper

for name, fn in inspect.getmembers(Tensor, inspect.isfunction):
  if name in ["__init__", "__repr__", "__hash__"]: continue
  wrapped = _profile_wrapper(fn)
  setattr(Tensor, name, staticmethod(wrapped) if isinstance(inspect.getattr_static(Tensor, name), staticmethod) else wrapped)
