import struct
from tinygrad.helpers import unwrap
from tinygrad.device import Device, Compiled, Buffer, host_of
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.system import RemoteCmd, REMOTE_REQ
from tinygrad.codegen import to_program
from tinygrad.codegen.hcq2 import ccall, patch, layout_args, get_call_kernel_args
from tinygrad.codegen.compile import lower_call
from tinygrad.engine.realize import get_runtime

def remote_submit(s:UOp, q:UOp) -> UOp:
  call, link_patches = (line:=unwrap(lower_call(s.body.src[0]))).without_after, line.src[1:] if line.op is Ops.AFTER else ()
  prg, pad = to_program(call.body, Device.renderer_for(q.device, True)), -struct.calcsize(REMOTE_REQ) % 8
  args = layout_args(get_call_kernel_args(call, prg, (q.device,)), hdr:=pad + struct.calcsize(REMOTE_REQ))
  size = max([o + w.dtype.itemsize for o, w in args], default=hdr)
  blob = (bytes(pad) + struct.pack(REMOTE_REQ, RemoteCmd.EXEC_PROG, 0, 0, 0, size - hdr, 0)).ljust(size, b"\0")
  req = UOp.alloc((size,), dtypes.uint8, device=host_of(q.device), name="exec_prog").after(*link_patches)
  req = patch(req, [(pad + struct.calcsize('<BII'), UOp(Ops.GETADDR, src=(prg,), arg=q.device)), *args], blob)
  sock = UOp.extern((1,), dtypes.int32, q.device, "remote_sock")
  return ccall(libc.write, sock.index(0).load(), req.index(pad), UOp.const(size - pad, dtypes.uint64)).sink()

Compiled.pm_encode += PatternMatcher([(UPat.sink(arg=KernelInfo("cpu_compute_submit")).call(UPat(name="q"), name="s"), remote_submit)])
Compiled.link_bufs["remote_sock"] = lambda b: Buffer(host_of(), 4, initial_value=struct.pack("i", getattr(Device[b.device], "remote").sock.fileno()))
Compiled.pm_link += PatternMatcher([(UPat(Ops.GETADDR, src=(UPat(Ops.PROGRAM, name="prg"),), name="g"),
                                     lambda g, prg: UOp.const(get_runtime(g.arg, prg).fxn, dtypes.uint64))])
