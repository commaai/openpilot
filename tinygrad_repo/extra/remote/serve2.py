#!/usr/bin/env python3
import sys, signal, socket, struct, mmap, ctypes, platform, dataclasses
from typing import Callable
from tinygrad.runtime.autogen import libc
from tinygrad.device import Buffer, BufferSpec, Compiled
from tinygrad.helpers import unwrap
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc
from tinygrad.dtype import dtypes
from tinygrad.engine.realize import run_linear, link_linear
from tinygrad.codegen.compile import lower_and_compile, lower_call
from tinygrad.codegen.hcq2 import HCQInfo, ccall

# *** the link: the argument of every program, sent to the user on connect and after each program

CONN, SIZE, CODE, DLSYM, WORDS = 0, 1, 2, 3, 8
CODE_SIZE, ONES = 1 << 24, (1 << 64) - 1

Compiled.link_bufs["serve_link"] = Buffer("CPU", WORDS * 8, options=BufferSpec(nolru=True), preallocate=True)
serve_link = UOp.extern((WORDS,), dtypes.uint64, None, "serve_link")

def blob(data:bytes) -> UOp: return UOp(Ops.BINARY, arg=data).index(0)
def when(link:UOp, cond:UOp, effect:Callable[..., UOp], *args) -> UOp:
  live = UOp.range(cond.cast(dtypes.int), next(UOp.unique_num), dtype=dtypes.int)
  return link.after(UOp(Ops.NOOP).after(effect(link.after(live), *args)).end(live))

# *** linux: libc sockets, an executable mapping, dlsym

LIBC_DLSYM, SYS_BIND = libc.dll.bind(ctypes.c_void_p)(libc.dll.dlsym), {"x86_64": 49, "aarch64": 200}[platform.machine()]

def c_listen(port:int) -> UOp:
  fd = ccall(libc.dll.socket, socket.AF_INET, socket.SOCK_STREAM, 0)
  for level, opt in ((socket.SOL_SOCKET, socket.SO_REUSEADDR), (socket.IPPROTO_TCP, socket.TCP_NODELAY)):
    fd = fd.after(ccall(libc.dll.setsockopt, fd, level, opt, blob(struct.pack("<i", 1)), 4))
  address = struct.pack("<H", socket.AF_INET) + struct.pack(">H12x", port)
  bound = ccall(libc.syscall, SYS_BIND, fd, blob(address), len(address))
  return (bound | ccall(libc.dll.listen, fd.after(bound), 1)).eq(0).where(fd, -1)
def c_accept(listener:UOp) -> UOp: return ccall(libc.dll.accept, listener, 0, 0).cast(dtypes.uint64)
def c_recv(conn:UOp, buf:UOp, size:UOp|int) -> UOp: return ccall(libc.dll.recv, conn.cast(dtypes.int), buf, size, socket.MSG_WAITALL)
def c_send(conn:UOp, buf:UOp, size:UOp|int) -> UOp: return ccall(libc.dll.send, conn.cast(dtypes.int), buf, size, socket.MSG_NOSIGNAL)
def c_close(conn:UOp) -> UOp: return ccall(libc.close, conn.cast(dtypes.int))
def c_code(size:int) -> UOp:
  return ccall(libc.mmap, 0, size, mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
def c_dlsym() -> UOp: return ccall(LIBC_DLSYM, 0, blob(b"dlsym\0"))

@dataclasses.dataclass(frozen=True)
class Node:
  listen: Callable[[int], UOp] = c_listen
  accept: Callable[[UOp], UOp] = c_accept
  recv: Callable[[UOp, UOp, UOp|int], UOp] = c_recv
  send: Callable[[UOp, UOp, UOp|int], UOp] = c_send
  close: Callable[[UOp], UOp] = c_close
  code: Callable[[int], UOp] = c_code
  dlsym: Callable[[], UOp] = c_dlsym

# *** a turn: a size, that many bytes of code, call it with the link

def next_user(link:UOp, node:Node, listener:UOp) -> UOp:
  closed = node.close(link[CONN].load())
  return link[CONN].store(node.accept(listener.after(closed)))

def call(link:UOp, code:UOp) -> UOp: return UOp.native(None, dtype=dtypes.void).call(code, link[0])
def run(link:UOp, node:Node, code:UOp) -> UOp:
  loaded = node.recv(link[CONN].load(), code, link[SIZE].load())
  return when(link, loaded.cast(dtypes.uint64).eq(link[SIZE]), call, code)

@uopfunc
def serve(link:UOp, node:Node, port:int) -> UOp:
  listener, code = node.listen(port), node.code(CODE_SIZE)
  link = link.after(link[CONN].store(ONES), link[CODE].store(code), link[DLSYM].store(node.dlsym()))
  turns = UOp.loop(next(UOp.unique_num), link)
  asked = node.recv(link.after(turns)[CONN].load(), link[SIZE], 8)
  link = link.after(asked)
  sized = asked.eq(8) & link[SIZE].ne(0) & (link[SIZE] <= CODE_SIZE)
  link = when(link, sized, run, node, code)
  link = when(link, sized.logical_not(), next_user, node, listener)
  told = node.send(link[CONN].load(), link[0], WORDS * 8)
  return link.backedge(turns, link.after(told)[CONN].ne(ONES)).sink()

if __name__ == "__main__":
  for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, signal.SIG_DFL)
  program = serve(serve_link, Node(), int(sys.argv[1]) if len(sys.argv) > 1 else 6667)
  launch = UOp.sink(program, arg=KernelInfo("run_serve", optimized=True)).call(hcq=HCQInfo(("CPU",)))
  run_linear(link_linear(lower_and_compile(UOp(Ops.LINEAR, src=(unwrap(lower_call(launch)),)))), update_stats=False, jit=True)
