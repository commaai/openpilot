from __future__ import annotations
from typing import cast
import functools, struct, operator, re
from tinygrad.device import Allocator, Buffer, BufferSpec, BufferStorage, Compiled, Device
from tinygrad.dtype import AddrSpace as DTypeAddrSpace, dtypes, DType
from tinygrad.helpers import round_up, ceildiv, unwrap, to_tuple
from tinygrad.runtime.autogen import bnxt
from tinygrad.runtime.support.rdma.bnxtdev import BNXTDev, BNXTQP, db_value, send_wqe, recv_wqe, WQE_SIZE, RING_ENTRIES, CQ_ENTRIES, MTU
from tinygrad.codegen.hcq2 import to_name
from tinygrad.runtime.support.memory import AddrSpace, MemoryManager
from tinygrad.runtime.support.system import PCIIfaceBase, System, filter_visible_devices
from tinygrad.uop.ops import KernelInfo, UOp

RDMA_CHUNK = 1 << 30 # a wqe length is 32 bits

BNXT_IDS = (0x14e4, ((0xffff, (0x1760,)),), 0x02) # vendor, (mask, device ids), base class

class BNXTIface(PCIIfaceBase):
  def __init__(self, dev:RDMADevice, index:int):
    super().__init__(dev, index, *BNXT_IDS[:2], vram_bar=2, va_start=MemoryManager.va_allocator.base, va_size=MemoryManager.va_allocator.size,
                     dev_impl_t=BNXTDev, base_class=BNXT_IDS[2])
  def device_fini(self): self.dev_impl.fini()

  @functools.cached_property
  def doorbell(self) -> Buffer:
    off = self.dev_impl.db_off & ~0xfff
    return self.buffer(self.pci_dev.map_bar(2, off=off, size=0x1000), [self.pci_dev.bar_info(2)[0] + off], snooped=False)

class BNXTAllocator(Allocator):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage: # sysmem: the counters, the batch slots, the timeline
    return self.dev.iface.storage(*self.dev.iface.pci_dev.alloc_sysmem(round_up(size, 0x1000)))
  def _copyin(self, dest:BufferStorage, src:memoryview): unwrap(dest.host)[:len(src)] = src
  def _map(self, buf:Buffer) -> BufferStorage: # a memory region over the buffer's pages, keyed at the gpu virtual address
    iface = getattr(Device[buf.device], "iface", None)
    if not isinstance(iface, PCIIfaceBase) or iface.host != self.dev.iface.host: raise RuntimeError("RDMA requires memory on its node")
    mapping = buf.meta.mapping # the nic reaches vram over pcie: the bar, even where gpus reach each other over xgmi
    paddrs = mapping.paddrs if mapping.aspace is AddrSpace.SYS else PCIIfaceBase.p2p_paddrs(iface, mapping.paddrs)[0]
    align = buf._buf | functools.reduce(operator.or_, (p | s for p, s in paddrs)) # every address a multiple of the page: fewer pbl entries
    log_page = max(l for l in (12, 13, 16, 18, 20, 21, 22, 30) if not align & ((1 << l) - 1)) # the page sizes the nic has
    key = self.dev.iface.dev_impl.register_mem([p + off for p, size in paddrs for off in range(0, size, 1 << log_page)],
                                              mapping.size, log_page, va=buf._buf)
    return BufferStorage(key, key)
  def _offset(self, buf, size:int, offset:int): return buf
  def _unmap(self, storage:BufferStorage): self.dev.iface.dev_impl.unregister_mem(storage.meta)

@functools.cache
def rdma_nic_for(dev, anchor) -> RDMADevice|None:
  def node(s:str) -> str: return ":".join(s.split(":")[:3]) if s.startswith("remote:") else ""
  def bus(s:str) -> int: return int(re.findall(r":([0-9a-f]{2}):[0-9a-f]{2}\.[0-7]", s)[-1], 16)
  gpu = dev.iface.pci_dev.pcibus
  try: nics = [(i, n) for i, (_, n) in enumerate(filter_visible_devices(System.list_devices(*BNXT_IDS), "RDMA")) if node(n) == node(gpu)]
  except RuntimeError: return None # no pcie on this machine

  # the closest nic to the anchor on dev's node
  return cast(RDMADevice, Device[f"RDMA:{min(nics, key=lambda x: abs(bus(x[1]) - bus(anchor.iface.pci_dev.pcibus)))[0]}"]) if nics else None

class RDMADevice(Compiled):
  ifaces = [BNXTIface]

  def __init__(self, device:str):
    self.iface = self._select_iface(device)
    super().__init__(device, BNXTAllocator(self), None)

# *****************
# UOps implementation

@functools.cache
def rdma_qp(pair:tuple[str, str]) -> dict[str, BNXTQP]:
  # one qp per gpu pair
  nics = [unwrap(rdma_nic_for(Device[d], Device[min(pair)])) for d in pair]
  qps = {nic.device: BNXTQP(nic.iface.dev_impl) for nic in nics}
  for nic, q in zip(nics, qps.values()):
    bufs = {name: nic.iface.buffer(getattr(q, name).ring, getattr(q, name).paddrs) for name in ("sq", "rq", "scq", "rcq")}
    bufs |= {name: Buffer(nic.device, 8, initial_value=bytes(8)) for name in ("sq_seq", "rq_seq", "psn")} | {"db": nic.iface.doorbell}
    Compiled.link_bufs |= {to_name(nic.device, *pair, n): b for n, b in bufs.items()}
  for a, b in (nics, nics[::-1]): qps[a.device].connect(qps[b.device].qpn, b.iface.dev_impl.local_gid, b.iface.dev_impl.mac)
  return qps

def rdma_mem(nic:str, pair:tuple[str, str], name:str, size:int, dtype:DType=dtypes.uint8) -> UOp:
  return UOp.extern((size,), dtype, nic, to_name(*pair, name))
def rdma_ring(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp:
  return rdma_mem(nic, pair, "rq" if is_recv else "sq", RING_ENTRIES * (WQE_SIZE if is_recv else WQE_SIZE + 8))
def rdma_cq(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp: return rdma_mem(nic, pair, "rcq" if is_recv else "scq", CQ_ENTRIES * 32)
def rdma_seq(nic:str, pair:tuple[str, str], is_recv:bool) -> UOp: return rdma_mem(nic, pair, "rq_seq" if is_recv else "sq_seq", 1, dtypes.uint64)
def rdma_psn(nic:str, pair:tuple[str, str]) -> UOp: return rdma_mem(nic, pair, "psn", 1, dtypes.uint64) # the next psn of the sends
def rdma_db(nic:str, pair:tuple[str, str]) -> UOp: return rdma_mem(nic, pair, "db", 0x1000)

@functools.cache
def rdma_kernel(gpu:str, is_recv:bool, qpn:int, cq_id:int) -> UOp:
  ring = UOp.param(1, dtypes.uint64, RING_ENTRIES * (WQE_SIZE + 8) // 8, gpu, volatile=True)
  cq, db = UOp.param(2, dtypes.uint16, CQ_ENTRIES * 16, gpu, volatile=True), UOp.param(5, dtypes.uint64, 1, gpu, volatile=True)
  seq, psn = UOp.param(3, dtypes.uint64, 1, gpu), UOp.param(4, dtypes.uint64, 1, gpu)
  va, key, size = (UOp.param(i, dtypes.uint64, addrspace=DTypeAddrSpace.ALU) for i in (6, 7, 8))

  r = UOp.range(ceildiv(size, RDMA_CHUNK), 0, dtype=dtypes.uint64)
  n, p, off = seq.after(r).index(0).load(), psn.after(r).index(0).load(), r * RDMA_CHUNK
  slot, nb = n % RING_ENTRIES, (size - off).minimum(RDMA_CHUNK)
  packets = ceildiv(nb, MTU)

  # a send also fills in its msn entry: the slot, the psn after it, its first psn
  wqe = (struct.unpack_from("<Q", (recv_wqe if is_recv else send_wqe)(0, 0, 0))[0], 0 if is_recv else nb, 0, 0, va + off, nb << 32 | key)
  msn = ring.index(RING_ENTRIES * WQE_SIZE // 8 + slot).store(slot << 48 | (p + packets & 0xffffff) << 24 | p & 0xffffff)
  posted = UOp.group(*[ring.index(slot * (WQE_SIZE // 8) + k).store(w) for k, w in enumerate(wqe)], None if is_recv else msn).barrier(arg="system")

  rung = db.after(posted).index(0).store(db_value(qpn, bnxt.DBC_DBC_TYPE_RQ if is_recv else bnxt.DBC_DBC_TYPE_SQ, (n + 1) % RING_ENTRIES,
                                                  (n + 1) // RING_ENTRIES & 1))
  cqe = cq.after(rung, loop:=UOp.loop(1)).index((n % CQ_ENTRIES) * 16 + 12).load()
  done = cqe.backedge(loop, cqe.ne((n // CQ_ENTRIES & 1 ^ 1 | (2 if is_recv else 0)).cast(dtypes.uint16))).barrier(arg="system")
  acked = db.after(done).index(0).store(db_value(cq_id, bnxt.DBC_DBC_TYPE_CQ, (n + 1) % CQ_ENTRIES, (n + 1) // CQ_ENTRIES & 1))
  bumped = UOp.group(seq.after(acked).index(0).store(n + 1), None if is_recv else psn.after(acked).index(0).store(p + packets))
  return bumped.end(r).sink(arg=KernelInfo("rdma_recv" if is_recv else "rdma_send", opts_to_apply=()))

def rdma_copy(buf:UOp, nic:RDMADevice, pair:tuple[str, str], is_recv:bool) -> UOp:
  qp, db_off = rdma_qp(pair)[nic.device], nic.iface.dev_impl.db_off & 0xfff
  seq, gpu = rdma_seq(nic.device, pair, is_recv), to_tuple(buf.device)[0]
  return rdma_kernel(gpu, is_recv, qp.qpn, qp.rcq_id if is_recv else qp.scq_id).call(buf, rdma_ring(nic.device, pair, is_recv).bitcast(dtypes.uint64),
    rdma_cq(nic.device, pair, is_recv).bitcast(dtypes.uint16), seq, rdma_psn(nic.device, pair),
    rdma_db(nic.device, pair)[db_off:db_off + 8].bitcast(dtypes.uint64), buf.getaddr(gpu), buf.storage_base.getaddr(nic.device),
    UOp.const(buf.nbytes(), dtypes.uint64))
