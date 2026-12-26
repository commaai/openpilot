from __future__ import annotations
import ctypes, dataclasses, functools, hashlib
from types import SimpleNamespace
from typing import Literal
from tinygrad.uop.ops import UOp, Ops, KernelInfo, uopfunc
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import to_mv, data64, lo32, hi32, DEBUG, pad_bytes, getbits, round_up, getenv, to_name, fetch_fw, mv_address
from tinygrad.runtime.autogen import libc, pci
from tinygrad.runtime.autogen.am import am, fw
from tinygrad.runtime.support import memory
from tinygrad.runtime.support.amd import import_module
from tinygrad.engine.realize import run_linear, link_linear
from tinygrad.codegen.compile import compile_linear
from tinygrad.codegen.hcq2 import get_time_ms, ccall, patch

AM_DEBUG, VERSION = getenv("AM_DEBUG", 0), 0xA000000D

# **** state

# the words of am_state: every access of a program is after it, python and the programs share them
ERR, RET, TMR, PARTIAL, FAULT, RESET, CFG_FD, CFG_BASE = range(8)

def am_state(adev) -> UOp: return UOp.extern((8,), dtypes.uint64, adev.host, to_name(adev.device, "am_state"))
def am_mem(adev, name:str) -> UOp: return UOp.extern((getattr(adev, name).nbytes,), dtypes.uint8, adev.host, to_name(adev.device, f"am_{name}"))
def am_ok(st:UOp) -> UOp: return st.index(ERR).load().eq(0)
def am_set(st:UOp, word:int, val:UOp|int) -> UOp: return st.after(st.index(word).store(UOp.const(val, dtypes.uint64)))

def am_run(adev, fn, *args) -> int: # run a uopfunc of the gpu on the cpu it is on: raise its first error, or give its RET
  call = UOp.sink(fn(am_state(adev), adev, *args), arg=KernelInfo(f"am_{fn.__name__}", optimized=True)).call()
  run_linear(link_linear(compile_linear(UOp(Ops.LINEAR, src=(call,)), beam=0, cache=True)), update_stats=False)
  if (code:=adev.state[ERR]) == 0: return adev.state[RET]
  adev.state[ERR] = 0
  raise list(adev.errors.values())[code - 1]

# **** access

@uopfunc
def am_poke(st:UOp, mem:UOp, i:UOp, val:UOp) -> UOp: # a volatile write, skipped once the program failed
  mem = mem.replace(arg=dataclasses.replace(mem.arg, volatile=True))
  return UOp.cond(am_ok(st), lambda mem: mem.index(i).store(val), mem).sink()

@uopfunc
def am_peek(st:UOp, mem:UOp, i:UOp, out:UOp) -> UOp: # a volatile read, zero once the program failed
  mem, out = mem.replace(arg=dataclasses.replace(mem.arg, volatile=True)), out.after(out.index(0).store(0))
  return UOp.cond(am_ok(st), lambda mem: out.index(0).store(mem.index(i).load()), mem).sink()

def am_load(st:UOp, mem:UOp, off:UOp|int) -> tuple[UOp, UOp]: # a word at a byte offset
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  st = st.after(am_peek(st, mem.bitcast(dtypes.uint32), UOp.const(off, dtypes.int64) // 4, word.index(0)))
  return st, word.after(st).index(0).load()

def am_store(st:UOp, mem:UOp, off:UOp|int, val:UOp|int) -> UOp:
  return st.after(am_poke(st, mem.bitcast(dtypes.uint32), UOp.const(off, dtypes.int64) // 4, UOp.const(val, dtypes.uint32)))

def am_memcpy(st:UOp, mem:UOp, off:UOp|int, data:bytes, rows=()) -> UOp: # rows: words of data the program fills in
  n = len(data:=data.ljust(round_up(len(data), 4), b'\0'))
  src = patch(UOp.alloc((n,), dtypes.uint8, device=mem.device, name="am_data"), rows, data).index(0)
  dst = UOp.const(off, dtypes.int64)
  return UOp.cond(am_ok(st), lambda st: ccall(libc.memcpy, mem.after(st).index(dst), src, UOp.const(n, dtypes.uint64)), st)

def am_sleep(st:UOp, s:float) -> UOp: return UOp.cond(am_ok(st), lambda st: ccall(libc.usleep, UOp.const(int(s * 1e6), dtypes.uint32).after(st)), st)

def RCFG(st:UOp, off:int, size:int, fn=libc.pread, val:UOp|int=0) -> tuple[UOp, UOp]: # a word of the pci config space, pwrite writes val
  word = UOp.placeholder((1,), dtypes.uint32, addrspace=AddrSpace.REG)
  st = st.after(word.after(st).index(0).store(UOp.const(val, dtypes.uint32)))
  fd, base = st.index(CFG_FD).load().cast(dtypes.int32), st.index(CFG_BASE).load().cast(dtypes.int64)
  st = UOp.cond(am_ok(st), lambda st: ccall(fn, fd, word.after(st).index(0), UOp.const(size, dtypes.uint64), base + off), st)
  return st, word.after(st).index(0).load()

def WCFG(st:UOp, off:int, val:UOp|int, size:int) -> UOp: return RCFG(RCFG(st, off, size, libc.pwrite, val)[0], off, size)[0] # read back to flush

def RREG32(st:UOp, adev, reg:str, inst=0) -> tuple[UOp, UOp]:
  if (addr:=adev.regs[reg].addr[inst]) < len(adev.mmio): return am_load(st, am_mem(adev, "mmio"), addr * 4)
  return RREG32(WREG32(st, adev, "regBIF_BX_PF0_RSMU_INDEX", addr * 4), adev, "regBIF_BX_PF0_RSMU_DATA")

def WREG32(st:UOp, adev, reg:str, val:UOp|int=0, inst=0, **fields) -> UOp:
  val, addr = val | adev.regs[reg].encode(**fields), adev.regs[reg].addr[inst]
  if addr < len(adev.mmio): return am_store(st, am_mem(adev, "mmio"), addr * 4, val)
  return WREG32(WREG32(st, adev, "regBIF_BX_PF0_RSMU_INDEX", addr * 4), adev, "regBIF_BX_PF0_RSMU_DATA", val)

def WREG32_FIELD(st:UOp, adev, reg:str, inst=0, **fields) -> UOp:
  st, val = RREG32(st, adev, reg, inst)
  return WREG32(st, adev, reg, val & (~adev.regs[reg].fields_mask(*fields) & 0xffffffff), inst, **fields)

def WREG32_PAIR(st:UOp, adev, reg:str, lo:str, hi:str, val:int, inst=0) -> UOp:
  return WREG32(WREG32(st, adev, reg + lo, lo32(val), inst), adev, reg + hi, hi32(val), inst)

def WREG32_PCIE_EXT(st:UOp, adev, addr:int, val:int, aid:int=0) -> UOp:
  addr = addr * 4 + ((((aid & 0b11) << 32) | (1 << 34)) if aid > 0 else 0)
  st = WREG32(st, adev, "regBIF_BX0_PCIE_INDEX2", lo32(addr))
  if hi32(addr) > 0: st = WREG32(st, adev, "regBIF_BX0_PCIE_INDEX2_HI", hi32(addr) & 0xff)
  st = WREG32(st, adev, "regBIF_BX0_PCIE_DATA2", val)
  return WREG32(st, adev, "regBIF_BX0_PCIE_INDEX2_HI", 0) if hi32(addr) > 0 else st

def am_fail(st:UOp, adev, cond:UOp, error:Exception) -> UOp: # the first failure of a program is what python raises
  adev.errors.setdefault(repr(error), error)
  return UOp.cond(cond & am_ok(st), lambda st: st.index(ERR).store(list(adev.errors).index(repr(error)) + 1), st)

def wait_cond(st:UOp, adev, cb, mask:int|None=None, value:UOp|int|bool=True, timeout_ms:int=10000, msg:str|None="") -> UOp: # None: may time out
  start, miss = get_time_ms(st), UOp.placeholder((1,), dtypes.bool, addrspace=AddrSpace.REG)
  loop = UOp.loop(next(UOp.unique_num), st, start)
  polled, val = cb(st.after(loop))
  polled = miss.after(polled).index(0).store((val if mask is None else val & mask) != value)
  alive = am_ok(st.after(polled)) & (get_time_ms(polled) - start < timeout_ms)
  st = st.after(polled.backedge(loop, miss.after(polled).index(0).load() & alive))
  return st if msg is None else am_fail(st, adev, miss.after(st).index(0).load(), TimeoutError(f"{msg}. Timed out after {timeout_ms} ms"))

def wait_reg(st:UOp, adev, reg:str, mask:int, value:int, inst=0, timeout_ms:int=10000, msg:str|None="") -> UOp:
  return wait_cond(st, adev, lambda st: RREG32(st, adev, reg, inst), mask, value, timeout_ms, msg)

# python's access, for the sw side

def rreg(adev, reg:str, inst=0) -> int:
  if (addr:=adev.regs[reg].addr[inst]) < len(adev.mmio): return adev.mmio[addr]
  wreg(adev, "regBIF_BX_PF0_RSMU_INDEX", addr * 4)
  return rreg(adev, "regBIF_BX_PF0_RSMU_DATA")

def wreg(adev, reg:str, val:int=0, inst=0, **fields):
  val, addr = val | adev.regs[reg].encode(**fields), adev.regs[reg].addr[inst]
  if addr < len(adev.mmio): adev.mmio[addr] = val
  else:
    wreg(adev, "regBIF_BX_PF0_RSMU_INDEX", addr * 4)
    wreg(adev, "regBIF_BX_PF0_RSMU_DATA", val)

def rreg_fields(adev, reg:str) -> dict[str, int]: return adev.regs[reg].decode(rreg(adev, reg))
def wreg_field(adev, reg:str, **fields): wreg(adev, reg, rreg(adev, reg) & ~adev.regs[reg].fields_mask(*fields), **fields)

def am_fw(adev, name:str, *headers, versioned_header:str|None=None) -> tuple: # a firmware blob and its headers
  blob = memoryview(bytearray(fetch_fw("amdgpu", name, fw.hashes[name])))
  if AM_DEBUG >= 1: print(f"am {adev.devfmt}: loading firmware {name}: {hashlib.sha256(blob).hexdigest()}")
  if versioned_header:
    chdr = am.struct_common_firmware_header.from_address(mv_address(blob))
    headers += (getattr(am, versioned_header + f"_v{chdr.header_version_major}_{chdr.header_version_minor}"),)
  return tuple([blob] + [hdr.from_address(mv_address(blob)) for hdr in headers])

def fw_ver(ver:tuple[int, ...]) -> str: return '_'.join(map(str, ver))
def fw_desc(blob:memoryview, offset:int, size:int, *types:int) -> tuple[list[int], memoryview]: return (list(types), blob[offset:offset+size])

# **** soc

@uopfunc
def soc_init_hw(st:UOp, adev) -> UOp:
  if adev.nbio_ver[:2] == (7,9):
    # fence doorbells for harvested xccs (0xff & ~xcc_mask in the kernel); a fully-unharvested chip keeps the previous 0x0
    live_xccs = sum(1 << i for i in adev.regs_offset[am.GC_HWIP] if i not in adev.harvested[am.GC_HWIP] and i < 8)
    fence = adev.regs["regXCC_DOORBELL_FENCE"]
    st = WREG32(st, adev, "regXCC_DOORBELL_FENCE", 0xff & ~live_xccs)
    for aid in adev.aids[1:]: st = WREG32_PCIE_EXT(st, adev, fence.addr[0], fence.encode(shub_slv_mode=1), aid=aid)
    st = WREG32(st, adev, "regBIFC_GFX_INT_MONITOR_MASK", 0x7ff)
    st = WREG32(st, adev, "regBIFC_DOORBELL_ACCESS_EN_PF", 0xfffff)
  else: st = WREG32_FIELD(st, adev, "regRCC_DEV0_EPF2_STRAP2", strap_no_soft_reset_dev0_f2=0x0)
  return WREG32(st, adev, "regRCC_DEV0_EPF0_RCC_DOORBELL_APER_EN", 0x1).sink()

@uopfunc
def soc_set_clockgating_state(st:UOp, adev) -> UOp:
  if adev.ip_ver[am.HDP_HWIP] >= (5,2,1): st = WREG32_FIELD(st, adev, "regHDP_MEM_POWER_CTRL", atomic_mem_power_ctrl_en=1, atomic_mem_power_ds_en=1)
  return st.sink()

@uopfunc
def soc_doorbell_enable(st:UOp, adev, port:int, awid=0, awaddr_31_28_value=0, offset=0, size=0, aid=0) -> UOp:
  reg = adev.regs[f"{'regGDC_S2A0_S2A' if adev.gc_ver >= (12,0,0) else 'regS2A'}_DOORBELL_ENTRY_{port}_CTRL"]
  val = reg.encode(**{f"s2a_doorbell_port{port}_enable":1, f"s2a_doorbell_port{port}_awid":awid, f"s2a_doorbell_port{port}_range_size":size,
    f"s2a_doorbell_port{port}_awaddr_31_28_value":awaddr_31_28_value, f"s2a_doorbell_port{port}_range_offset":offset})
  if adev.nbio_ver[:2] == (7,9): return WREG32_PCIE_EXT(st, adev, reg.addr[0], val, aid=aid).sink()
  return WREG32(st, adev, reg.name, val).sink()

# **** gmc

def gmc_init_sw(adev):
  # a hive has multiple XGMI regions; single-node parts (like MI350P) may still program LFB_SIZE with region 0 only
  has_xgmi = "regGCMC_VM_XGMI_LFB_CNTL" in adev.regs
  lfb = rreg_fields(adev, "regGCMC_VM_XGMI_LFB_CNTL") if has_xgmi else {}
  adev.xgmi_seg_sz = rreg_fields(adev, "regGCMC_VM_XGMI_LFB_SIZE")['pf_lfb_size'] << 24 if has_xgmi else 0
  adev.is_hive, adev.paddr_base = adev.xgmi_seg_sz > 0 and lfb.get('pf_max_region', 0) > 0, lfb.get('pf_lfb_region', 0) * adev.xgmi_seg_sz

  # Apertures: the framebuffer in the memory controller, and the vm
  adev.fb_base = (rreg(adev, "regMMMC_VM_FB_LOCATION_BASE") & 0xFFFFFF) << 24
  adev.fb_end = (rreg(adev, "regMMMC_VM_FB_LOCATION_TOP") & 0xFFFFFF) << 24
  adev.mc_base = adev.fb_base + adev.paddr_base
  adev.vm_base, adev.vm_end = adev.mm.va_base, min(adev.mm.va_base + (1 << adev.mm.va_bits) - 1, 0x7fffffffffff)
  adev.address_space_mask = (1 << (48 if adev.gc_ver[:2] in {(9,4), (9,5)} else 44)) - 1 # mi3xx has 48-bit, others have 44-bit address space

  # Pages for the system aperture default and the protection fault default
  adev.memscratch_xgmi = adev.paddr_base + adev.mm.palloc(0x1000, zero=False, boot=True)
  adev.dummy_page_xgmi = adev.paddr_base + adev.mm.palloc(0x1000, zero=False, boot=True)
  adev.mm_insts = adev.aids if adev.nbio_ver[:2] == (7,9) else list(range(len(adev.regs_offset[am.MMHUB_HWIP]))) # dead mmhubs hang us

def gmc_pf_status_reg(adev, ip:str) -> str: return f"reg{ip}VM_L2_PROTECTION_FAULT_STATUS{'_LO32' if adev.gc_ver >= (12,0,0) else ''}"

@functools.cache
def gmc_pte_flags(gc_ver, mtype_uc, pte_lv, is_table, frag, uncached, system, snooped, valid) -> int:
  flags = (am.AMDGPU_PTE_SYSTEM * system) | (am.AMDGPU_PTE_SNOOPED * snooped) | (am.AMDGPU_PTE_VALID * valid) | am.AMDGPU_PTE_FRAG(frag)
  if not is_table: flags |= (am.AMDGPU_PTE_WRITEABLE | am.AMDGPU_PTE_READABLE | am.AMDGPU_PTE_EXECUTABLE)
  if gc_ver >= (12,0,0):
    flags |= am.AMDGPU_PTE_MTYPE_GFX12(0, mtype_uc if uncached else 0)
    flags |= (am.AMDGPU_PDE_PTE_GFX12 if not is_table and pte_lv != am.AMDGPU_VM_PTB else (am.AMDGPU_PTE_IS_PTE if not is_table else 0))
  elif gc_ver >= (10,0,0):
    flags |= am.AMDGPU_PTE_MTYPE_NV10(0, mtype_uc if uncached else 0)
    flags |= (am.AMDGPU_PDE_PTE if not is_table and pte_lv != am.AMDGPU_VM_PTB else 0)
  else:
    flags |= am.AMDGPU_PTE_MTYPE_VG10(0, mtype_uc if uncached else 0)
    if is_table and pte_lv == am.AMDGPU_VM_PDB1: flags |= am.AMDGPU_PDE_BFS(0x9)
    if is_table and pte_lv == am.AMDGPU_VM_PDB0: flags |= am.AMDGPU_PTE_TF
    if not is_table and pte_lv not in {am.AMDGPU_VM_PTB, am.AMDGPU_VM_PDB0}: flags |= am.AMDGPU_PDE_PTE
  return flags

def gmc_is_pte_huge_page(adev, pte_lv:int, pte:int) -> bool:
  if adev.gc_ver < (10,0,0): return bool(pte & am.AMDGPU_PDE_PTE) if pte_lv != am.AMDGPU_VM_PDB0 else not (pte & am.AMDGPU_PTE_TF)
  return bool(pte & (am.AMDGPU_PDE_PTE_GFX12 if adev.gc_ver >= (12,0,0) else am.AMDGPU_PDE_PTE))

def gmc_pt(adev, paddr:int, lv:int) -> SimpleNamespace: # a page table, as the memory manager walks it
  entries = adev.vram.view(paddr, 0x1000, fmt='Q')
  def set_entry(i:int, paddr:int, table=False, uncached=False, aspace=memory.AddrSpace.PHYS, snooped=False, frag=0, valid=True):
    if aspace is memory.AddrSpace.PHYS: paddr = adev.paddr_base + paddr
    assert paddr & adev.address_space_mask == paddr, f"Invalid physical address {paddr:#x}"
    flags = gmc_pte_flags(adev.gc_ver, adev.soc.MTYPE_UC, lv, table, frag, uncached, aspace is memory.AddrSpace.SYS, snooped, valid)
    entries[i] = flags | (paddr & 0x0000FFFFFFFFF000)
  return SimpleNamespace(paddr=paddr, lv=lv, set_entry=set_entry, entry=entries.__getitem__,
    valid=lambda i: (entries[i] & am.AMDGPU_PTE_VALID) != 0, address=lambda i: (entries[i] & 0x0000FFFFFFFFF000) - adev.paddr_base,
    is_page=lambda i: lv == am.AMDGPU_VM_PTB or gmc_is_pte_huge_page(adev, lv, entries[i]), supports_huge_page=lambda _: lv >= am.AMDGPU_VM_PDB2)

@uopfunc
def gmc_init_hw(st:UOp, adev, ip:Literal["MM", "GC"]="MM") -> UOp:
  gfx9, root = adev.gc_ver < (10,0,0), adev.mm.root_page_table
  kinds = ['pde0', 'dummy_page', 'range', 'valid', 'read', 'write', 'execute']
  faults = {f'{x}_protection_fault_enable_{y}':1 for x in kinds for y in ['interrupt', 'default']}
  for inst in (adev.mm_insts if ip == "MM" else range(adev.xccs)):
    # Init system apertures, agp is disabled
    st = WREG32(st, adev, f"reg{ip}MC_VM_AGP_BASE", 0, inst=inst)
    st = WREG32(st, adev, f"reg{ip}MC_VM_AGP_BOT", 0xffffffffffff >> 24, inst=inst)
    st = WREG32(st, adev, f"reg{ip}MC_VM_AGP_TOP", 0, inst=inst)
    st = WREG32(st, adev, f"reg{ip}MC_VM_SYSTEM_APERTURE_LOW_ADDR", adev.fb_base >> 18, inst=inst)
    st = WREG32(st, adev, f"reg{ip}MC_VM_SYSTEM_APERTURE_HIGH_ADDR", adev.fb_end >> 18, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}MC_VM_SYSTEM_APERTURE_DEFAULT_ADDR", "_LSB", "_MSB", adev.memscratch_xgmi >> 12, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_L2_PROTECTION_FAULT_DEFAULT_ADDR", "_LO32", "_HI32", adev.dummy_page_xgmi >> 12, inst=inst)
    st = WREG32_FIELD(st, adev, f"reg{ip}VM_L2_PROTECTION_FAULT_CNTL2", active_page_migration_pte_read_retry=1, inst=inst)

    # Init TLB and cache
    st = WREG32_FIELD(st, adev, f"reg{ip}MC_VM_MX_L1_TLB_CNTL", enable_l1_tlb=1, system_access_mode=3, enable_advanced_driver_model=1,
      system_aperture_unmapped_access=0, mtype=adev.soc.MTYPE_UC, inst=inst)
    st = WREG32_FIELD(st, adev, f"reg{ip}VM_L2_CNTL", enable_l2_cache=1, enable_default_page_out_to_system_memory=1,
      l2_pde0_cache_tag_generation_mode=0, pde_fault_classification=0, context1_identity_access_mode=1, identity_mode_fragment_size=0,
      enable_l2_fragment_processing=int(gfx9), inst=inst)
    st = WREG32_FIELD(st, adev, f"reg{ip}VM_L2_CNTL2", invalidate_all_l1_tlbs=1, invalidate_l2_cache=1, inst=inst)
    st = WREG32(st, adev, f"reg{ip}VM_L2_CNTL3", l2_cache_4k_associativity=1, l2_cache_bigk_associativity=1,
      bank_select=12 if gfx9 else 9, l2_cache_bigk_fragment_size=9 if gfx9 else 6, inst=inst)
    st = WREG32(st, adev, f"reg{ip}VM_L2_CNTL4", l2_cache_4k_partition_count=1, inst=inst)
    if not gfx9: st = WREG32(st, adev, f"reg{ip}VM_L2_CNTL5", walker_priority_client_id=0x1ff, inst=inst)

    # Context 0 is the page table of the memory manager
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_CONTEXT0_PAGE_TABLE_START_ADDR", "_LO32", "_HI32", adev.vm_base >> 12, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_CONTEXT0_PAGE_TABLE_END_ADDR", "_LO32", "_HI32", adev.vm_end >> 12, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_CONTEXT0_PAGE_TABLE_BASE_ADDR", "_LO32", "_HI32", adev.paddr_base + root.paddr | 1, inst=inst)
    st = WREG32(st, adev, f"reg{ip}VM_CONTEXT0_CNTL", 0x1800000, **faults, enable_context=1,
      page_table_depth=(2 if gfx9 else 3) - root.lv, page_table_block_size=9 if gfx9 else 0, inst=inst)

    # Disable identity aperture
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_L2_CONTEXT1_IDENTITY_APERTURE_LOW_ADDR", "_LO32", "_HI32", 0xfffffffff, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_L2_CONTEXT1_IDENTITY_APERTURE_HIGH_ADDR", "_LO32", "_HI32", 0x0, inst=inst)
    st = WREG32_PAIR(st, adev, f"reg{ip}VM_L2_CONTEXT_IDENTITY_PHYSICAL_OFFSET", "_LO32", "_HI32", 0x0, inst=inst)
    for eng in range(18): st = WREG32_PAIR(st, adev, f"reg{ip}VM_INVALIDATE_ENG{eng}_ADDR_RANGE", "_LO32", "_HI32", 0x1fffffffff, inst=inst)
  return st.sink()

@uopfunc
def gmc_flush_hdp(st:UOp, adev) -> UOp:
  st, reg = RREG32(st, adev, "regBIF_BX0_REMAP_HDP_MEM_FLUSH_CNTL")
  return am_store(st, am_mem(adev, "mmio"), reg, 0).sink()

@uopfunc
def gmc_flush_tlb(st:UOp, adev, vmid:int=0) -> UOp:
  st = st.after(gmc_flush_hdp(st, adev))
  for ip in ("GC", "MM"):
    req = adev.regs[f"reg{ip}VM_INVALIDATE_ENG17_REQ"].encode(per_vmid_invalidate_req=1 << vmid, invalidate_l2_ptes=1, invalidate_l2_pde0=1,
      invalidate_l2_pde1=1, invalidate_l2_pde2=1, invalidate_l1_ptes=1)
    for inst in (adev.mm_insts if ip == "MM" else range(adev.xccs)):
      # The mm hub shares the engine: hold its semaphore
      if ip == "MM": st = wait_reg(st, adev, "regMMVM_INVALIDATE_ENG17_SEM", 0x1, 1, inst, msg="mm flush_tlb timeout")
      st = WREG32(st, adev, f"reg{ip}VM_INVALIDATE_ENG17_REQ", req, inst=inst)
      st = wait_reg(st, adev, f"reg{ip}VM_INVALIDATE_ENG17_ACK", 1 << vmid, 1 << vmid, inst, msg="flush_tlb timeout")
      if ip == "MM": st = WREG32(st, adev, "regMMVM_INVALIDATE_ENG17_SEM", 0x0, inst=inst)

      # Invalidate the reserved cache, read back to ensure the invalidation is complete
      if ip == "MM" and adev.gc_ver >= (11,0,0):
        st = WREG32_FIELD(st, adev, "regMMVM_L2_BANK_SELECT_RESERVED_CID2", reserved_cache_private_invalidation=1, inst=inst)
        st, _ = RREG32(st, adev, "regMMVM_L2_BANK_SELECT_RESERVED_CID2", inst=inst)
  return st.sink()

# **** smu

def smu_init_sw(adev):
  adev.smu_mod = import_module("smu", adev.mp1_ver)
  adev.smu_table_paddr = adev.mm.palloc(0x4000, zero=False, boot=True)

  # The smu firmware: psp loads it before the tmr since gfx11, a pptable before
  adev.smu_psp_desc = None
  if adev.mp1_ver == (13,0,12): return
  blob, hdr = am_fw(adev, f"smu_{fw_ver(adev.mp1_ver)}.bin", versioned_header="struct_smc_firmware_header")
  if adev.gc_ver >= (11,0,0):
    adev.smu_psp_desc = fw_desc(blob, hdr.v1_0.header.ucode_array_offset_bytes, hdr.v1_0.header.ucode_size_bytes, am.GFX_FW_TYPE_SMU)
    return
  for p2s in (am.struct_smc_soft_pptable_entry * hdr.pptable_count).from_buffer(blob[hdr.pptable_entry_offset:]):
    if p2s.id != (__P2S_TABLE_ID_X:=0x50325358): continue
    adev.fw_descs.append(fw_desc(blob, p2s.ppt_offset_bytes, p2s.ppt_size_bytes, am.GFX_FW_TYPE_P2S_TABLE))

def smu_aca_read_banks(adev, ue=True) -> list[list[int]]: # 16 registers of each bank, a register is two dwords
  if not hasattr(adev.smu_mod, 'PPSMC_MSG_QueryValidMcaCount'): return []
  count_msg = adev.smu_mod.PPSMC_MSG_QueryValidMcaCount if ue else adev.smu_mod.PPSMC_MSG_QueryValidMcaCeCount
  dump_msg = adev.smu_mod.PPSMC_MSG_McaBankDumpDW if ue else adev.smu_mod.PPSMC_MSG_McaBankCeDumpDW
  banks = []
  for bank in range(am_run(adev, smu_query, count_msg)):
    dwords = [am_run(adev, smu_query, dump_msg, (bank << 16) | off) for off in range(0, 16 * 8, 4)]
    banks.append([lo | (hi << 32) for lo, hi in zip(dwords[0::2], dwords[1::2])])
  return banks

@uopfunc
def smu_send_msg(st:UOp, adev, msg:int, param:UOp|int=0, timeout=10000, debug=False, suppress=False) -> UOp:
  resp, arg, msg_reg = ("mmMP1_SMN_C2PMSG_54", "mmMP1_SMN_C2PMSG_53", "mmMP1_SMN_C2PMSG_75") if debug else \
                       ("mmMP1_SMN_C2PMSG_90", "mmMP1_SMN_C2PMSG_82", "mmMP1_SMN_C2PMSG_66")
  st = WREG32(st, adev, resp, 0)
  st = WREG32(st, adev, arg, param)
  st = WREG32(st, adev, msg_reg, msg)
  return wait_reg(st, adev, resp, 0xffffffff, 1, timeout_ms=timeout, msg=None if suppress else f"SMU msg {msg:#x} timeout").sink()

@uopfunc
def smu_query(st:UOp, adev, msg:int, param:int=0) -> UOp: # RET is the answer of the smu
  st, val = RREG32(st.after(smu_send_msg(st, adev, msg, param)), adev, "mmMP1_SMN_C2PMSG_82")
  return am_set(st, RET, val).sink()

@uopfunc
def smu_init_hw(st:UOp, adev) -> UOp:
  st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_SetDriverDramAddrHigh, hi32(adev.mc_base + adev.smu_table_paddr)))
  st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_SetDriverDramAddrLow, lo32(adev.mc_base + adev.smu_table_paddr)))
  return st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_EnableAllSmuFeatures, 0)).sink()

@uopfunc
def smu_mode1_reset(st:UOp, adev) -> UOp:
  if DEBUG >= 2: print(f"am {adev.devfmt}: mode1 reset")
  if adev.mp0_ver >= (14,0,0) or adev.mp0_ver in {(13,0,0), (13,0,7), (13,0,10)}:
    return st.after(smu_send_msg(st, adev, __DEBUGSMC_MSG_Mode1Reset:=2, 0, debug=True)).sink()
  if adev.mp0_ver in {(13,0,6), (13,0,12), (13,0,15)}: return st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_GfxDriverReset, 1)).sink()
  return st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_Mode1Reset, 0)).sink()

@uopfunc
def smu_set_soft_freq(st:UOp, adev, clk:int, lo:UOp|int, hi:UOp|int) -> UOp:
  st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_SetSoftMinByFreq, (clk << 16) | lo, timeout=20, suppress=True))
  if adev.gc_ver >= (10,0,0): st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_SetSoftMaxByFreq, (clk << 16) | hi))
  return st.sink()

@uopfunc
def smu_set_dpm_level(st:UOp, adev, clk:int, idx:UOp) -> UOp: # pin a clock to the frequency of a dpm level
  st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_GetDpmFreqByIndex, (clk << 16) | idx))
  st, freq = RREG32(st, adev, "mmMP1_SMN_C2PMSG_82")
  return st.after(smu_set_soft_freq(st, adev, clk, freq & 0x7fffffff, freq & 0x7fffffff)).sink()

@uopfunc
def smu_set_clocks(st:UOp, adev, level:int|None) -> UOp: # None: any frequency, a negative level counts from the top
  clks = [adev.smu_mod.PPCLK_UCLK, adev.smu_mod.PPCLK_FCLK, adev.smu_mod.PPCLK_SOCCLK]
  if adev.mp0_ver not in {(13,0,6), (13,0,12), (13,0,15)}: clks.append(adev.smu_mod.PPCLK_GFXCLK)
  for clk in clks:
    if level is None:
      st = st.after(smu_set_soft_freq(st, adev, clk, 0, 0xffff))
      continue
    st = st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_GetDpmFreqByIndex, (clk << 16) | 0xff))
    st, levels = RREG32(st, adev, "mmMP1_SMN_C2PMSG_82")
    idx = (levels & 0x7fffffff) + level if level < 0 else UOp.const(level, dtypes.uint32)
    st = UOp.cond((levels & 0x7fffffff).ne(0), lambda st: smu_set_dpm_level(st, adev, clk, idx), st)
  return st.sink()

@uopfunc
def smu_set_power_limit(st:UOp, adev, watts:float) -> UOp:
  if DEBUG >= 2: print(f"am {adev.devfmt}: GPU power limit set to {max(int(round(watts)), 1)}W")
  return st.after(smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_SetPptLimit, max(int(round(watts)), 1))).sink()

# **** gfx

def gfx_init_sw(adev):
  adev.xccs = sum(1 for i in adev.regs_offset[am.GC_HWIP] if i not in adev.harvested[am.GC_HWIP])
  adev.mqd_paddr = [adev.mm.palloc(0x1000 * adev.xccs, zero=False, boot=True) for _ in range(2)]

  # PFP, ME, MEC firmware
  adev.ucode_start = {}
  for name in (['PFP', 'ME'] if adev.gc_ver >= (12,0,0) else []) + ['MEC']:
    blob, hdr = am_fw(adev, f"gc_{fw_ver(adev.gc_ver)}_{name.lower()}.bin", versioned_header="struct_gfx_firmware_header")
    ucode_off = hdr.header.ucode_array_offset_bytes
    if hdr.header.header_version_major == 1:
      # Code, then the jump table
      adev.fw_descs.append(fw_desc(blob, ucode_off, hdr.header.ucode_size_bytes - hdr.jt_size * 4, getattr(am, f'GFX_FW_TYPE_CP_{name}')))
      adev.fw_descs.append(fw_desc(blob, ucode_off + hdr.jt_offset * 4, hdr.jt_size * 4, getattr(am, f'GFX_FW_TYPE_CP_{name}_ME1')))
    else:
      # Code, then the stack
      adev.fw_descs.append(fw_desc(blob, ucode_off, hdr.ucode_size_bytes, getattr(am, f'GFX_FW_TYPE_RS64_{name}')))
      adev.fw_descs.append(fw_desc(blob, hdr.data_offset_bytes, hdr.data_size_bytes, getattr(am, f'GFX_FW_TYPE_RS64_{name}_P0_STACK')))
      adev.ucode_start[name] = hdr.ucode_start_addr_lo | (hdr.ucode_start_addr_hi << 32)

  # IMU firmware
  if adev.gc_ver >= (11,0,0):
    blob, hdr = am_fw(adev, f"gc_{fw_ver(adev.gc_ver)}_imu.bin", am.struct_imu_firmware_header_v1_0)
    imu_i_off, imu_i_sz, imu_d_sz = hdr.header.ucode_array_offset_bytes, hdr.imu_iram_ucode_size_bytes, hdr.imu_dram_ucode_size_bytes
    adev.fw_descs += [fw_desc(blob, imu_i_off, imu_i_sz, am.GFX_FW_TYPE_IMU_I), fw_desc(blob, imu_i_off+imu_i_sz, imu_d_sz, am.GFX_FW_TYPE_IMU_D)]

  # RLC firmware
  blob, hdr0, hdr1, hdr2, hdr3 = am_fw(adev, f"gc_{fw_ver(adev.gc_ver)}_rlc.bin", am.struct_rlc_firmware_header_v2_0,
    am.struct_rlc_firmware_header_v2_1, am.struct_rlc_firmware_header_v2_2, am.struct_rlc_firmware_header_v2_3)
  if hdr0.header.header_version_minor == 1:
    for mem, fmem in [('LIST_SRM_CNTL', 'list_cntl'), ('LIST_GPM_MEM', 'list_gpm'), ('LIST_SRM_MEM', 'list_srm')]:
      off, sz = getattr(hdr1, f'save_restore_{fmem}_offset_bytes'), getattr(hdr1, f'save_restore_{fmem}_size_bytes')
      adev.fw_descs.append(fw_desc(blob, off, sz, getattr(am, f'GFX_FW_TYPE_RLC_RESTORE_{mem}')))
  if hdr0.header.header_version_minor >= 2:
    for mem, fmem in [('IRAM', 'iram'), ('DRAM_BOOT', 'dram')]:
      off, sz = getattr(hdr2, f'rlc_{fmem}_ucode_offset_bytes'), getattr(hdr2, f'rlc_{fmem}_ucode_size_bytes')
      adev.fw_descs.append(fw_desc(blob, off, sz, getattr(am, f'GFX_FW_TYPE_RLC_{mem}')))
  if hdr0.header.header_version_minor == 3:
    for mem in ['P', 'V']:
      off, sz = getattr(hdr3, f'rlc{mem.lower()}_ucode_offset_bytes'), getattr(hdr3, f'rlc{mem.lower()}_ucode_size_bytes')
      adev.fw_descs.append(fw_desc(blob, off, sz, getattr(am, f'GFX_FW_TYPE_RLC_{mem}')))
  adev.fw_descs.append(fw_desc(blob, hdr0.header.ucode_array_offset_bytes, hdr0.header.ucode_size_bytes, am.GFX_FW_TYPE_RLC_G))

@uopfunc
def gfx_init_hw(st:UOp, adev) -> UOp:
  # Wait for RLC autoload to complete, then init the gc hub
  def autoload(st:UOp) -> tuple[UOp, UOp]:
    st, cp_stat = RREG32(st, adev, "regCP_STAT")
    if "regRLC_RLCS_BOOTLOAD_STATUS" not in adev.regs: return st, cp_stat.eq(0)
    st, bootload = RREG32(st, adev, "regRLC_RLCS_BOOTLOAD_STATUS")
    return st, cp_stat.eq(0) | (bootload & adev.regs["regRLC_RLCS_BOOTLOAD_STATUS"].fields_mask('bootload_complete')).eq(0)
  st = wait_cond(st, adev, autoload, msg="RLC autoload timeout")
  st = st.after(gmc_init_hw(st, adev, "GC"))

  # A partial boot resets the mec, a full boot sets up the gc and starts it
  partial = st.index(PARTIAL).load().ne(0)
  st = UOp.cond(partial, lambda st: gfx_reset_mec(st, adev), st)
  return UOp.cond(partial.logical_not(), lambda st: gfx_init_gc(st, adev), st).sink()

@uopfunc
def gfx_init_gc(st:UOp, adev) -> UOp:
  st = st.after(gfx_config_mec(st, adev))

  # NOTE: Golden reg for gfx11. No values for this reg provided. The kernel just ors 0x20000000 to this reg.
  for xcc in range(adev.xccs):
    st, tcp_cntl = RREG32(st, adev, "regTCP_CNTL")
    st = WREG32(st, adev, "regTCP_CNTL", tcp_cntl | 0x20000000, inst=xcc)

  # Start the rlc
  for xcc in range(adev.xccs): st = WREG32(st, adev, "regRLC_CNTL", 0x1, inst=xcc)
  for xcc in range(adev.xccs): st = WREG32_FIELD(st, adev, "regRLC_SRM_CNTL", srm_enable=1, auto_incr_addr=1, inst=xcc)
  for xcc in range(adev.xccs): st = WREG32(st, adev, "regRLC_SPM_MC_CNTL", 0xf, inst=xcc)
  if adev.nbio_ver[:2] != (7,9):
    st = st.after(soc_doorbell_enable(st, adev, port=0, awid=0x3, awaddr_31_28_value=0x3))
    st = st.after(soc_doorbell_enable(st, adev, port=3, awid=0x6, awaddr_31_28_value=0x3))

  for xcc in range(adev.xccs):
    if adev.gc_ver in {(9,4,3), (9,5,0)}:
      st = WREG32(st, adev, "regGB_ADDR_CONFIG", 0x2a114042, inst=xcc) # Golden value for mi300/mi350
      st = WREG32_FIELD(st, adev, "regTCP_UTCL1_CNTL2", spare=1, inst=xcc)
    st = WREG32_FIELD(st, adev, "regGRBM_CNTL", read_timeout=0xff, inst=xcc)

    # Apertures of every vmid: LDS 0x10000000'00000000 (4GB), Scratch 0x20000000'00000000 (4GB)
    shmem = ({'initial_inst_prefetch':3} if adev.gc_ver[0] >= 10 else {'retry_disable':1}) | ({'f8_mode':1} if adev.gc_ver[:2] == (9,4) else {})
    for vmid in range(16):
      st = WREG32(st, adev, "regGRBM_GFX_CNTL", vmid=vmid, inst=xcc)
      st = WREG32(st, adev, "regSH_MEM_CONFIG", **shmem, address_mode=adev.soc.SH_MEM_ADDRESS_MODE_64,
        alignment_mode=adev.soc.SH_MEM_ALIGNMENT_MODE_UNALIGNED, inst=xcc)
      st = WREG32(st, adev, "regSH_MEM_BASES", shared_base=0x1, private_base=0x2, inst=xcc)
    st = WREG32(st, adev, "regGRBM_GFX_CNTL", inst=xcc)

    # Doorbells of the mec
    st = WREG32(st, adev, "regCP_MEC_DOORBELL_RANGE_LOWER", 0x100 * xcc, inst=xcc)
    st = WREG32(st, adev, "regCP_MEC_DOORBELL_RANGE_UPPER", 0x100 * xcc + 0xf8, inst=xcc)

  # Start the mec, then set 1 partition on bare metal
  st = st.after(gfx_enable_mec(st, adev))
  return (st.after(psp_spatial_partition(st, adev, 1)) if adev.xccs > 1 else st).sink()

@uopfunc
def gfx_reset_mec(st:UOp, adev) -> UOp:
  st = st.after(gfx_dequeue_hqds(st, adev))

  # Soft reset the cp, gfx12+ uses mec_pipe0_reset
  if adev.gc_ver < (12,0,0):
    st = st.after(gfx_rlc_safe_mode(st, adev, enter=True))
    for xcc in range(adev.xccs): st = WREG32(st, adev, "regGRBM_SOFT_RESET", soft_reset_cp=1, soft_reset_cpc=1, inst=xcc)
    st = am_sleep(st, 0.05)
    for xcc in range(adev.xccs): st = WREG32(st, adev, "regGRBM_SOFT_RESET", 0x0, inst=xcc)
    st = st.after(gfx_rlc_safe_mode(st, adev, enter=False))
  st = st.after(gfx_config_mec(st, adev))
  return st.after(gfx_enable_mec(st, adev)).sink()

@uopfunc
def gfx_setup_ring(st:UOp, adev, ring_addr:int, ring_size:int, rptr_addr:int, wptr_addr:int, eop_addr:int, eop_size:int, idx:int) -> UOp:
  pipe, queue, doorbell, regs = idx // 4, idx % 4, am.AMDGPU_NAVI10_DOORBELL_MEC_RING0, adev.regs
  for xcc in range(adev.xccs):
    st = WREG32(st, adev, "regGRBM_GFX_CNTL", meid=1, pipeid=pipe, queueid=queue, inst=xcc)

    # The mqd of the queue, in vram and in the hqd registers
    mqd_mc = adev.mc_base + adev.mqd_paddr[queue] + 0x1000 * xcc
    mqd = getattr(am, f"struct_v{adev.gc_ver[0]}{'_compute' if adev.gc_ver[0] >= 10 else ''}_mqd")(header=0xC0310800,
      cp_mqd_base_addr_lo=lo32(mqd_mc), cp_mqd_base_addr_hi=hi32(mqd_mc), cp_hqd_pipe_priority=0x2, cp_hqd_queue_priority=0xf,
      cp_hqd_quantum=0x111, cp_hqd_persistent_state=regs["regCP_HQD_PERSISTENT_STATE"].encode(preload_size=0x55, preload_req=1),
      cp_hqd_pq_base_lo=lo32(ring_addr>>8), cp_hqd_pq_base_hi=hi32(ring_addr>>8),
      cp_hqd_pq_rptr_report_addr_lo=lo32(rptr_addr), cp_hqd_pq_rptr_report_addr_hi=hi32(rptr_addr),
      cp_hqd_pq_wptr_poll_addr_lo=lo32(wptr_addr), cp_hqd_pq_wptr_poll_addr_hi=hi32(wptr_addr),
      cp_hqd_pq_doorbell_control=regs["regCP_HQD_PQ_DOORBELL_CONTROL"].encode(doorbell_offset=doorbell*2, doorbell_en=1),
      cp_hqd_pq_control=regs["regCP_HQD_PQ_CONTROL"].encode(rptr_block_size=5, unord_dispatch=0, queue_size=(ring_size//4).bit_length()-2),
      cp_hqd_ib_control=regs["regCP_HQD_IB_CONTROL"].encode(min_ib_avail_size=0x3), cp_hqd_hq_status0=0x20004000,
      cp_mqd_control=regs["regCP_MQD_CONTROL"].encode(priv_state=1), cp_hqd_vmid=0,
      cp_hqd_eop_base_addr_lo=lo32(eop_addr>>8), cp_hqd_eop_base_addr_hi=hi32(eop_addr>>8),
      cp_hqd_eop_control=regs["regCP_HQD_EOP_CONTROL"].encode(eop_size=(eop_size//4).bit_length()-2),
      **({'compute_tg_chunk_size':1, 'compute_current_logic_xcc_id':xcc, 'cp_mqd_stride_size':0x1000} if adev.xccs > 1 else {}))
    for se in range(8 if adev.gc_ver[0] >= 10 else 4): setattr(mqd, f'compute_static_thread_mgmt_se{se}', 0xffffffff)
    st = am_memcpy(st, am_mem(adev, "vram"), adev.mqd_paddr[queue] + 0x1000 * xcc, bytes(mqd))
    mqd_words = to_mv(ctypes.addressof(mqd), ctypes.sizeof(mqd)).cast('I')
    for i, reg in enumerate(range(regs["regCP_MQD_BASE_ADDR"].addr[xcc], regs["regCP_HQD_PQ_WPTR_HI"].addr[xcc] + 1)):
      st = am_store(st, am_mem(adev, "mmio"), reg * 4, mqd_words[0x80 + i])

    # Activate it
    st = WREG32(st, adev, "regCP_HQD_ACTIVE", 0x1, inst=xcc)
    st = st.after(gmc_flush_hdp(st, adev))
    st = WREG32(st, adev, "regGRBM_GFX_CNTL", inst=xcc)
  return am_set(st, RET, doorbell).sink()

@uopfunc
def gfx_set_clockgating_state(st:UOp, adev) -> UOp:
  if "regMM_ATC_L2_MISC_CG" in adev.regs: st = WREG32(st, adev, "regMM_ATC_L2_MISC_CG", enable=1, mem_ls_enable=1)
  st = st.after(gfx_rlc_safe_mode(st, adev, enter=True))
  for xcc in range(adev.xccs):
    st = WREG32_FIELD(st, adev, "regRLC_CGCG_CGLS_CTRL", cgcg_gfx_idle_threshold=0x36, cgcg_en=1, cgls_rep_compansat_delay=0xf, cgls_en=1, inst=xcc)
    st = WREG32_FIELD(st, adev, "regCP_RB_WPTR_POLL_CNTL", poll_frequency=0x100, idle_poll_count=0x90, inst=xcc)
    st = WREG32_FIELD(st, adev, "regCP_INT_CNTL", cntx_busy_int_enable=1, cntx_empty_int_enable=1, cmp_busy_int_enable=1, inst=xcc)
    if adev.gc_ver >= (10,0,0):
      st = WREG32_FIELD(st, adev, "regSDMA0_RLC_CGCG_CTRL", cgcg_int_enable=1, inst=xcc)
      st = WREG32_FIELD(st, adev, "regSDMA1_RLC_CGCG_CTRL", cgcg_int_enable=1, inst=xcc)
    feats_gfx9 = {'gfxip_mgls_override':0, 'gfxip_rep_fgcg_override':0} if adev.gc_ver[0] == 9 else {}
    feats_gfx11 = {'perfmon_clock_state':1, 'gfxip_repeater_fgcg_override':0} if adev.gc_ver[0] >= 11 else {}
    st = WREG32_FIELD(st, adev, "regRLC_CGTT_MGCG_OVERRIDE", **feats_gfx9, **feats_gfx11, gfxip_fgcg_override=0, grbm_cgtt_sclk_override=0,
      rlc_cgtt_sclk_override=0, gfxip_mgcg_override=0, gfxip_cgls_override=0, gfxip_cgcg_override=0, inst=xcc)
  return st.after(gfx_rlc_safe_mode(st, adev, enter=False)).sink()

@uopfunc
def gfx_rlc_safe_mode(st:UOp, adev, enter:bool) -> UOp:
  for xcc in range(adev.xccs):
    st = WREG32(st, adev, "regRLC_SAFE_MODE", message=int(enter), cmd=1, inst=xcc)
    if enter: st = wait_reg(st, adev, "regRLC_SAFE_MODE", 0x1, 0, xcc, msg="RLC safe mode timeout")
  return st.sink()

@uopfunc
def gfx_enable_mec(st:UOp, adev) -> UOp:
  for xcc in range(adev.xccs):
    if adev.gc_ver >= (10,0,0): st = WREG32_FIELD(st, adev, "regCP_MEC_RS64_CNTL", mec_pipe0_reset=0, mec_pipe0_active=1, mec_halt=0, inst=xcc)
    else: st = WREG32(st, adev, "regCP_MEC_CNTL", 0x0, inst=xcc)
  return am_sleep(st, 0.05).sink() # Wait for MEC to be ready

@uopfunc
def gfx_halt_engines(st:UOp, adev) -> UOp:
  for xcc in range(adev.xccs):
    if adev.gc_ver >= (10,0,0): st = WREG32_FIELD(st, adev, "regCP_MEC_RS64_CNTL", mec_halt=1, inst=xcc)
    else: st = WREG32_FIELD(st, adev, "regCP_MEC_CNTL", mec_me1_halt=1, mec_me2_halt=1, inst=xcc)
  return st.sink()

@uopfunc
def gfx_config_mec(st:UOp, adev) -> UOp:
  # (firmware, cntl reg, engine reg, me) of the engines with a program counter to set
  engines = ([("PFP", "ME", "PFP", 0), ("ME", "ME", "ME", 0)] if adev.gc_ver >= (12,0,0) else []) + \
            ([("MEC", "MEC_RS64", "MEC_RS64", 1)] if adev.gc_ver >= (10,0,0) else [])
  for xcc in range(adev.xccs):
    if adev.gc_ver < (10,0,0):
      st = WREG32_FIELD(st, adev, "regCP_MEC_CNTL", mec_invalidate_icache=1, mec_me1_pipe0_reset=1, mec_me2_pipe0_reset=1, mec_me1_halt=1,
                        mec_me2_halt=1, inst=xcc)
    for name, cntl, eng, me in engines:
      st = WREG32(st, adev, "regGRBM_GFX_CNTL", meid=me, inst=xcc)
      st = WREG32_PAIR(st, adev, f"regCP_{eng}_PRGRM_CNTR_START", "", "_HI", adev.ucode_start[name] >> 2, inst=xcc)
      st = WREG32(st, adev, "regGRBM_GFX_CNTL", inst=xcc)
      st = WREG32_FIELD(st, adev, f"regCP_{cntl}_CNTL", **{f"{name.lower()}_pipe0_reset": 1}, inst=xcc)
      st = WREG32_FIELD(st, adev, f"regCP_{cntl}_CNTL", **{f"{name.lower()}_pipe0_reset": 0}, inst=xcc)
  return st.sink()

@uopfunc
def gfx_dequeue_hqd(st:UOp, adev, xcc:int) -> UOp:
  st = WREG32(st, adev, "regCP_HQD_DEQUEUE_REQUEST", 0x2, inst=xcc) # 1 - DRAIN_PIPE; 2 - RESET_WAVES
  st = WREG32(st, adev, "regSPI_COMPUTE_QUEUE_RESET", 0x1, inst=xcc)

  # the kernel tolerates a timeout too; a wedged wave of a faulted gpu can survive RESET_WAVES
  return UOp.cond(st.index(FAULT).load().eq(0), lambda st: wait_reg(st, adev, "regCP_HQD_ACTIVE", 0x1, 0, xcc, msg=None), st).sink()

@uopfunc
def gfx_dequeue_hqds(st:UOp, adev) -> UOp:
  for me, pipe, queue in [(1, 0, 0), (1, 0, 1)]:
    for xcc in range(adev.xccs):
      st = WREG32(st, adev, "regGRBM_GFX_CNTL", meid=me, pipeid=pipe, queueid=queue, inst=xcc)
      st, active = RREG32(st, adev, "regCP_HQD_ACTIVE", inst=xcc)
      st = UOp.cond(active & 1, lambda st: gfx_dequeue_hqd(st, adev, xcc), st)
  return WREG32(st, adev, "regGRBM_GFX_CNTL").sink()

# **** ih

def ih_init_sw(adev):
  # Two rings and their wptr pages: (ring, wptr, register suffix, ring id)
  adev.ih_ring_size = 256 << 10
  adev.ih_rings = [(adev.mm.palloc(adev.ih_ring_size, zero=False, boot=True), adev.mm.palloc(0x1000, zero=False, boot=True), suf, i)
                   for i, suf in enumerate(["", "_RING1"])]
  adev.ih_ring_view = adev.vram.view(offset=adev.ih_rings[0][0], size=adev.ih_ring_size, fmt='I')

  # Names of the clients and sources of interrupts
  adev.ih_clients = am.enum_soc21_ih_clientid if (soc21:=adev.gc_ver[0] >= 11) else am.enum_soc15_ih_clientid
  gfx_clients = [am.SOC21_IH_CLIENTID_GRBM_CP, am.SOC21_IH_CLIENTID_GFX] if soc21 else \
    [am.SOC15_IH_CLIENTID_GRBM_CP] + [getattr(am, f'SOC15_IH_CLIENTID_SE{i}SH') for i in range(4)]
  sdma_clients = [] if soc21 else [getattr(am, f'SOC15_IH_CLIENTID_SDMA{i}') for i in range(8)]
  def srcs(pref:str, ver:tuple[int, ...]) -> dict[int, str]:
    return {getattr(am, k): k[off+9:] for k in dir(am) if k.startswith(f'{pref}_{ver[0]}') and (off:=k.find('__SRCID__')) != -1}
  adev.ih_srcs = {**{k: srcs('GFX', adev.gc_ver) for k in gfx_clients}, **{k: srcs('SDMA0', adev.sdma_ver) for k in sdma_clients}}

def ih_interrupt_handler(adev):
  _, _, suf, _ = adev.ih_rings[0]
  wptr, rptr = rreg_fields(adev, f"regIH_RB_WPTR{suf}"), rreg(adev, "regIH_RB_RPTR")
  while rptr != wptr['offset']:
    entry = [adev.ih_ring_view[(rptr + i) % (adev.ih_ring_size // 4)] for i in range(8)]
    rptr = (rptr + 8) % (adev.ih_ring_size // 4)
    client, src, ring_id, vmid, vmid_type, pasid, node = \
      [getattr(am, f'SOC15_{n}_FROM_IH_ENTRY')(entry) for n in ['CLIENT_ID', 'SOURCE_ID', 'RING_ID', 'VMID', 'VMID_TYPE', 'PASID', 'NODEID']]
    ctx = [getattr(am, f'SOC15_CONTEXT_ID{i}_FROM_IH_ENTRY')(entry) for i in range(4)]
    src_name = adev.ih_srcs.get(client, {}).get(src, '')
    if src_name in {"SDMA_TRAP", "CP_EOP_INTR"}: continue
    print(f"am {adev.devfmt}: IH ({rptr:#x}/{wptr['offset']:#x}) client={adev.ih_clients.get(client)} src={src_name}({src}) "
          f"ring={ring_id} vmid={vmid}({vmid_type}) pasid={pasid} node={node} ctx=[{ctx[0]:#x}, {ctx[1]:#x}, {ctx[2]:#x}, {ctx[3]:#x}]")
    if src_name == "SQ_INTERRUPT_ID":
      enc_type = getbits(ctx[1], 6, 7) if (is_soc21:=adev.gc_ver[0] >= 11) else getbits(ctx[0], 26, 27)
      err_type = getbits(ctx[0], 21, 24) if is_soc21 else getbits((ctx[0] & 0xfff) | ((ctx[0]>>16) & 0xf000) | ((ctx[1]<<16) & 0xff0000), 20, 23)
      err_info = f" ({['EDC_FUE', 'ILLEGAL_INST', 'MEMVIOL', 'EDC_FED'][err_type]})" if enc_type == 2 else ""
      print(f"am {adev.devfmt}: sq_intr: {['auto', 'wave', 'error'][enc_type]}{err_info}")
      adev.state[FAULT] |= enc_type == 2
    elif src_name == "UTCL2_FAULT" or (adev.gc_ver[0] == 9 and client == am.SOC15_IH_CLIENTID_UTCL2):
      va = (rreg(adev, 'regGCVM_L2_PROTECTION_FAULT_ADDR_HI32') << 32) | rreg(adev, 'regGCVM_L2_PROTECTION_FAULT_ADDR_LO32')
      print(f"am {adev.devfmt}: GCVM_L2_PROTECTION_FAULT_STATUS: {rreg_fields(adev, gmc_pf_status_reg(adev, 'GC'))} {va<<12:#x}")
      wreg_field(adev, 'regGCVM_L2_PROTECTION_FAULT_CNTL', clear_protection_fault_status_addr=1)
      adev.state[FAULT] = 1
    else: adev.state[FAULT] = 1

  # Drain the ring, clear an overflow
  wptr = rreg_fields(adev, f"regIH_RB_WPTR{suf}")
  wreg(adev, "regIH_RB_RPTR", wptr['offset'] % (adev.ih_ring_size // 4))
  if wptr['rb_overflow']:
    wreg_field(adev, f"regIH_RB_WPTR{suf}", rb_overflow=0)
    wreg_field(adev, f"regIH_RB_CNTL{suf}", wptr_overflow_clear=1)
    wreg_field(adev, f"regIH_RB_CNTL{suf}", wptr_overflow_clear=0)

  # Fatal hardware errors: dump the aca banks
  bif_intr = rreg_fields(adev, "regBIF_BX0_BIF_DOORBELL_INT_CNTL")
  athub_err, cntlr_err = bif_intr['ras_athub_err_event_interrupt_status'], bif_intr['ras_cntlr_interrupt_status']
  if athub_err or cntlr_err:
    print(f"am {adev.devfmt}: fatal hardware error detected: {'RAS_ATHUB_ERR_EVENT ' if athub_err else ''}{'RAS_CNTLR' if cntlr_err else ''}")
    hwid_names = {v:k.removesuffix('_HWID') for k,v in vars(am).items() if k.endswith('_HWID') and isinstance(v, int)}
    for regs in smu_aca_read_banks(adev, ue=True) + smu_aca_read_banks(adev, ue=False):
      acatyp = 'Uncorrectable' if (regs[1] >> 61) & 1 and (regs[1] >> 57) & 1 else 'Correctable'
      hwname = f'{hwid_names.get((regs[5] >> 32) & 0xFFF, "")} ({(regs[5] >> 32) & 0xFFF:#03x})'
      print(f"am {adev.devfmt}: {acatyp} ACA: {hwname} mcatype={(regs[5] >> 48) & 0xFFFF:#06x} regs=[{', '.join(f'{r:#x}' for r in regs)}]")
    wreg(adev, "regBIF_BX0_BIF_DOORBELL_INT_CNTL", ras_cntlr_interrupt_clear=cntlr_err, ras_athub_err_event_interrupt_clear=athub_err)
    adev.state[FAULT] = 1

@uopfunc
def ih_init_hw(st:UOp, adev) -> UOp:
  for ring, rwptr, suf, ring_id in adev.ih_rings:
    st = WREG32_PAIR(st, adev, "regIH_RB_BASE", suf, f"_HI{suf}", (adev.mc_base + ring) >> 8)
    st = WREG32(st, adev, f"regIH_RB_CNTL{suf}", mc_space=4, wptr_overflow_clear=1, rb_size=((adev.ih_ring_size//4)-1).bit_length(),
      mc_snoop=1, mc_ro=0, mc_vmid=0, **({'wptr_overflow_enable': 1, 'rptr_rearm': 1} if ring_id == 0 else {'rb_full_drain_enable': 1}))
    if ring_id == 0: st = WREG32_PAIR(st, adev, "regIH_RB_WPTR_ADDR", "_LO", "_HI", adev.mc_base + rwptr)
    st = WREG32(st, adev, f"regIH_RB_WPTR{suf}", 0)
    st = WREG32(st, adev, f"regIH_RB_RPTR{suf}", 0)
    st = WREG32(st, adev, f"regIH_DOORBELL_RPTR{suf}", enable=0)

  if adev.ip_ver[am.OSSSYS_HWIP] != (4,4,2):
    st = WREG32_FIELD(st, adev, "regIH_STORM_CLIENT_LIST_CNTL", client18_is_storm_client=1)
    st = WREG32_FIELD(st, adev, "regIH_INT_FLOOD_CNTL", flood_cntl_enable=1)
    st = WREG32_FIELD(st, adev, "regIH_MSI_STORM_CTRL", delay=3)

  # toggle interrupts
  for _, _, suf, ring_id in adev.ih_rings:
    st = WREG32_FIELD(st, adev, f"regIH_RB_CNTL{suf}", rb_enable=1, **({'enable_intr': 1} if ring_id == 0 else {}))
  return st.sink()

# **** sdma

def sdma_init_sw(adev):
  adev.sdma_queues, adev.sdma_name = [], "F32" if adev.sdma_ver < (7,0,0) else "MCU"
  live_engs = sum(len(adev.regs_offset[hw].keys() - adev.harvested[hw]) for hw in (am.SDMA0_HWIP, am.SDMA1_HWIP))
  adev.sdma_engs = 16 if adev.sdma_ver < (5,0,0) else live_engs

  # SDMA firmware
  blob, hdr = am_fw(adev, f"sdma_{fw_ver(adev.sdma_ver)}.bin", versioned_header="struct_sdma_firmware_header")
  if hdr.header.header_version_major == 1:
    adev.fw_descs.append(fw_desc(blob, hdr.header.ucode_array_offset_bytes, hdr.header.ucode_size_bytes, am.GFX_FW_TYPE_SDMA0,
                                 am.GFX_FW_TYPE_SDMA1, am.GFX_FW_TYPE_SDMA2, am.GFX_FW_TYPE_SDMA3))
  elif hdr.header.header_version_major == 2:
    adev.fw_descs.append(fw_desc(blob, hdr.ctl_ucode_offset, hdr.ctl_ucode_size_bytes, am.GFX_FW_TYPE_SDMA_UCODE_TH1))
    adev.fw_descs.append(fw_desc(blob, hdr.header.ucode_array_offset_bytes, hdr.ctx_ucode_size_bytes, am.GFX_FW_TYPE_SDMA_UCODE_TH0))
  else: adev.fw_descs.append(fw_desc(blob, hdr.header.ucode_array_offset_bytes, hdr.ucode_size_bytes, am.GFX_FW_TYPE_SDMA_UCODE_TH0))

@uopfunc
def sdma_init_hw(st:UOp, adev) -> UOp:
  for pipe_id in range(adev.sdma_engs):
    pipe, inst = ("", pipe_id) if adev.sdma_ver < (5,0,0) else (str(pipe_id), 0)
    if adev.sdma_ver >= (6,0,0):
      st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_WATCHDOG_CNTL", queue_hang_count=100, inst=inst) # 10s, 100ms per unit
      st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_UTCL1_CNTL", resp_mode=3, redo_delay=9, inst=inst)
      st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_UTCL1_PAGE", rd_l2_policy=2, wr_l2_policy=3,
                        **({'llc_noalloc':1} if adev.sdma_name == "F32" else {}), inst=inst) # rd=noa, wr=bypass
      reset = f"{'th1_' if adev.sdma_name == 'F32' else ''}reset"
      st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_{adev.sdma_name}_CNTL", halt=0, **{reset:0}, inst=inst)
    st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_CNTL", trap_enable=1, **({'utc_l1_enable':1} if adev.sdma_ver <= (5,2,0) else {}), inst=inst)

  # Doorbells of the engines, in every live aid on mi3xx
  if adev.nbio_ver[:2] == (7,9):
    for aid in adev.aids:
      for dev_inst, (port, awid, offset, awaddr) in enumerate([(1, 0xe, 0xe, 0x1), (2, 0x8, 0x8, 0x2), (5, 0x9, 0x9, 0x8), (6, 0xa, 0xa, 0x9)]):
        entry = dev_inst + 1 + 4 * aid
        st = WREG32(st, adev, f"regDOORBELL0_CTRL_ENTRY_{entry}", **{f"bif_doorbell{entry}_range_size_entry": 20,
          f"bif_doorbell{entry}_range_offset_entry": (am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + (entry - 1) * 0xA) * 2})
        st = st.after(soc_doorbell_enable(st, adev, port=port, awid=awid, awaddr_31_28_value=awaddr, offset=offset, size=4, aid=aid))
  else:
    st = st.after(soc_doorbell_enable(st, adev, port=2, awid=0xe, awaddr_31_28_value=0x3, offset=am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0*2,
                                      size=20*adev.sdma_engs))
  return st.sink()

@uopfunc
def sdma_halt_engines(st:UOp, adev) -> UOp:
  if adev.sdma_ver >= (6,0,0):
    for pipe in range(adev.sdma_engs): st = WREG32_FIELD(st, adev, f"regSDMA{pipe}_{adev.sdma_name}_CNTL", halt=1)
  return st.sink()

@uopfunc
def sdma_fini_hw(st:UOp, adev) -> UOp:
  for reg, inst in adev.sdma_queues:
    st = WREG32_FIELD(st, adev, f"{reg}_RB_CNTL", rb_enable=0, inst=inst)
    st = WREG32_FIELD(st, adev, f"{reg}_IB_CNTL", ib_enable=0, inst=inst)
    st = WREG32_FIELD(st, adev, f"{reg}_DOORBELL", enable=0, inst=inst)
    st = WREG32_FIELD(st, adev, f"{reg}_DOORBELL_OFFSET", offset=0, inst=inst)
  if adev.sdma_ver >= (6,0,0):
    st = WREG32(st, adev, "regGRBM_SOFT_RESET", **{f"soft_reset_sdma{pipe}":1 for pipe in range(adev.sdma_engs)})
    st = WREG32(am_sleep(st, 0.01), adev, "regGRBM_SOFT_RESET", 0x0)
  return st.sink()

@uopfunc
def sdma_setup_ring(st:UOp, adev, ring_addr:int, ring_size:int, rptr_addr:int, wptr_addr:int, idx:int) -> UOp:
  if idx >= adev.sdma_engs: raise RuntimeError(f"am {adev.devfmt}: sdma queue {idx} is not available")
  pipe, queue = (idx // 4, idx % 4) if adev.sdma_ver < (5,0,0) else (idx, 0)
  reg, inst = ("regSDMA_GFX", pipe+queue*4) if adev.sdma_ver[:2] == (4,4) else (f"regSDMA{pipe}_QUEUE{queue}", 0)
  doorbell = am.AMDGPU_NAVI10_DOORBELL_sDMA_ENGINE0 + (pipe+queue*4) * 0xA
  if (reg, inst) not in adev.sdma_queues: adev.sdma_queues.append((reg, inst))

  st = WREG32(st, adev, f"{reg}_MINOR_PTR_UPDATE", 0x1, inst=inst)
  st = WREG32_PAIR(st, adev, f"{reg}_RB_RPTR", "", "_HI", 0, inst=inst)
  st = WREG32_PAIR(st, adev, f"{reg}_RB_WPTR", "", "_HI", 0, inst=inst)
  st = WREG32_PAIR(st, adev, f"{reg}_RB_BASE", "", "_HI", ring_addr >> 8, inst=inst)
  st = WREG32_PAIR(st, adev, f"{reg}_RB_RPTR_ADDR", "_LO", "_HI", rptr_addr, inst=inst)
  st = WREG32_PAIR(st, adev, f"{reg}_RB_WPTR_POLL_ADDR", "_LO", "_HI", wptr_addr, inst=inst)
  st = WREG32_FIELD(st, adev, f"{reg}_DOORBELL_OFFSET", offset=doorbell * 2, inst=inst)
  st = WREG32_FIELD(st, adev, f"{reg}_DOORBELL", enable=1, inst=inst)
  st = WREG32(st, adev, f"{reg}_MINOR_PTR_UPDATE", 0x0, inst=inst)
  st = WREG32(st, adev, f"{reg}_RB_CNTL", **({f'{adev.sdma_name.lower()}_wptr_poll_enable':1} if adev.sdma_ver[:2] != (4,4) else {}),
    rb_vmid=0, rptr_writeback_enable=1, rptr_writeback_timer=4, rb_enable=1, rb_priv=1, rb_size=(ring_size//4).bit_length()-1, inst=inst)
  st = WREG32_FIELD(st, adev, f"{reg}_IB_CNTL", ib_enable=1, inst=inst)
  return am_set(st, RET, doorbell).sink()

# **** psp

def psp_init_sw(adev):
  adev.psp_reg = "regMP0_SMN_C2PMSG" if adev.mp0_ver < (14,0,0) else "regMPASP_SMN_C2PMSG"
  adev.psp_msg1_paddr = adev.mm.palloc(am.PSP_1_MEG, align=am.PSP_1_MEG, zero=False, boot=True)
  adev.psp_cmd_paddr = adev.mm.palloc(am.PSP_CMD_BUFFER_SIZE, zero=False, boot=True)
  adev.psp_fence_paddr = adev.mm.palloc(am.PSP_FENCE_BUFFER_SIZE, zero=True, boot=True)
  adev.psp_ring_size, adev.psp_ring_paddr = 0x10000, adev.mm.palloc(0x10000, zero=False, boot=True)

  # TMR: the first runtime allocation on both full and partial boots, so the resident TMR keeps the same address
  adev.psp_tmr_paddr, adev.psp_boot_time_tmr = 0, adev.mp0_ver in {(13,0,6), (13,0,14), (14,0,2), (14,0,3)}
  adev.psp_autoload_tmr = adev.mp0_ver not in {(13,0,6), (13,0,14)}
  if not adev.psp_boot_time_tmr: adev.psp_tmr_paddr = adev.mm.pa_allocator.alloc(am.PSP_TMR_ALIGNMENT, am.PSP_TMR_ALIGNMENT)

  # SOS firmware: the components the bootloader loads
  blob, sos_hdr = am_fw(adev, f"psp_{fw_ver(adev.mp0_ver)}_sos.bin", versioned_header='struct_psp_firmware_header')
  adev.sos_fw = {}
  for i in range(sos_hdr.psp_aux_fw_bin_index if sos_hdr.header.header_version_minor == 1 else sos_hdr.psp_fw_bin_count):
    desc = am.struct_psp_fw_bin_desc.from_address(ctypes.addressof(sos_hdr.psp_fw_bin) + i * ctypes.sizeof(am.struct_psp_fw_bin_desc))
    adev.sos_fw[desc.fw_type] = blob[(start:=desc.offset_bytes + sos_hdr.header.ucode_array_offset_bytes):start+desc.size_bytes]

def psp_tmr_init(adev): # the tmr size is known after boot: the allocation gets it, at the same address
  if adev.psp_boot_time_tmr: return
  adev.mm.pa_allocator.free(adev.psp_tmr_paddr)
  tmr_paddr = adev.mm.pa_allocator.alloc(adev.state[TMR], am.PSP_TMR_ALIGNMENT)
  assert tmr_paddr == adev.psp_tmr_paddr, f"TMR moved from {adev.psp_tmr_paddr:#x} to {tmr_paddr:#x}"

def psp_sos_alive(st:UOp, adev) -> tuple[UOp, UOp]:
  st, sos = RREG32(st, adev, f"{adev.psp_reg}_81")
  return st, sos.ne(0)

def psp_ring_submit(st:UOp, adev, cmd:am.struct_psp_gfx_cmd_resp, rows=()) -> UOp: # rows: words of cmd the program fills in
  # The command, and its frame in the ring at the wptr
  st, prev_wptr = RREG32(st, adev, f"{adev.psp_reg}_67")
  cmd_mc, fence_mc = adev.mc_base + adev.psp_cmd_paddr, adev.mc_base + adev.psp_fence_paddr
  frame = am.struct_psp_gfx_rb_frame(fence_value=0, cmd_buf_addr_lo=lo32(cmd_mc), cmd_buf_addr_hi=hi32(cmd_mc),
                                     fence_addr_lo=lo32(fence_mc), fence_addr_hi=hi32(fence_mc))
  st = am_memcpy(st, am_mem(adev, "vram"), adev.psp_cmd_paddr, bytes(cmd), rows)
  st = am_memcpy(st, am_mem(adev, "vram"), adev.psp_ring_paddr + prev_wptr.cast(dtypes.int64) * 4, bytes(frame),
                 [(am.struct_psp_gfx_rb_frame.fence_value.offset, prev_wptr + 1)])

  # Move the wptr, wait for the fence
  st = WREG32(st, adev, f"{adev.psp_reg}_67", prev_wptr + ctypes.sizeof(am.struct_psp_gfx_rb_frame) // 4)
  st = wait_cond(st, adev, lambda st: am_load(st, am_mem(adev, "vram"), adev.psp_fence_paddr), value=prev_wptr + 1, msg="sOS ring not responding")
  resp = adev.psp_cmd_paddr + am.struct_psp_gfx_cmd_resp.resp.offset
  st, status = am_load(st, am_mem(adev, "vram"), resp + am.struct_psp_gfx_resp.status.offset)
  return am_fail(st, adev, status.ne(0), RuntimeError(f"PSP command failed {cmd.cmd_id}"))

@uopfunc
def psp_init_hw(st:UOp, adev) -> UOp:
  # Start the sos, unless it runs
  st, alive = psp_sos_alive(st, adev)
  st = UOp.cond(alive.logical_not(), lambda st: psp_load_sos(st, adev), st)
  st = st.after(psp_ring_create(st, adev))

  # The toc gives the tmr size, SMU fw should be loaded before TMR
  if am.PSP_FW_TYPE_PSP_TOC in adev.sos_fw: st = st.after(psp_load_toc(st, adev))
  if adev.smu_psp_desc is not None: st = st.after(psp_load_ip_fw(st, adev, *adev.smu_psp_desc))
  if not adev.psp_boot_time_tmr or not adev.psp_autoload_tmr: st = st.after(psp_setup_tmr(st, adev))

  # Firmware of the other blocks, then the rlc starts with it
  for fw_types, blob in adev.fw_descs: st = st.after(psp_load_ip_fw(st, adev, fw_types, blob))
  if adev.gc_ver >= (11,0,0): return psp_ring_submit(st, adev, am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_AUTOLOAD_RLC)).sink()
  return st.after(psp_load_ip_fw(st, adev, [am.GFX_FW_TYPE_REG_LIST], adev.sos_fw[am.PSP_FW_TYPE_PSP_RL])).sink()

@uopfunc
def psp_wait_for_bootloader(st:UOp, adev) -> UOp: return wait_reg(st, adev, f"{adev.psp_reg}_35", 0x80000000, 0x80000000, msg="BL not ready").sink()

@uopfunc
def psp_prep_msg1(st:UOp, adev, data:memoryview) -> UOp:
  assert len(data) <= am.PSP_1_MEG, f"msg1 buffer is too small {len(data):#x} > {am.PSP_1_MEG:#x}"
  # HACK: apple's memcpy requires 16-bytes alignment
  st = am_memcpy(st, am_mem(adev, "vram"), adev.psp_msg1_paddr, pad_bytes(bytes(data) + b'\x00' * 4, 16))
  return st.after(gmc_flush_hdp(st, adev)).sink()

@uopfunc
def psp_load_sos(st:UOp, adev) -> UOp:
  spl_key = am.PSP_FW_TYPE_PSP_SPL if adev.mp0_ver >= (14,0,0) else am.PSP_FW_TYPE_PSP_KDB
  components = [(am.PSP_FW_TYPE_PSP_KDB, am.PSP_BL__LOAD_KEY_DATABASE), (spl_key, am.PSP_BL__LOAD_TOS_SPL_TABLE),
    (am.PSP_FW_TYPE_PSP_SYS_DRV, am.PSP_BL__LOAD_SYSDRV), (am.PSP_FW_TYPE_PSP_SOC_DRV, am.PSP_BL__LOAD_SOCDRV),
    (am.PSP_FW_TYPE_PSP_INTF_DRV, am.PSP_BL__LOAD_INTFDRV), (am.PSP_FW_TYPE_PSP_DBG_DRV, am.PSP_BL__LOAD_DBGDRV),
    (am.PSP_FW_TYPE_PSP_RAS_DRV, am.PSP_BL__LOAD_RASDRV), (am.PSP_FW_TYPE_PSP_SOS, am.PSP_BL__LOAD_SOSDRV)]
  for fw_type, compid in components:
    if fw_type not in adev.sos_fw: continue
    if DEBUG >= 2: print(f"am {adev.devfmt}: loading sos component: {am.enum_psp_fw_type.get(fw_type)}")
    st = st.after(psp_wait_for_bootloader(st, adev))
    st = st.after(psp_prep_msg1(st, adev, adev.sos_fw[fw_type]))
    st = WREG32(st, adev, f"{adev.psp_reg}_36", (adev.mc_base + adev.psp_msg1_paddr) >> 20)
    st = WREG32(st, adev, f"{adev.psp_reg}_35", compid)
    if compid != am.PSP_BL__LOAD_SOSDRV: st = st.after(psp_wait_for_bootloader(st, adev))
  return wait_cond(st, adev, lambda st: psp_sos_alive(st, adev), msg="sOS failed to start").sink()

@uopfunc
def psp_ring_create(st:UOp, adev) -> UOp:
  # If the ring is already created, destroy it. There might be handshake issue with hardware which needs delay
  st, ring = RREG32(st, adev, f"{adev.psp_reg}_71")
  st = UOp.cond(ring.ne(0), lambda st: am_sleep(WREG32(st, adev, f"{adev.psp_reg}_64", am.GFX_CTRL_CMD_ID_DESTROY_RINGS), 0.02), st)

  # Wait until the sOS is ready, then create the ring
  st = wait_reg(st, adev, f"{adev.psp_reg}_64", 0x80000000, 0x80000000, msg="sOS not ready")
  st = WREG32_PAIR(st, adev, adev.psp_reg, "_69", "_70", adev.mc_base + adev.psp_ring_paddr)
  st = WREG32(st, adev, f"{adev.psp_reg}_71", adev.psp_ring_size)
  st = am_sleep(WREG32(st, adev, f"{adev.psp_reg}_64", am.PSP_RING_TYPE__KM << 16), 0.02)
  return wait_reg(st, adev, f"{adev.psp_reg}_64", 0x8000FFFF, 0x80000000, msg="sOS ring not created").sink()

@uopfunc
def psp_load_ip_fw(st:UOp, adev, fw_types:list[int], fw_bytes:memoryview) -> UOp:
  st = st.after(psp_prep_msg1(st, adev, fw_bytes))
  for fw_type in fw_types:
    if DEBUG >= 2: print(f"am {adev.devfmt}: loading fw: {am.enum_psp_gfx_fw_type.get(fw_type)}")
    cmd = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_LOAD_IP_FW)
    cmd.cmd.cmd_load_ip_fw.fw_phy_addr_hi, cmd.cmd.cmd_load_ip_fw.fw_phy_addr_lo = data64(adev.mc_base + adev.psp_msg1_paddr)
    cmd.cmd.cmd_load_ip_fw.fw_size, cmd.cmd.cmd_load_ip_fw.fw_type = len(fw_bytes), fw_type
    st = psp_ring_submit(st, adev, cmd)
  return st.sink()

@uopfunc
def psp_load_toc(st:UOp, adev) -> UOp: # TMR is the size the toc asks for
  st = st.after(psp_prep_msg1(st, adev, toc:=adev.sos_fw[am.PSP_FW_TYPE_PSP_TOC]))
  cmd = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_LOAD_TOC)
  cmd.cmd.cmd_load_toc.toc_phy_addr_hi, cmd.cmd.cmd_load_toc.toc_phy_addr_lo = data64(adev.mc_base + adev.psp_msg1_paddr)
  cmd.cmd.cmd_load_toc.toc_size = len(toc)
  st = psp_ring_submit(st, adev, cmd)
  resp = adev.psp_cmd_paddr + am.struct_psp_gfx_cmd_resp.resp.offset
  st, tmr_size = am_load(st, am_mem(adev, "vram"), resp + am.struct_psp_gfx_resp.tmr_size.offset)
  return am_set(st, TMR, tmr_size).sink()

@uopfunc
def psp_setup_tmr(st:UOp, adev) -> UOp:
  cmd = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_SETUP_TMR)
  tmr_mc, tmr_xgmi = (adev.mc_base + adev.psp_tmr_paddr, adev.paddr_base + adev.psp_tmr_paddr) if adev.psp_tmr_paddr else (0, 0)
  cmd.cmd.cmd_setup_tmr.buf_phy_addr_hi, cmd.cmd.cmd_setup_tmr.buf_phy_addr_lo = data64(tmr_mc)
  cmd.cmd.cmd_setup_tmr.system_phy_addr_hi, cmd.cmd.cmd_setup_tmr.system_phy_addr_lo = data64(tmr_xgmi)
  cmd.cmd.cmd_setup_tmr.bitfield.virt_phy_addr = 1
  buf_size = am.struct_psp_gfx_cmd_resp.cmd.offset + am.struct_psp_gfx_cmd_setup_tmr.buf_size.offset
  return psp_ring_submit(st, adev, cmd, [(buf_size, st.index(TMR).load().cast(dtypes.uint32))] if adev.psp_tmr_paddr else []).sink()

@uopfunc
def psp_spatial_partition(st:UOp, adev, mode:int) -> UOp:
  cmd = am.struct_psp_gfx_cmd_resp(cmd_id=am.GFX_CMD_ID_SRIOV_SPATIAL_PART)
  cmd.cmd.cmd_spatial_part.mode = mode
  return psp_ring_submit(st, adev, cmd).sink()

# **** driver

@uopfunc
def am_mode1_reset(st:UOp, adev) -> UOp:
  # Quiesce first: mode1 reset over live engines can wedge the GPU until power cycled. Clocks of an am session go low, a timeout is fine
  st, ver = RREG32(st, adev, "regSCRATCH_REG7")
  st = st.after(gfx_dequeue_hqds(st, adev))
  st = UOp.cond(ver.eq(VERSION), lambda st: smu_set_clocks(st, adev, 0), st)
  st = am_set(st, ERR, 0)
  for halt in [gfx_halt_engines, sdma_halt_engines]: st = st.after(halt(st, adev))
  st = am_sleep(st, 0.1)
  st = am_sleep(st.after(smu_mode1_reset(st, adev)), 0.5)

  # Config reads fail fast (0xffff) on a wedged gpu; mmio reads would hang until the root port completion timeout
  msg = f"am {adev.devfmt}: gpu did not return from mode1 reset, reboot required"
  return wait_cond(st, adev, lambda st: RCFG(st, pci.PCI_VENDOR_ID, 2), value=0x1002, timeout_ms=2000, msg=msg).sink()

@uopfunc
def am_reset(st:UOp, adev) -> UOp:
  # No dma during the reset. A gpu with a live sos and smu was set up: a mode1 reset makes it new
  st, cmd = RCFG(st, pci.PCI_COMMAND, 2)
  st = WCFG(st, pci.PCI_COMMAND, cmd & ~pci.PCI_COMMAND_MASTER, 2)
  st, sos = psp_sos_alive(st, adev)
  st = UOp.cond(sos, lambda st: smu_send_msg(st, adev, adev.smu_mod.PPSMC_MSG_GetSmuVersion, 0, timeout=100, suppress=True), st)
  st, smu = RREG32(st, adev, "mmMP1_SMN_C2PMSG_90")
  if adev.is_hive: st = am_fail(st, adev, sos & smu.ne(0), RuntimeError("Malformed state. Use extra/amdpci/hive_reset.py to reset the hive"))
  else: st = UOp.cond(sos & smu.ne(0), lambda st: am_mode1_reset(st, adev), st)

  # The reset enables aspm again: L1 across retimers makes reads oscillate to 0xffffffff. Then the dma is back
  if adev.pcie_cap:
    st, lnkctl = RCFG(st, adev.pcie_cap + pci.PCI_EXP_LNKCTL, 2)
    st = WCFG(st, adev.pcie_cap + pci.PCI_EXP_LNKCTL, lnkctl & ~pci.PCI_EXP_LNKCTL_ASPMC, 2)
  st, cmd = RCFG(st, pci.PCI_COMMAND, 2)
  return WCFG(st, pci.PCI_COMMAND, cmd | pci.PCI_COMMAND_MASTER, 2).sink()

# a full boot sets up every block, a partial boot (of a gpu am booted and finalized) keeps these
FULL_BOOT_FUNCS = [am_reset, soc_init_hw, gmc_init_hw, ih_init_hw, psp_init_hw, smu_init_hw]
INITHW_FUNCS = [gfx_init_hw, sdma_init_hw]
CLOCKGATING_FUNCS = [soc_set_clockgating_state, gfx_set_clockgating_state]
PERF_LEVELS = {"auto": None, "high": -1, "low": 0}

@uopfunc
def am_init_hw(st:UOp, adev) -> UOp:
  # Boot state: am sets SCRATCH_REG7 to its version once booted, and SCRATCH_REG6 to 0 when finalized cleanly
  st, ver = RREG32(st, adev, "regSCRATCH_REG7")
  st, fini = RREG32(st, adev, "regSCRATCH_REG6")
  st, fault = RREG32(st, adev, gmc_pf_status_reg(adev, "GC"))
  # aqua (gc 9.5.0): full boot over live state can kill the fabric (power cycle recovers); partial boot+reset_mec is the deepest safe reset
  clean = UOp.const(True) if adev.gc_ver == (9,5,0) else fini.eq(0) & fault.eq(0) & st.index(RESET).load().eq(0)
  partial = ver.eq(VERSION) & clean
  st = am_set(st, PARTIAL, partial)

  # Init hw of the blocks
  for init_hw in FULL_BOOT_FUNCS: st = UOp.cond(partial.logical_not(), lambda st: init_hw(st, adev), st)
  for init_hw in INITHW_FUNCS: st = st.after(init_hw(st, adev))

  # Boot state for the next boot: the tmr size, the version, a session to finalize. Scratch registers are writable after gfx init
  st = UOp.cond(partial.logical_not(), lambda st: WREG32(st, adev, "regSCRATCH_REG5", st.index(TMR).load()), st)
  st, tmr_size = RREG32(st, adev, "regSCRATCH_REG5")
  st = am_set(st, TMR, tmr_size)
  st = WREG32(st, adev, "regSCRATCH_REG7", VERSION)
  st = WREG32(st, adev, "regSCRATCH_REG6", 1)

  # Power and clocks
  if (watts:=getenv("AM_POWER_LIMIT", 0.0)) > 0: st = st.after(smu_set_power_limit(st, adev, watts))
  st = st.after(smu_set_clocks(st, adev, PERF_LEVELS[getenv("AM_PERF_LEVEL", "auto" if watts > 0 else "high")]))
  for set_clockgating_state in CLOCKGATING_FUNCS: st = st.after(set_clockgating_state(st, adev))
  return st.sink()

@uopfunc
def am_fini_hw(st:UOp, adev) -> UOp:
  for fini_hw in [sdma_fini_hw, gfx_dequeue_hqds]: st = st.after(fini_hw(st, adev))
  st = st.after(smu_set_clocks(st, adev, 0))
  return WREG32(st, adev, "regSCRATCH_REG6", st.index(FAULT).load()).sink() # finalized, cleanly unless the gpu faulted

@uopfunc
def am_recover_hw(st:UOp, adev) -> UOp:
  for recover_hw in [gfx_reset_mec, sdma_fini_hw, sdma_init_hw]: st = st.after(recover_hw(st, adev))
  return am_set(st, FAULT, 0).sink()
