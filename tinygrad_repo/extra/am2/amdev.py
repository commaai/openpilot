from __future__ import annotations
import ctypes, collections, functools, array
from types import SimpleNamespace
from tinygrad.helpers import getenv, DEBUG, to_mv, to_name, to_function_name
from tinygrad.device import Buffer, BufferSpec, Compiled, host_of
from tinygrad.runtime.autogen import pci
from tinygrad.runtime.autogen.am import am
from tinygrad.runtime.support.amd import AMDReg, import_asic_regs, import_soc
from tinygrad.runtime.support.memory import MemoryManager
from tinygrad.runtime.support.system import PCIDevice
from extra.am2.ip import FAULT, RESET, CFG_FD, CFG_BASE, am_run, gmc_pt, gmc_flush_tlb, ih_interrupt_handler, psp_tmr_init
from extra.am2.ip import gmc_init_sw, ih_init_sw, psp_init_sw, smu_init_sw, sdma_init_sw, gfx_init_sw, am_init_hw, am_fini_hw, am_recover_hw

# sdma before gfx: psp loads their firmware in this order
INITSW_FUNCS = [gmc_init_sw, ih_init_sw, psp_init_sw, smu_init_sw, sdma_init_sw, gfx_init_sw]

def pci_disable_aspm(pci_dev:PCIDevice) -> int: # the pcie capability
  # L1 across retimers makes reads oscillate to 0xffffffff; power on defaults it enabled. Clearing the GPU endpoint
  # alone suffices: L1 only engages when both ends of the link enable it.
  cap, seen = pci_dev.read_config(pci.PCI_CAPABILITY_LIST, 1) & 0xfc, set() # bound the walk: a dead link can return 0xff pointers forever
  while cap and cap not in seen and pci_dev.read_config(cap + pci.PCI_CAP_LIST_ID, 1) != pci.PCI_CAP_ID_EXP:
    seen.add(cap)
    cap = pci_dev.read_config(cap + pci.PCI_CAP_LIST_NEXT, 1) & 0xfc
  if not cap or cap in seen: return 0
  pci_dev.write_config_flush(cap + pci.PCI_EXP_LNKCTL, pci_dev.read_config(cap + pci.PCI_EXP_LNKCTL, 2) & ~pci.PCI_EXP_LNKCTL_ASPMC, 2)
  return cap

def read_vram(adev, addr:int, size:int) -> bytes: # through the mm index window of a small bar
  dwords = []
  for caddr in range(addr, addr + size, 4):
    adev.mmio[0x06] = caddr >> 31
    adev.mmio[0x00] = (caddr & 0x7FFFFFFF) | 0x80000000
    dwords.append(adev.mmio[0x01])
  return bytes(array.array('I', dwords))

def am_discovery(adev):
  # NOTE: Fixed register to query memory size without known ip bases to find the discovery table.
  #       The table is located at the end of VRAM - 64KB and is 10KB in size.
  adev.vram_size = adev.mmio[0xde3] << 20 # mmRCC_CONFIG_MEMSIZE
  adev.large_bar = adev.vram.nbytes >= adev.vram_size
  tmr_offset, tmr_size = adev.vram_size - (64 << 10), (10 << 10)
  disc_tbl = adev.vram.view(tmr_offset, tmr_size)[:] if adev.large_bar else read_vram(adev, tmr_offset, tmr_size)
  bhdr = am.struct_binary_header.from_buffer(bytearray(disc_tbl))
  ihdr = am.struct_ip_discovery_header.from_address(ctypes.addressof(bhdr) + bhdr.table_list[am.IP_DISCOVERY].offset)
  assert bhdr.binary_signature == am.BINARY_SIGNATURE and ihdr.signature == am.DISCOVERY_TABLE_SIGNATURE, "discovery signatures mismatch"

  # Register bases and versions of the ip blocks
  adev.regs_offset, adev.ip_ver = collections.defaultdict(dict), {}
  for num_die in range(ihdr.num_dies):
    dhdr = am.struct_die_header.from_address(ctypes.addressof(bhdr) + ihdr.die_info[num_die].die_offset)
    ip_offset = ctypes.addressof(bhdr) + ctypes.sizeof(dhdr) + ihdr.die_info[num_die].die_offset
    for _ in range(dhdr.num_ips):
      ip = am.struct_ip_v4.from_address(ip_offset)
      ba = ((ctypes.c_uint64 if ihdr.base_addr_64_bit else ctypes.c_uint32) * ip.num_base_address).from_address(ip_offset + 8)
      for hw_ip in range(1, am.MAX_HWIP):
        if hw_ip in am.hw_id_map and am.hw_id_map[hw_ip] == ip.hw_id:
          adev.regs_offset[hw_ip][ip.instance_number] = tuple(list(ba))
          adev.ip_ver[hw_ip] = (ip.major, ip.minor, ip.revision)
      ip_offset += 8 + (8 if ihdr.base_addr_64_bit else 4) * ip.num_base_address
  adev.gc_ver, adev.sdma_ver, adev.nbio_ver = adev.ip_ver[am.GC_HWIP], adev.ip_ver[am.SDMA0_HWIP], adev.ip_ver[am.NBIO_HWIP]
  adev.mp0_ver, adev.mp1_ver = adev.ip_ver[am.MP0_HWIP], adev.ip_ver[am.MP1_HWIP]

  # HARV(EST) table: harvested instances must be excluded (like amdgpu_discovery_harvest_ip)
  # layout: u32 signature, u16 version, u16 size, then 32 entries of {hw_id:u16, inst:u8, rsv:u8}
  adev.harvested = collections.defaultdict(set)
  if (harv_off:=bhdr.table_list[am.HARVEST_INFO].offset) != 0 and \
     (blob:=to_mv(ctypes.addressof(bhdr) + harv_off, 8 + 32*4).cast('I'))[0] == am.HARVEST_TABLE_SIGNATURE:
    inv_hw_id = {hw_id: hw_ip for hw_ip, hw_id in am.hw_id_map.items()}
    for ent in blob[2:]:
      if (ip_:=inv_hw_id.get(ent & 0xffff)) is not None: adev.harvested[ip_].add((ent >> 16) & 0xff)

  gc_info = am.struct_gc_info_v1_0.from_address(gc_addr:=ctypes.addressof(bhdr) + bhdr.table_list[am.GC].offset)
  adev.gc_info = getattr(am, f"struct_gc_info_v{gc_info.header.version_major}_{gc_info.header.version_minor}").from_address(gc_addr)
  adev.bhdr, adev.reserved_vram_size = bhdr, (384 << 20) if adev.gc_ver[:2] in {(9,4), (9,5)} else (64 << 20)

  # Registers, by name
  mods = [("mp", am.MP0_HWIP), ("hdp", am.HDP_HWIP), ("gc", am.GC_HWIP), ("mmhub", am.MMHUB_HWIP), ("osssys", am.OSSSYS_HWIP),
    ("nbio" if adev.gc_ver < (12,0,0) else "nbif", am.NBIO_HWIP)]
  if adev.sdma_ver in {(4,4,2), (4,4,4)}: mods += [("sdma", am.SDMA0_HWIP)]
  adev.regs = {}
  for prefix, hwip in mods: adev.regs |= import_asic_regs(prefix, adev.ip_ver[hwip], cls=functools.partial(AMDReg, bases=adev.regs_offset[hwip]))
  adev.regs |= import_asic_regs('mp', (11, 0, 0), cls=functools.partial(AMDReg, bases=adev.regs_offset[am.MP1_HWIP]))

  # Live AIDs like the kernel: 4 SDMAs per AID; the AID lives iff its group's alive-mask is 0xf/0x3/0xc.
  # Dead AIDs must never be touched via the indirect window: writes poison the whole fabric.
  live_sdma = {k for k in adev.regs_offset[am.SDMA0_HWIP] if k not in adev.harvested[am.SDMA0_HWIP]}
  max_aid = max((k >> 2 for k in adev.regs_offset[am.SDMA0_HWIP]), default=0)
  adev.aids = [0] + [aid for aid in range(1, max_aid + 1) if sum(1 << (i & 3) for i in live_sdma if i >> 2 == aid) in {0xf, 0x3, 0xc}]

def am_init_sw(pci_dev:PCIDevice) -> SimpleNamespace:
  adev = SimpleNamespace(pci_dev=pci_dev, devfmt=pci_dev.pcibus, device=to_function_name(f"am_{pci_dev.pcibus}"), smi_dev=False, is_booting=True,
                         host=getattr(pci_dev, "host", None) or host_of(), errors={}, fw_descs=[])
  pci_dev.reset_lock()
  adev.pcie_cap = pci_disable_aspm(pci_dev)
  adev.vram, adev.doorbell64, adev.mmio = pci_dev.map_bar(0), pci_dev.map_bar(2, fmt='Q'), pci_dev.map_bar(5, fmt='I')
  assert not adev.mmio[am.mmRCC_IOV_FUNC_IDENTIFIER] & 1, "a VF is not supported"
  am_discovery(adev)
  adev.soc = import_soc(adev.gc_ver)

  # Links of the programs: am_state, vram and mmio
  state = Compiled.link_bufs[to_name(adev.device, "am_state")] = Buffer(adev.host, 8 * 8, options=BufferSpec(nolru=True), preallocate=True)
  for name in ("vram", "mmio"):
    Compiled.link_bufs[to_name(adev.device, f"am_{name}")] = Buffer(adev.host, getattr(adev, name).nbytes,
                                                                     options=BufferSpec(external_ptr=getattr(adev, name).addr, nolru=True))
  cfg_fd, cfg_base = pci_dev.region()
  adev.state = state.host.view(fmt='q')
  for word in range(8): adev.state[word] = {RESET: getenv("AM_RESET", 0) == 1, CFG_FD: cfg_fd.fd, CFG_BASE: cfg_base}.get(word, 0)

  # Memory manager, then the sw of the ip blocks
  adev.mm = MemoryManager(adev, adev.vram_size - adev.reserved_vram_size, boot_size=(3 << 20), pt_t=gmc_pt, va_shifts=[12, 21, 30, 39], va_bits=48,
    first_lv=am.AMDGPU_VM_PDB2, va_base=MemoryManager.va_allocator.base, reserve_ptable=not adev.large_bar,
    palloc_ranges=[(1 << (i + 12), (2 << 20) if i >= 9 else 0x1000) for i in range(9 * (3 - am.AMDGPU_VM_PDB2), -1, -1)])
  for init_sw in INITSW_FUNCS: init_sw(adev)
  return adev

# AM boot process:
# The GPU being passed can be in one of several states: 1. Not initialized. 2. Initialized by amdgpu. 3. Initialized by AM.
# The 1st and 2nd states require a full GPU setup since their states are unknown. The 2nd state also requires a mode1 reset to
# reinitialize all components.
#
# The 3rd state can be set up partially to optimize boot time. In this case, only the GFX and SDMA IPs need to be initialized.
# To enable this, AM uses a separate boot memory that is guaranteed not to be overwritten. This physical memory is utilized for
# all blocks that are initialized only during the initial AM boot.
# To determine if the GPU is in the third state, AM uses regSCRATCH_REG7 as a flag.
# To determine if the previous AM session finalized correctly, AM uses regSCRATCH_REG6 as a flag.
def am_init(pci_dev:PCIDevice) -> SimpleNamespace:
  adev = am_init_sw(pci_dev)
  am_run(adev, am_init_hw)

  # Booting done: the tmr has its size, mappings flush the tlb
  psp_tmr_init(adev)
  adev.mm.on_range_mapped = lambda: am_run(adev, gmc_flush_tlb)
  adev.is_booting = False
  pci_dev.reset_lock(False)
  if DEBUG >= 2: print(f"am {adev.devfmt}: boot done")
  return adev

def am_fini(adev):
  if DEBUG >= 2: print(f"am {adev.devfmt}: Finalizing")
  ih_interrupt_handler(adev)
  am_run(adev, am_fini_hw)

def am_recover(adev, force=False) -> bool:
  if not force and not adev.state[FAULT]: return False
  if DEBUG >= 3: print(f"am {adev.devfmt}: Start recovery")
  ih_interrupt_handler(adev)
  am_run(adev, am_recover_hw)
  if DEBUG >= 3: print(f"am {adev.devfmt}: Recovery complete")
  return True
