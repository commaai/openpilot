# ruff: noqa: F403, F405
import unittest
from tinygrad.helpers import dedup, DEBUG, Context
from tinygrad import UOp, Device
from tinygrad.uop.ops import Ops
from tinygrad.codegen import to_program
from tinygrad.runtime.support.compiler_llvm import LLVMCompiler
from tinygrad.runtime.support.elf import elf_loader
from test.mockgpu.amd.emu import lift, instruction_cache as amd_instruction_cache
from test.device.cpu.emu import decode as x86_decode, lift as x86_lift, instruction_call as x86_instruction_call
from test.device.cpu.emu import instruction_cache as cpu_instruction_cache
from tinygrad.runtime.autogen.amd.rdna3.ins import *
from tinygrad.renderer.amd.dsl import s, v, NULL

def dedup_body(lst:list[UOp]) -> list[UOp]: return dedup([u.body for u in lst])

def get_calls(prg:UOp, name_prefix:str) -> list[UOp]:
  ret = [u for u in prg.src[0].toposort(enter_calls=True) if u.op is Ops.CALL and u.body.src[0].arg.name.startswith(name_prefix)]
  seen:set[UOp] = set()
  for i,u in enumerate(ret):
    if DEBUG >= 3:
      print(f"** emulated {name_prefix} match {i}")
      print("** args "+(", ".join([u.render_uir() for u in u.src_without_body])))
    if u.body not in seen:
      seen.add(u.body)
      if DEBUG >= 3: print(u.body.src[0].render_uir())
      if DEBUG >= 4: print(u.body.src[2].arg)
  return ret

def assert_reuse(prg:UOp|list[UOp], name_prefix:str):
  prgs = prg if isinstance(prg, list) else [prg]
  calls = [call for p in prgs for call in get_calls(p, name_prefix)]
  assert len(calls) > 1
  assert len(dedup_body(calls)) == 1, "found different CALL bodies " + "\n".join(c.render_uir() for c in calls)

def assert_no_reuse(prg:UOp|list[UOp], name_prefix:str):
  prgs = prg if isinstance(prg, list) else [prg]
  calls = [call for p in prgs for call in get_calls(p, name_prefix)]
  assert len(calls) > 1
  assert len(dedup_body(calls)) == len(calls), "found same CALL bodies " + "\n".join(c.render_uir() for c in calls)

# ** AMD emulator CALL cache spec

def get_prg(insts, n_waves:int=1, rsrc2:int=0x19c, scratch_size:int=0) -> UOp:
  renderer = Device["NULL"].renderer
  return to_program(lift(b"".join(x.to_bytes() for x in insts), "rdna3", (1, 1, 1, 32*n_waves, 1, 1, rsrc2, scratch_size), "test_emu"), renderer)

class TestAMDCache(unittest.TestCase):
  def setUp(self): amd_instruction_cache.clear()
  def icache_size(self) -> int: return sum(len(entries) for entries in amd_instruction_cache.values())

  def test_reuse_reg(self):
    prg = get_prg([
      v_mov_b32_e32(v[3], v[4]),
      v_mov_b32_e32(v[5], v[6]),
      s_endpgm()])
    assert_reuse(prg, "v_mov")

  def test_reuse_imm(self):
    prg = get_prg([
      v_mov_b32_e32(v[4], 10),
      v_mov_b32_e32(v[4], 11),
      s_endpgm()])
    assert_reuse(prg, "v_mov")

  def test_reuse_reg_and_imm(self):
    prg = get_prg([
      v_mov_b32_e32(v[4], 10),
      v_mov_b32_e32(v[4], v[3]),
      s_endpgm()])
    assert_reuse(prg, "v_mov")

  def test_instruction_cache_hit(self):
    k1 = [v_mov_b32_e32(v[3], v[4]), s_endpgm()]
    p1 = get_prg(k1)
    n = self.icache_size()
    _ = get_prg(k1)
    self.assertEqual(self.icache_size(), n)
    p2 = get_prg([v_mov_b32_e32(v[5], v[6]), s_endpgm()])
    self.assertEqual(self.icache_size(), n)
    assert_reuse([p1, p2], "v_mov")

  def test_instruction_cache_literal(self):
    p1 = get_prg([v_mov_b32_e32(v[4], 10), s_endpgm()])
    n = self.icache_size()
    p2 = get_prg([
      v_mov_b32_e32(v[3], 0x12345678),
      s_endpgm()])
    self.assertEqual(self.icache_size(), n + 1)
    assert_no_reuse([p1, p2], "v_mov")

  def test_reuse_imm_literal(self):
    p = get_prg([
      v_mov_b32_e32(v[4], 0xdeadbeef),
      v_mov_b32_e32(v[3], 1),
      s_endpgm()])
    assert_no_reuse(p, "v_mov")

  def test_instruction_cache_modifiers(self):
    p1 = get_prg([v_add_f32_e64(v[0], v[1], v[2], neg=1), s_endpgm()])
    n = self.icache_size()
    p2 = get_prg([v_add_f32_e64(v[3], v[4], v[5], neg=1), s_endpgm()])
    self.assertEqual(self.icache_size(), n)
    p3 = get_prg([v_add_f32_e64(v[0], v[1], v[2]), s_endpgm()])
    self.assertEqual(self.icache_size(), n + 1)
    assert_reuse([p1, p2], "v_add")
    assert_no_reuse([p1, p3], "v_add")

  @Context(CHECK_OOB=0)
  def test_false_miss(self):
    p1 = get_prg([global_load_b32(vdst=v[0], addr=v[1:2], saddr=NULL), s_endpgm()])
    n = self.icache_size()
    p2 = get_prg([global_load_b32(vdst=v[0], addr=v[1:2], saddr=NULL, slc=1), s_endpgm()])
    self.assertEqual(self.icache_size(), n + 1)
    sink1, sink2 = get_calls(p1, "global_load")[0].body.src[0], get_calls(p2, "global_load")[0].body.src[0]
    self.assertEqual(sink1.src, sink2.src)
    # these generate different kernels just because of the slc flag, this is an amd emulator limitation
    self.assertNotEqual(sink1.arg.name, sink2.arg.name)
    assert_no_reuse([p1, p2], "global_load")

  def test_reuse_aliasing(self):
    prg = get_prg([
      v_add_f32_e32(v[0], v[0], v[1]),
      v_add_f32_e32(v[5], v[5], v[2]),
      v_add_f32_e32(v[2], v[0], v[1]),
      s_endpgm()])
    self.assertEqual(len(get_calls(prg, "v_add")), 3)
    assert_reuse(prg, "v_add")

  def test_block_and_waves_reuse(self):
    k1 = [
      v_add_f32_e32(v[2], v[0], v[1]),
      v_mul_f32_e32(v[3], v[2], v[0]),
      s_add_u32(s[4], s[2], s[3]),
      s_endpgm()]

    k2 = [
      v_add_f32_e32(v[10], v[5], v[2]),
      v_mul_f32_e32(v[1], v[10], v[5]),
      s_add_u32(s[9], s[7], s[4]),
      s_endpgm()]

    for n_waves in (1, 2):
      p1, p2 = get_prg(k1, n_waves=n_waves), get_prg(k2, n_waves=n_waves)
      assert_reuse([p1, p2], "emu_block")
      assert_reuse([p1, p2], "emu_waves")

  def test_register_rename_method_cache(self):
    k1 = [v_add_f32_e32(v[2], v[0], v[1]), s_endpgm()]
    k2 = [v_add_f32_e32(v[3], v[0], v[1]), s_endpgm()]
    assert get_prg(k1) is not get_prg(k2)

  def test_diamond_cfg_block_reuse(self):
    # two branches at different PCs with the same instruction stream on different registers share emu_block and emu_waves
    prg = get_prg([
      s_cmp_eq_u32(s[4], 0),
      s_cbranch_scc0(simm16=3),
      v_add_f32_e32(v[2], v[0], v[1]),
      v_mul_f32_e32(v[3], v[2], v[0]),
      s_branch(simm16=3),
      v_add_f32_e32(v[10], v[5], v[2]),
      v_mul_f32_e32(v[1], v[10], v[5]),
      s_branch(simm16=0),
      s_endpgm()], n_waves=2)
    blocks, waves = get_calls(prg, "emu_block"), get_calls(prg, "emu_waves")
    self.assertEqual(len(waves), 4)
    self.assertEqual(len(dedup_body(waves)), 3)
    self.assertEqual(len(dedup_body(blocks)), 3)

  def test_reuse_order_independent(self):
    k1 = [
      v_mov_b32_e32(v[3], v[4]),
      v_mov_b32_e32(v[4], 10),
      s_endpgm()]

    k2 = [
      v_mov_b32_e32(v[4], 10),
      v_mov_b32_e32(v[3], v[4]),
      s_endpgm()]

    p1, p2 = get_prg(k1), get_prg(k2)
    assert_reuse([p1, p2], "v_mov")

  def test_reuse_different_operand_shape(self):
    prg = get_prg([
      v_mov_b32_e32(v[0], s[4]),
      v_mov_b32_e32(v[1], 10),
      v_mov_b32_e32(v[2], 0x12345678),
      v_mov_b32_e32(v[3], NULL),
      s_add_u32(s[0], s[0], s[1]),
      s_add_u32(s[2], s[0], 10),
      s_endpgm()])
    # sgpr operands are indexed differently in the AMD emulator
    # VGPR mov is (32,) = (32,). SGPR mov is (32,) = (1,) broadcasted
    self.assertEqual(len(dedup_body(get_calls(prg, "v_mov"))), 2)
    assert_reuse(prg, "s_add")

  # complex instruction bodies still get reused
  def test_reuse_ds_swizzle_and_permute(self):
    prg = get_prg([
      ds_swizzle_b32(vdst=v[0], addr=v[1], offset0=0x1f, offset1=0x04),
      ds_swizzle_b32(vdst=v[2], addr=v[3], offset0=0x10, offset1=0x80),
      ds_bpermute_b32(vdst=v[4], addr=v[5], data0=v[6], offset0=0),
      ds_bpermute_b32(vdst=v[7], addr=v[8], data0=v[9], offset0=16),
      ds_permute_b32(vdst=v[10], addr=v[11], data0=v[12], offset0=0),
      ds_permute_b32(vdst=v[13], addr=v[14], data0=v[15], offset0=16),
      s_endpgm()])
    for prefix in ("ds_swizzle", "ds_bpermute", "ds_permute"): assert_reuse(prg, prefix)
    self.assertEqual(self.icache_size(), 4)

  @Context(CHECK_OOB=0)
  def test_reuse_mem_ops(self):
    prg = get_prg([
      ds_load_b128(vdst=v[0:3], addr=v[4], offset0=0),
      ds_load_b128(vdst=v[8:11], addr=v[12], offset0=16),
      global_load_b128(vdst=v[16:19], addr=v[20], saddr=s[0:1], offset=0),
      global_load_b128(vdst=v[24:27], addr=v[28], saddr=s[2:3], offset=32),
      global_store_b32(addr=v[20], data=v[0], saddr=s[0:1], offset=0),
      global_store_b32(addr=v[28], data=v[8], saddr=s[2:3], offset=16),
      scratch_load_b32(vdst=v[30], addr=v[31], saddr=NULL, offset=0, sve=1),
      scratch_load_b32(vdst=v[32], addr=v[33], saddr=NULL, offset=16, sve=1),
      scratch_store_b32(addr=v[31], data=v[30], saddr=NULL, offset=0, sve=1),
      scratch_store_b32(addr=v[33], data=v[32], saddr=NULL, offset=16, sve=1),
      s_endpgm()])
    for prefix in ("ds_load_b128", "global_load_b128", "global_store_b32", "scratch_load_b32", "scratch_store_b32"):
      assert_reuse(prg, prefix)

  @Context(CHECK_OOB=0)
  def test_different_mem_size(self):
    insts = [ds_load_b32(vdst=v[0], addr=v[1]), scratch_load_b32(vdst=v[2], addr=v[3], saddr=NULL, sve=1), s_endpgm()]
    p1 = get_prg(insts, n_waves=2, rsrc2=0x819c, scratch_size=16)
    p2 = get_prg(insts, n_waves=2, rsrc2=0x819c, scratch_size=32)
    assert_reuse([p1, p2], "emu_block")
    for prefix in ("ds_load", "scratch_load"): assert_reuse([p1, p2], prefix)

  @Context(CHECK_OOB=0)
  def test_reuse_vopd_and_wmma(self):
    prg = get_prg([
      VOPD(VOPDOp.V_DUAL_MUL_F32, VOPDOp.V_DUAL_MUL_F32, vdstx=v[0], vdsty=v[1], srcx0=v[2], vsrcx1=v[3], srcy0=v[4], vsrcy1=v[5]),
      VOPD(VOPDOp.V_DUAL_MUL_F32, VOPDOp.V_DUAL_MUL_F32, vdstx=v[6], vdsty=v[7], srcx0=v[8], vsrcx1=v[9], srcy0=v[10], vsrcy1=v[11]),
      v_wmma_f32_16x16x16_f16(v[16:23], v[24:31], v[32:39], v[40:47]),
      v_wmma_f32_16x16x16_f16(v[48:55], v[56:63], v[64:71], v[72:79]),
      s_endpgm()])
    for prefix in ("v_dual_mul", "v_wmma"): assert_reuse(prg, prefix)

  def test_instruction_cache_different_regs(self):
    _ = get_prg([
      v_perm_b32(v[0], v[1], v[2], v[3]),
      v_mov_b32_e32(v[4], v[5]),
      v_cndmask_b32_e32(v[6], v[7], v[8]),
      v_fma_mixlo_f16(v[9], v[10], v[11], v[12]),
      s_endpgm()])
    n = self.icache_size()
    _ = get_prg([
      v_perm_b32(v[13], v[14], v[15], v[16]),
      v_mov_b32_e32(v[17], v[18]),
      v_cndmask_b32_e32(v[19], v[20], v[21]),
      v_fma_mixlo_f16(v[22], v[23], v[24], v[25]),
      s_endpgm()])
    self.assertEqual(self.icache_size(), n)

  @Context(CHECK_OOB=0)
  def test_instruction_cache_different_imms(self):
    get_prg([
      v_mov_b32_e32(v[0], 0x11111111),
      v_perm_b32(v[1], v[2], v[3], 0x05040100),
      global_load_b128(vdst=v[4:7], addr=v[8], saddr=s[0:1], offset=0),
      ds_load_b128(vdst=v[12:15], addr=v[16], offset0=0),
      s_endpgm()])
    n = self.icache_size()
    get_prg([
      v_mov_b32_e32(v[20], 0x22222222),
      v_perm_b32(v[21], v[22], v[23], 0x07060302),
      global_load_b128(vdst=v[24:27], addr=v[28], saddr=s[2:3], offset=16),
      ds_load_b128(vdst=v[32:35], addr=v[36], offset0=16),
      s_endpgm()])
    self.assertEqual(self.icache_size(), n)

  @Context(CHECK_OOB=0)
  def test_instruction_cache_ds_and_wmma(self):
    get_prg([
      ds_swizzle_b32(vdst=v[0], addr=v[1], offset0=0x1f, offset1=0x04),
      ds_bpermute_b32(vdst=v[2], addr=v[3], data0=v[4], offset0=0),
      scratch_load_b32(vdst=v[5], addr=v[6], saddr=NULL, offset=0, sve=1),
      v_wmma_f32_16x16x16_f16(v[16:23], v[24:31], v[32:39], v[40:47]),
      s_endpgm()])
    n = self.icache_size()
    get_prg([
      ds_swizzle_b32(vdst=v[8], addr=v[9], offset0=0x10, offset1=0x80),
      ds_bpermute_b32(vdst=v[10], addr=v[11], data0=v[12], offset0=16),
      scratch_load_b32(vdst=v[13], addr=v[14], saddr=NULL, offset=16, sve=1),
      v_wmma_f32_16x16x16_f16(v[48:55], v[56:63], v[64:71], v[72:79]),
      s_endpgm()])
    self.assertEqual(self.icache_size(), n)

# ** X86 CPU emulator reuse spec

def x86_asm(instructions:list[str]) -> bytes:
  src = "\n".join([".intel_syntax noprefix", ".text", *instructions, ""])
  escaped = src.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\0A")
  obj = LLVMCompiler("x86_64", "x86-64", "").compile(f'module asm "{escaped}"')
  return next(section.content for section in elf_loader(obj)[1] if section.name == ".text")

@Context(CHECK_OOB=0)
def get_cpu_prg(instructions:list[str]) -> UOp:
  return to_program(x86_lift(x86_decode(x86_asm(instructions)), 0, "test_cpu_emu"), Device["NULL"].renderer)

class TestCPUCache(unittest.TestCase):
  def setUp(self): cpu_instruction_cache.clear()

  def test_reuse_reg(self):
    prg = get_cpu_prg([
      "mov rbx, rax",
      "mov rdx, rcx",
      "ret"])
    assert_reuse(prg, "x86_mov")
    lowered = [x86_instruction_call(call)[0] for call in x86_decode(x86_asm(["mov rbx, rax", "mov rdx, rcx"]))]
    self.assertEqual([[u.vmin for u in call.src[1:] if u.op in (Ops.CONST, Ops.CAST)] for call in lowered], [[3,0], [2,1]])

  def test_reuse_load_regs_and_disp(self):
    prg = get_cpu_prg([
      "mov rax, qword ptr [rdi]",
      "mov rdx, qword ptr [rdi + 0x10]",
      "ret"])
    assert_reuse(prg, "x86_mov")

  def test_reuse_imm(self):
    prg = get_cpu_prg([
      "mov eax, 1",
      "mov eax, 2",
      "ret"])
    assert_reuse(prg, "x86_mov")

  def test_reuse_address_registers(self):
    prg = get_cpu_prg([
      "mov rax, qword ptr [rdi + rsi*4 + 0x10]",
      "mov rdx, qword ptr [rdi + rdx*4 + 0x20]",
      "ret"])
    assert_reuse(prg, "x86_mov")

  def test_instruction_cache_hit(self):
    instructions = ["mov rbx, rax", "ret"]
    p1 = get_cpu_prg(instructions)
    n = len(cpu_instruction_cache)
    _ = get_cpu_prg(instructions)
    self.assertEqual(len(cpu_instruction_cache), n)
    p2 = get_cpu_prg(["mov rdx, rcx", "ret"])
    self.assertEqual(len(cpu_instruction_cache), n)
    assert_reuse([p1, p2], "x86_mov")

  def test_different_widths_do_not_share(self):
    prg = get_cpu_prg([
      "mov eax, ebx",
      "mov rax, rbx",
      "ret"])
    assert_no_reuse(prg, "x86_mov")

  def test_reuse_order_independent(self):
    p1 = get_cpu_prg(["mov rbx, rax", "mov rdx, rcx", "ret"])
    p2 = get_cpu_prg(["mov rdx, rcx", "mov rbx, rax", "ret"])
    assert_reuse([p1, p2], "x86_mov")

  def test_register_rename_block_reuse(self):
    p1 = get_cpu_prg(["mov rbx, rax", "add rax, rbx", "ret"])
    p2 = get_cpu_prg(["mov rdx, rcx", "add rcx, rdx", "ret"])
    assert_reuse([p1, p2], "emu_waves")

if __name__ == "__main__":
  unittest.main()
