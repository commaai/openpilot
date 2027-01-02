"""Small x86-64 emulator: Capstone -> CALL(NATIVE) -> UOp instruction bodies -> CPU kernels.

This is a functional emulator for leaf functions, not a system emulator. Instructions and control flow are lifted to
UOps and compiled by tinygrad's CPU/LLVM backend using the same instruction/block/CFG helpers as the AMD emulator.
"""
import ctypes, functools, itertools, re
from capstone import Cs, CsInsn, CS_ARCH_X86, CS_MODE_64
from capstone import x86 as cs_x86

from tinygrad.codegen import to_program, to_program_config
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.helpers import Context, DEV
from tinygrad.engine.realize import run_linear
from tinygrad.uop.ops import UOp, KernelInfo, Ops, graph_rewrite
from test.mockgpu.lifter import CFGRegion, emit_instruction, emit_block, cfg_regions, emu_loop_active, pm_post_lift

REGS = UOp.param(-1, dtypes.uint64, 16, name="regs")
XMM = UOp.param(-1, dtypes.uint64, 256, name="xmm")  # 32 vector registers, up to 64 bytes each
FLAGS = UOp.param(-1, dtypes.uint64, 6, name="flags")
VMEM = UOp.param(-1, dtypes.uint8, 1 << 48, name="vmem")
MASKS = UOp.param(-1, dtypes.uint64, 8, name="masks")
STATE = (REGS, XMM, FLAGS, VMEM, MASKS)
GPR_NAMES = ("rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15")
CF, PF, AF, ZF, SF, OF = range(6)

# Capstone register ID -> (GPR slot, byte width, is_high_byte). 32-bit writes zero the upper half; narrower writes merge.
_ALIASES = {
  "rax": ("rax", "eax", "ax", "al", "ah"), "rcx": ("rcx", "ecx", "cx", "cl", "ch"),
  "rdx": ("rdx", "edx", "dx", "dl", "dh"), "rbx": ("rbx", "ebx", "bx", "bl", "bh"),
  "rsp": ("rsp", "esp", "sp", "spl"), "rbp": ("rbp", "ebp", "bp", "bpl"),
  "rsi": ("rsi", "esi", "si", "sil"), "rdi": ("rdi", "edi", "di", "dil"),
  **{f"r{i}": (f"r{i}", f"r{i}d", f"r{i}w", f"r{i}b") for i in range(8, 16)},
}
REG_INFO = {}
for _slot, _name in enumerate(GPR_NAMES):
  for _alias in _ALIASES[_name]:
    _width = 8 if _alias == _name else 4 if _alias.startswith("e") or _alias.endswith("d") else 1 if _alias[-1] in "blh" else 2
    REG_INFO[getattr(cs_x86, f"X86_REG_{_alias.upper()}")] = (_slot, _width, _alias in ("ah", "ch", "dh", "bh"))

UINT_DT = {1: dtypes.uint8, 2: dtypes.uint16, 4: dtypes.uint32, 8: dtypes.uint64}
SINT_DT = {1: dtypes.int8, 2: dtypes.int16, 4: dtypes.int32, 8: dtypes.int64}

def _c(v:int, dt=dtypes.uint64) -> UOp: return UOp.const(v, dt)
def _mask(size:int) -> int: return (1 << (size * 8)) - 1
def _bool(v:UOp) -> UOp: return v if v.dtype == dtypes.bool else v.ne(_c(0, v.dtype))

def _half_to_float(value:UOp) -> UOp:
  """Convert raw IEEE binary16 bits to raw binary32 bits without host compiler-rt calls."""
  value = value.cast(dtypes.uint32)
  c = functools.partial(_c, dt=dtypes.uint32)
  sign, exponent, mantissa = (value & c(0x8000)) << c(16), (value >> c(10)) & c(0x1f), value & c(0x3ff)
  normal = sign | ((exponent + c(112)) << c(23)) | (mantissa << c(13))
  special = sign | c(0x7f800000) | (mantissa << c(13))
  subnormal = (mantissa.cast(dtypes.float32) * UOp.const(2**-24, dtypes.float32)).bitcast(dtypes.uint32) | sign
  return exponent.eq(c(0)).where(mantissa.eq(c(0)).where(sign, subnormal), exponent.eq(c(0x1f)).where(special, normal))

def _float_to_half(value:UOp, rounding:int=0) -> UOp:
  """Convert raw binary32 bits to binary16, including subnormals and the four x86 rounding modes."""
  value = value.cast(dtypes.uint32)
  c = functools.partial(_c, dt=dtypes.uint32)
  sign, exponent, mantissa = (value >> c(16)) & c(0x8000), (value >> c(23)) & c(0xff), value & c(0x7fffff)
  remainder = mantissa & c(0x1fff)
  normal = sign | ((exponent - c(112)) << c(10)) | (mantissa >> c(13))
  shift = c(126) - exponent
  shift = (shift < c(26)).where(shift, c(25))
  significand = mantissa | exponent.ne(c(0)).where(c(0x800000), c(0))
  subnormal = sign | (significand >> shift)
  sub_remainder = significand & ((c(1) << shift) - c(1))
  sub_halfway = c(1) << (shift - c(1))
  base = (exponent < c(113)).where(subnormal, normal)
  rem = (exponent < c(113)).where(sub_remainder, remainder)
  halfway = (exponent < c(113)).where(sub_halfway, c(0x1000))
  nearest = (rem > halfway) | (rem.eq(halfway) & (base & c(1)).ne(c(0)))
  directed = rem.ne(c(0)) & (sign.ne(c(0)) if rounding == 1 else sign.eq(c(0)))
  increment = nearest if rounding in (0, 4) else directed if rounding in (1, 2) else UOp.const(False)
  rounded = base + increment.cast(dtypes.uint32)
  inf, max_finite = sign | c(0x7c00), sign | c(0x7bff)
  if rounding in (0, 4): overflow = inf
  elif rounding == 3: overflow = max_finite
  else: overflow = (sign.eq(c(0)) if rounding == 2 else sign.ne(c(0))).where(inf, max_finite)
  special = mantissa.eq(c(0)).where(inf, sign | c(0x7e00) | (mantissa >> c(13)))
  return exponent.eq(c(0xff)).where(special, (exponent > c(142)).where(overflow, rounded)).cast(dtypes.uint16)

@functools.cache
def _decoder():
  md = Cs(CS_ARCH_X86, CS_MODE_64)
  md.detail = True
  return md

def decode(code:bytes, base:int=0) -> list[UOp]:
  """Decode every instruction to CALL(NATIVE(CsInsn), register/XMM/flag/memory state)."""
  return [UOp.native(insn).call(*STATE) for insn in _decoder().disasm(code, base)]

instruction_cache:dict[tuple, tuple[UOp, UOp|None, dict[UOp, tuple]]] = {}
dispatch_cache:dict[tuple, UOp] = {}

DYNAMIC_IMM = {"mov", "movabs", "add", "sub", "and", "or", "xor", "cmp", "imul", "shl", "shr", "sar"}

def _mem_token(mem) -> tuple: return mem.base, mem.index, mem.scale, mem.disp, mem.segment

def _operand_token(op) -> tuple:
  if op.type == cs_x86.X86_OP_REG: return op.type, op.reg, op.size
  if op.type == cs_x86.X86_OP_IMM: return op.type, op.imm, op.size
  if op.type == cs_x86.X86_OP_MEM: return op.type, op.size, _mem_token(op.mem)
  return op.type, op.size

def _operand_index(insn:CsInsn, op) -> int:
  operands = insn.operands
  for i,candidate in enumerate(operands):
    if candidate is op: return i
  token = _operand_token(op)
  return next(i for i,candidate in enumerate(operands) if _operand_token(candidate) == token)

def _register_shape(insn:CsInsn, reg:int) -> tuple:
  if reg in REG_INFO:
    _, width, high = REG_INFO[reg]
    return "gpr", width, high
  name = insn.reg_name(reg)
  return ("reg", name[0]) if name.startswith(("xmm", "ymm", "zmm")) else ("reg", name)

def _operand_shape(insn:CsInsn, op) -> tuple:
  if op.type == cs_x86.X86_OP_REG: return ("reg", *_register_shape(insn, op.reg))
  if op.type == cs_x86.X86_OP_IMM:
    dynamic = insn.mnemonic in DYNAMIC_IMM or insn.mnemonic.startswith("j")
    return "imm", op.size, None if dynamic else op.imm & _mask(op.size)
  if op.type == cs_x86.X86_OP_MEM:
    base = None if not op.mem.base else "rip" if op.mem.base == cs_x86.X86_REG_RIP else _register_shape(insn, op.mem.base)
    index = None if not op.mem.index else _register_shape(insn, op.mem.index)
    return "mem", op.size, base, index, op.mem.scale if op.mem.index else 0, op.mem.segment
  return op.type, op.size

def _shape_name(shape) -> str:
  kind = shape[0]
  if kind == "reg": return f"r{shape[2]}" + ("h" if shape[3] else "") if shape[1] == "gpr" else str(shape[2])
  if kind == "imm": return f"i{shape[1]}" + ("" if shape[2] is None else f"_{shape[2]:x}")
  if kind == "mem":
    def reg_name(reg) -> str:
      if reg is None: return "0"
      if isinstance(reg, str): return reg
      return "b" if reg[0] == "gpr" else str(reg[1])
    return f"m{shape[1]}_{reg_name(shape[2])}_{reg_name(shape[3])}_{shape[4]}_{shape[5]}"
  return "_".join(map(str, shape))

def _semantic_encoding(insn:CsInsn) -> tuple[tuple, str]:
  shapes = tuple(_operand_shape(insn, op) for op in insn.operands)
  decorators = tuple(re.findall(r"\{[^}]+\}", insn.op_str))
  key = (insn.mnemonic, shapes, decorators)
  suffix = "_".join([*map(_shape_name, shapes), *(re.sub(r"[^a-zA-Z0-9_]", "", x) for x in decorators)])
  return key, f"x86_{insn.mnemonic}" + (f"_{suffix}" if suffix else "")

def _dynamic_value(insn:CsInsn, kind:tuple) -> int:
  if kind[0] == "imm": return next(op.imm for op in insn.operands if op.type == cs_x86.X86_OP_IMM) & _mask(8)
  mem_idx = kind[1] if len(kind) > 1 else next(i for i,op in enumerate(insn.operands) if op.type == cs_x86.X86_OP_MEM)
  op = insn.operands[mem_idx]
  if kind[0] == "reg": return REG_INFO[op.reg][0]
  if kind[0] == "xmm": return int(insn.reg_name(op.reg).removeprefix("xmm").removeprefix("ymm").removeprefix("zmm"))
  if kind[0] in ("base", "index"): return REG_INFO[getattr(op.mem, kind[0])][0]
  mem = op.mem
  if kind[0] == "rip": return insn.address + insn.size + mem.disp
  if kind[0] == "disp": return (mem.disp if insn.disp_size else 0) & _mask(8)
  raise RuntimeError(f"unknown dynamic x86 field {kind}")

def instruction_call(call:UOp) -> tuple[UOp, UOp|None]:
  """Lower a decoded CALL(NATIVE), reusing bodies and supplying encoded fields as constants at each call site."""
  insn = call.body.arg.code
  key, name = _semantic_encoding(insn)
  if (cached:=instruction_cache.get(key)) is None:
    compiler = _Instruction(insn)
    body = compiler.compile()
    cached = emit_instruction(UOp.sink(body).replace(arg=KernelInfo(name))), compiler.branch_cond, compiler.dynamic
    instruction_cache[key] = cached
  lowered, branch_cond, dynamic = cached
  values = {param:_c(_dynamic_value(insn, kind)) for param,kind in dynamic.items()}
  return lowered.replace(src=(lowered.body, *(values.get(b, b) for b in lowered.src[1:]))), \
    branch_cond.substitute(values) if branch_cond is not None else None

class _Instruction:
  def __init__(self, insn:CsInsn):
    self.insn = insn
    self.stores:list[UOp] = []
    self.branch_cond:UOp|None = None
    self.dynamic:dict[UOp, tuple] = {}

  def _dynamic(self, kind:tuple) -> UOp:
    for param,existing in self.dynamic.items():
      if existing == kind: return param
    vmax = 31 if kind[0] == "xmm" else len(GPR_NAMES)-1 if kind[0] in ("reg", "base", "index") else dtypes.uint64.max
    param = UOp.variable(f"{kind[0]}_{len(self.dynamic)}", 0, vmax, dtypes.uint64)
    self.dynamic[param] = kind
    return param

  def compile(self) -> UOp:
    m = self.insn.mnemonic
    if m in ("ret", "jmp"): return UOp.sink()
    if m in ("jge", "jne"):
      self.branch_cond = self._condition("ge" if m == "jge" else "ne")
      return UOp.sink()
    if m in ("mov", "movabs"): self._mov()
    elif m == "lea": self._write_operand(self.insn.operands[0], self._address(self.insn.operands[1].mem))
    elif m in ("movzx", "movsx", "movsxd"): self._extend(m != "movzx")
    elif m in ("add", "sub", "and", "or", "xor", "cmp"): self._binary(m)
    elif m == "imul": self._imul()
    elif m in ("shl", "shr", "sar"): self._shift(m)
    elif m in ("idiv", "div"): self._div(m == "idiv")
    elif m == "cmovne": self._cmov("ne")
    elif m in ("sete", "setl", "setb", "setne"): self._setcc(m[3:])
    elif m in ("vmovss", "vmovsd"): self._move_xmm(m)
    elif m in ("vaddss", "vaddsd", "vsubss", "vsubsd", "vmulss", "vmulsd", "vdivss", "vdivsd"): self._binary_xmm(m)
    elif m == "vmovups": self._move_vector(m)
    elif m == "vinsertps": self._insert_ps(m)
    elif m in ("vpinsrw", "vpinsrd"): self._insert_int(m)
    elif m in ("vpextrw", "vpextrd"): self._extract_int(m)
    elif m in ("vblendvps", "vblendvpd"): self._blend_variable(m)
    elif m in ("vsqrtss", "vsqrtsd"): self._sqrt_vector(m)
    elif m in ("vroundss", "vroundsd"): self._round_vector(m)
    elif m == "vpsrldq": self._shift_bytes(m)
    elif m in ("vcvtph2ps", "vcvtps2ph", "vcvtsi2ss", "vcvtsi2sd", "vcvttss2si", "vcvttsd2si", "vcvtss2sd", "vcvtsd2ss"): self._convert(m)
    elif m in ("vmovd", "vmovq"): self._move_between_gpr_xmm(m)
    elif m in ("vcmpltss", "vcmpltsd", "vcmpneqss", "vcmpneqsd", "vcmpeqss", "vcmpeqsd"): self._compare_vector_mask(m)
    else: raise NotImplementedError(f"{self.insn.address:#x}: {self.insn.mnemonic} {self.insn.op_str}")
    return UOp.sink(*self.stores)

  def _read_gpr(self, reg:int, size:int|None=None, kind:tuple|None=None) -> UOp:
    slot, width, high = REG_INFO[reg]
    value = REGS.index(self._dynamic(kind) if kind is not None else _c(slot)).load()
    if high: value = value >> _c(8)
    dt = UINT_DT[width if size is None else size]
    return value.cast(dt)

  def _write_gpr(self, reg:int, value:UOp, kind:tuple|None=None) -> None:
    slot, width, high = REG_INFO[reg]
    index = REGS.index(self._dynamic(kind) if kind is not None else _c(slot))
    if high:
      old = index.load()
      value = (old & _c(~0xff00 & _mask(8))) | ((value.cast(dtypes.uint64) & _c(0xff)) << _c(8))
    elif width == 4: value = value.cast(dtypes.uint32).cast(dtypes.uint64)  # x86-64 zero-extends every 32-bit GPR write
    elif width < 8:
      old = index.load()
      value = (old & _c(~_mask(width) & _mask(8))) | (value.cast(dtypes.uint64) & _c(_mask(width)))
    self.stores.append(index.store(value.cast(dtypes.uint64)))

  def _address(self, mem) -> UOp:
    idx = next(i for i,op in enumerate(self.insn.operands) if op.type == cs_x86.X86_OP_MEM and _mem_token(op.mem) == _mem_token(mem))
    if mem.base == cs_x86.X86_REG_RIP: return self._dynamic(("rip", idx))
    address = self._read_gpr(mem.base, 8, ("base", idx)).cast(dtypes.uint64) if mem.base else _c(0)
    if mem.index: address = address + self._read_gpr(mem.index, 8, ("index", idx)).cast(dtypes.uint64) * _c(mem.scale)
    return address + self._dynamic(("disp", idx))

  def _load(self, address:UOp, size:int) -> UOp:
    dt = UINT_DT[size]
    value = _c(0, dt)
    for i in range(size):
      byte = VMEM.index(address + _c(i)).load().cast(dt)
      value = value | (byte << _c(i * 8, dt)) if i else byte
    return value

  def _store(self, address:UOp, value:UOp, size:int) -> None:
    value = value.cast(dtypes.uint64)
    for i in range(size):
      byte = (value >> _c(i * 8)) & _c(0xff)
      self.stores.append(VMEM.index(address + _c(i)).store(byte.cast(dtypes.uint8)))

  def _read_operand(self, op, size:int|None=None) -> UOp:
    size = op.size if size is None else size
    if op.type == cs_x86.X86_OP_REG: return self._read_gpr(op.reg, size, ("reg", _operand_index(self.insn, op)))
    if op.type == cs_x86.X86_OP_IMM:
      if self.insn.mnemonic in DYNAMIC_IMM: return self._dynamic(("imm",)).cast(UINT_DT[size])
      return _c(op.imm & _mask(size), UINT_DT[size])
    if op.type == cs_x86.X86_OP_MEM: return self._load(self._address(op.mem), size)
    raise NotImplementedError(f"operand type {op.type} in {self.insn.mnemonic} {self.insn.op_str}")

  def _write_operand(self, op, value:UOp) -> None:
    if op.type == cs_x86.X86_OP_REG: self._write_gpr(op.reg, value, ("reg", _operand_index(self.insn, op)))
    elif op.type == cs_x86.X86_OP_MEM: self._store(self._address(op.mem), value, op.size)
    else: raise NotImplementedError(f"destination type {op.type} in {self.insn.mnemonic} {self.insn.op_str}")

  def _mov(self) -> None:
    dst, src = self.insn.operands
    self._write_operand(dst, self._read_operand(src, dst.size))

  def _extend(self, signed:bool) -> None:
    dst, src = self.insn.operands
    value = self._read_operand(src)
    value = value.cast(SINT_DT[src.size] if signed else UINT_DT[src.size]).cast(UINT_DT[dst.size])
    self._write_operand(dst, value)

  def _flag(self, flag:int) -> UOp: return FLAGS.index(_c(flag)).load().ne(_c(0))
  def _set_flag(self, flag:int, value:UOp, cond:UOp|None=None) -> None:
    value = _bool(value)
    if cond is not None: value = cond.where(value, self._flag(flag))
    self.stores.append(FLAGS.index(_c(flag)).store(value.cast(dtypes.uint64)))

  def _common_flags(self, result:UOp, size:int, cond:UOp|None=None) -> None:
    low = result.cast(dtypes.uint8)
    parity = _c(0, dtypes.uint8)
    for i in range(8): parity = parity ^ ((low >> _c(i, dtypes.uint8)) & _c(1, dtypes.uint8))
    self._set_flag(PF, parity.eq(_c(0, dtypes.uint8)), cond)
    self._set_flag(ZF, result.eq(_c(0, result.dtype)), cond)
    self._set_flag(SF, (result & _c(1 << (size * 8 - 1), result.dtype)).ne(_c(0, result.dtype)), cond)

  def _binary(self, m:str) -> None:
    dst, src = self.insn.operands
    a, b = self._read_operand(dst), self._read_operand(src, dst.size)
    if m in ("adc", "sbb"): b = b + self._flag(CF).cast(b.dtype)
    if m in ("add", "adc"): result = a + b
    elif m in ("sub", "sbb", "cmp"): result = a - b
    elif m in ("and", "test"): result = a & b
    elif m == "or": result = a | b
    else: result = a ^ b
    result = result.cast(a.dtype)
    self._common_flags(result, dst.size)
    sign = _c(1 << (dst.size * 8 - 1), a.dtype)
    if m in ("add", "adc", "sub", "sbb", "cmp"):
      self._set_flag(AF, ((a ^ b ^ result) & _c(0x10, a.dtype)).ne(_c(0, a.dtype)))
      if m in ("add", "adc"):
        self._set_flag(CF, result < a if m == "add" else (result <= a) & b.ne(_c(0, b.dtype)))
        self._set_flag(OF, ((a ^ result) & (b ^ result) & sign).ne(_c(0, a.dtype)))
      else:
        self._set_flag(CF, a < b)
        self._set_flag(OF, ((a ^ b) & (a ^ result) & sign).ne(_c(0, a.dtype)))
    else:
      self._set_flag(CF, _c(0, dtypes.bool))
      self._set_flag(OF, _c(0, dtypes.bool))
      self._set_flag(AF, _c(0, dtypes.bool))
    if m not in ("cmp", "test"): self._write_operand(dst, result)

  def _imul(self) -> None:
    ops = self.insn.operands
    dst = ops[0]
    src1, src2 = (dst, ops[1]) if len(ops) == 2 else (ops[1], ops[2])
    a, b = self._read_operand(src1, dst.size), self._read_operand(src2, dst.size)
    result = (a * b).cast(a.dtype)
    self._write_operand(dst, result)
    if dst.size < 8:
      wide = a.cast(SINT_DT[dst.size]).cast(dtypes.int64) * b.cast(SINT_DT[dst.size]).cast(dtypes.int64)
      overflow = wide.ne(result.cast(SINT_DT[dst.size]).cast(dtypes.int64))
    else:
      # Unsigned 128-bit high half in 32-bit limbs, then adjust for two signed inputs.
      a0, a1 = a.cast(dtypes.uint32).cast(dtypes.uint64), (a >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
      b0, b1 = b.cast(dtypes.uint32).cast(dtypes.uint64), (b >> _c(32)).cast(dtypes.uint32).cast(dtypes.uint64)
      p00, p01, p10, p11 = a0*b0, a0*b1, a1*b0, a1*b1
      middle = (p00 >> _c(32)) + (p01 & _c(0xffffffff)) + (p10 & _c(0xffffffff))
      high = p11 + (p01 >> _c(32)) + (p10 >> _c(32)) + (middle >> _c(32))
      sign = _c(1 << 63)
      high = high - (a & sign).ne(_c(0)).where(b, _c(0)) - (b & sign).ne(_c(0)).where(a, _c(0))
      overflow = high.ne(result.cast(SINT_DT[8]).__rshift__(_c(63, SINT_DT[8])).cast(dtypes.uint64))
    self._set_flag(CF, overflow)
    self._set_flag(OF, overflow)

  def _shift(self, m:str) -> None:
    dst = self.insn.operands[0]
    old = self._read_operand(dst)
    count = _c(1, dtypes.uint32) if len(self.insn.operands) == 1 else self._read_operand(self.insn.operands[1]).cast(dtypes.uint32)
    count = count & _c(0x3f if dst.size == 8 else 0x1f, dtypes.uint32)
    count = count.cast(old.dtype)
    if m in ("shl", "sal"): result = old << count
    elif m == "shr": result = old >> count
    else: result = (old.cast(SINT_DT[dst.size]) >> count.cast(SINT_DT[dst.size])).cast(old.dtype)
    result = result.cast(old.dtype)
    active = count.ne(_c(0, old.dtype))
    self._write_operand(dst, active.where(result, old))
    self._common_flags(result, dst.size, active)
    safe_count = count.maximum(_c(1, old.dtype))
    shifted_out = (old >> (safe_count - _c(1, old.dtype))) & _c(1, old.dtype) if m in ("shr", "sar") else \
                  (old >> (_c(dst.size * 8, old.dtype) - safe_count)) & _c(1, old.dtype)
    cf = shifted_out.ne(_c(0, old.dtype))
    self._set_flag(CF, cf, active)
    sign = _c(1 << (dst.size * 8 - 1), old.dtype)
    of = (old & sign).ne(_c(0, old.dtype)) if m == "shr" else \
      ((result & sign).ne(_c(0, old.dtype)) ^ cf) if m in ("shl", "sal") else _c(0, dtypes.bool)
    self._set_flag(OF, count.eq(_c(1, old.dtype)) & of, active)
    self._set_flag(AF, _c(0, dtypes.bool), active)

  def _unsigned_div_128(self, hi:UOp, lo:UOp, divisor:UOp) -> tuple[UOp, UOp]:
    quotient, remainder = _c(0), _c(0)
    for i in reversed(range(128)):
      bit = ((hi if i >= 64 else lo) >> _c(i % 64)) & _c(1)
      carry = remainder >> _c(63)
      shifted = (remainder << _c(1)) | bit
      subtract = carry.ne(_c(0)) | (shifted >= divisor)
      remainder = subtract.where(shifted - divisor, shifted)
      if i < 64: quotient = quotient | (subtract.cast(dtypes.uint64) << _c(i))
    return quotient, remainder

  def _div(self, signed:bool) -> None:
    op, size = self.insn.operands[0], self.insn.operands[0].size
    divisor = self._read_operand(op)
    if size == 8:
      hi, lo = self._read_gpr(cs_x86.X86_REG_RDX), self._read_gpr(cs_x86.X86_REG_RAX)
      if signed:
        sign = _c(1 << 63)
        negative = (hi & sign).ne(_c(0))
        divisor_negative = (divisor & sign).ne(_c(0))
        abs_lo = negative.where(-lo, lo)
        abs_hi = negative.where(~hi + lo.eq(_c(0)).cast(dtypes.uint64), hi)
        quotient, remainder = self._unsigned_div_128(abs_hi, abs_lo, divisor_negative.where(-divisor, divisor))
        quotient, remainder = (negative ^ divisor_negative).where(-quotient, quotient), negative.where(-remainder, remainder)
      else: quotient, remainder = self._unsigned_div_128(hi, lo, divisor)
    else:
      wide_size = size * 2
      wide_udt, wide_sdt = UINT_DT[wide_size], SINT_DT[wide_size]
      if size == 1: dividend = self._read_gpr(cs_x86.X86_REG_AX)
      else:
        hi_reg = {2:cs_x86.X86_REG_DX, 4:cs_x86.X86_REG_EDX}[size]
        lo_reg = {2:cs_x86.X86_REG_AX, 4:cs_x86.X86_REG_EAX}[size]
        dividend = (self._read_gpr(hi_reg).cast(wide_udt) << _c(size * 8, wide_udt)) | self._read_gpr(lo_reg).cast(wide_udt)
      divisor = divisor.cast(SINT_DT[size] if signed else UINT_DT[size]).cast(wide_sdt if signed else wide_udt)
      if signed: dividend = dividend.bitcast(wide_sdt)
      quotient, remainder = dividend.alu(Ops.TRUNCDIV, divisor), dividend.alu(Ops.TRUNCMOD, divisor)
    if size == 1:
      value = quotient.cast(dtypes.uint8).cast(dtypes.uint16) | (remainder.cast(dtypes.uint8).cast(dtypes.uint16) << _c(8, dtypes.uint16))
      self._write_gpr(cs_x86.X86_REG_AX, value)
    else:
      self._write_gpr({2:cs_x86.X86_REG_AX, 4:cs_x86.X86_REG_EAX, 8:cs_x86.X86_REG_RAX}[size], quotient.cast(UINT_DT[size]))
      self._write_gpr({2:cs_x86.X86_REG_DX, 4:cs_x86.X86_REG_EDX, 8:cs_x86.X86_REG_RDX}[size], remainder.cast(UINT_DT[size]))

  def _condition(self, cc:str) -> UOp:
    if cc in ("e", "z"): return self._flag(ZF)
    if cc in ("ne", "nz"): return self._flag(ZF).logical_not()
    if cc in ("s",): return self._flag(SF)
    if cc in ("ns",): return self._flag(SF).logical_not()
    if cc in ("o",): return self._flag(OF)
    if cc in ("no",): return self._flag(OF).logical_not()
    if cc in ("b", "c", "nae"): return self._flag(CF)
    if cc in ("ae", "nb", "nc"): return self._flag(CF).logical_not()
    if cc in ("be", "na"): return self._flag(CF) | self._flag(ZF)
    if cc in ("a", "nbe"): return self._flag(CF).logical_not() & self._flag(ZF).logical_not()
    if cc in ("l", "nge"): return self._flag(SF) ^ self._flag(OF)
    if cc in ("ge", "nl"): return self._flag(SF).eq(self._flag(OF))
    if cc in ("le", "ng"): return self._flag(ZF) | (self._flag(SF) ^ self._flag(OF))
    if cc in ("g", "nle"): return self._flag(ZF).logical_not() & self._flag(SF).eq(self._flag(OF))
    if cc in ("p", "pe"): return self._flag(PF)
    if cc in ("np", "po"): return self._flag(PF).logical_not()
    raise NotImplementedError(f"condition code {cc}")

  def _cmov(self, cc:str) -> None:
    dst, src = self.insn.operands
    self._write_operand(dst, self._condition(cc).where(self._read_operand(src, dst.size), self._read_operand(dst)))

  def _setcc(self, cc:str) -> None:
    self._write_operand(self.insn.operands[0], self._condition(cc).cast(dtypes.uint8))

  def _xmm_number(self, op) -> UOp:
    return self._dynamic(("xmm", _operand_index(self.insn, op)))
  def _float_type(self, m:str): return dtypes.float32 if m.endswith(("ss", "ps")) else dtypes.float64
  def _vector_size(self, reg:int) -> int:
    return {"x":16, "y":32, "z":64}[self.insn.reg_name(reg)[0]]
  def _vec_read(self, op, size:int, count:int|None=None) -> list[UOp]:
    count = self._vector_size(op.reg) // size if count is None else count
    values = []
    for i in range(count):
      bit = i * size * 8
      raw = XMM.index(self._xmm_number(op) * 8 + _c(bit // 64)).load()
      values.append((raw >> _c(bit % 64)).cast(UINT_DT[size]))
    return values
  def _vec_write(self, op, values:list[UOp], size:int, predicated:bool=True) -> None:
    reg = op.reg
    if predicated and (mask_match := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
      mask = MASKS.index(_c(int(mask_match[1]))).load()
      zeroing = "{z}" in self.insn.op_str
      old = self._vec_read(op, size, len(values))
      values = [((mask >> _c(i)) & _c(1)).ne(_c(0)).where(value, _c(0, UINT_DT[size]) if zeroing else previous)
                for i,(value,previous) in enumerate(zip(values, old))]
    words:dict[int, UOp] = {}
    for i, value in enumerate(values):
      bit = i * size * 8
      word, shift = bit // 64, bit % 64
      if word not in words: words[word] = XMM.index(self._xmm_number(op) * 8 + _c(word)).load()
      mask = _c(_mask(size) << shift)
      bits = value.cast(UINT_DT[size]).cast(dtypes.uint64) << _c(shift)
      words[word] = (words[word] & (mask ^ _c(_mask(8)))) | bits
    for word, value in words.items(): self.stores.append(XMM.index(self._xmm_number(op) * 8 + _c(word)).store(value))
    if self.insn.reg_name(reg).startswith("xmm") and self.insn.mnemonic.startswith("v"):
      for word in range(2, 8): self.stores.append(XMM.index(self._xmm_number(op) * 8 + _c(word)).store(_c(0)))
    elif self.insn.reg_name(reg).startswith("ymm") and self.insn.mnemonic.startswith("v"):
      for word in range(4, 8): self.stores.append(XMM.index(self._xmm_number(op) * 8 + _c(word)).store(_c(0)))
  def _read_vector_operand(self, op, size:int, count:int) -> list[UOp]:
    if op.type == cs_x86.X86_OP_REG: return self._vec_read(op, size, count)
    broadcast = "{1to" in self.insn.op_str
    values = [self._load(self._address(op.mem) + _c(i * size), size) for i in range(1 if broadcast else count)]
    return values * count if broadcast else values
  def _vector_operands(self, m:str) -> tuple:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    return (ops[0], ops[0], ops[1]) if len(ops) == 2 else (ops[0], ops[1], ops[2])
  def _move_vector(self, m:str) -> None:
    dst, src = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    size = 1 if m.endswith(("dqu8", "dqa8")) else 2 if m.endswith(("dqu16", "dqa16")) else \
      8 if m.endswith(("upd", "apd", "lpd", "dqu64", "dqa64", "mpd", "mq")) else 4
    count = (dst.size if dst.type == cs_x86.X86_OP_MEM else src.size if src.type == cs_x86.X86_OP_MEM else self._vector_size(dst.reg)) // size
    values = self._read_vector_operand(src, size, count)
    if dst.type == cs_x86.X86_OP_REG: self._vec_write(dst, values, size)
    else:
      mask_match = re.search(r"\{k([0-7])\}", self.insn.op_str)
      mask = MASKS.index(_c(int(mask_match[1]))).load() if mask_match is not None else _c(_mask(8))
      for i, value in enumerate(values):
        address = self._address(dst.mem) + _c(i * size)
        enabled = ((mask >> _c(i)) & _c(1)).ne(_c(0))
        self._store(address, enabled.where(value, self._load(address, size)), size)
  def _move_between_gpr_xmm(self, m:str) -> None:
    dst, src = self.insn.operands
    size = 4 if m.endswith("d") else 8
    if dst.type == cs_x86.X86_OP_REG and self.insn.reg_name(dst.reg).startswith(("xmm", "ymm", "zmm")):
      value = self._vec_read(src, size, 1)[0] if src.type == cs_x86.X86_OP_REG and \
        self.insn.reg_name(src.reg).startswith(("xmm", "ymm", "zmm")) else self._read_operand(src, size)
      self._vec_write(dst, [value] + [_c(0, UINT_DT[size])] * (16 // size - 1), size)
    else:
      value = self._vec_read(src, size, 1)[0]
      self._write_operand(dst, value)

  def _convert(self, m:str) -> None:
    name = m.removeprefix("v").removeprefix("cvt")
    ops = self.insn.operands
    dst, src = ops[0], ops[-2] if ops[-1].type == cs_x86.X86_OP_IMM else ops[-1]
    if name.startswith("t") and name.endswith(("2si", "2usi")):
      dt = dtypes.float32 if "ss2" in name else dtypes.float64
      value = UOp(Ops.TRUNC, src=(self._read_xmm(src, "ss" if dt == dtypes.float32 else "sd"),))
      return self._write_operand(dst, value.cast(UINT_DT[dst.size] if name.endswith("usi") else SINT_DT[dst.size]))
    if "si2" in name:
      dt = dtypes.float32 if name.endswith("ss") else dtypes.float64
      value = self._read_operand(src).cast(UINT_DT[src.size] if name.startswith("usi2") else SINT_DT[src.size]).cast(dt)
      if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[dt.itemsize]), dt.itemsize)
      return self._write_xmm(dst, value, "ss" if dt == dtypes.float32 else "sd")
    if name in ("ss2sd", "sd2ss"):
      dt = dtypes.float64 if name == "ss2sd" else dtypes.float32
      value = self._read_xmm(src, "ss" if name == "ss2sd" else "sd").cast(dt)
      if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[dt.itemsize]), dt.itemsize)
      return self._write_xmm(dst, value, "sd" if name == "ss2sd" else "ss")
    vector_conversions = {
      "dq2ps":(4, 4, dtypes.float32, True), "ps2dq":(4, 4, dtypes.int32, False), "tps2dq":(4, 4, dtypes.int32, False),
      "dq2pd":(4, 8, dtypes.float64, True), "pd2ps":(8, 4, dtypes.float32, False), "ps2pd":(4, 8, dtypes.float64, False),
      "ph2ps":(2, 4, dtypes.float32, False), "ps2ph":(4, 2, dtypes.half, False), "udq2ps":(4, 4, dtypes.float32, False),
      "tps2uqq":(4, 8, dtypes.uint64, False), "tps2qq":(4, 8, dtypes.int64, False), "tps2uqd":(4, 4, dtypes.uint32, False),
      "tps2qd":(4, 4, dtypes.int32, False), "tpd2uqq":(8, 8, dtypes.uint64, False), "tpd2qq":(8, 8, dtypes.int64, False),
      "tpd2uqd":(8, 4, dtypes.uint32, False), "tpd2qd":(8, 4, dtypes.int32, False),
      "qq2ps":(8, 4, dtypes.float32, True), "uqq2ps":(8, 4, dtypes.float32, False),
      "qq2pd":(8, 8, dtypes.float64, True), "uqq2pd":(8, 8, dtypes.float64, False),
    }
    if name not in vector_conversions: raise NotImplementedError(f"conversion {m}")
    src_size, dst_size, dst_dt, signed = vector_conversions[name]
    source_kind = name.split("2")[0]
    src_dt = dtypes.half if "ph" in source_kind else dtypes.float32 if "ps" in source_kind else dtypes.float64 if "pd" in source_kind else \
      SINT_DT[src_size] if signed else UINT_DT[src_size]
    # Conversion count is set by the destination width (or by the source for narrowing stores to memory).
    count = self._vector_size(src.reg) // src_size if dst.type == cs_x86.X86_OP_MEM else self._vector_size(dst.reg) // dst_size
    values = self._read_vector_operand(src, src_size, count)
    rounding = ops[-1].imm & 7 if name == "ps2ph" and ops[-1].type == cs_x86.X86_OP_IMM else 0
    converted = []
    for value in values:
      if name == "ph2ps":
        converted.append(_half_to_float(value))
        continue
      if name == "ps2ph":
        converted.append(_float_to_half(value, rounding))
        continue
      value = value.bitcast(src_dt) if src_dt in (dtypes.half, dtypes.float32, dtypes.float64) else value.cast(src_dt)
      if name.startswith(("tps2", "tpd2")): value = UOp(Ops.TRUNC, src=(value,))
      elif name == "ps2dq": value = value.round()
      converted.append(value.cast(dst_dt).bitcast(UINT_DT[dst_size]) if dst_dt in (dtypes.half, dtypes.float32, dtypes.float64)
                       else value.cast(dst_dt).cast(UINT_DT[dst_size]))
    if dst.type == cs_x86.X86_OP_MEM:
      for i,value in enumerate(converted): self._store(self._address(dst.mem) + _c(i * dst_size), value, dst_size)
      return
    converted += [_c(0, UINT_DT[dst_size])] * (self._vector_size(dst.reg) // dst_size - len(converted))
    self._vec_write(dst, converted, dst_size)

  def _compare_vector_mask(self, m:str) -> None:
    dst = self.insn.operands[0]
    ops = [op for op in self.insn.operands[1:] if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    left, right = (dst, ops[0]) if len(self.insn.operands) == 2 else (ops[0], ops[1])
    size = 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(left.reg) // size
    dt = dtypes.float32 if size == 4 else dtypes.float64
    a = [x.bitcast(dt) for x in self._read_vector_operand(left, size, count)]
    b = [x.bitcast(dt) for x in self._read_vector_operand(right, size, count)]
    cc = m[3 if m.startswith("cmp") else 4:-2]
    bits = _c(0)
    for i,(x,y) in enumerate(zip(a,b)):
      unordered = x.ne(x) | y.ne(y)
      ordered = unordered.logical_not()
      if cc in ("eq", "o", "ord", "eq_uq"): cond = (unordered | x.eq(y)) if cc == "eq_uq" else ordered & x.eq(y) if cc == "eq" else ordered
      elif cc in ("ne", "neq", "unord", "neq_oq"):
        cond = (ordered & x.ne(y)) if cc == "neq_oq" else unordered | x.ne(y) if cc != "unord" else unordered
      elif cc == "lt": cond = ordered & (x < y)
      elif cc == "le": cond = ordered & (x <= y)
      elif cc == "gt": cond = ordered & (x > y)
      elif cc == "ge": cond = ordered & (x >= y)
      elif cc == "nlt": cond = unordered | (x >= y)
      elif cc == "nle": cond = unordered | (x > y)
      elif cc == "ngt": cond = unordered | (x <= y)
      elif cc == "nge": cond = unordered | (x < y)
      else: raise NotImplementedError(f"vector comparison {m}")
      bits = bits | (cond.cast(dtypes.uint64) << _c(i))
    if self.insn.reg_name(dst.reg).startswith("k"):
      if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
        mask = MASKS.index(_c(int(wm[1]))).load()
        bits = bits & mask
      self.stores.append(MASKS.index(_c(int(self.insn.reg_name(dst.reg)[1:]))).store(bits))
    else:
      values = [((bits >> _c(i)) & _c(1)).cast(UINT_DT[size]) * _c(_mask(size), UINT_DT[size]) for i in range(count)]
      if count == 1: values += self._vec_read(left, size)[1:]
      self._vec_write(dst, values, size, predicated=False)

  def _insert_ps(self, m:str) -> None:
    dst, left, right, imm = self.insn.operands
    values = self._vec_read(left, 4)
    source = self._read_vector_operand(right, 4, 4)
    values[(imm.imm >> 4) & 3] = source[(imm.imm >> 6) & 3]
    for i in range(4):
      if imm.imm & (1 << i): values[i] = _c(0, dtypes.uint32)
    self._vec_write(dst, values, 4)

  def _insert_int(self, m:str) -> None:
    ops = self.insn.operands
    dst, left, right, imm = (ops[0], ops[0], ops[1], ops[2]) if len(ops) == 3 else ops
    size = 1 if m.endswith("b") else 2 if m.endswith("w") else 8 if m.endswith("q") else 4
    values = self._vec_read(left, size)
    values[imm.imm] = self._read_operand(right, size)
    self._vec_write(dst, values, size)

  def _extract_int(self, m:str) -> None:
    dst, src, imm = self.insn.operands
    size = 1 if m.endswith("b") else 2 if m.endswith("w") else 8 if m.endswith("q") else 4
    self._write_operand(dst, self._vec_read(src, size)[imm.imm])

  def _blend_variable(self, m:str) -> None:
    dst, left, right, mask = self.insn.operands
    size = 4 if m.endswith("ps") else 8
    count = self._vector_size(dst.reg) // size
    a, b = self._vec_read(left, size, count), self._read_vector_operand(right, size, count)
    masks = self._vec_read(mask, size, count)
    values = [_bool(v >> _c(size * 8 - 1, v.dtype)).where(y, x) for x,y,v in zip(a, b, masks)]
    self._vec_write(dst, values, size, predicated=False)

  def _sqrt_vector(self, m:str) -> None:
    dst, src = self.insn.operands[0], self.insn.operands[-1]
    dt, size = self._float_type(m), 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(dst.reg) // size
    values = [value.bitcast(dt).sqrt().bitcast(UINT_DT[size]) for value in self._read_vector_operand(src, size, count)]
    if m.endswith(("ss", "sd")) and len(self.insn.operands) == 3:
      return self._write_scalar_merged(dst, self.insn.operands[1], values[0], size)
    self._vec_write(dst, values, size)

  def _round_vector(self, m:str) -> None:
    dst, src, imm = self.insn.operands[0], self.insn.operands[-2], self.insn.operands[-1]
    dt, size = self._float_type(m), 4 if m.endswith(("ss", "ps")) else 8
    count = 1 if m.endswith(("ss", "sd")) else self._vector_size(dst.reg) // size
    values = []
    for value in self._read_vector_operand(src, size, count):
      value = value.bitcast(dt)
      truncated = UOp(Ops.TRUNC, src=(value,))
      value = value.round() if imm.imm & 3 == 0 else (value < truncated).where(truncated - _c(1, dt), truncated) if imm.imm & 3 == 1 else \
        (value > truncated).where(truncated + _c(1, dt), truncated) if imm.imm & 3 == 2 else truncated
      values.append(value.bitcast(UINT_DT[size]))
    if m.endswith(("ss", "sd")) and len(self.insn.operands) == 4:
      return self._write_scalar_merged(dst, self.insn.operands[1], values[0], size)
    self._vec_write(dst, values, size)

  def _shift_bytes(self, m:str) -> None:
    dst, left, right = self._vector_operands(m)
    values = self._read_vector_operand(left, 1, self._vector_size(dst.reg))
    amount = min(right.imm, 16)
    shifted = []
    for base in range(0, len(values), 16):
      chunk = values[base:base+16]
      shifted += ([_c(0, dtypes.uint8)] * amount + chunk)[:16] if "lldq" in m else (chunk + [_c(0, dtypes.uint8)] * amount)[amount:amount+16]
    self._vec_write(dst, shifted, 1)

  def _read_xmm(self, op, m:str) -> UOp:
    dt, size = self._float_type(m), 4 if m.endswith("ss") else 8
    if op.type == cs_x86.X86_OP_REG:
      bits = XMM.index(self._xmm_number(op) * 8).load()
      return bits.cast(dtypes.uint32).bitcast(dt) if size == 4 else bits.bitcast(dt)
    bits = self._read_operand(op, size)
    return bits.bitcast(dt)

  def _write_xmm(self, op, value:UOp, m:str) -> None:
    self._vec_write(op, [value.bitcast(dtypes.uint32 if m.endswith("ss") else dtypes.uint64)], 4 if m.endswith("ss") else 8)

  def _write_scalar_merged(self, dst, left, value:UOp, size:int) -> None:
    values = self._vec_read(left, size)
    if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
      enabled = (MASKS.index(_c(int(wm[1]))).load() & _c(1)).ne(_c(0))
      old = self._vec_read(dst, size)[0]
      values[0] = enabled.where(value, _c(0, UINT_DT[size]) if "{z}" in self.insn.op_str else old)
    else: values[0] = value
    self._vec_write(dst, values, size, predicated=False)

  def _move_xmm(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, src = ops[0], ops[-1]
    value = self._read_xmm(src, m)
    if dst.type != cs_x86.X86_OP_REG:
      if (wm := re.search(r"\{k([0-7])\}", self.insn.op_str)) is not None:
        enabled = (MASKS.index(_c(int(wm[1]))).load() & _c(1)).ne(_c(0))
        value = enabled.where(value, self._load(self._address(dst.mem), dst.size).bitcast(self._float_type(m)))
      return self._store(self._address(dst.mem), value.bitcast(UINT_DT[dst.size]), dst.size)
    size = 4 if m.endswith("ss") else 8
    if len(ops) == 3: return self._write_scalar_merged(dst, ops[1], value.bitcast(UINT_DT[size]), size)
    if src.type == cs_x86.X86_OP_MEM:
      return self._vec_write(dst, [value.bitcast(UINT_DT[size])] + [_c(0, UINT_DT[size])] * (16 // size - 1), size)
    self._write_xmm(dst, value, m)

  def _binary_xmm(self, m:str) -> None:
    ops = [op for op in self.insn.operands if op.type != cs_x86.X86_OP_REG or not self.insn.reg_name(op.reg).startswith("k")]
    dst, left, right = (ops[0], ops[0], ops[1]) if len(ops) == 2 else (ops[0], ops[1], ops[2])
    a, b = self._read_xmm(left, m), self._read_xmm(right, m)
    op = m.removeprefix("v")
    result = a + b if op.startswith("add") else a - b if op.startswith("sub") else a * b if op.startswith("mul") else \
      a / b if op.startswith("div") else a.minimum(b) if op.startswith("min") else a.maximum(b)
    if len(ops) == 3:
      size = 4 if m.endswith("ss") else 8
      return self._write_scalar_merged(dst, left, result.bitcast(UINT_DT[size]), size)
    self._write_xmm(dst, result, m)

COND_TAKEN, COND_NOT_TAKEN, UNCOND = range(3)

def lift(calls:list[UOp], base:int=0, name:str="x86") -> UOp:
  """Lift decoded x86 CALLs into the routed CFG structure shared with the AMD emulator."""
  insts = {call.body.arg.code.address:call.body.arg.code for call in calls}
  leaders = {base}
  for insn in insts.values():
    if X86Machine._is_branch(insn):
      if insn.group(cs_x86.X86_GRP_JUMP) and insn.operands[0].type == cs_x86.X86_OP_IMM: leaders.add(insn.operands[0].imm)
      leaders.add(insn.address + insn.size)
  starts = sorted(leaders & insts.keys())
  blocks:dict[int, list[int]] = {}
  paths:dict[int, dict[int, int]] = {}
  for i, start in enumerate(starts):
    end = starts[i+1] if i+1 < len(starts) else calls[-1].body.arg.code.address + calls[-1].body.arg.code.size
    blocks[start] = [pc for pc in insts if start <= pc < end]
    last = insts[blocks[start][-1]]
    fallthrough = last.address + last.size
    if last.group(cs_x86.X86_GRP_RET): paths[start] = {}
    elif last.group(cs_x86.X86_GRP_CALL): paths[start] = {fallthrough:UNCOND}
    elif last.group(cs_x86.X86_GRP_JUMP):
      target = last.operands[0].imm
      paths[start] = {target:UNCOND} if last.mnemonic == "jmp" else {target:COND_TAKEN, fallthrough:COND_NOT_TAKEN}
    else: paths[start] = {fallthrough:UNCOND} if fallthrough in insts else {}
  regions = cfg_regions(paths, base)
  routed = any(body or len(paths[pc]) > 1 for pc, body in regions)

  # One route slot is the x86 RIP. AMD uses the same structure with one route per wave.
  routes = UOp.alloc((1,), dtypes.uint64, addrspace=AddrSpace.REG)
  active = UOp.alloc((1,), dtypes.bool, addrspace=AddrSpace.REG)
  route = UOp.param(-1, dtypes.uint64, (1,), name="route", addrspace=AddrSpace.REG)
  taken = UOp.param(-1, dtypes.uint64, name="taken", addrspace=AddrSpace.ALU)
  fallthrough = UOp.param(-1, dtypes.uint64, name="fallthrough", addrspace=AddrSpace.ALU)
  buffers = {b:b for b in STATE} | {route:routes}
  initialized = routes.index(_c(0, dtypes.int)).store(_c(base)) if routed else UOp.group()
  by_address = {call.body.arg.code.address:call for call in calls}
  axes = itertools.count(10)

  # construct basic blocks
  block_calls:dict[int, UOp] = {}
  for block_pc, pcs in blocks.items():
    cond, instructions = UOp.const(True), []
    for pc in pcs:
      call, branch_cond = instruction_call(by_address[pc])
      if branch_cond is not None: cond = branch_cond
      instructions.append(call)
    values:dict[UOp, int] = {}
    if routed:
      dsts = {kind:dst for dst,kind in paths[block_pc].items()}
      target = cond.where(taken, fallthrough) if len(dsts) == 2 else taken
      instructions.append(emit_instruction(route[0].store(target).sink(arg=KernelInfo("emu_branch"))))
      values = {taken:dsts[COND_TAKEN], fallthrough:dsts[COND_NOT_TAKEN]} if len(dsts) == 2 else {taken:next(iter(dsts.values()), -1)}
    block_calls[block_pc] = emit_block(instructions, values, buffers, route)

  def emit_dispatch(regions:list[CFGRegion], scopes:tuple[UOp, ...], end:UOp) -> UOp:
    for pc, body in regions:
      if body:
        loop = UOp.loop(next(axes), end)
        end = emit_dispatch(body, scopes+(loop,), loop)
        check = emu_loop_active(routes.after(end, *scopes, loop), active, _c(pc), _c(1))
        end = end.backedge(loop, active.after(check, *scopes, loop)[0].load())
      else:
        call = block_calls[pc]
        end = call.replace(src=(call.body, *call.src_without_body[:-1], _c(pc).after(end, *scopes)))
    return end
  ret = emit_dispatch(regions, (), initialized).sink(VMEM, arg=KernelInfo(name, optimized=True))
  ret = graph_rewrite(ret, pm_post_lift, name="post lift", walk=True, init_ctx=itertools.count)
  nodes = set(ret.toposort())
  return ret.substitute({b:UOp.param(i, b.dtype, b.shape, name=b.arg.name, addrspace=b.addrspace)
                         for i,b in enumerate(b for b in STATE if b in nodes)})

class X86Machine:
  """A decoded function lifted to one CPU program. Integer arguments use the SysV register ABI."""
  def __init__(self, code:bytes, base:int=0):
    calls = decode(code, base)
    emu_dev = f"CPU:{DEV.target('CPU').get('emu', 'LLVM')}"
    with Context(DEV=emu_dev, NOOPT=1, CHECK_OOB=0, EMULATED_DTYPES=""):
      renderer = Device["CPU"].renderer
      key = (code, base, type(renderer), renderer.target, *(x.value for x in to_program_config))
      if (cached:=dispatch_cache.get(key)) is None:
        cached = dispatch_cache[key] = to_program(lift(calls, base, "x86_function"), renderer)
      self.prg = cached

  @staticmethod
  def _is_branch(insn:CsInsn) -> bool:
    return insn.group(cs_x86.X86_GRP_JUMP) or insn.group(cs_x86.X86_GRP_RET) or insn.group(cs_x86.X86_GRP_CALL)

  def _buffer(self, ptr:int, size:int, dt) -> UOp:
    return UOp.from_buffer(Buffer("CPU", size * dt.itemsize, options=BufferSpec(external_ptr=ptr), preallocate=True), dt)

  def reset(self, stack_size:int=65536) -> None:
    self._regs, self._xmm = (ctypes.c_uint64 * 16)(), (ctypes.c_uint64 * 256)()
    self._flags, self._masks = (ctypes.c_uint64 * 6)(), (ctypes.c_uint64 * 8)()
    self._stack = (ctypes.c_uint8 * stack_size)()
    stack_top = ((ctypes.addressof(self._stack) + stack_size - 16) & ~0xf) + 8  # SysV function-entry alignment
    self._regs[GPR_NAMES.index("rsp")] = stack_top
    self._state = (
      self._buffer(ctypes.addressof(self._regs), 16, dtypes.uint64),
      self._buffer(ctypes.addressof(self._xmm), 256, dtypes.uint64),
      self._buffer(ctypes.addressof(self._flags), 6, dtypes.uint64),
      self._buffer(0, 1 << 48, dtypes.uint8),
      self._buffer(ctypes.addressof(self._masks), 8, dtypes.uint64),
    )

  def run(self, *args:int) -> int:
    self.reset()
    for reg, value in zip(("rdi", "rsi", "rdx", "rcx", "r8", "r9"), args): self._regs[GPR_NAMES.index(reg)] = value & _mask(8)
    return self._run()

  def run_abi(self, args_ptr:int) -> int:
    """Run a tinygrad CPU kernel, whose sole System V argument is the packed kernargs pointer."""
    self.reset()
    self._regs[GPR_NAMES.index("rdi")] = args_ptr
    return self._run()

  def run_i32(self, *args:int) -> int: return ctypes.c_int32(self.run(*args)).value
  def run_f32(self, *args:float) -> float:
    self.reset()
    for i, value in enumerate(args): self._xmm[i*8] = ctypes.c_uint32.from_buffer(ctypes.c_float(value)).value
    self._run()
    return ctypes.c_float.from_buffer(ctypes.c_uint32(self._xmm[0] & 0xffffffff)).value

  def run_f64(self, *args:float) -> float:
    self.reset()
    for i, value in enumerate(args): self._xmm[i*8] = ctypes.c_uint64.from_buffer(ctypes.c_double(value)).value
    self._run()
    return ctypes.c_double.from_buffer(ctypes.c_uint64(self._xmm[0])).value

  def _run(self) -> int:
    with Context(DEV="CPU", NOOPT=1, CHECK_OOB=0, EMULATED_DTYPES=""):
      state = {p.arg.name:b for p,b in zip(STATE, self._state)}
      args = [state[VMEM.arg.name]] * (max(p.arg.slot for p in self.prg.kernel_params) + 1)
      for p in self.prg.kernel_params: args[p.arg.slot] = p if p.addrspace is AddrSpace.ALU else state[p.arg.name]
      run_linear(UOp(Ops.LINEAR, src=(self.prg.call(*args),)), input_uops=args, update_stats=False)
    return self._regs[0]
