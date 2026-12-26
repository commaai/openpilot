from dataclasses import replace
from tinygrad.dtype import dtypes, DType, AddrSpace, Invalid, least_upper_dtype, strong_dtype, weak_dtype

from tinygrad.uop.ops import UOp, UPat, Ops, PatternMatcher, GroupOp, dtype_from_uop, promo_dtype
from tinygrad.helpers import is_image_shape

# the decomps and float emulation commit bare consts at a dtype another src already states
def commit_weak_consts(u:UOp, dt:DType|None) -> UOp:
  return u if dt is None else u.replace(src=tuple(s.ccast(dt) if s.op is Ops.CONST and s.dtype in dtypes.weaks else s for s in u.src))

# the concrete dtype u commits its srcs at: the operands' meet, None if it or u's own derived dtype is weak
def derived_dtype(u:UOp, src:tuple[UOp, ...]) -> DType|None:
  if u.op not in GroupOp.Broadcastable or (meet:=promo_dtype(src)) in dtypes.weaks or dtype_from_uop(u.op, src, u.arg) in dtypes.weaks: return None
  return meet

def commit_srcs_at(u:UOp, dt:DType) -> UOp:
  # a const stays bare where the node derives its dtype from a concrete sibling
  bare = derived_dtype(u, u.src) is not None
  src = tuple(s if s.dtype not in dtypes.weaks else UOp.const(dt.const(s.val)) if bare and s.op is Ops.CONST else s.ccast(dt) for s in u.src)
  return u.replace(src=src)

def commit_weak_srcs(u:UOp) -> UOp|None:
  if not any(s.dtype in dtypes.weaks for s in u.src) or (dt:=least_upper_dtype(*(s.dtype for s in u.src))) in dtypes.weaks: return None
  return commit_srcs_at(u, dt)

# a concrete CAST over a weak node states the width the value will live at. that width is a floor, never a narrowing
def cast_weak_srcs(c:UOp, u:UOp) -> UOp|None:
  # only within the kind: an int cast of a weakfloat node is a value conversion, not a statement about the node's width
  if c.dtype in dtypes.weaks or weak_dtype(c.dtype) is not u.dtype: return None
  # intermediates can need more bits than the cast result: the node's bounds and each weak src's join the floor
  dt = least_upper_dtype(c.dtype, u.commit_dtype(dtypes.int), *(s.commit_dtype(dtypes.int) for s in u.src if s.dtype in dtypes.weaks))
  return commit_srcs_at(u, dt).cast(c.dtype)

# rides every round that can mint a weak const, and must reach fixpoint before pm_lower_weak below defaults one
pm_commit_weak = PatternMatcher([
  (UPat(GroupOp.Broadcastable, name="u"), commit_weak_srcs),
  (UPat(Ops.STORE, src=(UPat(), UPat(dtype=dtypes.weaks)), allow_any_len=True, name="u"),
   lambda u: u.replace(src=(u.src[0], u.src[1].ccast(u.src[0].dtype), *u.src[2:]))),
  # no CONST arm: a concrete CAST over a weak CONST is already committed, minted that way by UOp.const
  (UPat(Ops.CAST, name="c", src=(UPat(GroupOp.ALU, dtype=dtypes.weaks, name="u"),)), cast_weak_srcs),
])

# ops that resolve whole at one dtype once their weak srcs lowered.
# a weakfloat Unary (sin/exp2/...) must resolve before the transcendental decomposition.
_lower_weak_ops = GroupOp.Binary|GroupOp.Unary|{Ops.WHERE, Ops.RANGE, Ops.STACK, Ops.SPECIAL}

# a weak CAST states a width, which the consumer restates. a weakint over a bool or float is a conversion, it commits here
def absorb_weak_src(s:UOp) -> UOp:
  if s.op is not Ops.CAST or s.dtype not in dtypes.weaks: return s
  if s.dtype is dtypes.weakint and not dtypes.is_int(s.src[0].dtype): return s.src[0].cast(s.commit_dtype(dtypes.int))
  return s.src[0]

def lower_weak_node(u:UOp) -> UOp|None:
  if u.op is Ops.CAST and u.src[0].op is Ops.CONST: return None  # a CAST over a CONST is a const, not a consumer
  src = tuple(absorb_weak_src(s) for s in u.src)
  if derived_dtype(u, src) is None:
    src = tuple(s.ccast(s.commit_dtype(dtypes.int)) if s.op is Ops.CONST and s.dtype in dtypes.weaks else s for s in src)
  if src == u.src: return None
  start = 1 if u.op is Ops.WHERE else 0  # WHERE's cond is bool, never part of the width unification
  if u.op not in _lower_weak_ops or any(s.dtype in dtypes.weaks and s.op is not Ops.CONST for s in src): return u.replace(src=src)
  # resolve whole once every weak expression lowered: a Binary widens from its own bounds too, derivable consts wait
  dt = strong_dtype(least_upper_dtype(u.commit_dtype(dtypes.int), *(s.dtype for s in src)) if u.op in GroupOp.Binary else
                    dtype_from_uop(u.op, src, u.arg))
  src = src[:start]+tuple(s if s.base.is_invalid or s.dtype in dtypes.weaks else s.ccast(dt) for s in src[start:])
  return u.replace(src=src).cast(u.dtype)

def narrow_image_coord(c:UOp) -> UOp:
  if (idx:=c.get_idx()).dtype is not dtypes.long: return c
  return idx.cast(dtypes.int) if idx is c else idx.cast(dtypes.int).valid(c.get_valid())

pm_lower_weak = PatternMatcher([
  # a long image coordinate narrows, image reads and writes take int coordinates
  (UPat(Ops.INDEX, src=(UPat.var("buf"), UPat.var("y"), UPat.var("x")), name="u"), lambda u,buf,y,x:
   u.replace(src=(buf, narrow_image_coord(y), narrow_image_coord(x))) if is_image_shape(buf._shape) else None),
  # a gated long index into a small buffer narrows; its out-of-gate value is discarded
  (UPat((Ops.INDEX, Ops.SHRINK), src=(UPat.var("buf"), UPat.var("gate").where(UPat.var("idx", dtypes.long), UPat(Ops.CONST, arg=Invalid))),
        allow_any_len=True, name="u"),
   lambda u,buf,gate,idx: u.replace(src=(buf, idx.cast(dtypes.int).valid(gate))+u.src[2:]) if buf.max_numel()-1 <= dtypes.int32.max else None),
  # two stacked weak casts are two kind conversions: each resolves at its own kind's default
  (UPat(Ops.CAST, dtype=dtypes.weaks, src=(UPat(Ops.CAST, dtype=dtypes.weaks, src=(UPat.var("x"),)),), name="u"),
   lambda u,x: x.cast(u.src[0].commit_dtype(dtypes.int)).cast(u.commit_dtype(dtypes.int)).cast(u.dtype) if x.dtype not in dtypes.weaks else None),
  (UPat(Ops.PARAM, dtype=dtypes.weakint, name="u"),
    lambda u: u.replace(arg=replace(u.arg, dtype=u.commit_dtype(dtypes.int))).cast(dtypes.weakint) if u.addrspace == AddrSpace.ALU else None),
  (UPat(GroupOp.All-GroupOp.Defines, name="u"), lower_weak_node),
])

# drop the CAST off a committed const where the consumer re-derives it anyway, so bare-CONST rules keep matching.
# the drop must not change the operands' meet, and with it the node's own dtype
def uncast_const(u:UOp) -> UOp|None:
  # a weak CAST over a const is not a commit, it is still resolving
  src = tuple(s.src[0] if s.op is Ops.CAST and s.dtype not in dtypes.weaks and s.src[0].op is Ops.CONST
              and s.src[0].dtype in dtypes.weaks else s for s in u.src)
  if src == u.src or (meet:=derived_dtype(u, src)) is None or meet != promo_dtype(u.src): return None
  return u.replace(src=src)

pm_uncast_const = PatternMatcher([(UPat(GroupOp.Broadcastable, name="u"), uncast_const)])

# commit every remaining bare const, keyed on the consumer: "bare" is a property of the edge
def cast_consts(u:UOp) -> UOp|None:
  if u.op is Ops.CAST: return None  # a committed const's CONST is its value, not an edge
  if (meet:=derived_dtype(u, u.src)) is not None: u = commit_weak_consts(u, meet)
  # cconst forces the CAST even for bool, where .cast folds
  return u.replace(src=tuple(UOp.cconst(s.val, s.commit_dtype(dtypes.int)) if s.op is Ops.CONST and not s.is_invalid else s for s in u.src))

pm_cast_const = PatternMatcher([(UPat(GroupOp.All-GroupOp.Defines, name="u", custom_early_reject={Ops.CONST}), cast_consts)])
