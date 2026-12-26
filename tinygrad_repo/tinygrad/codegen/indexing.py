import functools
from tinygrad.uop.ops import Ops, UOp, graph_rewrite, sint, AxisType
from tinygrad.uop.symbolic import symbolic, pm_simplify_valid, uop_given_valid
from tinygrad.helpers import argsort, partition

def drop_and_clauses(axis:UOp, sz:sint) -> UOp:
  # the value is already gated, so an index keeps only the clauses on its ranges, if they still keep it in 0 <= idx < sz
  if axis.op is not Ops.WHERE or not axis.src[2].is_invalid: return axis
  idx, valid = axis.src[1], axis.src[0]
  keep, drop = partition(valid.split_uop(Ops.AND), lambda c: any(r in idx.ranges for r in c.ranges))
  in_bounds = uop_given_valid(kept:=UOp.const(True).uand(*keep), (idx >= 0) & (idx < sz), try_simplex=False).simplify()
  return idx.valid(kept) if drop and in_bounds is UOp.const(True) else axis

@functools.cache
def _apply_reshape(in_shape:tuple[sint, ...], out_shape:tuple[sint, ...], urngs:UOp) -> UOp:
  acc:sint = 1
  axes_in:list[UOp] = []
  for sz,r in reversed(tuple(zip(out_shape, urngs.src))):
    axes_in.append(acc*r)
    acc *= sz
  combined_axes = UOp.const(0).usum(axes_in)
  axes_out:list[UOp] = []
  for sz in reversed(in_shape):
    axes_out.append(combined_axes % sz)
    combined_axes //= sz
  # this simplify is doing a lot of heavy lifting. this is the replacement for the reshape view merging code
  axes = graph_rewrite(UOp.sink(*reversed(axes_out)), symbolic+pm_simplify_valid, name="reshape").src
  return UOp.sink(*(drop_and_clauses(a, sz) for a,sz in zip(axes, in_shape)))

# this is the definition of the movement ops
@functools.cache
def apply_movement_op(op:Ops, in_shape:tuple[sint, ...], arg:tuple, rngs:tuple[UOp, ...]) -> tuple[UOp, ...]:
  match op:
    case Ops.PERMUTE: return tuple(rngs[p] for p in argsort(arg))
    case Ops.EXPAND: return rngs[len(arg):]
    case Ops.PAD:
      # NOTE: the .where(r-s, i) is not inside the graph_rewrite so that `convert_index_to_where` wraps the pad with only the newly added valid
      return tuple(r if (sz == sh and off == 0) else (r-off).valid(graph_rewrite((r >= off) & (r < (sh+off)),
        symbolic+pm_simplify_valid, name="pad")) for r,sh,(off,sz) in zip(rngs, in_shape, arg))
    case Ops.RESHAPE:
      sink = UOp.sink(*rngs).simplify() # NOTE: this applies any commutative flips to the rngs early
      subs = {r:r.replace(arg=(AxisType.PLACEHOLDER, i)) for i,r in enumerate(sink.ranges)}
      return _apply_reshape(in_shape, arg, sink.substitute(subs)).substitute({v:k for k,v in subs.items()}).src
    case Ops.SHRINK: return tuple(a if off == 0 else a+off for a,(off,_) in zip(rngs, arg))
    case _: raise RuntimeError(f"{op} is not a MovementOp")
