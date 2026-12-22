"""Compile zero-copy 2-input driving perspective warps for QCOM (mici)."""
import argparse
import numpy as np
from tinygrad import Device, Tensor, TinyJit
from examples.openpilot.compile_warp import make_frame_prepare, parse_frame, parse_size
from examples.openpilot.helpers import allocate_inputs, benchmark, load_artifact, make_retargetable, retarget, save_artifact

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--frame", type=parse_frame, required=True)
  parser.add_argument("--warp-to", type=parse_size, required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--benchmark-runs", type=int, default=20)
  parser.add_argument("--retargetable", action="store_true")
  args = parser.parse_args()

  warp = make_frame_prepare(args.frame, *args.warp_to)
  specs = {
    "input_frame_0": ((args.frame.size,), np.dtype(np.uint8).str, Device.DEFAULT),
    "input_frame_1": ((args.frame.size,), np.dtype(np.uint8).str, Device.DEFAULT),
    "M_inv": ((2, 3, 3), np.dtype(np.float32).str, Device.DEFAULT),
  }

  def make_inputs(seed: int):
    rng = np.random.default_rng(seed)

    def initialize(views):
      views["input_frame_0"][:] = rng.integers(0, 256, views["input_frame_0"].shape, dtype=np.uint8)
      views["input_frame_1"][:] = rng.integers(0, 256, views["input_frame_1"].shape, dtype=np.uint8)
      views["M_inv"][:] = rng.standard_normal(views["M_inv"].shape) * 8

    return allocate_inputs(specs, initialize)

  @TinyJit(prune=True)
  def run(input_frame_0, input_frame_1, M_inv):
    return Tensor.stack(warp(input_frame_0, M_inv[0]), warp(input_frame_1, M_inv[1]))

  expected = benchmark(run, **(inputs := make_inputs(42)))
  for _ in range(2):
    np.testing.assert_array_equal(benchmark(run, **inputs), expected)
  with np.testing.assert_raises(AssertionError):
    np.testing.assert_array_equal(benchmark(run, **make_inputs(43)), expected)
  for i in range(args.benchmark_runs):
    np.testing.assert_array_equal(
      benchmark(run, cb=lambda t, i=i: print(f"  [{i}/{args.benchmark_runs}] {t * 1e3:.2f} ms"), **inputs),
      expected,
    )

  if args.retargetable:
    make_retargetable(run)

  save_artifact(args.output, run, metadata={}, input_specs=specs)

  loaded = load_artifact(args.output)
  if args.retargetable:
    retarget(loaded["run"])
  np.testing.assert_array_equal(benchmark(loaded["run"], **make_inputs(42)), expected)
