from __future__ import annotations
from typing import Callable
from tinygrad import Tensor
from tinygrad.llm import ops
from tinygrad.llm.runner import LLMRunner
from slopkernels.models import muse, qwen35

MODELS: dict[str, Callable[..., LLMRunner]] = {"muse-glimmer": muse.build, "qwen35": qwen35.build}

def check_supported(arch:str, device:str|tuple[str, ...]|None) -> None:
  if arch not in MODELS: raise NotImplementedError(f"slopkernels.models has no prefill/decode JIT builder for {arch!r}")
  tgt = ops.amd_target(device)
  if tgt is None or tgt[0] not in (11, 12):
    raise RuntimeError(f"slopkernels.models ({arch}) requires AMD RDNA3/4 with SLOP enabled (got device={device!r}, target={tgt!r})")

def load_model(arch:str, kv:dict, weights:dict[str, Tensor], max_context:int|None=None, chunk_sizes:tuple[int, ...]|None=None) -> LLMRunner:
  check_supported(arch, weights["token_embd.weight"].device)
  return MODELS[arch](kv, weights, max_context=max_context, chunk_sizes=chunk_sizes)
