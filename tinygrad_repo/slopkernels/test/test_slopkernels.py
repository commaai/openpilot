import ast, pathlib, subprocess, sys, unittest
from unittest.mock import patch

import numpy as np
from tinygrad import Context, Device, Tensor, UOp, dtypes
from tinygrad.helpers import CACHELEVEL, DEV, unwrap
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.renderer.cstyle import HIPRenderer
from tinygrad.uop.ops import Ops

import slopkernels
from slopkernels.bench import _krun, _rel_attn_ref


def _amd_target() -> tuple[int, ...]|None:
  dev = Tensor.empty(1).device
  if not isinstance(dev, str) or dev.split(":")[0] != "AMD": return None
  t = getattr(Device[dev], "target", None)
  return t if t is not None and t[0] in (9, 11, 12) and isinstance(Device[dev].renderer, HIPRenderer) else None

def _rt(arr:np.ndarray, dt=None) -> Tensor: return Tensor(arr, dtype=dt).realize()

def _close(got:np.ndarray, ref:np.ndarray, rtol:float, atol:float|None=None) -> None:
  a = (rtol if atol is None else atol)
  np.testing.assert_allclose(got, ref, rtol=rtol, atol=max(a, rtol * float(np.max(np.abs(ref))) if ref.size else a))

def _make_q8_0(rng:np.random.Generator, rows:int, cols:int) -> tuple[Tensor, np.ndarray]:
  raw = np.zeros((rows * cols // 32, 34), dtype=np.uint8)
  raw[:, :2] = np.array([0.01], dtype=np.float16).view(np.uint8)
  q = rng.integers(-60, 60, size=(rows * cols // 32, 32), dtype=np.int8)
  raw[:, 2:] = q.view(np.uint8)
  return _rt(raw.reshape(-1)), (q.astype(np.float32) * np.float32(np.float16(0.01))).reshape(rows, cols)

def _sdpa_ref(q_np:np.ndarray, kv_np:np.ndarray, valid_len:int, causal:bool=False) -> np.ndarray:
  q, k, v = q_np.astype(np.float32), kv_np[0, :, :, :valid_len].astype(np.float32), kv_np[1, :, :, :valid_len].astype(np.float32)
  if (g := q.shape[1] // k.shape[1]) > 1: k, v = np.repeat(k, g, axis=1), np.repeat(v, g, axis=1)
  s = np.einsum("bhmd,bhnd->bhmn", q, k) * np.float32(1.0 / np.sqrt(q.shape[-1]))
  if causal: s = np.where(np.arange(valid_len)[None, :] <= (valid_len - q.shape[2]) + np.arange(q.shape[2])[:, None], s, np.float32(-np.inf))
  p = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return np.einsum("bhmn,bhnd->bhmd", p / np.sum(p, axis=-1, keepdims=True), v)

def _gdn_ref(q:np.ndarray, k:np.ndarray, v:np.ndarray, b:np.ndarray, a:np.ndarray, init:np.ndarray, sp:int) -> tuple[np.ndarray, np.ndarray]:
  st, outs = (np.zeros_like(init) if sp == 0 else init.copy()), []
  a_exp = a[..., None, :] if a.shape[-1] == k.shape[-1] else a[..., None]
  for t in range(q.shape[2]):
    st = st * a_exp[:, :, t]
    st = st + ((v[:, :, t] - (st * k[:, :, t, None]).sum(-1)) * b[:, :, t, None])[..., None] * k[:, :, t, None]
    outs.append((st * q[:, :, t, None]).sum(-1))
  return np.stack(outs, axis=2), st

def _qgemv(dev:str|tuple[str, ...], w:Tensor, x:Tensor, sel:Tensor, g0:Tensor, *, qtype:int, tokens:int, out_features:int, in_features:int,
           arch:int, x_rows:int|None=None, raw_bytes:int|None=None, use_sel:int=0, x_share:int=1, ndev:int=1, num_experts:int=0,
           axis:int|None=None) -> Tensor:
  return _krun("amd_gemv_quant_f32", (tokens, out_features), dev, w, x, sel, g0, axis=axis, qtype=qtype, tokens=tokens,
               x_rows=tokens if x_rows is None else x_rows, out_features=out_features, in_features=in_features,
               raw_bytes=int(w.numel()) if raw_bytes is None else raw_bytes, group_rows=0, use_sel=use_sel,
               x_share=x_share, ndev=ndev, arch=arch, num_experts=num_experts)


class TestSlopKernelsUIR(unittest.TestCase):
  def _require_amd(self, no_cdna:bool=False) -> tuple[str, tuple[int, ...]]:
    if (tgt := _amd_target()) is None or (no_cdna and tgt[0] == 9): self.skipTest("AMD HIP renderer required")
    dev = Tensor.empty(1).device
    assert isinstance(dev, str)
    return dev, tgt

  def test_narrow_api_and_purity_boundary(self):
    """slopkernels exposes only {get, generate_all}, uses pure UOp builders only, and tinygrad only imports it in llm/ops.py and llm/model.py."""
    self.assertEqual(set(slopkernels.__all__), {"generate_all", "get"})
    pkg_dir = pathlib.Path(slopkernels.__file__).resolve().parent
    forbidden_names, forbidden_attrs = {"Tensor", "Buffer", "Device", "getenv", "nn"}, {"realize", "numpy", "item"}
    for p in [pkg_dir / "__init__.py", *(pkg_dir / "src").glob("*.py")]:
      for node in ast.walk(ast.parse(p.read_text())):
        if isinstance(node, ast.Name): self.assertNotIn(node.id, forbidden_names, f"{p.name} must be pure UOp (found {node.id})")
        elif isinstance(node, ast.ImportFrom):
          for a in node.names: self.assertNotIn(a.name, forbidden_names, f"{p.name} must not import {a.name}")
        elif isinstance(node, ast.Attribute): self.assertNotIn(node.attr, forbidden_attrs, f"{p.name} must not call .{node.attr}()")
    for p in sorted(p for sub in ("models", "specs") for p in (pkg_dir / sub).rglob("*.py")):
      nodes = list(ast.walk(ast.parse(p.read_text())))
      mods = [n.module for n in nodes if isinstance(n, ast.ImportFrom)] + [a.name for n in nodes if isinstance(n, ast.Import) for a in n.names]
      self.assertNotIn("tinygrad.llm.model", mods, f"{p.name} must not import tinygrad.llm.model")
    import tinygrad
    root = pathlib.Path(tinygrad.__file__).resolve().parent
    ops_py, model_py = (root / "llm" / "ops.py").resolve(), (root / "llm" / "model.py").resolve()
    for p in root.rglob("*.py"):
      if "slopkernels" not in (txt := p.read_text()): continue
      tree = ast.parse(txt)
      imps = [n for n in ast.walk(tree)
              if (isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("slopkernels"))
              or (isinstance(n, ast.Import) and any(a.name.startswith("slopkernels") for a in n.names))]
      if p.resolve() == ops_py:
        self.assertEqual(len(imps), 1)
        assert isinstance(imps[0], ast.ImportFrom)
        self.assertEqual((imps[0].module, [a.name for a in imps[0].names]), ("slopkernels", ["get"]))
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_load_kernel"):
          calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "get"]
          self.assertEqual([(len(c.args), len(c.keywords)) for c in calls], [(1, 0)])
      elif p.resolve() == model_py:
        self.assertEqual(len(imps), 1)
        assert isinstance(imps[0], ast.ImportFrom)
        self.assertEqual((imps[0].module, [a.name for a in imps[0].names]), ("slopkernels.models", ["check_supported", "load_model"]))
      else: self.assertEqual(imps, [], f"{p} must not import slopkernels")
    tracked = subprocess.run(["git", "ls-files", "*.uir"], cwd=str(root.parent), capture_output=True, text=True, check=False)
    if tracked.returncode == 0: self.assertEqual(tracked.stdout.strip(), "", f".uir files must not be tracked:\n{tracked.stdout}")

  def test_generate_all_and_get_disk_roundtrip(self):
    """slopkernels.get(name) writes fresh color-free .uir to tinygrad/llm/kernels/ and round-trips through disk; release fallback reads disk .uir."""
    import tinygrad
    from tinygrad.llm import ops as llm_ops
    uir_dir = slopkernels.UIR_DIR
    self.assertEqual(uir_dir, (pathlib.Path(tinygrad.__file__).resolve().parent / "llm" / "kernels").resolve())
    all_uirs = slopkernels.generate_all()
    (uir_dir / "cdna_gemm_f16.uir").write_bytes(b"\xff")
    slopkernels.get.cache_clear()
    with patch.object(slopkernels, "graph_rewrite", wraps=slopkernels.graph_rewrite) as rewrite: u = slopkernels.get("cdna_gemm_f16")
    self.assertEqual(rewrite.called, CACHELEVEL < 1)
    assert u is not None and u.op is Ops.SINK and any(x.is_template for x in u.toposort())
    self.assertIsNone(slopkernels.get("nonexistent_llm_kernel"))
    # Release mode: slopkernels absent -> loaded & executed directly from disk .uir
    has_amd, got_hc = _amd_target() is not None, None
    llm_ops._load_kernel.cache_clear()
    llm_ops._get_kernel.cache_clear()
    with patch.dict(sys.modules, {"slopkernels": None}):
      u_rel = llm_ops._load_kernel("cdna_gemm_f16")
      assert u_rel is not None and u_rel.op is Ops.SINK and any(x.is_template for x in u_rel.toposort())
      self.assertIsNone(llm_ops._load_kernel("nonexistent_llm_kernel"))
      if has_amd:
        rng = np.random.default_rng(7)
        args = (_rt(rng.normal(0, 0.2, (2, 24)).astype(np.float32)), _rt(rng.normal(0, 0.5, (2, 128)).astype(np.float32)),
                _rt(rng.normal(0, 0.2, (24,)).astype(np.float32)), _rt(rng.uniform(0.5, 1.5, (3,)).astype(np.float32)))
        got_hc = llm_ops._run_kernel("amd_hc_coeffs", (2, 24), Tensor.empty(1).device, *args,
                                     tokens=2, features=128, iters=2, eps=1e-6, norm_eps=1e-6, arch=unwrap(_amd_target())[0])
    if has_amd:
      assert got_hc is not None
      np.testing.assert_allclose(got_hc.numpy()[:, 8:].reshape(2, 4, 4).sum(-1), 1.0, rtol=2e-2, atol=2e-2)
    llm_ops._load_kernel.cache_clear()
    llm_ops._get_kernel.cache_clear()
    self.assertEqual((len(all_uirs), len(list(uir_dir.glob("*.uir")))), (len(slopkernels._BUILDERS), len(all_uirs)))
    self.assertLess(sum(len(v) for v in all_uirs.values()), 3 << 19)
    for name, uir in all_uirs.items():
      self.assertNotIn("\x1b", uir)
      self.assertIn("addrspace=TEMPLATE", uir)
      self.assertEqual((uir_dir / f"{name}.uir").read_text(encoding="utf-8").rstrip("\n"), uir)

  def test_exact_gemv_gemm_moe(self):
    dev, tgt = self._require_amd()
    rng, arch = np.random.default_rng(23), ("cdna" if tgt[0] == 9 else "rdna4" if tgt[0] == 12 else "rdna3")
    g0, sel0 = Tensor([0], dtype=dtypes.uint32).realize(), Tensor([0], dtype=dtypes.int32).realize()
    w_d, x_d = rng.standard_normal((64, 128)).astype(np.float16), rng.standard_normal((2, 128)).astype(np.float32)
    np.testing.assert_allclose(_krun("amd_gemv_f16_f32", (2, 64), dev, _rt(w_d), _rt(x_d), tokens=2, out_features=64, in_blks=1, val_chunk=4,
                                     arch=tgt[0]).numpy(),
                               x_d @ w_d.astype(np.float32).T, rtol=2e-3, atol=2e-3)
    w_u8, w_ref = _make_q8_0(rng, 64, 1280)
    x1, x16 = rng.standard_normal((2, 1280)).astype(np.float32), rng.standard_normal((16, 1280)).astype(np.float16)
    _close(_qgemv(dev, w_u8, _rt(x1), sel0, g0, qtype=8, tokens=2, out_features=64, in_features=1280, arch=tgt[0]).numpy(), x1 @ w_ref.T, 3e-2)
    _close(_krun(f"{arch}_gemm_f16", (16, 64), dev, w_u8, _rt(x16), g0, UOp.const(16), qtype=8, m_blks=1, m_tiles=1, out_features=64,
                 in_features=1280, raw_bytes=int(w_u8.numel())).numpy(), x16.astype(np.float32) @ w_ref.T, 2e-2)
    mw_u8, mw_ref = _make_q8_0(rng, 64, 256)
    xm = rng.standard_normal((1, 256)).astype(np.float32)
    got_m = _qgemv(dev, mw_u8, _rt(xm), _rt(np.array([2, 0], dtype=np.int32)), g0, qtype=8, tokens=2, x_rows=1, out_features=16,
                   in_features=256, arch=tgt[0], use_sel=1, x_share=2, num_experts=4).numpy()
    for j, eid in enumerate((2, 0)): _close(got_m[j], mw_ref.reshape(4, 16, 256)[eid] @ xm[0], 3e-2, 5e-2)

  def test_exact_gemm_valid_tokens(self):
    dev, tgt = self._require_amd()
    from tinygrad.llm.model import TransformerConfig, _default_chunk_size
    arch = "cdna" if tgt[0] == 9 else "rdna4" if tgt[0] == 12 else "rdna3"
    rng, g0 = np.random.default_rng(19), Tensor([0], dtype=dtypes.uint32).realize()
    w_u8, w_ref = _make_q8_0(rng, 64, 1280)
    x64, vt = _rt(x64_np := rng.standard_normal((64, 1280)).astype(np.float16)), UOp.variable("valid_tokens", 1, 64)
    for nt in (19, 37):  # m_blks=4, m_tiles=1 exercises CDNA m_blks shrinking + symbolic reuse
      got = _krun(f"{arch}_gemm_f16", (64, 64), dev, w_u8, x64, g0, vt.bind(nt), qtype=8, m_blks=4, m_tiles=1,
                  out_features=64, in_features=1280, raw_bytes=int(w_u8.numel())).numpy()
      _close(got[:nt], x64_np[:nt].astype(np.float32) @ w_ref.T, 2e-2)
    cfg_kw = dict(num_blocks=1, dim=256, hidden_dim=256, n_heads=4, n_kv_heads=2, norm_eps=1e-5, vocab_size=64,
                  head_dim=64, rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=512)
    self.assertEqual(_default_chunk_size(TransformerConfig(**cfg_kw), dev), 256 if tgt[0] in (11, 12) else 32)
    self.assertEqual(_default_chunk_size(TransformerConfig(**cfg_kw, attn_sinks=True), dev), 32)

  def test_exact_flash_decode(self):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(29)
    kv_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16)
    kv = _rt(kv_np)
    for g in (3, 5, 7):  # non-pow2 GQA groups
      with self.subTest(group=g):
        q_np = rng.standard_normal((1, g, 1, 64)).astype(np.float16)
        got = _krun("amd_flash_decode", (1, g, 1, 64), dev, _rt(q_np), kv, UOp.const(53),
                    B=1, H_KV=1, G=g, d_blks=1, n_blks=2, C=2, valid_kv_offset=0, arch=tgt[0], window=0, T=1, causal=1, ring=0).numpy()
        np.testing.assert_allclose(got, _sdpa_ref(q_np, kv_np, 53), rtol=5e-3, atol=5e-3)

  def test_exact_flash_decode_block(self):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(29)
    for sp, window, T, causal, voff, C, ring in ((100, 32, 4, 1, 1, 2, 0), (100, 35, 4, 0, 4, 1, 0),
                                                 (260, 35, 4, 0, 4, 1, 1), (260, 35, 4, 0, 4, 2, 1)):
      with self.subTest(sp=sp, window=window, T=T, causal=causal, C=C, ring=ring):
        kv_np = rng.standard_normal((2, 1, 1, sp + voff if ring else 128, 64)).astype(np.float16)
        kv = _rt(np.ascontiguousarray(kv_np[:, :, :, (np.arange(128) - sp - voff) % 128 + sp + voff - 128]) if ring else kv_np)
        q_np = rng.standard_normal((1, 3, T, 64)).astype(np.float16)
        got = _krun("amd_flash_decode", (1, 3, T, 64), dev, _rt(q_np), kv, UOp.const(sp), B=1, H_KV=1, G=3, d_blks=1, n_blks=2,
                    C=C, valid_kv_offset=voff, arch=tgt[0], window=window, T=T, causal=causal, ring=ring).numpy()
        ref = np.concatenate([_sdpa_ref(q_np[:, :, t:t+1], kv_np[:, :, :, max(0, sp+voff+causal*t-window if window else 0):],
                                        min(sp+voff+causal*t, window) if window else sp+voff+causal*t) for t in range(T)], axis=2)
        np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)

  def test_exact_flash_prefill(self):
    dev, tgt = self._require_amd(no_cdna=True)
    rng, arch = np.random.default_rng(30), ("rdna4" if tgt[0] == 12 else "rdna3")
    kv_np, q_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16), rng.standard_normal((1, 2, 32, 64)).astype(np.float16)
    got = _krun(f"{arch}_flash_attn", (1, 2, 32, 64), dev, _rt(q_np), _rt(kv_np), UOp.const(64), UOp.const(32),
                B=1, H=2, H_KV=1, m_blks=1, d_blks=1, n_blks=4, valid_kv_offset=0, q_start_from_end=1, window=0, ring=0, extent=0).numpy()
    np.testing.assert_allclose(got, _sdpa_ref(q_np, kv_np, 64, causal=True), rtol=5e-3, atol=5e-3)

  def test_exact_gdn_and_hc(self):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(33)
    q, k = rng.normal(0, 0.1, (1, 2, 4, 32)).astype(np.float32), rng.normal(0, 0.1, (1, 2, 4, 32)).astype(np.float32)
    v, b = rng.standard_normal((1, 2, 4, 8)).astype(np.float32), rng.uniform(0, 1, (1, 2, 4)).astype(np.float32)
    a, init = rng.uniform(0.8, 1.0, (1, 2, 4, 1)).astype(np.float32), rng.normal(0, 0.2, (1, 2, 8, 32)).astype(np.float32)
    args = tuple(_rt(x) for x in (q, k, v, b, a))
    for sp in (0, 3):
      st = _rt(init.copy())
      out_r, st_r = _gdn_ref(q, k, v, b, a, init, sp)
      got = _krun("amd_gated_delta", (1, 2, 4, 8), dev, *args, st, UOp.const(sp), UOp.const(4),
                  batch=1, heads=2, tokens=4, v_tiles=2, k_blks=1, alpha_k=1, arch=tgt[0]).numpy()
      np.testing.assert_allclose(got, out_r, rtol=2e-4, atol=2e-6)
      np.testing.assert_allclose(st.numpy(), st_r, rtol=2e-4, atol=2e-6)
    hc_args = (_rt(rng.normal(0, 0.2, (2, 24)).astype(np.float32)), _rt(rng.standard_normal((2, 128)).astype(np.float32)),
               _rt(rng.normal(0, 0.2, (24,)).astype(np.float32)), _rt(rng.uniform(0.5, 1.5, (3,)).astype(np.float32)))
    got_hc = _krun("amd_hc_coeffs", (2, 24), dev, *hc_args, tokens=2, features=128, iters=2, eps=1e-6, norm_eps=1e-6, arch=tgt[0]).numpy()
    np.testing.assert_allclose(got_hc[:, 8:].reshape(2, 4, 4).sum(-1), 1.0, rtol=2e-2, atol=2e-2)

  def _check_flash_decode_rel(self, sp:int, window:int, E:int, D:int, G:int, C:int, Hkv:int, N:int, T:int, ring:int=0, ql:int|None=None):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(29 + T)
    kv_np = rng.standard_normal((2, 1, Hkv, sp + T if ring else N, D)).astype(np.float16)
    kv = Tensor(np.ascontiguousarray(kv_np[:, :, :, (np.arange(N) - sp - T) % N + sp + T - N]) if ring else kv_np).realize()
    q = Tensor(rng.standard_normal((1, Hkv * G, T, D)).astype(np.float16)).realize()
    rel = Tensor(rng.standard_normal((1, Hkv * G, T, E)).astype(np.float32)).realize()
    sink = Tensor(rng.standard_normal((1, Hkv * G, T)).astype(np.float32)).realize()
    ql_u = UOp.variable("q_len", 1, T).bind(ql) if ql is not None else UOp.const(T)
    got = _krun("amd_flash_decode_rel", (1, Hkv * G, T, D), dev, q, kv, rel, sink, UOp.const(sp), ql_u, B=1, H_KV=Hkv, G=G, d_blks=D // 64,
                n_blks=N // 64, C=C, valid_kv_offset=1, window=window, extent=E, arch=tgt[0], T=T, ring=ring).numpy()
    n = T if ql is None else ql
    np.testing.assert_allclose(got[:, :, :n], _rel_attn_ref(q.numpy()[:, :, :n], kv_np, rel.numpy()[:, :, :n], sink.numpy()[:, :, :n], sp, window),
                               rtol=5e-3, atol=5e-3)

  def test_flash_decode_rel(self): self._check_flash_decode_rel(250, 0, 24, 128, 4, 4, 2, 256, 1)

  def test_exact_flash_decode_rel_prefill(self):
    self._check_flash_decode_rel(504, 300, 300, 64, 3, 2, 2, 512, 16)
    self._check_flash_decode_rel(504, 300, 300, 64, 3, 2, 2, 512, 16, ql=5)

  def test_exact_flash_decode_rel_ring(self): self._check_flash_decode_rel(700, 300, 300, 64, 3, 2, 2, 320, 16, ring=1)

  def test_exact_attn_res_mix(self):
    self._require_amd()
    from tinygrad.llm.model import AttentionResidual, TransformerConfig
    rng = np.random.default_rng(35)
    for D, N, Q, T, normed, lazy in ((128, 2, 4, 1, True, True), (2304, 4, 2, 2, True, True), (2304, 16, 1, 1, False, False)):
      ar = AttentionResidual(TransformerConfig(1, D, D, 4, 4, 1e-6, 32, 32, 10000.0, 32, 32, attn_res_block_size=2, attn_res_normed=normed),
                             queries=Q if Q > 1 else None)
      w = _rt(rng.normal(0, 0.3, (Q, D) if Q > 1 else (D,)).astype(np.float32))
      ar.weight, x = (w.cast(dtypes.float16) if lazy else w), _rt(rng.normal(0, 0.5, (1, T, N, D)).astype(np.float32))
      with Context(SLOP=0): ref = ar.mix(x).numpy()
      with Context(SLOP=1):
        with Context(ALLOW_DEVICE_USAGE=0): linear, _ = ar.mix(x).linear_with_externs()
        self.assertIn("attn_res_mix", [c.src[0].arg.name for c in linear.src if c.src[0].op is Ops.SINK and c.src[0].arg])
        np.testing.assert_allclose(ar.mix(x).numpy(), ref, rtol=2e-3, atol=2e-3)

  def test_exact_argmax(self):
    self._require_amd()
    from tinygrad.llm.ops import argmax
    rng = np.random.default_rng(37)
    for shp in ((2, 1), (2, 17), (1, 4, 65537)):
      x = rng.normal(0, 5.0, shp).astype(np.float32)
      if shp[-1] > 100: x[0, 1, [42, -7]], x[0, 2] = 100.0, -np.inf
      tx = _rt(x)
      with Context(SLOP=1):
        with Context(ALLOW_DEVICE_USAGE=0): linear, _ = unwrap(argmax(tx, keepdim=True)).linear_with_externs()
        self.assertEqual([c.src[0].arg.name for c in linear.src if c.src[0].op is Ops.SINK and c.src[0].arg], ["argmax_part", "argmax"])
        np.testing.assert_array_equal(unwrap(argmax(tx, keepdim=True)).numpy(), x.argmax(-1, keepdims=True))
        np.testing.assert_array_equal(unwrap(argmax(tx)).numpy(), x.argmax(-1))

  def test_exact_loop_ctrl(self):
    self._require_amd()
    from tinygrad.llm.model import LoopConfig, LoopCtrl, TransformerConfig
    rng = np.random.default_rng(47)
    for D, R, T, h4, nm, lazy in ((128, 64, 1, False, "ffn", True), (128, 16, 5, True, "k", False)):
      lc = LoopCtrl(TransformerConfig(1, D, D, 4, 4, 1e-6, 32, 32, 10000.0, 32, 32, loop=LoopConfig(0, 1, 2, R)))
      for lin in (lc.down[nm], lc.forget[nm], lc.gain[nm]):
        w0 = _rt(rng.normal(0, 0.1, lin.weight.shape).astype(np.float32))
        lin.weight = w0.cast(dtypes.float16) if lazy else w0
      msgs, h = (_rt(rng.normal(0, 0.5, s).astype(np.float32)) for s in ((1, T, 4, D), (1, T, 3, D) if h4 else (1, T, D)))
      with Context(SLOP=0): ref = lc(msgs, h, nm).numpy()
      with Context(SLOP=1):
        with Context(ALLOW_DEVICE_USAGE=0): linear, _ = lc(msgs, h, nm).linear_with_externs()
        self.assertEqual([c.src[0].arg.name for c in linear.src if c.src[0].op is Ops.SINK and c.src[0].arg], ["loop_ctrl_down", "loop_ctrl_update"])
        np.testing.assert_allclose(lc(msgs, h, nm).numpy(), ref, rtol=3e-3, atol=3e-3)

  def test_exact_indexer_topk(self):
    dev, tgt = self._require_amd()
    from tinygrad.llm.model import topk_mask
    sc_t = np.random.default_rng(43).standard_normal((4, 2048)).astype(np.float32)
    sc_t[0, 3:7], sc_t[1, 10:20], sc_t[2, ::3], sc_t[3, ::4] = -np.inf, 1.5, -np.inf, 1.5
    sc = _rt(sc_t)
    for n_cols in (0, 12, 500, 2048):
      tk_got = _krun("amd_indexer_topk", (4, 32), dev, sc, UOp.const(n_cols), dtype=dtypes.int32, rows=4, N=2048, k=32, arch=tgt[0]).numpy()
      for r in range(4):
        vg, fin = tk_got[r][tk_got[r] >= 0], np.flatnonzero(np.isfinite(sc_t[r, :n_cols]))
        np.testing.assert_array_equal(np.sort(vg), np.sort(fin[np.argsort(-sc_t[r, fin], kind="stable")[:min(len(fin), 32)]]))
    ties = np.zeros((4, 1024), np.float32)
    ties[1, ::2], ties[2, ::199], ties[2, 1::17], ties[3] = -0.0, 2.0, 1.0, -1.0
    with Context(SLOP=0): ref = topk_mask(xt := _rt(ties), 32).numpy()
    with Context(SLOP=1): np.testing.assert_array_equal(topk_mask(xt, 32).numpy(), ref)

  def test_multi_gpu_tp(self):
    if _amd_target() is None or not DEV.interface.startswith("MOCK"): self.skipTest("MOCK AMD required for 2-GPU TP")
    devs, rng = ("AMD:0", "AMD:1"), np.random.default_rng(31)
    sel0, g0 = Tensor([0], dtype=dtypes.int32).shard(devs, axis=None).realize(), Tensor([0], dtype=dtypes.uint32).shard(devs, axis=None).realize()
    # 1. Column-sharded GEMV
    w_u8, w_ref = _make_q8_0(rng, 64, 256)
    w_col, x_np = w_u8.reshape(64, -1).shard(devs, axis=0).flatten().realize(), rng.standard_normal((2, 256)).astype(np.float32)
    got_col = _qgemv(devs, w_col, Tensor(x_np).shard(devs, axis=None).realize(), sel0, g0, axis=1, qtype=8, tokens=2, out_features=32,
                     in_features=256, raw_bytes=int(w_col.uop.max_shard_shape[0]), arch=12)
    _close(got_col.numpy(), x_np @ w_ref.T, 3e-2, 5e-2)
    # 2. Row-sharded GEMV (split-K all-reduce)
    wr_u8, wr_ref = _make_q8_0(rng, 32, 512)
    w_row = wr_u8.reshape(32, 2, -1).permute(1, 0, 2).contiguous().shard(devs, axis=0).flatten().realize()
    xs_np = rng.standard_normal((2, 512)).astype(np.float32)
    got_row = _qgemv(devs, w_row, Tensor(xs_np).shard(devs, axis=1).realize(), sel0, g0, axis=0, qtype=8, tokens=2, out_features=32,
                     in_features=256, raw_bytes=int(w_row.uop.max_shard_shape[0]), arch=12).reshape(2, 2, 32).sum(0)
    _close(got_row.numpy(), xs_np @ wr_ref.T, 3e-2)
    # 3. Expert-sharded MoE
    mw_u8, mw_ref = _make_q8_0(rng, 64, 256)
    mw_sh, xm_np = mw_u8.reshape(4, -1).shard(devs, axis=0).flatten().realize(), rng.standard_normal((1, 256)).astype(np.float32)
    sel_sh = Tensor(np.array([3, 1], dtype=np.int32)).shard(devs, axis=None).realize()
    got_ms = _qgemv(devs, mw_sh, Tensor(xm_np).shard(devs, axis=None).realize(), sel_sh, g0, axis=0, qtype=8, tokens=2, x_rows=1,
                    out_features=16, in_features=256, raw_bytes=int(mw_sh.uop.max_shard_shape[0]),
                    use_sel=1, x_share=2, ndev=2, arch=12, num_experts=4).reshape(2, 2, 16).sum(0).numpy()
    for j, eid in enumerate((3, 1)): _close(got_ms[j], mw_ref.reshape(4, 16, 256)[eid] @ xm_np[0], 3e-2, 5e-2)
    # 4. Head-sharded flash decode
    q_np, kv_np = rng.standard_normal((1, 4, 1, 64)).astype(np.float16), rng.standard_normal((2, 1, 2, 128, 64)).astype(np.float16)
    got_fs = _krun("amd_flash_decode", (1, 2, 1, 64), devs, Tensor(q_np).shard(devs, axis=1).realize(), Tensor(kv_np).shard(devs, axis=2).realize(),
                   UOp.const(41), axis=1, B=1, H_KV=1, G=2, d_blks=1, n_blks=2, C=2, valid_kv_offset=0, arch=unwrap(_amd_target())[0],
                   window=0, T=1, causal=1, ring=0).numpy()
    np.testing.assert_allclose(got_fs, _sdpa_ref(q_np, kv_np, 41), rtol=5e-3, atol=5e-3)

  def test_bench_suite_invariants(self):
    """Benchmark suite covers all CORE_LLM ops, all 16 GGUF quants across GEMV/batch/GEMM/MoE, all categories, and zero uncategorized ops."""
    dev, _ = self._require_amd()
    from slopkernels.bench import (_ALL_QUANTS, _CATS, _CORE_LLM_OPS, _BenchWorkspace, _build_benchmark_entries, _build_e2e_entries, _op_category)
    ws = _BenchWorkspace(dev)
    names = [e[0] for e in _build_benchmark_entries(dev, ws)] + [e[0] for e in _build_e2e_entries(dev, ws)]
    self.assertEqual(len(names), len(set(names)))
    ns = set(names)
    self.assertEqual(_CORE_LLM_OPS - ns, frozenset())
    self.assertEqual({_op_category(n) for n in names}, set(_CATS))
    for qn in _ALL_QUANTS:
      for pat in (f"quant_gemv_{qn}_1x4096x4096", f"quant_gemv_{qn}_4x4096x4096", f"quant_gemm_{qn}_128x4096x4096", f"moe_gemv_{qn}_E64k8_1024x2048"):
        self.assertIn(pat, ns)
      self.assertTrue(any(n.startswith(f"moe_prefill_{qn}_") for n in ns), f"missing moe_prefill for {qn}")

  def test_regression_quant_and_dispatch(self):
    dev, tgt = self._require_amd()
    from tinygrad.llm.model import Linear, TransformerBlock, TransformerConfig
    from slopkernels.bench import _iq_lut, _packed_words
    rng = np.random.default_rng(19)
    def _knames(t:Tensor) -> list[str]:
      with Context(ALLOW_DEVICE_USAGE=0): linear, _ = t.linear_with_externs()
      return [c.src[0].arg.name if c.src[0].arg else "" for c in linear.src if c.src[0].op is Ops.SINK]
    if tgt[0] == 12:  # RDNA4 OTF FP8 IQ3_S GEMM across 7.5x superblock scale jump
      from gguf import GGMLQuantizationType, dequantize
      m, n, k = 64, 2048, 512
      qtype, w_len, w_dt, _ = _packed_words(n, k, "IQ3_S")
      rt = rng.integers(0x20, 0x38, size=(16, k // 256, 110), dtype=np.uint8)
      rt[:, 0, :2], rt[:, 0, 106:110] = np.frombuffer(np.float16(0.01).tobytes(), dtype=np.uint8), 0x00
      rt[:, 1, :2], rt[:, 1, 106:110] = np.frombuffer(np.float16(0.075).tobytes(), dtype=np.uint8), 0xff
      w_np = np.broadcast_to(rt.reshape(16, -1)[None], (n // 16, 16, (k // 256) * 110)).reshape(-1).copy()
      out = _krun("rdna4_gemm_f16", (m, n), dev, _rt(w_np), _rt(np.eye(m, k, k=256, dtype=np.float16)), _iq_lut(qtype, dev)[0],
                  UOp.variable("vt", 1, m).bind(m), qtype=qtype, m_blks=1, m_tiles=4, out_features=n, in_features=k,
                  raw_bytes=w_len * w_dt.itemsize)[:, :4].numpy()
      np.testing.assert_allclose(out, dequantize(rt[:4].reshape(-1), GGMLQuantizationType(qtype)).reshape(4, k)[:, 256:320].T, rtol=8e-2, atol=1e-2)
    # Unused PARAM slots must not emit extra copy kernels; lazy f32->f16 must fuse; realized/bitcast f16 uses linear_f16_gemv
    w_u8, _ = _make_q8_0(rng, 64, 256)
    qlin = Linear(256, 64, bias=False)
    qlin.weight = ggml_data_to_tensor(w_u8, 64 * 256, 8).reshape(64, 256)
    qx_np = rng.standard_normal((1, 256)).astype(np.float32)
    qx = _rt(qx_np)
    self.assertEqual(_knames(qlin(qx)), ["linear_quant"])
    w32 = rng.standard_normal((48, 256)).astype(np.float32)
    w16 = w32.astype(np.float16)
    d_lazy, d_f16, d_gguf = (Linear(256, 48, bias=False) for _ in range(3))
    d_lazy.weight, d_f16.weight = _rt(w32).cast(dtypes.half), _rt(w16)
    d_gguf.weight = _rt(w16.view(np.uint8).reshape(-1)).bitcast(dtypes.half).reshape(48, 256)
    self.assertEqual((len(_knames(d_lazy(qx).sigmoid())), _knames(d_f16(qx)), _knames(d_gguf(qx))), (1, ["linear_f16_gemv"], ["linear_f16_gemv"]))
    np.testing.assert_allclose(d_gguf(qx).numpy(), qx_np @ w16.astype(np.float32).T, rtol=3e-3, atol=3e-3)
    # Wave-uniform 2-byte-aligned _ld_ua (Q8_0 odd N with K=32): must not emit aligned(4) s_load_b128 truncating low 2 address bits
    w17, w17_ref = _make_q8_0(rng, 17, 32)
    x17 = rng.standard_normal((1, 32)).astype(np.float32)
    z0 = Tensor([0], dtype=dtypes.int32).realize()
    got17 = _qgemv(dev, w17, _rt(x17), z0, z0.bitcast(dtypes.uint32), qtype=8, tokens=1, out_features=17, in_features=32, arch=tgt[0]).numpy()
    np.testing.assert_allclose(got17, x17 @ w17_ref.T, rtol=1e-2, atol=1e-2)
    # GQA group=6 (e.g. qwen3.8:27b H=24, H_KV=4) must dispatch amd_flash_decode
    blk = TransformerBlock(TransformerConfig(num_blocks=1, dim=256, hidden_dim=256, n_heads=24, n_kv_heads=4, norm_eps=1e-6, vocab_size=64,
                                             head_dim=64, rope_theta=10000.0, rope_dim=64, v_head_dim=64, max_context=128))
    for p in (blk.attn_q.weight, blk.attn_k.weight, blk.attn_v.weight, blk.attn_output.weight): p.realize()
    bx = _rt(rng.standard_normal((1, 1, 256)).astype(np.float32))
    blk._init_state(bx)
    attn_names = _knames(blk._attention(bx, (UOp.variable("start_pos", 0, 127).bind(5),)))
    self.assertTrue({"flash_decode_partial", "flash_decode_combine"} <= set(attn_names))

  def test_regression_flash_and_gdn(self):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(43)
    # amd_flash_decode Gw==1 across multiple full KV blocks must not hoist d_r outside kb loop
    for g, d in ((1, 64), (2, 128)):
      kv_np, q_np = rng.standard_normal((2, 1, 1, 192, d)).astype(np.float16), rng.standard_normal((1, g, 1, d)).astype(np.float16)
      got = _krun("amd_flash_decode", (1, g, 1, d), dev, _rt(q_np), _rt(kv_np), UOp.const(175),
                  B=1, H_KV=1, G=g, d_blks=d // 64, n_blks=3, C=1, valid_kv_offset=0, arch=tgt[0], window=0, T=1, causal=1, ring=0).numpy()
      np.testing.assert_allclose(got, _sdpa_ref(q_np, kv_np, 175), rtol=5e-3, atol=5e-3)
    if tgt[0] in (11, 12):  # D=512 prefill must fit 64KB LDS on RDNA3 & RDNA4
      q512, kv512 = rng.normal(0, 0.2, (1, 2, 32, 512)).astype(np.float16), rng.normal(0, 0.2, (2, 1, 1, 64, 512)).astype(np.float16)
      got = _krun(f"{'rdna4' if tgt[0] == 12 else 'rdna3'}_flash_attn", (1, 2, 32, 512), dev, _rt(q512), _rt(kv512), UOp.const(45), UOp.const(32),
                  B=1, H=2, H_KV=1, m_blks=1, d_blks=8, n_blks=2, valid_kv_offset=0, q_start_from_end=1, window=0, ring=0, extent=0).numpy()
      np.testing.assert_allclose(got, _sdpa_ref(q512, kv512, 45, causal=True), rtol=5e-3, atol=5e-3)

  def _test_gdn_d192(self, ak:int):
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(47 + ak)
    q, k = rng.normal(0, 0.05, (1, 1, 16, 192)).astype(np.float32), rng.normal(0, 0.05, (1, 1, 16, 192)).astype(np.float32)
    v, b = rng.normal(0, 0.2, (1, 1, 16, 32)).astype(np.float32), rng.uniform(0.05, 0.15, (1, 1, 16)).astype(np.float32)
    a, s0 = rng.uniform(0.85, 0.95, (1, 1, 16, ak)).astype(np.float32), rng.normal(0, 0.1, (1, 1, 32, 192)).astype(np.float32)
    st = _rt(s0.copy())
    out_r, st_r = _gdn_ref(q, k, v, b, a, s0, 1)
    got = _krun("amd_gated_delta", (1, 1, 16, 32), dev, *(_rt(x) for x in (q, k, v, b, a)), st, UOp.const(1), UOp.const(16),
                batch=1, heads=1, tokens=16, v_tiles=8, k_blks=6, alpha_k=ak, arch=tgt[0]).numpy()
    np.testing.assert_allclose(got, out_r, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(st.numpy(), st_r, rtol=2e-3, atol=2e-4)

  def test_regression_gdn_d192(self): self._test_gdn_d192(1)
  def test_regression_kda_d192(self): self._test_gdn_d192(192)

  def test_regression_symbolic_vars(self):
    """Runtime symbolic UOp.variable bindings across dynamic valid_kv_len and start_pos values."""
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(53)
    kv_np, q_np = rng.standard_normal((2, 1, 1, 128, 64)).astype(np.float16), rng.standard_normal((1, 2, 1, 64)).astype(np.float16)
    kv, q, v_dec = _rt(kv_np), _rt(q_np), UOp.variable("valid_kv_len", 1, 128)
    for vl in (1, 65, 127):
      got = _krun("amd_flash_decode", (1, 2, 1, 64), dev, q, kv, v_dec.bind(vl), B=1, H_KV=1, G=2, d_blks=1, n_blks=2, C=2, valid_kv_offset=0,
                  arch=tgt[0], window=0, T=1, causal=1, ring=0).numpy()
      np.testing.assert_allclose(got, _sdpa_ref(q_np, kv_np, vl), rtol=5e-3, atol=5e-3)
    if tgt[0] != 9:
      qp_np, v_pre = rng.standard_normal((1, 2, 32, 64)).astype(np.float16), UOp.variable("valid_kv_len", 32, 128)
      qp = _rt(qp_np)
      for vl in (33, 96):
        got = _krun(f"{'rdna4' if tgt[0] == 12 else 'rdna3'}_flash_attn", (1, 2, 32, 64), dev, qp, kv, v_pre.bind(vl), UOp.const(32),
                    B=1, H=2, H_KV=1, m_blks=1, d_blks=1, n_blks=4, valid_kv_offset=0, q_start_from_end=1, window=0, ring=0, extent=0).numpy()
        np.testing.assert_allclose(got, _sdpa_ref(qp_np, kv_np, vl, causal=True), rtol=5e-3, atol=5e-3)
    qg, kg = rng.normal(0, 0.1, (1, 1, 16, 64)).astype(np.float32), rng.normal(0, 0.1, (1, 1, 16, 64)).astype(np.float32)
    vg, bg = rng.normal(0, 0.2, (1, 1, 16, 16)).astype(np.float32), rng.uniform(0.05, 0.2, (1, 1, 16)).astype(np.float32)
    ag, s0 = rng.uniform(0.85, 0.95, (1, 1, 16, 1)).astype(np.float32), rng.normal(0, 0.2, (1, 1, 16, 64)).astype(np.float32)
    sp_v, gargs = UOp.variable("start_pos", 0, 1024), tuple(_rt(x) for x in (qg, kg, vg, bg, ag))
    for sp in (0, 16):
      st = _rt(s0.copy())
      out_r, st_r = _gdn_ref(qg, kg, vg, bg, ag, s0, sp)
      got = _krun("amd_gated_delta", (1, 1, 16, 16), dev, *gargs, st, sp_v.bind(sp), UOp.const(16),
                  batch=1, heads=1, tokens=16, v_tiles=4, k_blks=2, alpha_k=1, arch=tgt[0]).numpy()
      np.testing.assert_allclose(got, out_r, rtol=2e-3, atol=2e-4)
      np.testing.assert_allclose(st.numpy(), st_r, rtol=2e-3, atol=2e-4)

  def test_exact_flash_prefill_q_len(self):
    dev, tgt = self._require_amd()
    if tgt[0] == 9: self.skipTest("flash_attn prefill is RDNA3/4 only")
    rng = np.random.default_rng(59)
    kv32_np, qp64_np = rng.standard_normal((2, 1, 1, 32, 64)).astype(np.float16), rng.standard_normal((1, 1, 64, 64)).astype(np.float16)
    got = _krun(f"{'rdna4' if tgt[0] == 12 else 'rdna3'}_flash_attn", (1, 1, 64, 64), dev, _rt(qp64_np), _rt(kv32_np),
                UOp.variable("sp", 0, 12).bind(8), UOp.variable("ql", 1, 64).bind(19),
                B=1, H=1, H_KV=1, m_blks=2, d_blks=1, n_blks=1, valid_kv_offset=0, q_start_from_end=0, window=0, ring=0, extent=0).numpy()
    np.testing.assert_allclose(got[:, :, :19], _sdpa_ref(qp64_np[:, :, :19], kv32_np, 27, causal=True), rtol=5e-3, atol=5e-3)

  def test_exact_flash_prefill_rel(self):
    dev, tgt = self._require_amd(no_cdna=True)
    rng, arch, vsp, vql = np.random.default_rng(63), ("rdna4" if tgt[0] == 12 else "rdna3"), UOp.variable("sp", 0, 256), UOp.variable("ql", 1, 64)
    # T=64, N=192, W=128, E=16: one compiled kernel covers RDNA3 w_per_head=4, ring NaN-tail (sp=10), wrap + n_rel_start skip (sp=224)
    q_np = rng.standard_normal((1, 1, 64, 64)).astype(np.float16)
    rel_np, sink_np = rng.standard_normal((1, 1, 64, 16)).astype(np.float32), rng.standard_normal((1, 1, 64)).astype(np.float32)
    q, rel, sink = _rt(q_np), _rt(rel_np), _rt(sink_np)
    for sp, ql, nan_tail in [(10, 5, True), (224, 53, False)]:
      kv_np = rng.standard_normal((2, 1, 1, max(192, sp + 64), 64)).astype(np.float16)
      if nan_tail: kv_np[:, :, :, sp + ql:] = np.nan
      kv_r = kv_np[:, :, :, :192] if nan_tail else kv_np[:, :, :, (np.arange(192) - sp - 64) % 192 + sp + 64 - 192]
      got = _krun(f"{arch}_flash_attn", (1, 1, 64, 64), dev, q, _rt(np.ascontiguousarray(kv_r)), vsp.bind(sp), vql.bind(ql), rel, sink,
                  B=1, H=1, H_KV=1, m_blks=2, d_blks=1, n_blks=6, valid_kv_offset=0, q_start_from_end=0, window=128, ring=1, extent=16).numpy()
      np.testing.assert_allclose(got[:, :, :ql], _rel_attn_ref(q_np[:, :, :ql], kv_np[:, :, :, :sp + ql], rel_np[:, :, :ql],
                                                               sink_np[:, :, :ql], sp, 128), rtol=5e-3, atol=5e-3)

  def test_where_f16_branches(self):
    """Exercise every Ops.WHERE branch in amd_gemv_f16_f32 (base, fdot2_1t, lds_mt)."""
    dev, tgt = self._require_amd()
    rng = np.random.default_rng(77)
    for tok, outf, inf in [(1, 64, 128), (1, 64, 256), (1, 63, 512), (1, 1024, 512), (1, 2048, 1024), (2, 1024, 1024)]:
      w, x, vc = rng.standard_normal((outf, inf)).astype(np.float16), rng.standard_normal((tok, inf)).astype(np.float32), (4 if inf % 128 == 0 else 1)
      got = _krun("amd_gemv_f16_f32", (tok, outf), dev, _rt(w), _rt(x), tokens=tok, out_features=outf, in_blks=inf // (32 * vc), val_chunk=vc,
                  arch=tgt[0]).numpy()
      _close(got, x @ w.astype(np.float32).T, 5e-3, 5e-3)

  def test_where_quant_branches(self):
    """Exercise every Ops.WHERE branch in amd_gemv_quant_f32 (sdot4, iq4_lds, direct, moe_fp8, row_mask)."""
    dev, tgt = self._require_amd()
    rng, g0, sel0 = np.random.default_rng(79), Tensor([0], dtype=dtypes.uint32).realize(), Tensor([0], dtype=dtypes.int32).realize()
    if tgt[0] >= 11:
      from gguf import GGMLQuantizationType, dequantize
      w8, w8_ref = _make_q8_0(rng, 16, 1024)
      x4 = rng.standard_normal((4, 1024)).astype(np.float32)
      _close(_qgemv(dev, w8, _rt(x4), sel0, g0, qtype=8, tokens=4, out_features=16, in_features=1024, arch=tgt[0]).numpy(), x4 @ w8_ref.T, 4e-2, 3e-2)
      for tok, outf, inf in [(1, 8, 2048), (1, 6, 2048), (1, 8, 6144), (1, 8, 8192), (2, 8, 2048), (1, 8, 256)]:
        raw = rng.integers(0, 256, size=(outf * inf // 256, 136), dtype=np.uint8)
        raw[:, :2] = np.array([0.01], dtype=np.float16).view(np.uint8)
        rf, xq = raw.reshape(-1), rng.standard_normal((tok, inf)).astype(np.float32)
        ref = xq @ dequantize(rf, GGMLQuantizationType(23)).reshape(outf, inf).T
        _close(_qgemv(dev, _rt(rf), _rt(xq), sel0, g0, qtype=23, tokens=tok, out_features=outf, in_features=inf, arch=tgt[0]).numpy(), ref, 3e-2)
    # _direct_gemv_body row_mask early-skip: -1 (below 0) and >= local_experts must return exact 0.0
    mw_u8, mw_ref = _make_q8_0(rng, 4 * 64, 256)
    mw_np, sel_oob = mw_ref.reshape(4, 64, 256), np.array([2, -1, 4, 0, -1, 3, 5, 1], dtype=np.int32)
    xm_oob = rng.standard_normal((8, 256)).astype(np.float32)
    got_oob = _qgemv(dev, mw_u8, _rt(xm_oob), _rt(sel_oob, dtypes.int32), g0, qtype=8, tokens=8, out_features=64, in_features=256,
                     use_sel=1, arch=tgt[0], num_experts=4).numpy()
    for i, eid in enumerate(sel_oob):
      if eid < 0 or eid >= 4: np.testing.assert_array_equal(got_oob[i], 0.0)
      else: np.testing.assert_allclose(got_oob[i], mw_np[int(eid)] @ xm_oob[i], rtol=3e-2, atol=3e-2)
    if tgt[0] in (11, 12):
      # Exercises cond_moe_sdot (tok <= ne*4), cond_moe_fp8 / cond_moe_r3 (tok > ne*4) with update_stats=True,
      # and partial tiles (cnt_m=15,1) where LLVM must not sink v_wmma into divergent epilogue branches.
      for sel_m in (rng.integers(0, 4, size=(16,), dtype=np.int32), np.array([0] * 15 + [1] * 17, dtype=np.int32)):
        xm_m = rng.standard_normal((len(sel_m), 256)).astype(np.float32)
        got_m = _qgemv(dev, mw_u8, _rt(xm_m), _rt(sel_m), g0, qtype=8, tokens=len(sel_m), out_features=64, in_features=256,
                       use_sel=1, arch=tgt[0], num_experts=4).numpy()
        _close(got_m, np.stack([mw_np[int(e)] @ xm_m[i] for i, e in enumerate(sel_m)]), 6e-2, 5e-2)
    if tgt[0] == 12:
      if not DEV.interface.startswith("MOCK"):  # qm=2 (M>=512) & tok>=1024 FP8 (real GPU only)
        kv512, q512 = rng.standard_normal((2, 1, 2, 512, 64)).astype(np.float16), rng.standard_normal((1, 4, 512, 64)).astype(np.float16)
        got = _krun("rdna4_flash_attn", (1, 4, 512, 64), dev, _rt(q512), _rt(kv512), UOp.const(512), UOp.const(512),
                    B=1, H=4, H_KV=2, m_blks=16, d_blks=1, n_blks=16, valid_kv_offset=0, q_start_from_end=1, window=0, ring=0, extent=0).numpy()
        np.testing.assert_allclose(got, _sdpa_ref(q512, kv512, 512, causal=True), rtol=5e-3, atol=5e-3)
        w8g, w8g_ref = _make_q8_0(rng, 2048, 512)
        x1024 = rng.standard_normal((1024, 512)).astype(np.float16)
        got = _krun("rdna4_gemm_f16", (1024, 2048), dev, w8g, _rt(x1024), g0, UOp.const(1024), qtype=8, m_blks=16, m_tiles=4,
                    out_features=2048, in_features=512, raw_bytes=int(w8g.numel())).numpy()
        _close(got, x1024.astype(np.float32) @ w8g_ref.T, 5e-2, 4e-2)

  def _e2e(self, seed:int):
    from tinygrad.llm.model import ExpertWeights, TransformerConfig
    rng = np.random.default_rng(seed)
    def _q8(mod, *names:str) -> None:
      for nm in names:
        if not hasattr(mod, nm): continue
        m = getattr(mod, nm)
        if isinstance(m, ExpertWeights):
          ne, of, inf = int(m.weight.shape[0]), int(m.weight.shape[1]), m.in_features
          m.ggml_type, m.packed, w_ref = 8, *_make_q8_0(rng, ne * of, inf)
          m.weight = _rt(w_ref.reshape(ne, of, inf))
        else:
          m.ggml_type, m.shard_axis = 8, None
          m.packed, w_ref = _make_q8_0(rng, m.out_features, m.in_features)
          m.weight = _rt(w_ref)
    def _cfg(**kw) -> TransformerConfig:
      return TransformerConfig(dim=128, hidden_dim=128, n_heads=4, n_kv_heads=2, head_dim=64, norm_eps=1e-5, rope_theta=10000.0,
                               rope_dim=64, v_head_dim=64, max_context=64, vocab_size=64, num_blocks=1, **kw)
    def _cmp(fn, tol:float=4e-2) -> None:
      with Context(SLOP=1): got = fn().numpy()
      with Context(SLOP=0): ref = fn().numpy()
      _close(got, ref, tol, tol)
    return rng, _q8, _cfg, _cmp

  def test_e2e_dense_decode(self):
    self._require_amd()
    from tinygrad.llm.model import Linear, TransformerBlock
    rng, _q8, _cfg, _cmp = self._e2e(123)
    blk = TransformerBlock(_cfg())
    _q8(blk, "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    for nm in ("attn_norm", "ffn_norm"): getattr(blk, nm).weight = Tensor.ones(128).realize()
    x1 = _rt(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32))
    blk._init_state(x1)
    kv0, sp_v = rng.normal(0, 0.2, tuple(int(d) for d in blk.cache_kv.shape)).astype(np.float16), UOp.variable("start_pos", 1, 63)
    blk.freqs_cis = blk.freqs_cis.contiguous().realize()
    _cmp(lambda: (setattr(blk, "cache_kv", _rt(kv0)), blk(x1, (sp_v.bind(17),))[0])[1])
    lin_b, lin_g = Linear(128, 32, bias=True), Linear(128, 64, bias=False, groups=2)
    lin_b.weight, lin_b.bias = _rt(rng.normal(0, 0.2, (32, 128)).astype(np.float16)), _rt(rng.normal(0, 0.2, (32,)).astype(np.float16))
    _cmp(lambda: lin_b(x1.reshape(1, 128)), 1e-2)
    _q8(type("H", (), {"g": lin_g})(), "g")
    xg = _rt(rng.normal(0, 0.3, (1, 2, 128)).astype(np.float32))
    _cmp(lambda: lin_g(xg))

  def test_e2e_dense_prefill(self):
    self._require_amd()
    from tinygrad.llm.model import TransformerBlock
    rng, _q8, _cfg, _cmp = self._e2e(125)
    blk, x32 = TransformerBlock(_cfg()), _rt(rng.normal(0, 0.3, (1, 32, 128)).astype(np.float32))
    _q8(blk, "attn_q", "attn_k", "attn_v", "attn_output")
    blk._init_state(x32)
    kv0, blk.freqs_cis = rng.normal(0, 0.2, tuple(int(d) for d in blk.cache_kv.shape)).astype(np.float16), blk.freqs_cis.contiguous().realize()
    _cmp(lambda: (setattr(blk, "cache_kv", _rt(kv0)), blk._attention(x32, (0,)))[1], 8e-2)

  def test_e2e_moe_block(self):
    self._require_amd()
    from tinygrad.llm.model import TransformerBlock
    rng, _q8, _cfg, _cmp = self._e2e(127)
    blk = TransformerBlock(_cfg(num_experts=4, num_experts_per_tok=2))
    blk.ffn_gate_inp.weight = _rt(rng.normal(0, 0.2, (4, 128)).astype(np.float32))
    _q8(blk, "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
    x1 = _rt(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32))
    _cmp(lambda: blk._feed_forward(x1))
    x32, t_v = _rt(rng.normal(0, 0.3, (1, 32, 128)).astype(np.float32)), UOp.variable("T", 1, 32)
    _cmp(lambda: blk._feed_forward(x32[:, :t_v.bind(4), :]).pad_to((1, 32, 128))[:, :4, :], 8e-2)

  def test_e2e_gdn_block(self):
    self._require_amd()
    from tinygrad.llm.model import GatedDeltaNetBlock, SSMConfig
    rng, _q8, _cfg, _cmp = self._e2e(131)
    ssm = SSMConfig(conv_kernel=4, state_size=32, group_count=2, time_step_rank=2, inner_size=64)
    blk, x1 = GatedDeltaNetBlock(_cfg(ssm=ssm), ssm), _rt(rng.normal(0, 0.3, (1, 1, 128)).astype(np.float32))
    _q8(blk, "attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out")
    blk.ssm_norm.weight = Tensor.ones(blk.ssm_norm.weight.shape).realize()
    blk.ssm_conv1d["weight"] = _rt(rng.normal(0, 0.2, tuple(int(d) for d in blk.ssm_conv1d["weight"].shape)).astype(np.float32))
    blk.ssm_dt["bias"], blk.ssm_a = Tensor.zeros(blk.ssm_dt["bias"].shape).realize(), Tensor.full(blk.ssm_a.shape, -0.5).realize()
    blk._init_state(x1)
    c0, r0 = (rng.normal(0, 0.2, tuple(int(d) for d in t.shape)).astype(np.float32) for t in (blk.conv_state, blk.recurrent_state))
    sp_v = UOp.variable("start_pos", 0, 63)
    for sp in (0, 5):
      _cmp(lambda s=sp: (setattr(blk, "conv_state", _rt(c0)), setattr(blk, "recurrent_state", _rt(r0)), blk._attention(x1, (sp_v.bind(s),)))[2])
    # Prefill T=16 (gated_delta_wmma + causal conv1d) must match 16 sequential T=1 decode steps
    x16 = rng.normal(0, 0.2, (1, 16, 128)).astype(np.float32)
    blk.conv_state, blk.recurrent_state = _rt(c0), _rt(r0)
    with Context(SLOP=1): got = blk._attention(_rt(x16), (0,)).numpy()
    blk.conv_state, blk.recurrent_state = _rt(c0), _rt(r0)
    with Context(SLOP=1): ref = np.concatenate([blk._attention(_rt(x16[:, i:i+1]), (sp_v.bind(i),)).numpy() for i in range(16)], axis=1)
    _close(got, ref, 5e-2, 5e-2)

  def test_e2e_hc_block(self):
    self._require_amd()
    from tinygrad.llm.model import HCConfig, HyperConnection
    rng, _, _cfg, _cmp = self._e2e(133)
    hc = HyperConnection(_cfg(hc=HCConfig(count=4, sinkhorn_iters=2, eps=1e-6)))
    hc.fn.weight = _rt(rng.normal(0, 0.1, tuple(int(d) for d in hc.fn.weight.shape)).astype(np.float32))
    hc.base["weight"] = _rt(rng.normal(0, 0.1, tuple(int(d) for d in hc.base["weight"].shape)).astype(np.float32))
    hc.scale["weight"] = Tensor.ones(hc.scale["weight"].shape).realize()
    xhc = _rt(rng.normal(0, 0.3, (1, 1, 4, 128)).astype(np.float32))
    _cmp(lambda: hc(xhc, lambda h: (h * 0.5, None))[0])

  def test_flash_decode_rel_e2e(self):
    self._require_amd()
    from tinygrad import nn
    from tinygrad.llm import ops as llm_ops
    from tinygrad.llm.model import RelAttentionBlock, RelAttnConfig, TransformerConfig
    ra = RelAttnConfig(length=4, extent=16, qk_clip=5.0, rel_clip=5.0, log_scale_floor=2, log_scale_alpha=0.5, conv_kernel=2)
    cfg = TransformerConfig(num_blocks=1, dim=64, hidden_dim=64, n_heads=6, n_kv_heads=2, norm_eps=1e-5, vocab_size=32, head_dim=64,
                            rope_theta=10000.0, rope_dim=0, v_head_dim=64, max_context=512, rel_attn=ra, sliding_window=300)
    rng, blk = np.random.default_rng(0), RelAttentionBlock(cfg)
    Tensor.realize(*(w.assign(Tensor(rng.standard_normal(w.shape).astype(np.float32) * 0.3)) for w in nn.state.get_parameters(blk)))
    cache = rng.standard_normal((2, 1, 2, 512, 64)).astype(np.float16)
    x = _rt(rng.standard_normal((1, 16, 64)).astype(np.float32))[:, :UOp.variable("toks", 1, 16).bind(7)]
    blk._init_state(x)
    outs = []
    with patch.object(llm_ops, "_run_kernel", wraps=llm_ops._run_kernel) as run_kernel:
      for slop in (1, 0):
        blk.cache_kv = Tensor(cache)
        blk.conv_states = {w: Tensor.zeros(s.shape, dtype=s.dtype).contiguous() for w, s in blk.conv_states.items()}
        Tensor.realize(blk.cache_kv, *blk.conv_states.values())
        with Context(SLOP=slop):
          outs.append(blk._attention(x, (UOp.variable("start_pos", 0, 511).bind(504),)).pad_to((1, 16, 64)).clone().numpy()[:, :7])
    self.assertEqual([c.args[0] for c in run_kernel.call_args_list].count("amd_flash_decode_rel"), 1)
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-3, atol=1e-3)

  def test_exact_rdna3_moe_iq(self):
    dev, tgt = self._require_amd()
    if tgt[0] != 11: self.skipTest("RDNA3 only")
    from slopkernels.bench import _dequant_rows_np, _iq_lut
    rng, mn, mk, tok, ne, qtype = np.random.default_rng(49), 256, 256, 16, 2, 18
    tile = rng.integers(0, 256, size=(ne, mn, 98), dtype=np.uint8)
    tile[..., :2] = np.array([0.01], dtype=np.float16).view(np.uint8)
    x_np = rng.normal(0, 0.3, (tok, mk)).astype(np.float32)
    x_t, w_u8, sel_t = Tensor(x_np), Tensor(tile.reshape(-1)), Tensor(np.array([1] * 14 + [-1, -1], dtype=np.int32))
    Tensor.realize(x_t, w_u8, sel_t)
    out = _qgemv(dev, w_u8, x_t, sel_t, _iq_lut(qtype, dev)[0], qtype=qtype, tokens=tok, out_features=mn, in_features=mk,
                 use_sel=1, arch=11, num_experts=ne)
    self.assertEqual({u.arg.name for u in out.uop.toposort(enter_calls=True) if u.op is Ops.SINK and u.arg},
                     {"amd_moe_route", "linear_quant_moe_wmma"})
    got = out.numpy()
    np.testing.assert_array_equal(got[14:], 0.0)
    _close(got[:14], x_np[:14] @ _dequant_rows_np(tile[1].reshape(-1), qtype, 0, mn, 98, mk).T, 4e-2, 5e-2)

  def test_exact_cdna_moe_mfma(self):
    dev, tgt = self._require_amd()
    if tgt[0] != 9: self.skipTest("CDNA only")
    from slopkernels.bench import _dequant_rows_np, _iq_lut
    rng, mn, mk, t_tok, topk, ne, qtype = np.random.default_rng(47), 256, 256, 16, 2, 36, 19
    tile = rng.integers(0, 256, size=(2, mn, 50), dtype=np.uint8)
    tile[:, :, :2] = np.array([0.05], dtype=np.float16).view(np.uint8)
    x_np, sel_np = rng.normal(0, 0.3, (t_tok, mk)).astype(np.float32), np.array([0] * 15 + [35] * 15 + [-1, -1], dtype=np.int32)
    x_t, w_u8, sel_t = Tensor(x_np), Tensor(np.tile(tile, (ne // 2, 1, 1)).reshape(-1)), Tensor(sel_np)
    Tensor.realize(x_t, w_u8, sel_t)
    out = _qgemv(dev, w_u8, x_t, sel_t, _iq_lut(qtype, dev)[0], qtype=qtype, tokens=t_tok * topk, x_rows=t_tok,
                 out_features=mn, in_features=mk, raw_bytes=int(w_u8.numel()), use_sel=1, x_share=topk, arch=9, num_experts=ne)
    self.assertEqual({u.arg.name for u in out.uop.toposort(enter_calls=True) if u.op is Ops.SINK and u.arg},
                     {"amd_moe_route", "linear_quant_moe_mfma"})
    got = out.numpy()
    for lo, hi, ti in ((0, 15, 0), (15, 30, 1)):
      w_ref = _dequant_rows_np(tile[ti].reshape(-1), qtype, 0, mn, 50, mk)
      _close(got[lo:hi], x_np[np.arange(lo, hi) // topk] @ w_ref.T, 4e-2, 5e-2)

  def test_exact_cdna_compressed_attn(self):
    dev, tgt = self._require_amd()
    if tgt[0] != 9: self.skipTest("CDNA required")
    from tinygrad.llm.model import CompressedAttentionBlock, IndexerConfig, TransformerConfig
    rng, B, H, D, S, S_win, P, K_sel, ratio, rope_dim, pos = np.random.default_rng(149), 1, 16, 192, 16, 32, 32, 8, 2, 32, 45
    q_np, kw_np = rng.normal(0, 0.3, (B, H, D)).astype(np.float32), rng.normal(0, 0.3, (B, S_win, D)).astype(np.float16)
    kp_np, sink_np = rng.normal(0, 0.3, (B, P, D)).astype(np.float16), rng.normal(0, 0.5, (H,)).astype(np.float32)
    idx_np = np.array([[0, 5, 11, 18, 21, -1, 3, -1]], dtype=np.int32)
    th = np.arange(80, dtype=np.float32)[:, None] / (10000.0 ** (np.arange(0, rope_dim, 2, dtype=np.float32) / rope_dim))[None, :]
    freqs_np = np.concatenate([np.cos(th), np.sin(th)], axis=-1)
    q_t, kw_t, kp_t, idx_t, sink_t, freqs_t = (Tensor(a) for a in (q_np, kw_np, kp_np, idx_np, sink_np, freqs_np))
    Tensor.realize(q_t, kw_t, kp_t, idx_t, sink_t, freqs_t)
    got = _krun("cdna_compressed_attn", (B, H, D), dev, q_t, kw_t, kp_t, idx_t, sink_t, freqs_t, UOp.const(pos),
                B=B, H=H, D=D, S=S, S_win=S_win, P=P, K_sel=K_sel, ratio=ratio, use_idx=1, C=4, F_len=80, rope_dim=rope_dim).numpy()
    def _rot(x:np.ndarray, sign:float) -> np.ndarray:
      out_r, c, s = x.copy(), freqs_np[pos, :rope_dim // 2], freqs_np[pos, rope_dim // 2:] * sign
      e, o = x[..., -rope_dim::2], x[..., -rope_dim + 1::2]
      out_r[..., -rope_dim::2], out_r[..., -rope_dim + 1::2] = e * c - o * s, o * c + e * s
      return out_r
    k_all = np.concatenate([kw_np[0, [p % S_win for p in range(pos + 1 - S, pos + 1)]],
                            kp_np[0, [int(i) for i in idx_np[0] if i >= 0]]], axis=0).astype(np.float32)
    sc = np.concatenate([(_rot(q_np[0], 1.0) @ k_all.T) * (D ** -0.5), sink_np[:, None]], axis=-1)
    p_w = np.exp(sc - sc.max(-1, keepdims=True))
    _close(got, _rot((p_w / p_w.sum(-1, keepdims=True))[:, :-1] @ k_all, -1.0)[None], 1e-2, 1e-2)
    from tinygrad import function
    from tinygrad.llm import ops as llm_ops
    cfg = TransformerConfig(num_blocks=1, dim=64, hidden_dim=64, n_heads=16, n_kv_heads=16, head_dim=64, q_lora_rank=64, o_groups=1,
                            o_lora_rank=64, norm_eps=1e-5, rope_theta=10000.0, rope_dim=32, v_head_dim=64, max_context=256, vocab_size=32,
                            sliding_window=16, compress_ratios=(1,), compress_rope_theta=10000.0, kv_source_layers=(0,),
                            indexer=IndexerConfig(n_heads=16, head_dim=32, top_k=8, kpool=1, rope_dim=32))
    blk = CompressedAttentionBlock(cfg, 1)
    blk._init_state(x1 := Tensor.zeros(1, 1, 64, device=dev))
    @function(precompile=True)
    def _attend_fn(b:CompressedAttentionBlock, x:Tensor) -> tuple[Tensor, Tensor]:
      y, m = b._attend(x, (40,), None)
      assert m is not None
      return y, m
    y_t, m_t = _attend_fn(blk, x1)
    self.assertEqual((m_t.dtype, m_t.shape), (dtypes.int32, (1, 1, 1, 8)))
    y_t.schedule_linear()  # verifies @function(precompile=True) + mask.clone() (no sibling AFTERs)
    self.assertEqual(blk._attend(Tensor.zeros(1, 8, 64, device=dev), (8,), None)[1].dtype, dtypes.bool)
    self.assertIsNone(llm_ops.compressed_attn(Tensor.zeros(1, 8, H, D, device=dev), kw_t, kp_t, None, sink_t, freqs_t, 0,
                                              sw=S, ratio=ratio, rope_dim=rope_dim))

  def test_slop_model_jits(self):
    from unittest.mock import patch
    from tinygrad import TinyJit, nn
    from tinygrad.llm.model import Transformer
    from tinygrad.llm.runner import LLMRunner
    from slopkernels.models import load_model
    def mk(): return TinyJit(lambda t, temp, sp: (t[:, 0:1] + 1).contiguous().realize())
    j1, j4, j8, w = mk(), mk(), mk(), {"w": Tensor.zeros(4, 4, device="CPU").realize()}
    m = LLMRunner({1: j1, 8: j8, 4: j4}, w, max_context=32, sw=4, ring=8)
    self.assertEqual(len(nn.state.get_parameters(m)), 1)
    for pf, exp in ((0, (2, 0, 0)), (3, (4, 2, 0)), (1, (6, 4, 2))):
      m.warmup(pf)
      self.assertEqual((j1.cnt, j4.cnt, j8.cnt), exp)
    toks = list(range(10))
    gen = m.generate(toks)
    self.assertEqual([next(gen), next(gen)], [9, 10])
    self.assertEqual((m.get_start_pos(toks + [1]), m.get_start_pos([99] + toks[1:]),
                      m.get_start_pos(list(range(6)) + [99]), m.get_start_pos(list(range(4)) + [88, 77])), (len(toks) - 1, 0, 6, 0))
    # consecutive rewinds after ring wrap must keep HWM so overwritten slots are not reused
    self.assertEqual(next(m.generate(list(range(7)))), 7)
    self.assertEqual((m.get_start_pos(list(range(7))), m.get_start_pos(list(range(5)))), (6, 0))
    for p, cs, exp in (([5, 6, 7], 1, 8), (list(range(10)), 99, 9)):
      m._cached_tokens.clear()
      self.assertEqual(next(m.generate(p, chunk_size=cs)), exp)
    # decode-only runner & mid-prefill abort truncation
    m_only = LLMRunner({1: (j_only := mk())}, w, max_context=32)
    m_only.warmup()
    self.assertEqual((j_only.cnt, next(m_only.generate([10, 11, 12]))), (2, 13))
    def boom(*_): raise RuntimeError("abort")
    m_err = LLMRunner({1: boom, 4: boom}, w, max_context=32)
    m_err._cached_tokens = [1, 2, 3, 4, 5]
    with self.assertRaises(RuntimeError): next(m_err.generate([1, 2, 9, 8]))
    self.assertEqual(m_err._cached_tokens, [1, 2])
    # fail-fast on draft, unsupported arch, and non-RDNA device
    with Context(SLOP=2):
      with self.assertRaises(AssertionError): Transformer.from_gguf("fake.gguf", draft="draft.gguf")
      with patch("tinygrad.llm.model.gguf_parse", return_value=({"general.architecture": "llama"}, {})):
        with self.assertRaises(NotImplementedError): Transformer.from_gguf("fake.gguf")
      with patch("tinygrad.llm.model.gguf_parse", return_value=({"general.architecture": "muse-glimmer"}, {})), Context(DEV="CPU"):
        with self.assertRaises(RuntimeError): Transformer.from_gguf("fake.gguf")
      with self.assertRaises(RuntimeError): load_model("muse-glimmer", {}, {"token_embd.weight": w["w"]})

  def _fake_gguf_builders(self, rng:np.random.Generator):
    entries, w_ref = {}, {}
    def add_q(name:str, outf:int, inf:int):
      raw = np.zeros((outf * inf // 32, 34), dtype=np.uint8)
      raw[:, :2], q = np.array([0.02], dtype=np.float16).view(np.uint8), rng.integers(-40, 40, size=(outf * inf // 32, 32), dtype=np.int8)
      raw[:, 2:] = q.view(np.uint8)
      w_ref[name] = Tensor((q.astype(np.float32) * np.float32(np.float16(0.02))).reshape(outf, inf), device="CPU").realize()
      entries[name] = (Tensor(raw.reshape(-1), device="CPU"), (outf, inf), 8)
    def add_f(name:str, shape:tuple[int, ...], mean:float=1.0, std:float=0.08):
      arr = rng.normal(mean, std, shape).astype(np.float32)
      w_ref[name] = Tensor(arr.astype(np.float16).astype(np.float32), device="CPU").realize()
      entries[name] = (Tensor(arr.view(np.uint8).reshape(-1), device="CPU"), shape, 0)
    return entries, w_ref, add_q, add_f

  def _make_muse_entries(self, rng:np.random.Generator, n_heads:int=1, n_kv:int=1, swa_pat:tuple[bool, ...]=(True, False), ctx:int=128):
    D, H_ffn, D_h, PV = 64, 64 * n_heads, 64, 64 * n_heads
    V, n_blk = PV - 4, len(swa_pat)
    kv = {"general.architecture": "muse-glimmer", "muse-glimmer.block_count": n_blk, "muse-glimmer.embedding_length": D,
          "muse-glimmer.feed_forward_length": H_ffn, "muse-glimmer.attention.head_count": n_heads, "muse-glimmer.attention.head_count_kv": n_kv,
          "muse-glimmer.attention.key_length": D_h, "muse-glimmer.vocab_size": V, "muse-glimmer.context_length": ctx,
          "muse-glimmer.attention.sliding_window": 16 if any(swa_pat) else 0, "muse-glimmer.attention.sliding_window_pattern": list(swa_pat),
          "muse-glimmer.rope.freq_base": 10000.0, "muse-glimmer.attention.layer_norm_rms_epsilon": 1e-6,
          "muse-glimmer.logit_scale": 1.0, "muse-glimmer.final_logit_softcapping": 30.0, "tokenizer.ggml.tokens": [str(i) for i in range(V)]}
    entries, w_ref, _add_q, _add_f = self._fake_gguf_builders(rng)
    for k in ("token_embd.weight", "output.weight"): _add_q(k, PV, D)
    _add_f("output_norm.weight", (D,))
    for i in range(n_blk):
      p = f"blk.{i}."
      for k in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"): _add_f(p + k + ".weight", (D,))
      for k in ("attn_q_norm", "attn_k_norm"): _add_f(p + k + ".weight", (D_h,))
      for k, o, inf in (("attn_q", n_heads*D_h, D), ("attn_k", n_kv*D_h, D), ("attn_v", n_kv*D_h, D), ("attn_gate", n_heads*D_h, D),
                        ("attn_output", D, n_heads*D_h), ("ffn_gate", H_ffn, D), ("ffn_up", H_ffn, D), ("ffn_down", D, H_ffn)):
        _add_q(p + k + ".weight", o, inf)
    return kv, entries, w_ref

  @staticmethod
  def _spy_logits(mod, vocab_size:int):
    from unittest.mock import patch
    from slopkernels.specs.ops import finalize_logits
    orig, buf = mod.sample, Tensor.empty(1, vocab_size, dtype=dtypes.float32).realize()
    def _s(lg:Tensor, temp:Tensor, vs:int, scale:float=1.0, softcap:float=0.0) -> Tensor:
      st = buf.assign(finalize_logits(lg, vs, scale, softcap)[:, :vs]).uop
      return Tensor(orig(lg, temp, vs, scale, softcap).uop.after(st))
    return patch.object(mod, "sample", _s), buf

  def _run_muse_equiv(self, shard:int, n_kv:int, seed:int, plen:int, steps:int, swa_pat:tuple[bool, ...]=(True,), ctx:int=128):
    from unittest.mock import patch
    from tinygrad.llm.model import Transformer
    from slopkernels.models import muse as muse_mod
    from slopkernels.specs.muse import MuseConfig, muse_spec
    kv, entries, w_ref = self._make_muse_entries(np.random.default_rng(seed), n_heads=shard, n_kv=n_kv, swa_pat=swa_pat, ctx=ctx)
    cfg = MuseConfig.from_kv(kv, w_ref, max_context=ctx)
    spy, lg_buf = self._spy_logits(muse_mod, cfg.vocab_size)
    with patch("tinygrad.llm.model.gguf_parse", return_value=(kv, entries)), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=ctx, shard=shard)
      prompt = [int(x) for x in np.random.default_rng(7 if shard == 1 else 9).integers(0, cfg.vocab_size, size=plen)]
      got, got_lg = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for _ in range(steps):
        next(gen)
        got_lg.append(lg_buf.numpy()[0].copy())
    ref_lg = muse_spec(Tensor([got[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :cfg.vocab_size].numpy()
    np.testing.assert_allclose(np.stack(got_lg), ref_lg[plen - 1:], rtol=2e-2, atol=5e-2)
    for tok, row in zip(got[plen:], ref_lg[plen - 1:]): self.assertLess(float(row.max() - row[tok]), 0.05)
    return model, kv, entries, ref_lg, prompt, lg_buf

  def test_muse_jits_equiv_to_spec(self):
    self._require_amd(no_cdna=True)
    from tinygrad import nn
    from slopkernels.models import load_model
    model, kv, entries, ref_lg, prompt, lg_buf = self._run_muse_equiv(shard=1, n_kv=1, seed=101, plen=66, steps=4)
    self.assertEqual((sorted(model.jits), model.ring, len(nn.state.get_parameters(model))), ([1, 32], 64, len(entries)))
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))
    with self.assertRaises(AssertionError): load_model("muse-glimmer", kv, model.weights, max_context=128, chunk_sizes=(1,))
    # consecutive rewinds after ring wrap (hwm=69, ring=64, sw=16): 48 reuses pos=47, then 17 must reset to pos=0
    for plen, exp_sp in ((48, 47), (17, 0)):
      self.assertEqual(model.get_start_pos(prompt[:plen]), exp_sp)
      tok = next(model.generate(list(prompt[:plen]), temperature=0.0))
      np.testing.assert_allclose(lg_buf.numpy()[0], ref_lg[plen - 1], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[plen - 1].max() - ref_lg[plen - 1, tok]), 0.05)

  def test_muse_jits_shard2(self):
    if _amd_target() is None or not DEV.interface.startswith("MOCK"): self.skipTest("MOCK AMD required")
    for n_kv, seed in ((2, 203), (1, 204)):
      with self.subTest(n_kv=n_kv): self._run_muse_equiv(shard=2, n_kv=n_kv, seed=seed, plen=4, steps=2, swa_pat=(False,), ctx=16)

  @unittest.skipIf(DEV.interface.startswith("MOCK"), "slow on MOCKGPU")
  def test_qwen35_jits_equiv_to_spec(self):
    self._require_amd(no_cdna=True)
    from unittest.mock import patch
    from tinygrad.llm.model import Transformer
    from slopkernels.models import qwen35 as qwen35_mod
    from slopkernels.specs.qwen35 import Qwen35Config, qwen35_spec
    rng = np.random.default_rng(301)
    D, H, H_kv, D_h, R_d, V, PV, K_c, H_k, H_v, D_k, D_v = 64, 1, 1, 64, 32, 60, 64, 4, 1, 1, 32, 32
    conv_ch = 2 * H_k * D_k + H_v * D_v
    kv = {"general.architecture": "qwen35", "qwen35.block_count": 2, "qwen35.embedding_length": D, "qwen35.feed_forward_length": D,
          "qwen35.attention.head_count": H, "qwen35.attention.head_count_kv": H_kv, "qwen35.attention.key_length": D_h,
          "qwen35.rope.dimension_count": R_d, "qwen35.vocab_size": V, "qwen35.context_length": 32,
          "qwen35.full_attention_interval": 2, "qwen35.rope.freq_base": 10000.0, "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
          "qwen35.ssm.conv_kernel": K_c, "qwen35.ssm.group_count": H_k, "qwen35.ssm.time_step_rank": H_v,
          "qwen35.ssm.state_size": D_k, "qwen35.ssm.inner_size": H_v * D_v, "tokenizer.ggml.tokens": [str(i) for i in range(V)]}
    entries, w_ref, _add_q, _add_f = self._fake_gguf_builders(rng)
    _add_f("token_embd.weight", (PV, D), 0.0, 0.2)
    _add_q("output.weight", PV, D)
    _add_f("output_norm.weight", (D,))
    for i in range(2):
      p = f"blk.{i}."
      for k in ("attn_norm", "post_attention_norm"): _add_f(p + k + ".weight", (D,))
      for k in ("ffn_gate", "ffn_up", "ffn_down"): _add_q(p + k + ".weight", D, D)
      if i == 0:
        _add_q(p + "attn_qkv.weight", conv_ch, D)
        _add_q(p + "attn_gate.weight", H_v * D_v, D)
        _add_f(p + "ssm_beta.weight", (H_v, D), 0.0, 0.2)
        _add_f(p + "ssm_alpha.weight", (H_v, D), 0.0, 0.2)
        _add_f(p + "ssm_dt.bias", (H_v,), 0.0, 0.2)
        _add_f(p + "ssm_a", (H_v,), -0.5, 0.1)
        _add_f(p + "ssm_conv1d.weight", (conv_ch, K_c), 0.0, 0.2)
        _add_f(p + "ssm_norm.weight", (D_v,))
        _add_q(p + "ssm_out.weight", D, H_v * D_v)
      else:
        _add_q(p + "attn_q.weight", 2 * H * D_h, D)
        for k in ("attn_k", "attn_v"): _add_q(p + k + ".weight", H_kv * D_h, D)
        _add_q(p + "attn_output.weight", D, H * D_h)
        for k in ("attn_q_norm", "attn_k_norm"): _add_f(p + k + ".weight", (D_h,))
    cfg = Qwen35Config.from_kv(kv, w_ref, max_context=32)
    spy, lg_buf = self._spy_logits(qwen35_mod, V)
    with patch("tinygrad.llm.model.gguf_parse", return_value=(kv, entries)), spy, Context(SLOP=2):
      model, _ = Transformer.from_gguf("fake.gguf", max_context=32)
      self.assertTrue(model.recurrent)
      prompt = [int(x) for x in np.random.default_rng(11).integers(0, V, size=5)]
      got, checks = list(prompt), []
      gen = model.generate(got, temperature=0.0)
      for i in range(4):
        tok = next(gen)
        checks.append((len(prompt) - 1 + i, tok, lg_buf.numpy()[0].copy()))
      # recurrent live-state reuse on extensions (also warms & hits captured prefill JIT), full reset on divergence
      self.assertEqual((model.get_start_pos(got + [1]), model.get_start_pos(prompt[:2])), (len(got) - 1, 0))
      seq = list(got)
      for extra in ([1, 2], [3, 4]):
        seq = seq + extra
        tok = next(model.generate(list(seq), temperature=0.0))
        checks.append((len(seq) - 1, tok, lg_buf.numpy()[0].copy()))
        seq = seq + [tok]
    ref_lg = qwen35_spec(Tensor([seq[:-1]], dtype=dtypes.int32, device="CPU"), w_ref, cfg)[0, :, :V].numpy()
    for pos, tok, got_lg in checks:
      np.testing.assert_allclose(got_lg, ref_lg[pos], rtol=2e-2, atol=5e-2)
      self.assertLess(float(ref_lg[pos].max() - ref_lg[pos, tok]), 0.05)
    self.assertTrue(all(j.cnt >= 3 for j in model.jits.values()))

if __name__ == "__main__":
  unittest.main()
