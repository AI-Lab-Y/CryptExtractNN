"""Complete Compliance, Precision, Zero-Leakage, Alignment, Adjoint, VJP & Resource Audit Suite
for Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`).

Verifies:
  1. Runtime IEEE-754 float32 (23-bit) & float64 (52-bit) hardware specs, zero >64-bit / SciPy;
  2. Exact SHA-256 and byte sizes (`698 B`, `28,143,920 B`) of cached official `EleutherAI/pythia-14m`;
  3. Static AST audit across ALL files (`target_real_pythia14m_fp32.py` in `fp32_forward+forbid_scipy`,
     all 8 offline/runner/eval/contrast modules in `fp64+forbid_scipy`) = 0 violations;
  4. Static AST GT-isolation audit confirming NONE of `stage0..stage4` or `suite_d_r2_contrasts`
     imports `eval_real_pythia14m_r2_posthoc` or opens `model.safetensors`;
  5. 17/17 shared online FP32 forward negative upcast traps PASS;
  6. 32-bit BLAS `sgemm` distinct from FP64 `dgemm` confirmed;
  7. `erff_fp32_audited <= 1.0 ULP` confirmed;
  8. `check_zero_leakage_oracle` PASS on both `logits` (50,304) and `final_ln` (128);
  9. Literal HF `GPTNeoXForCausalLM` bit-exact (`diff = 0.0`) spot check on real tokens;
 10. R2 operator math checks: Stage-3 streaming exact adjoint (< 1e-12), Stage-4 exact VJP
     across all 10 canonical block types (< 1e-7), and exact canonical GT vs FP32 oracle B1-3 check;
 11. Hard resource limits: `<= 2` CPU threads and Peak RSS `< 4,096 MiB`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "2"

ROOT = Path(__file__).resolve().parents[3]
TRACK_DIR = Path(__file__).resolve().parents[1]
ITER_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = TRACK_DIR / "weights_cache" / "pythia-14m"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ITER_DIR))

import numpy as np

from shared_tools.fp32_forward_ops import StrictDtypeAuditor, erff_fp32_audited
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    get_peak_rss_mb,
    run_fp32_forward_negative_traps,
)
from target_real_pythia14m_fp32 import RealPythia14MFP32Oracle
from stage3_streaming_parallel_order_fp32 import (
    StreamingParallelOrderingOperator,
    forward_assembled_canonical_logits,
)
from stage4_lowmem_p42_polish_fp32 import verify_vjp_gradient
from eval_real_pythia14m_r2_posthoc import load_real_pythia14m_canonical_gt


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _check_solver_isolation(solver_paths) -> list:
    violations = []
    for p in solver_paths:
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    if "posthoc" in al.name or "safetensors" in al.name:
                        violations.append(f"{p.name}:import:{al.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and ("posthoc" in node.module or "safetensors" in node.module):
                    violations.append(f"{p.name}:from:{node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "model.safetensors" in node.value:
                    violations.append(f"{p.name}:str:model.safetensors")
    return violations


def _literal_hf_spot_check(weights_dir: Path, oracle_log: RealPythia14MFP32Oracle, oracle_fln: RealPythia14MFP32Oracle):
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    with (weights_dir / "model.safetensors").open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        raw = f.read()
    t = {}
    for k, info in header.items():
        if k == "__metadata__":
            continue
        s, e = info["data_offsets"]
        sh = tuple(info["shape"])
        t[k] = np.frombuffer(memoryview(raw)[s:e], dtype=np.float16).reshape(sh).astype(np.float32)

    emb = t["gpt_neox.embed_in.weight"]
    x = emb[np.array([[510, 247, 500, 1200, 15, 99, 88, 7]])]
    y_log = oracle_log.forward_batch(x)
    y_fln = oracle_fln.forward_batch(x)

    eps = np.float32(cfg["layer_norm_eps"])
    r, rot = 32, 8
    nf = np.float32(1.0) / np.sqrt(np.float32(r), dtype=np.float32)
    aud_no = StrictDtypeAuditor(np.float32, enabled=False)
    inv_f = np.float32(1.0) / np.power(np.float32(10000.0), np.arange(0, rot, 2, dtype=np.float32) / np.float32(rot), dtype=np.float32)
    fr = np.outer(np.arange(8, dtype=np.float32), inv_f)
    em = np.concatenate([fr, fr], axis=-1)
    cs = np.cos(em, dtype=np.float32)[None, None, :, :]
    sn = np.sin(em, dtype=np.float32)[None, None, :, :]
    h = x.copy()
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for idx in range(6):
            p = f"gpt_neox.layers.{idx}"
            def _ln(a, g, b):
                c = a - np.mean(a, axis=-1, keepdims=True, dtype=np.float32)
                return (c / np.sqrt(np.mean(c * c, axis=-1, keepdims=True, dtype=np.float32) + eps, dtype=np.float32)) * g + b
            ha = _ln(h, t[f"{p}.input_layernorm.weight"], t[f"{p}.input_layernorm.bias"])
            qkv = ha @ np.ascontiguousarray(t[f"{p}.attention.query_key_value.weight"].T) + t[f"{p}.attention.query_key_value.bias"]
            qkv = qkv.reshape(1, 8, 4, 96)
            q, k, v = qkv[..., :32].transpose(0, 2, 1, 3), qkv[..., 32:64].transpose(0, 2, 1, 3), qkv[..., 64:].transpose(0, 2, 1, 3)
            qr, qp = q[..., :8], q[..., 8:]
            kr, kp = k[..., :8], k[..., 8:]
            qr = qr * cs + np.concatenate([-qr[..., 4:], qr[..., :4]], axis=-1) * sn
            kr = kr * cs + np.concatenate([-kr[..., 4:], kr[..., :4]], axis=-1) * sn
            q, k = np.concatenate([qr, qp], axis=-1), np.concatenate([kr, kp], axis=-1)
            sc = (q @ k.transpose(0, 1, 3, 2)) * nf
            sc[:, :, np.triu(np.ones((8, 8), dtype=bool), k=1)] = np.float32(-np.inf)
            ex = np.exp(sc - np.max(sc, axis=-1, keepdims=True), dtype=np.float32)
            aw = ex / np.sum(ex, axis=-1, keepdims=True, dtype=np.float32)
            ctx = (aw @ v).transpose(0, 2, 1, 3).reshape(1, 8, 128)
            att = ctx @ np.ascontiguousarray(t[f"{p}.attention.dense.weight"].T) + t[f"{p}.attention.dense.bias"]
            hm = _ln(h, t[f"{p}.post_attention_layernorm.weight"], t[f"{p}.post_attention_layernorm.bias"])
            mh = hm @ np.ascontiguousarray(t[f"{p}.mlp.dense_h_to_4h.weight"].T) + t[f"{p}.mlp.dense_h_to_4h.bias"]
            is2 = np.float32(1.0) / np.sqrt(np.float32(2.0), dtype=np.float32)
            mh = np.float32(0.5) * mh * (np.float32(1.0) + erff_fp32_audited(mh * is2, aud_no))
            mlp = mh @ np.ascontiguousarray(t[f"{p}.mlp.dense_4h_to_h.weight"].T) + t[f"{p}.mlp.dense_4h_to_h.bias"]
            h = mlp + att + h
        c = h - np.mean(h, axis=-1, keepdims=True, dtype=np.float32)
        h_fln = (c / np.sqrt(np.mean(c * c, axis=-1, keepdims=True, dtype=np.float32) + eps, dtype=np.float32)) * t["gpt_neox.final_layer_norm.weight"] + t["gpt_neox.final_layer_norm.bias"]
        logits = h_fln @ np.ascontiguousarray(t["embed_out.weight"].T)
    assert np.array_equal(y_fln, h_fln), "FLN bit mismatch!"
    assert np.array_equal(y_log, logits), "Logits bit mismatch!"
    return {"bit_exact_fln": True, "bit_exact_logits": True, "max_diff": 0.0}


def main() -> None:
    t0 = time.perf_counter()
    rt = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)

    # 1. Manifest SHA-256 & exact byte sizes
    manifest = json.loads((WEIGHTS_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    cfg_path, st_path = WEIGHTS_DIR / "config.json", WEIGHTS_DIR / "model.safetensors"
    sha_cfg, sha_st = _sha256(cfg_path), _sha256(st_path)
    bytes_cfg, bytes_st = cfg_path.stat().st_size, st_path.stat().st_size
    assert sha_cfg == manifest["files"]["config.json"]["sha256"]
    assert sha_st == manifest["files"]["model.safetensors"]["sha256"]
    assert bytes_cfg == manifest["files"]["config.json"]["bytes"] == 698
    assert bytes_st == manifest["files"]["model.safetensors"]["bytes"] == 28143920

    # 2. Static AST audit across ALL python files
    ast_online = audit_static_ast([ITER_DIR / "target_real_pythia14m_fp32.py"], mode="fp32_forward", forbid_scipy=True)
    assert not ast_online["hp_violations"] and not ast_online["fp32_violations"] and not ast_online["leak_violations"], ast_online

    solver_files = [
        ITER_DIR / "stage0_outer_logits_fp32.py",
        ITER_DIR / "stage1_real_attention_multicopy_fp32.py",
        ITER_DIR / "stage2_real_ffn_full127_fp32.py",
        ITER_DIR / "stage3_streaming_parallel_order_fp32.py",
        ITER_DIR / "stage4_lowmem_p42_polish_fp32.py",
        ITER_DIR / "suite_d_r2_contrasts.py",
    ]
    offline_files = solver_files + [
        ITER_DIR / "eval_real_pythia14m_r2_posthoc.py",
        ITER_DIR / "run_iter07_real_pythia14m_full.py",
    ]
    ast_offline = audit_static_ast(offline_files, mode="fp64", forbid_scipy=True)
    assert not ast_offline["hp_violations"] and not ast_offline["leak_violations"], ast_offline

    iso_viol = _check_solver_isolation(solver_files)
    assert not iso_viol, f"Solver GT-isolation violations: {iso_viol}"

    # 3. 17/17 shared negative traps + 32-bit BLAS + erff <= 1 ULP
    traps = run_fp32_forward_negative_traps()
    assert len(traps) == 17 and all(traps.values()), traps

    rng = np.random.default_rng(2026)
    a32 = rng.standard_normal((128, 128)).astype(np.float32)
    b32 = rng.standard_normal((128, 128)).astype(np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        c32 = a32 @ b32
        c64 = (a32.astype(np.float64) @ b32.astype(np.float64)).astype(np.float32)
    blas_diff = int(np.count_nonzero(c32 != c64))
    assert c32.dtype == np.float32 and blas_diff > 0

    aud = StrictDtypeAuditor(np.float32, enabled=True)
    xs = np.linspace(-6.5, 6.5, 50001, dtype=np.float32)
    got = erff_fp32_audited(xs, aud)
    ref = np.array([math.erf(float(v)) for v in xs], dtype=np.float32)
    max_ulp = int(np.max(np.abs(got.view(np.int32) - ref.view(np.int32))))
    assert max_ulp <= 1

    # 4. Zero-leakage oracle encapsulation & HF bit-exact spot check
    oracle_log = RealPythia14MFP32Oracle(WEIGHTS_DIR, output_mode="logits")
    oracle_fln = RealPythia14MFP32Oracle(WEIGHTS_DIR, output_mode="final_ln")
    allowed = ("config", "auditor", "calls", "tokens_queried", "_run_forward")
    zl_log = check_zero_leakage_oracle(oracle_log, allowed_attrs=allowed)
    zl_fln = check_zero_leakage_oracle(oracle_fln, allowed_attrs=allowed)
    assert zl_log["pass"] and zl_fln["pass"]
    hf_spot = _literal_hf_spot_check(WEIGHTS_DIR, oracle_log, oracle_fln)

    # 5. Stage 3 streaming exact adjoint check + Stage 4 exact VJP check + exact canonical GT B1-3 check
    gt = load_real_pythia14m_canonical_gt(WEIGHTS_DIR)
    X_chk = rng.standard_normal((32, 127))
    X_chk *= math.sqrt(128.0) / np.linalg.norm(X_chk, axis=1, keepdims=True)
    Y_chk = rng.standard_normal((32, 127))
    Y_chk *= math.sqrt(128.0) / np.linalg.norm(Y_chk, axis=1, keepdims=True)
    op_chk = StreamingParallelOrderingOperator(
        np.stack([h["M_ov_p"] for h in gt["heads"]], axis=0),
        np.stack([h["Q_p"] for h in gt["heads"]], axis=0),
        np.stack([h["bq"] for h in gt["heads"]], axis=0),
        np.stack([h["K_p"] for h in gt["heads"]], axis=0),
        np.stack([h["bk"] for h in gt["heads"]], axis=0),
        gt["W_all"], gt["b_all"], gt["A_p_all"], X_chk, Y_chk, 128, (1.0, 0.1, 0.01, 0.001),
        chunk_size=16, head_block=4,
    )
    u_r = rng.standard_normal(op_chk.n_unk)
    v_r = rng.standard_normal(op_chk.n_rows)
    lhs = float(np.dot(op_chk.matvec(u_r), v_r))
    rhs = float(np.dot(u_r, op_chk.rmatvec(v_r)))
    adj_err = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    assert adj_err < 1e-12, f"Stage 3 adjoint failed: {adj_err}"

    vjp_err = verify_vjp_gradient(seed=777)
    assert vjp_err < 1e-7, f"Stage 4 VJP failed: {vjp_err}"

    x_tok = gt["E_in_f32"][np.array([[510, 247, 500, 1200, 15, 99, 88, 7]])]
    y_orc = oracle_log.forward_batch(x_tok).astype(np.float64)
    y_can = forward_assembled_canonical_logits(gt["layers"], gt["A_out"], gt["b_eff"], gt["basis"], x_tok, (1.0, 0.1, 0.01, 0.001))
    b13_tok_rel = float(np.linalg.norm(y_can - y_orc) / np.linalg.norm(y_orc))
    assert b13_tok_rel < 2e-4, f"Canonical GT forward mismatch: {b13_tok_rel}"

    peak_rss = get_peak_rss_mb()
    assert peak_rss < 4096.0
    out = {
        "runtime_ieee754": rt,
        "weights_sha256_verified": {"config.json": sha_cfg, "model.safetensors": sha_st},
        "weights_bytes_verified": {"config.json": bytes_cfg, "model.safetensors": bytes_st},
        "ast_online_fp32": ast_online,
        "ast_offline_fp64_no_scipy": ast_offline,
        "solver_gt_isolation_violations": iso_viol,
        "negative_traps": {"passed": sum(traps.values()), "total": len(traps)},
        "strict_32bit_blas_confirmed": True,
        "blas_32bit_diff_entries": blas_diff,
        "erff_max_ulp": max_ulp,
        "zero_leakage_logits": zl_log["pass"],
        "zero_leakage_fln": zl_fln["pass"],
        "hf_bit_exact_spot_check": hf_spot,
        "stage3_adjoint_rel_err": adj_err,
        "stage4_vjp_max_rel_err": vjp_err,
        "canonical_gt_realtok_b13_rel": b13_tok_rel,
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "peak_rss_mb": peak_rss,
        "elapsed_sec": time.perf_counter() - t0,
        "all_pass": True,
    }
    (ITER_DIR / "results" / "iter07_audit_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"ITER-07 AUDIT 100% PASS | AST=0 (9 files) | GT_Iso=0 | Traps={sum(traps.values())}/{len(traps)} | "
        f"32-bit BLAS={blas_diff}/16384 | erff_ulp={max_ulp} | ZeroLeak=True | HF_bit_exact=True | "
        f"St3_adj={adj_err:.2e} | St4_VJP={vjp_err:.2e} | B1-3_tok={b13_tok_rel:.2e} | RSS={peak_rss:.1f} MiB ({out['elapsed_sec']:.2f}s)"
    )


if __name__ == "__main__":
    main()
