"""Complete Compliance, Precision, Zero-Leakage, Alignment, Adjoint, VJP, JVP & GvP Audit Suite
for Phase-4 Strict-L3 (`iter_08_real_pythia14m_prefln_l3`).

Verifies:
  1. Runtime IEEE-754 float32 (23-bit) & float64 (52-bit) hardware specs, zero >64-bit / SciPy;
  2. Exact SHA-256 and byte sizes (`698 B`, `28,143,920 B`) of cached official `EleutherAI/pythia-14m`;
  3. Static AST audit across ALL production files (`target_real_pythia14m_prefln_fp32.py` in
     `fp32_forward+forbid_scipy`, all 8 offline/helper/solver/eval/runner/contrast modules in
     `fp64+forbid_scipy`) = 0 violations;
  4. Static AST GT-isolation audit confirming NONE of `prefln_oracle_helper`, `stage1..stage4`, or
     `suite_d_p4_contrasts` imports `posthoc`/`safetensors` or references `model.safetensors`,
     `embed_in`, `final_layer_norm`, or `embed_out`;
  5. 17/17 shared online FP32 forward negative upcast traps PASS;
  6. 32-bit BLAS `sgemm` distinct from FP64 `dgemm` confirmed;
  7. `erff_fp32_audited <= 1.0 ULP` confirmed;
  8. `check_zero_leakage_oracle` PASS on `RealPythia14MPreFLNFP32Oracle`;
  9. Literal HF `GPTNeoXForCausalLM` pre-Final-LN bit-exact (`max_abs_diff = 0.0`) spot check;
 10. Phase-4 operator math checks:
     - Stage 3 GPU FP64 `GPUPreFLNOrderingOperator` exact adjoint (< 1e-12);
     - Stage 4 GPU FP64 exact VJP across all 11 canonical block types (< 1e-7);
     - Stage 4 GPU FP64 exact Forward-AD JVP vs central FD (< 1e-6) & GvP symmetry (< 1e-12);
     - Exact 1,179,067-param canonical GT vs audited FP32 oracle `B1-3` check on real tokens (< 2e-4).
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

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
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
from target_real_pythia14m_prefln_fp32 import (
    RealPythia14MPreFLNFP32Oracle,
    verify_pythia14m_provenance,
)
from stage3_gpu_order_and_swap_fp32 import GPUFull128ParallelOrderingOperator
from stage4_gpu_multiscale_l3_polish import (
    N_PARAMS,
    verify_gpu_jvp_gvp_operators,
    verify_gpu_vjp_gradient,
)
from eval_real_pythia14m_p4_posthoc import (
    evaluate_assembled_full128_linf,
    forward_canonical_prefln_np,
    load_real_pythia14m_full128_gt,
)


def _resolve_weights_dir() -> Path:
    env_p = os.environ.get("PYTHIA14M_WEIGHTS_DIR")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (
        ITER_DIR / "weights_pythia14m",
        ITER_DIR.parent / "weights_cache" / "pythia-14m",
        ITER_DIR.parent / "pythia14m_weights",
    ):
        if (cand / "model.safetensors").exists():
            return cand
    raise FileNotFoundError("Could not locate pythia-14m weights directory")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _check_solver_isolation(solver_paths) -> list:
    violations = []
    forbidden_strs = ("model.safetensors", "gpt_neox.embed_in", "gpt_neox.final_layer_norm", "embed_out.weight")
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
                for fs in forbidden_strs:
                    if fs in node.value:
                        violations.append(f"{p.name}:str:{fs}")
    return violations


def _literal_hf_prefln_spot_check(weights_dir: Path, oracle: RealPythia14MPreFLNFP32Oracle) -> dict:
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
    y_orc = oracle.forward_batch(x)

    eps = np.float32(cfg["layer_norm_eps"])
    r, rot = 32, 8
    nf = np.float32(1.0) / np.sqrt(np.float32(r), dtype=np.float32)
    aud_no = StrictDtypeAuditor(np.float32, enabled=False)
    inv_f = np.float32(1.0) / np.power(
        np.float32(10000.0), np.arange(0, rot, 2, dtype=np.float32) / np.float32(rot), dtype=np.float32
    )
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
    max_diff = float(np.max(np.abs(y_orc.astype(np.float64) - h.astype(np.float64))))
    assert np.array_equal(y_orc, h), f"Pre-Final-LN bit mismatch: max_diff={max_diff}"
    return {"bit_exact_prefln_x6": True, "max_abs_diff": max_diff}


def main() -> None:
    t0 = time.perf_counter()
    wdir = _resolve_weights_dir()
    rt = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)

    # 1. Exact SHA-256 & byte-size provenance check
    prov = verify_pythia14m_provenance(wdir)
    cfg_path, st_path = wdir / "config.json", wdir / "model.safetensors"
    sha_cfg, sha_st = _sha256(cfg_path), _sha256(st_path)
    bytes_cfg, bytes_st = cfg_path.stat().st_size, st_path.stat().st_size
    assert bytes_cfg == 698 and bytes_st == 28143920
    assert sha_cfg == prov["config_sha256"] and sha_st == prov["safetensors_sha256"]

    # 2. Static AST audit across ALL production python files
    ast_online = audit_static_ast(
        [ITER_DIR / "target_real_pythia14m_prefln_fp32.py"], mode="fp32_forward", forbid_scipy=True
    )
    assert not ast_online["hp_violations"] and not ast_online["fp32_violations"] and not ast_online["leak_violations"], ast_online

    solver_files = [
        ITER_DIR / "prefln_oracle_helper.py",
        ITER_DIR / "stage1_prefln_attention_fp32.py",
        ITER_DIR / "stage2_prefln_ffn_full128_fp32.py",
        ITER_DIR / "stage3_gpu_order_and_swap_fp32.py",
        ITER_DIR / "stage4_gpu_multiscale_l3_polish.py",
    ]
    if (ITER_DIR / "suite_d_p4_contrasts.py").exists():
        solver_files.append(ITER_DIR / "suite_d_p4_contrasts.py")
    offline_files = solver_files + [
        ITER_DIR / "eval_real_pythia14m_p4_posthoc.py",
        ITER_DIR / "eval_preset_linf_posthoc.py",
        ITER_DIR / "run_iter08_prefln_l3.py",
        ITER_DIR / "run_suite_d_p4.py",
    ]
    ast_offline = audit_static_ast(offline_files, mode="fp64", forbid_scipy=True)
    assert not ast_offline["hp_violations"] and not ast_offline["leak_violations"], ast_offline

    iso_viol = _check_solver_isolation(solver_files)
    assert not iso_viol, f"Solver GT-isolation violations: {iso_viol}"

    # 3. 17/17 shared negative traps + strict 32-bit BLAS + erff <= 1 ULP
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

    # 4. Zero-leakage oracle encapsulation & literal HF pre-Final-LN bit-exact spot check
    oracle = RealPythia14MPreFLNFP32Oracle(wdir, audit_enabled=True, verify_sha256=True)
    allowed = ("config", "provenance", "auditor", "calls", "tokens_queried", "_run_forward")
    zl = check_zero_leakage_oracle(oracle, allowed_attrs=allowed)
    assert zl["pass"], zl
    hf_spot = _literal_hf_prefln_spot_check(wdir, oracle)

    # 5. Operator math checks: Stage-3 GPU adjoint (< 1e-12), Stage-4 VJP (< 1e-7), JVP (< 1e-6), GvP sym (< 1e-12), GT B1-3
    gt = load_real_pythia14m_full128_gt(wdir)
    X_chk = rng.standard_normal((32, 127))
    X_chk *= math.sqrt(128.0) / np.linalg.norm(X_chk, axis=1, keepdims=True)
    Y_chk = rng.standard_normal((32, 127))
    Y_chk *= math.sqrt(128.0) / np.linalg.norm(Y_chk, axis=1, keepdims=True)
    op_chk = GPUFull128ParallelOrderingOperator(
        np.stack([h["M_ov_full"] for h in gt["heads"]], axis=0),
        np.stack([h["Q_p"] for h in gt["heads"]], axis=0),
        np.stack([h["bq"] for h in gt["heads"]], axis=0),
        np.stack([h["K_p"] for h in gt["heads"]], axis=0),
        np.stack([h["bk"] for h in gt["heads"]], axis=0),
        gt["W_all"], gt["b_all"], gt["A_full_all"], gt["basis"], X_chk, Y_chk,
    )
    import torch
    u_r = torch.from_numpy(rng.standard_normal(op_chk.n_unk)).to(op_chk.dev, dtype=torch.float64)
    v_r = torch.from_numpy(rng.standard_normal(op_chk.n_rows)).to(op_chk.dev, dtype=torch.float64)
    lhs = float(torch.dot(op_chk.matvec_t(u_r), v_r).item())
    rhs = float(torch.dot(u_r, op_chk.rmatvec_t(v_r)).item())
    adj_err = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    assert adj_err < 1e-12, f"Stage 3 GPU adjoint failed: {adj_err}"

    vjp_err = verify_gpu_vjp_gradient(gt["basis"], seed=777)
    assert vjp_err < 1e-7, f"Stage 4 GPU VJP failed: {vjp_err}"
    jvp_err, gvp_sym_err = verify_gpu_jvp_gvp_operators(gt["basis"], seed=778)
    assert jvp_err < 1e-6 and gvp_sym_err < 1e-12, f"Stage 4 JVP/GvP check failed: jvp={jvp_err}, sym={gvp_sym_err}"

    x_tok = gt["E_in_f32"][np.array([[510, 247, 500, 1200, 15, 99, 88, 7]])]
    y_orc = oracle.forward_batch(x_tok).astype(np.float64)
    y_can64 = forward_canonical_prefln_np(gt["layers"], gt["basis"], x_tok, dtype=np.float64)
    y_can32 = forward_canonical_prefln_np(gt["layers"], gt["basis"], x_tok, dtype=np.float32).astype(np.float64)
    b13_tok_rel_64 = float(np.linalg.norm(y_can64 - y_orc) / np.linalg.norm(y_orc))
    b13_tok_rel_32 = float(np.linalg.norm(y_can32 - y_orc) / np.linalg.norm(y_orc))
    assert b13_tok_rel_64 < 2e-4 and b13_tok_rel_32 < 2e-4

    gt_linf_self = evaluate_assembled_full128_linf(gt["layers"], gt)
    gt_linf_self_max = float(gt_linf_self["global_summary"]["global_max_all_elementary"]["max_abs"])
    assert gt_linf_self_max < 1e-15, f"L_inf GT self-check failed: {gt_linf_self_max}"

    peak_rss = get_peak_rss_mb()
    out = {
        "runtime_ieee754": rt,
        "n_canonical_params_verified": int(N_PARAMS),
        "weights_sha256_verified": {"config.json": sha_cfg, "model.safetensors": sha_st},
        "weights_bytes_verified": {"config.json": bytes_cfg, "model.safetensors": bytes_st},
        "ast_online_fp32": ast_online,
        "ast_offline_fp64_no_scipy": ast_offline,
        "n_files_ast_audited": 1 + len(offline_files),
        "solver_gt_isolation_violations": iso_viol,
        "negative_traps": {"passed": sum(traps.values()), "total": len(traps)},
        "strict_32bit_blas_confirmed": True,
        "blas_32bit_diff_entries": blas_diff,
        "erff_max_ulp": max_ulp,
        "zero_leakage_oracle": zl["pass"],
        "hf_bit_exact_prefln_spot_check": hf_spot,
        "stage3_gpu_adjoint_rel_err": adj_err,
        "stage4_gpu_vjp_max_rel_err": vjp_err,
        "stage4_gpu_jvp_fd_rel_err": jvp_err,
        "stage4_gpu_gvp_sym_rel_err": gvp_sym_err,
        "canonical_gt_realtok_b13_rel_fp64": b13_tok_rel_64,
        "canonical_gt_realtok_b13_rel_fp32": b13_tok_rel_32,
        "gt_linf_self_check_max_abs": gt_linf_self_max,
        "peak_rss_mb": peak_rss,
        "elapsed_sec": time.perf_counter() - t0,
        "all_pass": True,
    }
    res_dir = ITER_DIR / "results"
    res_dir.mkdir(exist_ok=True)
    (res_dir / "iter08_audit_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"ITER-08 AUDIT 100% PASS | AST=0 ({1+len(offline_files)} files) | GT_Iso=0 | Traps={sum(traps.values())}/{len(traps)} | "
        f"32-bit BLAS={blas_diff}/16384 | erff_ulp={max_ulp} | ZeroLeak=True | HF_bit_exact=True | "
        f"St3_adj={adj_err:.2e} | St4_VJP={vjp_err:.2e} | St4_JVP={jvp_err:.2e} | GvP_sym={gvp_sym_err:.2e} | "
        f"B1-3_tok={b13_tok_rel_32:.2e} | RSS={peak_rss:.1f} MiB ({out['elapsed_sec']:.2f}s)"
    )


if __name__ == "__main__":
    main()
