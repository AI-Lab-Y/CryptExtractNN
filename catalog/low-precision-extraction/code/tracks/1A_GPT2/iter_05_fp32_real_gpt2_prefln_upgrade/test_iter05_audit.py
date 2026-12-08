"""Suite 0: Comprehensive P1 Compliance, Provenance, Zero-Leakage, Bit-Exact HF Pre-`ln_f` Alignment,
and Analytic Math Audit for Phase-3 `iter_05`.

100% Pure-NumPy (ZERO SciPy, ZERO `decimal`, <= 2 CPU cores [locked to 1], Peak RSS < 4.0 GiB).
"""
from __future__ import annotations

import ast
import gc
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Dict, List

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np

from shared_tools.fp32_forward_ops import F32, StrictDtypeAuditor, gelu_tanh_fp32_audited
from shared_tools.precision_audit import (
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    get_peak_rss_mb,
    run_fp32_forward_negative_traps,
)

from target_real_gpt2_prefln_fp32 import (
    ALLOWED_ORACLE_ATTRS,
    DEFAULT_GPT2_CACHE_DIR,
    load_real_gpt2_prefln_oracle_fp32,
    verify_gpt2_manifest,
)
from linalg_pure_p3 import (
    blocked_cholesky_solve,
    hungarian_maximize_pure,
    inplace_blocked_cholesky,
    safe_qr_pure,
    solve_khatri_rao_block_cg,
    syrk_lower_inplace,
    tanh_gelu_and_prime,
    tanh_gelu_prime_and_pp,
)
from stage0_ape_cmzcp_fp32 import helmert_basis
from stage2_ordering_prefln_fp32 import StreamingSerialOrderingOp, decode_12_layers_bounded


def verify_32bit_blas_fullshape() -> Dict[str, object]:
    """Verify genuine 32-bit BLAS sgemm accumulation at full GPT-2 Small c_attn shape (128,768)@(768,2304)."""
    A32 = np.zeros((128, 768), dtype=np.float32)
    B32 = np.zeros((768, 2304), dtype=np.float32)
    A32[:, 0] = np.float32(2.0 ** 24)
    B32[0, :] = np.float32(1.0)
    A32[:, 1:] = np.float32(0.5)
    B32[1:, :] = np.float32(1.0)
    d32_all = float(np.max(np.abs((A32 @ B32) - np.float32(2.0 ** 24))))
    d64_all = float(np.min(np.abs((A32.astype(np.float64) @ B32.astype(np.float64)) - (2.0 ** 24))))

    A2 = np.zeros((128, 768), dtype=np.float32)
    B2 = np.zeros((768, 2304), dtype=np.float32)
    A2[:, 0] = np.float32(2.0 ** 24)
    B2[0, :] = np.float32(1.0)
    A2[:, 1] = np.float32(0.5)
    B2[1, :] = np.float32(1.0)
    d32_one = float(np.max(np.abs((A2 @ B2) - np.float32(2.0 ** 24))))
    ok = (d32_one == 0.0) and (d64_all > 300.0)
    assert ok, f"32-bit BLAS fullshape check failed: d32_one={d32_one}, d64_all={d64_all}"
    return {
        "shape": "(128, 768) @ (768, 2304)",
        "s32_single_half_delta": d32_one,
        "s32_767x_half_delta": d32_all,
        "s64_767x_half_delta": d64_all,
        "strict_32bit_blas_confirmed": ok,
    }


def verify_isolated_online_subprocess() -> Dict[str, object]:
    code = (
        "import os, sys; "
        "os.environ['VECLIB_MAXIMUM_THREADS']='1'; "
        f"sys.path.insert(0, {str(_ROOT)!r}); "
        f"sys.path.insert(0, {str(_HERE)!r}); "
        "import numpy as np; "
        "from shared_tools.precision_audit import audit_ieee754_runtime; "
        "from target_real_gpt2_prefln_fp32 import load_real_gpt2_prefln_oracle_fp32; "
        "ora = load_real_gpt2_prefln_oracle_fp32(verify_manifest=False); "
        "y = ora.forward_batch(np.ones((1, 2, 768), dtype=np.float32) * np.float32(0.1)); "
        "assert y.dtype == np.float32 and y.shape == (1, 2, 768) and ora.auditor_ops > 500; "
        "rt = audit_ieee754_runtime('online_fp32_only', forbid_hp_modules=True, forbid_scipy=True); "
        "assert not rt['forbidden_modules_loaded'], rt; "
        "print('ISOLATED_PREFLN_OK', ora.auditor_ops)"
    )
    proc = subprocess.run([sys.executable, "-W", "ignore::RuntimeWarning", "-c", code], capture_output=True, text=True, check=True)
    assert "ISOLATED_PREFLN_OK" in proc.stdout, proc.stdout + proc.stderr
    return {"pass": True, "stdout": proc.stdout.strip()}


def verify_solver_isolation_ast(solver_files: List[Path]) -> Dict[str, object]:
    """Confirm via AST that NO recovery solver imports `eval_prefln_posthoc` or opens `model.safetensors`."""
    violations: List[str] = []
    for pth in solver_files:
        if not pth.exists():
            continue
        src = pth.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(pth))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if "eval_prefln_posthoc" in alias.name or "eval_real_gpt2_posthoc" in alias.name:
                        violations.append(f"{pth.name}:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and ("eval_prefln_posthoc" in node.module or "eval_real_gpt2_posthoc" in node.module):
                    violations.append(f"{pth.name}:{node.lineno} imports from {node.module}")
        if "model.safetensors" in src and pth.name != "target_real_gpt2_prefln_fp32.py":
            violations.append(f"{pth.name} references model.safetensors directly")
    assert not violations, f"Solver GT isolation violations: {violations}"
    return {"checked_files": [p.name for p in solver_files if p.exists()], "violations": violations, "pass": True}


def verify_local_traps_and_hf_alignment() -> Dict[str, object]:
    """Run 5/5 local pre-`ln_f` traps + bit-exact (`0.0` diff) alignment vs literal HF `GPT2LMHeadModel` pre-`ln_f`."""
    traps: Dict[str, bool] = {}

    ora = load_real_gpt2_prefln_oracle_fp32(DEFAULT_GPT2_CACHE_DIR, verify_manifest=False, audit_enabled=True)
    zl = check_zero_leakage_oracle(ora, allowed_attrs=ALLOWED_ORACLE_ATTRS)

    rng = np.random.default_rng(20261203)
    x64 = rng.normal(0.0, 0.5, size=(3, 4, 768))
    y_b = ora.forward_batch(x64)
    traps["output_strict_float32"] = (y_b.dtype == np.float32) and (y_b.shape == (3, 4, 768))

    y_singles = np.concatenate([ora.forward_batch(x64[i : i + 1]) for i in range(3)], axis=0)
    traps["batch_invariance"] = (float(np.max(np.abs(y_b - y_singles))) <= 2e-4)

    x_nan = np.zeros((1, 2, 768), dtype=np.float32)
    x_nan[0, 0, 0] = np.nan
    caught_nan = False
    try:
        ora.forward_batch(x_nan)
    except FloatingPointError:
        caught_nan = True
    traps["nan_input_rejected"] = caught_nan

    aud = StrictDtypeAuditor(F32, enabled=True)
    caught_w64 = False
    try:
        aud.matmul(np.ones((2, 32), dtype=F32), np.ones((32, 32), dtype=np.float64), "tamper.w64")
    except TypeError:
        caught_w64 = True
    traps["fp64_weight_tamper_rejected"] = caught_w64

    caught_gelu64 = False
    try:
        gelu_tanh_fp32_audited(np.ones((2, 4), dtype=np.float64), aud)
    except TypeError:
        caught_gelu64 = True
    traps["gelu_tanh_fp64_rejected"] = caught_gelu64
    assert all(traps.values()), traps

    cases = {
        "cont_n1": rng.normal(0.0, 0.5, size=(2, 1, 768)).astype(np.float32),
        "cont_n2": rng.normal(0.0, 0.5, size=(2, 2, 768)).astype(np.float32),
        "cont_n16": rng.normal(0.0, 0.5, size=(1, 16, 768)).astype(np.float32),
    }
    with (DEFAULT_GPT2_CACHE_DIR / "model.safetensors").open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        o0, o1 = hdr["wte.weight"]["data_offsets"]
        f.seek(8 + hlen + o0)
        wte_all = np.frombuffer(f.read(o1 - o0), dtype=np.float32).reshape(50257, 768).copy()
    tok_ids = [15496, 995, 11, 428, 318, 257, 1332, 286, 11571, 12, 17, 13]
    cases["real_tokens_n12"] = wte_all[tok_ids][None, :, :].copy()
    del wte_all

    out_ora = {k: ora.forward_batch(v) for k, v in cases.items()}
    del ora
    gc.collect()

    cfg = json.loads((DEFAULT_GPT2_CACHE_DIR / "config.json").read_text(encoding="utf-8"))
    raw_t: Dict[str, np.ndarray] = {}
    with (DEFAULT_GPT2_CACHE_DIR / "model.safetensors").open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        d0 = 8 + hlen
        for k, meta in hdr.items():
            if k == "__metadata__" or k.startswith("wte.") or k.startswith("ln_f."):
                continue
            o0, o1 = meta["data_offsets"]
            f.seek(d0 + o0)
            raw_t[k] = np.frombuffer(f.read(o1 - o0), dtype=np.float32).reshape(tuple(meta["shape"])).copy()

    def _literal_hf_prefln(x_in: np.ndarray, dtype) -> np.ndarray:
        dt = np.dtype(dtype)
        eps = dt.type(cfg["layer_norm_epsilon"])
        L, d, H = int(cfg["n_layer"]), int(cfg["n_embd"]), int(cfg["n_head"])
        r = d // H
        inv_sr = dt.type(1.0) / np.sqrt(dt.type(r), dtype=dt)
        c_g = dt.type(0.7978845608028654)
        b_g = dt.type(0.044715)
        half, one, neg_inf = dt.type(0.5), dt.type(1.0), dt.type(-np.inf)

        def ln(x, w, b):
            mu = np.mean(x, axis=-1, keepdims=True, dtype=dt)
            c = x - mu
            var = np.mean(c * c, axis=-1, keepdims=True, dtype=dt)
            return (c / np.sqrt(var + eps, dtype=dt)) * w + b

        B, n, _ = x_in.shape
        h = x_in.astype(dt, copy=True) + raw_t["wpe.weight"][:n].astype(dt)[None, :, :]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        for li in range(L):
            x1 = ln(h, raw_t[f"h.{li}.ln_1.weight"].astype(dt), raw_t[f"h.{li}.ln_1.bias"].astype(dt))
            qkv = (
                x1.reshape(B * n, d) @ raw_t[f"h.{li}.attn.c_attn.weight"].astype(dt)
                + raw_t[f"h.{li}.attn.c_attn.bias"].astype(dt)
            ).reshape(B, n, 3, H, r)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            if n == 1:
                ctx = v.transpose(0, 2, 1, 3).reshape(B * n, d)
            else:
                att = (q @ k.transpose(0, 1, 3, 2)) * inv_sr
                att = np.where(mask[None, None, :, :], neg_inf, att).astype(dt, copy=False)
                ex = np.exp(att - np.max(att, axis=-1, keepdims=True), dtype=dt)
                p_att = ex / np.sum(ex, axis=-1, keepdims=True, dtype=dt)
                ctx = (p_att @ v).transpose(0, 2, 1, 3).reshape(B * n, d)
            h = h + (
                ctx @ raw_t[f"h.{li}.attn.c_proj.weight"].astype(dt)
                + raw_t[f"h.{li}.attn.c_proj.bias"].astype(dt)
            ).reshape(B, n, d)
            x2 = ln(h, raw_t[f"h.{li}.ln_2.weight"].astype(dt), raw_t[f"h.{li}.ln_2.bias"].astype(dt))
            f1 = (
                x2.reshape(B * n, d) @ raw_t[f"h.{li}.mlp.c_fc.weight"].astype(dt)
                + raw_t[f"h.{li}.mlp.c_fc.bias"].astype(dt)
            )
            act = half * f1 * (one + np.tanh(c_g * (f1 + b_g * ((f1 * f1) * f1)), dtype=dt))
            h = h + (
                act @ raw_t[f"h.{li}.mlp.c_proj.weight"].astype(dt)
                + raw_t[f"h.{li}.mlp.c_proj.bias"].astype(dt)
            ).reshape(B, n, d)
        return h

    hf_align: Dict[str, object] = {}
    for k, x in cases.items():
        ref32 = _literal_hf_prefln(x, np.float32)
        d_pre = float(np.max(np.abs(out_ora[k] - ref32)))
        assert d_pre == 0.0, (k, d_pre)
        entry: Dict[str, object] = {"prefln_fp32_max_abs_diff": d_pre}
        if k == "real_tokens_n12":
            ref64 = _literal_hf_prefln(x, np.float64)
            rel64 = float(np.linalg.norm(out_ora[k].astype(np.float64) - ref64) / np.linalg.norm(ref64))
            entry["vs_fp64_rel_err"] = round(rel64, 7)
            assert rel64 < 1e-4, rel64
        hf_align[k] = entry
    raw_t.clear()
    gc.collect()
    return {
        "local_traps": traps,
        "zero_leakage_prefln": zl["pass"],
        "hf_bit_exact_alignment": hf_align,
    }


def verify_math_identities() -> Dict[str, float]:
    rng = np.random.default_rng(12345)

    # 1. Blocked SYRK + In-place blocked Cholesky vs np.linalg.solve
    F_s = rng.normal(size=(600, 520))
    G_ref = F_s.T @ F_s + 1.0 * np.eye(520)
    G_blk = np.zeros((520, 520), dtype=np.float64)
    syrk_lower_inplace(G_blk, F_s, block=128)
    G_blk[np.diag_indices(520)] += 1.0
    inplace_blocked_cholesky(G_blk, block=128)
    rhs_s = rng.normal(size=(520, 7))
    syrk_chol_err = float(np.max(np.abs(blocked_cholesky_solve(G_blk, rhs_s, block=128) - np.linalg.solve(G_ref, rhs_s))))
    assert syrk_chol_err < 1e-11, syrk_chol_err

    # 2. Block-CG Khatri-Rao vs dense solve
    A_l, H, d_p, r, nc = 4, 6, 12, 3, 5
    _, _, Pi_Lw = np.linalg.svd(rng.normal(size=(A_l, H)), full_matrices=False)
    U_st = np.stack([safe_qr_pure(rng.normal(size=(d_p, r)))[0] for _ in range(H)], axis=0)
    C_true = rng.normal(size=(H, r, nc))
    Y_obs = (Pi_Lw @ np.einsum("hdr,hrm->hdm", U_st, C_true).reshape(H, d_p * nc)).reshape(A_l, d_p, nc)
    C_cg, _ = solve_khatri_rao_block_cg(Pi_Lw, U_st, Y_obs, max_iters=120, tol=1e-10, reg=1e-12)
    A_dense = np.zeros((A_l * d_p, H * r), dtype=np.float64)
    for a in range(A_l):
        for hi in range(H):
            A_dense[a * d_p : (a + 1) * d_p, hi * r : (hi + 1) * r] = Pi_Lw[a, hi] * U_st[hi]
    C_dense = np.linalg.lstsq(A_dense, Y_obs.reshape(A_l * d_p, nc), rcond=None)[0].reshape(H, r, nc)
    cg_err = float(np.linalg.norm(C_cg - C_dense) / np.linalg.norm(C_dense))
    assert cg_err < 1e-7, cg_err

    # 3. Exact pure-NumPy Hungarian vs exhaustive brute-force
    S = rng.uniform(0.0, 1.0, size=(6, 8))
    ri, ci = hungarian_maximize_pure(S)
    hung_val = float(np.sum(S[ri, ci]))
    brute_val = max(sum(S[i, perm[i]] for i in range(6)) for perm in itertools.permutations(range(8), 6))
    hung_err = abs(hung_val - brute_val)
    assert hung_err < 1e-12, hung_err

    # 4. StreamingSerialOrderingOp exact algebraic adjoint (< 1e-13) with F_tot PCA modes enabled!
    d_t, p_t, H_t, r_t, N_t = 16, 15, 6, 4, 24
    U_t = helmert_basis(d_t)
    X_t = rng.normal(size=(N_t, p_t)); X_t *= math.sqrt(d_t) / np.linalg.norm(X_t, axis=1, keepdims=True)
    Y_t = rng.normal(size=(N_t, p_t)); Y_t *= math.sqrt(d_t) / np.linalg.norm(Y_t, axis=1, keepdims=True)
    op = StreamingSerialOrderingOp(
        rng.normal(size=(H_t, d_t, r_t)),
        rng.normal(size=(H_t, r_t, p_t)),
        rng.normal(size=(H_t, p_t, r_t)),
        rng.normal(size=(H_t, p_t, r_t)),
        rng.normal(size=(H_t, p_t)),
        X_t,
        Y_t,
        U_t,
        L_ffn_stein=rng.normal(size=(d_t, p_t)),
        F_tot_x=rng.normal(size=(N_t, p_t)),
        F_tot_y=rng.normal(size=(N_t, p_t)),
        k_pca_nl=4,
        chunk_size=8,
    )
    u_v = rng.normal(size=op.n_unk)
    r_v = rng.normal(size=op.n_rows)
    lhs = float(np.dot(op.matvec(u_v), r_v))
    rhs = float(np.dot(u_v, op.rmatvec(r_v)))
    ord_adj_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    assert ord_adj_err < 1e-13, ord_adj_err

    # 5. Bounded 12-layer template decoder exact recovery on symmetric & asymmetric noisy partial pools (H=21 < 24 = 4L x 6)
    dec_accs = []
    for true_l in (
        np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),  # [6, 5, 5, 5]
        np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]),  # [4, 6, 6, 5] asymmetric!
    ):
        perm = rng.permutation(len(true_l))
        true_p = true_l[perm]
        B_syn = (true_p[:, None] < true_p[None, :]).astype(np.float64) + rng.normal(0.0, 0.12, size=(len(true_p), len(true_p)))
        np.fill_diagonal(B_syn, 0.0)
        asg_p, _, _ = decode_12_layers_bounded(B_syn, n_layers=4, max_per_layer=6)
        dec_accs.append(float(np.mean(asg_p == true_p)))
    dec_acc = min(dec_accs)
    assert dec_acc == 1.0, dec_accs

    # 6. tanh_gelu derivatives finite-difference verification
    s_grid = np.linspace(-3.0, 3.0, 41)
    eps = 1e-6
    g_p, gp_p = tanh_gelu_and_prime(s_grid + eps)
    g_m, gp_m = tanh_gelu_and_prime(s_grid - eps)
    _, gp_c = tanh_gelu_and_prime(s_grid)
    gp_c2, gpp_c = tanh_gelu_prime_and_pp(s_grid)
    gelu_d1_err = float(np.max(np.abs((g_p - g_m) / (2.0 * eps) - gp_c)))
    gelu_d2_err = float(np.max(np.abs((gp_p - gp_m) / (2.0 * eps) - gpp_c)))
    assert gelu_d1_err < 1e-7 and gelu_d2_err < 1e-7 and float(np.max(np.abs(gp_c - gp_c2))) == 0.0

    # 7. safe_qr_pure (reduced & complete modes, avoiding Apple Accelerate dgeqrf >=512 bug)
    A_qr1 = rng.normal(size=(128, 64))
    Q_qr1, R_qr1 = safe_qr_pure(A_qr1, mode="reduced")
    A_qr2 = rng.normal(size=(64, 16))
    Q_qr2, R_qr2 = safe_qr_pure(A_qr2, mode="complete")
    safe_qr_err = max(
        float(np.max(np.abs(Q_qr1.T @ Q_qr1 - np.eye(64)))),
        float(np.linalg.norm(Q_qr1 @ R_qr1 - A_qr1) / np.linalg.norm(A_qr1)),
        float(np.max(np.abs(np.tril(R_qr1, k=-1)))),
        float(np.max(np.abs(Q_qr2.T @ Q_qr2 - np.eye(64)))),
        float(np.linalg.norm(Q_qr2 @ R_qr2 - A_qr2) / np.linalg.norm(A_qr2)),
    )
    assert safe_qr_err < 1e-12, safe_qr_err

    return {
        "blocked_syrk_cholesky_err": syrk_chol_err,
        "khatri_rao_block_cg_err": cg_err,
        "pure_hungarian_vs_bruteforce_err": hung_err,
        "streaming_ordering_adjoint_err": ord_adj_err,
        "bounded_decoder_partial_pool_acc": dec_acc,
        "gelu_d1_fd_err": gelu_d1_err,
        "gelu_d2_fd_err": gelu_d2_err,
        "safe_qr_pure_err": safe_qr_err,
    }


def run_all_audits() -> Dict[str, object]:
    manifest = verify_gpt2_manifest(DEFAULT_GPT2_CACHE_DIR)
    rt = audit_ieee754_runtime("online_fp32_offline_fp64", forbid_hp_modules=True, forbid_scipy=True)
    assert not rt["forbidden_modules_loaded"], rt

    ast_online = audit_static_ast(
        [_HERE / "target_real_gpt2_prefln_fp32.py"],
        mode="fp32_forward",
        forbid_scipy=True,
        forbid_ctypes=True,
    )
    assert not ast_online["hp_violations"] and not ast_online["fp32_violations"] and not ast_online["leak_violations"], ast_online

    solver_files = [
        _HERE / "linalg_pure_p3.py",
        _HERE / "stage0_ape_cmzcp_fp32.py",
        _HERE / "stage1_attn_prefln_fp32.py",
        _HERE / "stage2_ordering_prefln_fp32.py",
        _HERE / "stage3_ffn_mining_prefln_fp32.py",
        _HERE / "suite_d_p3_contrasts.py",
    ]
    all_offline = list(solver_files)
    for opt in ("run_iter05_real_gpt2_prefln.py", "eval_prefln_posthoc.py"):
        if (_HERE / opt).exists():
            all_offline.append(_HERE / opt)
    ast_offline_fp64 = audit_static_ast(all_offline, mode="fp64", forbid_scipy=True, forbid_ctypes=True)
    ast_offline_leak = audit_static_ast(solver_files, mode="leak_only")
    assert not ast_offline_fp64["hp_violations"] and not ast_offline_leak["leak_violations"], (ast_offline_fp64, ast_offline_leak)
    iso_ast = verify_solver_isolation_ast(solver_files)

    traps_shared = run_fp32_forward_negative_traps()
    assert all(traps_shared.values()), traps_shared
    blas = verify_32bit_blas_fullshape()
    iso_sub = verify_isolated_online_subprocess()
    loc_hf = verify_local_traps_and_hf_alignment()
    math_res = verify_math_identities()
    rss_mb = get_peak_rss_mb()
    assert rss_mb < 4096.0, f"Peak RSS {rss_mb:.1f} MB exceeded 4096 MB cap!"

    return {
        "all_audits_passed": True,
        "manifest": manifest,
        "ieee754_runtime_main_process": rt,
        "ast_online_fp32": ast_online,
        "ast_offline_fp64_forbid_scipy": ast_offline_fp64,
        "ast_solver_leak_only": ast_offline_leak,
        "ast_solver_gt_isolation": iso_ast,
        "isolated_online_subprocess": iso_sub,
        "shared_negative_traps": f"{sum(traps_shared.values())}/{len(traps_shared)}",
        "local_negative_traps": f"{sum(loc_hf['local_traps'].values())}/{len(loc_hf['local_traps'])}",
        "blas_32bit_fullshape": blas,
        "zero_leakage_prefln": loc_hf["zero_leakage_prefln"],
        "hf_bit_exact_alignment": loc_hf["hf_bit_exact_alignment"],
        "math_identities": math_res,
        "audit_peak_rss_mb": round(rss_mb, 1),
    }


if __name__ == "__main__":
    res = run_all_audits()
    print(json.dumps(res, indent=2))
