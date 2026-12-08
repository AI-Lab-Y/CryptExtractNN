"""Comprehensive Precision, Zero-Leakage, AST, Negative-Trap, and Mathematical Unit-Test Suite
for Track 1B Phase-2 Milestone D2 (`iter_05_fp32_deep24_e2e`).
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from shared_tools import (
    F32,
    StrictDtypeAuditor,
    audit_ieee754_runtime,
    audit_static_ast,
    check_zero_leakage_oracle,
    enforce_single_core,
    erff_fp32_audited,
    run_fp32_forward_negative_traps,
)

from oracle_utils_fp64 import (
    erf_fp64,
    gelu_fp64,
    gelu_prime_fp64,
    generate_deep_pythia_target,
    helmert_basis_fp64,
    rope_mat_fp64,
)
from stage3_parallel_lsqr_fp32 import ParallelOrderingOperator
from stage4_matrixfree_polish_fp32 import (
    _S_to_c_vec,
    _block_slices_packed,
    _c_to_S_vec,
    _eval_n1_res_and_bias_jac,
    _forward_only_packed,
    _grad_c_to_S_inplace,
    _pack_flat_params,
    _prepare_batch_schedule,
    _slice_packed_views,
    _unpack_flat_to_layers,
    forward_and_vjp_packed,
)
from target_fp32_model import NativeFP32PythiaOracle, PythiaDeepConfig


FORBIDDEN_SOLVER_IMPORTS = {
    "scipy", "mpmath", "gmpy2", "decimal", "bigfloat", "sympy", "ctypes", "torch", "jax",
}
FORBIDDEN_SOLVER_ATTRS = {"longdouble", "float128", "float96", "complex256", "quadmath", "mpfr"}


def _check_solver_pure_fp64_ast(paths: List[Path]) -> List[str]:
    violations: List[str] = []
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_SOLVER_IMPORTS:
                        violations.append(f"{path.name}:{node.lineno}: forbidden import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in FORBIDDEN_SOLVER_IMPORTS:
                    violations.append(f"{path.name}:{node.lineno}: forbidden from-import {node.module}")
            elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_SOLVER_ATTRS:
                violations.append(f"{path.name}:{node.lineno}: forbidden attr .{node.attr}")
    return violations


def _canonicalize_layers(raw_layers: List[dict], basis: np.ndarray) -> List[dict]:
    out = []
    for ly in raw_layers:
        ga, ba = ly["attention_norm"]["gamma"], ly["attention_norm"]["beta"]
        gf, bf = ly["ffn_norm"]["gamma"], ly["ffn_norm"]["beta"]
        c = ly["attention_bias"] + ly["ffn_bias"]
        heads = []
        for h in ly["heads"]:
            Q = (h["Q"] * ga) @ basis
            K = (h["K"] * ga) @ basis
            V = (h["V"] * ga) @ basis
            O = h["O"].copy()
            M_ov = O @ V
            heads.append({
                "Q": Q, "bq": h["Q"] @ ba + h["bq"],
                "K": K, "bk": h["K"] @ ba + h["bk"],
                "V": V, "O": O, "M_ov": M_ov, "M_ov_c": basis.T @ M_ov,
            })
            c = c + O @ (h["V"] @ ba + h["bv"])
        units = []
        for u in ly["units"]:
            a = u["a"].copy()
            units.append({
                "w": (u["w"] * gf) @ basis,
                "b": float(u["w"] @ bf + u["b"]),
                "a": a, "a_c": basis.T @ a,
            })
        out.append({"heads": heads, "units": units, "c": c})
    return out


def _check_32bit_blas() -> Dict[str, object]:
    n = 64
    a = np.full((n, n), F32(2.0 ** -24), dtype=F32)
    b = np.ones((n, n), dtype=F32)
    a[:, 0] = F32(1.0)
    with np.errstate(all="ignore"):
        c32 = a @ b
    c64 = a.astype(np.float64) @ b.astype(np.float64)
    val32 = float(c32[0, 0])
    val64 = float(c64[0, 0])
    strict_32 = bool(abs(val32 - 1.0) == 0.0 and abs(val64 - (1.0 + 63.0 * 2.0 ** -24)) < 1e-12)
    return {"val32": val32, "val64": val64, "strict_32bit_blas_confirmed": strict_32}


def _check_erff_and_erf64() -> Dict[str, object]:
    aud = StrictDtypeAuditor(np.float32, enabled=True)
    x32 = np.linspace(-6.0, 6.0, 200_000, dtype=F32)
    y32 = erff_fp32_audited(x32, aud)
    ref32 = np.array([math.erf(float(v)) for v in x32], dtype=np.float64).astype(F32)
    max_ulp = int(np.max(np.abs(y32.view(np.int32) - ref32.view(np.int32))))

    x64 = np.linspace(-6.5, 6.5, 200_000, dtype=np.float64)
    y64 = erf_fp64(x64)
    ref64 = np.array([math.erf(float(v)) for v in x64], dtype=np.float64)
    max_abs_64 = float(np.max(np.abs(y64 - ref64)))
    assert max_ulp <= 1
    assert max_abs_64 < 1e-14
    return {
        "erff_fp32_max_ulp_200k": max_ulp,
        "erff_fp32_assertions": int(aud.checked_ops),
        "erf_fp64_max_abs_200k": max_abs_64,
    }


def _check_stage3_operator() -> Dict[str, object]:
    rng = np.random.default_rng(19)
    results = {}
    for use_fln in (False, True):
        cfg = PythiaDeepConfig(
            d=12, layers=3, heads_per_layer=2, head_dim=6, units_per_layer=8,
            angles=(1.0, 0.2), use_final_ln=use_fln,
        )
        raw_ly, _ = generate_deep_pythia_target(cfg, seed=23)
        basis = helmert_basis_fp64(cfg.d)
        cly = _canonicalize_layers(raw_ly, basis)
        heads = [h for ly in cly for h in ly["heads"]]
        units = [u for ly in cly for u in ly["units"]]
        N = 20
        X = rng.normal(size=(N, cfg.p)); X *= math.sqrt(cfg.d) / np.linalg.norm(X, axis=1, keepdims=True)
        Y = rng.normal(size=(N, cfg.p)); Y *= math.sqrt(cfg.d) / np.linalg.norm(Y, axis=1, keepdims=True)
        op = ParallelOrderingOperator(heads, units, X, Y, cfg.d, cfg.angles, use_fln, chunk_size=7)

        u = rng.normal(size=op.n_unk)
        r_vec = rng.normal(size=op.n_rows)
        lhs = float(op.matvec(u) @ r_vec)
        rhs = float(u @ op.rmatvec(r_vec))
        adj_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-12)
        assert adj_rel < 1e-14

        H, m, L, Hl, ml = cfg.head_count, cfg.unit_count, cfg.layers, cfg.heads_per_layer, cfg.units_per_layer
        B_af = np.zeros((H, m)); B_fa = np.zeros((H, m)); B_aa = np.zeros((H, H)); C_pr = np.zeros((H, cfg.p))
        c_cum = np.zeros(cfg.p)
        for l_idx in range(L):
            C_pr[l_idx * Hl : (l_idx + 1) * Hl] = c_cum[None, :]
            for lp in range(l_idx):
                B_af[lp * Hl : (lp + 1) * Hl, l_idx * ml : (l_idx + 1) * ml] = 1.0
                B_fa[l_idx * Hl : (l_idx + 1) * Hl, lp * ml : (lp + 1) * ml] = 1.0
                B_aa[l_idx * Hl : (l_idx + 1) * Hl, lp * Hl : (lp + 1) * Hl] = 1.0
            c_cum = c_cum + (basis.T @ cly[l_idx]["c"])
        pred = op.matvec(op.pack(B_af, B_fa, B_aa, C_pr)).reshape(N, op.d_out)

        inv_sr = 1.0 / math.sqrt(cfg.head_dim)
        R0 = rope_mat_fp64(cfg.head_dim, cfg.angles, 0)
        R1 = rope_mat_fp64(cfg.head_dim, cfg.angles, 1)
        ref = np.zeros_like(pred)
        for idx in range(N):
            x, y = X[idx], Y[idx]
            dx_acc = np.zeros(cfg.p); dy_acc = np.zeros(cfg.p); dy_only = np.zeros(cfg.p)
            for ly in cly:
                px_x = dx_acc - (float(dx_acc @ x) / cfg.d) * x
                px_y = dy_acc - (float(dy_acc @ y) / cfg.d) * y
                po_y = dy_only - (float(dy_only @ y) / cfg.d) * y
                add_x = np.zeros(cfg.p); add_y = np.zeros(cfg.p); add_o = np.zeros(cfg.p)
                for h in ly["heads"]:
                    Q, K, bq, bk = h["Q"], h["K"], h["bq"], h["bk"]
                    M_c = h["M_ov_c"]
                    M_out = M_c if use_fln else h["M_ov"]
                    qy = Q @ y + bq; kx = K @ x + bk; ky = K @ y + bk
                    sc = inv_sr * (float(qy @ (R1 @ kx)) - float(qy @ (R0 @ ky)))
                    ph = 1.0 / (1.0 + math.exp(-sc)); pp = ph * (1.0 - ph)
                    dsc = inv_sr * (
                        float((Q @ px_y) @ (R1 @ kx)) + float(qy @ (R1 @ (K @ px_x)))
                        - float((Q @ px_y) @ (R0 @ ky)) - float(qy @ (R0 @ (K @ px_y)))
                    )
                    ref[idx] += ph * (M_out @ (px_x - px_y)) + pp * dsc * (M_out @ (x - y)) + (M_out @ (px_y - po_y))
                    add_x += M_c @ x
                    add_y += ph * (M_c @ x) + (1.0 - ph) * (M_c @ y)
                    add_o += M_c @ y
                for u_j in ly["units"]:
                    w, b = u_j["w"], u_j["b"]
                    a_c = u_j["a_c"]; a_out = a_c if use_fln else u_j["a"]
                    s_y = float(w @ y + b)
                    gp_y = float(gelu_prime_fp64(np.array([s_y]))[0])
                    ref[idx] += gp_y * float(w @ (px_y - po_y)) * a_out
                    add_x += float(gelu_fp64(np.array([float(w @ x + b)]))[0]) * a_c
                    add_y += float(gelu_fp64(np.array([s_y]))[0]) * a_c
                    add_o += float(gelu_fp64(np.array([s_y]))[0]) * a_c
                c_p = basis.T @ ly["c"]
                dx_acc += add_x + c_p; dy_acc += add_y + c_p; dy_only += add_o + c_p
            if use_fln:
                ref[idx] = ref[idx] - (float(ref[idx] @ y) / cfg.d) * y
        fwd_rel = float(np.linalg.norm(pred - ref) / max(float(np.linalg.norm(ref)), 1e-12))
        assert fwd_rel < 1e-14
        results["fln" if use_fln else "std"] = {"adjoint_rel": adj_rel, "exact_vs_ref_rel": fwd_rel}
    return results


def _check_stage4_derivatives() -> Dict[str, object]:
    rng = np.random.default_rng(7)
    out = {}
    for use_fln in (False, True):
        cfg = PythiaDeepConfig(
            d=10, layers=3, heads_per_layer=2, head_dim=6, units_per_layer=8,
            angles=(1.0, 0.2), use_final_ln=use_fln,
        )
        raw_ly, fln = generate_deep_pythia_target(cfg, seed=11)
        basis = helmert_basis_fp64(cfg.d)
        layers = _canonicalize_layers(raw_ly, basis)

        X_bd = rng.normal(size=(5, cfg.d)); Y_bd = rng.normal(size=(5, cfg.d))
        sw = np.sqrt(np.array([0.4, 0.9, 1.3, 0.7, 1.1]))
        _, J_an = _eval_n1_res_and_bias_jac(layers, fln, cfg, basis, X_bd, Y_bd, sw)
        J_fd = np.zeros_like(J_an)
        eps = 1e-6
        col = 0
        for l_idx in range(cfg.layers):
            dim_l = cfg.p if (l_idx < cfg.layers - 1 or use_fln) else cfg.d
            for j in range(dim_l):
                e_vec = basis[:, j] if (l_idx < cfg.layers - 1 or use_fln) else np.eye(cfg.d)[j]
                layers[l_idx]["c"] = layers[l_idx]["c"] + eps * e_vec
                rp, _ = _eval_n1_res_and_bias_jac(layers, fln, cfg, basis, X_bd, Y_bd, sw)
                layers[l_idx]["c"] = layers[l_idx]["c"] - 2.0 * eps * e_vec
                rm, _ = _eval_n1_res_and_bias_jac(layers, fln, cfg, basis, X_bd, Y_bd, sw)
                layers[l_idx]["c"] = layers[l_idx]["c"] + eps * e_vec
                J_fd[:, col] = (rp - rm) / (2.0 * eps)
                col += 1
        bias_jac_rel = float(np.linalg.norm(J_an - J_fd) / max(float(np.linalg.norm(J_fd)), 1e-12))
        assert bias_jac_rel < 1e-8

        max_vjp_fd = 0.0
        for freeze_fln in ((True,) if not use_fln else (True, False)):
            th = _pack_flat_params(layers, fln, cfg, freeze_fln=freeze_fln, bias_scale=8.0)
            ly_rt, fn_rt = _unpack_flat_to_layers(th, fln, cfg, freeze_fln=freeze_fln, bias_scale=8.0)
            assert float(np.max(np.abs(th - _pack_flat_params(ly_rt, fn_rt, cfg, freeze_fln=freeze_fln, bias_scale=8.0)))) == 0.0
            for n in (1, 4):
                Xb = rng.normal(size=(3, n, cfg.d)); Yb = rng.normal(size=(3, n, cfg.d)); wb = np.array([0.5, 1.2, 0.8])
                sched = _prepare_batch_schedule(cfg, Xb, Yb, wb)
                lv, fp = _slice_packed_views(th, fln, cfg, freeze_fln=freeze_fln, bias_scale=8.0)
                g_an = np.zeros_like(th)
                forward_and_vjp_packed(lv, fp, cfg, basis, sched, g_an, freeze_fln=freeze_fln, bias_scale=8.0)
                gn = max(float(np.linalg.norm(g_an)), 1e-12)
                dirs = [g_an / gn] + [(vv := rng.normal(size=len(th))) / np.linalg.norm(vv) for _ in range(8)]
                for v in dirs:
                    lv_p, fp_p = _slice_packed_views(th + eps * v, fln, cfg, freeze_fln=freeze_fln, bias_scale=8.0)
                    lv_m, fp_m = _slice_packed_views(th - eps * v, fln, cfg, freeze_fln=freeze_fln, bias_scale=8.0)
                    lp = forward_and_vjp_packed(lv_p, fp_p, cfg, basis, sched, np.zeros_like(th), freeze_fln=freeze_fln, bias_scale=8.0)
                    lm = forward_and_vjp_packed(lv_m, fp_m, cfg, basis, sched, np.zeros_like(th), freeze_fln=freeze_fln, bias_scale=8.0)
                    fd_dir = (lp - lm) / (2.0 * eps)
                    an_dir = float(g_an @ v)
                    max_vjp_fd = max(max_vjp_fd, abs(an_dir - fd_dir) / max(abs(fd_dir), 0.05 * gn))
        assert max_vjp_fd < 1e-8

        # Audit Cumulative-S bijection, exact S-basis VJP, forward_only parity, and exact GN-S block trace
        th_c = _pack_flat_params(layers, fln, cfg, freeze_fln=True, bias_scale=1.0)
        slices = _block_slices_packed(cfg, len(th_c), freeze_fln=True)
        c_slices = [(s0, s1) for (s0, s1, nm, _) in slices if nm == "c"]
        th_S = _c_to_S_vec(th_c, c_slices, cfg.d)
        assert float(np.max(np.abs(_S_to_c_vec(th_S, c_slices, cfg.d) - th_c))) < 1e-14

        Xb = rng.normal(size=(2, 3, cfg.d)); Yb = rng.normal(size=(2, 3, cfg.d)); wb = np.array([0.6, 1.4])
        sched = _prepare_batch_schedule(cfg, Xb, Yb, wb)
        lv0, fp0 = _slice_packed_views(th_c, fln, cfg, freeze_fln=True, bias_scale=1.0)
        Yp_only = _forward_only_packed(lv0, fp0, cfg, basis, sched)
        g_S = np.zeros_like(th_c)
        l0 = forward_and_vjp_packed(lv0, fp0, cfg, basis, sched, g_S, freeze_fln=True, bias_scale=1.0)
        l0_only = 0.5 * float(np.sum(wb[:, None, None] * (Yp_only - Yb) ** 2))
        assert abs(l0 - l0_only) / max(abs(l0), 1e-12) < 1e-14
        _grad_c_to_S_inplace(g_S, c_slices)
        gn_S = max(float(np.linalg.norm(g_S)), 1e-12)
        max_cumS_fd = 0.0
        for v in [g_S / gn_S] + [(vv := rng.normal(size=len(th_S))) / np.linalg.norm(vv) for _ in range(8)]:
            lv_p, fp_p = _slice_packed_views(_S_to_c_vec(th_S + eps * v, c_slices, cfg.d), fln, cfg, freeze_fln=True, bias_scale=1.0)
            lv_m, fp_m = _slice_packed_views(_S_to_c_vec(th_S - eps * v, c_slices, cfg.d), fln, cfg, freeze_fln=True, bias_scale=1.0)
            lp = forward_and_vjp_packed(lv_p, fp_p, cfg, basis, sched, np.zeros_like(th_c), freeze_fln=True, bias_scale=1.0)
            lm = forward_and_vjp_packed(lv_m, fp_m, cfg, basis, sched, np.zeros_like(th_c), freeze_fln=True, bias_scale=1.0)
            max_cumS_fd = max(max_cumS_fd, abs(float(g_S @ v) - (lp - lm) / (2.0 * eps)) / max(abs((lp - lm) / (2.0 * eps)), 0.05 * gn_S))
        assert max_cumS_fd < 1e-8

        # Exact standard-basis probe identity: sum_{i} ||(J_S^T sqrt(W) e_i)_B||^2 == ||sqrt(W) J_{S,B}||_F^2
        # Verify on a small block (layer-1 c block) against explicit central-FD Jacobian!
        acc_sq = np.zeros(len(slices), dtype=np.float64)
        inv_sw = 1.0 / np.sqrt(wb)[:, None, None]
        for bi in range(Yp_only.shape[0]):
            for ti in range(Yp_only.shape[1]):
                for di in range(Yp_only.shape[2]):
                    e = np.zeros_like(Yp_only); e[bi, ti, di] = 1.0
                    sc_f = dict(sched); sc_f["Y"] = Yp_only - inv_sw * e
                    g_e = np.zeros_like(th_c)
                    forward_and_vjp_packed(lv0, fp0, cfg, basis, sc_f, g_e, freeze_fln=True, bias_scale=1.0)
                    _grad_c_to_S_inplace(g_e, c_slices)
                    for idx, (s0, s1, _, _) in enumerate(slices):
                        acc_sq[idx] += float(g_e[s0:s1] @ g_e[s0:s1])
        # Check exact FD Frobenius norm^2 on all L cumulative bias blocks S_0..S_{L-1}
        max_gntrace_rel = 0.0
        sw = np.sqrt(wb)[:, None, None]
        for idx, (s0, s1, nm, _) in enumerate(slices):
            if nm != "c":
                continue
            frob_sq_fd = 0.0
            for j in range(s0, s1):
                dv = np.zeros_like(th_S); dv[j] = eps
                yp = _forward_only_packed(*_slice_packed_views(_S_to_c_vec(th_S + dv, c_slices, cfg.d), fln, cfg, freeze_fln=True, bias_scale=1.0), cfg, basis, sched)
                ym = _forward_only_packed(*_slice_packed_views(_S_to_c_vec(th_S - dv, c_slices, cfg.d), fln, cfg, freeze_fln=True, bias_scale=1.0), cfg, basis, sched)
                col = sw * (yp - ym) / (2.0 * eps)
                frob_sq_fd += float(np.sum(col * col))
            max_gntrace_rel = max(max_gntrace_rel, abs(acc_sq[idx] - frob_sq_fd) / max(frob_sq_fd, 1e-12))
        assert max_gntrace_rel < 1e-8

        out["fln" if use_fln else "std"] = {
            "bias_gn_jac_rel": bias_jac_rel,
            "vjp_vs_fd_rel": max_vjp_fd,
            "cumS_vjp_vs_fd_rel": max_cumS_fd,
            "gn_block_trace_identity_rel": max_gntrace_rel,
        }
    return out


def run_all_audits() -> Dict[str, object]:
    enforce_single_core()
    rt = audit_ieee754_runtime("online_fp32_offline_unrestricted")
    for mod in ("mpmath", "gmpy2", "decimal", "bigfloat", "scipy", "sympy"):
        assert mod not in sys.modules

    model_file = HERE / "target_fp32_model.py"
    ast_model = audit_static_ast([model_file], mode="fp32_forward", forbid_scipy=True)
    assert not ast_model["hp_violations"] and not ast_model["fp32_violations"] and not ast_model["leak_violations"]

    solver_files = [
        HERE / name for name in (
            "oracle_utils_fp64.py",
            "stage1_r1sp_ffn_fp32.py",
            "stage2_deep_attention_fp32.py",
            "stage3_parallel_lsqr_fp32.py",
            "stage4_matrixfree_polish_fp32.py",
            "recover_deep24_e2e.py",
        )
        if (HERE / name).exists()
    ]
    ast_solver_leak = audit_static_ast(solver_files, mode="leak_only")
    assert not ast_solver_leak["leak_violations"]
    assert not _check_solver_pure_fp64_ast(solver_files)

    traps = run_fp32_forward_negative_traps()
    assert len(traps) == 17 and all(traps.values())
    blas_info = _check_32bit_blas()
    assert blas_info["strict_32bit_blas_confirmed"]
    erf_info = _check_erff_and_erf64()

    allowed_attrs = ("config", "auditor", "calls", "tokens_queried", "_run_forward")
    for use_fln in (False, True):
        cfg = PythiaDeepConfig(d=12, layers=2, heads_per_layer=2, head_dim=6, units_per_layer=8, angles=(1.0,), use_final_ln=use_fln)
        ly, fn = generate_deep_pythia_target(cfg, seed=5)
        check_zero_leakage_oracle(NativeFP32PythiaOracle(cfg, ly, fn), allowed_attrs=allowed_attrs)

    s3_info = _check_stage3_operator()
    s4_info = _check_stage4_derivatives()
    return {
        "ieee754_runtime": rt,
        "ast_model_violations": 0,
        "ast_solver_leak_violations": 0,
        "ast_solver_pure_fp64_violations": 0,
        "solver_files_audited": [f.name for f in solver_files],
        "negative_traps_passed": sum(1 for v in traps.values() if v),
        "negative_traps_total": len(traps),
        "blas_32bit": blas_info,
        "erf_audit": erf_info,
        "zero_leakage_oracle": {"std": True, "fln": True},
        "stage3_operator_audit": s3_info,
        "stage4_derivative_audit": s4_info,
        "all_audits_passed": True,
    }


if __name__ == "__main__":
    print(json.dumps(run_all_audits(), indent=2))
    print("ALL ITER_05 COMPLIANCE & MATHEMATICAL AUDITS PASSED!")
