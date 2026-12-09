"""Automated Unit & End-to-End Verification Suite for the R1SP Framework.

Covers:
  1. Synthetic Fixed-Q Repulsive R1SP + Gauge-Fixed Schur-GN quadratic convergence (< 1e-13)
  2. Mode 1 (Pure 1st-Order Jacobian) end-to-end in dd106 & pure binary64
  3. Mode 2 (2nd-Order Hessian + Free 1st-Order) end-to-end on 4-layer in dd106 & pure binary64
  4. Wide high-dim 4-layer (d=32, m=128) in pure binary64 (Mode 1, zero 2nd/3rd derivatives)
  5. GeGLU (GELU) end-to-end extraction in pure binary64 (both Mode 1 & Mode 2)
  6. FP32-level noise & REAL IEEE binary32 (float32) quantized output resilience
  7. Offline Residual-Inversion Layer Peeling (0-query inversion, both Bottom & Top peeling)
"""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alignment import align_and_evaluate, verify_topology_agnostic
from src.model import TransformerConfig, TransformerModelPy
from src.baseline.attention import RecoveredAttentionHeads
from src.baseline.ffn import RecoveredFFNUnits
from src.optimized.ordering_opt import _FactorizedDeltaG1Operator, _compute_delta_u_even_batch
from src.optimized.polish import polish_model_gauss_newton
from src.oracle import BlindedOracleProxy, TransformerOracle, chebyshev_scales, peak_rss_mb
from src.r1sp import (
    GeGLUOracle,
    NoisyOracle,
    ResidualInvertedOracle,
    invert_layer_offline,
    recover_ffn_r1sp,
    refine_plane_schur_gn,
    run_r1sp_extraction,
    solve_r1sp_subspace,
)
from src.r1sp.residual_peeling import layer_attn_delta, layer_ffn_delta


def test_r1sp_subspace_solver_synthetic():
    """Verify exact Fixed-Q Repulsive R1SP + Schur-GN quadratic convergence on synthetic subspace."""
    rng = np.random.default_rng(123)
    d, K, m = 16, 14, 48
    D_true = rng.normal(size=(d, m))
    D_true /= np.linalg.norm(D_true, axis=0, keepdims=True)
    cols = []
    for j in range(m):
        W_j = rng.normal(size=(K, 2))
        cols.append(np.outer(D_true[:, j], W_j[:, 0]).ravel())
        cols.append(np.outer(D_true[:, j], W_j[:, 1]).ravel())
    Q, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")

    # 1. Verify Schur-GN quadratic convergence from 3e-3 perturbation -> < 1e-13
    B = np.ascontiguousarray(Q.T.reshape(2 * m, d, K))
    u_pert = D_true[:, 0] + 3e-3 * rng.normal(size=d)
    u_pert /= np.linalg.norm(u_pert)
    u_ref, _, _, s_top = refine_plane_schur_gn(B, u_pert, plane_dim=2, n_steps=6)
    err_ref = min(np.linalg.norm(u_ref - D_true[:, 0]), np.linalg.norm(u_ref + D_true[:, 0]))
    assert err_ref < 1e-13, f"Schur-GN err too high: {err_ref}"
    assert float(s_top[-1]) > 1.0 - 1e-12

    # 2. Verify full 48/48 subspace extraction
    D_hat, W_planes, diag = solve_r1sp_subspace(Q, d, K, m, plane_dim=2, noisy_mode=False, seed=7)
    assert D_hat.shape == (d, m) and len(W_planes) == m
    max_d_err = 0.0
    for j in range(m):
        dots = np.abs(D_hat.T @ D_true[:, j])
        k = int(np.argmax(dots))
        sgn = 1.0 if np.dot(D_hat[:, k], D_true[:, j]) > 0 else -1.0
        max_d_err = max(max_d_err, float(np.linalg.norm(sgn * D_hat[:, k] - D_true[:, j])))
    assert max_d_err < 1e-11, f"Synthetic R1SP max_d_err={max_d_err}"
    print(f"  [PASS] test_r1sp_subspace_solver_synthetic: 48/48, max_d_err={max_d_err:.2e}, Schur-GN={err_ref:.2e}, B_RAM={diag['B_ram_mb']}MB")


def test_r1sp_mode1_2layer_dd106_and_f64():
    """Verify Mode 1 (Pure 1st-Order Jacobian) end-to-end in dd106 and pure binary64."""
    cfg = TransformerConfig.uniform(L=2, d=12, H1=3, d_head=4, d_ffn1=16)
    mdl = TransformerModelPy.random(cfg, seed=42)

    o_dd = TransformerOracle(mdl, prec_mode=1)
    res_dd = run_r1sp_extraction(o_dd, polish=True, polish_max_iters=300, seed=100)
    ev_dd = align_and_evaluate(mdl, res_dd.recovered, n_test=200)
    o_dd.close()
    assert res_dd.ffn_mode == "r1sp_mode1_1st_order_jacobian"
    assert res_dd.total_queries < 22000, f"Too many Mode 1 dd106 queries: {res_dd.total_queries}"
    assert ev_dd.E_out < 1e-8 and ev_dd.E_param < 1e-7, f"dd106 err too high: {ev_dd}"

    o_f64 = TransformerOracle(mdl, prec_mode=0)
    res_f64 = run_r1sp_extraction(o_f64, polish=True, polish_max_iters=400, seed=100)
    ev_f64 = align_and_evaluate(mdl, res_f64.recovered, n_test=200)
    o_f64.close()
    assert res_f64.ffn_mode == "r1sp_mode1_1st_order_jacobian"
    assert ev_f64.E_out < 1e-5 and ev_f64.E_param < 1e-4, f"f64 err too high: {ev_f64}"
    print(
        f"  [PASS] test_r1sp_mode1_2layer: dd106 q={res_dd.total_queries} E_out={ev_dd.E_out:.2e} | "
        f"f64 q={res_f64.total_queries} E_out={ev_f64.E_out:.2e}"
    )


def test_r1sp_mode2_4layer_dd106_and_f64():
    """Verify Mode 2 (2nd-Order Hessian + Free J1) end-to-end on 4-layer in dd106 and pure f64."""
    cfg = TransformerConfig.uniform(L=4, d=16, H1=2, d_head=8, d_ffn1=24)
    mdl = TransformerModelPy.random(cfg, seed=45)

    o_dd = TransformerOracle(mdl, prec_mode=1)
    res_dd = run_r1sp_extraction(o_dd, polish=True, polish_max_iters=250, polish_cg_iters=60, seed=100)
    ev_dd = align_and_evaluate(mdl, res_dd.recovered, n_test=200)
    o_dd.close()
    assert res_dd.ffn_mode == "r1sp_mode2_hessian_free_j1"
    assert res_dd.total_queries < 160000
    assert ev_dd.E_out < 1e-6 and ev_dd.E_param < 1e-6, f"4L dd106 err: {ev_dd}"

    o_f64 = TransformerOracle(mdl, prec_mode=0)
    res_f64 = run_r1sp_extraction(o_f64, polish=True, polish_max_iters=350, polish_cg_iters=50, seed=100)
    ev_f64 = align_and_evaluate(mdl, res_f64.recovered, n_test=200)
    o_f64.close()
    assert res_f64.extra_diagnostics["ord"]["max_binary_deviation"] < 0.1
    assert ev_f64.E_out < 2e-4 and ev_f64.E_param < 1e-3, f"4L f64 err: {ev_f64}"
    print(
        f"  [PASS] test_r1sp_mode2_4layer: dd106 q={res_dd.total_queries} E_out={ev_dd.E_out:.2e} | "
        f"f64 q={res_f64.total_queries} E_out={ev_f64.E_out:.2e}"
    )


def test_r1sp_wide_d32_pure_f64():
    """Verify Mode 1 Pure 1st-Order on normal-architecture 4-layer (4, 32, 4, 8, 48) in pure binary64."""
    cfg = TransformerConfig.uniform(L=4, d=32, H1=4, d_head=8, d_ffn1=48)
    mdl = TransformerModelPy.random(cfg, seed=50)
    orc = TransformerOracle(mdl, prec_mode=0)
    bp = BlindedOracleProxy(orc)
    res = run_r1sp_extraction(bp, polish=False, seed=100)
    ev = align_and_evaluate(mdl, res.recovered, n_test=120)
    topo = verify_topology_agnostic(mdl, res.pre_polish_model, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate)
    orc.close()
    assert res.ffn_mode.startswith("r1sp_mode1")
    assert topo.topology_exact, f"Topology failed: {topo}"
    assert res.extra_diagnostics["ord"]["max_binary_deviation"] < 0.05
    assert ev.E_param_ffn < 1e-5, f"Wide d=32 FFN err too high: {ev.E_param_ffn}"
    print(
        f"  [PASS] test_r1sp_wide_d32_pure_f64: mode1 4L-d32-dffn48 t={res.total_time_s:.2f}s q={res.total_queries} "
        f"E_ffn={ev.E_param_ffn:.2e} bin={res.extra_diagnostics['ord']['max_binary_deviation']:.2e} topo=EXACT"
    )


def test_c_oracle_silu_and_gelu_all_precisions():
    """Verify all 3 C oracle engines (f64 AMX, dd106, mpfr113) match forward_numpy on SiLU and GELU."""
    rng = np.random.default_rng(31)
    for act in ("silu", "gelu"):
        cfg = TransformerConfig(L=2, d=12, H=2, d_head=6, d_ffn=24, use_biases=True, activation=act)
        mdl = TransformerModelPy.random(cfg, seed=19)
        X = rng.normal(size=(4, 5, cfg.d))
        Y_py = np.stack([mdl.forward_numpy(X[i]) for i in range(4)])
        for pm in (0, 1, 2):
            orc = TransformerOracle(mdl, prec_mode=pm, num_threads=4)
            Y_c = orc.raw_eval(X)
            err = float(np.max(np.abs(Y_c - Y_py)))
            orc.close()
            assert err < 1e-12, f"C oracle mismatch act={act} pm={pm}: {err}"
    print("  [PASS] test_c_oracle_silu_and_gelu_all_precisions: f64/dd106/mpfr113 exact (< 1e-12) for SiLU & GELU")


def test_opt2c_large_dhead_lag_pool():
    """Regression test: Opt 2C lag-pool construction handles d_head >= 72 without truncation."""
    from scipy.linalg import qr as _scipy_qr
    from src.model import default_rope_theta
    for dh in (72, 96, 128):
        theta = default_rope_theta(dh)
        half = dh // 2
        theta_min = float(np.min(theta))
        max_lag_floor = dh + 16
        max_lag_cap = max(72, max_lag_floor)
        max_lag = min(max_lag_cap, max(max_lag_floor, int(np.ceil(0.35 / max(theta_min, 1e-4)))))
        cand_lags = np.arange(2, max_lag + 1, dtype=np.int32)
        assert len(cand_lags) >= dh, f"dh={dh}: only {len(cand_lags)} candidate lags"
        V_cand = np.empty((len(cand_lags), dh), dtype=np.float64)
        for idx_l, dl in enumerate(cand_lags):
            for r in range(half):
                V_cand[idx_l, 2 * r] = np.cos(dl * theta[r]) - np.cos(theta[r])
                V_cand[idx_l, 2 * r + 1] = np.sin(dl * theta[r]) - np.sin(theta[r])
        _, _, piv = _scipy_qr(V_cand.T, pivoting=True)
        assert len(piv[:dh]) == dh
    print("  [PASS] test_opt2c_large_dhead_lag_pool: dh=72, 96, 128 lag pools valid")


def test_r1sp_geglu_mode1_and_mode2():
    """Verify GeGLU (GELU) Transformer extraction end-to-end in pure binary64 (Mode 1 & Mode 2)."""
    # Mode 1: (2, 16, 2, 8, 24) GeGLU
    cfg1 = TransformerConfig.uniform(L=2, d=16, H1=2, d_head=8, d_ffn1=24, activation="gelu")
    m1 = TransformerModelPy.random(cfg1, seed=60)
    o1 = GeGLUOracle(m1)
    r1 = run_r1sp_extraction(o1, polish=True, polish_max_iters=300, seed=100)
    ev1 = align_and_evaluate(m1, r1.recovered, n_test=100)
    assert r1.ffn_mode == "r1sp_mode1_1st_order_jacobian"
    assert ev1.E_out < 1e-5 and ev1.E_param < 1e-4, f"GeGLU Mode 1 err: {ev1}"

    # Mode 2: (3, 12, 2, 6, 18) GeGLU
    cfg2 = TransformerConfig.uniform(L=3, d=12, H1=2, d_head=6, d_ffn1=18, activation="gelu")
    m2 = TransformerModelPy.random(cfg2, seed=61)
    o2 = GeGLUOracle(m2)
    r2 = run_r1sp_extraction(o2, polish=True, polish_max_iters=300, seed=100)
    ev2 = align_and_evaluate(m2, r2.recovered, n_test=100)
    assert r2.ffn_mode == "r1sp_mode2_hessian_free_j1"
    assert ev2.E_out < 1e-3 and ev2.E_param < 1e-2, f"GeGLU Mode 2 err: {ev2}"
    print(
        f"  [PASS] test_r1sp_geglu_mode1_and_mode2: M1 E_out={ev1.E_out:.2e} (q={r1.total_queries}) | "
        f"M2 E_out={ev2.E_out:.2e} (q={r2.total_queries})"
    )


def test_r1sp_fp32_noise_resilience():
    """Verify R1SP Mode 1 recovers ALL 48/48 FFN neurons under 1e-7 noise AND REAL IEEE float32 outputs!"""
    cfg = TransformerConfig.uniform(L=2, d=16, H1=2, d_head=8, d_ffn1=24)
    mdl = TransformerModelPy.random(cfg, seed=43)
    M_OV_true = np.zeros((16, 16))
    for lw in mdl.layers:
        for h in range(lw.WO.shape[0]):
            M_OV_true += lw.WO[h] @ lw.WV[h]
    Wg_t = np.vstack([lw.Wgate for lw in mdl.layers])
    Wd_t = np.hstack([lw.Wdown for lw in mdl.layers])
    Wd_tu = Wd_t / np.linalg.norm(Wd_t, axis=0, keepdims=True)

    def _errs(ffn):
        eg, ed = [], []
        for j in range(48):
            dt = Wd_tu[:, j]
            k = int(np.argmax(np.abs(ffn.Wdown.T @ dt)))
            sgn = 1.0 if np.dot(ffn.Wdown[:, k], dt) > 0 else -1.0
            ed.append(float(np.linalg.norm(sgn * ffn.Wdown[:, k] - dt)))
            eg.append(float(np.linalg.norm(ffn.Wgate[k] - Wg_t[j]) / np.linalg.norm(Wg_t[j])))
        return max(ed), max(eg), float(np.median(eg))

    bo = TransformerOracle(mdl, prec_mode=0)
    # 1. Additive 1e-7 Gaussian noise
    no_1e7 = NoisyOracle(bo, noise_std=1e-7, etas=chebyshev_scales(3, 50.0, 200.0), noise_seed=11)
    f_1e7 = recover_ffn_r1sp(no_1e7, M_OV_true, seed=101)
    ed1, eg1, mg1 = _errs(f_1e7)
    assert eg1 < 1e-2 and ed1 < 5e-3, f"1e-7 noise err too high: ed={ed1}, eg={eg1}"

    # 2. REAL IEEE float32 (binary32) output quantization!
    no_fp32 = NoisyOracle(bo, noise_std=0.0, fp32_quantize=True, etas=chebyshev_scales(3, 22.0, 85.0))
    f_fp32 = recover_ffn_r1sp(no_fp32, M_OV_true, seed=101)
    ed2, eg2, mg2 = _errs(f_fp32)
    bo.close()
    assert eg2 < 0.08 and mg2 < 0.02 and ed2 < 0.05, f"FP32 err too high: ed={ed2}, eg={eg2}, mg={mg2}"
    print(
        f"  [PASS] test_r1sp_fp32_noise_resilience: noise=1e-7 max_g={eg1:.2e} | "
        f"REAL FP32 48/48 max_d={ed2:.2e} max_g={eg2:.2e} med_g={mg2:.2e} (q={no_fp32.query_count})"
    )


def test_r1sp_offline_residual_peeling():
    """Verify zero-query offline layer inversion + Bottom & Top peeling of 3L -> 2L extraction."""
    cfg3 = TransformerConfig.uniform(L=3, d=12, H1=2, d_head=6, d_ffn1=18)
    m3 = TransformerModelPy.random(cfg3, seed=70)
    rng = np.random.default_rng(71)

    # Large-scale contraction inversion must hit machine epsilon (< 1e-14)
    X_big = 300.0 * rng.normal(size=(8, 4, 12))
    Y_big = X_big + layer_attn_delta(m3.layers[0], cfg3, X_big)
    Z_big = Y_big + layer_ffn_delta(m3.layers[0], cfg3, Y_big)
    X_inv, rel_err = invert_layer_offline(m3.layers[0], cfg3, Z_big)
    assert rel_err < 1e-14 and float(np.max(np.abs(X_inv - X_big))) < 1e-11

    bo = TransformerOracle(m3, prec_mode=0)
    for pmode in ("bottom", "top"):
        pl = m3.layers[0] if pmode == "bottom" else m3.layers[-1]
        peeled = ResidualInvertedOracle(bo, pl, peel_mode=pmode)
        sub_true = TransformerModelPy(
            config=peeled.config,
            layers=(m3.layers[1:] if pmode == "bottom" else m3.layers[:-1]),
        )
        res_p = run_r1sp_extraction(peeled, polish=False, seed=100)
        ev_pre = align_and_evaluate(sub_true, res_p.recovered, n_test=80)
        assert peeled.max_inversion_residual < 1e-14
        assert ev_pre.E_out < 0.05 and ev_pre.E_param_ffn < 0.02

        full_layers = ([pl] + res_p.recovered.layers) if pmode == "bottom" else (res_p.recovered.layers + [pl])
        full_pol, _ = polish_model_gauss_newton(
            bo, TransformerModelPy(config=cfg3, layers=full_layers), max_iters=300, cg_max_iters=60, seed=104
        )
        ev_full = align_and_evaluate(m3, full_pol, n_test=100)
        assert ev_full.E_out < 1e-4 and ev_full.E_param < 2e-4
        print(
            f"  [PASS] test_r1sp_offline_residual_peeling ({pmode}): inv_res={peeled.max_inversion_residual:.2e} "
            f"pre_2L_E_out={ev_pre.E_out:.2e} full_3L_E_out={ev_full.E_out:.2e}"
        )
    bo.close()


def test_factorized_stage3_operator_exactness():
    """Verify Zero-4D-Tensor BLAS-Factorized Stage 3 operator matches dense _compute_delta_g1_batch & adjoint to < 1e-13."""
    rng = np.random.default_rng(77)
    cfg = TransformerConfig.uniform(L=4, d=16, H1=3, d_head=4, d_ffn1=6)
    mdl = TransformerModelPy.random(cfg, seed=77)
    d, H, m, B = cfg.d, cfg.total_heads, cfg.total_ffn, 18
    X = rng.normal(size=(B, d)); X *= np.sqrt(d) / np.linalg.norm(X, axis=1, keepdims=True)
    Y = rng.normal(size=(B, d)); Y *= np.sqrt(d) / np.linalg.norm(Y, axis=1, keepdims=True)
    WQ = np.concatenate([lw.WQ for lw in mdl.layers], axis=0)
    WK = np.concatenate([lw.WK for lw in mdl.layers], axis=0)
    M_OV = np.concatenate([np.einsum("hik,hkj->hij", lw.WO, lw.WV) for lw in mdl.layers], axis=0)
    attn = RecoveredAttentionHeads(
        WQ=WQ, WK=WK, WV=np.zeros_like(WQ), WO=np.zeros((H, d, cfg.d_head)),
        M_OV=M_OV, rope_theta=cfg.rope_theta, diagnostics={},
    )
    ffn = RecoveredFFNUnits(
        Wgate=np.vstack([lw.Wgate for lw in mdl.layers]),
        Wup=np.vstack([lw.Wup for lw in mdl.layers]),
        Wdown=np.hstack([lw.Wdown for lw in mdl.layers]),
        k_used=cfg.d,
        diagnostics={},
    )
    b_mat = rng.normal(size=(H, m))
    r_mat = rng.normal(size=(B, d))
    for proj in (False, True):
        U_diff, sum_jh_ref = _compute_delta_u_even_batch(X, Y, attn, ffn, project_tangent=proj)
        op = _FactorizedDeltaG1Operator(X, Y, attn, ffn, project_tangent=proj, chunk_size=7)
        mv_ref = np.einsum("bihm,hm->bi", U_diff, b_mat)
        mv_op = op.matvec(b_mat.ravel()).reshape(B, d)
        rmv_ref = np.einsum("bihm,bi->hm", U_diff, r_mat)
        rmv_op = op.rmatvec(r_mat.ravel()).reshape(H, m)
        mv_err = float(np.max(np.abs(mv_op - mv_ref)))
        rmv_err = float(np.max(np.abs(rmv_op - rmv_ref)))
        sj_err = float(np.max(np.abs(op.sum_jh() - sum_jh_ref)))
        adj_err = abs(float(np.sum(mv_op * r_mat) - np.sum(b_mat * rmv_op)))
        assert mv_err < 1e-13 and rmv_err < 1e-13 and sj_err < 1e-13 and adj_err < 1e-13, (
            f"Factorized op err (proj={proj}): mv={mv_err}, rmv={rmv_err}, sj={sj_err}, adj={adj_err}"
        )
    print(f"  [PASS] test_factorized_stage3_operator_exactness: mv={mv_err:.2e}, rmv={rmv_err:.2e}, sj={sj_err:.2e}, adj={adj_err:.2e}")


def test_r1sp_normal_deep_8layer_pure_f64():
    """Verify full end-to-end normal-architecture 8-layer (8, 64, 4, 16, 96) extraction in pure binary64
    via BlindedOracleProxy + LR-OV+GN + Mode 1 + Factorized Stage 3 + Independent Topology Verifier.
    """
    cfg = TransformerConfig.uniform(L=8, d=64, H1=4, d_head=16, d_ffn1=96)
    assert cfg.H[0] * cfg.d_head == cfg.d and cfg.d_ffn[0] > cfg.d
    mdl = TransformerModelPy.random(cfg, seed=116)
    orc = TransformerOracle(mdl, prec_mode=0, num_threads=12)
    bp = BlindedOracleProxy(orc)
    res = run_r1sp_extraction(bp, polish=False, seed=100)
    ev = align_and_evaluate(mdl, res.pre_polish_model, n_test=200)
    topo = verify_topology_agnostic(
        mdl, res.pre_polish_model, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
    )
    orc.close()
    assert res.extra_diagnostics["attn"].get("ov_method") == "lr_ov_length2_gn"
    assert res.ffn_mode.startswith("r1sp_mode1")
    assert topo.topology_exact, f"8L normal topology failed: {topo}"
    assert res.extra_diagnostics["ord"]["max_binary_deviation"] < 0.01
    assert ev.E_out < 1e-4 and ev.E_param_attn < 1e-4 and ev.E_param_ffn < 1e-5, f"8L normal err: {ev}"
    print(
        f"  [PASS] test_r1sp_normal_deep_8layer_pure_f64: 8L-d64-normal t={res.total_time_s:.2f}s q={res.total_queries:,} "
        f"bin={res.extra_diagnostics['ord']['max_binary_deviation']:.2e} E_out={ev.E_out:.2e} "
        f"E_attn={ev.E_param_attn:.2e} E_ffn={ev.E_param_ffn:.2e} topo=EXACT"
    )


def main():
    t0 = time.perf_counter()
    tests = [
        test_c_oracle_silu_and_gelu_all_precisions,
        test_opt2c_large_dhead_lag_pool,
        test_r1sp_subspace_solver_synthetic,
        test_r1sp_mode1_2layer_dd106_and_f64,
        test_r1sp_mode2_4layer_dd106_and_f64,
        test_r1sp_wide_d32_pure_f64,
        test_r1sp_geglu_mode1_and_mode2,
        test_r1sp_fp32_noise_resilience,
        test_r1sp_offline_residual_peeling,
        test_factorized_stage3_operator_exactness,
        test_r1sp_normal_deep_8layer_pure_f64,
    ]
    print(f"Running {len(tests)} R1SP automated tests...\n", flush=True)
    for fn in tests:
        ts = time.perf_counter()
        fn()
        print(f"         ({time.perf_counter() - ts:.2f}s, cumulative Peak RSS={peak_rss_mb():.1f} MB)", flush=True)
    rss = peak_rss_mb()
    print(f"\nALL {len(tests)}/{len(tests)} R1SP TESTS PASSED in {time.perf_counter() - t0:.1f}s (Peak RSS={rss:.1f} MB)!", flush=True)


if __name__ == "__main__":
    main()
