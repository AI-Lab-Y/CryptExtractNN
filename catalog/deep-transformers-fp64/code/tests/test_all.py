"""Comprehensive automated test suite verifying every component, optimization, and extension."""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alignment import align_and_evaluate, generate_eval_corpus, verify_topology_agnostic
from src.appendix_c import test_cubic_boundary_rank, test_quintic_boundary_rank
from src.baseline.pipeline import run_baseline_extraction
from src.baseline.poly_utils import HomogeneousPolySpace, max_m_cubic, max_m_quintic
from src.model import TransformerConfig, TransformerModelPy
from src.optimized.ffn_opt import solve_sparse_cubic_coeffs, sparse_cubic_directions
from src.optimized.pipeline import run_optimized_extraction
from src.optimized.polish import _forward_with_cache, _jvp_pass, _pack_params, _unpack_params, _vjp_pass
from src.oracle import TransformerOracle, chebyshev_scales, peak_rss_mb


class TestOracleAndMath(unittest.TestCase):
    def test_c_oracle_matches_numpy_and_mpfr113(self):
        cfg = TransformerConfig.uniform(2, 8, 2, 4, 8, use_rmsnorm_gains=True)
        model = TransformerModelPy.random(cfg, seed=1)
        rng = np.random.default_rng(2)
        X = rng.normal(size=(3, 4, 8))
        Y_np = model.forward_numpy(X)
        G0_ex = model.G0_exact(X[0])

        for mode, tol_raw, tol_g0 in [(0, 1e-13, 1e-10), (1, 1e-13, 1e-13), (2, 1e-13, 1e-13)]:
            o = TransformerOracle(model, prec_mode=mode, num_threads=4)
            Y_c = o.raw_eval(X)
            G0_c = o.eval_G0(X[0])
            o.close()
            self.assertLess(np.max(np.abs(Y_c - Y_np)), tol_raw)
            self.assertLess(np.max(np.abs(G0_c - G0_ex)), tol_g0)

    def test_sparse_cubic_closed_form(self):
        for k in (4, 8, 12):
            sp3 = HomogeneousPolySpace(k, 3)
            Z, meta = sparse_cubic_directions(k)
            rng = np.random.default_rng(k)
            C_true = rng.normal(size=(sp3.dim, 7))
            vals = sp3.eval_monomials(Z) @ C_true
            C_rec = solve_sparse_cubic_coeffs(vals, sp3, meta)
            self.assertLess(np.max(np.abs(C_rec - C_true)), 1e-12)

    def test_jvp_vjp_exactness(self):
        cfg = TransformerConfig.uniform(
            2, 8, 4, 4, 8, H_kv1=2, has_final_norm=True, vocab_size=12, use_biases=True
        )
        m = TransformerModelPy.random(cfg, seed=7)
        rng = np.random.default_rng(8)
        X = rng.normal(size=(3, 4, 8))
        th = _pack_params(m, optimize_rope=True)
        v = rng.normal(size=th.shape)
        v /= np.linalg.norm(v)
        Y0, cache = _forward_with_cache(m, X)
        jvp = _jvp_pass(m, _unpack_params(m, v, optimize_rope=True), cache, optimize_rope=True)
        eps = 1e-6
        fd = (
            _unpack_params(m, th + eps * v, optimize_rope=True).forward_numpy(X)
            - _unpack_params(m, th - eps * v, optimize_rope=True).forward_numpy(X)
        ) / (2 * eps)
        self.assertLess(np.max(np.abs(jvp - fd)), 1e-8)
        U = rng.normal(size=Y0.shape)
        vjp = _vjp_pass(m, U, cache, optimize_rope=True)
        self.assertLess(abs(np.sum(jvp * U) - np.dot(v, vjp)), 1e-12)

    def test_appendix_c_exact_gf_bounds(self):
        for k in (3, 4, 5, 6):
            mc = max_m_cubic(k)
            v3, w4 = test_cubic_boundary_rank(k, mc, 1009)
            self.assertEqual(v3, 2 * mc + k)
            self.assertEqual(w4, 2 * mc + 1)
            _, w4c = test_cubic_boundary_rank(k, mc + 1, 1009)
            self.assertGreater(w4c, 2 * (mc + 1) + 1)

            mq = max_m_quintic(k)
            v5, w6 = test_quintic_boundary_rank(k, mq, 65521)
            D2, D3 = (k * (k + 1)) // 2, (k * (k + 1) * (k + 2)) // 6
            exp_w6 = (2 * mq + D2) if (2 * mq + k >= D3) else (2 * mq + 1)
            self.assertEqual(w6, exp_w6)
            _, w6c = test_quintic_boundary_rank(k, mq + 1, 65521)
            exp_wc = (2 * (mq + 1) + D2) if (2 * (mq + 1) + k >= D3) else (2 * (mq + 1) + 1)
            self.assertGreater(w6c, exp_wc)


class TestExtractionEndToEnd(unittest.TestCase):
    def test_baseline_and_optimized_2layer(self):
        cfg = TransformerConfig.uniform(2, 12, 3, 4, 16)
        m = TransformerModelPy.random(cfg, seed=42)

        o_b = TransformerOracle(m, prec_mode=1, num_threads=12)
        rb = run_baseline_extraction(o_b, seed=100)
        rep_b = align_and_evaluate(m, rb.recovered, n_test=200)
        o_b.close()
        self.assertLess(rep_b.E_out, 1e-5)
        self.assertLess(rep_b.E_param, 1e-5)

        o_o = TransformerOracle(m, prec_mode=1, num_threads=12)
        ro = run_optimized_extraction(o_o, polish=True, polish_max_iters=800, seed=100)
        rep_o = align_and_evaluate(m, ro.recovered, n_test=200)
        o_o.close()
        self.assertLess(rep_o.E_out, 1e-9)
        self.assertLess(rep_o.E_param, 1e-8)
        self.assertLess(ro.total_queries, rb.total_queries // 3)

    def test_pure_binary64_end_to_end(self):
        cfg = TransformerConfig.uniform(2, 12, 3, 4, 16)
        m = TransformerModelPy.random(cfg, seed=42)
        o = TransformerOracle(m, prec_mode=0, etas=chebyshev_scales(6, 150, 1200), num_threads=12)
        r = run_optimized_extraction(o, polish=True, polish_max_iters=1500, seed=100)
        rep = align_and_evaluate(m, r.recovered, n_test=200)
        o.close()
        self.assertLess(rep.E_out, 1e-6)
        self.assertLess(rep.E_param, 1e-5)

    def test_extension_final_norm_logits(self):
        cfg = TransformerConfig.uniform(2, 10, 2, 4, 10, has_final_norm=True, vocab_size=24, use_rmsnorm_gains=True)
        m = TransformerModelPy.random(cfg, seed=51)
        o = TransformerOracle(m, prec_mode=1, num_threads=12)
        r = run_optimized_extraction(o, polish=True, seed=100)
        rep = align_and_evaluate(m, r.recovered, n_test=200)
        o.close()
        self.assertLess(rep.E_out, 1e-7)
        self.assertLess(rep.E_unemb, 1e-9)

    def test_extension_gqa_and_gains(self):
        cfg = TransformerConfig.uniform(2, 10, 4, 4, 12, H_kv1=2, use_rmsnorm_gains=True)
        m = TransformerModelPy.random(cfg, seed=62)
        o = TransformerOracle(m, prec_mode=1, num_threads=12)
        r = run_optimized_extraction(o, polish=True, seed=100)
        rep = align_and_evaluate(m, r.recovered, n_test=200)
        o.close()
        self.assertEqual(r.recovered.config.H_kv, [2, 2])
        self.assertLess(rep.E_out, 1e-9)

    def test_extension_biases(self):
        cfg = TransformerConfig.uniform(2, 10, 2, 4, 10, use_biases=True)
        m = TransformerModelPy.random(cfg, seed=73)
        o = TransformerOracle(m, prec_mode=1, num_threads=12)
        r = run_optimized_extraction(o, polish=True, seed=100)
        rep = align_and_evaluate(m, r.recovered, n_test=200)
        o.close()
        self.assertLess(rep.E_out, 1e-4)

    def test_extension_unknown_rope_and_full_dhead(self):
        cfg = TransformerConfig.uniform(
            2, 8, 2, 8, 12, rope_theta=np.array([1.37, 0.81, 0.29, 0.045]), use_rmsnorm_gains=True
        )
        m = TransformerModelPy.random(cfg, seed=84)
        o = TransformerOracle(m, prec_mode=1, num_threads=12)
        r = run_optimized_extraction(o, unknown_rope=True, polish=True, seed=100)
        rep = align_and_evaluate(m, r.recovered, n_test=200)
        o.close()
        self.assertLess(rep.E_out, 1e-9)
        self.assertLess(rep.E_rope, 1e-10)

    def test_evaluator_positive_and_negative_controls(self):
        """Verify legal gauge invariance (positive controls) and strict failure on all 8 negative controls."""
        import copy

        # Build a biased model with RMSNorm gains + RoPE to test every identifiable parameter
        cfg = TransformerConfig.uniform(
            2, 10, 2, 4, 12, use_rmsnorm_gains=True, use_biases=True
        )
        m = TransformerModelPy.random(cfg, seed=11)
        corpus = generate_eval_corpus(cfg.d, seed=99, n_test=44, max_seq_len=4)

        # --- Positive control: legal gauge transforms (permutation, gain absorption, reciprocal scale,
        #     RoPE 2x2 rotation, OV basis change, and (bV+t, bO-WO@t) bias shift) ---
        m_g = copy.deepcopy(m).absorb_rmsnorm_gains()
        rng = np.random.default_rng(12)
        for lw in m_g.layers:
            # Permute FFN neurons + reciprocal up/down scaling
            pf = rng.permutation(lw.Wgate.shape[0])
            sc = rng.uniform(0.5, 2.0, size=lw.Wgate.shape[0])
            lw.Wgate = lw.Wgate[pf]
            lw.bgate = lw.bgate[pf]
            lw.Wup = lw.Wup[pf] * sc[:, None]
            lw.bup = lw.bup[pf] * sc
            lw.Wdown = lw.Wdown[:, pf] / sc[None, :]
            # Permute heads + OV basis change + RoPE 2x2 gauge + attention bias shift (bV+t, bO-WO@t)
            ph = rng.permutation(lw.WO.shape[0])
            lw.WQ, lw.WK, lw.WV, lw.WO = lw.WQ[ph], lw.WK[ph], lw.WV[ph], lw.WO[ph]
            lw.bQ, lw.bK, lw.bV = lw.bQ[ph], lw.bK[ph], lw.bV[ph]
            for h in range(lw.WO.shape[0]):
                A = rng.normal(size=(cfg.d_head, cfg.d_head)) + 3.0 * np.eye(cfg.d_head)
                lw.WV[h] = A @ lw.WV[h]
                lw.bV[h] = A @ lw.bV[h]
                lw.WO[h] = lw.WO[h] @ np.linalg.inv(A)
                t_shift = rng.normal(scale=0.3, size=(cfg.d_head,))
                lw.bV[h] = lw.bV[h] + t_shift
                lw.bO = lw.bO - lw.WO[h] @ t_shift
                for r in range(cfg.d_head // 2):
                    ang, rho = 0.7, 1.3
                    C = rho * np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                    C_invT = C / (rho * rho)
                    lw.WQ[h, 2 * r : 2 * r + 2] = C @ lw.WQ[h, 2 * r : 2 * r + 2]
                    lw.bQ[h, 2 * r : 2 * r + 2] = C @ lw.bQ[h, 2 * r : 2 * r + 2]
                    lw.WK[h, 2 * r : 2 * r + 2] = C_invT @ lw.WK[h, 2 * r : 2 * r + 2]
                    lw.bK[h, 2 * r : 2 * r + 2] = C_invT @ lw.bK[h, 2 * r : 2 * r + 2]

        rep_pos = align_and_evaluate(m, m_g, eval_corpus=corpus)
        self.assertLess(rep_pos.E_out, 1e-12)
        self.assertLess(rep_pos.E_param, 1e-12)

        # Positive topology control
        H, mf = cfg.total_heads, cfg.total_ffn
        h_lyrs = np.concatenate([np.full(cfg.H[l], l) for l in range(cfg.L)])
        f_lyrs = np.concatenate([np.full(cfg.d_ffn[l], l) for l in range(cfg.L)])
        B_true = (h_lyrs[:, None] <= f_lyrs[None, :]).astype(np.float64)
        top_ok = verify_topology_agnostic(m, m_g, B_true)
        self.assertTrue(top_ok.topology_exact)
        self.assertEqual(top_ok.wrong_head_layers, 0)
        self.assertEqual(top_ok.wrong_ffn_layers, 0)
        self.assertEqual(top_ok.wrong_B_bits, 0)

        # --- Negative control 1: n_test == 0 must fail ---
        with self.assertRaises(ValueError):
            align_and_evaluate(m, m_g, n_test=0)

        # --- Negative control 2: NaN predictions / weights must fail ---
        m_nan = copy.deepcopy(m_g)
        m_nan.layers[0].Wdown[:] = np.nan
        with self.assertRaises(ValueError):
            align_and_evaluate(m, m_nan, eval_corpus=corpus)

        # --- Negative control 3: bdown perturbation must fail E_param_ffn and E_param ---
        m_bd = copy.deepcopy(m_g)
        m_bd.layers[-1].bdown[0] += 0.125
        rep_bd = align_and_evaluate(m, m_bd, eval_corpus=corpus)
        self.assertGreater(rep_bd.E_param_ffn, 0.12)
        self.assertGreater(rep_bd.E_param, 0.12)

        # --- Negative control 4: bO perturbation must fail E_param_attn and E_param ---
        m_bo = copy.deepcopy(m_g)
        m_bo.layers[0].bO[0] += 0.125
        rep_bo = align_and_evaluate(m, m_bo, eval_corpus=corpus)
        self.assertGreater(rep_bo.E_param_attn, 0.12)
        self.assertGreater(rep_bo.E_param, 0.12)

        # --- Negative control 5: RoPE perturbation must fail E_rope and E_param ---
        m_rp = copy.deepcopy(m_g)
        m_rp.config.rope_theta[0] += 0.125
        rep_rp = align_and_evaluate(m, m_rp, eval_corpus=corpus)
        self.assertGreater(rep_rp.E_rope, 0.12)
        self.assertGreater(rep_rp.E_param, 0.12)

        # --- Negative control 6: gamma_final perturbation on Final-RMSNorm-only model ---
        cfg_fn = TransformerConfig.uniform(2, 10, 2, 4, 10, has_final_norm=True, vocab_size=0, use_rmsnorm_gains=True)
        m_fn = TransformerModelPy.random(cfg_fn, seed=13)
        m_fn_bad = copy.deepcopy(m_fn)
        m_fn_bad.gamma_final[0] += 0.2
        rep_fn = align_and_evaluate(m_fn, m_fn_bad, n_test=22, max_seq_len=3)
        self.assertGreater(rep_fn.E_final_norm, 0.19)
        self.assertGreater(rep_fn.E_param, 0.19)

        # --- Negative control 7: single wrong bit in B_af (perfect model & bin_dev==0!) ---
        B_bad = B_true.copy()
        B_bad[0, 0] = 1.0 - B_bad[0, 0]
        top_b = verify_topology_agnostic(m, m_g, B_bad)
        self.assertEqual(top_b.bin_dev, 0.0)
        self.assertEqual(top_b.wrong_B_bits, 1)
        self.assertFalse(top_b.topology_exact)

        # --- Negative control 8: swapped layers in recovered model ---
        m_sw = copy.deepcopy(m_g)
        m_sw.layers = [m_sw.layers[1], m_sw.layers[0]]
        top_sw = verify_topology_agnostic(m, m_sw, B_true)
        self.assertFalse(top_sw.topology_exact)
        self.assertGreater(top_sw.wrong_head_layers, 0)
        self.assertGreater(top_sw.wrong_ffn_layers, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
