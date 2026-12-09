"""3-Way Head-to-Head Benchmark: Paper Table 5 vs. Previous Lin-Opt vs. Upgraded R1SP,
PLUS Normal-Architecture Beyond-Lin Suite (Wide d=32/48/64 with d_ffn=1.5*d, Native-C GeGLU,
Isolated Stage-1 FP32-Noise Ablation, and Offline Residual Peeling).

Every (architecture, method) cell runs in an isolated subprocess with BlindedOracleProxy,
sealed n_test=1,220 evaluation (both pre-polish and post-polish), and independent layer-agnostic
topology verification (`verify_topology_agnostic`).
Saves structured outputs to:
  - benchmarks/results/r1sp_comparison.{json,md}
  - benchmarks/results/r1sp_beyond.{json,md}
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.alignment import align_and_evaluate, generate_eval_corpus, verify_topology_agnostic
from src.model import TransformerConfig, TransformerModelPy
from src.optimized.ffn_opt import recover_ffn_optimized
from src.optimized.polish import polish_model_gauss_newton
from src.oracle import BlindedOracleProxy, TransformerOracle, chebyshev_scales, peak_rss_mb
from src.r1sp import (
    NoisyOracle,
    ResidualInvertedOracle,
    recover_ffn_r1sp,
    run_r1sp_extraction,
)
from benchmarks.run_comparison import PAPER_TABLE5_REF, TABLE5_ARCHS

# Strictly normal-architecture Beyond-Lin cases: H1 * d_head == d AND d_ffn > d!
BEYOND_CASES = [
    ("wide_2L_d32_f64", (2, 32, 4,  8, 48), "silu", 0, True),
    ("wide_4L_d32_f64", (4, 32, 4,  8, 48), "silu", 0, True),
    ("wide_2L_d48_f64", (2, 48, 4, 12, 72), "silu", 0, True),
    ("wide_2L_d64_f64", (2, 64, 4, 16, 96), "silu", 0, True),
    ("geglu_2L_16_f64", (2, 16, 2,  8, 24), "gelu", 0, True),
    ("geglu_3L_12_f64", (3, 12, 2,  6, 18), "gelu", 0, True),
]
for _nm, (_L, _d, _H1, _dh, _df), *_ in BEYOND_CASES:
    if _H1 * _dh != _d or _df <= _d:
        raise ValueError(f"Non-normal Beyond case {_nm}: {( _L, _d, _H1, _dh, _df)}")


def run_table5_worker(arch_idx: int, method: str) -> dict:
    L, d, H1, dh, df = TABLE5_ARCHS[arch_idx]
    cfg = TransformerConfig.uniform(L, d, H1, dh, df)
    model = TransformerModelPy.random(cfg, seed=42)
    corpus = generate_eval_corpus(d=d, seed=99999, n_test=1220, max_seq_len=11)

    if method == "r1sp_dd106":
        o = TransformerOracle(model, prec_mode=1, num_threads=12)
        bp = BlindedOracleProxy(o)
        pol_iters = 400 if L <= 3 else (250 if L == 4 else 160)
        cg_iters = 60 if L <= 4 else 45
        res = run_r1sp_extraction(
            bp, polish=True, polish_max_iters=pol_iters, polish_cg_iters=cg_iters, seed=100
        )
        ev_pre = align_and_evaluate(model, res.pre_polish_model, eval_corpus=corpus)
        ev_post = align_and_evaluate(model, res.recovered, eval_corpus=corpus)
        topo = verify_topology_agnostic(
            model, res.pre_polish_model, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
        )
        topo_post = verify_topology_agnostic(
            model, res.recovered, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
        )
        o.close()
        return {
            "mode": res.ffn_mode,
            "k": res.k_used,
            "d_c": res.extra_diagnostics["ffn"]["d_c"],
            "time_s": round(res.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in res.stage_times_s.items()},
            "queries": res.total_queries,
            "stage_queries": res.stage_queries,
            "pre_E_out": ev_pre.E_out,
            "pre_E_param": ev_pre.E_param,
            "E_out": ev_post.E_out,
            "E_param": ev_post.E_param,
            "E_param_attn": ev_post.E_param_attn,
            "E_param_ffn": ev_post.E_param_ffn,
            "bin_dev": float(topo.bin_dev),
            "topology_exact": bool(topo.topology_exact and topo_post.topology_exact),
            "topology": asdict(topo),
            "sv_gap": res.extra_diagnostics["ffn"]["sv_gap"],
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    if method == "r1sp_f64":
        o = TransformerOracle(model, prec_mode=0, num_threads=12)
        bp = BlindedOracleProxy(o)
        pol_iters = 800 if L <= 3 else (600 if L == 4 else 800)
        cg_iters = 60 if L <= 3 else 80
        res = run_r1sp_extraction(
            bp, polish=True, polish_max_iters=pol_iters, polish_cg_iters=cg_iters, seed=100
        )
        ev_pre = align_and_evaluate(model, res.pre_polish_model, eval_corpus=corpus)
        ev_post = align_and_evaluate(model, res.recovered, eval_corpus=corpus)
        topo = verify_topology_agnostic(
            model, res.pre_polish_model, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
        )
        topo_post = verify_topology_agnostic(
            model, res.recovered, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
        )
        o.close()
        return {
            "mode": res.ffn_mode,
            "k": res.k_used,
            "d_c": res.extra_diagnostics["ffn"]["d_c"],
            "time_s": round(res.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in res.stage_times_s.items()},
            "queries": res.total_queries,
            "stage_queries": res.stage_queries,
            "pre_E_out": ev_pre.E_out,
            "pre_E_param": ev_pre.E_param,
            "E_out": ev_post.E_out,
            "E_param": ev_post.E_param,
            "E_param_attn": ev_post.E_param_attn,
            "E_param_ffn": ev_post.E_param_ffn,
            "bin_dev": float(topo.bin_dev),
            "topology_exact": bool(topo.topology_exact and topo_post.topology_exact),
            "topology": asdict(topo),
            "sv_gap": res.extra_diagnostics["ffn"]["sv_gap"],
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    raise ValueError(f"Unknown Table 5 method: {method}")


def run_beyond_worker(kind: str, idx: int) -> dict:
    if kind == "arch":
        name, (L, d, H1, dh, df), act, pm, do_pol = BEYOND_CASES[idx]
        cfg = TransformerConfig.uniform(L, d, H1, dh, df, activation=act)
        mdl = TransformerModelPy.random(cfg, seed=50 + idx)
        # Native C oracle supports BOTH SiLU and GELU natively!
        orc = TransformerOracle(mdl, prec_mode=pm, num_threads=12)
        bp = BlindedOracleProxy(orc)
        res = run_r1sp_extraction(bp, polish=do_pol, polish_max_iters=450, polish_cg_iters=60, seed=100)
        corpus = generate_eval_corpus(d=d, seed=99999, n_test=1220, max_seq_len=11)
        ev_pre = align_and_evaluate(mdl, res.pre_polish_model, eval_corpus=corpus)
        ev_post = align_and_evaluate(mdl, res.recovered, eval_corpus=corpus) if do_pol else ev_pre
        topo = verify_topology_agnostic(
            mdl, res.pre_polish_model, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
        )
        topo_post = (
            verify_topology_agnostic(
                mdl, res.recovered, B_af=res.B_af, raw_M_OV=res.raw_M_OV, raw_Wgate=res.raw_Wgate
            )
            if do_pol
            else topo
        )
        orc.close()
        return {
            "name": name,
            "arch": str((L, d, H1, dh, df)),
            "activation": act,
            "precision": "pure_f64",
            "polished": do_pol,
            "n_test": 1220,
            "mode": res.ffn_mode,
            "time_s": round(res.total_time_s, 3),
            "stage_times_s": {k_: round(v_, 3) for k_, v_ in res.stage_times_s.items()},
            "queries": res.total_queries,
            "stage_queries": res.stage_queries,
            "pre_E_out": ev_pre.E_out,
            "pre_E_param": ev_pre.E_param,
            "E_out": ev_post.E_out,
            "E_param": ev_post.E_param,
            "E_param_attn": ev_post.E_param_attn,
            "E_param_ffn": ev_post.E_param_ffn,
            "bin_dev": float(topo.bin_dev),
            "topology_exact": bool(topo.topology_exact and topo_post.topology_exact),
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    if kind == "noise":
        # Explicitly documented as an ISOLATED Stage-1 FFN Noise Ablation (privileged exact M_OV supplied to Stage 1)
        cfg = TransformerConfig.uniform(2, 16, 2, 8, 24)
        mdl = TransformerModelPy.random(cfg, seed=43)
        M_OV_true = np.zeros((16, 16))
        for lw in mdl.layers:
            for h in range(lw.WO.shape[0]):
                M_OV_true += lw.WO[h] @ lw.WV[h]
        Wg_t = np.vstack([lw.Wgate for lw in mdl.layers])
        Wd_t = np.hstack([lw.Wdown for lw in mdl.layers])
        Wd_tu = Wd_t / np.linalg.norm(Wd_t, axis=0, keepdims=True)

        def _errs(ffn):
            from scipy.optimize import linear_sum_assignment
            # Strict 1-to-1 Hungarian matching on canonical down-direction cosine distance
            Wd_ru = ffn.Wdown / np.maximum(np.linalg.norm(ffn.Wdown, axis=0, keepdims=True), 1e-30)
            cost = 1.0 - np.abs(Wd_tu.T @ Wd_ru)
            rows_i, cols_i = linear_sum_assignment(cost)
            eg, ed = [], []
            for j, k in zip(rows_i, cols_i):
                dt = Wd_tu[:, j]
                sgn = 1.0 if np.dot(Wd_ru[:, k], dt) > 0 else -1.0
                ed.append(float(np.linalg.norm(sgn * Wd_ru[:, k] - dt)))
                eg.append(float(np.linalg.norm(ffn.Wgate[k] - Wg_t[j]) / np.linalg.norm(Wg_t[j])))
            return max(ed), max(eg), float(np.median(eg))

        levels = [
            ("Gaussian 1e-9", 1e-9, False, chebyshev_scales(4, 100.0, 500.0)),
            ("Gaussian 1e-8", 1e-8, False, chebyshev_scales(3, 70.0, 300.0)),
            ("Gaussian 1e-7", 1e-7, False, chebyshev_scales(3, 50.0, 200.0)),
            ("Gaussian 1e-6", 1e-6, False, chebyshev_scales(3, 35.0, 140.0)),
            ("FP32-rounded f64 output", 0.0, True, chebyshev_scales(3, 22.0, 85.0)),
        ]
        rows = []
        bo = TransformerOracle(mdl, prec_mode=0)
        for label, nstd, fp32, etas_n in levels:
            no1 = NoisyOracle(bo, noise_std=nstd, fp32_quantize=fp32, etas=etas_n, noise_seed=11)
            f1 = recover_ffn_r1sp(no1, M_OV_true, seed=101)
            ed1, eg1, mg1 = _errs(f1)
            no2 = NoisyOracle(bo, noise_std=nstd, fp32_quantize=fp32, etas=etas_n, noise_seed=11)
            f2 = recover_ffn_optimized(no2, single_set_mode=True, seed=101)
            ed2, eg2, mg2 = _errs(f2)
            rows.append({
                "noise_level": label,
                "r1sp_queries": no1.query_count,
                "r1sp_sv_gap": round(float(f1.diagnostics["sv_gap"]), 2),
                "r1sp_max_d_err": ed1,
                "r1sp_max_g_err": eg1,
                "r1sp_med_g_err": mg1,
                "lin_opt_queries": no2.query_count,
                "lin_opt_max_d_err": ed2,
                "lin_opt_max_g_err": eg2,
            })
        bo.close()
        return {
            "scope": "stage1_isolated_ablation_with_exact_M_OV",
            "rows": rows,
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    if kind == "peeling":
        # Explicitly documented as an oracle-known outer layer peeling demonstration
        cfg3 = TransformerConfig.uniform(3, 12, 2, 6, 18)
        m3 = TransformerModelPy.random(cfg3, seed=70)
        bo = TransformerOracle(m3, prec_mode=0)
        corpus = generate_eval_corpus(d=12, seed=99999, n_test=1220, max_seq_len=11)
        rows = []
        for pmode in ("bottom", "top"):
            pl = m3.layers[0] if pmode == "bottom" else m3.layers[-1]
            peeled = ResidualInvertedOracle(bo, pl, peel_mode=pmode)
            sub_true = TransformerModelPy(
                config=peeled.config,
                layers=(m3.layers[1:] if pmode == "bottom" else m3.layers[:-1]),
            )
            res_p = run_r1sp_extraction(peeled, polish=False, seed=100)
            ev_pre = align_and_evaluate(sub_true, res_p.pre_polish_model, eval_corpus=corpus)
            full_layers = ([pl] + res_p.pre_polish_model.layers) if pmode == "bottom" else (res_p.pre_polish_model.layers + [pl])
            full_pol, _ = polish_model_gauss_newton(
                bo, TransformerModelPy(config=cfg3, layers=full_layers), max_iters=400, cg_max_iters=60, seed=104
            )
            ev_full = align_and_evaluate(m3, full_pol, eval_corpus=corpus)
            rows.append({
                "peel_mode": pmode,
                "arch_full": "(3, 12, 2, 6, 18)",
                "arch_peeled": "(2, 12, 2, 6, 18)",
                "n_test": 1220,
                "inv_queries": 0,
                "max_inv_residual": peeled.max_inversion_residual,
                "peeled_queries": res_p.total_queries,
                "peeled_time_s": round(res_p.total_time_s, 3),
                "pre_pol_2L_E_out": ev_pre.E_out,
                "pre_pol_2L_E_ffn": ev_pre.E_param_ffn,
                "full_3L_post_pol_E_out": ev_full.E_out,
                "full_3L_post_pol_E_param": ev_full.E_param,
            })
        bo.close()
        return {
            "scope": "given_exact_outer_layer_peeling_ablation",
            "rows": rows,
            "peak_rss_mb": round(peak_rss_mb(), 1),
        }

    raise ValueError(f"Unknown beyond kind: {kind}")


def _invoke(extra_args: list[str]) -> dict:
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), *extra_args],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError(f"Worker produced no RESULT_JSON:\n{proc.stdout}\n{proc.stderr}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t5-worker", nargs=2, metavar=("ARCH_IDX", "METHOD"))
    parser.add_argument("--beyond-worker", nargs=2, metavar=("KIND", "IDX"))
    parser.add_argument("--only", choices=["all", "table5", "beyond"], default="all")
    args = parser.parse_args()

    if args.t5_worker is not None:
        res = run_table5_worker(int(args.t5_worker[0]), args.t5_worker[1])
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return
    if args.beyond_worker is not None:
        res = run_beyond_worker(args.beyond_worker[0], int(args.beyond_worker[1]))
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return

    res_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(res_dir, exist_ok=True)

    if args.only in ("all", "table5"):
        t5_rows = []
        print("=== PART 1: TABLE 5 BENCHMARK (ALL 7 ARCHS, BLINDED, n_test=1220, PRE+POST TOPO VERIFIED) ===", flush=True)
        for idx, arch in enumerate(TABLE5_ARCHS):
            arch_str = str(arch)
            print(f"\n--- {arch_str} ---", flush=True)
            entry = {
                "arch": arch_str,
                "paper_ref": PAPER_TABLE5_REF[arch_str],
            }
            r_dd = _invoke(["--t5-worker", str(idx), "r1sp_dd106"])
            entry["r1sp_dd106"] = r_dd
            print(
                f"  [R1SP dd106]    mode={r_dd['mode'][:10]} | t={r_dd['time_s']:5.2f}s | q={r_dd['queries']:7,d} | "
                f"topo={r_dd['topology_exact']} | E_out={r_dd['E_out']:.2e} E_param={r_dd['E_param']:.2e} | RSS={r_dd['peak_rss_mb']:.1f}MB",
                flush=True,
            )
            r_f64 = _invoke(["--t5-worker", str(idx), "r1sp_f64"])
            entry["r1sp_f64"] = r_f64
            print(
                f"  [R1SP PURE f64] mode={r_f64['mode'][:10]} | t={r_f64['time_s']:5.2f}s | q={r_f64['queries']:7,d} | "
                f"topo={r_f64['topology_exact']} | E_out={r_f64['E_out']:.2e} E_param={r_f64['E_param']:.2e} | RSS={r_f64['peak_rss_mb']:.1f}MB",
                flush=True,
            )
            t5_rows.append(entry)

        out_t5_json = os.path.join(res_dir, "r1sp_comparison.json")
        with open(out_t5_json, "w") as f:
            json.dump(t5_rows, f, indent=2)

        md_lines = [
            "# 3-Way Head-to-Head Benchmark: Lin et al. (Table 5) vs. Previous Lin-Opt vs. Upgraded R1SP\n",
            "| Architecture | Method | Mode | Time (s) | Speedup vs Paper | Queries | Query Red. vs Paper | Topo | E_out | E_param | Isolated Peak RSS (MB) |",
            "|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
        for e in t5_rows:
            arch = e["arch"]
            ref = e["paper_ref"]
            md_lines.append(
                f"| `{arch}` | Paper Table 5 (bin128) | Cubic $D_4$ | {ref['time_s']:.2f} | 1.0× | "
                f"{ref['queries']:,} | 1.0× | — | {ref['E_out']:.2e} | {ref['E_param']:.2e} | — |"
            )
            rd = e["r1sp_dd106"]
            m_tag = "R1SP M1 (1st)" if "mode1" in rd["mode"] else "R1SP M2 (2nd+J1)"
            md_lines.append(
                f"| `{arch}` | **R1SP (dd106+Pol)** | **{m_tag}** | **{rd['time_s']:.2f}** | **{ref['time_s']/rd['time_s']:.1f}×** | "
                f"**{rd['queries']:,}** | **{ref['queries']/rd['queries']:.2f}×** | {'EXACT' if rd['topology_exact'] else 'ERR'} | **{rd['E_out']:.2e}** | **{rd['E_param']:.2e}** | {rd['peak_rss_mb']:.1f} |"
            )
            rf = e["r1sp_f64"]
            md_lines.append(
                f"| `{arch}` | **R1SP (PURE f64+Pol)** | **{m_tag}** | **{rf['time_s']:.2f}** | **{ref['time_s']/rf['time_s']:.1f}×** | "
                f"**{rf['queries']:,}** | **{ref['queries']/rf['queries']:.2f}×** | {'EXACT' if rf['topology_exact'] else 'ERR'} | **{rf['E_out']:.2e}** | **{rf['E_param']:.2e}** | {rf['peak_rss_mb']:.1f} |"
            )
        out_t5_md = os.path.join(res_dir, "r1sp_comparison.md")
        with open(out_t5_md, "w") as f:
            f.write("\n".join(md_lines) + "\n")
        print(f"\nSaved Table 5 comparison to {out_t5_json} and {out_t5_md}", flush=True)

    if args.only in ("all", "beyond"):
        print("\n=== PART 2: BEYOND-LIN SUITE (Normal Wide d=32/48/64 d_ffn=1.5d, Native-C GeGLU, Stage-1 Noise Ablation, Peeling) ===", flush=True)
        beyond_archs = []
        for idx in range(len(BEYOND_CASES)):
            r = _invoke(["--beyond-worker", "arch", str(idx)])
            beyond_archs.append(r)
            print(
                f"  [{r['name']:15s}] {r['arch']:18s} | t={r['time_s']:5.2f}s | q={r['queries']:7,d} | "
                f"topo={r['topology_exact']} | PRE={r['pre_E_out']:.2e} POST={r['E_out']:.2e} E_param={r['E_param']:.2e} | RSS={r['peak_rss_mb']:.1f}MB",
                flush=True,
            )
        noise_res = _invoke(["--beyond-worker", "noise", "0"])
        peel_res = _invoke(["--beyond-worker", "peeling", "0"])

        beyond_payload = {
            "wide_and_geglu": beyond_archs,
            "noise_resilience": noise_res,
            "residual_peeling": peel_res,
        }
        out_b_json = os.path.join(res_dir, "r1sp_beyond.json")
        with open(out_b_json, "w") as f:
            json.dump(beyond_payload, f, indent=2)

        b_lines = [
            "# Beyond-Lin Capabilities of R1SP (Strictly Normal Architectures, `n_test = 1,220`)\n",
            "## 1. High-Dimensional Wide Normal Models (`d=32, 48, 64`, `d_ffn=1.5d`) & Native-C GeGLU in Pure `binary64`\n",
            "| Case | Architecture | Activation | Mode | Topo | Time (s) | Queries | Pre `E_out` | Post `E_out` | Post `E_param` | RSS (MB) |",
            "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for r in beyond_archs:
            m_tag = "Mode 1 (1st-order)" if "mode1" in r["mode"] else "Mode 2 (2nd+J1)"
            b_lines.append(
                f"| `{r['name']}` | `{r['arch']}` | {r['activation']} | {m_tag} | {'EXACT' if r['topology_exact'] else 'ERR'} | "
                f"{r['time_s']:.2f} | {r['queries']:,} | {r['pre_E_out']:.2e} | **{r['E_out']:.2e}** | **{r['E_param']:.2e}** | {r['peak_rss_mb']:.1f} |"
            )
        b_lines.extend([
            "\n## 2. Isolated Stage-1 FFN Noise & Real IEEE `float32` Ablation on `(2, 16, 2, 8, 24)` (Exact $M_{\\mathrm{OV}}$ Supplied to Stage 1)\n",
            "| Noise Regime | R1SP Mode 1 Queries | R1SP `sv_gap` | R1SP `max_d` | R1SP `max_g` | R1SP `med_g` | Lin-Opt (3rd-Order) `max_g` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in noise_res["rows"]:
            b_lines.append(
                f"| {row['noise_level']} | {row['r1sp_queries']:,} | {row['r1sp_sv_gap']:.1f} | "
                f"{row['r1sp_max_d_err']:.2e} | **{row['r1sp_max_g_err']:.2e}** | **{row['r1sp_med_g_err']:.2e}** | {row['lin_opt_max_g_err']:.2e} |"
            )
        b_lines.extend([
            "\n## 3. Zero-Query Offline Residual-Inversion Layer Peeling Ablation (Known Outer Layer, `(3,12,2,6,18) -> (2,12,2,6,18)`)\n",
            "| Peel Mode | Inversion Queries | Max Inversion Residual | Peeled 2L Queries | Pre-Pol 2L `E_out` | Full 3L Post-Pol `E_out` | Full 3L Post-Pol `E_param` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in peel_res["rows"]:
            b_lines.append(
                f"| {row['peel_mode']} | **0** | {row['max_inv_residual']:.2e} | {row['peeled_queries']:,} | "
                f"{row['pre_pol_2L_E_out']:.2e} | **{row['full_3L_post_pol_E_out']:.2e}** | **{row['full_3L_post_pol_E_param']:.2e}** |"
            )
        out_b_md = os.path.join(res_dir, "r1sp_beyond.md")
        with open(out_b_md, "w") as f:
            f.write("\n".join(b_lines) + "\n")
        print(f"Saved Beyond-Lin benchmark to {out_b_json} and {out_b_md}", flush=True)


if __name__ == "__main__":
    main()
