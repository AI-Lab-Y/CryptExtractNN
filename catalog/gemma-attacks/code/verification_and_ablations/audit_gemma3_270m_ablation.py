"""Reproducible metric alignment (Paper Eqs. 10-11) and output-precision ablation
on the archived real pretrained google/gemma-3-270m raw score artifacts.

Reads (strictly read-only):
  - D:/Codefield/transformer/qwen2_5_arch_survey_20261202/gemma3_270m_full_output_recovery/artifacts/
  - D:/Codefield/transformer/qwen2_5_arch_survey_20261202/models/google__gemma-3-270m/model.safetensors

Writes:
  - d:/Codefield/transformer/paper_revision_workspace/repro_verification/gemma3_270m_precision_ablation.json
"""
from __future__ import annotations

import json
import math
import struct
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

EXP_ROOT = Path(r"D:\Codefield\transformer\qwen2_5_arch_survey_20261202\gemma3_270m_full_output_recovery")
MODEL_DIR = Path(r"D:\Codefield\transformer\qwen2_5_arch_survey_20261202\models\google__gemma-3-270m")
ART = EXP_ROOT / "artifacts"
OUT_JSON = Path(r"d:\Codefield\transformer\paper_revision_workspace\repro_verification\gemma3_270m_precision_ablation.json")

N_TRAIN = 768
N_TEST = 128
VOCAB = 262144
RANK = 640
COL_BLOCK = 16384


def bf16_round(arr: np.ndarray) -> np.ndarray:
    f32 = arr.astype(np.float32)
    u32 = f32.view(np.uint32)
    rounded = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32).astype(np.float64)


def load_truth() -> tuple[np.ndarray, np.ndarray]:
    sf_path = MODEL_DIR / "model.safetensors"
    with sf_path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen

        def read_bf16(name: str) -> np.ndarray:
            info = header[name]
            s, e = info["data_offsets"]
            f.seek(base + s)
            raw = np.frombuffer(f.read(e - s), dtype=np.uint16)
            u32 = raw.astype(np.uint32) << 16
            return u32.view(np.float32).astype(np.float64).reshape(info["shape"])

        emb = read_bf16("model.embed_tokens.weight")
        w = read_bf16("model.norm.weight")
    return emb, 1.0 + w


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Loading ground-truth tied embedding and final RMSNorm gains...", flush=True)
    emb, gamma = load_truth()
    pe = emb - emb.mean(axis=0, keepdims=True)
    del emb
    g_pe = pe.T @ pe
    sv_pe = np.sqrt(np.maximum(np.linalg.eigvalsh(g_pe), 0.0))
    l_pe = np.linalg.cholesky(g_pe)
    inv_lt_pe = np.linalg.solve(l_pe.T, np.eye(RANK))
    pe_norm_sq = float(np.sum(pe * pe))

    peg = pe * gamma[None, :]
    g_peg = peg.T @ peg
    sv_peg = np.sqrt(np.maximum(np.linalg.eigvalsh(g_peg), 0.0))
    peg_norm_sq = float(np.sum(peg * peg))

    truth_stats = {
        "vocab_size": VOCAB,
        "hidden_size": RANK,
        "gamma_min": float(gamma.min()),
        "gamma_median": float(np.median(gamma)),
        "gamma_max": float(gamma.max()),
        "gamma_max_over_min": float(gamma.max() / gamma.min()),
        "gamma_std": float(gamma.std()),
        "gamma_zero_count": int(np.sum(gamma == 0.0)),
        "cond_PE": float(sv_pe[-1] / sv_pe[0]),
        "cond_PE_gamma": float(sv_peg[-1] / sv_peg[0]),
        "cond_Gram_PE_gamma": float((sv_peg[-1] / sv_peg[0]) ** 2),
    }
    print(f"  gamma in [{truth_stats['gamma_min']:.4f}, {truth_stats['gamma_max']:.4f}] "
          f"(ratio={truth_stats['gamma_max_over_min']:.1f}x), cond(PE)={truth_stats['cond_PE']:.2f}, "
          f"cond(PEg)={truth_stats['cond_PE_gamma']:.2f}", flush=True)

    # Load raw train and test scores (read-only)
    train_raw = np.memmap(ART / "train_raw_scores.f64", dtype=np.float64, mode="r", shape=(N_TRAIN, VOCAB))
    test_raw = np.memmap(ART / "test_raw_scores.f64", dtype=np.float64, mode="r", shape=(N_TEST, VOCAB))
    test_c = np.array(test_raw, dtype=np.float64, copy=True)
    test_c -= test_c.mean(axis=1, keepdims=True)
    test_norm_sq = float(np.sum(test_c * test_c))

    # [2/5] Verify archived FP64 modes under exact Paper Eqs. (10)-(11) + plain P*E
    print("[2/5] Auditing archived FP64 modes under exact Paper Eqs. (10)-(11)...", flush=True)
    archived_results = json.loads((EXP_ROOT / "results.json").read_text(encoding="utf-8"))
    archived_audit = {}
    for mode in ("logit", "logprob", "probability"):
        q = np.memmap(ART / mode / "recovered_right_basis.f64", dtype=np.float64, mode="r", shape=(VOCAB, RANK))
        g_q = np.load(ART / mode / "recovered_basis_gram.npy")
        sv_all = np.load(ART / mode / "singular_values.npy")
        sv640 = sv_all[:RANK]
        l_q = np.linalg.cholesky(g_q)
        inv_lt_q = np.linalg.solve(l_q.T, np.eye(RANK))

        # Exact Eq. (11) held-out projection (vocab-centered raw scores, no train-mean subtraction)
        rhs_test = test_c @ q
        c_test = np.linalg.solve(g_q, rhs_test.T).T
        eq11_etest = float(np.linalg.norm(test_c - c_test @ q.T, ord="fro") / math.sqrt(test_norm_sq))

        # Cross-inner products with PE and PEg
        m_pe = q.T @ pe  # (640, 640)
        m_peg = m_pe * gamma[None, :]
        # Weighted Q*Sigma alignment (matching Paper Eq. 10 & Alg. 1)
        a_pe_w = np.linalg.solve(g_pe, (m_pe.T * sv640[None, :]))
        a_peg_w = np.linalg.solve(g_peg, (m_peg.T * sv640[None, :]))
        # Unweighted Q alignment
        a_pe_u = np.linalg.solve(g_pe, m_pe.T)
        a_peg_u = np.linalg.solve(g_peg, m_peg.T)
        # Exact reverse projection PE -> col(Q) using G_Q^{-1}
        c_pe_to_q = np.linalg.solve(g_q, m_pe)
        c_peg_to_q = np.linalg.solve(g_q, m_peg)
        # Exact principal-angle RMS sin(theta) between col(Q) and col(PE)
        b_ortho = np.linalg.solve(l_pe, np.linalg.solve(l_q, m_pe).T).T
        coef_pe_ortho = inv_lt_pe @ b_ortho.T

        w_pe_sq = w_peg_sq = u_pe_sq = u_peg_sq = 0.0
        rev_pe_sq = rev_peg_sq = chord_sq = 0.0
        w_norm_sq = u_norm_sq = 0.0
        for s in range(0, VOCAB, COL_BLOCK):
            e = min(s + COL_BLOCK, VOCAB)
            qb = np.asarray(q[s:e], dtype=np.float64)
            qw = qb * sv640[None, :]
            peb = pe[s:e]
            pegb = peg[s:e]
            w_norm_sq += float(np.sum(qw * qw))
            u_norm_sq += float(np.sum(qb * qb))
            w_pe_sq += float(np.sum((qw - peb @ a_pe_w) ** 2))
            w_peg_sq += float(np.sum((qw - pegb @ a_peg_w) ** 2))
            u_pe_sq += float(np.sum((qb - peb @ a_pe_u) ** 2))
            u_peg_sq += float(np.sum((qb - pegb @ a_peg_u) ** 2))
            rev_pe_sq += float(np.sum((peb - qb @ c_pe_to_q) ** 2))
            rev_peg_sq += float(np.sum((pegb - qb @ c_peg_to_q) ** 2))
            chord_sq += float(np.sum((qb @ inv_lt_q - peb @ coef_pe_ortho) ** 2))

        am = archived_results["modes"][mode]
        archived_audit[mode] = {
            "archived_double_centered_heldout": float(am["heldout"]["heldout_relative_residual"]),
            "archived_posthoc_equiv_PEg": float(am["truth"]["posthoc_equivalence_relative_error"]),
            "archived_naive_proj_PEg": float(am["truth"]["posthoc_projection_relative_error"]),
            "archived_spectral_gap": float(am["spectrum"]["spectral_gap_retained_over_discarded"]),
            "exact_Eq11_etest": eq11_etest,
            "exact_Eq10_ealign_weighted_PE": math.sqrt(w_pe_sq / w_norm_sq),
            "exact_Eq10_ealign_weighted_PEg": math.sqrt(w_peg_sq / w_norm_sq),
            "exact_ealign_unweighted_PE": math.sqrt(u_pe_sq / u_norm_sq),
            "exact_ealign_unweighted_PEg": math.sqrt(u_peg_sq / u_norm_sq),
            "exact_rev_PE_to_Q": math.sqrt(rev_pe_sq / pe_norm_sq),
            "exact_rev_PEg_to_Q": math.sqrt(rev_peg_sq / peg_norm_sq),
            "exact_rms_sin_theta_PE": math.sqrt(chord_sq / RANK),
        }
        print(f"  archived {mode:11s}: Eq10(PE)={archived_audit[mode]['exact_Eq10_ealign_weighted_PE']:.3e}, "
              f"Eq10(PEg)={archived_audit[mode]['exact_Eq10_ealign_weighted_PEg']:.3e}, "
              f"Eq11_etest={eq11_etest:.3e}, PE->Q={archived_audit[mode]['exact_rev_PE_to_Q']:.3e}, "
              f"rms_sin={archived_audit[mode]['exact_rms_sin_theta_PE']:.3e}", flush=True)

    # [3/5] Precision ablation Pass 1: row-wise LSE and centered row means
    print("[3/5] Precision ablation Pass 1 (row-wise LSE & rounding means)...", flush=True)
    lse = np.empty(N_TRAIN, dtype=np.float64)
    rmean = {k: np.empty(N_TRAIN, dtype=np.float64) for k in ("lp_8dec", "lp_fp32", "lp_bf16", "z_bf16")}
    for s in range(0, N_TRAIN, 64):
        e = min(s + 64, N_TRAIN)
        r = np.array(train_raw[s:e], dtype=np.float64, copy=True)
        m = r.max(axis=1, keepdims=True)
        l = m[:, 0] + np.log(np.sum(np.exp(r - m), axis=1))
        lse[s:e] = l
        lp = r - l[:, None]
        rmean["lp_8dec"][s:e] = np.round(lp, 8).mean(axis=1)
        rmean["lp_fp32"][s:e] = lp.astype(np.float32).astype(np.float64).mean(axis=1)
        rmean["lp_bf16"][s:e] = bf16_round(lp).mean(axis=1)
        rmean["z_bf16"][s:e] = bf16_round(r).mean(axis=1)

    ablation_modes = ("lp_8dec", "lp_fp32", "lp_bf16", "z_bf16")

    def build_block(mode_name: str, s: int, e: int, raw_blk: np.ndarray, lp_blk: np.ndarray) -> np.ndarray:
        if mode_name == "lp_8dec":
            return np.round(lp_blk, 8) - rmean[mode_name][:, None]
        if mode_name == "lp_fp32":
            return lp_blk.astype(np.float32).astype(np.float64) - rmean[mode_name][:, None]
        if mode_name == "lp_bf16":
            return bf16_round(lp_blk) - rmean[mode_name][:, None]
        if mode_name == "z_bf16":
            return bf16_round(raw_blk) - rmean[mode_name][:, None]
        raise ValueError(mode_name)

    # [4/5] Precision ablation Pass 2: Gram matrices & eigendecomposition (single vocab-centered, matching Prop. 1a)
    print("[4/5] Precision ablation Pass 2 (768x768 Grams & eigendecomposition)...", flush=True)
    grams = {k: np.zeros((N_TRAIN, N_TRAIN), dtype=np.float64) for k in ablation_modes}
    for s in range(0, VOCAB, COL_BLOCK):
        e = min(s + COL_BLOCK, VOCAB)
        r = np.array(train_raw[:, s:e], dtype=np.float64, copy=True)
        lp = r - lse[:, None]
        for k in ablation_modes:
            xk = build_block(k, s, e, r, lp)
            grams[k] += xk @ xk.T
            del xk
        del r, lp

    eigs = {}
    for k in ablation_modes:
        gk = 0.5 * (grams[k] + grams[k].T)
        ev, u = eigh(gk, check_finite=False)
        ev = ev[::-1]
        u = u[:, ::-1]
        sv = np.sqrt(np.maximum(ev, 0.0))
        valid = np.where(sv[1:] > 0)[0]
        ratios = sv[:-1] / np.maximum(sv[1:], 1e-300)
        best_idx = int(valid[np.argmax(ratios[valid])])
        eigs[k] = {
            "u640": np.ascontiguousarray(u[:, :RANK]),
            "sv640": sv[:RANK].copy(),
            "sv0": float(sv[0]),
            "sv639": float(sv[RANK - 1]),
            "sv640_disc": float(sv[RANK]),
            "gap_640": float(sv[RANK - 1] / max(sv[RANK], 1e-300)),
            "blind_d": best_idx + 1,
            "blind_max_ratio": float(ratios[best_idx]),
            "min_eig": float(ev[-1]),
        }
        print(f"  {k:8s}: blind_d={eigs[k]['blind_d']:3d}, gap@640={eigs[k]['gap_640']:10.2f}, "
              f"sv[639]={eigs[k]['sv639']:.4f}, sv[640]={eigs[k]['sv640_disc']:.4e}", flush=True)

    # [5/5] Precision ablation Pass 3 & 4: EXACT G_Q^{-1}, Paper Eq. (10) e_align, Paper Eq. (11) e_test
    print("[5/5] Precision ablation Pass 3 & 4 (exact G_Q, Eq. 10 e_align, Eq. 11 e_test)...", flush=True)
    g_q_ab = {k: np.zeros((RANK, RANK), dtype=np.float64) for k in ablation_modes}
    test_q_ab = {k: np.zeros((N_TEST, RANK), dtype=np.float64) for k in ablation_modes}
    pe_q_ab = {k: np.zeros((RANK, RANK), dtype=np.float64) for k in ablation_modes}
    peg_q_ab = {k: np.zeros((RANK, RANK), dtype=np.float64) for k in ablation_modes}

    for s in range(0, VOCAB, COL_BLOCK):
        e = min(s + COL_BLOCK, VOCAB)
        r = np.array(train_raw[:, s:e], dtype=np.float64, copy=True)
        lp = r - lse[:, None]
        tcb = test_c[:, s:e]
        peb = pe[s:e]
        pegb = peg[s:e]
        for k in ablation_modes:
            xk = build_block(k, s, e, r, lp)
            qb = (xk.T @ eigs[k]["u640"]) / eigs[k]["sv640"][None, :]
            g_q_ab[k] += qb.T @ qb
            test_q_ab[k] += tcb @ qb
            pe_q_ab[k] += peb.T @ qb
            peg_q_ab[k] += pegb.T @ qb
            del xk, qb
        del r, lp

    sols = {}
    for k in ablation_modes:
        sv640 = eigs[k]["sv640"]
        gq = 0.5 * (g_q_ab[k] + g_q_ab[k].T)
        sols[k] = {
            "c_test": np.linalg.solve(gq, test_q_ab[k].T).T,
            "a_pe_w": np.linalg.solve(g_pe, pe_q_ab[k] * sv640[None, :]),
            "a_peg_w": np.linalg.solve(g_peg, peg_q_ab[k] * sv640[None, :]),
            "a_pe_u": np.linalg.solve(g_pe, pe_q_ab[k]),
            "c_pe_to_q": np.linalg.solve(gq, pe_q_ab[k].T),
            "orth_max": float(np.max(np.abs(gq - np.eye(RANK)))),
        }

    acc = {k: {"test": 0.0, "w_pe": 0.0, "w_peg": 0.0, "u_pe": 0.0, "rev_pe": 0.0, "wn": 0.0, "un": 0.0}
           for k in ablation_modes}
    for s in range(0, VOCAB, COL_BLOCK):
        e = min(s + COL_BLOCK, VOCAB)
        r = np.array(train_raw[:, s:e], dtype=np.float64, copy=True)
        lp = r - lse[:, None]
        tcb = test_c[:, s:e]
        peb = pe[s:e]
        pegb = peg[s:e]
        for k in ablation_modes:
            xk = build_block(k, s, e, r, lp)
            sv640 = eigs[k]["sv640"]
            qb = (xk.T @ eigs[k]["u640"]) / sv640[None, :]
            qw = qb * sv640[None, :]
            sk = sols[k]
            ak = acc[k]
            ak["test"] += float(np.sum((tcb - sk["c_test"] @ qb.T) ** 2))
            ak["wn"] += float(np.sum(qw * qw))
            ak["un"] += float(np.sum(qb * qb))
            ak["w_pe"] += float(np.sum((qw - peb @ sk["a_pe_w"]) ** 2))
            ak["w_peg"] += float(np.sum((qw - pegb @ sk["a_peg_w"]) ** 2))
            ak["u_pe"] += float(np.sum((qb - peb @ sk["a_pe_u"]) ** 2))
            ak["rev_pe"] += float(np.sum((peb - qb @ sk["c_pe_to_q"]) ** 2))
            del xk, qb, qw
        del r, lp

    ablation_summary = {}
    for k in ablation_modes:
        ak = acc[k]
        ek = eigs[k]
        res = {
            "blind_width_hat_d": ek["blind_d"],
            "blind_max_ratio": ek["blind_max_ratio"],
            "sv_0": ek["sv0"],
            "sv_639": ek["sv639"],
            "sv_640_discarded": ek["sv640_disc"],
            "spectral_gap_640": ek["gap_640"],
            "basis_orth_max_abs": sols[k]["orth_max"],
            "exact_Eq10_ealign_weighted_PE": math.sqrt(ak["w_pe"] / ak["wn"]),
            "exact_Eq10_ealign_weighted_PEg": math.sqrt(ak["w_peg"] / ak["wn"]),
            "exact_ealign_unweighted_PE": math.sqrt(ak["u_pe"] / ak["un"]),
            "exact_rev_PE_to_Q": math.sqrt(ak["rev_pe"] / pe_norm_sq),
            "exact_Eq11_etest": math.sqrt(ak["test"] / test_norm_sq),
            "heldout_energy_captured": 1.0 - (ak["test"] / test_norm_sq),
        }
        ablation_summary[k] = res
        print(f"  EXACT {k:8s}: d_hat={res['blind_width_hat_d']:3d}, gap={res['spectral_gap_640']:10.2f}, "
              f"Eq10_ealign(PE)={res['exact_Eq10_ealign_weighted_PE']:.3e}, "
              f"Eq10_ealign(PEg)={res['exact_Eq10_ealign_weighted_PEg']:.3e}, "
              f"unw_Q->PE={res['exact_ealign_unweighted_PE']:.3e}, "
              f"PE->Q={res['exact_rev_PE_to_Q']:.3e}, "
              f"Eq11_etest={res['exact_Eq11_etest']:.3e}", flush=True)

    payload = {
        "source_experiment": str(EXP_ROOT),
        "model_dir": str(MODEL_DIR),
        "checkpoint_sha256": archived_results["model"]["checkpoint_sha256"],
        "parameter_count": archived_results["model"]["parameter_count"],
        "train_queries": N_TRAIN,
        "test_queries": N_TEST,
        "sequence_length": 8,
        "truth_stats": truth_stats,
        "archived_fp64_modes": archived_audit,
        "output_precision_ablation_single_centered": ablation_summary,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['elapsed_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
