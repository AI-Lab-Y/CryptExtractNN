"""Suite D: Controlled Failure & Ablation Contrasts (`D1-D4`) on Real Pretrained `openai-community/gpt2` Pre-`ln_f`.

100% Pure-NumPy, PURE BLACK-BOX (ZERO ground-truth imports, ZERO `safetensors` access).
All contrast outputs are evaluated strictly post-hoc by `eval_prefln_posthoc.py` AFTER deleting the online oracle.

Contrasts:
  - D1: Naive Full-Vector 3-pt APE (`eta0=512, K=8, 24q`) vs `CM-ZCP` (`eta0=2^26, pts=1, 16q`);
  - D2: Raw Single-Round Stage 2A (`whiten=False, deflate=False`) vs Channel-RMS-Whitened + R2 Deflation
        on the EXACT SAME `J_1` tensor from Seed 501;
  - D3: Pure `B_aa` (`P-48` baseline, `L_ffn_stein=None`) vs Zero-Extra-Query Observed `F_tot` PCA Proxy
        on the EXACT SAME `DG_1` pairs & recovered heads from Seed 501;
  - D4: Standalone Isotropic `J_1` FFN Mining (`n_caps=0`) vs Zero-Query `R_even-ICA` + 26 Tight-Cap `Hv0` + 4-Corner `KL-CHDL`.
"""
from __future__ import annotations

import math
import time
from typing import Dict

import numpy as np

from stage0_ape_cmzcp_fp32 import PreFLNOracle, vandermonde_w
from stage1_attn_prefln_fp32 import run_stage2a_whitened_deflated
from stage2_ordering_prefln_fp32 import solve_12layer_ordering
from stage3_ffn_mining_prefln_fp32 import block4_deep_ffn_mining_prefln


def run_d1_naive_fullvec_ape(
    pf: PreFLNOracle,
    *,
    eta0: float = 512.0,
    pts: int = 3,
    K: int = 8,
    seed: int = 9101,
) -> Dict[str, object]:
    """D1 Baseline: Naive full-vector 3-pt dyadic `n=1024` APE probing (suffers O(eta * eps_32) cancellation)."""
    d = pf.d
    N_max = int(pf.oracle.config.max_seq_len)
    t0 = time.perf_counter()
    q0 = pf.oracle.calls
    rng = np.random.default_rng(seed)
    w0 = vandermonde_w(pts, 0)
    dp_acc = np.zeros((N_max, d), dtype=np.float64)
    for _ in range(K):
        z_p = rng.normal(size=pf.p)
        z_p *= math.sqrt(d) / float(np.linalg.norm(z_p))
        z_d = z_p @ pf.U_T
        q_tok = (eta0 * z_d).astype(np.float32)
        q_seq = np.broadcast_to(q_tok[None, None, :], (1, N_max, d)).copy()
        g_seq = np.zeros((N_max, d), dtype=np.float64)
        for i in range(pts):
            sc = float(2 ** i)
            y_i = pf.oracle.forward_batch((q_seq * np.float32(sc)).astype(np.float32))[0].astype(np.float64)
            g_seq += w0[i] * (y_i - y_i[0:1, :])
        dp_acc += g_seq
    dp_naive = dp_acc / float(K)
    dp_naive[0] = 0.0
    return {
        "dp_naive": dp_naive,
        "eta0": eta0,
        "pts": pts,
        "K": K,
        "queries": pf.oracle.calls - q0,
        "time_s": round(time.perf_counter() - t0, 2),
    }


def run_d2_raw_stage2a_contrast(d2_cache: Dict[str, object], *, sech2_gate: float = 0.18) -> Dict[str, object]:
    """D2 Baseline: Raw Stage 2A (no channel whitening, no R2 deflation) on exact Seed-501 `J_1`."""
    t0 = time.perf_counter()
    res_raw = run_stage2a_whitened_deflated(
        d2_cache["J1_raw"],
        d2_cache["Ml"],
        H_target=144,
        whiten_channels=False,
        deflate_r2=False,
        deflate_r2_centered=False,
        sech2_gate=sech2_gate,
        seed=int(d2_cache["seed"]),
    )
    return {
        "U_hat_raw": res_raw["U_hat"],
        "delta_0": d2_cache["delta_0"],
        "H_raw_kept": int(res_raw["U_hat"].shape[0]),
        "time_s": round(time.perf_counter() - t0, 2),
    }


def run_d3_pure_baa_ordering_contrast(
    attn_out: Dict[str, object],
    ord_data: Dict[str, object],
    U_helm: np.ndarray,
    *,
    max_iters: int = 35,
    seed: int = 501,
) -> Dict[str, object]:
    """D3 Baseline: Migrated `P-48` Pure `B_aa` (ZERO FFN proxy, standard GH [0.10, 15.0], damp=0.02)
    on exact Seed-501 `DG_1` & recovered heads (ablation vs Phase-3 F_tot PCA + Decoupled-Ridge)."""
    out_pure, diag_pure = solve_12layer_ordering(
        attn_out["O_full"],
        attn_out["V_full"],
        attn_out["U_A"],
        attn_out["V_K"],
        attn_out["k_full"],
        U_helm,
        ord_data,
        L_ffn_stein=None,
        use_ftot_pca=False,
        k_pca_nl=0,
        chunk_size=48,
        max_iters=max_iters,
        damp_rel=0.02,
        b_lo=0.10,
        b_hi=15.0,
        f_boost=1.0,
        n_gh_probes=8,
        decoder_mode="p48_l1",
        seed=seed,
        verbose=False,
    )
    return {"out": out_pure, "diag": diag_pure}


def run_d4_isotropic_j1_ffn_contrast(
    pf: PreFLNOracle,
    L_ffn_stein: np.ndarray,
    *,
    seed: int = 9401,
) -> Dict[str, object]:
    """D4 Baseline: Standalone Isotropic `J_1` FFN Mining (`n_caps=0`) with identical KL-CHDL + unblurred scan gate."""
    out_iso, diag_iso = block4_deep_ffn_mining_prefln(
        pf,
        L_ffn_stein,
        n_caps=0,
        include_iso_j1=True,
        seed=seed,
    )
    return {"out": out_iso, "diag": diag_iso}
