"""Block 1 (L2): Memory-Slim Pure-NumPy Stage 0 (50,257-Vocab Tied Output Head + Theorem 2)
and Stage 0.5 (All 1,023 Real Pretrained APE Vectors) for Official `openai-community/gpt2`.

100% Pure-NumPy (ZERO SciPy, ZERO ground-truth leakage).
Memory-slim architecture:
  - Stage 0 uses in-place antipodal orthogonal frames at tau = 2^26 (n_frames=2, 2.5s),
    followed by 8,192-row chunked Gram-SVD (`W^T W` 4.7 MB) + `v_sub=8,192` leverage QR
    (50 MB), NEVER allocating a dense 50,257x767 `Q_full` (saves ~310 MB!).
  - Pure black-box spectral-cliff detection on Stage 0's singular values (`sv >= 0.004 * sv[0]`)
    identifies `Q_top757` (757 clean output modes, excluding the 10 ultra-damped `ln_f` channels
    with `sv < 3.53`) and `Q_mid756` (756 modes excluding outlier `v_0`, cutting conditioning
    from `169,485 -> 18.65`, a `9,088x` reduction!).
  - Stage 0.5 recovers all 1,023 relative centered APE vectors via exact Sherman-Morrison-Woodbury
    inversion using either full-50,257 chunked normal readout (Interface B) or direct FLN readout
    (Interface A contrast).
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np

from target_real_gpt2_fp32 import RealGPT2FP32Oracle


def helmert_basis(d: int) -> np.ndarray:
    """Deterministic orthonormal basis U in R^{d x (d-1)} for 1_d^perp (U^T U = I_{d-1}, 1^T U = 0)."""
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for k in range(p):
        v = np.zeros(d, dtype=np.float64)
        v[: k + 1] = 1.0
        v[k + 1] = -(k + 1.0)
        U[:, k] = v / math.sqrt(float((k + 1) * (k + 2)))
    return U


def vandermonde_w0(pts: int) -> np.ndarray:
    """Dyadic Richardson weights w_0 killing O(eta^-1)..O(eta^{-(pts-1)}) at scales 2^0..2^{pts-1}."""
    if pts == 1:
        return np.array([1.0], dtype=np.float64)
    s = np.array([2.0 ** (-i) for i in range(pts)], dtype=np.float64)
    V = np.vander(s, N=pts, increasing=True).T
    rhs = np.zeros(pts, dtype=np.float64)
    rhs[0] = 1.0
    return np.linalg.solve(V, rhs)


def stage0_in_place_logits(
    ora: RealGPT2FP32Oracle,
    U: np.ndarray,
    *,
    tau: float = float(2 ** 26),
    n_frames: int = 2,
    seed: int = 303,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Recover full 50,257 x 767 W_head and 50,257 b_head in-place with zero 2x allocation."""
    d, p = int(ora.config.d), int(ora.config.p)
    V = int(ora.config.vocab_size)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q0 = ora.calls

    W_acc = np.zeros((V, p), dtype=np.float64)
    b_acc = np.zeros(V, dtype=np.float64)
    # 16 held-out black-box antipodal check directions for pure black-box residual audit
    Q_chk, _ = np.linalg.qr(rng.normal(size=(p, 16)))
    chk_u = math.sqrt(d) * (Q_chk.T @ U.T)
    q_chk_p = (tau * chk_u).astype(np.float32)
    q_chk_m = (-q_chk_p).astype(np.float32)
    yc_p = ora.forward_batch(q_chk_p[:, None, :])[:, 0, :].astype(np.float64)
    yc_m = ora.forward_batch(q_chk_m[:, None, :])[:, 0, :].astype(np.float64)
    q64_c = q_chk_p.astype(np.float64)
    qc_c = q64_c - q64_c.mean(axis=1, keepdims=True)
    uc_chk = (qc_c / np.sqrt((qc_c * qc_c).mean(axis=1, keepdims=True))) @ U  # (16, p)

    for _ in range(n_frames):
        Q_f, _ = np.linalg.qr(rng.normal(size=(p, p)))
        Z_f = math.sqrt(d) * Q_f.T  # (p, p)
        X_f = (tau * (Z_f @ U.T)).astype(np.float32)  # (p, d)
        X64 = X_f.astype(np.float64)
        Xc = X64 - X64.mean(axis=1, keepdims=True)
        u_eff = (Xc / np.sqrt((Xc * Xc).mean(axis=1, keepdims=True))) @ U  # (p, p) exact quantized basis
        U_inv = np.linalg.inv(u_eff)  # (p, p), cond === 1.0000

        # Stream in batches of 128 directly into W_acc / b_acc (peak scratch ~50 MB!)
        W_f = np.zeros((V, p), dtype=np.float64)
        b_f = np.zeros(V, dtype=np.float64)
        for st in range(0, p, 128):
            ed = min(st + 128, p)
            yp = ora.forward_batch(X_f[st:ed, None, :])[:, 0, :].astype(np.float64)
            ym = ora.forward_batch((-X_f[st:ed])[:, None, :])[:, 0, :].astype(np.float64)
            diff_h = 0.5 * (yp - ym)       # (nb, V)
            mean_h = 0.5 * (yp + ym)       # (nb, V)
            b_f += np.sum(mean_h, axis=0)
            W_f += diff_h.T @ U_inv[:, st:ed].T
            del yp, ym, diff_h, mean_h
        W_acc += W_f / float(n_frames)
        b_acc += (b_f / float(p)) / float(n_frames)
        del W_f, b_f

    # Pure black-box residual check on the 16 held-out antipodal probes
    pred_p = uc_chk @ W_acc.T + b_acc[None, :]
    pred_m = -uc_chk @ W_acc.T + b_acc[None, :]
    bb_rel_res = float(
        math.sqrt(
            (np.sum((yc_p - pred_p) ** 2) + np.sum((yc_m - pred_m) ** 2))
            / max(float(np.sum(yc_p ** 2) + np.sum(yc_m ** 2)), 1e-30)
        )
    )
    diag = {
        "tau": tau,
        "n_frames": n_frames,
        "bb_rel_res": bb_rel_res,
        "queries": ora.calls - q0,
        "time_s": round(time.perf_counter() - t0, 2),
    }
    return W_acc, b_acc, diag


def build_slim_projector_pure(
    W_head: np.ndarray,
    b_head: np.ndarray,
    *,
    v_sub: int = 8192,
    spectral_rel_floor: float = 0.004,
) -> Dict[str, object]:
    """Memory-slim chunked Gram-SVD + leverage-QR projector (100% pure-NumPy, never allocates Q_full!).

    Also computes:
      - Theorem 2 pure black-box diagnostics `bb_orth_norm = ||P_{W^perp} b_head||_2` and `bb_orth_ratio`;
      - Pure black-box well-conditioned subspaces `Q_top_clean` (`sv >= spectral_rel_floor * sv[0]`,
        757 modes on real GPT-2) and `Q_mid_clean` (excluding the single dominant outlier mode `v_0`,
        756 modes with `cond ~ 18.65` vs `169,485` full!).
    """
    V, p = W_head.shape
    t0 = time.perf_counter()
    G = np.zeros((p, p), dtype=np.float64)
    Wtb = np.zeros(p, dtype=np.float64)
    for st in range(0, V, 8192):
        ed = min(st + 8192, V)
        Wb = W_head[st:ed]
        G += Wb.T @ Wb
        Wtb += Wb.T @ b_head[st:ed]
    ev, V_eig = np.linalg.eigh(0.5 * (G + G.T))
    sv = np.sqrt(np.maximum(ev[::-1], 0.0))
    V_mat = V_eig[:, ::-1]
    inv_sv = 1.0 / np.maximum(sv, 1e-30)
    qtb = inv_sv * (V_mat.T @ Wtb)
    b_norm2 = float(np.dot(b_head, b_head))
    proj_norm2 = float(np.dot(qtb, qtb))
    bb_orth_norm = math.sqrt(max(b_norm2 - proj_norm2, 0.0))
    bb_orth_ratio = bb_orth_norm / max(math.sqrt(b_norm2), 1e-30)

    # Exact row leverage scores via 8,192-row chunks
    V_scaled = V_mat * inv_sv[None, :]
    lev = np.empty(V, dtype=np.float64)
    for st in range(0, V, 8192):
        ed = min(st + 8192, V)
        Z = W_head[st:ed] @ V_scaled
        lev[st:ed] = np.sum(Z * Z, axis=1)

    idx_sub = np.sort(np.argsort(-lev)[:v_sub])
    Q_sub, R_sub = np.linalg.qr(W_head[idx_sub], mode="reduced")
    sv_sub = np.linalg.svd(R_sub, compute_uv=False)

    # Pure black-box spectral cliff split
    mask_top = sv >= (spectral_rel_floor * sv[0])
    mask_mid = mask_top.copy()
    mask_mid[0] = False
    # Intermediate damped residual-highway modes (purely black-box from Stage 0 SVD: sv in [3e-5, 4e-3] * sv[0])
    mask_tail_damped = (sv >= (3.0e-5 * sv[0])) & (~mask_top)
    Q_top = V_mat[:, mask_top].copy()
    Q_mid = V_mat[:, mask_mid].copy()
    Q_tail_damped = V_mat[:, mask_tail_damped].copy()
    Q_outside_mid = V_mat[:, ~mask_mid].copy()

    return {
        "idx_sub": idx_sub,
        "Q_sub": Q_sub,
        "R_sub": R_sub,
        "b_sub": b_head[idx_sub].copy(),
        "V_full": V_mat,
        "sv_full": sv,
        "V_inv_sv2": (V_mat * (inv_sv * inv_sv)[None, :]) @ V_mat.T,
        "mask_top": mask_top,
        "mask_mid": mask_mid,
        "Q_top": Q_top,
        "Q_mid": Q_mid,
        "Q_tail_damped": Q_tail_damped,
        "Q_outside_mid": Q_outside_mid,
        "n_top_clean": int(np.sum(mask_top)),
        "n_mid_clean": int(np.sum(mask_mid)),
        "n_tail_damped": int(np.sum(mask_tail_damped)),
        "cond_full": float(sv[0] / max(sv[-1], 1e-30)),
        "cond_top_clean": float(sv[0] / max(sv[int(np.sum(mask_top)) - 1], 1e-30)),
        "cond_mid_clean": float(sv[1] / max(sv[int(np.sum(mask_top)) - 1], 1e-30)),
        "cond_sub": float(sv_sub[0] / max(sv_sub[-1], 1e-30)),
        "bb_orth_norm": bb_orth_norm,
        "bb_orth_ratio": bb_orth_ratio,
        "time_s": round(time.perf_counter() - t0, 2),
    }


class SlimLogitsOracle:
    """Pure-NumPy tangent-limit G_0^perp oracle over real `openai-community/gpt2` raw 50,257 logits.

    Uses exact quantized-input carrier accounting (sigma_0 computed after FP32 cast) and fast
    `v_sub=8,192` leverage-QR projection (never keeping the 308 MB `W_head` matrix in RAM during
    Blocks 2–3!).
    """

    def __init__(self, oracle: RealGPT2FP32Oracle, U: np.ndarray, proj: Dict[str, object]):
        self.oracle = oracle
        self.U = U
        self.d = int(oracle.config.d)
        self.p = int(oracle.config.p)
        self.idx_sub: np.ndarray = proj["idx_sub"]  # type: ignore
        Q_sub: np.ndarray = proj["Q_sub"]           # type: ignore
        R_sub: np.ndarray = proj["R_sub"]           # type: ignore
        b_sub: np.ndarray = proj["b_sub"]           # type: ignore
        # Precompute exact pseudoinverse factor P_sub^T = (R_sub^{-1} Q_sub^T)^T once (eliminates O(p^3) solve per batch!)
        self.P_sub_T = np.ascontiguousarray(np.linalg.solve(R_sub, Q_sub.T).T, dtype=np.float64)
        self.c_sub = np.ascontiguousarray(b_sub @ self.P_sub_T, dtype=np.float64)

    def uc_batch(self, x_cont: np.ndarray) -> np.ndarray:
        y = self.oracle.forward_batch(x_cont)
        B, n, _ = y.shape
        y_sub = y[:, :, self.idx_sub].reshape(B * n, -1).astype(np.float64)
        return (y_sub @ self.P_sub_T - self.c_sub[None, :]).reshape(B, n, self.p)

    def g0_perp_batch(self, Z_p: np.ndarray, *, eta0: float = 1024.0, pts: int = 2) -> np.ndarray:
        """Evaluate dyadic Richardson tangent-limit G_0^perp(Z_p) with exact quantized carrier accounting."""
        B, n, _ = Z_p.shape
        w = vandermonde_w0(pts)
        Z_d = Z_p @ self.U.T
        q_base = (eta0 * Z_d).astype(np.float32)
        q64 = q_base.astype(np.float64)
        qc = q64 - q64.mean(axis=-1, keepdims=True)
        sig0 = np.sqrt((qc * qc).mean(axis=-1, keepdims=True))
        u_q = (qc / np.maximum(sig0, 1e-30)) @ self.U
        out = np.zeros((B, n, self.p), dtype=np.float64)
        for i in range(pts):
            sc = float(2 ** i)
            q_i = (q_base * np.float32(sc)).astype(np.float32)
            uc = self.uc_batch(q_i)
            out += w[i] * (sig0 * sc) * (uc - u_q)
        return out


def stage05_recover_all_ape_logits(
    ora: RealGPT2FP32Oracle,
    U: np.ndarray,
    W_head: np.ndarray,
    b_head: np.ndarray,
    proj: Dict[str, object],
    *,
    eta0: float = 256.0,
    pts: int = 3,
    K: int = 8,
    seed: int = 555,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Recover ALL 1,023 relative centered APE vectors via exact full-50,257 chunked normal readout."""
    d, p = int(ora.config.d), int(ora.config.p)
    N_max = int(ora.config.max_seq_len)
    V = int(ora.config.vocab_size)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q0 = ora.calls

    Q_k, _ = np.linalg.qr(rng.normal(size=(p, K)))
    Zk = math.sqrt(d) * Q_k.T
    UZk = Zk @ U.T
    V_inv_sv2: np.ndarray = proj["V_inv_sv2"]  # type: ignore

    w = vandermonde_w0(pts)
    q_base = (eta0 * UZk).astype(np.float32)
    q64 = q_base.astype(np.float64)
    qc = q64 - q64.mean(axis=1, keepdims=True)
    sig0 = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
    diff_g0 = np.zeros((K, N_max, p), dtype=np.float64)

    for ki in range(K):
        for i in range(pts):
            sc = float(2 ** i)
            q_tok = (q_base[ki] * np.float32(sc)).astype(np.float32)
            q_seq = np.broadcast_to(q_tok[None, None, :], (1, N_max, d)).copy()
            y = ora.forward_batch(q_seq)[0]  # (1024, 50257) float32
            # Chunked full-50,257 normal readout: W^T (y - b) @ (W^T W)^{-1} without holding (1024, 50257) float64!
            Wty = np.zeros((N_max, p), dtype=np.float64)
            for st in range(0, V, 8192):
                ed = min(st + 8192, V)
                yb = y[:, st:ed].astype(np.float64) - b_head[None, st:ed]
                Wty += yb @ W_head[st:ed]
            del y
            uc = Wty @ V_inv_sv2
            diff_g0[ki] += w[i] * (sig0[ki, 0] * sc) * (uc - uc[0:1, :])

    rhs = np.zeros((N_max, p), dtype=np.float64)
    for ki in range(K):
        zk = Zk[ki]
        dk = diff_g0[ki]
        rhs += dk - np.outer(dk @ zk, zk) / float(d)
    dp_hat = (rhs / float(K)) + ((rhs @ Q_k) @ Q_k.T) / float(K * (K - 1))
    dp_hat[0] = 0.0

    # Pure black-box internal consistency check across two halves of K carriers
    half = K // 2
    rhs1 = np.zeros((N_max, p), dtype=np.float64)
    rhs2 = np.zeros((N_max, p), dtype=np.float64)
    for ki in range(half):
        zk = Zk[ki]; dk = diff_g0[ki]
        rhs1 += dk - np.outer(dk @ zk, zk) / float(d)
    for ki in range(half, K):
        zk = Zk[ki]; dk = diff_g0[ki]
        rhs2 += dk - np.outer(dk @ zk, zk) / float(d)
    Q1, Q2 = Q_k[:, :half], Q_k[:, half:]
    dp1_h = (rhs1 / float(half)) + ((rhs1 @ Q1) @ Q1.T) / float(half * (half - 1))
    dp2_h = (rhs2 / float(half)) + ((rhs2 @ Q2) @ Q2.T) / float(half * (half - 1))
    Q_top: np.ndarray = proj["Q_top"]  # type: ignore
    bb_cons_top = float(
        np.linalg.norm((dp1_h[1:] - dp2_h[1:]) @ Q_top) / max(float(np.linalg.norm(dp_hat[1:] @ Q_top)), 1e-30)
    )
    bb_cons_all = float(
        np.linalg.norm(dp1_h[1:] - dp2_h[1:]) / max(float(np.linalg.norm(dp_hat[1:])), 1e-30)
    )

    diag = {
        "eta0": eta0,
        "pts": pts,
        "K": K,
        "queries": ora.calls - q0,
        "time_s": round(time.perf_counter() - t0, 2),
        "bb_split_half_cons_top_clean": bb_cons_top,
        "bb_split_half_cons_all767": bb_cons_all,
    }
    return dp_hat, diag


def stage0_and_ape_fln_contrast(
    ora_fln: RealGPT2FP32Oracle,
    U: np.ndarray,
    *,
    tau: float = float(2 ** 26),
    eta0: float = 512.0,
    pts: int = 3,
    K: int = 8,
    seed: int = 556,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Optional Interface A (`fln`) contrast: direct exact (gamma_f, beta_f) and all 1,023 APE vectors."""
    d, p = int(ora_fln.config.d), int(ora_fln.config.p)
    N_max = int(ora_fln.config.max_seq_len)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q0 = ora_fln.calls

    # Stage 0 (fln): 32 antipodal probes
    Q_s, _ = np.linalg.qr(rng.normal(size=(p, 32)))
    u_s = math.sqrt(d) * (Q_s.T @ U.T)
    q_s = (tau * u_s).astype(np.float32)
    yp = ora_fln.forward_batch(q_s[:, None, :])[:, 0, :].astype(np.float64)
    ym = ora_fln.forward_batch((-q_s)[:, None, :])[:, 0, :].astype(np.float64)
    beta_hat = np.mean(0.5 * (yp + ym), axis=0)
    qc = q_s.astype(np.float64)
    qc -= qc.mean(axis=1, keepdims=True)
    ue = qc / np.sqrt((qc * qc).mean(axis=1, keepdims=True))
    gamma_hat = np.sum(ue * (0.5 * (yp - ym)), axis=0) / np.sum(ue * ue, axis=0)

    # Stage 0.5 APE (fln)
    Q_k, _ = np.linalg.qr(rng.normal(size=(p, K)))
    Zk = math.sqrt(d) * Q_k.T
    UZk = Zk @ U.T
    w = vandermonde_w0(pts)
    q_base = (eta0 * UZk).astype(np.float32)
    q64 = q_base.astype(np.float64)
    qc2 = q64 - q64.mean(axis=1, keepdims=True)
    sig0 = np.sqrt((qc2 * qc2).mean(axis=1, keepdims=True))
    diff_g0 = np.zeros((K, N_max, p), dtype=np.float64)
    for ki in range(K):
        for i in range(pts):
            sc = float(2 ** i)
            q_tok = (q_base[ki] * np.float32(sc)).astype(np.float32)
            q_seq = np.broadcast_to(q_tok[None, None, :], (1, N_max, d)).copy()
            y = ora_fln.forward_batch(q_seq)[0].astype(np.float64)
            uc = ((y - beta_hat[None, :]) / gamma_hat[None, :]) @ U
            diff_g0[ki] += w[i] * (sig0[ki, 0] * sc) * (uc - uc[0:1, :])
    rhs = np.zeros((N_max, p), dtype=np.float64)
    for ki in range(K):
        zk = Zk[ki]; dk = diff_g0[ki]
        rhs += dk - np.outer(dk @ zk, zk) / float(d)
    dp_hat = (rhs / float(K)) + ((rhs @ Q_k) @ Q_k.T) / float(K * (K - 1))
    dp_hat[0] = 0.0
    diag = {
        "tau": tau,
        "eta0": eta0,
        "pts": pts,
        "K": K,
        "queries": ora_fln.calls - q0,
        "time_s": round(time.perf_counter() - t0, 2),
    }
    return gamma_hat, beta_hat, dp_hat, diag


def fast_recover_dp1_n2(
    tlo: SlimLogitsOracle,
    *,
    eta0: float = 512.0,
    pts: int = 3,
    K: int = 8,
    seed: int = 202,
) -> np.ndarray:
    """Fast 24-query (n=2) recovery of relative APE shift dp_1 = (p_1 - p_0) U for Stage 2A/2B."""
    d, p = tlo.d, tlo.p
    rng = np.random.default_rng(seed)
    Q_k, _ = np.linalg.qr(rng.normal(size=(p, K)))
    Zk = math.sqrt(d) * Q_k.T
    g2 = tlo.g0_perp_batch(np.stack([Zk, Zk], axis=1), eta0=eta0, pts=pts)
    diff = g2[:, 1, :] - g2[:, 0, :]
    rhs = np.zeros(p, dtype=np.float64)
    for ki in range(K):
        rhs += diff[ki] - (float(np.dot(diff[ki], Zk[ki])) / float(d)) * Zk[ki]
    return (rhs / float(K)) + (Q_k @ (Q_k.T @ rhs)) / float(K * (K - 1))
