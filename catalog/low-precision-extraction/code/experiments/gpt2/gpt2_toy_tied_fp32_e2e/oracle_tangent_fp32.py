"""Stage 0 (Interface A/B Top-Head Decoupling), Stage 0.5 (Relative APE), and U2 Tangent-Limit Oracle
for Track 1A (GPT-2 / OPT) under Online Native IEEE-754 FP32 / Offline Standard IEEE-754 FP64.

Online Model Precision : Strictly native IEEE-754 float32 (BlackBoxGPT2FP32Oracle).
Offline Solver Precision: Standard IEEE-754 float64 (zero >64-bit libraries).
Zero Ground-Truth Leakage: Interacts strictly with `BlackBoxGPT2FP32Oracle`.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from model_gpt2_fp32 import BlackBoxGPT2FP32Oracle


def helmert_basis(d: int) -> np.ndarray:
    """Deterministic orthonormal basis U in R^{d x (d-1)} spanning 1_d^perp (offline FP64)."""
    U = np.zeros((d, d - 1), dtype=np.float64)
    for k in range(d - 1):
        U[: k + 1, k] = 1.0
        U[k + 1, k] = -(k + 1.0)
        U[:, k] /= math.sqrt((k + 1.0) * (k + 2.0))
    return U


def vandermonde_w0(pts: int) -> np.ndarray:
    """Dyadic 1/eta Richardson weights for order-0 extraction at scales 2^0..2^{pts-1}."""
    r = np.array([2.0 ** (-k) for k in range(pts)], dtype=np.float64)
    V = np.vander(r, N=pts, increasing=True)
    e0 = np.zeros(pts, dtype=np.float64)
    e0[0] = 1.0
    return np.linalg.solve(V.T, e0)


def gelu_derivs(s: np.ndarray, activation: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact offline FP64 analytic (f, f', f'', f''') for `gelu_tanh` (gelu_new) and `gelu_exact`."""
    x = np.asarray(s, dtype=np.float64)
    if activation == "gelu_tanh":
        c0 = math.sqrt(2.0 / math.pi)
        b = 0.044715
        u = c0 * (x + b * x * x * x)
        du = c0 * (1.0 + 3.0 * b * x * x)
        d2u = c0 * (6.0 * b * x)
        d3u = c0 * (6.0 * b)

        t = np.tanh(u)
        sech2 = 1.0 - t * t
        dt = sech2 * du
        d2t = sech2 * (d2u - 2.0 * t * du * du)
        d3t = sech2 * (
            d3u - 6.0 * t * du * d2u + 2.0 * (3.0 * t * t - 1.0) * (du ** 3)
        )

        f0 = 0.5 * x * (1.0 + t)
        f1 = 0.5 * (1.0 + t) + 0.5 * x * dt
        f2 = dt + 0.5 * x * d2t
        f3 = 1.5 * d2t + 0.5 * x * d3t
        return f0, f1, f2, f3

    if activation == "gelu_exact":
        from scipy.special import erf as sp_erf

        inv_s2 = 1.0 / math.sqrt(2.0)
        inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
        Phi = 0.5 * (1.0 + sp_erf(x * inv_s2))
        phi = inv_s2pi * np.exp(-0.5 * x * x)
        f0 = x * Phi
        f1 = Phi + x * phi
        f2 = phi * (2.0 - x * x)
        f3 = phi * (x * x * x - 4.0 * x)
        return f0, f1, f2, f3

    raise ValueError(f"Unsupported activation '{activation}'")


def stage0_decouple_fp32(
    oracle: BlackBoxGPT2FP32Oracle,
    U: np.ndarray,
    *,
    seed: int = 101,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 0: Carrier-free interface decoupling in Online Native FP32 via 2-pt antipodal Richardson.

    At tau in {8192, 16384}, 2*f(2*tau) - f(tau) cancels O(1/tau) while keeping O(1/tau^2) < 1e-8,
    and averaging across K carriers / 6 orthonormal frames drives Stage 0 error down to ~1e-7!
    """
    cfg = oracle.config
    d, p = int(cfg.d), int(cfg.p)
    rng = np.random.default_rng(seed)
    q_before = oracle.calls
    taus = (8192.0, 16384.0)

    if cfg.interface == "fln":
        K = max(48, 2 * (d + 8))
        Z = rng.normal(size=(K, p))
        Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
        UZ = Z @ U.T

        b_t = []
        d_t = []
        for tau in taus:
            qp = (tau * UZ).astype(np.float32)
            qm = (-tau * UZ).astype(np.float32)
            yp = oracle.forward_batch(qp[:, None, :])[:, 0, :].astype(np.float64)
            ym = oracle.forward_batch(qm[:, None, :])[:, 0, :].astype(np.float64)
            b_t.append(np.mean(0.5 * (yp + ym), axis=0))
            d_t.append(0.5 * (yp - ym))
        beta_hat = 2.0 * b_t[1] - b_t[0]
        diff_inf = 2.0 * d_t[1] - d_t[0]

        gamma_hat = np.empty(d, dtype=np.float64)
        max_fit_rel = 0.0
        for c in range(d):
            col = UZ[:, c]
            gamma_hat[c] = float(np.dot(col, diff_inf[:, c]) / max(float(np.dot(col, col)), 1e-30))
            rel = float(
                np.linalg.norm(gamma_hat[c] * col - diff_inf[:, c])
                / max(float(np.linalg.norm(diff_inf[:, c])), 1e-30)
            )
            max_fit_rel = max(max_fit_rel, rel)
        if np.min(np.abs(gamma_hat)) < 1e-6:
            raise RuntimeError(f"Stage 0: near-zero Final LN gamma detected ({np.min(np.abs(gamma_hat)):.3e})")
        s0 = {"interface": "fln", "gamma": gamma_hat, "beta": beta_hat}
        diag = {
            "interface": "fln",
            "queries": oracle.calls - q_before,
            "taus": list(taus),
            "K_carriers": K,
            "max_coord_fit_rel": max_fit_rel,
            "min_abs_gamma": float(np.min(np.abs(gamma_hat))),
        }
        return s0, diag

    # Interface B: 6 orthonormal frames x 2-point antipodal Richardson at tau in {8192, 16384}
    n_frames = 6
    W_acc = np.zeros((int(cfg.vocab_size), p), dtype=np.float64)
    b_acc = np.zeros(int(cfg.vocab_size), dtype=np.float64)
    for _ in range(n_frames):
        Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        Z = math.sqrt(d) * Q.T
        UZ = Z @ U.T
        W_t = []
        b_t = []
        for tau in taus:
            qp = (tau * UZ).astype(np.float32)
            qm = (-tau * UZ).astype(np.float32)
            yp = oracle.forward_batch(qp[:, None, :])[:, 0, :].astype(np.float64)
            ym = oracle.forward_batch(qm[:, None, :])[:, 0, :].astype(np.float64)
            b_t.append(np.mean(0.5 * (yp + ym), axis=0))
            diff = 0.5 * (yp - ym)
            W_t.append((diff.T @ Q.T) / math.sqrt(d))
        W_acc += 2.0 * W_t[1] - W_t[0]
        b_acc += 2.0 * b_t[1] - b_t[0]

    W_head = W_acc / n_frames
    b_head = b_acc / n_frames
    U_w, sv_w, Vt_w = np.linalg.svd(W_head, full_matrices=False)
    W_pinv = (Vt_w.T / sv_w[None, :]) @ U_w.T
    # Pure black-box Theorem 2 |lambda| identifiability diagnostics: ||P_{W^perp} b_head||_2 and ratio
    b_proj = U_w @ (U_w.T @ b_head)
    bb_orth_norm = float(np.linalg.norm(b_head - b_proj))
    bb_orth_ratio = float(bb_orth_norm / max(float(np.linalg.norm(b_head)), 1e-30))
    s0 = {"interface": "logits", "W_head": W_head, "b_head": b_head, "W_pinv": W_pinv}
    diag = {
        "interface": "logits",
        "queries": oracle.calls - q_before,
        "taus": list(taus),
        "n_frames": n_frames,
        "W_head_cond": float(sv_w[0] / max(sv_w[-1], 1e-30)),
        "bb_orth_norm": bb_orth_norm,
        "bb_orth_ratio": bb_orth_ratio,
    }
    return s0, diag


class TangentLimitFP32Oracle:
    """Unified U2 tangent-limit oracle (u_c, G0^perp, T_x^perp) on top of Online Native FP32."""

    def __init__(
        self,
        oracle: BlackBoxGPT2FP32Oracle,
        U: np.ndarray,
        s0: Dict[str, object],
        *,
        default_eta0: float = 64.0,
        default_pts: int = 3,
    ):
        self.oracle = oracle
        self.U = U
        self.d = int(oracle.config.d)
        self.p = int(oracle.config.p)
        self.s0 = s0
        self.default_eta0 = float(default_eta0)
        self.default_pts = int(default_pts)

    def uc(self, x_cont: np.ndarray) -> np.ndarray:
        """Query native FP32 oracle and map output to exact centered unit-LN coords u_c in R^p (offline FP64)."""
        y = self.oracle.forward_batch(x_cont).astype(np.float64)
        if self.s0["interface"] == "fln":
            u_full = (y - self.s0["beta"][None, None, :]) / self.s0["gamma"][None, None, :]
            return np.einsum("bnd,dp->bnp", u_full, self.U)
        return np.einsum("pv,bnv->bnp", self.s0["W_pinv"], y - self.s0["b_head"][None, None, :])

    def g0_perp_batch(
        self,
        Z_batch: np.ndarray,
        *,
        eta0: Optional[float] = None,
        pts: Optional[int] = None,
    ) -> np.ndarray:
        """Compute G_0^perp(Z) via dyadic 1/eta Richardson on Online Native FP32.

        Uses exact quantized-input carrier accounting: quantizes q32 = float32(eta * U Z)
        before querying the FP32 oracle and subtracts the exact centered carrier z_eff(q32)
        offline in FP64, removing O(eta * eps_FP32) input-quantization mismatch!
        """
        e0 = self.default_eta0 if eta0 is None else float(eta0)
        n_pts = self.default_pts if pts is None else int(pts)
        Z = np.asarray(Z_batch, dtype=np.float64)
        UZ = np.einsum("bnp,dp->bnd", Z, self.U)
        w = vandermonde_w0(n_pts)
        out = np.zeros_like(Z)
        for i in range(n_pts):
            eta = e0 * (2.0 ** i)
            q32 = np.asarray(eta * UZ, dtype=np.float32)
            q64 = q32.astype(np.float64)
            qc = q64 - q64.mean(axis=-1, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=-1, keepdims=True))
            z_eff = np.einsum("bnd,dp->bnp", qc, self.U) / sig
            uc = self.uc(q32)
            out += w[i] * sig * (uc - z_eff)
        return out

    def tx_perp_batch(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        *,
        eta0: float = 16.0,
        ratio: float = 6.0,
        pts: int = 2,
    ) -> np.ndarray:
        """High-ratio 2-token tangential difference T_x^perp(x, y) for Stage 4 serial ordering in FP32."""
        X_d = xs @ self.U.T
        Y_d = ys @ self.U.T
        B = X_d.shape[0]
        w = vandermonde_w0(pts)
        out = np.zeros((B, self.p), dtype=np.float64)
        # Note: use exact ratio*(eta0^2) scaling with 2-pt dyadic Richardson on (eta0, 2*eta0)
        for i in range(pts):
            eta = eta0 * (2.0 ** i)
            eta1 = ratio * eta
            q1 = np.empty((B, 2, self.d), dtype=np.float32)
            q1[:, 0, :] = (eta * X_d).astype(np.float32)
            q1[:, 1, :] = (eta1 * Y_d).astype(np.float32)
            q2 = np.empty((B, 2, self.d), dtype=np.float32)
            q2[:, 0, :] = (2.0 * eta * X_d).astype(np.float32)
            q2[:, 1, :] = (eta1 * Y_d).astype(np.float32)
            # Exact quantized scales for position 0 and position 1
            q1_64 = q1.astype(np.float64)
            q2_64 = q2.astype(np.float64)
            c0_1 = q1_64[:, 0, :] - q1_64[:, 0, :].mean(axis=-1, keepdims=True)
            c0_2 = q2_64[:, 0, :] - q2_64[:, 0, :].mean(axis=-1, keepdims=True)
            c1 = q1_64[:, 1, :] - q1_64[:, 1, :].mean(axis=-1, keepdims=True)
            sig0_1 = np.sqrt((c0_1 * c0_1).mean(axis=-1, keepdims=True))
            sig0_2 = np.sqrt((c0_2 * c0_2).mean(axis=-1, keepdims=True))
            sig1 = np.sqrt((c1 * c1).mean(axis=-1, keepdims=True))
            inv_diff = (1.0 / sig0_1) - (1.0 / sig0_2)
            u1 = self.uc(q1)[:, 1, :]
            u2 = self.uc(q2)[:, 1, :]
            out += w[i] * (sig1 / inv_diff) * (u1 - u2)
        return out


def stage05_recover_relative_ape_fp32(
    tlo: TangentLimitFP32Oracle,
    *,
    K: int = 12,
    seed: int = 202,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Stage 0.5: Recover all relative APE vectors Delta p_t = p_t - p_0 via K constant sequences in FP32."""
    cfg = tlo.oracle.config
    N_max = int(cfg.max_seq_len)
    if not cfg.use_ape:
        return np.zeros((N_max, tlo.p), dtype=np.float64), {"skipped_no_ape": True, "queries": 0}

    rng = np.random.default_rng(seed)
    p, d = tlo.p, tlo.d
    Z = rng.normal(size=(K, p))
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    UZ = Z @ tlo.U.T
    eta0, pts = 48.0, 3
    w = vandermonde_w0(pts)

    q_before = tlo.oracle.calls
    diff_g0 = np.zeros((K, N_max, p), dtype=np.float64)
    for i in range(pts):
        eta = eta0 * (2.0 ** i)
        q_tok = (eta * UZ).astype(np.float32)
        q = np.broadcast_to(q_tok[:, None, :], (K, N_max, d)).copy()
        q64 = q_tok.astype(np.float64)
        qc = q64 - q64.mean(axis=1, keepdims=True)
        sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
        uc = tlo.uc(q)
        diff_g0 += w[i] * sig[:, None, :] * (uc - uc[:, 0:1, :])

    J_sum = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros((N_max, p), dtype=np.float64)
    for k_idx in range(K):
        zk = Z[k_idx]
        Jk = np.eye(p) - np.outer(zk, zk) / d
        J_sum += Jk
        rhs += diff_g0[k_idx] @ Jk.T
    delta_p = np.linalg.solve(J_sum, rhs.T).T
    delta_p[0] = 0.0

    pred_err = []
    for k_idx in range(K):
        zk = Z[k_idx]
        Jk = np.eye(p) - np.outer(zk, zk) / d
        pred = delta_p @ Jk.T
        pred_err.append(float(np.linalg.norm(pred - diff_g0[k_idx])))
    norm_obs = max(float(np.linalg.norm(diff_g0)), 1e-30)

    diag = {
        "queries": tlo.oracle.calls - q_before,
        "K_carriers": K,
        "N_max": N_max,
        "consistency_rel_residual": float(math.sqrt(sum(e * e for e in pred_err)) / norm_obs),
    }
    return delta_p, diag
