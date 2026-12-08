"""Stage 0 (Interface A/B Decoupling), Stage 0.5 (Relative APE), & Tangent-Limit Oracle (FP64).

Zero ground-truth leakage: interacts solely with `BlackBoxGPT2FP64Oracle`.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.special import erf

from model_gpt2_fp64 import BlackBoxGPT2FP64Oracle


def helmert_basis(d: int) -> np.ndarray:
    """Orthonormal basis U in R^{d x (d-1)} of 1_d^perp."""
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        U[: j + 1, j] = 1.0 / math.sqrt((j + 1) * (j + 2))
        U[j + 1, j] = -(j + 1) / math.sqrt((j + 1) * (j + 2))
    return U


def vandermonde_w0(pts: int, ratio: float = 2.0) -> np.ndarray:
    """Richardson weights eliminating 1/eta^1 .. 1/eta^{pts-1} at scales eta0 * ratio^k."""
    t = np.array([ratio ** (-k) for k in range(pts)], dtype=np.float64)
    V = np.vander(t, N=pts, increasing=True).T
    rhs = np.zeros(pts, dtype=np.float64)
    rhs[0] = 1.0
    return np.linalg.solve(V, rhs)


def gelu_derivs(s: np.ndarray, activation: str = "gelu_tanh") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic value and 1st/2nd/3rd derivatives for official `gelu_tanh` or `gelu_exact`."""
    s = np.asarray(s, dtype=np.float64)
    if activation == "gelu_tanh":
        kap = math.sqrt(2.0 / math.pi)
        c = 0.044715
        g = kap * (s + c * s * s * s)
        gp = kap * (1.0 + 3.0 * c * s * s)
        gpp = 6.0 * kap * c * s
        gppp = 6.0 * kap * c
        T = np.tanh(g)
        S = 1.0 - T * T
        Tp = S * gp
        Tpp = S * (gpp - 2.0 * T * gp * gp)
        Tppp = S * (gppp - 6.0 * T * gp * gpp + (6.0 * T * T - 2.0) * (gp ** 3))
        f0 = 0.5 * s * (1.0 + T)
        f1 = 0.5 * (1.0 + T) + 0.5 * s * Tp
        f2 = Tp + 0.5 * s * Tpp
        f3 = 1.5 * Tpp + 0.5 * s * Tppp
        return f0, f1, f2, f3
    elif activation == "gelu_exact":
        inv_s2 = 1.0 / math.sqrt(2.0)
        inv_s2pi = 1.0 / math.sqrt(2.0 * math.pi)
        phi = np.exp(-0.5 * s * s) * inv_s2pi
        Phi = 0.5 * (1.0 + erf(s * inv_s2))
        f0 = s * Phi
        f1 = Phi + s * phi
        f2 = (2.0 - s * s) * phi
        f3 = s * (s * s - 4.0) * phi  # wait: d/ds[(2-s^2)e^{-s^2/2}] = (-2s - s(2-s^2))e = (s^3 - 4s)e!
        return f0, f1, f2, f3
    raise ValueError(f"Unknown activation: {activation}")


def stage0_decouple_fp64(
    oracle: BlackBoxGPT2FP64Oracle,
    U: np.ndarray,
    *,
    seed: int = 101,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 0: Carrier-free interface decoupling for Interface A (Final LN) or Interface B (Tied LM Head)."""
    cfg = oracle.config
    d, p = int(cfg.d), int(cfg.p)
    rng = np.random.default_rng(seed)
    q_before = oracle.calls

    if cfg.interface == "fln":
        K = max(28, 2 * (d + 4))
        Z = rng.normal(size=(K, p))
        Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
        UZ = Z @ U.T
        eta0, pts = 512.0, 5
        w = vandermonde_w0(pts)
        Y_inf = np.zeros((K, d), dtype=np.float64)
        for i in range(pts):
            eta = eta0 * (2.0 ** i)
            Y_inf += w[i] * oracle.forward_batch((eta * UZ)[:, None, :])[:, 0, :]
        gamma_hat = np.empty(d, dtype=np.float64)
        beta_hat = np.empty(d, dtype=np.float64)
        max_fit_rel = 0.0
        for c in range(d):
            A = np.column_stack([UZ[:, c], np.ones(K)])
            sol = np.linalg.lstsq(A, Y_inf[:, c], rcond=None)[0]
            gamma_hat[c], beta_hat[c] = float(sol[0]), float(sol[1])
            rel = float(np.linalg.norm(A @ sol - Y_inf[:, c]) / max(float(np.linalg.norm(Y_inf[:, c])), 1e-30))
            max_fit_rel = max(max_fit_rel, rel)
        if np.min(np.abs(gamma_hat)) < 1e-8:
            raise RuntimeError(f"Stage 0: near-zero Final LN gamma detected ({np.min(np.abs(gamma_hat)):.3e})")
        s0 = {"interface": "fln", "gamma": gamma_hat, "beta": beta_hat}
        diag = {
            "interface": "fln",
            "queries": oracle.calls - q_before,
            "max_coord_fit_rel": max_fit_rel,
            "min_abs_gamma": float(np.min(np.abs(gamma_hat))),
        }
        return s0, diag

    # Interface B: 4 orthonormal frames x 2-point antipodal Richardson at tau in {1e7, 2e7}
    # Since Final LN outputs are O(1) (carrier-free!), 2*f(2e7) - f(1e7) cancels O(1/tau) to ~1e-14!
    n_frames = 4
    taus = (1.0e7, 2.0e7)
    W_acc = np.zeros((int(cfg.vocab_size), p), dtype=np.float64)
    b_acc = np.zeros(int(cfg.vocab_size), dtype=np.float64)
    for _ in range(n_frames):
        Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
        Z = math.sqrt(d) * Q.T
        UZ = Z @ U.T
        W_t = []
        b_t = []
        for tau in taus:
            yp = oracle.forward_batch((tau * UZ)[:, None, :])[:, 0, :]
            ym = oracle.forward_batch((-tau * UZ)[:, None, :])[:, 0, :]
            b_t.append(np.mean(0.5 * (yp + ym), axis=0))
            diff = 0.5 * (yp - ym)
            W_t.append((diff.T @ Q.T) / math.sqrt(d))
        W_acc += 2.0 * W_t[1] - W_t[0]
        b_acc += 2.0 * b_t[1] - b_t[0]

    W_head = W_acc / n_frames
    b_head = b_acc / n_frames
    U_w, sv_w, Vt_w = np.linalg.svd(W_head, full_matrices=False)
    W_pinv = (Vt_w.T / sv_w[None, :]) @ U_w.T
    # Pure black-box Theorem 2 identifiability diagnostic: ||P_{W^perp} b_head|| / ||b_head||
    b_proj = U_w @ (U_w.T @ b_head)
    bb_orth_ratio = float(np.linalg.norm(b_head - b_proj) / max(float(np.linalg.norm(b_head)), 1e-30))
    s0 = {"interface": "logits", "W_head": W_head, "b_head": b_head, "W_pinv": W_pinv}
    diag = {
        "interface": "logits",
        "queries": oracle.calls - q_before,
        "W_head_cond": float(sv_w[0] / max(sv_w[-1], 1e-30)),
        "bb_orth_ratio": bb_orth_ratio,
    }
    return s0, diag


class TangentLimitFP64Oracle:
    """Unified U2 tangent-limit oracle (u_c, G0^perp, T_x^perp) for Interface A & B in Online FP64."""

    def __init__(
        self,
        oracle: BlackBoxGPT2FP64Oracle,
        U: np.ndarray,
        s0: Dict[str, object],
        *,
        eta0_g0: float = 256.0,
        pts_g0: int = 5,
        eta0_tx: float = 128.0,
        pts_tx: int = 5,
        alpha_tx: float = 8.0,
    ):
        self.oracle = oracle
        self.U = np.asarray(U, dtype=np.float64)
        self.s0 = s0
        self.d = int(oracle.config.d)
        self.p = int(oracle.config.p)
        self.eta0_g0 = float(eta0_g0)
        self.pts_g0 = int(pts_g0)
        self.eta0_tx = float(eta0_tx)
        self.pts_tx = int(pts_tx)
        self.alpha_tx = float(alpha_tx)

    def uc(self, q_in: np.ndarray) -> np.ndarray:
        raw = self.oracle.forward_batch(q_in)
        if self.s0["interface"] == "fln":
            return ((raw - self.s0["beta"][None, None, :]) / self.s0["gamma"][None, None, :]) @ self.U
        return np.einsum("pv,bnv->bnp", self.s0["W_pinv"], raw - self.s0["b_head"][None, None, :])

    def g0_perp_batch(self, z_bnp: np.ndarray, *, eta0: float = None, pts: int = None) -> np.ndarray:
        z = np.asarray(z_bnp, dtype=np.float64)
        full = z @ self.U.T
        e0 = self.eta0_g0 if eta0 is None else float(eta0)
        k_pts = self.pts_g0 if pts is None else int(pts)
        w = vandermonde_w0(k_pts)
        out = np.zeros_like(z, dtype=np.float64)
        for i in range(k_pts):
            eta = e0 * (2.0 ** i)
            q = eta * full
            qc = q - q.mean(axis=2, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=2, keepdims=True))
            zq = (qc / sig) @ self.U
            out += w[i] * sig * (self.uc(q) - zq)
        return out

    def tx_perp_batch(self, x_bp: np.ndarray, y_bp: np.ndarray) -> np.ndarray:
        full = np.stack([x_bp @ self.U.T, y_bp @ self.U.T], axis=1)
        w = vandermonde_w0(self.pts_tx)
        alp = self.alpha_tx
        coeff = alp / (alp - 1.0)
        out = np.zeros((x_bp.shape[0], self.p), dtype=np.float64)
        for i in range(self.pts_tx):
            eta = self.eta0_tx * (2.0 ** i)
            q1 = eta * full
            q2 = q1.copy()
            q2[:, 0, :] = alp * eta * full[:, 0, :]
            u1 = self.uc(q1)[:, 1, :]
            u2 = self.uc(q2)[:, 1, :]
            out += w[i] * (coeff * eta * eta) * (u1 - u2)
        return out


def stage05_recover_relative_ape_fp64(
    tlo: TangentLimitFP64Oracle,
    *,
    K: int = 8,
    seed: int = 202,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Stage 0.5: Recover all relative APE vectors Delta p_t = p_t - p_0 via K constant sequences."""
    cfg = tlo.oracle.config
    N_max = int(cfg.max_seq_len)
    if not cfg.use_ape:
        return np.zeros((N_max, tlo.p), dtype=np.float64), {"skipped_no_ape": True, "queries": 0}

    rng = np.random.default_rng(seed)
    p, d = tlo.p, tlo.d
    Z = rng.normal(size=(K, p))
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    UZ = Z @ tlo.U.T
    eta0, pts = 256.0, 5
    w = vandermonde_w0(pts)

    q_before = tlo.oracle.calls
    diff_g0 = np.zeros((K, N_max, p), dtype=np.float64)
    for i in range(pts):
        eta = eta0 * (2.0 ** i)
        q = np.broadcast_to((eta * UZ)[:, None, :], (K, N_max, d)).copy()
        qc = q[:, 0, :] - q[:, 0, :].mean(axis=1, keepdims=True)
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

    # Black-box consistency residual
    pred_err = []
    for k_idx in range(K):
        zk = Z[k_idx]
        Jk = np.eye(p) - np.outer(zk, zk) / d
        pred = delta_p @ Jk.T
        pred_err.append(float(np.linalg.norm(pred - diff_g0[k_idx]) / max(float(np.linalg.norm(diff_g0[k_idx])), 1e-30)))
    return delta_p, {
        "queries": tlo.oracle.calls - q_before,
        "N_max": N_max,
        "K_dirs": K,
        "max_fit_rel_residual": max(pred_err),
    }
