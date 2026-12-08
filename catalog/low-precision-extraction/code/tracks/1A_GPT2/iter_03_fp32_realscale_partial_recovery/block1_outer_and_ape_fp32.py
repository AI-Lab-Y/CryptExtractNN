"""Block 1 Solver (Real-Scale Outer Head & Full 1,023-Position APE) + Dyadic G0^perp Oracle.

Online Model Precision : Strictly Native IEEE-754 FP32 (BlackBoxRealScaleGPT2FP32Oracle).
Offline Solver Precision: Standard IEEE-754 FP64 (zero >64-bit libraries).
Zero Ground-Truth Leakage: Interacts strictly with `BlackBoxRealScaleGPT2FP32Oracle`.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np

from model_realscale_fp32 import BlackBoxRealScaleGPT2FP32Oracle


def helmert_basis(d: int) -> np.ndarray:
    """Deterministic orthonormal basis U in R^{d x (d-1)} spanning 1_d^perp."""
    U = np.zeros((d, d - 1), dtype=np.float64)
    for k in range(d - 1):
        U[: k + 1, k] = 1.0
        U[k + 1, k] = -(k + 1.0)
        U[:, k] /= math.sqrt((k + 1.0) * (k + 2.0))
    return U


def vandermonde_w0(pts: int) -> np.ndarray:
    """Dyadic 1/eta Richardson weights for 0th-order limit extraction at scales 2^0..2^{pts-1}."""
    r = np.array([2.0 ** (-k) for k in range(pts)], dtype=np.float64)
    V = np.vander(r, N=pts, increasing=True)
    e0 = np.zeros(pts, dtype=np.float64)
    e0[0] = 1.0
    return np.linalg.solve(V.T, e0)


def gelu_tanh_derivs(s: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact offline FP64 analytic (f, f', f'') for official GPT-2 tanh-GELU (`gelu_new`)."""
    x = np.asarray(s, dtype=np.float64)
    c0 = math.sqrt(2.0 / math.pi)
    b = 0.044715
    u = c0 * (x + b * x * x * x)
    du = c0 * (1.0 + 3.0 * b * x * x)
    d2u = c0 * (6.0 * b * x)
    t = np.tanh(np.clip(u, -25.0, 25.0))
    sech2 = 1.0 - t * t
    dt = sech2 * du
    d2t = sech2 * (d2u - 2.0 * t * du * du)
    f0 = 0.5 * x * (1.0 + t)
    f1 = 0.5 * (1.0 + t) + 0.5 * x * dt
    f2 = dt + 0.5 * x * d2t
    return f0, f1, f2


def stage0_decouple_realscale_fp32(
    oracle: BlackBoxRealScaleGPT2FP32Oracle,
    U: np.ndarray,
    *,
    tau: float = float(2 ** 24),
    n_frames: int = 1,
    seed: int = 101,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 0: Single-scale power-of-2 antipodal decoupling at tau = 2^24 (zero Richardson).

    At tau = 2^24, residual-stream O(1) additions fall below 0.5 ULP of the carrier while tau^2 ~ 2.8e14
    stays well below float32 overflow (3.4e38). Exact P-29 quantized-input carrier accounting yields
    sub-ULP recovery on Interface A (Final LN) and full 50,257-vocab Interface B (W_head, b_head),
    plus pure black-box Theorem 2 identifiability diagnostics (bb_orth_norm, bb_orth_ratio).
    """
    cfg = oracle.config
    d, p = int(cfg.d), int(cfg.p)
    rng = np.random.default_rng(seed)
    q0 = oracle.calls
    t0 = time.perf_counter()

    if cfg.interface == "fln":
        K = 64
        Z = rng.normal(size=(K, p))
        Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
        UZ = Z @ U.T
        qp = (tau * UZ).astype(np.float32)
        qm = (-tau * UZ).astype(np.float32)
        yp = oracle.forward_batch(qp[:, None, :])[:, 0, :].astype(np.float64)
        ym = oracle.forward_batch(qm[:, None, :])[:, 0, :].astype(np.float64)
        beta_hat = np.mean(0.5 * (yp + ym), axis=0)
        diff = 0.5 * (yp - ym)
        q64 = qp.astype(np.float64)
        qc = q64 - q64.mean(axis=1, keepdims=True)
        u_eff = qc / np.sqrt((qc * qc).mean(axis=1, keepdims=True))
        gamma_hat = np.sum(u_eff * diff, axis=0) / np.maximum(np.sum(u_eff * u_eff, axis=0), 1e-30)
        fit_rel = float(np.linalg.norm(u_eff * gamma_hat[None, :] - diff) / max(float(np.linalg.norm(diff)), 1e-30))
        dt = time.perf_counter() - t0
        return {"interface": "fln", "gamma": gamma_hat, "beta": beta_hat}, {
            "interface": "fln",
            "queries": oracle.calls - q0,
            "time_s": round(dt, 3),
            "tau": tau,
            "K_carriers": K,
            "fit_rel": fit_rel,
            "min_abs_gamma": float(np.min(np.abs(gamma_hat))),
        }

    # Interface B: Full |V| x p W_head and b_head via n_frames orthonormal frames + thin QR
    V = int(cfg.vocab_size)
    W_acc = np.zeros((V, p), dtype=np.float64)
    b_acc = np.zeros(V, dtype=np.float64)
    chunk = 64
    for _ in range(n_frames):
        Q_orth, _ = np.linalg.qr(rng.normal(size=(p, p)))
        Z = math.sqrt(d) * Q_orth.T
        UZ = Z @ U.T
        diff_all = np.empty((p, V), dtype=np.float64)
        b_sum = np.zeros(V, dtype=np.float64)
        U_eff_p = np.empty((p, p), dtype=np.float64)
        for st in range(0, p, chunk):
            ed = min(st + chunk, p)
            qp = (tau * UZ[st:ed]).astype(np.float32)
            qm = (-tau * UZ[st:ed]).astype(np.float32)
            yp = oracle.forward_batch(qp[:, None, :])[:, 0, :].astype(np.float64)
            ym = oracle.forward_batch(qm[:, None, :])[:, 0, :].astype(np.float64)
            b_sum += np.sum(0.5 * (yp + ym), axis=0)
            diff_all[st:ed] = 0.5 * (yp - ym)
            q64 = qp.astype(np.float64)
            qc = q64 - q64.mean(axis=1, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
            U_eff_p[st:ed] = (qc / sig) @ U
        b_acc += b_sum / float(p)
        W_acc += np.linalg.solve(U_eff_p, diff_all).T

    W_head = W_acc / float(n_frames)
    b_head = b_acc / float(n_frames)
    t_qr0 = time.perf_counter()
    Q_w, R_w = np.linalg.qr(W_head, mode="reduced")
    b_proj = Q_w @ (Q_w.T @ b_head)
    bb_orth_norm = float(np.linalg.norm(b_head - b_proj))
    bb_orth_ratio = bb_orth_norm / max(float(np.linalg.norm(b_head)), 1e-30)
    dt_qr = time.perf_counter() - t_qr0
    dt = time.perf_counter() - t0
    return {
        "interface": "logits",
        "W_head": W_head,
        "b_head": b_head,
        "Q_w": Q_w,
        "R_w": R_w,
    }, {
        "interface": "logits",
        "queries": oracle.calls - q0,
        "time_s": round(dt, 3),
        "qr_time_s": round(dt_qr, 3),
        "tau": tau,
        "n_frames": n_frames,
        "vocab_size": V,
        "p": p,
        "bb_orth_norm": bb_orth_norm,
        "bb_orth_ratio": bb_orth_ratio,
    }


class RealScaleTangentOracle:
    """Unified U2 tangent-limit oracle (u_c, G0^perp) combining P-29 carrier accounting & P-38 dyadic scaling."""

    def __init__(
        self,
        oracle: BlackBoxRealScaleGPT2FP32Oracle,
        U: np.ndarray,
        s0: Dict[str, object],
        *,
        default_eta0: float = 64.0,
        default_pts: int = 2,
    ):
        self.oracle = oracle
        self.U = U
        self.d = int(oracle.config.d)
        self.p = int(oracle.config.p)
        self.s0 = s0
        self.default_eta0 = float(default_eta0)
        self.default_pts = int(default_pts)

    def uc(self, x_cont: np.ndarray) -> np.ndarray:
        """Query native FP32 oracle and map output to exact centered unit-LN coords u_c in R^p."""
        y = self.oracle.forward_batch(x_cont).astype(np.float64)
        if self.s0["interface"] == "fln":
            u_full = (y - self.s0["beta"][None, None, :]) / self.s0["gamma"][None, None, :]
            return np.einsum("bnd,dp->bnp", u_full, self.U)
        B, n, V = y.shape
        y_c = (y - self.s0["b_head"][None, None, :]).reshape(B * n, V)
        qt_y = self.s0["Q_w"].T @ y_c.T
        uc_t = np.linalg.solve(self.s0["R_w"], qt_y)
        return uc_t.T.reshape(B, n, self.p)

    def g0_perp_batch(
        self,
        Z_batch: np.ndarray,
        *,
        eta0: Optional[float] = None,
        pts: Optional[int] = None,
    ) -> np.ndarray:
        """Compute G_0^perp(Z) via exact power-of-2 dyadic Richardson (zero cross-scale mantissa drift)."""
        e0 = self.default_eta0 if eta0 is None else float(eta0)
        n_pts = self.default_pts if pts is None else int(pts)
        Z = np.asarray(Z_batch, dtype=np.float64)
        UZ = np.einsum("bnp,dp->bnd", Z, self.U)
        w = vandermonde_w0(n_pts)

        q_base = (e0 * UZ).astype(np.float32)
        q64 = q_base.astype(np.float64)
        qc = q64 - q64.mean(axis=-1, keepdims=True)
        sig0 = np.sqrt((qc * qc).mean(axis=-1, keepdims=True))
        z_eff = np.einsum("bnd,dp->bnp", qc, self.U) / sig0

        out = np.zeros_like(Z)
        for i in range(n_pts):
            scale32 = np.float32(2.0 ** i)
            q32 = (q_base * scale32).astype(np.float32)
            uc = self.uc(q32)
            out += w[i] * (sig0 * (2.0 ** i)) * (uc - z_eff)
        return out


def stage05_recover_all_ape_fp32(
    tlo: RealScaleTangentOracle,
    *,
    K: int = 8,
    eta0: float = 64.0,
    pts: int = 2,
    n_positions: Optional[int] = None,
    seed: int = 202,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Stage 0.5: Recover ALL (N_max - 1) relative centered APE vectors via K orthonormal carriers.

    Uses exact closed-form Sherman-Morrison-Woodbury inverse:
        (K I_p - Q_k Q_k^T)^{-1} = (1/K) I_p + (1 / (K*(K-1))) Q_k Q_k^T
    requiring O(N_max * p * K) work (zero p x p matrix inversion) and cond(J_sum) = K / (K - 1) = 1.143.
    """
    cfg = tlo.oracle.config
    N_len = int(cfg.max_seq_len) if n_positions is None else int(n_positions)
    d, p = tlo.d, tlo.p
    if not cfg.use_ape:
        return np.zeros((N_len, p), dtype=np.float64), {"skipped_no_ape": True, "queries": 0}

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    q0 = tlo.oracle.calls

    Q_k, _ = np.linalg.qr(rng.normal(size=(p, K)))
    Z = math.sqrt(d) * Q_k.T
    UZ = Z @ tlo.U.T
    w = vandermonde_w0(pts)

    q_base = (eta0 * UZ).astype(np.float32)
    q64 = q_base.astype(np.float64)
    qc = q64 - q64.mean(axis=1, keepdims=True)
    sig0 = np.sqrt((qc * qc).mean(axis=1, keepdims=True))

    diff_g0 = np.zeros((K, N_len, p), dtype=np.float64)
    if N_len <= 8:
        # Batch all K carriers together for tiny sequence lengths (e.g. fast dp_1 recovery)
        for i in range(pts):
            q_tok = (q_base * np.float32(2.0 ** i)).astype(np.float32)
            q_seq = np.broadcast_to(q_tok[:, None, :], (K, N_len, d)).copy()
            uc = tlo.uc(q_seq)
            diff_g0 += w[i] * (sig0[:, None, :] * (2.0 ** i)) * (uc - uc[:, 0:1, :])
    else:
        # Stream 1 carrier at a time at full N_max = 1024 to keep peak RSS bounded even on |V|=50,257
        for k_i in range(K):
            for i in range(pts):
                q_tok = (q_base[k_i] * np.float32(2.0 ** i)).astype(np.float32)
                q_seq = np.broadcast_to(q_tok[None, None, :], (1, N_len, d)).copy()
                uc = tlo.uc(q_seq)[0]
                diff_g0[k_i] += w[i] * (sig0[k_i, 0] * (2.0 ** i)) * (uc - uc[0:1, :])

    rhs = np.zeros((N_len, p), dtype=np.float64)
    for k_i in range(K):
        zk = Z[k_i]
        dk = diff_g0[k_i]
        rhs += dk - np.outer(dk @ zk, zk) / float(d)
    delta_p = (rhs / float(K)) + ((rhs @ Q_k) @ Q_k.T) / float(K * (K - 1))
    delta_p[0] = 0.0

    res2 = 0.0
    for k_i in range(K):
        zk = Z[k_i]
        pred = delta_p - np.outer(delta_p @ zk, zk) / float(d)
        res2 += float(np.sum((pred - diff_g0[k_i]) ** 2))
    cons_rel = math.sqrt(res2) / max(float(np.linalg.norm(diff_g0)), 1e-30)

    dt = time.perf_counter() - t0
    return delta_p, {
        "queries": tlo.oracle.calls - q0,
        "K_carriers": K,
        "eta0": eta0,
        "pts": pts,
        "N_positions": N_len,
        "time_s": round(dt, 3),
        "consistency_rel": cons_rel,
    }
