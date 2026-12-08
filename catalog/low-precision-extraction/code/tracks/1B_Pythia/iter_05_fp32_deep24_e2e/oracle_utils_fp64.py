"""Offline IEEE-754 FP64 Helpers, Self-Calibrating Deep Chebyshev G0/DG1 Oracles,
Stage 0 Final-LN Recovery, Target Generator, Canonical Gauge Floor, & Held-Out Verifier.

Offline solver runs strictly in IEEE-754 float64 / complex128 (pure NumPy, zero SciPy,
zero >64-bit libraries). Online queries go exclusively through `NativeFP32PythiaOracle`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from target_fp32_model import NativeFP32PythiaOracle, PythiaDeepConfig


# ---------------- Pure-FP64 Vectorized Elementary Math (Zero SciPy, < 5e-16) ---------------- #

def _build_cheb_erf_tables() -> Tuple[Tuple[float, float, np.ndarray], ...]:
    """Build piecewise Chebyshev polynomial coefficients for erf(x) on [0, 6] once at import.

    Evaluates exact Python math.erf on 28 Chebyshev nodes per subinterval (~0.2 ms total),
    guaranteeing < 5e-16 accuracy across all x in R without hardcoded magic constants.
    """
    intervals = ((0.0, 1.0, 18), (1.0, 2.2, 20), (2.2, 4.0, 22), (4.0, 6.0, 18))
    tables = []
    for a, b, deg in intervals:
        n = deg + 1
        k = np.arange(n, dtype=np.float64)
        theta = (2.0 * k + 1.0) * math.pi / (2.0 * n)
        t = np.cos(theta)
        x = 0.5 * (a + b) + 0.5 * (b - a) * t
        fx = np.array([math.erf(float(v)) for v in x], dtype=np.float64)
        # Discrete cosine transform for Chebyshev coefficients c_0 .. c_deg
        j = np.arange(n, dtype=np.float64)[:, None]
        C = np.cos(j * theta[None, :])
        coeffs = (2.0 / n) * (C @ fx)
        coeffs[0] *= 0.5
        tables.append((a, b, coeffs))
    return tuple(tables)


_ERF_CHEB_TABLES = _build_cheb_erf_tables()


def _eval_cheb_clenshaw(u: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Vectorized Clenshaw recurrence for sum_{k=0}^deg c_k T_k(u) on u in [-1, 1]."""
    two_u = 2.0 * u
    b_k1 = np.zeros_like(u, dtype=np.float64)
    b_k2 = np.zeros_like(u, dtype=np.float64)
    for k in range(len(coeffs) - 1, 0, -1):
        b_k = two_u * b_k1 - b_k2 + coeffs[k]
        b_k2 = b_k1
        b_k1 = b_k
    return u * b_k1 - b_k2 + coeffs[0]


def erf_fp64(x: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy IEEE-754 float64 erf(x) accurate to < 1e-14 (zero SciPy)."""
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    out = np.ones_like(arr, dtype=np.float64)
    for a, b, coeffs in _ERF_CHEB_TABLES:
        mask = (ax >= a) & (ax < b)
        if np.any(mask):
            u = (2.0 * ax[mask] - (a + b)) / (b - a)
            out[mask] = _eval_cheb_clenshaw(u, coeffs)
    return np.where(arr >= 0.0, out, -out)


def gelu_fp64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + erf_fp64(x / math.sqrt(2.0)))


def gelu_prime_fp64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + erf_fp64(x / math.sqrt(2.0))) + x * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def gelu_and_prime_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (GELU(x), GELU'(x)) in a single erf_fp64 evaluation (2x faster backprop)."""
    x = np.asarray(x, dtype=np.float64)
    cdf = 0.5 * (1.0 + erf_fp64(x * 0.7071067811865475))
    pdf = np.exp(-0.5 * x * x) * 0.3989422804014327
    return x * cdf, cdf + x * pdf


def gelu_d2_fp64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (2.0 - x * x) * np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def helmert_basis_fp64(d: int) -> np.ndarray:
    basis = np.zeros((d, d - 1), dtype=np.float64)
    for j in range(d - 1):
        k = j + 1
        scale = 1.0 / math.sqrt(k * (k + 1))
        basis[:k, j] = scale
        basis[k, j] = -k * scale
    return basis


def rope_mat_fp64(r: int, angles: Sequence[float], lag: int) -> np.ndarray:
    """R_{-lag} such that q^T R_{-lag} k = (R(n) q)^T (R(m) k) for lag = n - m."""
    R = np.eye(r, dtype=np.float64)
    for i, th in enumerate(angles):
        phi = -lag * float(th)
        c, s = math.cos(phi), math.sin(phi)
        R[2 * i, 2 * i] = c
        R[2 * i, 2 * i + 1] = -s
        R[2 * i + 1, 2 * i] = s
        R[2 * i + 1, 2 * i + 1] = c
    return R


def chebyshev_inv_nodes(eta_min: float, eta_max: float, q_scale: int) -> np.ndarray:
    z_min, z_max = 1.0 / float(eta_max), 1.0 / float(eta_min)
    k = np.arange(q_scale, dtype=np.float64)
    u = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * q_scale))
    z = 0.5 * (z_min + z_max) + 0.5 * (z_max - z_min) * u
    return 1.0 / z


def extrapolator_weights(etas: np.ndarray, order: int = 0) -> np.ndarray:
    z = 1.0 / np.asarray(etas, dtype=np.float64)
    q = len(z)
    V = np.vander(z, N=q, increasing=True)
    rhs = np.zeros(q, dtype=np.float64)
    rhs[order] = 1.0
    return np.linalg.solve(V.T, rhs)


# ---------------- Stage 0: Carrier-Free Unknown Signed Final LN ---------------- #

def recover_final_ln_deep_fp32(
    oracle: NativeFP32PythiaOracle,
    basis: np.ndarray,
    *,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """Stage 0: Black-box self-calibrated recovery of unknown signed (gamma_f, beta_f)."""
    d, p = basis.shape
    rng = np.random.default_rng(seed)
    K = max(48, 2 * (d + 8))
    Z = rng.normal(size=(K, p)).astype(np.float64)
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    UZ = Z @ basis.T

    # Self-calibrate scale: probe at eta=128 vs 256 on first 8 points to gauge 1/eta residual
    q1 = (128.0 * UZ[:8])[:, None, :].astype(np.float32)
    q2 = (256.0 * UZ[:8])[:, None, :].astype(np.float32)
    y1 = oracle.forward_batch(q1)[:, 0, :].astype(np.float64)
    y2 = oracle.forward_batch(q2)[:, 0, :].astype(np.float64)
    # ||y1 - y2||_rms ~= 0.5 / 128 * g_rms * rms(gamma) => g_rms ~= 256 * rms(y1 - y2)
    diff_rms = float(np.sqrt(np.mean((y1 - y2) ** 2)))
    g_est = max(0.5, 256.0 * diff_rms)
    eta_min = float(np.clip(24.0 * g_est, 48.0, 480.0))
    eta_max = 5.0 * eta_min
    etas = chebyshev_inv_nodes(eta_min, eta_max, 3)
    w = extrapolator_weights(etas, order=0)

    Y_inf = np.zeros((K, d), dtype=np.float64)
    for i, eta in enumerate(etas):
        q32 = (eta * UZ)[:, None, :].astype(np.float32)
        Y_inf += w[i] * oracle.forward_batch(q32)[:, 0, :].astype(np.float64)

    gamma_hat = np.empty(d, dtype=np.float64)
    beta_hat = np.empty(d, dtype=np.float64)
    max_fit_rel = 0.0
    for c in range(d):
        A = np.column_stack([UZ[:, c], np.ones(K, dtype=np.float64)])
        sol = np.linalg.lstsq(A, Y_inf[:, c], rcond=None)[0]
        gamma_hat[c] = float(sol[0])
        beta_hat[c] = float(sol[1])
        rel = float(np.linalg.norm(A @ sol - Y_inf[:, c]) / max(float(np.linalg.norm(Y_inf[:, c])), 1e-30))
        max_fit_rel = max(max_fit_rel, rel)

    if float(np.min(np.abs(gamma_hat))) < 1e-5:
        raise RuntimeError(f"Degenerate Final LN gamma: min|gamma|={np.min(np.abs(gamma_hat)):.3e}")

    return {"gamma": gamma_hat, "beta": beta_hat}, {
        "probes": K,
        "g_rms_est": g_est,
        "etas": [float(e) for e in etas],
        "max_coord_fit_rel": max_fit_rel,
        "min_abs_gamma": float(np.min(np.abs(gamma_hat))),
    }


# ---------------- Self-Calibrating Deep FP32 G0 / DG1 Wrapper ---------------- #

class DeepRadialFP32Oracle:
    """Black-box self-calibrating depth-adaptive Chebyshev G0 / G0^perp & 2s-kG0 DG1 wrapper.

    Implements P-29 exact quantized carrier accounting on both Standard and Final-LN interfaces.
    Zero ground-truth leakage: self-calibrates (eta_min, eta_max) from 8 black-box probes.
    """

    def __init__(
        self,
        oracle: NativeFP32PythiaOracle,
        basis: np.ndarray,
        final_norm: Optional[Dict[str, np.ndarray]] = None,
        *,
        calib_seed: int = 12345,
        override_etas_g0: Optional[np.ndarray] = None,
        override_etas_dg1: Optional[np.ndarray] = None,
    ) -> None:
        self.oracle = oracle
        self.config = oracle.config
        self.basis = np.asarray(basis, dtype=np.float64)
        self.use_fln = bool(oracle.config.use_final_ln)
        if self.use_fln:
            if final_norm is None:
                raise ValueError("final_norm required when use_final_ln=True")
            self.gamma = np.asarray(final_norm["gamma"], dtype=np.float64).copy()
            self.gamma_inv = 1.0 / self.gamma
            self.beta = np.asarray(final_norm["beta"], dtype=np.float64).copy()
            self.out_dim = oracle.config.p
        else:
            self.gamma = None
            self.gamma_inv = None
            self.beta = None
            self.out_dim = oracle.config.d

        # Black-box self-calibration of G0 amplitude using 8 random sphere probes
        rng = np.random.default_rng(calib_seed)
        z_cal = rng.normal(size=(8, self.config.p)).astype(np.float64)
        z_cal *= math.sqrt(self.config.d) / np.linalg.norm(z_cal, axis=1, keepdims=True)
        full_cal = (z_cal @ self.basis.T)[:, None, :]
        q64_32 = (64.0 * full_cal).astype(np.float32)
        if not self.use_fln:
            y_cal = self.oracle.forward_batch(q64_32).astype(np.float64) - q64_32.astype(np.float64)
            self.g0_rms_est = float(np.sqrt(np.mean(y_cal ** 2)))
        else:
            q64 = q64_32.astype(np.float64)
            qc = q64 - q64.mean(axis=2, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=2, keepdims=True))
            zq = (qc / sig) @ self.basis
            raw = self.oracle.forward_batch(q64_32).astype(np.float64)
            uc = ((raw - self.beta[None, None, :]) * self.gamma_inv[None, None, :]) @ self.basis
            self.g0_rms_est = float(np.sqrt(np.mean((sig * (uc - zq)) ** 2)))

        # Depth/scale-adaptive schedules validated in Phase 0:
        #   - For derivative/subspace stages (LR-OV & R1SP): low-variance q=3 Chebyshev
        #   - For high-accuracy scalar/point G0 (QK logits & FFN scales): q=3 or q=4 Chebyshev
        if override_etas_g0 is not None:
            self.etas_g0_deriv = np.asarray(override_etas_g0, dtype=np.float64)
            self.etas_g0_point = self.etas_g0_deriv.copy()
        else:
            emin_d = float(np.clip(round(6.0 * self.g0_rms_est / 4.0) * 4.0, 16.0, 128.0))
            self.etas_g0_deriv = chebyshev_inv_nodes(emin_d, 6.0 * emin_d, 3)
            if self.g0_rms_est <= 1.5:
                self.etas_g0_point = chebyshev_inv_nodes(emin_d, 6.0 * emin_d, 3)
            else:
                emin_p = emin_d if self.use_fln else float(np.clip(round(8.0 * self.g0_rms_est / 4.0) * 4.0, 16.0, 128.0))
                self.etas_g0_point = chebyshev_inv_nodes(emin_p, 8.0 * emin_p, 4)

        if override_etas_dg1 is not None:
            self.etas_dg1 = np.asarray(override_etas_dg1, dtype=np.float64)
            self.etas_dg1_blind = self.etas_dg1.copy()
        else:
            e1 = float(np.clip(round(16.0 * self.g0_rms_est / 4.0) * 4.0, 20.0, 160.0))
            mult = 2.0 if e1 <= 24.0 else 3.0
            self.etas_dg1 = np.array([e1, mult * e1], dtype=np.float64)
            # Self-calibrating blind Chebyshev order for DG1 (zero sensitivity to delta_G0!):
            #   - Deep S1 (g0_rms > 2.5): blind 4-scale Chebyshev cuts O(eta^-3) truncation by 35-40%!
            #   - Realistic Pythia S2 (g0_rms <= 2.5): blind 3-scale Chebyshev minimizes FP32 rounding!
            if self.g0_rms_est > 2.5:
                e1_b = float(np.clip(round(16.0 * self.g0_rms_est / 4.0) * 4.0, 32.0, 160.0))
                self.etas_dg1_blind = chebyshev_inv_nodes(e1_b, 8.0 * e1_b, 4)
            else:
                e1_b = float(np.clip(round(16.0 * self.g0_rms_est / 4.0) * 4.0, 16.0, 96.0))
                self.etas_dg1_blind = chebyshev_inv_nodes(e1_b, 6.0 * e1_b, 3)
        self.etas_dg1_blind3 = self.etas_dg1_blind

        self.g0_calls = 0
        self.dg1_calls = 0

    def _uc(self, q32: np.ndarray) -> np.ndarray:
        raw = self.oracle.forward_batch(q32).astype(np.float64)
        return ((raw - self.beta[None, None, :]) * self.gamma_inv[None, None, :]) @ self.basis

    def g0_batch(
        self,
        centered_bnp: np.ndarray,
        *,
        mode: str = "point",
        etas: Optional[np.ndarray] = None,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Evaluate G0 (Standard: B x n x d) or G0^perp (Final LN: B x n x p)."""
        z = np.asarray(centered_bnp, dtype=np.float64)
        assert z.ndim == 3 and z.shape[2] == self.config.p
        B, n, _ = z.shape
        self.g0_calls += B
        if etas is None:
            etas_use = self.etas_g0_deriv if mode == "deriv" else self.etas_g0_point
        else:
            etas_use = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(etas_use, order=0)
        out = np.empty((B, n, self.out_dim), dtype=np.float64)

        for start in range(0, B, batch_size):
            end = min(B, start + batch_size)
            zb = z[start:end]
            full = zb @ self.basis.T
            if not self.use_fln:
                acc = np.zeros_like(full, dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q32 = (eta * full).astype(np.float32)
                    y32 = self.oracle.forward_batch(q32).astype(np.float64)
                    acc += w[i] * (y32 - q32.astype(np.float64))
                out[start:end] = acc
            else:
                acc = np.zeros_like(zb, dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q32 = (eta * full).astype(np.float32)
                    q64 = q32.astype(np.float64)
                    qc = q64 - q64.mean(axis=2, keepdims=True)
                    sig = np.sqrt((qc * qc).mean(axis=2, keepdims=True))
                    zq = (qc / sig) @ self.basis
                    uc = self._uc(q32)
                    acc += w[i] * sig * (uc - zq)
                out[start:end] = acc
        return out

    def dg1_batch_known_g0(
        self,
        x_bp: np.ndarray,
        y_bp: np.ndarray,
        known_g0_xy: np.ndarray,
        known_g0_y: np.ndarray,
        *,
        etas: Optional[np.ndarray] = None,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Evaluate causal difference DG1 (Standard: B x d) or Pi_{y^perp} U^T DG1 (Final LN: B x p)
        using 2-scale known-G0 subtraction (2s-kG0) + Prop. 3(iii) exact radial correction.

        Note: Under Final LN, known_g0_xy and known_g0_y MUST be full centered U^T G0 (B x p)
        including radial components!
        """
        x = np.asarray(x_bp, dtype=np.float64)
        y = np.asarray(y_bp, dtype=np.float64)
        B, p = x.shape
        d = self.config.d
        self.dg1_calls += B
        etas_use = self.etas_dg1 if etas is None else np.asarray(etas, dtype=np.float64)
        z_inv = 1.0 / etas_use
        V = np.vander(z_inv, N=len(etas_use), increasing=True)
        rhs = np.zeros(len(etas_use), dtype=np.float64)
        rhs[0] = 1.0
        w_z0 = np.linalg.solve(V.T, rhs)

        def proj(yb, v):
            return v - (np.sum(yb * v, axis=-1, keepdims=True) / d) * yb

        out = np.empty((B, self.out_dim), dtype=np.float64)
        for start in range(0, B, batch_size):
            end = min(B, start + batch_size)
            xb, yb = x[start:end], y[start:end]
            gxy, gy = known_g0_xy[start:end], known_g0_y[start:end]
            full_xy = np.stack([xb @ self.basis.T, yb @ self.basis.T], axis=1)
            full_y = (yb @ self.basis.T)[:, None, :]

            if not self.use_fln:
                dg0 = gxy - gy
                acc = np.zeros((end - start, d), dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q_xy = (eta * full_xy).astype(np.float32)
                    q_y = (eta * full_y).astype(np.float32)
                    y_xy = self.oracle.forward_batch(q_xy)[:, 1, :].astype(np.float64) - q_xy[:, 1, :].astype(np.float64)
                    y_y = self.oracle.forward_batch(q_y)[:, 0, :].astype(np.float64) - q_y[:, 0, :].astype(np.float64)
                    acc += w_z0[i] * eta * ((y_xy - y_y) - dg0)
                out[start:end] = acc
            else:
                dg0_p = proj(yb, gxy - gy)
                rad_corr = (
                    (np.sum(yb * gxy, axis=1, keepdims=True) / d) * proj(yb, gxy)
                    - (np.sum(yb * gy, axis=1, keepdims=True) / d) * proj(yb, gy)
                )
                acc = np.zeros((end - start, p), dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q_xy = (eta * full_xy).astype(np.float32)
                    q_y = (eta * full_y).astype(np.float32)
                    uc_xy = self._uc(q_xy)[:, 1, :]
                    uc_y = self._uc(q_y)[:, 0, :]
                    q64 = q_y[:, 0, :].astype(np.float64)
                    qc = q64 - q64.mean(axis=1, keepdims=True)
                    sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
                    diff_g0 = sig * proj(yb, uc_xy - uc_y)
                    acc += w_z0[i] * eta * (diff_g0 - dg0_p)
                out[start:end] = acc + rad_corr
        return out

    def dg1_batch_blind(
        self,
        x_bp: np.ndarray,
        y_bp: np.ndarray,
        known_g0_xy: Optional[np.ndarray] = None,
        known_g0_y: Optional[np.ndarray] = None,
        *,
        etas: Optional[np.ndarray] = None,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Evaluate causal difference DG1 (or Pi_{y^perp} U^T DG1 under Final LN) via
        self-calibrated q-scale blind Chebyshev (q=4 on deep S1, q=3 on Pythia S2): cancels G0
        and higher-order truncation identically with ZERO eta * delta_G0 propagation!
        Under Final LN, adds Prop. 3(iii) O(1) radial correction (no eta multiplier).
        """
        x = np.asarray(x_bp, dtype=np.float64)
        y = np.asarray(y_bp, dtype=np.float64)
        B, p = x.shape
        d = self.config.d
        self.dg1_calls += B
        etas_use = self.etas_dg1_blind if etas is None else np.asarray(etas, dtype=np.float64)
        w1 = extrapolator_weights(etas_use, order=1)

        def proj(yb, v):
            return v - (np.sum(yb * v, axis=-1, keepdims=True) / d) * yb

        out = np.empty((B, self.out_dim), dtype=np.float64)
        for start in range(0, B, batch_size):
            end = min(B, start + batch_size)
            xb, yb = x[start:end], y[start:end]
            full_xy = np.stack([xb @ self.basis.T, yb @ self.basis.T], axis=1)
            full_y = (yb @ self.basis.T)[:, None, :]

            if not self.use_fln:
                acc = np.zeros((end - start, d), dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q_xy = (eta * full_xy).astype(np.float32)
                    q_y = (eta * full_y).astype(np.float32)
                    y_xy = self.oracle.forward_batch(q_xy)[:, 1, :].astype(np.float64) - q_xy[:, 1, :].astype(np.float64)
                    y_y = self.oracle.forward_batch(q_y)[:, 0, :].astype(np.float64) - q_y[:, 0, :].astype(np.float64)
                    acc += w1[i] * (y_xy - y_y)
                out[start:end] = acc
            else:
                assert known_g0_xy is not None and known_g0_y is not None
                gxy, gy = known_g0_xy[start:end], known_g0_y[start:end]
                rad_corr = (
                    (np.sum(yb * gxy, axis=1, keepdims=True) / d) * proj(yb, gxy)
                    - (np.sum(yb * gy, axis=1, keepdims=True) / d) * proj(yb, gy)
                )
                acc = np.zeros((end - start, p), dtype=np.float64)
                for i, eta in enumerate(etas_use):
                    q_xy = (eta * full_xy).astype(np.float32)
                    q_y = (eta * full_y).astype(np.float32)
                    uc_xy = self._uc(q_xy)[:, 1, :]
                    uc_y = self._uc(q_y)[:, 0, :]
                    q64 = q_y[:, 0, :].astype(np.float64)
                    qc = q64 - q64.mean(axis=1, keepdims=True)
                    sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
                    acc += w1[i] * sig * proj(yb, uc_xy - uc_y)
                out[start:end] = acc + rad_corr
        return out


# ---------------- Target Generation, Export & Canonical Evaluation ---------------- #

def generate_deep_pythia_target(
    config: PythiaDeepConfig,
    seed: int,
    *,
    regime: str = "S1",
) -> Tuple[List[dict], Optional[dict]]:
    """Generate FP32-quantized 1B target weights (stored as exact float64 mirror for post-hoc audit)."""
    rng = np.random.default_rng(seed)
    d, r, m_l, H_l, L = config.d, config.head_dim, config.units_per_layer, config.heads_per_layer, config.layers
    inv_sd = 1.0 / math.sqrt(d)
    std_qk = 1.15 * inv_sd
    std_v = 1.00 * inv_sd
    std_w = 1.50 * inv_sd
    depth_fac = 1.0 if regime == "S1" else (1.0 / math.sqrt(2.0 * L))
    std_o = (0.75 / math.sqrt(H_l * r)) * depth_fac
    std_a = (0.75 / math.sqrt(m_l)) * depth_fac
    std_b_res = 0.08 * depth_fac

    layers = []

    def norm_params():
        return {
            "gamma": rng.uniform(0.75, 1.25, size=d).astype(np.float32).astype(np.float64),
            "beta": rng.normal(0.0, 0.12, size=d).astype(np.float32).astype(np.float64),
        }

    for _ in range(L):
        heads = []
        for _ in range(H_l):
            heads.append({
                "Q": rng.normal(0.0, std_qk, size=(r, d)).astype(np.float32).astype(np.float64),
                "K": rng.normal(0.0, std_qk, size=(r, d)).astype(np.float32).astype(np.float64),
                "V": rng.normal(0.0, std_v, size=(r, d)).astype(np.float32).astype(np.float64),
                "O": rng.normal(0.0, std_o, size=(d, r)).astype(np.float32).astype(np.float64),
                "bq": rng.normal(0.0, 0.25, size=r).astype(np.float32).astype(np.float64),
                "bk": rng.normal(0.0, 0.25, size=r).astype(np.float32).astype(np.float64),
                "bv": rng.normal(0.0, 0.15, size=r).astype(np.float32).astype(np.float64),
            })
        units = [{
            "w": rng.normal(0.0, std_w, size=d).astype(np.float32).astype(np.float64),
            "b": float(np.float32(rng.normal(0.0, 0.30))),
            "a": rng.normal(0.0, std_a, size=d).astype(np.float32).astype(np.float64),
        } for _ in range(m_l)]
        layers.append({
            "attention_norm": norm_params(),
            "ffn_norm": norm_params(),
            "heads": heads,
            "units": units,
            "attention_bias": rng.normal(0.0, std_b_res, size=d).astype(np.float32).astype(np.float64),
            "ffn_bias": rng.normal(0.0, std_b_res, size=d).astype(np.float32).astype(np.float64),
        })

    final_norm = None
    if config.use_final_ln:
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=d)
        final_norm = {
            "gamma": (signs * rng.uniform(0.75, 1.25, size=d)).astype(np.float32).astype(np.float64),
            "beta": rng.normal(0.0, 0.12, size=d).astype(np.float32).astype(np.float64),
        }
    return layers, final_norm


def export_recovered_layers(layers: List[dict], basis: np.ndarray) -> List[dict]:
    """Lift centered-coordinate recovered layers into executable Pythia slots."""
    d = basis.shape[0]
    exported = []
    for ly in layers:
        heads = []
        for h in ly["heads"]:
            heads.append({
                "Q": (np.asarray(h["Q"], dtype=np.float64) @ basis.T).astype(np.float64),
                "K": (np.asarray(h["K"], dtype=np.float64) @ basis.T).astype(np.float64),
                "V": (np.asarray(h["V"], dtype=np.float64) @ basis.T).astype(np.float64),
                "O": np.asarray(h["O"], dtype=np.float64).copy(),
                "bq": np.asarray(h["bq"], dtype=np.float64).copy(),
                "bk": np.asarray(h["bk"], dtype=np.float64).copy(),
                "bv": np.zeros(len(h["bq"]), dtype=np.float64),
            })
        exported.append({
            "attention_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "ffn_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "heads": heads,
            "units": [{
                "w": (np.asarray(u["w"], dtype=np.float64) @ basis.T).astype(np.float64),
                "b": float(u["b"]),
                "a": np.asarray(u["a"], dtype=np.float64).copy(),
            } for u in ly["units"]],
            "attention_bias": np.asarray(ly["c"], dtype=np.float64).copy(),
            "ffn_bias": np.zeros(d, dtype=np.float64),
        })
    return exported


def linear_sum_assignment_fp64(cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Hungarian algorithm (zero SciPy)."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


def _unique_angle_groups(angles: Sequence[float]) -> List[Tuple[float, List[int]]]:
    groups: List[Tuple[float, List[int]]] = []
    for pair, a in enumerate(angles):
        found = next((g for g in groups if abs(g[0] - float(a)) < 1e-12), None)
        if found is None:
            groups.append((float(a), [pair]))
        else:
            found[1].append(pair)
    return groups


def _head_effective_vec(
    head: dict,
    normalizer: dict,
    basis: np.ndarray,
    angles: Sequence[float],
    centered_output: bool = False,
) -> np.ndarray:
    gamma, beta = normalizer["gamma"], normalizer["beta"]
    r = len(head["bq"])
    inv_sr = 1.0 / math.sqrt(r)
    Q = np.column_stack(((np.asarray(head["Q"]) * gamma) @ basis, np.asarray(head["Q"]) @ beta + head["bq"]))
    K = np.column_stack(((np.asarray(head["K"]) * gamma) @ basis, np.asarray(head["K"]) @ beta + head["bk"]))
    val = np.asarray(head["O"]) @ ((np.asarray(head["V"]) * gamma) @ basis)
    if centered_output:
        val = basis.T @ (val - val.mean(axis=0, keepdims=True))
    groups = _unique_angle_groups(angles)
    rotary = []
    p1 = Q.shape[1]
    for _, pairs in groups:
        C_g = np.zeros((p1, p1), dtype=np.float64)
        S_g = np.zeros((p1, p1), dtype=np.float64)
        for j in pairs:
            q1, q2 = Q[2 * j], Q[2 * j + 1]
            k1, k2 = K[2 * j], K[2 * j + 1]
            C_g += (np.outer(q1, k1) + np.outer(q2, k2)) * inv_sr
            S_g += (np.outer(q1, k2) - np.outer(q2, k1)) * inv_sr
        rotary.extend([C_g, S_g])
    static = (Q[2 * len(angles):].T @ K[2 * len(angles):, :-1]) * inv_sr
    return np.concatenate([x.ravel() for x in [val, static, *rotary]])


def _unit_effective_vec(
    unit: dict,
    normalizer: dict,
    basis: np.ndarray,
    centered_output: bool = False,
) -> np.ndarray:
    w, gamma, beta = np.asarray(unit["w"]), normalizer["gamma"], normalizer["beta"]
    a = np.asarray(unit["a"])
    if centered_output:
        a = basis.T @ (a - a.mean())
    return np.r_[(w * gamma) @ basis, float(w @ beta + unit["b"]), a]


def _layer_combined_bias(layer: dict) -> np.ndarray:
    norm = layer["attention_norm"]
    c = np.asarray(layer["attention_bias"], dtype=np.float64) + np.asarray(layer["ffn_bias"], dtype=np.float64)
    for h in layer["heads"]:
        c = c + np.asarray(h["O"]) @ (np.asarray(h["V"]) @ norm["beta"] + h["bv"])
    return c


def _matched_max_abs(left: List[np.ndarray], right: List[np.ndarray]) -> float:
    dist = np.asarray([[float(np.max(np.abs(x - y))) for y in right] for x in left], dtype=np.float64)
    rows, cols = linear_sum_assignment_fp64(dist)
    return float(np.max(dist[rows, cols]))


def build_exact_canonical_copy(layers_q: List[dict], basis: np.ndarray) -> List[dict]:
    d = basis.shape[0]
    P = basis @ basis.T
    out = []
    for ly in layers_q:
        ga, ba = ly["attention_norm"]["gamma"], ly["attention_norm"]["beta"]
        gf, bf = ly["ffn_norm"]["gamma"], ly["ffn_norm"]["beta"]
        c_tot = _layer_combined_bias(ly)
        heads = [{
            "Q": (h["Q"] * ga[None, :]) @ P,
            "K": (h["K"] * ga[None, :]) @ P,
            "V": (h["V"] * ga[None, :]) @ P,
            "O": h["O"].copy(),
            "bq": h["Q"] @ ba + h["bq"],
            "bk": h["K"] @ ba + h["bk"],
            "bv": np.zeros(len(h["bv"]), dtype=np.float64),
        } for h in ly["heads"]]
        units = [{
            "w": (u["w"] * gf) @ P,
            "b": float(u["w"] @ bf + u["b"]),
            "a": u["a"].copy(),
        } for u in ly["units"]]
        out.append({
            "attention_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "ffn_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "heads": heads,
            "units": units,
            "attention_bias": c_tot.copy(),
            "ffn_bias": np.zeros(d, dtype=np.float64),
        })
    return out


def measure_fp32_canonical_gauge_floor(
    config: PythiaDeepConfig,
    target_layers_q: List[dict],
    target_final_norm_q: Optional[dict] = None,
    *,
    seed: int = 2871,
) -> Dict[str, float]:
    """Measure irreducible B1-3 native-FP32 rounding floor of zero-error Pre-LN canonical copy."""
    basis = helmert_basis_fp64(config.d)
    canon_layers = build_exact_canonical_copy(target_layers_q, basis)
    t_o32 = NativeFP32PythiaOracle(config, target_layers_q, target_final_norm_q)
    c_o32 = NativeFP32PythiaOracle(config, canon_layers, target_final_norm_q)
    rng = np.random.default_rng(seed)
    by_var = {"random": [0.0, 0.0], "mean_shift": [0.0, 0.0], "small_variance": [0.0, 0.0]}
    for n in (1, 2, 5, 9):
        for scale in (0.03, 0.3, 1.0, 5.0):
            for var in ("random", "mean_shift", "small_variance"):
                arr = (rng.normal(size=(config.d, n)) * scale).astype(np.float32)
                if var == "mean_shift":
                    arr = arr + (rng.normal(size=(1, n)) * 2.0).astype(np.float32)
                elif var == "small_variance":
                    arr = arr * np.float32(1e-5) + rng.normal(size=(1, n)).astype(np.float32)
                exp = t_o32.forward(arr).astype(np.float64)
                act = c_o32.forward(arr).astype(np.float64)
                e_abs = float(np.max(np.abs(exp - act)))
                e_rel = e_abs / max(float(np.max(np.abs(exp))), 1e-12)
                by_var[var][0] = max(by_var[var][0], e_abs)
                by_var[var][1] = max(by_var[var][1], e_rel)
    return {
        "random_max_abs": by_var["random"][0],
        "random_max_rel": by_var["random"][1],
        "mean_shift_max_abs": by_var["mean_shift"][0],
        "mean_shift_max_rel": by_var["mean_shift"][1],
        "small_variance_max_abs": by_var["small_variance"][0],
        "small_variance_max_rel": by_var["small_variance"][1],
    }


def verify_fp32_e2e_deep(
    config: PythiaDeepConfig,
    target_layers_q: List[dict],
    recovered_layers: List[dict],
    *,
    target_final_norm_q: Optional[dict] = None,
    recovered_final_norm: Optional[dict] = None,
    seed: int = 2871,
    extra_long_lengths: Tuple[int, ...] = (16, 32),
    rel_tol_random: float = 5e-4,
    rel_tol_mean_shift: float = 5e-4,
    rel_tol_small_var: float = 1e-3,
) -> Dict[str, object]:
    """Post-recovery-only native-FP32 held-out functional & canonical parameter audit."""
    rng = np.random.default_rng(seed)
    basis = helmert_basis_fp64(config.d)
    t_o32 = NativeFP32PythiaOracle(config, target_layers_q, target_final_norm_q)
    r_o32 = NativeFP32PythiaOracle(config, recovered_layers, recovered_final_norm)
    floor = measure_fp32_canonical_gauge_floor(config, target_layers_q, target_final_norm_q, seed=seed)

    tol_map = {
        "random": rel_tol_random,
        "mean_shift": rel_tol_mean_shift,
        "small_variance": max(rel_tol_small_var, 2.0 * floor["small_variance_max_rel"]),
    }
    cases = []
    by_var = {"random": [0.0, 0.0], "mean_shift": [0.0, 0.0], "small_variance": [0.0, 0.0]}
    for n in (1, 2, 5, 9):
        for scale in (0.03, 0.3, 1.0, 5.0):
            for var in ("random", "mean_shift", "small_variance"):
                arr = (rng.normal(size=(config.d, n)) * scale).astype(np.float32)
                if var == "mean_shift":
                    arr = arr + (rng.normal(size=(1, n)) * 2.0).astype(np.float32)
                elif var == "small_variance":
                    arr = arr * np.float32(1e-5) + rng.normal(size=(1, n)).astype(np.float32)
                exp = t_o32.forward(arr).astype(np.float64)
                act = r_o32.forward(arr).astype(np.float64)
                e_abs = float(np.max(np.abs(exp - act)))
                denom = max(float(np.max(np.abs(exp))), 1e-12)
                e_rel = e_abs / denom
                allowed = 1e-5 + tol_map[var] * denom
                by_var[var][0] = max(by_var[var][0], e_abs)
                by_var[var][1] = max(by_var[var][1], e_rel)
                cases.append({
                    "tokens": n, "input_scale": scale, "variant": var,
                    "max_abs_error": e_abs, "max_rel_error": e_rel,
                    "tolerance": allowed, "pass": bool(e_abs <= allowed),
                })

    long_cases = []
    for n in extra_long_lengths:
        for scale in (0.3, 1.0):
            arr = (rng.normal(size=(config.d, n)) * scale).astype(np.float32)
            exp = t_o32.forward(arr).astype(np.float64)
            act = r_o32.forward(arr).astype(np.float64)
            e_abs = float(np.max(np.abs(exp - act)))
            denom = max(float(np.max(np.abs(exp))), 1e-12)
            e_rel = e_abs / denom
            allowed = 1e-5 + rel_tol_random * denom
            long_cases.append({
                "tokens": n, "input_scale": scale, "variant": "long_random",
                "max_abs_error": e_abs, "max_rel_error": e_rel,
                "tolerance": allowed, "pass": bool(e_abs <= allowed),
            })

    centered_out = bool(config.use_final_ln)
    per_layer = []
    t_b = [_layer_combined_bias(ly) for ly in target_layers_q]
    r_b = [_layer_combined_bias(ly) for ly in recovered_layers]
    angles_f64 = tuple(float(a) for a in config.angles)
    for slot, (tl, rl) in enumerate(zip(target_layers_q, recovered_layers)):
        h_err = _matched_max_abs(
            [_head_effective_vec(h, tl["attention_norm"], basis, angles_f64, centered_out) for h in tl["heads"]],
            [_head_effective_vec(h, rl["attention_norm"], basis, angles_f64, centered_out) for h in rl["heads"]],
        )
        u_err = _matched_max_abs(
            [_unit_effective_vec(u, tl["ffn_norm"], basis, centered_out) for u in tl["units"]],
            [_unit_effective_vec(u, rl["ffn_norm"], basis, centered_out) for u in rl["units"]],
        )
        b_err = float(np.max(np.abs(basis.T @ (t_b[slot] - r_b[slot]))))
        per_layer.append({
            "layer": slot + 1,
            "head_max_abs_error": h_err,
            "ffn_max_abs_error": u_err,
            "centered_bias_max_abs_error": b_err,
        })

    if centered_out:
        total_bias_err = float(np.max(np.abs(basis.T @ (np.sum(t_b, axis=0) - np.sum(r_b, axis=0)))))
    else:
        total_bias_err = float(np.max(np.abs(np.sum(t_b, axis=0) - np.sum(r_b, axis=0))))

    fn_err = None
    if centered_out and target_final_norm_q is not None and recovered_final_norm is not None:
        g_err = float(np.max(np.abs(target_final_norm_q["gamma"] - recovered_final_norm["gamma"])))
        b_err_f = float(np.max(np.abs(target_final_norm_q["beta"] - recovered_final_norm["beta"])))
        fn_err = {"gamma_max_abs_error": g_err, "beta_max_abs_error": b_err_f, "max_abs_error": max(g_err, b_err_f)}

    max_head = max(x["head_max_abs_error"] for x in per_layer)
    max_ffn = max(x["ffn_max_abs_error"] for x in per_layer)
    max_bias = max(x["centered_bias_max_abs_error"] for x in per_layer)
    max_param = max(max_head, max_ffn, max_bias, total_bias_err, 0.0 if fn_err is None else fn_err["max_abs_error"])

    return {
        "verification_seed": seed,
        "cases_passed": sum(1 for c in cases if c["pass"]),
        "cases_total": len(cases),
        "all_passed": all(c["pass"] for c in cases) and all(c["pass"] for c in long_cases),
        "random_max_rel": by_var["random"][1],
        "mean_shift_max_rel": by_var["mean_shift"][1],
        "small_variance_max_rel": by_var["small_variance"][1],
        "b13_floor": floor,
        "ratio_to_floor": {
            "random": by_var["random"][1] / max(floor["random_max_rel"], 1e-12),
            "mean_shift": by_var["mean_shift"][1] / max(floor["mean_shift_max_rel"], 1e-12),
            "small_variance": by_var["small_variance"][1] / max(floor["small_variance_max_rel"], 1e-12),
        },
        "long_cases_passed": sum(1 for c in long_cases if c["pass"]),
        "long_cases_total": len(long_cases),
        "long_max_rel_error": max((c["max_rel_error"] for c in long_cases), default=0.0),
        "per_layer": per_layer,
        "max_head_param_error": max_head,
        "max_ffn_param_error": max_ffn,
        "max_centered_bias_error": max_bias,
        "total_bias_error": total_bias_err,
        "final_norm_error": fn_err,
        "max_effective_param_error": max_param,
    }
