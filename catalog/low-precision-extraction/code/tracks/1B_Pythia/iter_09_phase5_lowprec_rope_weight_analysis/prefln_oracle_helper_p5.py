"""Black-Box Offline Helper for Full-128-Dim Pre-Final-LN Oracle Queries & FP64 Primitives (Phase 5).

Identical to frozen Phase-4 `prefln_oracle_helper.py`, reading public white-box RoPE frequencies
`self.angles` from `oracle.config.rotary_emb_base` so the exact same code runs on slow RoPE
(`base=10000 -> (1.0, 0.1, 0.01, 0.001)`) and fast RoPE (`base=16 -> (1.0, 0.5, 0.25, 0.125)`).
Zero ground-truth access; zero SciPy.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

D_FULL = 128
P_CENT = 127
L_LAYERS = 6
H_L = 4
H_TOT = 24
R_HEAD = 32
HR_DIM = H_L * R_HEAD  # 128
B_ROT = 4
M_L = 512
M_TOT = 3072
EPS_LN = 1e-5
ANGLES = (1.0, 0.1, 0.01, 0.001)


def angles_from_rotary_base(rotary_emb_base: float, rotary_ndims: int = 8) -> Tuple[float, ...]:
    b = float(rotary_emb_base)
    return tuple(1.0 / (b ** (2.0 * i / float(rotary_ndims))) for i in range(rotary_ndims // 2))


def helmert_basis_fp64(d: int = D_FULL) -> np.ndarray:
    """Exact orthonormal basis U in R^{d x (d-1)} spanning 1_d^perp (U^T U = I, U^T 1 = 0)."""
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        k = j + 1
        U[:k, j] = 1.0 / math.sqrt(k * (k + 1))
        U[k, j] = -k / math.sqrt(k * (k + 1))
    return U


def extrapolator_weights(etas: Sequence[float], order: int = 0) -> np.ndarray:
    """Exact Vandermonde weights extracting c_{order} from sum_k c_k eta^{-k}."""
    et = np.asarray(etas, dtype=np.float64)
    q = len(et)
    V = np.vander(1.0 / et, N=q, increasing=True).T
    rhs = np.zeros(q, dtype=np.float64)
    rhs[order] = 1.0
    return np.linalg.solve(V, rhs)


def rope_rotate_half_rel_mat(r: int, angles: Sequence[float], delta: int) -> np.ndarray:
    """Exact GPT-NeoX `rotate_half` relative rotation matrix R_rel(delta) in R^{r x r}."""
    B = len(angles)
    R = np.eye(r, dtype=np.float64)
    for nu, th in enumerate(angles):
        c, s = math.cos(delta * th), math.sin(delta * th)
        R[nu, nu] = c
        R[nu + B, nu + B] = c
        R[nu, nu + B] = s
        R[nu + B, nu] = -s
    return R


# ---------------- Pure-NumPy High-Accuracy FP64 erf / GELU (< 1e-15 vs math.erf) ---------------- #

def _build_cheb_erf():
    intervals = ((0.0, 1.0, 18), (1.0, 2.2, 20), (2.2, 4.0, 22), (4.0, 6.0, 18))
    tables = []
    for a, b, deg in intervals:
        n = deg + 1
        k = np.arange(n, dtype=np.float64)
        theta = (2.0 * k + 1.0) * math.pi / (2.0 * n)
        x = 0.5 * (a + b) + 0.5 * (b - a) * np.cos(theta)
        fx = np.array([math.erf(float(v)) for v in x], dtype=np.float64)
        j = np.arange(n, dtype=np.float64)[:, None]
        coeffs = (2.0 / n) * (np.cos(j * theta[None, :]) @ fx)
        coeffs[0] *= 0.5
        tables.append((a, b, coeffs))
    return tuple(tables)


_ERF_TABLES = _build_cheb_erf()
INV_SQRT2 = 0.70710678118654752440
INV_SQRT2PI = 0.39894228040143267794


def erf_fp64(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    ax = np.abs(arr)
    out = np.ones_like(arr, dtype=np.float64)
    for a, b, coeffs in _ERF_TABLES:
        m = (ax >= a) & (ax < b)
        if np.any(m):
            u = (2.0 * ax[m] - (a + b)) / (b - a)
            two_u = 2.0 * u
            b1 = np.zeros_like(u)
            b2 = np.zeros_like(u)
            for k in range(len(coeffs) - 1, 0, -1):
                bk = two_u * b1 - b2 + coeffs[k]
                b2, b1 = b1, bk
            out[m] = u * b1 - b2 + coeffs[0]
    return np.where(arr >= 0.0, out, -out)


def gelu_and_prime_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cdf = 0.5 * (1.0 + erf_fp64(x * INV_SQRT2))
    pdf = np.exp(-0.5 * x * x) * INV_SQRT2PI
    return x * cdf, cdf + x * pdf


def gelu_prime_and_d2_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cdf = 0.5 * (1.0 + erf_fp64(x * INV_SQRT2))
    pdf = np.exp(-0.5 * x * x) * INV_SQRT2PI
    return cdf + x * pdf, (2.0 - x * x) * pdf


def gelu_even_psi_fp64(x: np.ndarray) -> np.ndarray:
    """Strictly even part of GELU: psi(s) = 0.5 * s * erf(s / sqrt(2)) >= 0."""
    return 0.5 * x * erf_fp64(x * INV_SQRT2)


# ---------------- Full-128-Dim Pre-Final-LN Asymptotic Query Helper ---------------- #

class PreFLNOracleHelper:
    """Black-box asymptotic G_0 / DG_1 query helper for direct full-128-dim X_6 oracle."""

    def __init__(self, oracle) -> None:
        self.oracle = oracle
        self.d = oracle.config.d
        self.p = oracle.config.p
        self.angles = angles_from_rotary_base(float(oracle.config.rotary_emb_base), oracle.config.rotary_ndims)
        self.basis = helmert_basis_fp64(self.d)  # (128, 127)
        self.basis_T = np.ascontiguousarray(self.basis.T)  # (127, 128)

    def _batched_eval(self, q32: np.ndarray, max_tokens: int = 2048) -> np.ndarray:
        B, n, d = q32.shape
        step = max(1, max_tokens // n)
        if B <= step:
            return self.oracle.forward_batch(q32)
        out = np.empty((B, n, d), dtype=np.float32)
        for s in range(0, B, step):
            e = min(B, s + step)
            out[s:e] = self.oracle.forward_batch(q32[s:e])
        return out

    def _quantize_input(self, arr64: np.ndarray) -> np.ndarray:
        if hasattr(self.oracle, "quantize_input"):
            return self.oracle.quantize_input(arr64)
        return arr64.astype(np.float32)

    def eval_G0_n1(self, Z_p: np.ndarray, etas: Sequence[float] = (48.0, 96.0)) -> np.ndarray:
        """Full 128-dim G_0(Z) for n=1 inputs Z_p in R^{N x 127} (||Z_p[i]|| = sqrt(128))."""
        et = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(et, order=0)
        Z_full = Z_p @ self.basis_T  # (N, 128)
        out = np.zeros((len(Z_p), self.d), dtype=np.float64)
        for wi, eta in zip(w, et):
            q_in = self._quantize_input((float(eta) * Z_full)[:, None, :])
            y_out = self._batched_eval(q_in, max_tokens=2048)[:, 0, :].astype(np.float64)
            # Exact quantized-input carrier accounting: X_6(q_in) - q_in
            out += wi * (y_out - q_in[:, 0, :].astype(np.float64))
        return out

    def eval_G0_n2_pos1(
        self, X_p: np.ndarray, Y_p: np.ndarray, etas: Sequence[float] = (32.0, 64.0)
    ) -> np.ndarray:
        """Full 128-dim G_0([X, Y])_{pos=1} for pairs (X_p, Y_p) in R^{N x 127}."""
        et = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(et, order=0)
        Xf = X_p @ self.basis_T
        Yf = Y_p @ self.basis_T
        seq_f = np.stack([Xf, Yf], axis=1)  # (N, 2, 128)
        out = np.zeros((len(X_p), self.d), dtype=np.float64)
        for wi, eta in zip(w, et):
            q_in = self._quantize_input(float(eta) * seq_f)
            y_out = self._batched_eval(q_in, max_tokens=2048)[:, 1, :].astype(np.float64)
            out += wi * (y_out - q_in[:, 1, :].astype(np.float64))
        return out

    def eval_G0_seq_last(
        self, seqs_p: np.ndarray, etas: Sequence[float] = (32.0, 64.0)
    ) -> np.ndarray:
        """Full 128-dim G_0(seq)_{last} for sequences seqs_p in R^{N x n x 127}."""
        et = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(et, order=0)
        N, n, p = seqs_p.shape
        seq_f = (seqs_p.reshape(N * n, p) @ self.basis_T).reshape(N, n, self.d)
        out = np.zeros((N, self.d), dtype=np.float64)
        for wi, eta in zip(w, et):
            q_in = self._quantize_input(float(eta) * seq_f)
            y_out = self._batched_eval(q_in, max_tokens=2048)[:, -1, :].astype(np.float64)
            out += wi * (y_out - q_in[:, -1, :].astype(np.float64))
        return out

    def eval_G0_multicopy_pos(
        self,
        X_p: np.ndarray,
        Y_p: np.ndarray,
        K_x: int,
        pos_list: Sequence[int],
        etas: Sequence[float] = (32.0, 64.0),
        *,
        chunk_seqs: int = 8,
    ) -> np.ndarray:
        """Full 128-dim G_0 at `pos_list` on `[X]*K_x + [Y]*(n_max - K_x)`."""
        N = len(X_p)
        pos_arr = np.asarray(pos_list, dtype=np.int64)
        n_max = int(np.max(pos_arr)) + 1
        assert K_x >= 1 and int(np.min(pos_arr)) >= K_x
        et = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(et, order=0)
        out = np.zeros((N, len(pos_arr), self.d), dtype=np.float64)
        Xf = X_p @ self.basis_T
        Yf = Y_p @ self.basis_T
        for s in range(0, N, chunk_seqs):
            e = min(N, s + chunk_seqs)
            bs = e - s
            seq_f = np.empty((bs, n_max, self.d), dtype=np.float64)
            seq_f[:, :K_x, :] = Xf[s:e, None, :]
            seq_f[:, K_x:, :] = Yf[s:e, None, :]
            for wi, eta in zip(w, et):
                q_in = self._quantize_input(float(eta) * seq_f)
                y_pos = self.oracle.forward_batch(q_in)[:, pos_arr, :].astype(np.float64)
                out[s:e] += wi * (y_pos - q_in[:, pos_arr, :].astype(np.float64))
        return out

    def eval_DG1_n2(
        self,
        X_p: np.ndarray,
        Y_p: np.ndarray,
        etas: Sequence[float] = (12.0, 36.0, 72.0),
    ) -> np.ndarray:
        """Full 128-dim DG_1(X, Y) = G_1([X, Y])_1 - G_1([Y, Y])_1 (ZERO Prop.3(iii)!)."""
        et = np.asarray(etas, dtype=np.float64)
        w = extrapolator_weights(et, order=1)
        Xf = X_p @ self.basis_T
        Yf = Y_p @ self.basis_T
        seq_xy = np.stack([Xf, Yf], axis=1)
        seq_yy = np.stack([Yf, Yf], axis=1)
        out = np.zeros((len(X_p), self.d), dtype=np.float64)
        for wi, eta in zip(w, et):
            y_xy = self._batched_eval(self._quantize_input(float(eta) * seq_xy), max_tokens=2048)[:, 1, :].astype(np.float64)
            y_yy = self._batched_eval(self._quantize_input(float(eta) * seq_yy), max_tokens=2048)[:, 1, :].astype(np.float64)
            # Carrier fl(eta * Yf) is bit-identical in both sequences and cancels exactly!
            out += wi * (y_xy - y_yy)
        return out
