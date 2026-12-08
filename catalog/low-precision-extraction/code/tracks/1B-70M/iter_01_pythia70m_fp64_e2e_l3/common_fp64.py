"""Zero-Leakage Shared FP64 Utilities for Track 1B-70M (`iter_01_pythia70m_fp64_e2e_l3`).

Contains ONLY pure mathematical utilities (Helmert basis, Richardson extrapolation weights,
batched black-box G_0 / DG_1 wrappers, FP64 GELU/GELU', GPT-NeoX rotate_half matrices,
canonical 6-layer backbone forward pass, and two-loop L-BFGS).
Strictly ZERO ground-truth weight access.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch


def helmert_basis(d: int) -> np.ndarray:
    """Orthonormal basis U in R^{d x (d-1)} spanning 1_d^perp."""
    p = d - 1
    U = np.zeros((d, p), dtype=np.float64)
    for j in range(p):
        k = j + 1
        inv = 1.0 / math.sqrt(k * (k + 1))
        U[:k, j] = inv
        U[k, j] = -k * inv
    return U


def unit_rms_rows_u(Z_u: np.ndarray, d: int = 512) -> np.ndarray:
    """Normalize rows of Z_u (..., p) so that ||U z||_rms = sqrt(||z||_2^2 / d) = 1.0."""
    nrm = np.sqrt(np.sum(Z_u * Z_u, axis=-1, keepdims=True) / float(d))
    return Z_u / np.maximum(nrm, 1e-30)


def rope_inv_freq(rotary_ndims: int = 16, base: float = 10000.0) -> np.ndarray:
    return 1.0 / (base ** (np.arange(0, rotary_ndims, 2, dtype=np.float64) / float(rotary_ndims)))


def rope_rotate_half_rel_mat(r: int, angles: Sequence[float], delta: int) -> np.ndarray:
    """Exact GPT-NeoX rotate_half relative rotation matrix R_rel(delta) in R^{r x r}:
    (R(t) q)^T (R(t - delta) k) = q^T R_rel(delta) k."""
    B = len(angles)
    R = np.eye(r, dtype=np.float64)
    for nu, th in enumerate(angles):
        c, s = math.cos(delta * th), math.sin(delta * th)
        R[nu, nu] = c
        R[nu + B, nu + B] = c
        R[nu, nu + B] = s
        R[nu + B, nu] = -s
    return R


def richardson_weights_g0(etas: Sequence[float]) -> np.ndarray:
    """Lagrange extrapolation weights at u=0 for u_k = 1/eta_k (eliminates 1/eta .. 1/eta^{K-1})."""
    u = 1.0 / np.asarray(etas, dtype=np.float64)
    K = len(u)
    V = np.vander(u, N=K, increasing=True).T
    rhs = np.zeros(K, dtype=np.float64)
    rhs[0] = 1.0
    return np.linalg.solve(V, rhs)


def richardson_weights_dg1(etas: Sequence[float]) -> np.ndarray:
    """Lagrange weights extracting c_1 = df/du|_{u=0} from f(u) = c_0 + c_1 u + c_2 u^2 + ..."""
    u = 1.0 / np.asarray(etas, dtype=np.float64)
    K = len(u)
    V = np.vander(u, N=K, increasing=True).T
    rhs = np.zeros(K, dtype=np.float64)
    rhs[1] = 1.0
    return np.linalg.solve(V, rhs)


def eval_g0_batch(
    oracle,
    X_bnd: np.ndarray,
    etas: Sequence[float],
    *,
    last_only: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    """Black-box FP64 Richardson extrapolation for G_0(X) = lim_{eta->inf} (X_6(eta X) - eta X)."""
    w = richardson_weights_g0(etas)
    B, n, d = X_bnd.shape
    out = np.zeros((B, d) if last_only else (B, n, d), dtype=np.float64)
    for s in range(0, B, batch_size):
        e = min(B, s + batch_size)
        Xb = np.ascontiguousarray(X_bnd[s:e], dtype=np.float64)
        acc = np.zeros((e - s, d) if last_only else (e - s, n, d), dtype=np.float64)
        for eta, wi in zip(etas, w):
            eta_f = float(eta)
            y = oracle.forward_batch(eta_f * Xb)
            if last_only:
                acc += float(wi) * (y[:, -1, :] - eta_f * Xb[:, -1, :])
            else:
                acc += float(wi) * (y - eta_f * Xb)
        out[s:e] = acc
    return out


def eval_dg1_n2_batch(
    oracle,
    X_b2d: np.ndarray,
    etas: Sequence[float] = (1024.0, 2048.0, 4096.0, 8192.0, 16384.0),
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Black-box FP64 Richardson extrapolation for DG_1(x, y) at pos=1 of n=2 pairs."""
    w = richardson_weights_dg1(etas)
    B, n, d = X_b2d.shape
    if n != 2:
        raise ValueError(f"Expected n=2, got {n}")
    out = np.zeros((B, d), dtype=np.float64)
    for s in range(0, B, batch_size):
        e = min(B, s + batch_size)
        Xb = np.ascontiguousarray(X_b2d[s:e], dtype=np.float64)
        acc = np.zeros((e - s, d), dtype=np.float64)
        for eta, wi in zip(etas, w):
            eta_f = float(eta)
            y = oracle.forward_batch(eta_f * Xb)[:, 1, :] - eta_f * Xb[:, 1, :]
            acc += float(wi) * y
        out[s:e] = acc
    return out


def erf_fp64(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float64)
    return torch.special.erf(torch.from_numpy(arr)).numpy()


def gelu_and_prime_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    inv_s2 = 0.7071067811865475
    inv_s2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + erf_fp64(x * inv_s2))
    pdf = np.exp(-0.5 * x * x) * inv_s2pi
    return x * cdf, cdf + x * pdf


def gelu_prime_and_d2_fp64(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    inv_s2 = 0.7071067811865475
    inv_s2pi = 0.3989422804014327
    cdf = 0.5 * (1.0 + erf_fp64(x * inv_s2))
    pdf = np.exp(-0.5 * x * x) * inv_s2pi
    return cdf + x * pdf, (2.0 - x * x) * pdf


def lbfgs_minimize(
    fun_grad: Callable[[np.ndarray], Tuple[float, np.ndarray]],
    x0: np.ndarray,
    *,
    max_iters: int = 200,
    m_hist: int = 20,
    gtol: float = 1e-11,
    ftol: float = 0.0,
) -> Tuple[np.ndarray, float]:
    """Pure-NumPy two-loop L-BFGS with Armijo backtracking line search."""
    x = np.array(x0, dtype=np.float64, copy=True)
    f, g = fun_grad(x)
    s_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    rho_list: List[float] = []
    for _ in range(max_iters):
        gnorm = float(np.linalg.norm(g))
        if gnorm <= gtol:
            break
        q = g.copy()
        alphas: List[float] = []
        for s, y, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho * float(s @ q)
            alphas.append(a)
            q -= a * y
        if s_list:
            gamma = float(s_list[-1] @ y_list[-1]) / max(float(y_list[-1] @ y_list[-1]), 1e-30)
            r_dir = gamma * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s, y, rho, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            b = rho * float(y @ r_dir)
            r_dir += s * (a - b)
        p_dir = -r_dir
        dg = float(g @ p_dir)
        if dg >= 0.0 or not math.isfinite(dg):
            p_dir = -g
            dg = -float(g @ g)
            s_list.clear()
            y_list.clear()
            rho_list.clear()
        step = 1.0
        f_new, g_new = f, g
        accepted = False
        for _ls in range(18):
            x_cand = x + step * p_dir
            f_cand, g_cand = fun_grad(x_cand)
            if math.isfinite(f_cand) and f_cand <= f + 1e-4 * step * dg:
                x, f_new, g_new = x_cand, f_cand, g_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if ftol > 0.0 and abs(f - f_new) <= ftol * max(1.0, abs(f)):
            f, g = f_new, g_new
            break
        sv = step * p_dir
        yv = g_new - g
        sy = float(sv @ yv)
        if sy > 1e-24 * max(float(sv @ sv), 1e-30):
            if len(s_list) >= m_hist:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(sv)
            y_list.append(yv)
            rho_list.append(1.0 / sy)
        f, g = f_new, g_new
    return x, f


def forward_canonical_pythia70m(
    canon: Dict[str, object],
    X0: np.ndarray,
    U: np.ndarray,
) -> np.ndarray:
    """Forward pass of the canonical 18,872,059-param Pythia-70M backbone (X_0 -> X_6) in FP64."""
    d, H_l, r, rot_ndims = 512, 8, 64, 16
    half_rot = 8
    eps = 1e-5
    inv_sr = 1.0 / math.sqrt(r)
    inv_s2 = 1.0 / math.sqrt(2.0)

    B_sz, n, _ = X0.shape
    inv_freq = rope_inv_freq(rot_ndims, 10000.0)
    pos = np.arange(n, dtype=np.float64)
    freqs = np.outer(pos, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos_n = np.cos(emb)[None, None, :, :]
    sin_n = np.sin(emb)[None, None, :, :]
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None

    states = np.array(X0, dtype=np.float64, copy=True)
    layers = canon["layers"]
    mean_bias_sum = float(canon["mean_bias_sum"])

    for idx, ly in enumerate(layers):
        xU = states @ U
        var = np.sum(xU * xU, axis=2, keepdims=True) / float(d)
        zU = xU / np.sqrt(var + eps)

        if n == 1:
            ctx_m = zU @ ly["V_eff"].T
        else:
            q = (zU @ ly["Q_eff"].T + ly["bq_eff"]).reshape(B_sz, n, H_l, r).transpose(0, 2, 1, 3)
            k = (zU @ ly["K_eff"].T).reshape(B_sz, n, H_l, r).transpose(0, 2, 1, 3)
            k[:, :, :, :rot_ndims] += ly["bk_rot"][None, :, None, :]
            v = (zU @ ly["V_eff"].T).reshape(B_sz, n, H_l, r).transpose(0, 2, 1, 3)

            q_rot, q_pass = q[:, :, :, :rot_ndims], q[:, :, :, rot_ndims:]
            k_rot, k_pass = k[:, :, :, :rot_ndims], k[:, :, :, rot_ndims:]
            q_half = np.concatenate([-q_rot[:, :, :, half_rot:], q_rot[:, :, :, :half_rot]], axis=-1)
            k_half = np.concatenate([-k_rot[:, :, :, half_rot:], k_rot[:, :, :, :half_rot]], axis=-1)
            q_full = np.concatenate([q_rot * cos_n + q_half * sin_n, q_pass], axis=-1)
            k_full = np.concatenate([k_rot * cos_n + k_half * sin_n, k_pass], axis=-1)

            scores = (q_full @ k_full.transpose(0, 1, 3, 2)) * inv_sr
            scores[:, :, mask] = -np.inf
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores)
            w = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx_m = (w @ v).transpose(0, 2, 1, 3).reshape(B_sz, n, d)

        att = ctx_m @ ly["O_eff"].T
        pre = zU @ ly["W_eff"].T + ly["b_eff"]
        act = 0.5 * pre * (1.0 + erf_fp64(pre * inv_s2))
        ffn = act @ ly["A_eff"].T
        c_vec = U @ ly["c_U"]
        if idx == len(layers) - 1:
            c_vec = c_vec + mean_bias_sum
        states = states + ffn + att + c_vec

    return states
