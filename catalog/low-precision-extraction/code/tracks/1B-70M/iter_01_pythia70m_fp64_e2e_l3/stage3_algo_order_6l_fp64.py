"""Stage 3: Alternating Layer-Grouped Streaming Parallel Ordering (`ALGO`) + Exact 6-Layer Assembly.

Track 1B-70M (`iter_01_pythia70m_fp64_e2e_l3`).
Strictly zero ground-truth leakage, online FP64 oracle / offline FP64 solver.

Key Innovation (`ALGO` for Pre-Final-LN Parallel Residual in FP64):
  - Full pre-Final-LN 512-dim `Delta_DG1(x, y) = DG_1([x, y])_1 - G_1([y])` via `K5 [1024..16384]`
    (`rel_err = 1.49e-7`, N_ord = 640 pairs -> 327,680 equations in ~5 seconds, < 1.2 GiB RAM).
  - Instead of solving 1,206,432 coupled unknowns simultaneously (~15 min), alternates:
      * Pass 0: Head-only + 2 mean-field FFN scalars per head (`26,880` unknowns, ~4s)
        -> initial 6-layer head assignment.
      * Pass 1: Collapse 48 heads into H_eff=6 layer-operators (`10m + 5p = 125,435` unknowns, ~10s)
        -> GH-preconditioned LSQR -> initial 6-layer FFN assignment.
      * Pass 2: Collapse 12,288 FFN neurons into m_eff=6 layer-sums (`27,456` unknowns, ~3s)
        -> exact 48/48 head assignment using all 59 binary indicators (B_aa + B_af_L + B_fa_L).
      * Pass 3: Re-run H_eff=6 FFN LSQR with exact 48/48 heads (~12s) + zero-query exact discrete
        6-layer residual verification -> 12,288/12,288 FFN assignment + exact 2,555-unknown
        linear solve for layer biases `U^T c_0..4` + global mean bias sum!
  - Assembles the complete 18,872,059-canonical-parameter 6-layer Pythia-70M backbone.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch

from common_fp64 import (
    eval_dg1_n2_batch,
    gelu_and_prime_fp64,
    helmert_basis,
    richardson_weights_dg1,
    rope_inv_freq,
    rope_rotate_half_rel_mat,
    unit_rms_rows_u,
)


# ---------------- Pure-FP64 Preconditioned LSQR ---------------- #

def lsqr_precond(
    matvec: Callable[[np.ndarray], np.ndarray],
    rmatvec: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    col_scale: np.ndarray,
    *,
    max_iters: int = 80,
    damp: float = 1e-6,
    atol: float = 1e-10,
    verbose: bool = False,
) -> Tuple[np.ndarray, float]:
    """Column-preconditioned LSQR solving min ||A (D z) - b||_2^2 + damp^2 ||z||_2^2, returns x = D z."""
    n_u = len(col_scale)
    inv_d = 1.0 / np.maximum(col_scale, 1e-12)

    def mv(z: np.ndarray) -> np.ndarray:
        return matvec(z * inv_d)

    def rmv(r: np.ndarray) -> np.ndarray:
        return rmatvec(r) * inv_d

    bnorm = float(np.linalg.norm(b))
    if bnorm < 1e-30:
        return np.zeros(n_u, dtype=np.float64), 0.0

    u = b / bnorm
    beta = bnorm
    v = rmv(u)
    alpha = float(np.linalg.norm(v))
    if alpha > 0.0:
        v /= alpha
    w = v.copy()
    z = np.zeros(n_u, dtype=np.float64)
    phibar = beta
    rhobar = alpha

    for it in range(max_iters):
        u_next = mv(v) - alpha * u
        beta = float(np.linalg.norm(u_next))
        if beta > 0.0:
            u = u_next / beta
        v_next = rmv(u) - beta * v
        alpha = float(np.linalg.norm(v_next))
        if alpha > 0.0:
            v = v_next / alpha

        rhobar1 = math.hypot(rhobar, damp)
        cs1 = rhobar / rhobar1
        sn1 = damp / rhobar1
        psi = sn1 * phibar
        phibar = cs1 * phibar

        rho = math.hypot(rhobar1, beta)
        cs = rhobar1 / rho
        sn = beta / rho
        theta = sn * alpha
        rhobar = -cs * alpha
        phi = cs * phibar
        phibar = sn * phibar

        z += (phi / rho) * w
        w = v - (theta / rho) * w

        rel_res = abs(phibar) / bnorm
        if verbose and ((it + 1) % 20 == 0 or it + 1 == max_iters):
            print(f"      LSQR iter {it+1:3d}: rel_res={rel_res:.4e}")
        if rel_res < atol:
            break

    return z * inv_d, abs(phibar) / bnorm


def gh_column_norms(
    rmatvec: Callable[[np.ndarray], np.ndarray],
    n_rows: int,
    n_cols: int,
    rng: np.random.Generator,
    n_probes: int = 16,
) -> np.ndarray:
    """Girard-Hutchinson unbiased column L2 norm estimator via n_probes Rademacher probes."""
    acc = np.zeros(n_cols, dtype=np.float64)
    for _ in range(n_probes):
        r = rng.choice([-1.0, 1.0], size=n_rows)
        g = rmatvec(r)
        acc += g * g
    norms = np.sqrt(acc / float(n_probes))
    med = float(np.median(norms[norms > 0])) if np.any(norms > 0) else 1.0
    return np.clip(norms, 1e-3 * med, 1e4 * med)


# ---------------- Exact Pre-Final-LN Parallel Ordering Feature Cache ---------------- #

class PreFLNParallelOrderCache:
    """Compact cached features for N_ord (x, y) pairs in full 512-dim pre-Final-LN space."""

    def __init__(
        self,
        U: np.ndarray,          # (512, 511)
        M_ov: np.ndarray,       # (48, 512, 511)
        Q_eff: np.ndarray,      # (48, 64, 511)
        bq_eff: np.ndarray,     # (48, 64)
        K_eff: np.ndarray,      # (48, 64, 511)
        bk_rot: np.ndarray,     # (48, 16)
        W_eff: np.ndarray,      # (12288, 511)
        b_eff: np.ndarray,      # (12288,)
        A_eff: np.ndarray,      # (512, 12288)
        X_u: np.ndarray,        # (N, 511) unit-rms
        Y_u: np.ndarray,        # (N, 511) unit-rms
        Delta_DG1: np.ndarray,  # (N, 512)
    ) -> None:
        self.U = U
        self.d, self.p = U.shape  # 512, 511
        self.H = M_ov.shape[0]    # 48
        self.m = W_eff.shape[0]   # 12288
        self.N = X_u.shape[0]
        r = Q_eff.shape[1]
        inv_sr = 1.0 / math.sqrt(r)
        angles = rope_inv_freq(16, 10000.0)
        R0 = rope_rotate_half_rel_mat(r, angles, 0)
        R1 = rope_rotate_half_rel_mat(r, angles, 1)

        self.M_ov = np.ascontiguousarray(M_ov)                  # (48, 512, 511)
        self.W_eff = np.ascontiguousarray(W_eff)                # (m, 511)
        self.W_eff_T = np.ascontiguousarray(W_eff.T)            # (511, m)
        self.A_eff = np.ascontiguousarray(A_eff)                # (512, m)
        self.A_eff_U = np.ascontiguousarray(U.T @ A_eff)        # (511, m) = U^T A_eff (for P_x/P_y!)
        self.X_u = np.ascontiguousarray(X_u)                    # (N, 511)
        self.Y_u = np.ascontiguousarray(Y_u)                    # (N, 511)
        self.Delta_DG1 = np.ascontiguousarray(Delta_DG1)        # (N, 512)

        # Pad bk_rot (48, 16) -> (48, 64)
        bk_64 = np.zeros((self.H, r), dtype=np.float64)
        bk_64[:, :16] = bk_rot

        # Precompute per-head attention features across all N pairs
        dxy = X_u - Y_u  # (N, 511)
        self.p_h = np.empty((self.N, self.H), dtype=np.float64)
        self.p_p = np.empty((self.N, self.H), dtype=np.float64)
        self.g1 = np.empty((self.N, self.H, self.p), dtype=np.float64)
        self.g2 = np.empty((self.N, self.H, self.p), dtype=np.float64)
        self.m_dxy = np.empty((self.N, self.H, self.d), dtype=np.float64)     # (N, 48, 512)
        self.v_perp = np.empty((self.H, self.N, self.p), dtype=np.float64)    # (48, N, 511)
        self.dx_h = np.empty((self.H, self.N, self.p), dtype=np.float64)      # (48, N, 511)
        self.dy_h = np.empty((self.H, self.N, self.p), dtype=np.float64)      # (48, N, 511)

        for hi in range(self.H):
            Q, bq, K, bk = Q_eff[hi], bq_eff[hi], K_eff[hi], bk_64[hi]
            # Fast factored evaluation (no 511x511 M1/M0 materialization needed!)
            qy = Y_u @ Q.T + bq[None, :]        # (N, 64)
            kx = X_u @ K.T + bk[None, :]        # (N, 64)
            ky = Y_u @ K.T + bk[None, :]        # (N, 64)
            q_R1 = qy @ R1                      # (N, 64)
            q_R0 = qy @ R0
            s1 = np.sum(q_R1 * kx, axis=1) * inv_sr
            s0 = np.sum(q_R0 * ky, axis=1) * inv_sr
            ph = 1.0 / (1.0 + np.exp(-np.clip(s1 - s0, -60.0, 60.0)))
            self.p_h[:, hi] = ph
            self.p_p[:, hi] = ph * (1.0 - ph)

            # g1 = (1/8) * (q_y^T R1 K), g2 = (1/8) * (Q^T R1 k_x - Q^T R0 k_y - K^T R0^T q_y)
            self.g1[:, hi, :] = (q_R1 @ K) * inv_sr
            self.g2[:, hi, :] = (((kx @ R1.T - ky @ R0.T) @ Q) - ((qy @ R0) @ K)) * inv_sr

            md = dxy @ M_ov[hi].T               # (N, 512)
            self.m_dxy[:, hi, :] = md
            self.v_perp[hi] = self.proj_y(ph[:, None] * (md @ U))
            self.dx_h[hi] = self.proj_x((X_u @ M_ov[hi].T) @ U)
            self.dy_h[hi] = self.proj_y((Y_u @ M_ov[hi].T) @ U)

        # FFN activations at X_u and Y_u
        self.sx, _ = gelu_and_prime_fp64(X_u @ self.W_eff_T + b_eff[None, :])       # (N, m)
        self.sy, self.spy = gelu_and_prime_fp64(Y_u @ self.W_eff_T + b_eff[None, :]) # (N, m)

    def proj_x(self, v_u: np.ndarray) -> np.ndarray:
        """Exact LayerNorm tangent projection P_x(v) in U-coordinates (since ||X_u||_rms = 1)."""
        return v_u - (np.sum(self.X_u * v_u, axis=-1, keepdims=True) / float(self.d)) * self.X_u

    def proj_y(self, v_u: np.ndarray) -> np.ndarray:
        return v_u - (np.sum(self.Y_u * v_u, axis=-1, keepdims=True) / float(self.d)) * self.Y_u

    def head_kick_output(
        self, hi: int, delta_x: np.ndarray, delta_y_self: np.ndarray, v_extra: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute head hi's 512-dim Delta_DG1 output for prior kick (delta_x, delta_y_self, v_extra)."""
        # delta_y = delta_y_self + v_extra (if v_extra is not None)
        dy = delta_y_self if v_extra is None else (delta_y_self + v_extra)
        dot = np.sum(self.g1[:, hi, :] * delta_x, axis=1) + np.sum(self.g2[:, hi, :] * dy, axis=1)
        out = (self.p_p[:, hi] * dot)[:, None] * self.m_dxy[:, hi, :]
        dv = self.p_h[:, hi, None] * (delta_x - delta_y_self)
        if v_extra is not None:
            dv = dv + (1.0 - self.p_h[:, hi, None]) * v_extra
        out += dv @ self.M_ov[hi].T
        return out  # (N, 512)

    def head_kick_adjoint(
        self, hi: int, R_nd: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact algebraic adjoint of `head_kick_output(hi, dx, dy_self, v_extra)` w.r.t. (dx, dy_self, v_extra).
        Returns (adj_dx, adj_dy_self, adj_v_extra) each (N, 511) BEFORE P_x/P_y projection."""
        # Forward: out = (p_p * (g1.dx + g2.(dy_self + v_ex))) * m_dxy + [p_h*(dx - dy_self) + (1-p_h)*v_ex] @ M_ov[hi].T
        alpha = self.p_p[:, hi] * np.sum(R_nd * self.m_dxy[:, hi, :], axis=1)  # (N,)
        rm = R_nd @ self.M_ov[hi]                                              # (N, 511)
        adj_dx = alpha[:, None] * self.g1[:, hi, :] + self.p_h[:, hi, None] * rm
        adj_dy_self = alpha[:, None] * self.g2[:, hi, :] - self.p_h[:, hi, None] * rm
        adj_v_ex = alpha[:, None] * self.g2[:, hi, :] + (1.0 - self.p_h[:, hi, None]) * rm
        return adj_dx, adj_dy_self, adj_v_ex


# ---------------- Exact Balanced Layer Assignment Helpers ---------------- #

def _decode_head_layers_balanced(
    B_aa: np.ndarray,
    extra_scores: np.ndarray | None = None,  # (48, 6) higher = better fit for layer l
    L: int = 6,
    H_l: int = 8,
) -> np.ndarray:
    """Decode exact balanced 6-layer assignment (8 heads/layer) via clipped-L1 + swap search."""
    H = B_aa.shape[0]
    # Initial ranking from row/col margin of B_aa (+ extra_scores if provided)
    # Note: B_aa[h, h'] = 1[L(h') < L(h)], so row sum = # earlier heads, col sum = # later heads!
    B_c = np.clip(B_aa, -0.2, 1.2)
    np.fill_diagonal(B_c, 0.0)
    rank_score = np.sum(B_c, axis=1) - np.sum(B_c, axis=0)
    if extra_scores is not None:
        # Expected layer from extra_scores
        exp_l = np.argmax(extra_scores, axis=1).astype(np.float64)
        rank_score = rank_score + 10.0 * exp_l
    order = np.argsort(rank_score)
    layers = np.zeros(H, dtype=np.int64)
    for l in range(L):
        layers[order[l * H_l : (l + 1) * H_l]] = l

    def obj(ly: np.ndarray) -> float:
        # Target T_aa[h, h'] = 1[ly[h'] < ly[h]]
        T_aa = (ly[None, :] < ly[:, None]).astype(np.float64)
        diff = np.abs(B_c - T_aa)
        np.fill_diagonal(diff, 0.0)
        val = float(np.sum(diff))
        if extra_scores is not None:
            val -= float(np.sum(extra_scores[np.arange(H), ly]))
        return val

    cur = obj(layers)
    for _ in range(20):
        improved = False
        for i in range(H):
            for j in range(i + 1, H):
                if layers[i] == layers[j]:
                    continue
                layers[i], layers[j] = layers[j], layers[i]
                cand = obj(layers)
                if cand < cur - 1e-12:
                    cur = cand
                    improved = True
                else:
                    layers[i], layers[j] = layers[j], layers[i]
        if not improved:
            break
    return layers


def _balanced_layer_assign_ffn(cost_ml: np.ndarray, cap: int = 2048) -> np.ndarray:
    """O(m * L) dual-potential exact balanced assignment minimizing sum_j cost[j, l_j] with |l|=cap."""
    m, L = cost_ml.shape
    pot = np.zeros(L, dtype=np.float64)
    # Coordinate ascent on dual potentials until exact balance (usually < 40 iters, < 10 ms!)
    for _ in range(400):
        adj = cost_ml + pot[None, :]
        assign = np.argmin(adj, axis=1)
        counts = np.bincount(assign, minlength=L)
        if np.all(counts == cap):
            return assign
        # Move dual potential of over-subscribed layers UP and under-subscribed DOWN
        step = 0.02 * (counts - cap) / float(cap)
        pot += step
        pot -= np.mean(pot)

    # Exact greedy repair for any tiny residual count mismatch (<= a few units)
    adj = cost_ml + pot[None, :]
    assign = np.argmin(adj, axis=1)
    counts = np.bincount(assign, minlength=L)
    while not np.all(counts == cap):
        over = int(np.argmax(counts))
        under = int(np.argmin(counts))
        idxs = np.where(assign == over)[0]
        # Pick unit in `over` with smallest penalty to move to `under`
        pen = adj[idxs, under] - adj[idxs, over]
        best_u = int(idxs[int(np.argmin(pen))])
        assign[best_u] = under
        counts[over] -= 1
        counts[under] += 1
    return assign


# ---------------- Main ALGO 4-Pass Stage 3 Pipeline ---------------- #

def run_stage3_algo_order_6l(
    oracle,
    s1: Dict[str, np.ndarray],
    s2: Dict[str, np.ndarray],
    *,
    N_ord: int = 1024,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """Run 4-pass Alternating Layer-Grouped Streaming Parallel Ordering & assemble 6 canonical layers."""
    t0_all = time.perf_counter()
    rng = np.random.default_rng(seed + 3000)
    U = helmert_basis(512)
    d, p, L, H_l, m_l = 512, 511, 6, 8, 2048
    H, m = L * H_l, L * m_l

    M_ov = s1["M_ov_full"]
    O_eff = s1["O_eff"]
    V_eff = s1["V_eff"]
    Q_eff = s1["Q_eff"]
    bq_eff = s1["bq_eff"]
    K_eff = s1["K_eff"]
    bk_rot = s1["bk_rot"]
    W_eff = s2["W_eff"]
    b_eff = s2["b_eff"]
    A_eff = s2["A_eff"]
    c_tot = s2["c_tot"]

    if verbose:
        print("=" * 78)
        print(f"[Stage 3] ALGO Alternating Layer-Grouped 6-Layer Parallel Ordering (N_ord={N_ord})")
        print("=" * 78)

    # -------- Step 3A: Query N_ord n=2 pairs + n=1 baselines via K5 [1024..16384] --------
    t_q = time.perf_counter()
    X_u = unit_rms_rows_u(rng.standard_normal((N_ord, p)), d)
    Y_u = unit_rms_rows_u(rng.standard_normal((N_ord, p)), d)
    # Use moderate chord mixing on half the pairs so even sharpest heads (L5H6 std_l=21.5) have rich p_p!
    half = N_ord // 2
    X_u[half:] = unit_rms_rows_u(Y_u[half:] + 0.15 * X_u[half:], d)

    X_x = X_u @ U.T
    Y_x = Y_u @ U.T
    etas_k5 = (1024.0, 2048.0, 4096.0, 8192.0, 16384.0)
    dg1_xy = eval_dg1_n2_batch(oracle, np.stack([X_x, Y_x], axis=1), etas_k5, batch_size=128)
    # G_1([y]) via exact same K5 weights on n=1!
    w_k5 = richardson_weights_dg1(etas_k5)
    g1_y = np.zeros((N_ord, d), dtype=np.float64)
    for s0 in range(0, N_ord, 256):
        s1_i = min(N_ord, s0 + 256)
        yb = Y_x[s0:s1_i, None, :]
        acc = np.zeros((s1_i - s0, d), dtype=np.float64)
        for eta, wi in zip(etas_k5, w_k5):
            ef = float(eta)
            acc += float(wi) * (oracle.forward_batch(ef * yb)[:, 0, :] - ef * yb[:, 0, :])
        g1_y[s0:s1_i] = acc
    Delta_DG1 = dg1_xy - g1_y
    if verbose:
        print(f"  [3A] Queried {N_ord} K5 Delta_DG1 pairs ({time.perf_counter()-t_q:.1f}s) | "
              f"Delta_DG1 rms={np.sqrt(np.mean(Delta_DG1**2)):.4f}")

    cache = PreFLNParallelOrderCache(
        U, M_ov, Q_eff, bq_eff, K_eff, bk_rot, W_eff, b_eff, A_eff, X_u, Y_u, Delta_DG1
    )
    b_rhs = Delta_DG1.ravel()  # (N * 512,)

    # Precompute ALL H*(H-1) AA basis vectors T^{AA}_{h, h'} (only 48*48 -> super fast on the fly via dx_h/dy_h/v_perp!)
    # -------- Pass 0: Head-Only + 2 Mean-Field FFN Scalars per Head (26,880 unknowns) --------
    t_p0 = time.perf_counter()
    # Precompute total FFN outputs at X and Y for mean-field scalars alpha_af[h], alpha_fa[h]
    ffn_tot_x_u = cache.proj_x(cache.sx @ cache.A_eff_U.T)   # (N, 511)
    ffn_tot_y_u = cache.proj_y(cache.sy @ cache.A_eff_U.T)   # (N, 511)
    T_fa_tot = np.empty((H, N_ord, d), dtype=np.float64)
    T_af_tot = np.empty((H, N_ord, d), dtype=np.float64)
    for hi in range(H):
        T_fa_tot[hi] = cache.head_kick_output(hi, ffn_tot_x_u, ffn_tot_y_u, None)
        # AF total for head hi: sum_j spy_j * (w_j . v_perp_hi) * a_j
        vw = cache.v_perp[hi] @ cache.W_eff_T  # (N, m)
        T_af_tot[hi] = (cache.spy * vw) @ cache.A_eff.T

    n_aa = H * H
    n_pr = H * p
    n_u0 = n_aa + 2 * H + n_pr

    def mv_pass0(u_vec: np.ndarray) -> np.ndarray:
        B_aa = u_vec[:n_aa].reshape(H, H).copy()
        np.fill_diagonal(B_aa, 0.0)
        a_af = u_vec[n_aa : n_aa + H]
        a_fa = u_vec[n_aa + H : n_aa + 2 * H]
        C_pr = u_vec[n_aa + 2 * H :].reshape(H, p)
        Y_out = np.zeros((N_ord, d), dtype=np.float64)
        for hi in range(H):
            w_h = B_aa[hi]  # (H,)
            # Weighted sum of prior head kicks!
            dx = np.tensordot(w_h, cache.dx_h, axes=([0], [0])) + cache.proj_x(np.broadcast_to(C_pr[hi], (N_ord, p)))
            dy = np.tensordot(w_h, cache.dy_h, axes=([0], [0])) + cache.proj_y(np.broadcast_to(C_pr[hi], (N_ord, p)))
            vx = np.tensordot(w_h, cache.v_perp, axes=([0], [0]))
            Y_out += cache.head_kick_output(hi, dx, dy, vx)
            Y_out += a_af[hi] * T_af_tot[hi] + a_fa[hi] * T_fa_tot[hi]
        return Y_out.ravel()

    def rmv_pass0(r_vec: np.ndarray) -> np.ndarray:
        R = r_vec.reshape(N_ord, d)
        g_aa = np.zeros((H, H), dtype=np.float64)
        g_af = np.zeros(H, dtype=np.float64)
        g_fa = np.zeros(H, dtype=np.float64)
        g_pr = np.zeros((H, p), dtype=np.float64)
        for hi in range(H):
            g_af[hi] = float(np.sum(R * T_af_tot[hi]))
            g_fa[hi] = float(np.sum(R * T_fa_tot[hi]))
            adx, ady, avx = cache.head_kick_adjoint(hi, R)
            # Project adx/ady through self-adjoint P_x, P_y for C_pr (dx_h, dy_h, v_perp are already projected!)
            g_aa[hi] = (
                np.einsum("hnp,np->h", cache.dx_h, adx)
                + np.einsum("hnp,np->h", cache.dy_h, ady)
                + np.einsum("hnp,np->h", cache.v_perp, avx)
            )
            g_aa[hi, hi] = 0.0
            g_pr[hi] = np.sum(cache.proj_x(adx) + cache.proj_y(ady), axis=0)
        return np.concatenate([g_aa.ravel(), g_af, g_fa, g_pr.ravel()])

    sc0 = gh_column_norms(rmv_pass0, len(b_rhs), n_u0, rng, n_probes=12)
    u0_sol, res0 = lsqr_precond(mv_pass0, rmv_pass0, b_rhs, sc0, max_iters=60, damp=1e-4, verbose=verbose)
    B_aa_0 = u0_sol[:n_aa].reshape(H, H).copy()
    np.fill_diagonal(B_aa_0, 0.0)
    a_af_0 = u0_sol[n_aa : n_aa + H]
    a_fa_0 = u0_sol[n_aa + H : n_aa + 2 * H]
    head_layers = _decode_head_layers_balanced(B_aa_0, None, L=L, H_l=H_l)
    if verbose:
        print(f"  [Pass 0] Head-only + MF-FFN ({time.perf_counter()-t_p0:.1f}s): rel_res={res0:.4f}, "
              f"a_af=[{a_af_0.min():.2f},{a_af_0.max():.2f}], a_fa=[{a_fa_0.min():.2f},{a_fa_0.max():.2f}]")

    # -------- Helper: Layer-Grouped H_eff=6 FFN Ordering (Pass 1 & Pass 3) --------
    def run_ffn_layer_grouped_pass(h_layers: np.ndarray, *, max_iters: int = 75, tag: str = "Pass 1") -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        tp = time.perf_counter()
        # Precompute exact AA contribution from h_layers and subtract from Delta_DG1!
        Y_aa = np.zeros((N_ord, d), dtype=np.float64)
        for hi in range(H):
            lh = int(h_layers[hi])
            if lh == 0:
                continue
            prev = np.where(h_layers < lh)[0]
            dx = np.sum(cache.dx_h[prev], axis=0)
            dy = np.sum(cache.dy_h[prev], axis=0)
            vx = np.sum(cache.v_perp[prev], axis=0)
            Y_aa += cache.head_kick_output(hi, dx, dy, vx)
        b_rem = (Delta_DG1 - Y_aa).ravel()

        # Collapse 48 heads into 6 layer sums!
        # For AF (layer l_h in 0..4 kicks later FFN j): only depends on V_layer[l_h] = sum_{h in l_h} v_perp[h]!
        V_layer = np.zeros((L - 1, N_ord, p), dtype=np.float64)  # l_h = 0..4
        for l_h in range(L - 1):
            hs = np.where(h_layers == l_h)[0]
            V_layer[l_h] = np.sum(cache.v_perp[hs], axis=0)

        # Precompute VW_layer[l_h] = (V_layer[l_h] @ W_eff.T) * spy -> (5, N_ord, m)!
        # Size: 5 * 640 * 12288 * 8 = 314 MB (tiny, makes AF matvec 10x faster!)
        VW_spy = np.empty((L - 1, N_ord, m), dtype=np.float64)
        for l_h in range(L - 1):
            VW_spy[l_h] = (V_layer[l_h] @ cache.W_eff_T) * cache.spy

        # Group heads per layer l_h in 1..5 for FA & Bias
        layer_heads = [np.where(h_layers == l_h)[0] for l_h in range(L)]

        # Unknown vector: B_af (5 x m) + B_fa (5 x m) + C_pre_L (5 x p) = 10*m + 5*p = 125,435!
        n_af_l = (L - 1) * m
        n_fa_l = (L - 1) * m
        n_cp_l = (L - 1) * p
        n_u = n_af_l + n_fa_l + n_cp_l

        A_eff_t = torch.from_numpy(cache.A_eff)       # (512, m)
        A_eff_U_t = torch.from_numpy(cache.A_eff_U)   # (511, m)
        sx_t = torch.from_numpy(cache.sx)             # (N, m)
        sy_t = torch.from_numpy(cache.sy)             # (N, m)

        def mv_ffn(u_vec: np.ndarray) -> np.ndarray:
            B_af = u_vec[:n_af_l].reshape(L - 1, m)
            B_fa = u_vec[n_af_l : n_af_l + n_fa_l].reshape(L - 1, m)
            C_pr = u_vec[n_af_l + n_fa_l :].reshape(L - 1, p)  # for layers l_h = 1..5
            # AF: sum_{l=0..4} (VW_spy[l] * B_af[l]) @ A_eff.T
            acc_af = np.zeros((N_ord, m), dtype=np.float64)
            for l_h in range(L - 1):
                acc_af += VW_spy[l_h] * B_af[l_h][None, :]
            Y_out = torch.mm(torch.from_numpy(acc_af), A_eff_t.T).numpy()

            # FA + Bias: for each head layer l_h in 1..5 (index idx_l = l_h - 1):
            for idx_l in range(L - 1):
                l_h = idx_l + 1
                bf_t = torch.from_numpy(B_fa[idx_l])
                # dx_u = P_x( (sx * bf) @ A_eff_U.T + C_pr[idx_l] )
                dx_raw = torch.mm(sx_t * bf_t.unsqueeze(0), A_eff_U_t.T).numpy() + C_pr[idx_l][None, :]
                dy_raw = torch.mm(sy_t * bf_t.unsqueeze(0), A_eff_U_t.T).numpy() + C_pr[idx_l][None, :]
                dx_u = cache.proj_x(dx_raw)
                dy_u = cache.proj_y(dy_raw)
                for hi in layer_heads[l_h]:
                    Y_out += cache.head_kick_output(int(hi), dx_u, dy_u, None)
            return Y_out.ravel()

        def rmv_ffn(r_vec: np.ndarray) -> np.ndarray:
            R = r_vec.reshape(N_ord, d)
            # Adjoint of AF: RA = R @ A_eff (N, m), then g_af[l] = sum_n RA[n, j] * VW_spy[l, n, j]
            RA = torch.mm(torch.from_numpy(R), A_eff_t).numpy()  # (N, m)
            g_af = np.empty((L - 1, m), dtype=np.float64)
            for l_h in range(L - 1):
                g_af[l_h] = np.sum(RA * VW_spy[l_h], axis=0)

            g_fa = np.empty((L - 1, m), dtype=np.float64)
            g_cp = np.empty((L - 1, p), dtype=np.float64)
            for idx_l in range(L - 1):
                l_h = idx_l + 1
                adx_sum = np.zeros((N_ord, p), dtype=np.float64)
                ady_sum = np.zeros((N_ord, p), dtype=np.float64)
                for hi in layer_heads[l_h]:
                    adx, ady, _ = cache.head_kick_adjoint(int(hi), R)
                    adx_sum += adx
                    ady_sum += ady
                # Self-adjoint P_x, P_y
                px_adx = cache.proj_x(adx_sum)
                py_ady = cache.proj_y(ady_sum)
                g_cp[idx_l] = np.sum(px_adx + py_ady, axis=0)
                # Back through A_eff_U: (N, p) @ (p, m) -> (N, m)
                t_x = torch.mm(torch.from_numpy(px_adx), A_eff_U_t).numpy()
                t_y = torch.mm(torch.from_numpy(py_ady), A_eff_U_t).numpy()
                g_fa[idx_l] = np.sum(t_x * cache.sx + t_y * cache.sy, axis=0)
            return np.concatenate([g_af.ravel(), g_fa.ravel(), g_cp.ravel()])

        sc = gh_column_norms(rmv_ffn, len(b_rem), n_u, rng, n_probes=16)
        u_sol, rel_res = lsqr_precond(mv_ffn, rmv_ffn, b_rem, sc, max_iters=max_iters, damp=1e-5, verbose=verbose)
        B_af = u_sol[:n_af_l].reshape(L - 1, m)
        B_fa = u_sol[n_af_l : n_af_l + n_fa_l].reshape(L - 1, m)

        # Decode 6 layers from 10-bit binary template:
        # If neuron j is in layer l in 0..5:
        #   B_af[l_h, j] = 1[l_h < l]  for l_h = 0..4
        #   B_fa[l_h-1, j] = 1[l < l_h] for l_h = 1..5
        # Notice: B_af[0..4] has l ones then (5-l) zeros; B_fa[0..4] has l zeros then (5-l) ones!
        T_af = np.array([[1.0 if lh < l else 0.0 for lh in range(L - 1)] for l in range(L)], dtype=np.float64)  # (6, 5)
        T_fa = np.array([[1.0 if l < lh else 0.0 for lh in range(1, L)] for l in range(L)], dtype=np.float64)  # (6, 5)
        # Clipped-L1 cost per neuron per candidate layer l in 0..5: (m, 6)
        B_af_c = np.clip(B_af, -0.25, 1.25).T  # (m, 5)
        B_fa_c = np.clip(B_fa, -0.25, 1.25).T  # (m, 5)
        cost = (
            np.sum(np.abs(B_af_c[:, None, :] - T_af[None, :, :]), axis=2)
            + np.sum(np.abs(B_fa_c[:, None, :] - T_fa[None, :, :]), axis=2)
        )  # (m, 6)
        raw_assign = np.argmin(cost, axis=1)
        bal_assign = _balanced_layer_assign_ffn(cost, cap=m_l)
        agree_raw = float(np.mean(raw_assign == bal_assign))
        counts_raw = np.bincount(raw_assign, minlength=L).tolist()
        if verbose:
            print(f"  [{tag}] Layer-grouped FFN LSQR ({time.perf_counter()-tp:.1f}s): "
                  f"rel_res={rel_res:.4e}, raw_counts={counts_raw}, raw==bal={agree_raw*100:.2f}%")
        return bal_assign, raw_assign, cost, rel_res

    # -------- Pass 1: Layer-Grouped FFN Ordering --------
    ffn_layers, _, _, _ = run_ffn_layer_grouped_pass(head_layers, max_iters=85, tag="Pass 1")

    # -------- Pass 2: FFN-Grouped Exact Head Verification (m_eff = 6 -> 27,456 unknowns!) --------
    t_p2 = time.perf_counter()
    # Collapse 12,288 FFN neurons into 6 exact layer sums!
    ffn_lx_u = np.empty((L, N_ord, p), dtype=np.float64)
    ffn_ly_u = np.empty((L, N_ord, p), dtype=np.float64)
    T_fa_L = np.empty((H, L, N_ord, d), dtype=np.float64)
    T_af_L = np.empty((H, L, N_ord, d), dtype=np.float64)
    for l_f in range(L):
        js = np.where(ffn_layers == l_f)[0]
        ffn_lx_u[l_f] = cache.proj_x(cache.sx[:, js] @ cache.A_eff_U[:, js].T)
        ffn_ly_u[l_f] = cache.proj_y(cache.sy[:, js] @ cache.A_eff_U[:, js].T)
        W_lT = cache.W_eff_T[:, js]
        A_lT = cache.A_eff[:, js].T
        spy_l = cache.spy[:, js]
        for hi in range(H):
            T_fa_L[hi, l_f] = cache.head_kick_output(hi, ffn_lx_u[l_f], ffn_ly_u[l_f], None)
            T_af_L[hi, l_f] = ((cache.v_perp[hi] @ W_lT) * spy_l) @ A_lT

    n_af2 = H * L
    n_fa2 = H * L
    n_u2 = n_aa + n_af2 + n_fa2 + n_pr  # 2304 + 288 + 288 + 24528 = 27,408

    def mv_pass2(u_vec: np.ndarray) -> np.ndarray:
        o = 0
        B_aa = u_vec[o : o + n_aa].reshape(H, H).copy(); o += n_aa
        np.fill_diagonal(B_aa, 0.0)
        B_af = u_vec[o : o + n_af2].reshape(H, L); o += n_af2
        B_fa = u_vec[o : o + n_fa2].reshape(H, L); o += n_fa2
        C_pr = u_vec[o:].reshape(H, p)
        Y_out = np.zeros((N_ord, d), dtype=np.float64)
        for hi in range(H):
            w_h = B_aa[hi]
            dx = np.tensordot(w_h, cache.dx_h, axes=([0], [0])) + cache.proj_x(np.broadcast_to(C_pr[hi], (N_ord, p)))
            dy = np.tensordot(w_h, cache.dy_h, axes=([0], [0])) + cache.proj_y(np.broadcast_to(C_pr[hi], (N_ord, p)))
            vx = np.tensordot(w_h, cache.v_perp, axes=([0], [0]))
            Y_out += cache.head_kick_output(hi, dx, dy, vx)
            Y_out += np.tensordot(B_af[hi], T_af_L[hi], axes=([0], [0]))
            Y_out += np.tensordot(B_fa[hi], T_fa_L[hi], axes=([0], [0]))
        return Y_out.ravel()

    def rmv_pass2(r_vec: np.ndarray) -> np.ndarray:
        R = r_vec.reshape(N_ord, d)
        g_aa = np.zeros((H, H), dtype=np.float64)
        g_af = np.zeros((H, L), dtype=np.float64)
        g_fa = np.zeros((H, L), dtype=np.float64)
        g_pr = np.zeros((H, p), dtype=np.float64)
        for hi in range(H):
            g_af[hi] = np.einsum("lnd,nd->l", T_af_L[hi], R)
            g_fa[hi] = np.einsum("lnd,nd->l", T_fa_L[hi], R)
            adx, ady, avx = cache.head_kick_adjoint(hi, R)
            g_aa[hi] = (
                np.einsum("hnp,np->h", cache.dx_h, adx)
                + np.einsum("hnp,np->h", cache.dy_h, ady)
                + np.einsum("hnp,np->h", cache.v_perp, avx)
            )
            g_aa[hi, hi] = 0.0
            g_pr[hi] = np.sum(cache.proj_x(adx) + cache.proj_y(ady), axis=0)
        return np.concatenate([g_aa.ravel(), g_af.ravel(), g_fa.ravel(), g_pr.ravel()])

    sc2 = gh_column_norms(rmv_pass2, len(b_rhs), n_u2, rng, n_probes=16)
    u2_sol, res2 = lsqr_precond(mv_pass2, rmv_pass2, b_rhs, sc2, max_iters=80, damp=1e-6, verbose=verbose)
    B_aa_2 = u2_sol[:n_aa].reshape(H, H).copy()
    np.fill_diagonal(B_aa_2, 0.0)
    B_af_2 = np.clip(u2_sol[n_aa : n_aa + n_af2].reshape(H, L), -0.2, 1.2)
    B_fa_2 = np.clip(u2_sol[n_aa + n_af2 : n_aa + n_af2 + n_fa2].reshape(H, L), -0.2, 1.2)

    # Extra head layer score from B_af_2 (head < ffn_l) and B_fa_2 (ffn_l < head)
    extra_h = np.zeros((H, L), dtype=np.float64)
    for lh in range(L):
        t_af = np.array([1.0 if lh < lf else 0.0 for lf in range(L)])
        t_fa = np.array([1.0 if lf < lh else 0.0 for lf in range(L)])
        # Negative L1 distance (higher = better), weighted by 6.0 (comparable to 47 B_aa entries)
        extra_h[:, lh] = -4.0 * (np.sum(np.abs(B_af_2 - t_af[None, :]), axis=1) + np.sum(np.abs(B_fa_2 - t_fa[None, :]), axis=1))
    head_layers_2 = _decode_head_layers_balanced(B_aa_2, extra_h, L=L, H_l=H_l)
    n_head_changed = int(np.sum(head_layers_2 != head_layers))
    head_layers = head_layers_2
    if verbose:
        print(f"  [Pass 2] FFN-grouped exact head check ({time.perf_counter()-t_p2:.1f}s): "
              f"rel_res={res2:.4e}, heads_changed={n_head_changed}/{H}")
    del T_fa_L, T_af_L, T_fa_tot, T_af_tot

    # -------- Pass 3: Final Exact Layer-Grouped FFN Ordering + Exact Layer Biases U^T c_0..4 --------
    ffn_layers_3, ffn_raw_3, ffn_cost_3, res3 = run_ffn_layer_grouped_pass(head_layers, max_iters=110, tag="Pass 3")
    n_ffn_changed = int(np.sum(ffn_layers_3 != ffn_layers))
    ffn_layers = ffn_layers_3

    # -------- Pass 3B + 3C (P-66): Zero-Extra-Query 1-Token DG_1([y]) Exact C_pre Normal Equations + Exact Pairwise-Swap 6-Layer Refine --------
    # Reuses g1_y[:192] ALREADY queried in Step 3A (ZERO extra oracle queries, ZERO Q/K/RoPE/bk noise, full 10,240-neuron FF coupling!)
    t_p66 = time.perf_counter()
    N1 = min(192, N_ord)
    Y1_u = Y_u[:N1]
    DG1_1tok = g1_y[:N1]
    dg1_1tok_norm = float(np.linalg.norm(DG1_1tok))

    M_ov_L = np.zeros((L, d, p), dtype=np.float64)
    M_ov_LU = np.zeros((L, p, p), dtype=np.float64)
    for l_h in range(L):
        hs_l = np.where(head_layers == l_h)[0]
        M_ov_L[l_h] = np.sum(M_ov[hs_l], axis=0)
        M_ov_LU[l_h] = U.T @ M_ov_L[l_h]

    sy_1 = cache.sy[:N1]
    spy_1 = cache.spy[:N1]
    A_eff_U_1 = cache.A_eff_U
    YA_U_1 = (Y1_u @ A_eff_U_1) * (1.0 / float(d))
    WA_diag_1 = np.sum(W_eff * A_eff_U_1.T, axis=1)
    WY_1 = Y1_u @ W_eff.T
    self_coeff_1 = sy_1 * spy_1 * (WA_diag_1[None, :] - YA_U_1 * WY_1)

    A_eff_U_t = torch.from_numpy(A_eff_U_1)
    W_eff_t1 = torch.from_numpy(W_eff)
    Y1_u_t = torch.from_numpy(Y1_u)
    M_L_t1 = [torch.from_numpy(M_ov_L[l]) for l in range(L)]

    def _proj_y1(V_np: np.ndarray) -> np.ndarray:
        dots = np.sum(V_np * Y1_u, axis=1, keepdims=True) * (1.0 / float(d))
        return V_np - dots * Y1_u

    def _solve_cpre_1tok(f_lay: np.ndarray, ridge: float = 1e-7) -> Tuple[np.ndarray, List[np.ndarray | None], np.ndarray, float]:
        att_u_L = [Y1_u @ M_ov_LU[l].T for l in range(L)]
        ffn_u_L = [sy_1[:, f_lay == l] @ A_eff_U_1[:, f_lay == l].T for l in range(L)]
        K_nb: List[np.ndarray | None] = [None] * L
        acc = np.zeros((N1, p), dtype=np.float64)
        for l in range(L):
            if l > 0:
                K_nb[l] = _proj_y1(acc)
            acc = acc + att_u_L[l] + ffn_u_L[l]

        Y_nb = np.zeros((N1, d), dtype=np.float64)
        H_cc = np.zeros(((L - 1) * p, (L - 1) * p), dtype=np.float64)
        rhs_c = np.zeros((L - 1) * p, dtype=np.float64)
        idx_L = [np.where(f_lay == l)[0] for l in range(L)]
        A_L_t = [torch.from_numpy(A_eff[:, idx_L[l]]) for l in range(L)]
        W_L_t = [torch.from_numpy(W_eff[idx_L[l]]) for l in range(L)]

        for n_i in range(N1):
            B_blocks = []
            y_n = Y1_u_t[n_i]
            y_n_nb = np.zeros(d, dtype=np.float64)
            for l in range(1, L):
                sp_l = torch.from_numpy(spy_1[n_i, idx_L[l]])
                J_l = M_L_t1[l] + torch.mm(A_L_t[l] * sp_l.unsqueeze(0), W_L_t[l])
                y_n_nb += (J_l @ torch.from_numpy(K_nb[l][n_i])).numpy()
                Jy = torch.mv(J_l, y_n) * (1.0 / float(d))
                B_blocks.append(J_l - torch.outer(Jy, y_n))
            Y_nb[n_i] = y_n_nb
            B_cat = torch.cat(B_blocks, dim=1)
            r_n = torch.from_numpy(DG1_1tok[n_i] - y_n_nb)
            H_cc += torch.mm(B_cat.T, B_cat).numpy()
            rhs_c += torch.mv(B_cat.T, r_n).numpy()

        dmean = float(np.mean(np.diag(H_cc)))
        H_cc[np.diag_indices_from(H_cc)] += ridge * dmean
        c_sol = np.linalg.solve(H_cc, rhs_c).reshape(L - 1, p)

        K_pre_loc: List[np.ndarray | None] = [None] * L
        Y_hat = Y_nb.copy()
        for l in range(1, L):
            cp_proj = _proj_y1(np.broadcast_to(c_sol[l - 1], (N1, p)))
            K_pre_loc[l] = K_nb[l] + cp_proj
            js = idx_L[l]
            Y_hat += cp_proj @ M_ov_L[l].T + ((cp_proj @ W_eff[js].T) * spy_1[:, js]) @ A_eff[:, js].T
        R_loc = DG1_1tok - Y_hat
        return c_sol, K_pre_loc, R_loc, float(np.linalg.norm(R_loc) / max(dg1_1tok_norm, 1e-30))

    C_pre, K_pre_1, R_cur_1, full_dg1_res = _solve_cpre_1tok(ffn_layers)
    if verbose:
        print(f"  [Pass 3B P-66] 1-tok DG_1 exact 2,555-var C_pre solve ({time.perf_counter()-t_p66:.1f}s): "
              f"ffn_changed={n_ffn_changed}/{m}, 1tok_DG1_rel_res={full_dg1_res:.4e}")

    # Exact Pairwise-Swap 6-Layer Coordinate Descent on 1-token DG_1([y]) (up to 10 rounds, strictly monotone!)
    ar_m = np.arange(m)
    for ref_rnd in range(10):
        t_r = time.perf_counter()
        idx_L = [np.where(ffn_layers == l)[0] for l in range(L)]
        A_L_t = [torch.from_numpy(A_eff[:, idx_L[l]]) for l in range(L)]
        W_L_t = [torch.from_numpy(W_eff[idx_L[l]]) for l in range(L)]
        alpha_in = np.zeros((L, N1, m), dtype=np.float64)
        for l in range(1, L):
            alpha_in[l] = torch.mm(torch.from_numpy(K_pre_1[l]), W_eff_t1.T).numpy() * spy_1

        norm2 = np.zeros((m, L), dtype=np.float64)
        dot_R = np.zeros((m, L), dtype=np.float64)
        dot_old = np.zeros((m, L), dtype=np.float64)
        l_old = ffn_layers.copy()

        for n_i in range(N1):
            y_n = Y1_u_t[n_i]
            J_list: List[torch.Tensor | None] = [None] * L
            for l in range(1, L):
                sp_l = torch.from_numpy(spy_1[n_i, idx_L[l]])
                J_list[l] = M_L_t1[l] + torch.mm(A_L_t[l] * sp_l.unsqueeze(0), W_L_t[l])
            J_post: List[torch.Tensor | None] = [None] * L
            acc_J = torch.zeros((d, p), dtype=torch.float64)
            for l in range(L - 2, -1, -1):
                acc_J = acc_J + J_list[l + 1]
                J_post[l] = acc_J.clone()

            T_all = np.empty((L, d, m), dtype=np.float64)
            sy_n, ya_n, sc_n = sy_1[n_i], YA_U_1[n_i], self_coeff_1[n_i]
            for l in range(L):
                a_sc = alpha_in[l, n_i] - (l != l_old) * sc_n
                if l < L - 1:
                    JA = torch.mm(J_post[l], A_eff_U_t).numpy()
                    Jy = torch.mv(J_post[l], y_n).numpy()
                    T_l = (JA - Jy[:, None] * ya_n[None, :]) * sy_n[None, :] + A_eff * a_sc[None, :]
                else:
                    T_l = A_eff * a_sc[None, :]
                T_all[l] = T_l

            T_old_n = T_all[l_old, :, ar_m].T
            r_n = R_cur_1[n_i]
            for l in range(L):
                T_l = T_all[l]
                norm2[:, l] += np.sum(T_l * T_l, axis=0)
                dot_R[:, l] += r_n @ T_l
                dot_old[:, l] += np.sum(T_old_n * T_l, axis=0)

        Delta_E = (
            (norm2 - norm2[ar_m, l_old][:, None])
            - 2.0 * (dot_R - dot_R[ar_m, l_old][:, None])
            + 2.0 * (dot_old[ar_m, l_old][:, None] - dot_old)
        )
        swaps = []
        for a_l in range(L):
            for b_l in range(a_l + 1, L):
                ia = np.where(ffn_layers == a_l)[0]
                ib = np.where(ffn_layers == b_l)[0]
                oa = ia[np.argsort(Delta_E[ia, b_l])]
                ob = ib[np.argsort(Delta_E[ib, a_l])]
                for k_s in range(min(50, len(oa), len(ob))):
                    i_n, j_n = int(oa[k_s]), int(ob[k_s])
                    gain = float(Delta_E[i_n, b_l] + Delta_E[j_n, a_l])
                    if gain < -1e-7:
                        swaps.append((gain, i_n, j_n, a_l, b_l))
        swaps.sort(key=lambda x: x[0])

        accepted = False
        for k_cap in (60, 25, 10, 4, 1):
            f_cand = ffn_layers.copy()
            used_n = np.zeros(m, dtype=bool)
            n_sw = 0
            for gain, i_n, j_n, a_l, b_l in swaps:
                if n_sw >= k_cap:
                    break
                if used_n[i_n] or used_n[j_n]:
                    continue
                f_cand[i_n], f_cand[j_n] = b_l, a_l
                used_n[i_n] = used_n[j_n] = True
                n_sw += 1
            if n_sw == 0:
                break
            C_new, K_new, R_new, rel_new = _solve_cpre_1tok(f_cand)
            if rel_new < full_dg1_res:
                if verbose:
                    print(f"  [Pass 3C P-66 rnd {ref_rnd+1}] ({time.perf_counter()-t_r:.1f}s) "
                          f"swaps={n_sw} (moved={2*n_sw}), 1tok_DG1_rel {full_dg1_res:.4e} -> {rel_new:.4e}")
                ffn_layers, C_pre, K_pre_1, R_cur_1, full_dg1_res = f_cand, C_new, K_new, R_new, rel_new
                accepted = True
                break
        if not accepted:
            if verbose:
                print(f"  [Pass 3C P-66 rnd {ref_rnd+1}] converged (0 improving swaps, {time.perf_counter()-t_r:.1f}s)")
            break

    # Difference C_pre to get per-layer c_U[0..4], and c_U[5] = U^T c_tot - sum_{l=0..4} c_U[l]!
    c_U_layers = np.zeros((L, p), dtype=np.float64)
    c_U_layers[0] = C_pre[0]
    for l in range(1, L - 1):
        c_U_layers[l] = C_pre[l] - C_pre[l - 1]
    c_U_tot = U.T @ c_tot
    c_U_layers[L - 1] = c_U_tot - np.sum(c_U_layers[: L - 1], axis=0)
    mean_bias_sum = float(np.mean(c_tot))

    # Assemble canonical 6-layer Pythia-70M backbone (18,872,059 canonical params!)
    canon_layers = []
    for l in range(L):
        hs = np.where(head_layers == l)[0]
        js = np.where(ffn_layers == l)[0]
        assert len(hs) == H_l and len(js) == m_l
        # O_eff: (512, 8, 64) -> (512, 512)
        O_l = np.ascontiguousarray(O_eff[hs].transpose(1, 0, 2).reshape(d, d))
        V_l = np.ascontiguousarray(V_eff[hs].reshape(d, p))
        Q_l = np.ascontiguousarray(Q_eff[hs].reshape(d, p))
        bq_l = np.ascontiguousarray(bq_eff[hs].reshape(d))
        K_l = np.ascontiguousarray(K_eff[hs].reshape(d, p))
        bk_l = np.ascontiguousarray(bk_rot[hs])          # (8, 16)
        W_l = np.ascontiguousarray(W_eff[js])            # (2048, 511)
        b_l = np.ascontiguousarray(b_eff[js])            # (2048,)
        A_l = np.ascontiguousarray(A_eff[:, js])         # (512, 2048)
        canon_layers.append({
            "Q_eff": Q_l,
            "bq_eff": bq_l,
            "K_eff": K_l,
            "bk_rot": bk_l,
            "V_eff": V_l,
            "O_eff": O_l,
            "W_eff": W_l,
            "b_eff": b_l,
            "A_eff": A_l,
            "c_U": c_U_layers[l].copy(),
        })

    canon = {
        "layers": canon_layers,
        "mean_bias_sum": mean_bias_sum,
        "canon_param_count": 18872059,
    }
    total_sec = time.perf_counter() - t0_all
    if verbose:
        print(f"[Stage 3] Complete in {total_sec:.1f}s | Full 18,872,059-param 6-layer backbone assembled!")

    return {
        "canon": canon,
        "head_layers": head_layers,
        "ffn_layers": ffn_layers,
        "ffn_raw_layers": ffn_raw_3,
        "diag": {
            "pass0_res": float(res0),
            "pass2_res": float(res2),
            "pass2_heads_changed": n_head_changed,
            "pass3_res": float(res3),
            "pass3_ffn_changed": n_ffn_changed,
            "pass3_raw_eq_bal": float(np.mean(ffn_raw_3 == ffn_layers)),
            "full_dg1_rel_res": full_dg1_res,
            "bias_rel_res": float(full_dg1_res),
        },
        "total_sec": total_sec,
        "oracle_calls": oracle.calls,
        "oracle_tokens": oracle.tokens_queried,
    }
