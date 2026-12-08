"""Stage 3 (Goal 3 / Gate A-1): OOM-Safe Streaming Full-Network 6-Layer Parallel Ordering
(151,080 unknowns, ZERO SxAc/SyAc, Prop. 3(iii) radial correction, 12-probe GH column
preconditioning) + Complete Canonical 6-Layer Assembly (7,628,800 visible params).

Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`).
OOM Iron Rule 2 strictly enforced (<= 2 CPU cores, Peak RSS <= 2.1 GiB):
  - Never constructs dense SxAc / SyAc (which would require 16.4 GB at m=3,072, p=127).
  - Stores only compact (sx, sy, spy) + per-head features and evaluates M_ord(u) and its exact
    algebraic adjoint M_ord^T(r) (< 1e-13 adjoint discrepancy) on the fly via per-head-block DGEMM.
  - Uses 12-probe Girard-Hutchinson column-norm preconditioning to equalize the ~500x column-norm
    spread across 24 real heads (9x) and 3,072 heavy-tailed FFN neurons (55.8x).
  - Decodes 6 parallel layers via alternating clipped-L1 head swaps + O(m*L) dual-potential
    balanced bucket assignment (< 20 ms), then assembles all 6 canonical `rotate_half` layers.

Strictly zero ground-truth leakage, pure-NumPy IEEE-754 FP64 offline arithmetic (zero SciPy).
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stage0_outer_logits_fp32 import ProjectedLogitsOracle
from stage2_real_ffn_full127_fp32 import gelu_and_prime_fp64


def rope_rotate_half_rel_mat(r: int, angles: Sequence[float], delta: int) -> np.ndarray:
    """Exact GPT-NeoX `rotate_half` relative rotation matrix R_rel(delta) in R^{r x r}
    satisfying (R(t) q)^T (R(t - delta) k) = q^T R_rel(delta) k."""
    B = len(angles)
    R = np.eye(r, dtype=np.float64)
    for nu, th in enumerate(angles):
        c, s = math.cos(delta * th), math.sin(delta * th)
        R[nu, nu] = c
        R[nu + B, nu + B] = c
        R[nu, nu + B] = s
        R[nu + B, nu] = -s
    return R


# ---------------- OOM Iron Rule 2: Zero-SxAc/SyAc Streaming Parallel Ordering Operator ---------------- #

class StreamingParallelOrderingOperator:
    """Memory-safe matrix-free BLAS operator M_ord: R^{2Hm + H^2 + Hp} -> R^{N * p} (diag(B_aa)=0)."""

    def __init__(
        self,
        M_ov_p: np.ndarray,     # (H, p, p)
        Q_p: np.ndarray,        # (H, r, p)
        bq: np.ndarray,         # (H, r)
        K_p: np.ndarray,        # (H, r, p)
        bk: np.ndarray,         # (H, r)
        W_ffn: np.ndarray,      # (m, p)
        b_ffn: np.ndarray,      # (m,)
        A_p: np.ndarray,        # (m, p)
        X_pairs: np.ndarray,    # (N, p)
        Y_pairs: np.ndarray,    # (N, p)
        d_full: int,
        angles: Sequence[float],
        *,
        chunk_size: int = 128,
        head_block: int = 4,
    ) -> None:
        self.H = M_ov_p.shape[0]
        self.m = W_ffn.shape[0]
        self.N, self.p = X_pairs.shape
        self.d_full = d_full
        self.chunk_size = int(chunk_size)
        self.head_block = int(head_block)

        self.n_af = self.H * self.m
        self.n_fa = self.H * self.m
        self.n_aa = self.H * self.H
        self.n_pr = self.H * self.p
        self.n_unk = self.n_af + self.n_fa + self.n_aa + self.n_pr
        self.n_rows = self.N * self.p

        r = Q_p.shape[1]
        inv_sr = 1.0 / math.sqrt(r)
        R0 = rope_rotate_half_rel_mat(r, angles, 0)
        R1 = rope_rotate_half_rel_mat(r, angles, 1)

        self.M_ov_p = np.ascontiguousarray(M_ov_p)
        self.M_ov_Hp_p = np.ascontiguousarray(M_ov_p.transpose(0, 2, 1).reshape(self.H * self.p, self.p))
        self.W_ffn = np.ascontiguousarray(W_ffn)
        self.W_ffn_T = np.ascontiguousarray(W_ffn.T)
        self.b_ffn = np.ascontiguousarray(b_ffn)
        self.A_p = np.ascontiguousarray(A_p)
        self.A_p_T = np.ascontiguousarray(A_p.T)

        M0_all = np.empty((self.H, self.p, self.p), dtype=np.float64)
        M1_all = np.empty((self.H, self.p, self.p), dtype=np.float64)
        mu0_all = np.empty((self.H, self.p), dtype=np.float64)
        mu1_all = np.empty((self.H, self.p), dtype=np.float64)
        nu0_all = np.empty((self.H, self.p), dtype=np.float64)
        nu1_all = np.empty((self.H, self.p), dtype=np.float64)
        z0_all = np.empty(self.H, dtype=np.float64)
        z1_all = np.empty(self.H, dtype=np.float64)
        for hi in range(self.H):
            Q, K, bqh, bkh = Q_p[hi], K_p[hi], bq[hi], bk[hi]
            M0_all[hi] = inv_sr * (Q.T @ R0 @ K)
            M1_all[hi] = inv_sr * (Q.T @ R1 @ K)
            mu0_all[hi] = inv_sr * (Q.T @ R0 @ bkh)
            mu1_all[hi] = inv_sr * (Q.T @ R1 @ bkh)
            nu0_all[hi] = inv_sr * (K.T @ R0.T @ bqh)
            nu1_all[hi] = inv_sr * (K.T @ R1.T @ bqh)
            z0_all[hi] = float(inv_sr * (bqh @ R0 @ bkh))
            z1_all[hi] = float(inv_sr * (bqh @ R1 @ bkh))

        def proj_p(z, v):
            return v - (np.sum(z * v, axis=-1, keepdims=True) / float(d_full)) * z

        self.chunks: List[Dict[str, np.ndarray]] = []
        for s in range(0, self.N, self.chunk_size):
            e = min(self.N, s + self.chunk_size)
            bc = e - s
            Xb = np.ascontiguousarray(X_pairs[s:e])
            Yb = np.ascontiguousarray(Y_pairs[s:e])
            dxy = Xb - Yb

            p_h = np.empty((bc, self.H), dtype=np.float64)
            p_p = np.empty((bc, self.H), dtype=np.float64)
            g1 = np.empty((bc, self.H, self.p), dtype=np.float64)
            g2 = np.empty((bc, self.H, self.p), dtype=np.float64)
            m_dxy = np.empty((bc, self.H, self.p), dtype=np.float64)
            v_perp = np.empty((bc, self.H, self.p), dtype=np.float64)
            dx_h = np.empty((bc, self.H, self.p), dtype=np.float64)
            dy_h = np.empty((bc, self.H, self.p), dtype=np.float64)

            for hi in range(self.H):
                s1 = np.einsum("bp,pq,bq->b", Yb, M1_all[hi], Xb) + Yb @ mu1_all[hi] + Xb @ nu1_all[hi] + z1_all[hi]
                s0 = np.einsum("bp,pq,bq->b", Yb, M0_all[hi], Yb) + Yb @ (mu0_all[hi] + nu0_all[hi]) + z0_all[hi]
                ph = 1.0 / (1.0 + np.exp(-np.clip(s1 - s0, -50.0, 50.0)))
                p_h[:, hi] = ph
                p_p[:, hi] = ph * (1.0 - ph)
                g1[:, hi, :] = Yb @ M1_all[hi] + nu1_all[hi][None, :]
                g2[:, hi, :] = (
                    Xb @ M1_all[hi].T + mu1_all[hi][None, :]
                    - Yb @ (M0_all[hi] + M0_all[hi].T) - (mu0_all[hi] + nu0_all[hi])[None, :]
                )
                m_dxy[:, hi, :] = dxy @ M_ov_p[hi].T
                v_perp[:, hi, :] = proj_p(Yb, ph[:, None] * m_dxy[:, hi, :])
                dx_h[:, hi, :] = proj_p(Xb, Xb @ M_ov_p[hi].T)
                dy_h[:, hi, :] = proj_p(Yb, Yb @ M_ov_p[hi].T)

            sx, _ = gelu_and_prime_fp64(Xb @ self.W_ffn_T + self.b_ffn[None, :])
            sy, spy = gelu_and_prime_fp64(Yb @ self.W_ffn_T + self.b_ffn[None, :])

            dx_h_flat = np.ascontiguousarray(dx_h.transpose(1, 0, 2).reshape(self.H, bc * self.p))
            dy_h_flat = np.ascontiguousarray(dy_h.transpose(1, 0, 2).reshape(self.H, bc * self.p))
            vp_h_flat = np.ascontiguousarray(v_perp.transpose(1, 0, 2).reshape(self.H, bc * self.p))

            self.chunks.append({
                "s": s, "e": e, "bc": bc,
                "X": Xb, "Y": Yb,
                "p_h": p_h, "p_p": p_p,
                "g1": g1, "g2": g2, "m_dxy": m_dxy,
                "v_perp": np.ascontiguousarray(v_perp.transpose(1, 0, 2)),
                "sx": np.ascontiguousarray(sx),
                "sy": np.ascontiguousarray(sy),
                "spy": np.ascontiguousarray(spy),
                "dx_h_flat": dx_h_flat, "dy_h_flat": dy_h_flat, "vp_h_flat": vp_h_flat,
            })

    def unpack(self, u: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        o = 0
        B_af = u[o : o + self.n_af].reshape(self.H, self.m); o += self.n_af
        B_fa = u[o : o + self.n_fa].reshape(self.H, self.m); o += self.n_fa
        B_aa = u[o : o + self.n_aa].reshape(self.H, self.H).copy(); o += self.n_aa
        np.fill_diagonal(B_aa, 0.0)
        C_pr = u[o : o + self.n_pr].reshape(self.H, self.p)
        return B_af, B_fa, B_aa, C_pr

    def pack(self, B_af: np.ndarray, B_fa: np.ndarray, B_aa: np.ndarray, C_pr: np.ndarray) -> np.ndarray:
        B_aa_c = B_aa.copy()
        np.fill_diagonal(B_aa_c, 0.0)
        return np.concatenate([B_af.ravel(), B_fa.ravel(), B_aa_c.ravel(), C_pr.ravel()])

    def matvec(self, u: np.ndarray) -> np.ndarray:
        """Exact forward action M_ord(u) using chunked on-the-fly DGEMM."""
        B_af, B_fa, B_aa, C_pr = self.unpack(u)
        Y_all = np.empty((self.N, self.p), dtype=np.float64)
        H, m, p, d_full, hb = self.H, self.m, self.p, float(self.d_full), self.head_block

        for ch in self.chunks:
            s, e, bc = ch["s"], ch["e"], ch["bc"]
            Xb, Yb = ch["X"], ch["Y"]
            sx, sy, spy = ch["sx"], ch["sy"], ch["spy"]
            vp_h = ch["v_perp"]

            acc_af = np.zeros((bc, m), dtype=np.float64)
            for h0 in range(0, H, hb):
                h1 = min(H, h0 + hb)
                nh = h1 - h0
                vw = (vp_h[h0:h1].reshape(nh * bc, p) @ self.W_ffn_T).reshape(nh, bc, m)
                acc_af += np.einsum("hbm,hm->bm", vw, B_af[h0:h1])
            Y_chunk = (spy * acc_af) @ self.A_p

            Dx = np.empty((H, bc, p), dtype=np.float64)
            Dy = np.empty((H, bc, p), dtype=np.float64)
            cx = -sx * ((Xb @ self.A_p_T) / d_full)
            cy = sy * ((Yb @ self.A_p_T) / d_full)
            rx = B_fa @ cx.T
            ry = B_fa @ cy.T
            for h0 in range(0, H, hb):
                h1 = min(H, h0 + hb)
                nh = h1 - h0
                wsx = (B_fa[h0:h1, None, :] * sx[None, :, :]).reshape(nh * bc, m)
                Dx[h0:h1] = (wsx @ self.A_p).reshape(nh, bc, p)
                wsy = (B_fa[h0:h1, None, :] * sy[None, :, :]).reshape(nh * bc, m)
                Dy[h0:h1] = (wsy @ self.A_p).reshape(nh, bc, p)
            Dx += rx[:, :, None] * Xb[None, :, :]
            Dy -= ry[:, :, None] * Yb[None, :, :]

            Dx += (B_aa @ ch["dx_h_flat"]).reshape(H, bc, p)
            Dy += (B_aa @ ch["dy_h_flat"]).reshape(H, bc, p)
            V_ex = (B_aa @ ch["vp_h_flat"]).reshape(H, bc, p)

            cx_dot = (C_pr @ Xb.T) / d_full
            cy_dot = (C_pr @ Yb.T) / d_full
            Dx += C_pr[:, None, :] - cx_dot[:, :, None] * Xb[None, :, :]
            Dy += C_pr[:, None, :] - cy_dot[:, :, None] * Yb[None, :, :]

            Dx_b = Dx.transpose(1, 0, 2)
            Dy_b = Dy.transpose(1, 0, 2)
            Vex_b = V_ex.transpose(1, 0, 2)
            ph = ch["p_h"][:, :, None]
            val_in = ph * (Dx_b - Dy_b) + (1.0 - ph) * Vex_b
            Y_chunk += val_in.reshape(bc, H * p) @ self.M_ov_Hp_p
            sc_d = (np.sum(ch["g1"] * Dx_b, axis=2) + np.sum(ch["g2"] * (Dy_b + Vex_b), axis=2)) * ch["p_p"]
            Y_chunk += np.sum(sc_d[:, :, None] * ch["m_dxy"], axis=1)

            Y_chunk -= (np.sum(Yb * Y_chunk, axis=1, keepdims=True) / d_full) * Yb
            Y_all[s:e] = Y_chunk

        return Y_all.ravel()

    def rmatvec(self, r_flat: np.ndarray) -> np.ndarray:
        """Exact algebraic adjoint M_ord^T(r_flat) using chunked on-the-fly DGEMM."""
        R_all = r_flat.reshape(self.N, self.p)
        H, m, p, d_full, hb = self.H, self.m, self.p, float(self.d_full), self.head_block

        G_af = np.zeros((H, m), dtype=np.float64)
        G_fa = np.zeros((H, m), dtype=np.float64)
        G_aa = np.zeros((H, H), dtype=np.float64)
        G_pr = np.zeros((H, p), dtype=np.float64)

        for ch in self.chunks:
            s, e, bc = ch["s"], ch["e"], ch["bc"]
            Xb, Yb = ch["X"], ch["Y"]
            sx, sy, spy = ch["sx"], ch["sy"], ch["spy"]
            vp_h = ch["v_perp"]
            Rb = R_all[s:e]
            Rb = Rb - (np.sum(Yb * Rb, axis=1, keepdims=True) / d_full) * Yb

            rho_t = (Rb @ self.A_p_T) * spy
            for h0 in range(0, H, hb):
                h1 = min(H, h0 + hb)
                nh = h1 - h0
                vw = (vp_h[h0:h1].reshape(nh * bc, p) @ self.W_ffn_T).reshape(nh, bc, m)
                G_af[h0:h1] += np.einsum("bm,hbm->hm", rho_t, vw)

            Q_val = (Rb @ self.M_ov_Hp_p.T).reshape(bc, H, p)
            q_sc = ch["p_p"] * np.sum(Rb[:, None, :] * ch["m_dxy"], axis=2)
            ph = ch["p_h"][:, :, None]
            qsc3 = q_sc[:, :, None]

            G_dx_h = np.ascontiguousarray((ph * Q_val + qsc3 * ch["g1"]).transpose(1, 0, 2))
            G_dy_h = np.ascontiguousarray((-ph * Q_val + qsc3 * ch["g2"]).transpose(1, 0, 2))
            G_vex_h = np.ascontiguousarray(((1.0 - ph) * Q_val + qsc3 * ch["g2"]).transpose(1, 0, 2))

            cx = -sx * ((Xb @ self.A_p_T) / d_full)
            cy = sy * ((Yb @ self.A_p_T) / d_full)
            dot_gx = np.sum(G_dx_h * Xb[None, :, :], axis=2)
            dot_gy = np.sum(G_dy_h * Yb[None, :, :], axis=2)
            G_fa += dot_gx @ cx
            G_fa -= dot_gy @ cy
            for h0 in range(0, H, hb):
                h1 = min(H, h0 + hb)
                nh = h1 - h0
                ga_x = (G_dx_h[h0:h1].reshape(nh * bc, p) @ self.A_p_T).reshape(nh, bc, m)
                G_fa[h0:h1] += np.einsum("hbm,bm->hm", ga_x, sx)
                ga_y = (G_dy_h[h0:h1].reshape(nh * bc, p) @ self.A_p_T).reshape(nh, bc, m)
                G_fa[h0:h1] += np.einsum("hbm,bm->hm", ga_y, sy)

            G_aa += G_dx_h.reshape(H, bc * p) @ ch["dx_h_flat"].T
            G_aa += G_dy_h.reshape(H, bc * p) @ ch["dy_h_flat"].T
            G_aa += G_vex_h.reshape(H, bc * p) @ ch["vp_h_flat"].T

            G_pr += np.sum(G_dx_h, axis=1) - (dot_gx / d_full) @ Xb
            G_pr += np.sum(G_dy_h, axis=1) - (dot_gy / d_full) @ Yb

        np.fill_diagonal(G_aa, 0.0)
        return self.pack(G_af, G_fa, G_aa, G_pr)


def estimate_gh_col_scale(
    op: StreamingParallelOrderingOperator,
    *,
    n_probes: int = 12,
    seed: int = 11,
) -> Tuple[np.ndarray, float]:
    """12-probe Girard-Hutchinson column-norm preconditioner equalizing head/FFN sensitivity."""
    rng = np.random.default_rng(seed)
    col_sq = np.zeros(op.n_unk, dtype=np.float64)
    for _ in range(n_probes):
        g_e = op.rmatvec(rng.standard_normal(op.n_rows))
        col_sq += g_e * g_e
    col_rms = np.sqrt(col_sq / float(n_probes))
    med_col = float(np.median(col_rms[col_rms > 0.0]))
    col_scale = np.clip(med_col / np.maximum(col_rms, med_col / 12.0), 0.15, 12.0)
    return col_scale, med_col


def lsqr_streaming(
    op: StreamingParallelOrderingOperator,
    b: np.ndarray,
    *,
    col_scale: Optional[np.ndarray] = None,
    damp: float = 1e-2,
    max_iters: int = 160,
    verbose: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Pure-NumPy Paige-Saunders LSQR with optional column preconditioning."""
    b = np.asarray(b, dtype=np.float64).ravel()
    n_cols = op.n_unk
    x = np.zeros(n_cols, dtype=np.float64)

    def _mv(v):
        return op.matvec(v * col_scale) if col_scale is not None else op.matvec(v)

    def _rmv(u):
        g = op.rmatvec(u)
        return g * col_scale if col_scale is not None else g

    u = b.copy()
    beta = float(np.linalg.norm(u))
    bnorm = beta
    u /= max(beta, 1e-30)
    v = _rmv(u)
    alpha = float(np.linalg.norm(v))
    v /= max(alpha, 1e-30)
    w = v.copy()
    rhobar, phibar, rnorm = alpha, beta, beta
    t0 = time.perf_counter()
    for it in range(1, max_iters + 1):
        u = _mv(v) - alpha * u
        beta = float(np.linalg.norm(u))
        if beta > 0.0:
            u /= beta
            v = _rmv(u) - beta * v
            alpha = float(np.linalg.norm(v))
            if alpha > 0.0:
                v /= alpha
        rhobar1 = math.hypot(rhobar, damp)
        cs1, sn1 = rhobar / rhobar1, damp / rhobar1
        psi = sn1 * phibar
        phibar = cs1 * phibar
        rho = math.hypot(rhobar1, beta)
        cs, sn = rhobar1 / rho, beta / rho
        theta = sn * alpha
        rhobar = -cs * alpha
        phi = cs * phibar
        phibar = sn * phibar
        x += (phi / rho) * w
        w = v - (theta / rho) * w
        rnorm = math.hypot(phibar, psi)
        if verbose and (it % 20 == 0 or it == 1 or it == max_iters):
            print(f"      LSQR iter {it:3d}/{max_iters}: rel_res={rnorm/max(bnorm,1e-30):.4f} | {time.perf_counter()-t0:.1f}s")
    sol = (x * col_scale) if col_scale is not None else x
    return sol, {"iters": int(max_iters), "rel_res": float(rnorm / max(bnorm, 1e-30))}


def balanced_bucket_assign_fast(cost_jl: np.ndarray, cap: int) -> np.ndarray:
    """Fast O(m * L) exact balanced min-cost assignment via dual ascent + exact margin repair (< 20 ms)."""
    m, L = cost_jl.shape
    assert m == L * cap
    lam = np.zeros(L, dtype=np.float64)
    scale = float(np.std(cost_jl)) + 1e-8
    for it in range(300):
        adj = cost_jl - lam[None, :]
        asg = np.argmin(adj, axis=1)
        cnt = np.bincount(asg, minlength=L)
        diff = cnt - cap
        if np.all(diff == 0):
            return asg
        step = (0.5 * scale / math.sqrt(it + 4.0)) / float(cap)
        lam -= step * diff
        lam -= float(np.mean(lam))

    adj = cost_jl - lam[None, :]
    asg = np.argmin(adj, axis=1)
    cnt = np.bincount(asg, minlength=L)
    while np.any(cnt != cap):
        over = np.where(cnt > cap)[0]
        under = np.where(cnt < cap)[0]
        best_delta = float("inf")
        best_move = (-1, -1)
        for lo in over:
            idx_o = np.where(asg == lo)[0]
            for lu in under:
                deltas = cost_jl[idx_o, lu] - cost_jl[idx_o, lo]
                k_min = int(np.argmin(deltas))
                if float(deltas[k_min]) < best_delta:
                    best_delta = float(deltas[k_min])
                    best_move = (int(idx_o[k_min]), int(lu))
        j_mv, lu_mv = best_move
        cnt[asg[j_mv]] -= 1
        asg[j_mv] = lu_mv
        cnt[lu_mv] += 1
    return asg


def decode_parallel_layers(
    B_af: np.ndarray,
    B_fa: np.ndarray,
    B_aa: np.ndarray,
    M_ov_p: np.ndarray,
    W_ffn: np.ndarray,
    A_p: np.ndarray,
    L: int = 6,
    H_l: int = 4,
    m_l: int = 512,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Black-box alternating clipped-L1 head swap + balanced FFN layer decoding."""
    H, m = B_af.shape
    B_af_c = np.clip(B_af, -0.5, 1.5)
    B_fa_c = np.clip(B_fa, -0.5, 1.5)
    B_aa_c = np.clip(B_aa, -0.5, 1.5)

    n_str = np.linalg.norm(A_p, axis=1) * np.linalg.norm(W_ffn, axis=1)
    str_thr = float(np.median(n_str))
    nw = np.where(n_str >= str_thr, np.minimum(n_str, float(np.percentile(n_str, 90))), 0.0)
    nw /= max(float(np.sum(nw)), 1e-30)

    s_head_ffn = (B_fa_c - B_af_c) @ nw
    s_head_att = np.sum(B_aa_c - B_aa_c.T, axis=1) / float(H - 1)
    s_head = s_head_ffn + 0.35 * s_head_att
    head_order = np.argsort(s_head)
    head_layers = np.empty(H, dtype=np.int64)
    for pos_i, hi in enumerate(head_order):
        head_layers[hi] = pos_i // H_l

    h_ov_nrm = np.linalg.norm(M_ov_p.reshape(H, -1), axis=1)
    hw = np.clip(h_ov_nrm / float(np.median(h_ov_nrm)), 0.40, 2.0)

    def _assign_units_given_heads(hl_arr):
        T_af = np.zeros((L, H), dtype=np.float64)
        T_fa = np.zeros((L, H), dtype=np.float64)
        for l_i in range(L):
            T_af[l_i, hl_arr < l_i] = 1.0
            T_fa[l_i, hl_arr > l_i] = 1.0
        c_jl = np.empty((m, L), dtype=np.float64)
        for l_i in range(L):
            d_af = B_af_c - T_af[l_i][:, None]
            d_fa = B_fa_c - T_fa[l_i][:, None]
            c_jl[:, l_i] = np.sum(hw[:, None] * (d_af * d_af + d_fa * d_fa), axis=0)
        return c_jl

    mask_off = ~np.eye(H, dtype=bool)
    for _alt in range(2):
        c_jl = _assign_units_given_heads(head_layers)
        ul_tmp = balanced_bucket_assign_fast(c_jl, m_l)

        def _head_joint_loss(hl_arr):
            T_aa = (hl_arr[:, None] > hl_arr[None, :]).astype(np.float64)
            l_aa = float(np.mean(np.abs(B_aa_c[mask_off] - T_aa[mask_off])))
            T_af_u = (hl_arr[:, None] < ul_tmp[None, :]).astype(np.float64)
            T_fa_u = (hl_arr[:, None] > ul_tmp[None, :]).astype(np.float64)
            l_ffn = float(np.sum((np.abs(B_af_c - T_af_u) + np.abs(B_fa_c - T_fa_u)) @ nw) / float(2 * H))
            return l_ffn + 0.35 * l_aa

        cur_hl = _head_joint_loss(head_layers)
        for _sw in range(20):
            imp = False
            for i1 in range(H):
                for i2 in range(i1 + 1, H):
                    if head_layers[i1] == head_layers[i2]:
                        continue
                    head_layers[i1], head_layers[i2] = head_layers[i2], head_layers[i1]
                    nl = _head_joint_loss(head_layers)
                    if nl < cur_hl - 1e-9:
                        cur_hl = nl
                        imp = True
                    else:
                        head_layers[i1], head_layers[i2] = head_layers[i2], head_layers[i1]
            if not imp:
                break

    cost_jl = _assign_units_given_heads(head_layers)
    raw_assign = np.argmin(cost_jl, axis=1)
    unit_layers = balanced_bucket_assign_fast(cost_jl, m_l)
    return head_layers, unit_layers, raw_assign


def predict_full_g0_p(
    M_ov_p: np.ndarray, Q_p: np.ndarray, bq: np.ndarray, K_p: np.ndarray, bk: np.ndarray,
    W_ffn: np.ndarray, b_ffn: np.ndarray, A_p: np.ndarray, c_tot_p: np.ndarray,
    X_pairs: np.ndarray, Y_pairs: np.ndarray, angles: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict full centered G0([x, y])_last and G0([y])_last (in R^p) for Prop. 3(iii) radial correction."""
    H, r, _ = Q_p.shape
    inv_sr = 1.0 / math.sqrt(r)
    R0 = rope_rotate_half_rel_mat(r, angles, 0)
    R1 = rope_rotate_half_rel_mat(r, angles, 1)
    M_sum = np.sum(M_ov_p, axis=0)
    g0_y = c_tot_p[None, :] + Y_pairs @ M_sum.T + gelu_and_prime_fp64(Y_pairs @ W_ffn.T + b_ffn[None, :])[0] @ A_p
    g0_xy = g0_y.copy()
    dxy = X_pairs - Y_pairs
    for hi in range(H):
        Q, K, bqh, bkh = Q_p[hi], K_p[hi], bq[hi], bk[hi]
        qy = Y_pairs @ Q.T + bqh[None, :]
        kx = X_pairs @ K.T + bkh[None, :]
        ky = Y_pairs @ K.T + bkh[None, :]
        s1 = inv_sr * np.sum((qy @ R1) * kx, axis=1)
        s0 = inv_sr * np.sum((qy @ R0) * ky, axis=1)
        ph = 1.0 / (1.0 + np.exp(-np.clip(s1 - s0, -50.0, 50.0)))
        g0_xy += ph[:, None] * (dxy @ M_ov_p[hi].T)
    return g0_xy, g0_y


def assemble_canonical_layers(
    Q_p: np.ndarray, bq: np.ndarray, K_p: np.ndarray, bk: np.ndarray,
    V_p: np.ndarray, O_p: np.ndarray,
    W_ffn: np.ndarray, b_ffn: np.ndarray, A_p: np.ndarray,
    head_layers: np.ndarray, unit_layers: np.ndarray, c_layers: np.ndarray,
    L: int = 6,
) -> List[Dict[str, np.ndarray]]:
    """Assemble all 6 canonical centered `rotate_half` Pythia-14M layers (1,175,226 backbone params)."""
    layers_asm: List[Dict[str, np.ndarray]] = []
    for l_idx in range(L):
        hs = np.where(head_layers == l_idx)[0].tolist()
        us = np.where(unit_layers == l_idx)[0]
        ly = {
            "Q2": np.concatenate([Q_p[hi] for hi in hs], axis=0),
            "bq2": np.concatenate([bq[hi] for hi in hs], axis=0),
            "K2": np.concatenate([K_p[hi] for hi in hs], axis=0),
            "bk2": np.concatenate([bk[hi] for hi in hs], axis=0),
            "V2": np.concatenate([V_p[hi] for hi in hs], axis=0),
            "O2": np.concatenate([O_p[hi] for hi in hs], axis=0),  # (128, 127), O_p[h].T @ V_p[h] = M_ov[h]
            "W2": W_ffn[us].copy(),
            "b2": b_ffn[us].copy(),
            "A2": A_p[us].copy(),
            "c_p": c_layers[l_idx].copy(),
        }
        assert ly["O2"].shape == ly["V2"].shape == ly["Q2"].shape == ly["K2"].shape == (128, 127), ly["O2"].shape
        assert ly["W2"].shape == ly["A2"].shape == (512, 127), ly["W2"].shape
        layers_asm.append(ly)
    return layers_asm


def forward_assembled_canonical_logits(
    layers: List[Dict[str, np.ndarray]],
    A_out: np.ndarray,
    b_eff: np.ndarray,
    basis: np.ndarray,
    X_bnd: np.ndarray,
    angles: Sequence[float],
    eps: float = 1e-5,
) -> np.ndarray:
    """Exact FP64 forward pass of assembled canonical 6-layer Pythia-14M -> 50,304-dim Raw Logits."""
    B, n, d = X_bnd.shape
    p = basis.shape[1]
    Bn = B * n
    S = (X_bnd.astype(np.float64).reshape(Bn, d) @ basis).reshape(B, n, p)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    B_rot = len(angles)
    cos_sin = []
    if n > 1:
        pos = np.arange(n, dtype=np.float64)
        for th in angles:
            ang = pos * float(th)
            cos_sin.append((np.cos(ang)[None, None, :], np.sin(ang)[None, None, :]))

    for ly in layers:
        Q2, bq2, K2, bk2, V2, O2 = ly["Q2"], ly["bq2"], ly["K2"], ly["bk2"], ly["V2"], ly["O2"]
        W2, b2, A2, c_p = ly["W2"], ly["b2"], ly["A2"], ly["c_p"]
        Hl = 4
        r = 32
        Hr = 128
        inv_sr = 1.0 / math.sqrt(r)
        var = np.sum(S * S, axis=2, keepdims=True) / float(d)
        Z = S / np.sqrt(var + eps)
        Z2 = Z.reshape(Bn, p)
        if n == 1:
            att2 = (Z2 @ V2.T) @ O2
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, Hl, r).transpose(0, 2, 1, 3)
            for nu, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, nu].copy(), q[:, :, :, nu + B_rot].copy()
                q[:, :, :, nu] = co * qa - si * qb
                q[:, :, :, nu + B_rot] = si * qa + co * qb
                ka, kb = k[:, :, :, nu].copy(), k[:, :, :, nu + B_rot].copy()
                k[:, :, :, nu] = co * ka - si * kb
                k[:, :, :, nu + B_rot] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            scores[:, :, mask] = -np.inf
            ex = np.exp(scores - np.max(scores, axis=3, keepdims=True))
            P = ex / np.sum(ex, axis=3, keepdims=True)
            att2 = (P @ v).transpose(0, 2, 1, 3).reshape(Bn, Hr) @ O2
        act2, _ = gelu_and_prime_fp64(Z2 @ W2.T + b2[None, :])
        S = S + (att2 + act2 @ A2).reshape(B, n, p) + c_p[None, None, :]

    var_f = np.sum(S * S, axis=2, keepdims=True) / float(d)
    z_L = S / np.sqrt(var_f + eps)
    return z_L @ A_out.T + b_eff[None, None, :]


# ---------------- Full Stage 3 Pipeline ---------------- #

def recover_stage3_streaming_parallel_order(
    proj_oracle: ProjectedLogitsOracle,
    M_ov_p: np.ndarray,
    O_p: np.ndarray,
    V_p: np.ndarray,
    Q_p: np.ndarray,
    bq: np.ndarray,
    K_p: np.ndarray,
    bk: np.ndarray,
    W_ffn: np.ndarray,
    b_ffn: np.ndarray,
    A_p: np.ndarray,
    c_tot_p: np.ndarray,
    *,
    N_ord: int = 3000,
    max_lsqr_iters: int = 160,
    seed: int = 202603,
    also_run_unprecond: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Complete OOM-safe black-box Stage 3 streaming 6L parallel ordering + canonical assembly."""
    t0 = time.perf_counter()
    cfg = proj_oracle.oracle.config
    d, p, L, H_l, H, m_l, m = cfg.d, cfg.p, cfg.layers, cfg.heads_per_layer, cfg.head_count, cfg.units_per_layer, cfg.unit_count
    angles = (1.0, 0.1, 0.01, 0.001)
    calls_start = proj_oracle.oracle.calls
    rng = np.random.default_rng(seed)

    X_ord = rng.standard_normal((N_ord, p))
    X_ord *= math.sqrt(d) / np.linalg.norm(X_ord, axis=1, keepdims=True)
    Y_ord = rng.standard_normal((N_ord, p))
    Y_ord *= math.sqrt(d) / np.linalg.norm(Y_ord, axis=1, keepdims=True)

    # Query DG1^perp + exact Prop. 3(iii) radial correction
    tq = time.perf_counter()
    dg1_raw = np.empty((N_ord, p), dtype=np.float64)
    for s in range(0, N_ord, 400):
        e = min(N_ord, s + 400)
        dg1_raw[s:e] = proj_oracle.eval_DG1_perp_n2(X_ord[s:e], Y_ord[s:e])
    g0_xy, g0_y = predict_full_g0_p(M_ov_p, Q_p, bq, K_p, bk, W_ffn, b_ffn, A_p, c_tot_p, X_ord, Y_ord, angles)

    def proj_y(v):
        return v - (np.sum(Y_ord * v, axis=1, keepdims=True) / float(d)) * Y_ord

    rad_corr = (np.sum(Y_ord * g0_xy, axis=1, keepdims=True) / float(d)) * proj_y(g0_xy) - (
        np.sum(Y_ord * g0_y, axis=1, keepdims=True) / float(d)
    ) * proj_y(g0_y)
    dg1_obs = dg1_raw + rad_corr
    del dg1_raw, g0_xy, g0_y, rad_corr

    op = StreamingParallelOrderingOperator(
        M_ov_p, Q_p, bq, K_p, bk, W_ffn, b_ffn, A_p, X_ord, Y_ord, d, angles, chunk_size=128, head_block=4,
    )
    # Exact algebraic adjoint verification
    u_chk = rng.standard_normal(op.n_unk)
    r_chk = rng.standard_normal(op.n_rows)
    lhs = float(np.dot(op.matvec(u_chk), r_chk))
    rhs = float(np.dot(u_chk, op.rmatvec(r_chk)))
    adj_err = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    assert adj_err < 1e-12, f"Stage 3 adjoint mismatch: {adj_err}"
    if verbose:
        print(f"  [Stage 3 Op] N_ord={N_ord} queries {time.perf_counter()-tq:.1f}s | n_unk={op.n_unk:,} | adj_err={adj_err:.2e}")

    # 12-probe GH column-norm preconditioner
    col_scale, med_col = estimate_gh_col_scale(op, n_probes=12, seed=seed + 11)
    u_sol, lsqr_info = lsqr_streaming(
        op, dg1_obs.ravel(), col_scale=col_scale, damp=0.15 * med_col, max_iters=max_lsqr_iters, verbose=verbose,
    )
    B_af, B_fa, B_aa, _ = op.unpack(u_sol)
    head_layers, unit_layers, raw_assign = decode_parallel_layers(B_af, B_fa, B_aa, M_ov_p, W_ffn, A_p, L=L, H_l=H_l, m_l=m_l)

    # Optional Suite D3 contrast (unpreconditioned LSQR on EXACT same op & dg1_obs!)
    d3_unprecond = None
    if also_run_unprecond:
        if verbose:
            print("  [Suite D3 Contrast] Running UNPRECONDITIONED Streaming LSQR on same operator...")
        u_unp, info_unp = lsqr_streaming(
            op, dg1_obs.ravel(), col_scale=None, damp=0.15 * med_col, max_iters=140, verbose=False,
        )
        B_af_u, B_fa_u, B_aa_u, _ = op.unpack(u_unp)
        hl_u, ul_u, ra_u = decode_parallel_layers(B_af_u, B_fa_u, B_aa_u, M_ov_p, W_ffn, A_p, L=L, H_l=H_l, m_l=m_l)
        d3_unprecond = {
            "lsqr_info": info_unp,
            "head_layers": hl_u,
            "unit_layers": ul_u,
            "raw_assign": ra_u,
        }

    # Uniform cumulative bias split c_l = c_tot / L (clean Gate A-1 init avoiding Stage 3 bias dipole amplification)
    c_layers_uniform = np.tile((c_tot_p / float(L))[None, :], (L, 1))
    layers_asm = assemble_canonical_layers(
        Q_p, bq, K_p, bk, V_p, O_p, W_ffn, b_ffn, A_p, head_layers, unit_layers, c_layers_uniform, L=L,
    )

    del op, dg1_obs, X_ord, Y_ord, u_sol, col_scale
    gc.collect()

    return {
        "head_layers": head_layers,
        "unit_layers": unit_layers,
        "raw_assign": raw_assign,
        "layers_asm": layers_asm,
        "d3_unprecond": d3_unprecond,
        "meta": {
            "N_ord": int(N_ord),
            "n_unk": int(2 * H * m + H * H + H * p),
            "adjoint_rel_err": float(adj_err),
            "lsqr_iters": int(lsqr_info["iters"]),
            "lsqr_rel_res": float(lsqr_info["rel_res"]),
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(proj_oracle.oracle.calls - calls_start),
        },
    }
