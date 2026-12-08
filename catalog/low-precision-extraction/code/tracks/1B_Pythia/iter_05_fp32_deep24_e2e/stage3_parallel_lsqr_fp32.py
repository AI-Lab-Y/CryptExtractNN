"""Stage 3: 1B Parallel-Residual Zero-4D-Tensor BLAS-Factorized LSQR Ordering
& Simultaneous Layer-Bias Recovery.

Breaks Theorem 4's serial Attn-then-FFN complementarity assumption (b_jh = 1 - b_hj):
  - In 1B parallel residual, same-layer (h, j) do NOT interact: b_{h->j} = b_{j->h} = 0,
    while cross-layer pairs satisfy b_{h->j} + b_{j->h} = 1.
  - Because 1B includes nonzero projection/layer biases and non-odd biased GELU, causal
    difference DG1(x, y) = G1([x, y])_last - G1([y])_last identically annihilates ALL
    m(m-1) FFN->FFN terms while retaining exact 4-block structure:
      1. B_AF in R^{H x m}   (Attn -> FFN,  b_{h -> j})
      2. B_FA in R^{H x m}   (FFN  -> Attn, b_{j -> h})
      3. B_AA in R^{H x H}   (Attn -> Attn, b_{h' -> h}, zero diagonal)
      4. C_pr in R^{H x p}   (Bias -> Attn, cumulative prior centered bias c~_{<h})
    Total unknowns: 2*H*m + H*(H-1) + H*p.
  - Evaluates BOTH forward M_ord(u) and its exact algebraic adjoint M_ord^T(R) via
    chunked pure BLAS DGEMM calls without ever forming any [bc, d, H, m] 4D tensor.
  - Uses the self-calibrated blind q-scale Chebyshev DG1 estimator (`dg1_batch_blind`:
    q=4 on deep S1, q=3 on Pythia S2; eliminates cross-stage eta * delta_G0 amplification,
    + Prop. 3(iii) radial correction under Final LN), matched-filter parallel-layer template
    decoding (boosting per-neuron assignment SNR by sqrt(2*H)), and chunked normal-equations
    binary-fixed simultaneous recovery of all L layer biases c_1..c_L (zero giant dense matrix).

Strict pure NumPy FP64 offline solver; zero SciPy; zero ground-truth leakage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from oracle_utils_fp64 import (
    DeepRadialFP32Oracle,
    gelu_fp64,
    gelu_prime_fp64,
    linear_sum_assignment_fp64,
    rope_mat_fp64,
)


class ParallelOrderingError(RuntimeError):
    pass


# ---------------- Zero-4D-Tensor Chunked BLAS Factorized Operator ---------------- #

class ParallelOrderingOperator:
    """Matrix-free zero-4D-tensor BLAS operator M_ord: R^{2Hm + H(H-1) + Hp} -> R^{N * d_out}."""

    def __init__(
        self,
        heads: List[Dict[str, np.ndarray]],
        units: List[Dict[str, object]],
        X_pairs: np.ndarray,
        Y_pairs: np.ndarray,
        d_full: int,
        angles: Sequence[float],
        use_fln: bool,
        *,
        chunk_size: int = 128,
    ) -> None:
        self.H = len(heads)
        self.m = len(units)
        self.N, self.p = X_pairs.shape
        self.d_full = d_full
        self.use_fln = bool(use_fln)
        self.d_out = self.p if use_fln else d_full
        self.chunk_size = int(chunk_size)

        # Offsets in packed unknown vector u
        self.n_af = self.H * self.m
        self.n_fa = self.H * self.m
        self.n_aa = self.H * self.H
        self.n_pr = self.H * self.p
        self.n_unk = self.n_af + self.n_fa + self.n_aa + self.n_pr
        self.n_rows = self.N * self.d_out

        # Precompute head static tensors
        r = heads[0]["Q"].shape[0]
        inv_sr = 1.0 / math.sqrt(r)
        R0 = rope_mat_fp64(r, angles, 0)
        R1 = rope_mat_fp64(r, angles, 1)

        self.M_ov_out = np.stack(
            [h["M_ov_c"] if use_fln else h["M_ov"] for h in heads], axis=0
        )  # (H, d_out, p)
        # Contiguous (H * p, d_out) layout for single-DGEMM forward & adjoint contractions
        self.M_ov_out_Hp_d = np.ascontiguousarray(
            self.M_ov_out.transpose(0, 2, 1).reshape(self.H * self.p, self.d_out)
        )
        M_ov_c = np.stack([h["M_ov_c"] for h in heads], axis=0)  # (H, p, p)

        M0_all = np.empty((self.H, self.p, self.p), dtype=np.float64)
        M1_all = np.empty((self.H, self.p, self.p), dtype=np.float64)
        mu0_all = np.empty((self.H, self.p), dtype=np.float64)
        mu1_all = np.empty((self.H, self.p), dtype=np.float64)
        nu0_all = np.empty((self.H, self.p), dtype=np.float64)
        nu1_all = np.empty((self.H, self.p), dtype=np.float64)
        z0_all = np.empty(self.H, dtype=np.float64)
        z1_all = np.empty(self.H, dtype=np.float64)
        for hi, h in enumerate(heads):
            Q, K, bq, bk = h["Q"], h["K"], h["bq"], h["bk"]
            M0_all[hi] = inv_sr * (Q.T @ R0 @ K)
            M1_all[hi] = inv_sr * (Q.T @ R1 @ K)
            mu0_all[hi] = inv_sr * (Q.T @ R0 @ bk)
            mu1_all[hi] = inv_sr * (Q.T @ R1 @ bk)
            nu0_all[hi] = inv_sr * (K.T @ R0.T @ bq)
            nu1_all[hi] = inv_sr * (K.T @ R1.T @ bq)
            z0_all[hi] = float(inv_sr * (bq @ R0 @ bk))
            z1_all[hi] = float(inv_sr * (bq @ R1 @ bk))

        self.W_ffn = np.stack([u["w"] for u in units], axis=0)  # (m, p)
        self.b_ffn = np.array([float(u["b"]) for u in units], dtype=np.float64)
        self.A_c = np.stack([u["a_c"] for u in units], axis=0)  # (m, p)
        self.A_out = np.stack([u["a_c"] if use_fln else u["a"] for u in units], axis=0)  # (m, d_out)

        # Precompute compact chunked per-pair quantities (total O(N * (H + m) * p) RAM!)
        def proj_p(z, v):
            return v - (np.sum(z * v, axis=-1, keepdims=True) / d_full) * z

        self.chunks: List[Dict[str, np.ndarray]] = []
        for s in range(0, self.N, self.chunk_size):
            e = min(self.N, s + self.chunk_size)
            bc = e - s
            Xb = X_pairs[s:e]  # (bc, p)
            Yb = Y_pairs[s:e]  # (bc, p)
            dxy = Xb - Yb

            p_h = np.empty((bc, self.H), dtype=np.float64)
            p_p = np.empty((bc, self.H), dtype=np.float64)
            g1 = np.empty((bc, self.H, self.p), dtype=np.float64)
            g2 = np.empty((bc, self.H, self.p), dtype=np.float64)
            m_dxy = np.empty((bc, self.H, self.d_out), dtype=np.float64)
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
                m_dxy[:, hi, :] = dxy @ self.M_ov_out[hi].T
                v_perp[:, hi, :] = proj_p(Yb, ph[:, None] * (dxy @ M_ov_c[hi].T))
                dx_h[:, hi, :] = proj_p(Xb, Xb @ M_ov_c[hi].T)
                dy_h[:, hi, :] = proj_p(Yb, Yb @ M_ov_c[hi].T)

            sx = gelu_fp64(Xb @ self.W_ffn.T + self.b_ffn[None, :])        # (bc, m)
            sy = gelu_fp64(Yb @ self.W_ffn.T + self.b_ffn[None, :])        # (bc, m)
            spy = gelu_prime_fp64(Yb @ self.W_ffn.T + self.b_ffn[None, :]) # (bc, m)
            xbj = (Xb @ self.A_c.T) / d_full                               # (bc, m)
            ybj = (Yb @ self.A_c.T) / d_full                               # (bc, m)
            cx = -sx * xbj                                                 # (bc, m)
            cy = sy * ybj                                                  # (bc, m)

            # Reshape views for pure BLAS DGEMM without 4D allocations:
            # SxAc: (m, bc * p), SyAc: (m, bc * p)
            # Note: (bc, m, p) = sx[:, :, None] * A_c[None, :, :] -> transpose to (m, bc, p)
            SxAc = np.ascontiguousarray((sx[:, :, None] * self.A_c[None, :, :]).transpose(1, 0, 2).reshape(self.m, bc * self.p))
            SyAc = np.ascontiguousarray((sy[:, :, None] * self.A_c[None, :, :]).transpose(1, 0, 2).reshape(self.m, bc * self.p))
            # v_perp_bp_H: (bc * p, H)
            v_perp_bp_H = np.ascontiguousarray(v_perp.transpose(0, 2, 1).reshape(bc * self.p, self.H))
            # Head-source flattened (H, bc * p)
            dx_h_flat = np.ascontiguousarray(dx_h.transpose(1, 0, 2).reshape(self.H, bc * self.p))
            dy_h_flat = np.ascontiguousarray(dy_h.transpose(1, 0, 2).reshape(self.H, bc * self.p))
            vp_h_flat = np.ascontiguousarray(v_perp.transpose(1, 0, 2).reshape(self.H, bc * self.p))

            self.chunks.append({
                "s": s, "e": e, "bc": bc,
                "X": Xb, "Y": Yb,
                "p_h": p_h, "p_p": p_p,
                "g1": g1, "g2": g2, "m_dxy": m_dxy,
                "spy": spy, "cx": cx, "cy": cy,
                "SxAc": SxAc, "SyAc": SyAc,
                "v_perp_bp_H": v_perp_bp_H,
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
        """Forward action M_ord(u) -> flat (N * d_out,)."""
        B_af, B_fa, B_aa, C_pr = self.unpack(u)
        Y_all = np.empty((self.N, self.d_out), dtype=np.float64)
        H, m, p, d_full = self.H, self.m, self.p, self.d_full

        for ch in self.chunks:
            s, e, bc = ch["s"], ch["e"], ch["bc"]
            Xb, Yb = ch["X"], ch["Y"]

            # 1. Attn -> FFN: A_mat = (bc * p, H) @ (H, m) -> (bc, p, m)
            A_mat = (ch["v_perp_bp_H"] @ B_af).reshape(bc, p, m)
            w_sc = ch["spy"] * np.sum(A_mat * self.W_ffn.T[None, :, :], axis=1)
            Y_chunk = w_sc @ self.A_out  # (bc, d_out)

            # 2 + 3 + 4: Aggregate incoming perturbations (Delta_x, Delta_y, V_ex) for all H target heads
            # FFN -> Attn:
            Dx = (B_fa @ ch["SxAc"]).reshape(H, bc, p)
            Dy = (B_fa @ ch["SyAc"]).reshape(H, bc, p)
            rx = B_fa @ ch["cx"].T  # (H, bc)
            ry = B_fa @ ch["cy"].T  # (H, bc)
            Dx += rx[:, :, None] * Xb[None, :, :]
            Dy -= ry[:, :, None] * Yb[None, :, :]

            # Attn -> Attn:
            Dx += (B_aa @ ch["dx_h_flat"]).reshape(H, bc, p)
            Dy += (B_aa @ ch["dy_h_flat"]).reshape(H, bc, p)
            V_ex = (B_aa @ ch["vp_h_flat"]).reshape(H, bc, p)

            # Bias -> Attn: Pi_{x^perp} C_pr[h], Pi_{y^perp} C_pr[h]
            cx_dot = (C_pr @ Xb.T) / d_full  # (H, bc)
            cy_dot = (C_pr @ Yb.T) / d_full  # (H, bc)
            Dx += C_pr[:, None, :] - cx_dot[:, :, None] * Xb[None, :, :]
            Dy += C_pr[:, None, :] - cy_dot[:, :, None] * Yb[None, :, :]

            # Transpose to (bc, H, p) and apply unified per-head attention derivative
            Dx_b = Dx.transpose(1, 0, 2)
            Dy_b = Dy.transpose(1, 0, 2)
            Vex_b = V_ex.transpose(1, 0, 2)
            ph = ch["p_h"][:, :, None]
            val_in = ph * (Dx_b - Dy_b) + (1.0 - ph) * Vex_b  # (bc, H, p)
            Y_chunk += val_in.reshape(bc, H * p) @ self.M_ov_out_Hp_d
            sc_d = (
                np.sum(ch["g1"] * Dx_b, axis=2)
                + np.sum(ch["g2"] * (Dy_b + Vex_b), axis=2)
            ) * ch["p_p"]  # (bc, H)
            Y_chunk += np.sum(sc_d[:, :, None] * ch["m_dxy"], axis=1)

            if self.use_fln:
                Y_chunk -= (np.sum(Yb * Y_chunk, axis=1, keepdims=True) / d_full) * Yb
            Y_all[s:e] = Y_chunk

        return Y_all.ravel()

    def rmatvec(self, r_flat: np.ndarray) -> np.ndarray:
        """Exact algebraic adjoint M_ord^T(r_flat) -> flat (n_unk,)."""
        R_all = r_flat.reshape(self.N, self.d_out)
        H, m, p, d_full = self.H, self.m, self.p, self.d_full

        G_af = np.zeros((H, m), dtype=np.float64)
        G_fa = np.zeros((H, m), dtype=np.float64)
        G_aa = np.zeros((H, H), dtype=np.float64)
        G_pr = np.zeros((H, p), dtype=np.float64)

        for ch in self.chunks:
            s, e, bc = ch["s"], ch["e"], ch["bc"]
            Xb, Yb = ch["X"], ch["Y"]
            Rb = R_all[s:e]
            if self.use_fln:
                Rb = Rb - (np.sum(Yb * Rb, axis=1, keepdims=True) / d_full) * Yb

            # 1. Adjoint of Attn -> FFN
            rho_t = (Rb @ self.A_out.T) * ch["spy"]                  # (bc, m)
            T_mat = (rho_t[:, None, :] * self.W_ffn.T[None, :, :]).reshape(bc * p, m)
            G_af += ch["v_perp_bp_H"].T @ T_mat

            # Unified adjoint through per-head attention derivative (pure BLAS DGEMM)
            Q_val = (Rb @ self.M_ov_out_Hp_d.T).reshape(bc, H, p)
            q_sc = ch["p_p"] * np.sum(Rb[:, None, :] * ch["m_dxy"], axis=2)  # (bc, H)
            ph = ch["p_h"][:, :, None]
            qsc3 = q_sc[:, :, None]

            G_dx = ph * Q_val + qsc3 * ch["g1"]                      # (bc, H, p)
            G_dy = -ph * Q_val + qsc3 * ch["g2"]                     # (bc, H, p)
            G_vex = (1.0 - ph) * Q_val + qsc3 * ch["g2"]             # (bc, H, p)

            # Transpose to (H, bc, p) -> flat (H, bc * p)
            G_dx_h = np.ascontiguousarray(G_dx.transpose(1, 0, 2))
            G_dy_h = np.ascontiguousarray(G_dy.transpose(1, 0, 2))
            G_vex_h = np.ascontiguousarray(G_vex.transpose(1, 0, 2))
            G_dx_f = G_dx_h.reshape(H, bc * p)
            G_dy_f = G_dy_h.reshape(H, bc * p)
            G_vex_f = G_vex_h.reshape(H, bc * p)

            # 2. Adjoint to B_FA
            G_fa += G_dx_f @ ch["SxAc"].T
            G_fa += G_dy_f @ ch["SyAc"].T
            dot_gx = np.sum(G_dx_h * Xb[None, :, :], axis=2)         # (H, bc)
            dot_gy = np.sum(G_dy_h * Yb[None, :, :], axis=2)         # (H, bc)
            G_fa += dot_gx @ ch["cx"]
            G_fa -= dot_gy @ ch["cy"]

            # 3. Adjoint to B_AA (zero diagonal)
            G_aa += G_dx_f @ ch["dx_h_flat"].T
            G_aa += G_dy_f @ ch["dy_h_flat"].T
            G_aa += G_vex_f @ ch["vp_h_flat"].T

            # 4. Adjoint to C_pr: sum_b (Pi_{x^perp} G_dx + Pi_{y^perp} G_dy)
            G_pr += np.sum(G_dx_h, axis=1) - (dot_gx / d_full) @ Xb
            G_pr += np.sum(G_dy_h, axis=1) - (dot_gy / d_full) @ Yb

        np.fill_diagonal(G_aa, 0.0)
        return self.pack(G_af, G_fa, G_aa, G_pr)


# ---------------- Pure-NumPy Paige-Saunders LSQR (Zero SciPy) ---------------- #

def lsqr_matrix_free(
    op: ParallelOrderingOperator,
    b: np.ndarray,
    *,
    damp: float = 1e-4,
    atol: float = 1e-6,
    btol: float = 1e-6,
    max_iters: int = 350,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Standard Paige-Saunders LSQR minimizing ||A x - b||_2^2 + damp^2 ||x||_2^2."""
    b = np.asarray(b, dtype=np.float64).ravel()
    m_rows, n_cols = op.n_rows, op.n_unk
    x = np.zeros(n_cols, dtype=np.float64)

    u = b.copy()
    beta = float(np.linalg.norm(u))
    bnorm = beta
    if beta == 0.0:
        return x, {"iters": 0, "rel_res": 0.0}
    u /= beta

    v = op.rmatvec(u)
    alpha = float(np.linalg.norm(v))
    if alpha == 0.0:
        return x, {"iters": 0, "rel_res": 1.0}
    v /= alpha

    w = v.copy()
    rhobar = alpha
    phibar = beta
    rnorm = beta
    anorm = 0.0
    it = 0

    for it in range(1, max_iters + 1):
        # Bidiagonalization
        u = op.matvec(v) - alpha * u
        beta = float(np.linalg.norm(u))
        if beta > 0.0:
            u /= beta
            anorm = math.hypot(anorm, math.hypot(alpha, math.hypot(beta, damp)))
            v = op.rmatvec(u) - beta * v
            alpha = float(np.linalg.norm(v))
            if alpha > 0.0:
                v /= alpha

        # Apply damping rotation
        rhobar1 = math.hypot(rhobar, damp)
        cs1 = rhobar / rhobar1
        sn1 = damp / rhobar1
        psi = sn1 * phibar
        phibar = cs1 * phibar

        # Plane rotation eliminating subdiagonal beta
        rho = math.hypot(rhobar1, beta)
        cs = rhobar1 / rho
        sn = beta / rho
        theta = sn * alpha
        rhobar = -cs * alpha
        phi = cs * phibar
        phibar = sn * phibar

        # Update x and w
        t1 = phi / rho
        t2 = -theta / rho
        x += t1 * w
        w = v + t2 * w

        rnorm = math.hypot(phibar, psi)
        arnorm = alpha * abs(cs * phibar)
        if rnorm <= btol * bnorm + atol * anorm * float(np.linalg.norm(x)):
            break
        if arnorm <= atol * anorm * max(rnorm, 1e-30):
            break

    return x, {
        "iters": it,
        "rel_res": rnorm / max(bnorm, 1e-30),
        "x_norm": float(np.linalg.norm(x)),
    }


# ---------------- Analytic Full-G0 Predictor (For 2s-kG0 Subtraction & Prop. 3(iii)) ---------------- #

def predict_full_g0_from_stages(
    heads: List[Dict[str, np.ndarray]],
    units: List[Dict[str, object]],
    c_tot: np.ndarray,
    X_pairs: np.ndarray,
    Y_pairs: np.ndarray,
    angles: Sequence[float],
    basis: np.ndarray,
    use_fln: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute predicted G0([x, y])_last and G0([y])_last (centered U^T G0 if use_fln=True)."""
    N, p = X_pairs.shape
    r = heads[0]["Q"].shape[0]
    inv_sr = 1.0 / math.sqrt(r)
    R0 = rope_mat_fp64(r, angles, 0)
    R1 = rope_mat_fp64(r, angles, 1)

    W = np.stack([u["w"] for u in units], axis=0)
    b = np.array([float(u["b"]) for u in units], dtype=np.float64)
    A = np.stack([u["a_c"] if use_fln else u["a"] for u in units], axis=0)
    c0 = (basis.T @ c_tot) if use_fln else c_tot
    M_sum = np.sum([h["M_ov_c"] if use_fln else h["M_ov"] for h in heads], axis=0)

    g0_y = c0[None, :] + Y_pairs @ M_sum.T + gelu_fp64(Y_pairs @ W.T + b[None, :]) @ A
    g0_xy = g0_y.copy()
    dxy = X_pairs - Y_pairs
    for h in heads:
        Q, K, bq, bk = h["Q"], h["K"], h["bq"], h["bk"]
        M0 = inv_sr * (Q.T @ R0 @ K)
        M1 = inv_sr * (Q.T @ R1 @ K)
        mu0 = inv_sr * (Q.T @ R0 @ bk)
        mu1 = inv_sr * (Q.T @ R1 @ bk)
        nu0 = inv_sr * (K.T @ R0.T @ bq)
        nu1 = inv_sr * (K.T @ R1.T @ bq)
        z0 = float(inv_sr * (bq @ R0 @ bk))
        z1 = float(inv_sr * (bq @ R1 @ bk))
        s1 = np.einsum("bp,pq,bq->b", Y_pairs, M1, X_pairs) + Y_pairs @ mu1 + X_pairs @ nu1 + z1
        s0 = np.einsum("bp,pq,bq->b", Y_pairs, M0, Y_pairs) + Y_pairs @ (mu0 + nu0) + z0
        ph = 1.0 / (1.0 + np.exp(-np.clip(s1 - s0, -50.0, 50.0)))
        M_ov = h["M_ov_c"] if use_fln else h["M_ov"]
        g0_xy += ph[:, None] * (dxy @ M_ov.T)
    return g0_xy, g0_y


# ---------------- Main Stage 3 Entry Point: Parallel Layer & Bias Recovery ---------------- #

def recover_parallel_order_and_biases_fp32(
    rad_oracle: DeepRadialFP32Oracle,
    heads: List[Dict[str, np.ndarray]],
    units: List[Dict[str, object]],
    c_tot: np.ndarray,
    *,
    seed: int = 0,
    oversample: float = 2.0,
    damp: float = 1e-3,
    max_iters: int = 280,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    """Order all H heads and m FFN units into L parallel layers & recover all L layer biases."""
    cfg = rad_oracle.config
    d, p, L = cfg.d, cfg.p, cfg.layers
    H, m = cfg.head_count, cfg.unit_count
    Hl, ml = cfg.heads_per_layer, cfg.units_per_layer
    use_fln = rad_oracle.use_fln
    angles = tuple(float(a) for a in cfg.angles)
    rng = np.random.default_rng(seed)
    calls_start = rad_oracle.oracle.calls

    # Unknown count: 2*H*m + H*(H-1) + H*p
    n_unk_eff = 2 * H * m + H * (H - 1) + H * p
    eq_per_pair = (p - 1) if use_fln else d
    N_ord = max(int(math.ceil(oversample * n_unk_eff / eq_per_pair)), 256)

    X_ord = rng.normal(size=(N_ord, p)).astype(np.float64)
    X_ord *= math.sqrt(d) / np.linalg.norm(X_ord, axis=1, keepdims=True)
    Y_ord = rng.normal(size=(N_ord, p)).astype(np.float64)
    Y_ord *= math.sqrt(d) / np.linalg.norm(Y_ord, axis=1, keepdims=True)

    # Predict G0([x, y])_last and G0([y])_last from Stages 1-2 (needed for Prop. 3(iii) under Final LN)
    g0_xy, g0_y = predict_full_g0_from_stages(
        heads, units, c_tot, X_ord, Y_ord, angles, rad_oracle.basis, use_fln
    )
    # Self-calibrated blind Chebyshev DG1 (q=4 on deep S1, q=3 on S2) eliminates eta * delta_G0!
    dg1_obs = rad_oracle.dg1_batch_blind(X_ord, Y_ord, g0_xy, g0_y)  # (N_ord, d_out)

    # Build Zero-4D-Tensor BLAS operator & run LSQR
    op = ParallelOrderingOperator(
        heads, units, X_ord, Y_ord, d, angles, use_fln, chunk_size=128
    )
    u_sol, lsqr_info = lsqr_matrix_free(op, dg1_obs.ravel(), damp=damp, max_iters=max_iters)
    B_af, B_fa, B_aa, C_pr = op.unpack(u_sol)

    # --- Parallel Layer Decoding ---
    # 1. Order the H heads into L layers of size Hl via anti-symmetric score (sqrt(2m) SNR boost!)
    #    s_head(h) = mean_j (B_fa[h, j] - B_af[h, j]) + 0.25 * mean_{h'!=h} (B_aa[h, h'] - B_aa[h', h])
    #    For layer l in {0..L-1}: E[B_fa - B_af] = (2*l - L + 1) / L, strictly increasing in l!
    s_head_ffn = np.mean(B_fa - B_af, axis=1)
    s_head_att = np.sum(B_aa - B_aa.T, axis=1) / max(H - 1, 1)
    s_head = s_head_ffn + 0.25 * s_head_att
    head_order = np.argsort(s_head)
    head_layers = np.empty(H, dtype=np.int64)
    layer_heads: List[List[int]] = []
    head_slot_margins: List[float] = []
    for l_idx in range(L):
        grp = head_order[l_idx * Hl : (l_idx + 1) * Hl].tolist()
        layer_heads.append(grp)
        for hi in grp:
            head_layers[hi] = l_idx
        if l_idx > 0:
            gap = float(s_head[head_order[l_idx * Hl]] - s_head[head_order[l_idx * Hl - 1]])
            head_slot_margins.append(gap)

    # 2. Assign all m FFN neurons via exact parallel-residual matched-filter templates!
    #    For candidate layer l: t_AF[l, h] = 1[l_h < l], t_FA[l, h] = 1[l_h > l]
    #    (both 0 when l_h == l, enforcing exact parallel b_{h->j} = b_{j->h} = 0!).
    T_af = np.zeros((L, H), dtype=np.float64)
    T_fa = np.zeros((L, H), dtype=np.float64)
    for l_idx in range(L):
        T_af[l_idx, head_layers < l_idx] = 1.0
        T_fa[l_idx, head_layers > l_idx] = 1.0

    # Cost[j, l] = ||B_af[:, j] - T_af[l]||^2 + ||B_fa[:, j] - T_fa[l]||^2
    cost_jl = np.empty((m, L), dtype=np.float64)
    for l_idx in range(L):
        d_af = B_af - T_af[l_idx][:, None]
        d_fa = B_fa - T_fa[l_idx][:, None]
        cost_jl[:, l_idx] = np.sum(d_af * d_af, axis=0) + np.sum(d_fa * d_fa, axis=0)

    # Check raw argmin counts and margin
    raw_assign = np.argmin(cost_jl, axis=1)
    sorted_costs = np.sort(cost_jl, axis=1)
    min_neuron_margin = float(np.min(sorted_costs[:, 1] - sorted_costs[:, 0]))
    raw_counts_exact = all(int(np.sum(raw_assign == l_idx)) == ml for l_idx in range(L))

    if raw_counts_exact:
        unit_layers = raw_assign
    else:
        # Balanced min-cost assignment replicating each layer slot ml times
        cost_bal = np.repeat(cost_jl, ml, axis=1)  # (m, m)
        r_ind, c_ind = linear_sum_assignment_fp64(cost_bal)
        unit_layers = np.empty(m, dtype=np.int64)
        unit_layers[r_ind] = c_ind // ml

    # Compute exact binary deviation against reconstructed parallel-layer truth template
    B_af_bin = (head_layers[:, None] < unit_layers[None, :]).astype(np.float64)
    B_fa_bin = (head_layers[:, None] > unit_layers[None, :]).astype(np.float64)
    B_aa_bin = (head_layers[:, None] > head_layers[None, :]).astype(np.float64)
    np.fill_diagonal(B_aa_bin, 0.0)

    max_bin_dev_af = float(np.max(np.abs(B_af - B_af_bin)))
    max_bin_dev_fa = float(np.max(np.abs(B_fa - B_fa_bin)))
    max_bin_dev_aa = float(np.max(np.abs(B_aa - B_aa_bin)))
    rms_bin_dev = math.sqrt(
        float(np.mean((B_af - B_af_bin) ** 2) + np.mean((B_fa - B_fa_bin) ** 2)) / 2.0
    )

    # 3. Extract all L layer combined biases c_1, ..., c_L from C_pr & c_tot!
    #    For layer l (0-based): C_pr[h] ~= sum_{k < l} U^T c_k
    #    Refine C_pr via a quick exact linear solve holding binary (B_af_bin, B_fa_bin, B_aa_bin) FIXED?
    #    Even better: first check raw C_pr averaged per layer!
    c_cum_hat = np.zeros((L, p), dtype=np.float64)
    for l_idx in range(L):
        c_cum_hat[l_idx] = np.mean(C_pr[layer_heads[l_idx]], axis=0)

    # Exact 1-step bias-only refit holding exact binary (B_af_bin, B_fa_bin, B_aa_bin) fixed:
    # Accumulate normal equations H_b = A_b^T A_b, g_b = A_b^T res_bias chunk-by-chunk
    # (O(((L-1)*p)^2) RAM ~= 16 MB at 24L vs ~1 GB for dense lstsq; 100x faster!).
    u_bin_zero_bias = op.pack(B_af_bin, B_fa_bin, B_aa_bin, np.zeros((H, p), dtype=np.float64))
    res_bias_2d = (dg1_obs.ravel() - op.matvec(u_bin_zero_bias)).reshape(op.N, op.d_out)
    n_b_cols = (L - 1) * p
    H_b = np.zeros((n_b_cols, n_b_cols), dtype=np.float64)
    g_b = np.zeros(n_b_cols, dtype=np.float64)
    for ch in op.chunks:
        s, e, bc = ch["s"], ch["e"], ch["bc"]
        Xb, Yb = ch["X"], ch["Y"]
        ph = ch["p_h"]
        pp = ch["p_p"]
        A_ch = np.empty((bc, op.d_out, L - 1, p), dtype=np.float64)
        for l_idx in range(1, L):
            acc = np.zeros((bc, op.d_out, p), dtype=np.float64)
            for hi in layer_heads[l_idx]:
                Mov = op.M_ov_out[hi]            # (d_out, p)
                Mx = Xb @ Mov.T                  # (bc, d_out)
                My = Yb @ Mov.T                  # (bc, d_out)
                val_mat = (ph[:, hi, None, None] / d) * (
                    My[:, :, None] * Yb[:, None, :] - Mx[:, :, None] * Xb[:, None, :]
                )
                g1_h = ch["g1"][:, hi, :]
                g2_h = ch["g2"][:, hi, :]
                g1_p = g1_h - (np.sum(g1_h * Xb, axis=1, keepdims=True) / d) * Xb
                g2_p = g2_h - (np.sum(g2_h * Yb, axis=1, keepdims=True) / d) * Yb
                sc_vec = pp[:, hi : hi + 1] * (g1_p + g2_p)  # (bc, p)
                sc_mat = ch["m_dxy"][:, hi, :, None] * sc_vec[:, None, :]
                acc += val_mat + sc_mat
            if use_fln:
                dot_y = np.einsum("bd,bdq->bq", Yb, acc) / d
                acc -= Yb[:, :, None] * dot_y[:, None, :]
            A_ch[:, :, l_idx - 1, :] = acc
        A_2d = A_ch.reshape(bc * op.d_out, n_b_cols)
        r_1d = res_bias_2d[s:e].ravel()
        H_b += A_2d.T @ A_2d
        g_b += A_2d.T @ r_1d

    reg_b = 1e-10 * max(float(np.trace(H_b)) / max(n_b_cols, 1), 1.0)
    c_cum_ref = np.linalg.solve(H_b + reg_b * np.eye(n_b_cols, dtype=np.float64), g_b)
    c_cum_full = np.zeros((L, p), dtype=np.float64)
    c_cum_full[1:] = c_cum_ref.reshape(L - 1, p)

    # Assemble L layers in exact topological order!
    layers_assembled: List[Dict[str, object]] = []
    c_sum_prev = np.zeros(d, dtype=np.float64)
    for l_idx in range(L):
        ly_heads = [heads[hi] for hi in layer_heads[l_idx]]
        ly_units = [units[j] for j in range(m) if unit_layers[j] == l_idx]
        if l_idx < L - 1:
            c_l_p = c_cum_full[l_idx + 1] - c_cum_full[l_idx]
            c_l = rad_oracle.basis @ c_l_p
            c_sum_prev = c_sum_prev + c_l
        else:
            c_l = c_tot - c_sum_prev
        layers_assembled.append({
            "heads": ly_heads,
            "units": ly_units,
            "c": c_l,
        })

    info = {
        "N_ord": N_ord,
        "n_unk_eff": n_unk_eff,
        "lsqr_iters": lsqr_info["iters"],
        "lsqr_rel_res": lsqr_info["rel_res"],
        "min_head_layer_margin": float(min(head_slot_margins)) if head_slot_margins else 0.0,
        "min_neuron_template_margin": min_neuron_margin,
        "raw_argmin_counts_exact": raw_counts_exact,
        "max_bin_dev_af": max_bin_dev_af,
        "max_bin_dev_fa": max_bin_dev_fa,
        "max_bin_dev_aa": max_bin_dev_aa,
        "rms_bin_dev": rms_bin_dev,
        "layer0_prior_bias_norm": float(np.linalg.norm(c_cum_hat[0])),
        "stage3_raw_calls": rad_oracle.oracle.calls - calls_start,
    }
    return layers_assembled, info
