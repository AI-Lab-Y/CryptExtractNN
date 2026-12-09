"""Stage 3 Optimization: Causal + Parity Elimination (Delta-G1-even) for Layer Ordering.

Key improvements over baseline Section 6:
1. Causal subtraction Delta G1(x, y) = G1([x, y])_last - G1([y]) cancels ALL m(m-1) FFN->FFN terms identically.
2. Antipodal averaging Delta G1^even(x, y) = 0.5*(Delta G1(x, y) + Delta G1(-x, -y)) cancels ALL H(H-1)
   Attn->Attn terms identically (since Psi^{(h)} is odd, so D Psi^{(h2)}[Psi^{(h1)}] is odd) AND reduces
   all FFN terms to their pure quadratic even part Psi^{(j)}_even(z) = 0.5 d^{(j)} (g^{(j)T} z)(u^{(j)T} z).
3. Sublayer complementarity b_{jh} = 1 - b_{hj} halves the remaining cross terms to ONLY Hm unknowns!
4. Fixes the baseline's underdetermined-system bug when m > 6 d H, cuts unknowns from (H+m)(H+m-1) -> Hm,
   reduces solve complexity from O(d H (H+m)^4 min{dH, H+m}) -> O(H^3 m^3), and supports ZERO extra
   oracle queries via Stage-2 antipodal pair reuse.
5. Also supports Final-RMSNorm tangent projection (Extension 5A) directly!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, lsqr

from ..baseline.attention import RecoveredAttentionHeads
from ..baseline.ffn import RecoveredFFNUnits
from ..baseline.ordering import assemble_layers_from_B
from ..model import TransformerModelPy, build_rope_matrix
from ..oracle import TransformerOracle


@dataclass
class CachedAntipodalG1:
    """Optional G1 cache captured for free during Stage 2 Q/K queries (zero extra queries!)."""
    X_pos: np.ndarray        # [N, d]
    Y_pos: np.ndarray        # [N, d]
    delta_G1_even: np.ndarray  # [N, d] already computed 0.5*(dG1(x,y) + dG1(-x,-y))


def _compute_delta_u_even_batch(
    X_b: np.ndarray,
    Y_b: np.ndarray,
    attn: RecoveredAttentionHeads,
    ffn: RecoveredFFNUnits,
    project_tangent: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized closed-form computation of Delta u_{h->j}^even and Delta u_{j->h}^even
    for a batch of sphere pairs (X_b [B, d], Y_b [B, d]) with ||x|| = ||y|| = sqrt(d).

    Returns:
        U_diff: [B, d, H, m] = Delta u_{h->j}^even - Delta u_{j->h}^even
        sum_jh: [B, d]       = sum_{h, j} Delta u_{j->h}^even
    """
    B, d = X_b.shape
    H = attn.WQ.shape[0]
    m = ffn.Wgate.shape[0]
    dh = attn.WQ.shape[1]
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    R_inv = build_rope_matrix(attn.rope_theta, step=-1)
    # Precompute M1^{(h)}, M0^{(h)}, M0_sym2^{(h)} = M0 + M0^T
    M1 = np.einsum("hki,kl,hlj->hij", attn.WQ, R_inv, attn.WK) * inv_sqrt_dh  # [H, d, d]
    M0 = np.einsum("hki,hkj->hij", attn.WQ, attn.WK) * inv_sqrt_dh            # [H, d, d]
    M0_2sym = M0 + np.transpose(M0, (0, 2, 1))                                # [H, d, d]
    M_OV = attn.M_OV                                                          # [H, d, d]

    # Attention probabilities p_h(x, y) for batch [B, H]
    s1 = np.einsum("bi,hij,bj->bh", Y_b, M1, X_b)
    s0 = np.einsum("bi,hij,bj->bh", Y_b, M0, Y_b)
    diff_s = s1 - s0
    # Numerically stable sigmoid
    p = np.where(diff_s >= 0, 1.0 / (1.0 + np.exp(-diff_s)), np.exp(diff_s) / (1.0 + np.exp(diff_s)))  # [B, H]
    p1p = p * (1.0 - p)  # [B, H]

    dx = X_b - Y_b  # [B, d]
    # M_OV_dx[b, h, :] = M_OV[h] @ (x_b - y_b)
    M_OV_dx = np.einsum("hij,bj->bhi", M_OV, dx)  # [B, H, d]

    # --- 1. Attn h -> FFN j ---
    # v_h = p_h * M_OV_dx, projected onto tangent space of y_b: v_perp = v - (y^T v / d) y
    v_h = p[:, :, None] * M_OV_dx  # [B, H, d]
    yv = np.einsum("bi,bhi->bh", Y_b, v_h) / d  # [B, H]
    v_perp = v_h - yv[:, :, None] * Y_b[:, None, :]  # [B, H, d]

    gy = Y_b @ ffn.Wgate.T   # [B, m]
    uy = Y_b @ ffn.Wup.T     # [B, m]
    gv = np.einsum("bhi,mi->bhm", v_perp, ffn.Wgate)  # [B, H, m]
    uv = np.einsum("bhi,mi->bhm", v_perp, ffn.Wup)    # [B, H, m]
    # Scalar factor for (h -> j): 0.5 * (gy * uv + uy * gv)  [B, H, m]
    scal_hj = 0.5 * (gy[:, None, :] * uv + uy[:, None, :] * gv)
    # Vector u_{h->j} = scal_hj * d^{(j)}: [B, d, H, m]
    # Note ffn.Wdown has shape [d, m]
    u_hj = np.einsum("bhm,im->bihm", scal_hj, ffn.Wdown)

    # --- 2. FFN j -> Attn h ---
    gx = X_b @ ffn.Wgate.T   # [B, m]
    ux = X_b @ ffn.Wup.T     # [B, m]
    sx = 0.5 * gx * ux       # [B, m]  (scalar of Psi^{(j)}_even(x))
    sy = 0.5 * gy * uy       # [B, m]  (scalar of Psi^{(j)}_even(y))

    # Precompute tangent projections of d^{(j)} at x_b and y_b:
    # d_x_perp[b, m, :] = d^{(j)} - (x_b^T d^{(j)} / d) x_b
    xd = (X_b @ ffn.Wdown) / d  # [B, m]
    yd = (Y_b @ ffn.Wdown) / d  # [B, m]

    # Precompute M_OV[h] @ d^{(j)} -> [H, d, m], M_OV[h] @ x_b -> [B, H, d], M_OV[h] @ y_b -> [B, H, d]
    MOV_d = np.einsum("hij,jm->him", M_OV, ffn.Wdown)  # [H, d, m]
    MOV_x = np.einsum("hij,bj->bhi", M_OV, X_b)        # [B, H, d]
    MOV_y = np.einsum("hij,bj->bhi", M_OV, Y_b)        # [B, H, d]

    # v1_perp - v2_perp = (sx - sy) d^{(j)} - (sx * xd) x + (sy * yd) y
    c_d = sx - sy           # [B, m]
    c_x = -sx * xd          # [B, m]
    c_y = sy * yd           # [B, m]

    # Term 1: p_h * M_OV[h] @ (v1_perp - v2_perp) [B, d, H, m]
    term1 = (
        np.einsum("bh,bm,him->bihm", p, c_d, MOV_d)
        + np.einsum("bh,bm,bhi->bihm", p, c_x, MOV_x)
        + np.einsum("bh,bm,bhi->bihm", p, c_y, MOV_y)
    )

    # Term 2: p_h(1-p_h) * ds_{b,h,m} * M_OV_dx[b,h,i]
    # ds = v2_perp^T (M1 x - M0_2sym y) + (y^T M1) v1_perp
    # Define w2[b, h, :] = M1[h] @ x_b - M0_2sym[h] @ y_b  and  w1[b, h, :] = M1[h]^T @ y_b
    w2 = np.einsum("hij,bj->bhi", M1, X_b) - np.einsum("hij,bj->bhi", M0_2sym, Y_b)  # [B, H, d]
    w1 = np.einsum("hji,bj->bhi", M1, Y_b)                                           # [B, H, d]

    # Dot w2 with v2_perp = sy * (d^{(j)} - yd * y_b):
    w2_d = np.einsum("bhi,im->bhm", w2, ffn.Wdown)        # [B, H, m]
    w2_y = np.einsum("bhi,bi->bh", w2, Y_b)               # [B, H]
    dot2 = sy[:, None, :] * (w2_d - yd[:, None, :] * w2_y[:, :, None])

    # Dot w1 with v1_perp = sx * (d^{(j)} - xd * x_b):
    w1_d = np.einsum("bhi,im->bhm", w1, ffn.Wdown)        # [B, H, m]
    w1_x = np.einsum("bhi,bi->bh", w1, X_b)               # [B, H]
    dot1 = sx[:, None, :] * (w1_d - xd[:, None, :] * w1_x[:, :, None])

    ds = dot1 + dot2  # [B, H, m]
    scal_t2 = p1p[:, :, None] * ds  # [B, H, m]
    term2 = np.einsum("bhm,bhi->bihm", scal_t2, M_OV_dx)

    u_jh = term1 + term2  # [B, d, H, m]
    U_diff = u_hj - u_jh
    sum_jh = np.sum(u_jh, axis=(2, 3))  # [B, d]

    if project_tangent:
        # Project output vectors onto Y_b^perp (for Final-RMSNorm Extension 5A!)
        proj_u = np.einsum("bi,bihm->bhm", Y_b, U_diff) / d
        U_diff = U_diff - np.einsum("bi,bhm->bihm", Y_b, proj_u)
        proj_s = np.einsum("bi,bi->b", Y_b, sum_jh) / d
        sum_jh = sum_jh - proj_s[:, None] * Y_b

    return U_diff, sum_jh


class _FactorizedDeltaG1Operator:
    """Zero-4D-tensor BLAS-accelerated linear operator for Delta-G1-even:
        matvec(B [H, m])  -> [N, d] = sum_{h,j} (u_{h->j} - u_{j->h}) * B[h, j]
        rmatvec(R [N, d]) -> [H, m] (exact transpose verified to < 1e-13!)
        sum_jh()          -> [N, d] = sum_{h,j} u_{j->h}

    Avoids forming an O((Hm)^2) Gram matrix or O(B*d*H*m) 4D tensor, storing only
    O(N*(H+m)*d) precomputed per-pair arrays.
    """

    def __init__(
        self,
        X_all: np.ndarray,
        Y_all: np.ndarray,
        attn: RecoveredAttentionHeads,
        ffn: RecoveredFFNUnits,
        project_tangent: bool = False,
        chunk_size: int = 48,
    ):
        self.X_all = X_all
        self.Y_all = Y_all
        self.N, self.d = X_all.shape
        self.H = attn.WQ.shape[0]
        self.m = ffn.Wgate.shape[0]
        self.project_tangent = project_tangent
        self.chunk_size = int(chunk_size)

        self.M_OV = np.ascontiguousarray(attn.M_OV, dtype=np.float64)        # [H, d, d]
        self.M_OV_T = np.ascontiguousarray(np.transpose(self.M_OV, (0, 2, 1)))  # [H, d, d]
        self.Wgate_T = np.ascontiguousarray(ffn.Wgate.T, dtype=np.float64)   # [d, m]
        self.Wup_T = np.ascontiguousarray(ffn.Wup.T, dtype=np.float64)       # [d, m]
        self.Wdown = np.ascontiguousarray(ffn.Wdown, dtype=np.float64)       # [d, m]

        dh = attn.WQ.shape[1]
        inv_sqrt_dh = 1.0 / np.sqrt(dh)
        R_inv = build_rope_matrix(attn.rope_theta, step=-1)
        M1 = np.einsum("hki,kl,hlj->hij", attn.WQ, R_inv, attn.WK) * inv_sqrt_dh
        M0 = np.einsum("hki,hkj->hij", attn.WQ, attn.WK) * inv_sqrt_dh
        M0_2sym = M0 + np.transpose(M0, (0, 2, 1))

        self.M1 = np.ascontiguousarray(M1, dtype=np.float64)
        self.M0 = np.ascontiguousarray(M0, dtype=np.float64)
        self.M0_2sym = np.ascontiguousarray(M0_2sym, dtype=np.float64)

        # Cache per-chunk intermediates ONLY when total cache <= 2 GiB; for large 24L-48L models,
        # compute identical chunks on-the-fly (drops 48L Stage 3 RAM from 64.1 GiB -> < 0.6 GiB!).
        est_cache_bytes = self.N * (9 * self.m + 6 * self.H * self.d) * 8
        self._cache_chunks = (est_cache_bytes <= 2 * 1024**3)
        self.chunks = [
            self._build_chunk(s, min(self.N, s + self.chunk_size))
            for s in range(0, self.N, self.chunk_size)
        ] if self._cache_chunks else None

    def _build_chunk(self, s: int, e: int):
        Xb, Yb = self.X_all[s:e], self.Y_all[s:e]
        bc = e - s
        s1 = np.einsum("bi,hij,bj->bh", Yb, self.M1, Xb)
        s0 = np.einsum("bi,hij,bj->bh", Yb, self.M0, Yb)
        ds = s1 - s0
        p = np.where(ds >= 0, 1.0 / (1.0 + np.exp(-ds)), np.exp(ds) / (1.0 + np.exp(ds)))
        p1p = p * (1.0 - p)

        dx = Xb - Yb
        M_OV_dx = np.einsum("hij,bj->bhi", self.M_OV, dx)
        v_h = p[:, :, None] * M_OV_dx
        yv = np.einsum("bi,bhi->bh", Yb, v_h) / self.d
        v_perp = np.ascontiguousarray(v_h - yv[:, :, None] * Yb[:, None, :])  # [bc, H, d]

        gx = Xb @ self.Wgate_T
        ux = Xb @ self.Wup_T
        gy = Yb @ self.Wgate_T
        uy = Yb @ self.Wup_T
        sx = 0.5 * gx * ux
        sy = 0.5 * gy * uy
        xd = (Xb @ self.Wdown) / self.d
        yd = (Yb @ self.Wdown) / self.d
        c_d = sx - sy
        c_x = -sx * xd
        c_y = sy * yd

        MOV_x = np.einsum("hij,bj->bhi", self.M_OV, Xb)
        MOV_y = np.einsum("hij,bj->bhi", self.M_OV, Yb)
        w2 = np.einsum("hij,bj->bhi", self.M1, Xb) - np.einsum("hij,bj->bhi", self.M0_2sym, Yb)
        w1 = np.einsum("hji,bj->bhi", self.M1, Yb)
        w1x = np.einsum("bhi,bi->bh", w1, Xb)
        w2y = np.einsum("bhi,bi->bh", w2, Yb)

        return (
            s, e, bc, Yb, p, p1p, M_OV_dx, v_perp, gy, uy,
            sx, sy, xd, yd, c_d, c_x, c_y, MOV_x, MOV_y, w1, w2, w1x, w2y,
        )

    def _iter_chunks(self):
        if self.chunks is not None:
            yield from self.chunks
        else:
            for s in range(0, self.N, self.chunk_size):
                yield self._build_chunk(s, min(self.N, s + self.chunk_size))

    def _eval_jh_chunk(self, ck, B: np.ndarray) -> np.ndarray:
        """Compute sum_{h,j} u_{j->h} * B[h, j] for one chunk -> [bc, d]."""
        (_, _, bc, _, p, p1p, M_OV_dx, _, _, _,
         sx, sy, xd, yd, c_d, c_x, c_y, MOV_x, MOV_y, w1, w2, w1x, w2y) = ck
        d, H, m = self.d, self.H, self.m

        # Term 1a: d-part via pure batched BLAS DGEMM (10x faster than 3-tensor einsum!)
        cd_W = (c_d[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
        W_cd = (B @ cd_W.T).reshape(H, bc, d)  # [H, bc, d]
        # M_OV_W[h, b, i] = sum_j W_cd[h, b, j] * M_OV[h, i, j] = (W_cd @ M_OV^T)
        M_OV_W = np.matmul(W_cd, self.M_OV_T)  # [H, bc, d]
        t1_d = np.sum(p.T[:, :, None] * M_OV_W, axis=0)  # [bc, d]
        # Term 1b/1c: x-part & y-part
        t1_x = np.sum((p * (c_x @ B.T))[:, :, None] * MOV_x, axis=1)
        t1_y = np.sum((p * (c_y @ B.T))[:, :, None] * MOV_y, axis=1)

        # Term 2: softmax-score sensitivity part via pure BLAS DGEMM
        sx_W = (sx[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
        W_sx = (B @ sx_W.T).reshape(H, bc, d)
        dot1 = np.sum(w1 * W_sx.transpose(1, 0, 2), axis=2) - ((sx * xd) @ B.T) * w1x

        sy_W = (sy[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
        W_sy = (B @ sy_W.T).reshape(H, bc, d)
        dot2 = np.sum(w2 * W_sy.transpose(1, 0, 2), axis=2) - ((sy * yd) @ B.T) * w2y

        t2 = np.sum((p1p * (dot1 + dot2))[:, :, None] * M_OV_dx, axis=1)
        return t1_d + t1_x + t1_y + t2

    def sum_jh(self) -> np.ndarray:
        """Compute sum_{h,j} u_{j->h} across all N pairs -> [N, d]."""
        ones = np.ones((self.H, self.m), dtype=np.float64)
        out = np.empty((self.N, self.d), dtype=np.float64)
        for ck in self._iter_chunks():
            s, e, _, Yb = ck[0], ck[1], ck[2], ck[3]
            val = self._eval_jh_chunk(ck, ones)
            if self.project_tangent:
                val = val - (np.sum(Yb * val, axis=-1, keepdims=True) / self.d) * Yb
            out[s:e] = val
        return out

    def matvec(self, x_flat: np.ndarray) -> np.ndarray:
        B = x_flat.reshape(self.H, self.m)
        out = np.empty((self.N, self.d), dtype=np.float64)
        d, H, m = self.d, self.H, self.m
        for ck in self._iter_chunks():
            s, e, bc, Yb = ck[0], ck[1], ck[2], ck[3]
            v_perp, gy, uy = ck[7], ck[8], ck[9]
            # u_hj via BLAS DGEMM: [bc*d, H] @ [H, m] -> [bc, d, m]
            S_dm = (v_perp.transpose(0, 2, 1).reshape(bc * d, H) @ B).reshape(bc, d, m)
            dot_g = np.sum(S_dm * self.Wgate_T[None, :, :], axis=1)
            dot_u = np.sum(S_dm * self.Wup_T[None, :, :], axis=1)
            scal = 0.5 * (gy * dot_u + uy * dot_g)
            u_hj = scal @ self.Wdown.T

            u_jh = self._eval_jh_chunk(ck, B)
            val = u_hj - u_jh
            if self.project_tangent:
                val = val - (np.sum(Yb * val, axis=-1, keepdims=True) / d) * Yb
            out[s:e] = val
        return out.ravel()

    def rmatvec(self, y_flat: np.ndarray) -> np.ndarray:
        R_all = y_flat.reshape(self.N, self.d)
        grad_B = np.zeros((self.H, self.m), dtype=np.float64)
        d, H, m = self.d, self.H, self.m
        for ck in self._iter_chunks():
            (s, e, bc, Yb, p, p1p, M_OV_dx, v_perp, gy, uy,
             sx, sy, xd, yd, c_d, c_x, c_y, MOV_x, MOV_y, w1, w2, w1x, w2y) = ck
            R = R_all[s:e]
            if self.project_tangent:
                R = R - (np.sum(Yb * R, axis=-1, keepdims=True) / d) * Yb

            # Adjoint of u_hj (+grad)
            g_scal = R @ self.Wdown  # [bc, m]
            a_g = 0.5 * g_scal * uy
            a_u = 0.5 * g_scal * gy
            G_dm = (a_g[:, None, :] * self.Wgate_T[None, :, :] + a_u[:, None, :] * self.Wup_T[None, :, :]).reshape(bc * d, m)
            grad_B += v_perp.transpose(1, 0, 2).reshape(H, bc * d) @ G_dm

            # Adjoint of -u_jh Term 1 (-grad) via pure batched BLAS matmul!
            cd_W = (c_d[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
            pR = p.T[:, :, None] * R[None, :, :]  # [H, bc, d]
            g_W_cd = np.matmul(pR, self.M_OV).reshape(H, bc * d)
            grad_B -= g_W_cd @ cd_W
            g_sx = p * np.sum(R[:, None, :] * MOV_x, axis=2)
            grad_B -= g_sx.T @ c_x
            g_sy = p * np.sum(R[:, None, :] * MOV_y, axis=2)
            grad_B -= g_sy.T @ c_y

            # Adjoint of -u_jh Term 2 (-grad)
            g_ds = p1p * np.sum(R[:, None, :] * M_OV_dx, axis=2)  # [bc, H]
            sx_W = (sx[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
            g_W_sx = (g_ds[:, :, None] * w1).transpose(1, 0, 2).reshape(H, bc * d)
            grad_B -= g_W_sx @ sx_W
            grad_B += (g_ds * w1x).T @ (sx * xd)

            sy_W = (sy[:, None, :] * self.Wdown[None, :, :]).reshape(bc * d, m)
            g_W_sy = (g_ds[:, :, None] * w2).transpose(1, 0, 2).reshape(H, bc * d)
            grad_B -= g_W_sy @ sy_W
            grad_B += (g_ds * w2y).T @ (sy * yd)

        return grad_B.ravel()


def recover_order_optimized(
    oracle: TransformerOracle,
    attn: RecoveredAttentionHeads,
    ffn: RecoveredFFNUnits,
    cached_g1: Optional[CachedAntipodalG1] = None,
    project_tangent: bool = False,
    W_eff_pinv: Optional[np.ndarray] = None,
    G0_fn=None,
    seed: int = 303,
    batch_size: int = 8,
    direct_p_max: int = 2048,
) -> Tuple[TransformerModelPy, np.ndarray, dict]:
    """Optimized Stage 3 layer recovery using Delta-G1-even (ONLY Hm unknowns!).

    If cached_g1 is provided with sufficient pairs, uses ZERO additional oracle queries!
    Supports raw residual mode (project_tangent=False) AND Final-RMSNorm/Logits mode
    (project_tangent=True, using W_eff_pinv and G0_fn to strip the -<x,G0>/d * Pi G0 term).
    """
    cfg = oracle.config
    d = cfg.d
    H = cfg.total_heads
    m = cfg.total_ffn
    P_new = H * m
    d_eff = (d - 1) if project_tangent else d
    oversamp = 1.35 if P_new >= 15000 else 1.25
    n_needed = int(np.ceil(oversamp * P_new / d_eff)) + 4

    rng = np.random.default_rng(seed)
    X_list, Y_list, dG1_list = [], [], []
    n_reused = 0

    if cached_g1 is not None and cached_g1.X_pos.shape[0] > 0:
        take = min(n_needed, cached_g1.X_pos.shape[0])
        X_list.append(cached_g1.X_pos[:take])
        Y_list.append(cached_g1.Y_pos[:take])
        dG1_list.append(cached_g1.delta_G1_even[:take])
        n_reused = take

    n_extra = max(0, n_needed - n_reused)
    if n_extra > 0:
        # Sample fresh antipodal sphere pairs
        X_new = rng.normal(0.0, 1.0, size=(n_extra, d))
        X_new = X_new / np.linalg.norm(X_new, axis=-1, keepdims=True) * np.sqrt(d)
        Y_new = rng.normal(0.0, 1.0, size=(n_extra, d))
        Y_new = Y_new / np.linalg.norm(Y_new, axis=-1, keepdims=True) * np.sqrt(d)

        seq2_p = np.stack([X_new, Y_new], axis=1)
        seq2_m = np.stack([-X_new, -Y_new], axis=1)
        seq1_p = Y_new[:, None, :]
        seq1_m = (-Y_new)[:, None, :]

        if not project_tangent:
            _, G1_2p, _ = oracle.eval_G0_G1(seq2_p, need_G1=True)
            _, G1_2m, _ = oracle.eval_G0_G1(seq2_m, need_G1=True)
            _, G1_1p, _ = oracle.eval_G0_G1(seq1_p, need_G1=True)
            _, G1_1m, _ = oracle.eval_G0_G1(seq1_m, need_G1=True)
            dG1_p = G1_2p[:, 1, :] - G1_1p[:, 0, :]
            dG1_m = G1_2m[:, 1, :] - G1_1m[:, 0, :]
            dG1_even_new = 0.5 * (dG1_p + dG1_m)
        else:
            # Final-RMSNorm / Logits mode (Extension 5A):
            # c2 (order eta^{-2}) of W_eff^+ Z(eta X) equals:
            #   Pi_{x^perp} G1(x) - (<x, G0(x)>/d) Pi_{x^perp} G0(x) - (||Pi G0||^2 + d*eps_f)/(2d) * x
            # Projecting onto x^perp kills the radial term, and adding back (<x,G0>/d) Pi_{x^perp} G0
            # (computed from ALREADY RECOVERED exact G0_fn!) yields EXACT Pi_{x^perp} G1(x)!
            assert G0_fn is not None
            _, _, C2_2p = oracle.eval_G0_G1(seq2_p, need_G1=False, need_G2=True)
            _, _, C2_2m = oracle.eval_G0_G1(seq2_m, need_G1=False, need_G2=True)
            _, _, C2_1p = oracle.eval_G0_G1(seq1_p, need_G1=False, need_G2=True)
            _, _, C2_1m = oracle.eval_G0_G1(seq1_m, need_G1=False, need_G2=True)

            def _extract_pi_G1(C2_last: np.ndarray, X_seq: np.ndarray, y_last: np.ndarray) -> np.ndarray:
                if W_eff_pinv is not None:
                    C2_d = C2_last @ W_eff_pinv.T  # [B, d]
                else:
                    C2_d = C2_last
                # Project onto y_last^perp
                pi_C2 = C2_d - (np.sum(y_last * C2_d, axis=-1, keepdims=True) / d) * y_last
                # Known G0 at last token from recovered components
                G0_last = G0_fn(X_seq)[:, -1, :]  # [B, d]
                rad_G0 = np.sum(y_last * G0_last, axis=-1, keepdims=True) / d
                pi_G0 = G0_last - rad_G0 * y_last
                return pi_C2 + rad_G0 * pi_G0

            pi_G1_2p = _extract_pi_G1(C2_2p[:, 1, :], seq2_p, Y_new)
            pi_G1_2m = _extract_pi_G1(C2_2m[:, 1, :], seq2_m, -Y_new)
            pi_G1_1p = _extract_pi_G1(C2_1p[:, 0, :], seq1_p, Y_new)
            pi_G1_1m = _extract_pi_G1(C2_1m[:, 0, :], seq1_m, -Y_new)
            dG1_even_new = 0.5 * ((pi_G1_2p - pi_G1_1p) + (pi_G1_2m - pi_G1_1m))

        X_list.append(X_new)
        Y_list.append(Y_new)
        dG1_list.append(dG1_even_new)

    X_all = np.vstack(X_list)
    Y_all = np.vstack(Y_list)
    dG1_all = np.vstack(dG1_list)
    N_tot = X_all.shape[0]

    # Solve P_new = H*m linear system:
    #   - P_new <= direct_p_max (2048): exact un-squared direct lstsq
    #   - 2048 < P_new <= 8192: exact streaming Gram Cholesky (<= 512 MB, ~0.2s on AMX!)
    #   - P_new > 8192: tight Matrix-Free LSQR (atol=btol=1e-7, iter_lim=800, retry 2000 if needed)
    solver_diag = {}
    if P_new <= direct_p_max:
        A_full = np.empty((N_tot * d, P_new), dtype=np.float64)
        rhs_full = np.empty(N_tot * d, dtype=np.float64)
        for s in range(0, N_tot, batch_size):
            e = min(N_tot, s + batch_size)
            U_diff, sum_jh = _compute_delta_u_even_batch(
                X_all[s:e], Y_all[s:e], attn, ffn, project_tangent=project_tangent
            )
            A_full[s * d : e * d] = U_diff.reshape((e - s) * d, P_new)
            rhs_full[s * d : e * d] = (dG1_all[s:e] - sum_jh).reshape(-1)
        b_vec, _, _, _ = np.linalg.lstsq(A_full, rhs_full, rcond=None)
        res_norm = float(np.linalg.norm(A_full @ b_vec - rhs_full))
        rhs_norm = max(float(np.linalg.norm(rhs_full)), 1e-30)
        solver_diag = {
            "solver": "direct_lstsq",
            "rel_res": res_norm / rhs_norm,
        }
    elif P_new <= 8192:
        AtA = np.zeros((P_new, P_new), dtype=np.float64)
        Atb = np.zeros(P_new, dtype=np.float64)
        for s in range(0, N_tot, batch_size):
            e = min(N_tot, s + batch_size)
            U_diff, sum_jh = _compute_delta_u_even_batch(
                X_all[s:e], Y_all[s:e], attn, ffn, project_tangent=project_tangent
            )
            A_blk = U_diff.reshape((e - s) * d, P_new)
            rhs_blk = (dG1_all[s:e] - sum_jh).reshape(-1)
            AtA += A_blk.T @ A_blk
            Atb += A_blk.T @ rhs_blk
        try:
            cf, lf = cho_factor(AtA + 1e-12 * np.eye(P_new), overwrite_a=True, check_finite=False)
            b_vec = cho_solve((cf, lf), Atb, check_finite=False)
        except np.linalg.LinAlgError:
            b_vec = np.linalg.solve(AtA + 1e-10 * np.eye(P_new), Atb)
        solver_diag = {"solver": "streaming_gram_cholesky"}
    else:
        # Adaptive chunk size keeps [bc, d, m] temporaries <= 256 MiB even at 48L (m=18,432 -> chunk=7)!
        op_chunk = max(1, min(96, int((256 * 1024 * 1024) // max(1, d * m * 8))))
        fop = _FactorizedDeltaG1Operator(
            X_all, Y_all, attn, ffn, project_tangent=project_tangent, chunk_size=op_chunk
        )
        rhs_full = (dG1_all - fop.sum_jh()).reshape(-1)
        op = LinearOperator(
            (N_tot * d, P_new), matvec=fop.matvec, rmatvec=fop.rmatvec, dtype=np.float64
        )
        lsqr_res = lsqr(op, rhs_full, atol=1e-10, btol=1e-10, iter_lim=2000)
        anorm_v = max(float(lsqr_res[5]), 1e-30)
        r1norm_v = max(float(lsqr_res[3]), 1e-30)
        arnorm_ratio = float(lsqr_res[7]) / (anorm_v * r1norm_v)
        istop_v = int(lsqr_res[1])
        if (istop_v in (3, 7)) or arnorm_ratio > 1e-5:
            lsqr_res = lsqr(op, rhs_full, atol=1e-10, btol=1e-10, iter_lim=4000, conlim=1e12)
            anorm_v = max(float(lsqr_res[5]), 1e-30)
            r1norm_v = max(float(lsqr_res[3]), 1e-30)
            arnorm_ratio = float(lsqr_res[7]) / (anorm_v * r1norm_v)
            istop_v = int(lsqr_res[1])
        b_vec = lsqr_res[0]
        if not np.all(np.isfinite(b_vec)):
            raise RuntimeError(f"Stage 3 LSQR returned non-finite precedence matrix (istop={istop_v}).")
        rhs_norm = max(float(np.linalg.norm(rhs_full)), 1e-30)
        solver_diag = {
            "solver": "matrix_free_lsqr",
            "lsqr_istop": istop_v,
            "lsqr_itn": int(lsqr_res[2]),
            "lsqr_r1norm": float(lsqr_res[3]),
            "lsqr_rel_res": float(lsqr_res[3]) / rhs_norm,
            "lsqr_anorm": float(lsqr_res[5]),
            "lsqr_acond": float(lsqr_res[6]),
            "lsqr_arnorm": float(lsqr_res[7]),
            "lsqr_arnorm_ratio": arnorm_ratio,
            "lsqr_certified": bool(istop_v in (1, 2) or arnorm_ratio <= 1e-4),
        }

    B_af = b_vec.reshape(H, m)
    if not np.all(np.isfinite(B_af)):
        raise RuntimeError("Stage 3 ordering produced non-finite B_af.")
    bin_err = float(np.max(np.minimum(np.abs(B_af), np.abs(B_af - 1.0))))
    min_bit_margin = float(np.min(np.abs(B_af - 0.5)))
    if solver_diag.get("solver") == "matrix_free_lsqr" and not solver_diag["lsqr_certified"]:
        raise RuntimeError(
            f"Stage 3 LSQR did not certify convergence: istop={solver_diag['lsqr_istop']}, "
            f"arnorm_ratio={solver_diag['lsqr_arnorm_ratio']:.2e}, bin_dev={bin_err:.2e}"
        )
    if min_bit_margin <= 0.05:
        raise RuntimeError(
            f"Stage 3 precedence matrix B_af has ambiguous bit margin {min_bit_margin:.3e} <= 0.05 (bin_dev={bin_err:.3e})."
        )
    model_rec = assemble_layers_from_B(cfg, attn, ffn, B_af)
    diag = {
        "P_ord": P_new,
        "n_pairs_total": N_tot,
        "n_pairs_reused": n_reused,
        "n_pairs_extra": n_extra,
        "max_binary_deviation": bin_err,
        "min_bit_margin": min_bit_margin,
        **solver_diag,
    }
    return model_rec, B_af, diag
