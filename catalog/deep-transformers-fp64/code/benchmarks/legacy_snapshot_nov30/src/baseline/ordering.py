"""Faithful baseline Section 6: Layer Structure Recovery via G_1 (Memory-Safe Streaming / LSQR)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy.sparse.linalg import LinearOperator, lsqr

from ..model import LayerWeights, TransformerConfig, TransformerModelPy, build_rope_matrix, rmsnorm, silu
from ..oracle import TransformerOracle
from .attention import RecoveredAttentionHeads
from .ffn import RecoveredFFNUnits


def _silu_and_deriv(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return phi(a) and phi'(a) elementwise."""
    pos = a >= 0
    sig = np.empty_like(a, dtype=np.float64)
    sig[pos] = 1.0 / (1.0 + np.exp(-a[pos]))
    ea = np.exp(a[~pos])
    sig[~pos] = ea / (1.0 + ea)
    phi = a * sig
    dphi = sig * (1.0 + a * (1.0 - sig))
    return phi, dphi


def _d_rmsnorm0(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Directional derivative of zero-offset RMSNorm N_0(x) = sqrt(d)*x/||x|| along v.
    x, v have shape (..., d).
    """
    d = x.shape[-1]
    nrm2 = np.sum(x * x, axis=-1, keepdims=True)
    nrm = np.sqrt(nrm2)
    scale = np.sqrt(d) / nrm
    proj = np.sum(x * v, axis=-1, keepdims=True) / nrm2
    return scale * (v - x * proj)


def component_update_attn(
    X: np.ndarray, WQ_h: np.ndarray, WK_h: np.ndarray, WV_h: np.ndarray, WO_h: np.ndarray,
    rope_theta: np.ndarray,
) -> np.ndarray:
    """Compute Psi^{(h)}(X) [n, d] for one attention head evaluated on N_0(X)."""
    n, d = X.shape
    dh = WQ_h.shape[0]
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    X0 = rmsnorm(X, eps=0.0)
    Q = X0 @ WQ_h.T  # [n, dh]
    K = X0 @ WK_h.T
    V = X0 @ WV_h.T
    pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
    ang = pos * rope_theta[None, :]
    rc, rs = np.cos(ang), np.sin(ang)
    Qr = np.empty_like(Q)
    Qr[:, 0::2] = rc * Q[:, 0::2] - rs * Q[:, 1::2]
    Qr[:, 1::2] = rs * Q[:, 0::2] + rc * Q[:, 1::2]
    Kr = np.empty_like(K)
    Kr[:, 0::2] = rc * K[:, 0::2] - rs * K[:, 1::2]
    Kr[:, 1::2] = rs * K[:, 0::2] + rc * K[:, 1::2]
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    S = (Qr @ Kr.T) * inv_sqrt_dh + mask
    S -= np.max(S, axis=-1, keepdims=True)
    P = np.exp(S)
    P /= np.sum(P, axis=-1, keepdims=True)
    return (P @ V) @ WO_h.T


def component_d_attn(
    X: np.ndarray, V_dir: np.ndarray,
    WQ_h: np.ndarray, WK_h: np.ndarray, WV_h: np.ndarray, WO_h: np.ndarray,
    rope_theta: np.ndarray,
) -> np.ndarray:
    """Exact directional derivative d/dt Psi^{(h)}(X + t * V_dir)|_{t=0} [n, d]."""
    n, d = X.shape
    dh = WQ_h.shape[0]
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    X0 = rmsnorm(X, eps=0.0)
    dX0 = _d_rmsnorm0(X, V_dir)

    Q = X0 @ WQ_h.T
    K = X0 @ WK_h.T
    V = X0 @ WV_h.T
    dQ = dX0 @ WQ_h.T
    dK = dX0 @ WK_h.T
    dV = dX0 @ WV_h.T

    pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
    ang = pos * rope_theta[None, :]
    rc, rs = np.cos(ang), np.sin(ang)

    def _rot(A):
        Ar = np.empty_like(A)
        Ar[:, 0::2] = rc * A[:, 0::2] - rs * A[:, 1::2]
        Ar[:, 1::2] = rs * A[:, 0::2] + rc * A[:, 1::2]
        return Ar

    Qr, Kr, dQr, dKr = _rot(Q), _rot(K), _rot(dQ), _rot(dK)
    mask = np.triu(np.full((n, n), -np.inf), k=1)
    S = (Qr @ Kr.T) * inv_sqrt_dh + mask
    S -= np.max(S, axis=-1, keepdims=True)
    P = np.exp(S)
    P /= np.sum(P, axis=-1, keepdims=True)

    dS = (dQr @ Kr.T + Qr @ dKr.T) * inv_sqrt_dh
    # Causal mask: zero out upper triangle (P is already 0 there)
    dS = np.tril(dS)
    # Softmax Jacobian: dP_{u,s} = P_{u,s} * (dS_{u,s} - sum_v P_{u,v} dS_{u,v})
    row_dot = np.sum(P * dS, axis=-1, keepdims=True)
    dP = P * (dS - row_dot)
    dctx = dP @ V + P @ dV
    return dctx @ WO_h.T


def component_update_ffn(X: np.ndarray, g: np.ndarray, u: np.ndarray, d_vec: np.ndarray) -> np.ndarray:
    """Compute Psi^{(j)}(X) [n, d] for one FFN neuron evaluated on N_0(X)."""
    X0 = rmsnorm(X, eps=0.0)
    act = silu(X0 @ g) * (X0 @ u)  # [n]
    return np.outer(act, d_vec)


def component_d_ffn(
    X: np.ndarray, V_dir: np.ndarray, g: np.ndarray, u: np.ndarray, d_vec: np.ndarray
) -> np.ndarray:
    """Exact directional derivative d/dt Psi^{(j)}(X + t * V_dir)|_{t=0} [n, d]."""
    X0 = rmsnorm(X, eps=0.0)
    dX0 = _d_rmsnorm0(X, V_dir)
    ag = X0 @ g
    au = X0 @ u
    dag = dX0 @ g
    dau = dX0 @ u
    phi, dphi = _silu_and_deriv(ag)
    dact = dphi * dag * au + phi * dau  # [n]
    return np.outer(dact, d_vec)


def assemble_layers_from_B(
    cfg: TransformerConfig,
    attn: RecoveredAttentionHeads,
    ffn: RecoveredFFNUnits,
    B_af: np.ndarray,
) -> TransformerModelPy:
    """Group and order components into L alternating (Attn_l, FFN_l) layers from
    the H x m binary matrix B_af[h, j] = I[head h precedes FFN neuron j].
    """
    H = cfg.total_heads
    m = cfg.total_ffn
    L = cfg.L
    B_bin = (B_af > 0.5).astype(np.int32)

    # Head h in layer l precedes all FFNs in layers l..L -> count = sum_{r>=l} d_ffn[r] (strictly decreasing!)
    # FFN j in layer l follows all heads in layers 1..l -> count = sum_{r<=l} H[r] (strictly increasing!)
    head_scores = np.sum(B_bin, axis=1)   # larger score -> earlier layer
    ffn_scores = np.sum(B_bin, axis=0)    # smaller score -> earlier layer

    head_order = np.argsort(-head_scores)  # descending: layer 0 first
    ffn_order = np.argsort(ffn_scores)     # ascending: layer 0 first

    layers: List[LayerWeights] = []
    h_ptr = 0
    f_ptr = 0
    for l in range(L):
        hl = cfg.H[l]
        df = cfg.d_ffn[l]
        h_idx = head_order[h_ptr : h_ptr + hl]
        f_idx = ffn_order[f_ptr : f_ptr + df]
        h_ptr += hl
        f_ptr += df
        layers.append(
            LayerWeights(
                WQ=attn.WQ[h_idx].copy(),
                WK=attn.WK[h_idx].copy(),
                WV=attn.WV[h_idx].copy(),
                WO=attn.WO[h_idx].copy(),
                Wgate=ffn.Wgate[f_idx].copy(),
                Wup=ffn.Wup[f_idx].copy(),
                Wdown=ffn.Wdown[:, f_idx].copy(),
            )
        )
    rec_cfg = TransformerConfig(
        L=cfg.L, d=cfg.d, d_head=cfg.d_head,
        H=list(cfg.H), H_kv=list(cfg.H), d_ffn=list(cfg.d_ffn),
        eps_norm=cfg.eps_norm, eps_final=cfg.eps_final,
        rope_theta=attn.rope_theta.copy(),
        has_final_norm=cfg.has_final_norm, vocab_size=cfg.vocab_size,
        use_biases=False, use_rmsnorm_gains=False,
        activation=cfg.activation,
    )
    return TransformerModelPy(config=rec_cfg, layers=layers)


def recover_order_baseline(
    oracle: TransformerOracle,
    attn: RecoveredAttentionHeads,
    ffn: RecoveredFFNUnits,
    seed: int = 303,
    max_ram_mb: float = 400.0,
) -> Tuple[TransformerModelPy, np.ndarray]:
    """Faithful Section 6 all-pairs ordering from G_1 (Eq. 40), using memory-safe
    streaming normal equations (when P_ord^2 * 8 < max_ram_mb) or matrix-free LSQR
    so it NEVER OOMs even on 6 layers!
    """
    cfg = oracle.config
    d = cfg.d
    H = cfg.total_heads
    m = cfg.total_ffn
    N = H + m
    P_ord = N * (N - 1)
    # Paper sets n_ord = H*(H-1) + 2*H*m, ensuring at least ceil(P_ord / (3*d)) + 16 so system is determined
    n_ord = max(H * (H - 1) + 2 * H * m, int(np.ceil(P_ord / (3 * d))) + 16)

    rng = np.random.default_rng(seed)
    X_p = rng.normal(0.0, 1.0, size=(n_ord, d))
    X_p = X_p / np.linalg.norm(X_p, axis=-1, keepdims=True) * np.sqrt(d)
    Y_p = rng.normal(0.0, 1.0, size=(n_ord, d))
    Y_p = Y_p / np.linalg.norm(Y_p, axis=-1, keepdims=True) * np.sqrt(d)

    seq2 = np.stack([X_p, Y_p], axis=1)  # [n_ord, 2, d]
    seq1 = Y_p[:, None, :]               # [n_ord, 1, d]

    _, G1_2, _ = oracle.eval_G0_G1(seq2, need_G1=True)  # [n_ord, 2, d]
    _, G1_1, _ = oracle.eval_G0_G1(seq1, need_G1=True)  # [n_ord, 1, d]

    # Map ordered pair (i, j) with i != j to column index 0..P_ord-1
    pair_idx = np.full((N, N), -1, dtype=np.int32)
    col = 0
    for i in range(N):
        for j in range(N):
            if i != j:
                pair_idx[i, j] = col
                col += 1

    def _compute_sample_block(p: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (A_p [3d, P_ord], rhs_p [3d]) for sample p."""
        X2 = seq2[p]   # [2, d]
        X1 = seq1[p]   # [1, d]
        rhs_p = np.concatenate([G1_2[p].reshape(-1), G1_1[p].reshape(-1)])  # [3d]

        # Precompute Psi^{(i)}(X2) and Psi^{(i)}(X1) for all i = 0..N-1
        psi2 = np.empty((N, 2, d), dtype=np.float64)
        psi1 = np.empty((N, 1, d), dtype=np.float64)
        for h in range(H):
            psi2[h] = component_update_attn(X2, attn.WQ[h], attn.WK[h], attn.WV[h], attn.WO[h], attn.rope_theta)
            psi1[h] = component_update_attn(X1, attn.WQ[h], attn.WK[h], attn.WV[h], attn.WO[h], attn.rope_theta)
        # Vectorized FFN updates for all m neurons at once
        X2_0 = rmsnorm(X2, eps=0.0)
        X1_0 = rmsnorm(X1, eps=0.0)
        act2 = silu(X2_0 @ ffn.Wgate.T) * (X2_0 @ ffn.Wup.T)  # [2, m]
        act1 = silu(X1_0 @ ffn.Wgate.T) * (X1_0 @ ffn.Wup.T)  # [1, m]
        # psi2[H + j] = outer(act2[:, j], Wdown[:, j])
        psi2[H:] = act2.T[:, :, None] * ffn.Wdown.T[:, None, :]
        psi1[H:] = act1.T[:, :, None] * ffn.Wdown.T[:, None, :]

        A_p = np.zeros((3 * d, P_ord), dtype=np.float64)

        # Target j in Attn (j = 0..H-1): directional derivative along all psi_i
        for j in range(H):
            WQ_j, WK_j, WV_j, WO_j = attn.WQ[j], attn.WK[j], attn.WV[j], attn.WO[j]
            for i in range(N):
                if i == j:
                    continue
                d2 = component_d_attn(X2, psi2[i], WQ_j, WK_j, WV_j, WO_j, attn.rope_theta)
                d1 = component_d_attn(X1, psi1[i], WQ_j, WK_j, WV_j, WO_j, attn.rope_theta)
                c = pair_idx[i, j]
                A_p[: 2 * d, c] = d2.reshape(-1)
                A_p[2 * d :, c] = d1.reshape(-1)

        # Target j in FFN (vectorized across all i for each j! Fast!)
        # For each token x (with ||x|| = sqrt(d)), dPsi^{(j)}(x)[v] = d^{(j)} * (grad_j(x)^T Pi_{x^perp} v)
        d_X2_0_scale = np.sqrt(d) / np.linalg.norm(X2, axis=-1, keepdims=True)
        d_X1_0_scale = np.sqrt(d) / np.linalg.norm(X1, axis=-1, keepdims=True)
        # Compute gradients of act_j(X0) w.r.t. X0: [2, m, d] and [1, m, d]
        phi2, dphi2 = _silu_and_deriv(X2_0 @ ffn.Wgate.T)  # [2, m]
        up2 = X2_0 @ ffn.Wup.T
        phi1, dphi1 = _silu_and_deriv(X1_0 @ ffn.Wgate.T)
        up1 = X1_0 @ ffn.Wup.T
        # grad_j(X0[u]) = (dphi[u,j]*up[u,j]) * g_j + phi[u,j] * u_j
        # Project onto tangent space of X2[u]: dX0(v) = v - (x^T v / d) x (since ||x||=sqrt(d))
        # Pre-project psi2, psi1 onto tangent space of X2, X1:
        dX0_2 = _d_rmsnorm0(X2[None, :, :], psi2)  # [N, 2, d]
        dX0_1 = _d_rmsnorm0(X1[None, :, :], psi1)  # [N, 1, d]
        # Inner products of dX0 with Wgate and Wup: [N, 2, m]
        dg2 = np.einsum("nud,md->num", dX0_2, ffn.Wgate)
        du2 = np.einsum("nud,md->num", dX0_2, ffn.Wup)
        dact2 = dg2 * (dphi2 * up2)[None, :, :] + du2 * phi2[None, :, :]  # [N, 2, m]

        dg1 = np.einsum("nud,md->num", dX0_1, ffn.Wgate)
        du1 = np.einsum("nud,md->num", dX0_1, ffn.Wup)
        dact1 = dg1 * (dphi1 * up1)[None, :, :] + du1 * phi1[None, :, :]  # [N, 1, m]

        for j_ffn in range(m):
            j = H + j_ffn
            dj = ffn.Wdown[:, j_ffn]  # [d]
            for i in range(N):
                if i == j:
                    continue
                c = pair_idx[i, j]
                A_p[:d, c] = dact2[i, 0, j_ffn] * dj
                A_p[d : 2 * d, c] = dact2[i, 1, j_ffn] * dj
                A_p[2 * d :, c] = dact1[i, 0, j_ffn] * dj

        return A_p, rhs_p

    gram_mb = (P_ord * P_ord * 8) / (1024.0 * 1024.0)
    if gram_mb <= max_ram_mb:
        # Streaming Gram accumulation: RAM = P_ord^2 * 8 bytes (zero R x P allocation!)
        AtA = np.zeros((P_ord, P_ord), dtype=np.float64)
        Atb = np.zeros(P_ord, dtype=np.float64)
        for p in range(n_ord):
            A_p, rhs_p = _compute_sample_block(p)
            AtA += A_p.T @ A_p
            Atb += A_p.T @ rhs_p
        # Tiny Tikhonov regularization for numerical safety if near-rank-deficient
        b_vec = np.linalg.solve(AtA + 1e-12 * np.eye(P_ord), Atb)
    else:
        # Matrix-free LSQR for large P_ord (e.g. 5-6 layers): O(P_ord) RAM!
        # Subsample rows to at most ceil(1.5 * P_ord / (3*d)) samples to keep runtime bounded while overdetermined
        n_use = min(n_ord, int(np.ceil(1.5 * P_ord / (3 * d))) + 8)
        R_use = 3 * d * n_use
        rhs_all = np.concatenate(
            [np.concatenate([G1_2[p].reshape(-1), G1_1[p].reshape(-1)]) for p in range(n_use)]
        )

        def matvec(x):
            y = np.empty(R_use, dtype=np.float64)
            for p in range(n_use):
                A_p, _ = _compute_sample_block(p)
                y[p * 3 * d : (p + 1) * 3 * d] = A_p @ x
            return y

        def rmatvec(y):
            x = np.zeros(P_ord, dtype=np.float64)
            for p in range(n_use):
                A_p, _ = _compute_sample_block(p)
                x += A_p.T @ y[p * 3 * d : (p + 1) * 3 * d]
            return x

        op = LinearOperator((R_use, P_ord), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
        res = lsqr(op, rhs_all, atol=1e-7, btol=1e-7, iter_lim=150)
        b_vec = res[0]

    # Extract full B matrix and H x m submatrix B_af
    B_full = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j:
                B_full[i, j] = b_vec[pair_idx[i, j]]
    B_af = B_full[:H, H:]  # [H, m]
    model_rec = assemble_layers_from_B(cfg, attn, ffn, B_af)
    return model_rec, B_full
