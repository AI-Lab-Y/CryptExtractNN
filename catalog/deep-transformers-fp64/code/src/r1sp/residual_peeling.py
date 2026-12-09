"""Offline Residual-Inversion Layer Peeling + Generic Black-Box Oracle Adapters (GeGLU / FP32-Noisy).

Core Theoretical Contribution (Offline Residual-Inversion Layer Peeling):
  Each Transformer layer Phi_l = Phi_l^FFN o Phi_l^Attn is a residual map Phi_l(X) = X + Delta_l(X).
  In the scale-extrapolation regime (||X|| ~ eta >> 1), D Phi_l(X) = I + O(eta^{-1}) is a GLOBAL
  contraction: simple fixed-point iteration inverts Phi_l to machine precision (< 1e-14) in 4-6
  offline forward passes with ZERO oracle queries! Even at normal scale (eta = 1), causal token-by-
  token damped Newton inverts each sublayer offline via n independent/sequential d-dimensional solves.

  Consequently, once Layer 1 (or Layer L) is recovered, an attacker can construct an EXACT
  (L-1)-layer black-box oracle:
    - Bottom peeling (Layer 1): F_{2..L}(Z) = F(Phi_1^{-1}(Z))
    - Top peeling    (Layer L): F_{1..L-1}(X) = Phi_L^{-1}(F(X))
  strictly reducing depth L -> L-1, FFN width m -> m - d_ffn, and head count H -> H - H_1 at
  ZERO additional query overhead for the inversion!
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple
import numpy as np
from scipy.special import erfc

from ..model import LayerWeights, TransformerConfig, TransformerModelPy, apply_activation, rmsnorm
from ..oracle import chebyshev_scales


# =============================================================================
# Exact Layer Sub-Evaluators & Zero-Query Offline Residual Layer Inversion
# =============================================================================

def layer_attn_delta(layer: LayerWeights, cfg: TransformerConfig, X: np.ndarray) -> np.ndarray:
    """Compute Attention residual update A_l(X) for X of shape [B, n, d]."""
    B, n, d = X.shape
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    hl = layer.WQ.shape[0]
    hkvl = layer.WK.shape[0]
    g = hl // hkvl

    pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
    ang = pos * cfg.rope_theta[None, :]
    rc, rs = np.cos(ang), np.sin(ang)
    causal_mask = np.triu(np.full((n, n), -np.inf, dtype=np.float64), k=1)

    Xn = rmsnorm(X, cfg.eps_norm, layer.gamma_attn)
    Q = np.einsum("bnd,hkd->bhnk", Xn, layer.WQ)
    K = np.einsum("bnd,hkd->bhnk", Xn, layer.WK)
    V = np.einsum("bnd,hkd->bhnk", Xn, layer.WV)
    if layer.bQ is not None: Q = Q + layer.bQ[None, :, None, :]
    if layer.bK is not None: K = K + layer.bK[None, :, None, :]
    if layer.bV is not None: V = V + layer.bV[None, :, None, :]

    Qr = np.empty_like(Q)
    Qr[..., 0::2] = rc[None, None, :, :] * Q[..., 0::2] - rs[None, None, :, :] * Q[..., 1::2]
    Qr[..., 1::2] = rs[None, None, :, :] * Q[..., 0::2] + rc[None, None, :, :] * Q[..., 1::2]
    Kr = np.empty_like(K)
    Kr[..., 0::2] = rc[None, None, :, :] * K[..., 0::2] - rs[None, None, :, :] * K[..., 1::2]
    Kr[..., 1::2] = rs[None, None, :, :] * K[..., 0::2] + rc[None, None, :, :] * K[..., 1::2]

    if g > 1:
        Kr = np.repeat(Kr, g, axis=1)
        V = np.repeat(V, g, axis=1)

    S = np.einsum("bhnk,bhsk->bhns", Qr, Kr) * inv_sqrt_dh + causal_mask[None, None, :, :]
    S = S - np.max(S, axis=-1, keepdims=True)
    P = np.exp(S)
    P = P / np.sum(P, axis=-1, keepdims=True)
    ctx = np.einsum("bhns,bhsk->bhnk", P, V)
    out = np.einsum("bhnk,hdk->bnd", ctx, layer.WO)
    if layer.bO is not None:
        out = out + layer.bO[None, None, :]
    return out


def layer_ffn_delta(layer: LayerWeights, cfg: TransformerConfig, X: np.ndarray) -> np.ndarray:
    """Compute FFN residual update F_l(X) for X of shape [B, n, d]."""
    Xn = rmsnorm(X, cfg.eps_norm, layer.gamma_ffn)
    gate = np.einsum("bnd,fd->bnf", Xn, layer.Wgate)
    up = np.einsum("bnd,fd->bnf", Xn, layer.Wup)
    if layer.bgate is not None: gate = gate + layer.bgate[None, None, :]
    if layer.bup is not None: up = up + layer.bup[None, None, :]
    hid = apply_activation(gate, cfg.activation) * up
    out = np.einsum("bnf,df->bnd", hid, layer.Wdown)
    if layer.bdown is not None:
        out = out + layer.bdown[None, None, :]
    return out


def _invert_ffn_single_newton(
    layer: LayerWeights, cfg: TransformerConfig, z_tok: np.ndarray, y0: np.ndarray,
    tol: float = 1e-13, max_iters: int = 20,
) -> np.ndarray:
    """Exact per-token damped Newton solver in R^d for y + F_l(y) = z_tok (normal scale fallback)."""
    d = len(z_tok)
    y = y0.copy()
    I_d = np.eye(d, dtype=np.float64)
    Wgate = layer.Wgate if layer.gamma_ffn is None else layer.Wgate * layer.gamma_ffn[None, :]
    Wup = layer.Wup if layer.gamma_ffn is None else layer.Wup * layer.gamma_ffn[None, :]

    for _ in range(max_iters):
        ms = float(np.mean(y * y))
        inv_rms = 1.0 / np.sqrt(ms + cfg.eps_norm)
        xn = y * inv_rms
        gate = Wgate @ xn + (layer.bgate if layer.bgate is not None else 0.0)
        up = Wup @ xn + (layer.bup if layer.bup is not None else 0.0)
        if cfg.activation == "silu":
            sig = np.where(gate >= 0, 1.0 / (1.0 + np.exp(-gate)), np.exp(gate) / (1.0 + np.exp(gate)))
            phi = gate * sig
            dphi = sig * (1.0 + gate * (1.0 - sig))
        else:
            import math
            u_g = -gate / np.sqrt(2.0)
            ec = erfc(u_g)
            tail_g = u_g > 26.0
            if np.any(tail_g):
                ec[tail_g] = np.fromiter((math.erfc(float(v)) for v in u_g[tail_g]), dtype=np.float64, count=int(np.sum(tail_g)))
            phi = 0.5 * gate * ec
            dphi = 0.5 * ec + gate * (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * gate * gate)
        f_val = layer.Wdown @ (phi * up) + (layer.bdown if layer.bdown is not None else 0.0)
        res = (y + f_val) - z_tok
        r_norm = float(np.linalg.norm(res))
        if r_norm <= tol * max(1.0, float(np.linalg.norm(z_tok))):
            break
        # Analytic Jacobian d(y + F(y))/dy = I + Wdown @ diag(...) @ J_rmsnorm(y)
        # Note xn = y * inv_rms ALREADY contains inv_rms, so d(xn)/dy = inv_rms * (I - xn xn^T / d)!
        J_rn = inv_rms * (I_d - np.outer(xn, xn) / d)
        J_h_xn = (dphi * up)[:, None] * Wgate + phi[:, None] * Wup
        J = I_d + (layer.Wdown @ J_h_xn) @ J_rn
        step = np.linalg.solve(J + 1e-10 * I_d, -res)
        # Backtracking line search
        alpha = 1.0
        for _ls in range(8):
            y_try = y + alpha * step
            f_try = layer_ffn_delta(layer, cfg, y_try[None, None, :])[0, 0]
            if float(np.linalg.norm((y_try + f_try) - z_tok)) < r_norm:
                y = y_try
                break
            alpha *= 0.5
        else:
            y = y + alpha * step
    return y


def _invert_attn_single_newton(
    layer: LayerWeights, cfg: TransformerConfig, Y_seq: np.ndarray, X0_seq: np.ndarray,
    tol: float = 1e-13, max_iters: int = 20,
) -> np.ndarray:
    """Causal token-by-token damped Newton solver in R^d for X + A_l(X) = Y_seq."""
    n, d = Y_seq.shape
    X = X0_seq.copy()
    eps_fd = 1e-7
    for pos in range(n):
        x = X[pos].copy()
        y_tgt = Y_seq[pos]
        scale_t = max(1.0, float(np.linalg.norm(y_tgt)))
        for _ in range(max_iters):
            X[pos] = x
            a_val = layer_attn_delta(layer, cfg, X[None, : pos + 1, :])[0, pos]
            res = (x + a_val) - y_tgt
            r_norm = float(np.linalg.norm(res))
            if r_norm <= tol * scale_t:
                break
            # Exact-ish central-diff Jacobian in R^d for token `pos` (only 2*d cheap 1-layer evals!)
            X_pert = np.repeat(X[None, : pos + 1, :], 2 * d, axis=0)
            for j in range(d):
                X_pert[2 * j, pos, j] += eps_fd
                X_pert[2 * j + 1, pos, j] -= eps_fd
            A_pert = layer_attn_delta(layer, cfg, X_pert)[:, pos, :]
            J = np.eye(d, dtype=np.float64) + ((A_pert[0::2] - A_pert[1::2]) / (2.0 * eps_fd)).T
            step = np.linalg.solve(J, -res)
            alpha = 1.0
            for _ls in range(8):
                x_try = x + alpha * step
                X[pos] = x_try
                a_try = layer_attn_delta(layer, cfg, X[None, : pos + 1, :])[0, pos]
                if float(np.linalg.norm((x_try + a_try) - y_tgt)) < r_norm:
                    x = x_try
                    break
                alpha *= 0.5
            else:
                x = x + alpha * step
        X[pos] = x
    return X


def invert_layer_offline(
    layer: LayerWeights,
    cfg: TransformerConfig,
    Z: np.ndarray,
    tol: float = 1e-13,
    max_fp_iters: int = 24,
    max_newton_iters: int = 20,
) -> Tuple[np.ndarray, float]:
    """Invert a single Transformer layer Phi_l(X) = Z completely OFFLINE (ZERO oracle queries!).

    Works for both large-scale inputs (eta >> 1, converging in ~4-6 vectorized fixed-point steps
    to < 1e-14 in < 1 ms) and normal-scale inputs (eta = 1, via causal damped Newton fallback).

    Args:
        layer: LayerWeights of the layer to invert.
        cfg:   TransformerConfig (providing eps_norm, d_head, rope_theta, activation).
        Z:     Target layer outputs of shape [B, n, d] or [n, d].

    Returns:
        X_inv:   Pre-image satisfying Phi_l(X_inv) == Z (same shape as Z).
        max_err: Maximum relative inversion residual ||Phi_l(X_inv) - Z|| / max(1, ||Z||).
    """
    single = (Z.ndim == 2)
    Zb = Z[None, :, :].astype(np.float64, copy=False) if single else Z.astype(np.float64, copy=False)
    B, n, d = Zb.shape
    scale_z = np.maximum(1.0, np.linalg.norm(Zb, axis=-1, keepdims=True))  # [B, n, 1]

    # --- Step 1: Invert FFN sublayer Y + F_l(Y) = Z ---
    Y = Zb.copy()
    for _ in range(max_fp_iters):
        Y_new = Zb - layer_ffn_delta(layer, cfg, Y)
        err = np.max(np.linalg.norm(Y_new - Y, axis=-1, keepdims=True) / scale_z)
        Y = Y_new
        if err < tol:
            break
    # Fallback damped Newton for any non-converged token (normal-scale eta=1 regime)
    res_ffn = np.linalg.norm((Y + layer_ffn_delta(layer, cfg, Y)) - Zb, axis=-1) / scale_z[..., 0]
    bad_ffn = np.argwhere(res_ffn > tol * 10.0)
    for b_idx, t_idx in bad_ffn:
        Y[b_idx, t_idx] = _invert_ffn_single_newton(
            layer, cfg, Zb[b_idx, t_idx], Zb[b_idx, t_idx], tol=tol, max_iters=max_newton_iters
        )

    # --- Step 2: Invert Attention sublayer X + A_l(X) = Y ---
    X = Y.copy()
    scale_y = np.maximum(1.0, np.linalg.norm(Y, axis=-1, keepdims=True))
    for _ in range(max_fp_iters):
        X_new = Y - layer_attn_delta(layer, cfg, X)
        err = np.max(np.linalg.norm(X_new - X, axis=-1, keepdims=True) / scale_y)
        X = X_new
        if err < tol:
            break
    res_attn = np.linalg.norm((X + layer_attn_delta(layer, cfg, X)) - Y, axis=-1) / scale_y[..., 0]
    bad_seqs = np.where(np.max(res_attn, axis=1) > tol * 10.0)[0]
    for b_idx in bad_seqs:
        X[b_idx] = _invert_attn_single_newton(
            layer, cfg, Y[b_idx], Y[b_idx], tol=tol, max_iters=max_newton_iters
        )

    # Final exact residual verification
    Y_chk = X + layer_attn_delta(layer, cfg, X)
    Z_chk = Y_chk + layer_ffn_delta(layer, cfg, Y_chk)
    max_rel = float(np.max(np.linalg.norm(Z_chk - Zb, axis=-1) / scale_z[..., 0]))
    return (X[0] if single else X), max_rel


# =============================================================================
# Generic Python Black-Box Oracle Adapter (GeGLU / Noisy / FP32 / Peeled!)
# =============================================================================

def _extrap_weights_f64(etas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lagrange extrapolation weights for c0, c1, c2 in f(u) = c0 + c1*u + c2*u^2 + ..., u=1/eta."""
    u = 1.0 / np.asarray(etas, dtype=np.float64)
    q = len(u)
    u_max = float(np.max(np.abs(u)))
    s = u / u_max
    V = np.vander(s, N=q, increasing=True).T  # V[p, j] = s[j]^p
    E = np.zeros((q, 3), dtype=np.float64)
    for p in range(min(3, q)):
        E[p, p] = 1.0
    W = np.linalg.solve(V, E)  # [q, 3]
    w0 = W[:, 0]
    w1 = W[:, 1] / u_max if q >= 2 else np.zeros(q)
    w2 = W[:, 2] / (u_max * u_max) if q >= 3 else np.zeros(q)
    return w0, w1, w2


def _taylor_weights_f64(t_nodes: np.ndarray, orders: Sequence[int]) -> np.ndarray:
    """Lagrange weights [len(orders), len(t_nodes)] extracting [t^k] coefficients."""
    t = np.asarray(t_nodes, dtype=np.float64)
    qt = len(t)
    t_max = float(np.max(np.abs(t)))
    s = t / t_max
    V = np.vander(s, N=qt, increasing=True).T
    E = np.zeros((qt, len(orders)), dtype=np.float64)
    for i, ord_k in enumerate(orders):
        if ord_k < qt:
            E[ord_k, i] = 1.0 / (t_max ** ord_k)
    W = np.linalg.solve(V, E)  # [qt, len(orders)]
    return W.T  # [len(orders), qt]


class PythonOracleAdapter:
    """Drop-in black-box oracle adapter matching TransformerOracle's exact API,
    powered by any raw evaluator `raw_fn(X_batch) -> Y_batch` in binary64.

    Supports:
      - GeGLU (GELU) and SwiGLU (SiLU) models
      - Optional additive Gaussian noise (`noise_std`) or IEEE binary32 output quantization (`fp32_quantize`)
      - Offline residual-inverted peeled oracles (`ResidualInvertedOracle`)
    """

    def __init__(
        self,
        config: TransformerConfig,
        raw_fn: Callable[[np.ndarray], np.ndarray],
        etas: Optional[np.ndarray] = None,
        noise_std: float = 0.0,
        fp32_quantize: bool = False,
        noise_seed: int = 999,
        chunk_size: int = 1024,
    ):
        self.config = config
        self._raw_fn = raw_fn
        self.prec_mode = 0  # pure binary64 semantics
        self.query_count: int = 0
        self.chunk_size = int(chunk_size)
        self.noise_std = float(noise_std)
        self.fp32_quantize = bool(fp32_quantize)
        self._rng = np.random.default_rng(noise_seed)
        self.out_dim = config.vocab_size if config.vocab_size > 0 else config.d
        self.subtract_residual = 0 if (config.has_final_norm or config.vocab_size > 0) else 1
        self.etas = (
            chebyshev_scales(q_scale=6, eta_min=180.0, eta_max=1400.0)
            if etas is None
            else np.ascontiguousarray(etas, dtype=np.float64)
        )

    def reset_query_count(self) -> None:
        self.query_count = 0

    def _corrupt(self, Y: np.ndarray) -> np.ndarray:
        if self.fp32_quantize:
            Y = Y.astype(np.float32).astype(np.float64)
        if self.noise_std > 0.0:
            Y = Y + self._rng.normal(0.0, self.noise_std, size=Y.shape)
        return Y

    def raw_eval(self, X: np.ndarray, count_queries: bool = True) -> np.ndarray:
        single = (X.ndim == 2)
        Xb = X[None, :, :] if single else X
        Xb = np.ascontiguousarray(Xb, dtype=np.float64)
        B = Xb.shape[0]
        chunks = []
        for s in range(0, B, self.chunk_size):
            e = min(B, s + self.chunk_size)
            chunks.append(self._corrupt(self._raw_fn(Xb[s:e])))
        Y = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        if count_queries:
            self.query_count += B
        return Y[0] if single else Y

    def eval_G0_G1(
        self,
        X: np.ndarray,
        need_G1: bool = False,
        need_G2: bool = False,
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        single = (X.ndim == 2)
        Xb = X[None, :, :] if single else X
        Xb = np.ascontiguousarray(Xb, dtype=np.float64)
        B, n, d = Xb.shape
        et = self.etas if etas is None else np.asarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)
        w0, w1, w2 = _extrap_weights_f64(et)

        G0 = np.zeros((B, n, self.out_dim), dtype=np.float64)
        G1 = np.zeros((B, n, self.out_dim), dtype=np.float64) if need_G1 else None
        G2 = np.zeros((B, n, self.out_dim), dtype=np.float64) if need_G2 else None

        for s_idx, eta in enumerate(et):
            Y = self.raw_eval(eta * Xb, count_queries=count_queries)
            R = (Y - eta * Xb) if sub_res else Y
            G0 += w0[s_idx] * R
            if G1 is not None:
                G1 += w1[s_idx] * R
            if G2 is not None:
                G2 += w2[s_idx] * R

        if single:
            return G0[0], (None if G1 is None else G1[0]), (None if G2 is None else G2[0])
        return G0, G1, G2

    def eval_G0(self, X: np.ndarray, etas: Optional[np.ndarray] = None) -> np.ndarray:
        return self.eval_G0_G1(X, need_G1=False, etas=etas)[0]

    def eval_spherical_taylor(
        self,
        anchors: np.ndarray,
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (1,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        anc = np.asarray(anchors, dtype=np.float64)
        dz = np.asarray(dirs, dtype=np.float64)
        tn = np.asarray(t_nodes, dtype=np.float64)
        et = self.etas if etas is None else np.asarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)

        n_anc, d = anc.shape
        n_dir = dz.shape[0]
        n_ord = len(orders)
        wt = _taylor_weights_f64(tn, orders)  # [n_ord, qt]
        out = np.zeros((n_ord, n_anc, n_dir, self.out_dim), dtype=np.float64)

        for ti, t in enumerate(tn):
            rad = np.sqrt(1.0 - (t * t) / float(d))
            # [n_anc, n_dir, 1, d] -> [n_anc * n_dir, 1, d]
            pts = (rad * anc[:, None, :] + t * dz[None, :, :]).reshape(n_anc * n_dir, 1, d)
            if sub_res:
                G0, _, _ = self.eval_G0_G1(pts, need_G1=False, etas=et, subtract_residual=1, count_queries=count_queries)
                val = G0[:, 0, :].reshape(n_anc, n_dir, self.out_dim)
            else:
                _, G1, _ = self.eval_G0_G1(pts, need_G1=True, etas=et, subtract_residual=0, count_queries=count_queries)
                val = G1[:, 0, :].reshape(n_anc, n_dir, self.out_dim)
            for oi in range(n_ord):
                if wt[oi, ti] != 0.0:
                    out[oi] += wt[oi, ti] * val
        return out

    def eval_attn_perturb(
        self,
        n: int,
        y_base: np.ndarray,
        pos_list: Sequence[int],
        dirs: np.ndarray,
        t_nodes: np.ndarray,
        orders: Sequence[int] = (1,),
        etas: Optional[np.ndarray] = None,
        subtract_residual: Optional[int] = None,
        count_queries: bool = True,
    ) -> np.ndarray:
        yb = np.asarray(y_base, dtype=np.float64)
        dz = np.asarray(dirs, dtype=np.float64)
        tn = np.asarray(t_nodes, dtype=np.float64)
        et = self.etas if etas is None else np.asarray(etas, dtype=np.float64)
        sub_res = self.subtract_residual if subtract_residual is None else int(subtract_residual)

        d = yb.shape[0]
        n_pos, n_dir, n_ord = len(pos_list), dz.shape[0], len(orders)
        wt = _taylor_weights_f64(tn, orders)
        out = np.zeros((n_ord, n_pos, n_dir, n, self.out_dim), dtype=np.float64)

        for ti, t in enumerate(tn):
            rad = np.sqrt(1.0 - (t * t) / float(d))
            X_batch = np.broadcast_to(yb[None, None, None, :], (n_pos, n_dir, n, d)).copy()
            for pi, pos in enumerate(pos_list):
                X_batch[pi, :, pos, :] = rad * yb[None, :] + t * dz
            X_flat = X_batch.reshape(n_pos * n_dir, n, d)
            if sub_res:
                G0, _, _ = self.eval_G0_G1(X_flat, need_G1=False, etas=et, subtract_residual=1, count_queries=count_queries)
                val = G0.reshape(n_pos, n_dir, n, self.out_dim)
            else:
                _, G1, _ = self.eval_G0_G1(X_flat, need_G1=True, etas=et, subtract_residual=0, count_queries=count_queries)
                val = G1.reshape(n_pos, n_dir, n, self.out_dim)
            for oi in range(n_ord):
                if wt[oi, ti] != 0.0:
                    out[oi] += wt[oi, ti] * val
        return out


class GeGLUOracle(PythonOracleAdapter):
    """Black-box oracle for GeGLU (GELU-gated) Transformers in pure binary64."""

    def __init__(
        self,
        model: TransformerModelPy,
        etas: Optional[np.ndarray] = None,
        noise_std: float = 0.0,
        fp32_quantize: bool = False,
    ):
        assert model.config.activation == "gelu", "Expected model.config.activation == 'gelu'"
        self.model = model
        super().__init__(
            config=model.config,
            raw_fn=lambda Xb: model.forward_numpy(Xb),
            etas=etas,
            noise_std=noise_std,
            fp32_quantize=fp32_quantize,
        )


class NoisyOracle(PythonOracleAdapter):
    """Wraps any TransformerOracle with FP32 quantization or additive Gaussian output noise."""

    def __init__(
        self,
        base_oracle,
        noise_std: float = 0.0,
        fp32_quantize: bool = False,
        etas: Optional[np.ndarray] = None,
        noise_seed: int = 999,
    ):
        self.base_oracle = base_oracle
        self.model = getattr(base_oracle, "model", None)
        super().__init__(
            config=base_oracle.config,
            raw_fn=lambda Xb: base_oracle.raw_eval(Xb, count_queries=True),
            etas=etas,
            noise_std=noise_std,
            fp32_quantize=fp32_quantize,
            noise_seed=noise_seed,
        )


class ResidualInvertedOracle(PythonOracleAdapter):
    """Exact (L-1)-layer black-box oracle obtained by OFFLINE Residual-Inversion Peeling!

    Given a black-box L-layer oracle F and a recovered outer layer:
      - peel_mode='bottom': peels Layer 1 -> exposes F_{2..L}(Z) = F(Phi_1^{-1}(Z))
      - peel_mode='top':    peels Layer L -> exposes F_{1..L-1}(X) = Phi_L^{-1}(F(X))
    Inversion uses ZERO extra oracle queries!
    """

    def __init__(
        self,
        base_oracle,
        peeled_layer: LayerWeights,
        peel_mode: str = "bottom",
        etas: Optional[np.ndarray] = None,
        inv_tol: float = 1e-13,
    ):
        assert peel_mode in ("bottom", "top")
        self.base_oracle = base_oracle
        self.peeled_layer = peeled_layer
        self.peel_mode = peel_mode
        self.inv_tol = inv_tol
        self.max_inversion_residual: float = 0.0
        self.inversion_calls: int = 0

        full_cfg = base_oracle.config
        assert full_cfg.L >= 2, "Need L >= 2 layers to peel one layer."
        sl = slice(1, full_cfg.L) if peel_mode == "bottom" else slice(0, full_cfg.L - 1)
        reduced_cfg = TransformerConfig(
            L=full_cfg.L - 1,
            d=full_cfg.d,
            d_head=full_cfg.d_head,
            H=list(full_cfg.H[sl]),
            H_kv=list(full_cfg.H_kv[sl]),
            d_ffn=list(full_cfg.d_ffn[sl]),
            eps_norm=full_cfg.eps_norm,
            eps_final=full_cfg.eps_final,
            rope_theta=full_cfg.rope_theta.copy(),
            has_final_norm=full_cfg.has_final_norm,
            vocab_size=full_cfg.vocab_size,
            use_biases=full_cfg.use_biases,
            use_rmsnorm_gains=False,
            activation=full_cfg.activation,
        )
        self._full_cfg = full_cfg

        def _peeled_raw(Xb: np.ndarray) -> np.ndarray:
            self.inversion_calls += 1
            if peel_mode == "bottom":
                X_pre, inv_err = invert_layer_offline(
                    peeled_layer, full_cfg, Xb, tol=self.inv_tol
                )
                if inv_err > self.max_inversion_residual:
                    self.max_inversion_residual = inv_err
                return base_oracle.raw_eval(X_pre, count_queries=True)
            else:
                Y_full = base_oracle.raw_eval(Xb, count_queries=True)
                Y_peeled, inv_err = invert_layer_offline(
                    peeled_layer, full_cfg, Y_full, tol=self.inv_tol
                )
                if inv_err > self.max_inversion_residual:
                    self.max_inversion_residual = inv_err
                return Y_peeled

        super().__init__(
            config=reduced_cfg,
            raw_fn=_peeled_raw,
            etas=etas,
        )
