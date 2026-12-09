"""Opt 4C: Normal-Scale (eta = 1) Matrix-Free Damped Gauss-Newton / LM Polishing.

Refines an algebraically extracted model (even from pure binary64 with ~1e-2..1e-4 initial error)
straight down to binary64 machine precision (~1e-13..1e-15) using only O(P / (n*d)) normal-scale
oracle queries (e.g., ~60-300 raw queries, ZERO large-eta scaling, ZERO finite differences).

Memory safety:
  - Uses exact analytic vectorized forward + backward (VJP) + forward-tangent (JVP) passes.
  - Matrix-free Gauss-Newton-CG: (J^T J + lam I) v = VJP(JVP(v)) + lam * v -> O(P) RAM (< 30 MB even for 6 layers!).
  - Supports standard models, Final-RMSNorm + Unembedding (Logits), GQA, additive biases, and unknown RoPE!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.special import erf

from ..model import LayerWeights, TransformerConfig, TransformerModelPy
from ..oracle import TransformerOracle


def _pack_params(model: TransformerModelPy, optimize_rope: bool = False) -> np.ndarray:
    parts = []
    for lw in model.layers:
        parts.extend([lw.WQ.ravel(), lw.WK.ravel(), lw.WV.ravel(), lw.WO.ravel(),
                      lw.Wgate.ravel(), lw.Wup.ravel(), lw.Wdown.ravel()])
        for b in (lw.bQ, lw.bK, lw.bV, lw.bO, lw.bgate, lw.bup, lw.bdown):
            if b is not None:
                parts.append(b.ravel())
    if model.W_unemb is not None:
        parts.append(model.W_unemb.ravel())
    if optimize_rope:
        parts.append(model.config.rope_theta.ravel())
    return np.concatenate(parts).astype(np.float64)


def _unpack_params(template: TransformerModelPy, theta: np.ndarray, optimize_rope: bool = False) -> TransformerModelPy:
    ptr = 0
    new_layers = []
    for lw in template.layers:
        def _take(arr):
            nonlocal ptr
            if arr is None:
                return None
            sz = arr.size
            out = theta[ptr : ptr + sz].reshape(arr.shape).copy()
            ptr += sz
            return out

        new_layers.append(LayerWeights(
            WQ=_take(lw.WQ), WK=_take(lw.WK), WV=_take(lw.WV), WO=_take(lw.WO),
            Wgate=_take(lw.Wgate), Wup=_take(lw.Wup), Wdown=_take(lw.Wdown),
            bQ=_take(lw.bQ), bK=_take(lw.bK), bV=_take(lw.bV), bO=_take(lw.bO),
            bgate=_take(lw.bgate), bup=_take(lw.bup), bdown=_take(lw.bdown),
        ))
    W_unemb = None
    if template.W_unemb is not None:
        sz = template.W_unemb.size
        W_unemb = theta[ptr : ptr + sz].reshape(template.W_unemb.shape).copy()
        ptr += sz
    rope_theta = template.config.rope_theta.copy()
    if optimize_rope:
        sz = rope_theta.size
        rope_theta = theta[ptr : ptr + sz].copy()
        ptr += sz
    assert ptr == theta.size
    cfg = TransformerConfig(
        L=template.config.L, d=template.config.d, d_head=template.config.d_head,
        H=list(template.config.H), H_kv=list(template.config.H_kv), d_ffn=list(template.config.d_ffn),
        eps_norm=template.config.eps_norm, eps_final=template.config.eps_final,
        rope_theta=rope_theta,
        has_final_norm=template.config.has_final_norm, vocab_size=template.config.vocab_size,
        use_biases=template.config.use_biases, use_rmsnorm_gains=False,
        activation=template.config.activation,
    )
    return TransformerModelPy(config=cfg, layers=new_layers, gamma_final=None, W_unemb=W_unemb)


def _rmsnorm_fwd_cache(x: np.ndarray, eps: float):
    """x: [B, n, d]. Returns (y, inv_rms [B, n, 1])."""
    ms = np.mean(x * x, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(ms + eps)
    return x * inv_rms, inv_rms


def _rmsnorm_jvp(x: np.ndarray, dx: np.ndarray, inv_rms: np.ndarray) -> np.ndarray:
    """Forward tangent of y = x * inv_rms where inv_rms = (mean(x^2)+eps)^{-1/2}."""
    d = x.shape[-1]
    y = x * inv_rms
    dot = np.sum(y * dx, axis=-1, keepdims=True) / d
    return inv_rms * dx - y * (inv_rms * dot)


def _rmsnorm_vjp(x: np.ndarray, dy: np.ndarray, inv_rms: np.ndarray) -> np.ndarray:
    """Backward adjoint of y = x * inv_rms (self-adjoint Jacobian!)."""
    return _rmsnorm_jvp(x, dy, inv_rms)


def _forward_with_cache(model: TransformerModelPy, X: np.ndarray):
    """Forward pass storing lightweight layer activations for exact VJP and JVP."""
    B, n, d = X.shape
    cfg = model.config
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
    ang = pos * cfg.rope_theta[None, :]
    rc, rs = np.cos(ang), np.sin(ang)
    causal_mask = np.triu(np.full((n, n), -np.inf, dtype=np.float64), k=1)

    cur = X.copy()
    layer_caches = []
    for l, lw in enumerate(model.layers):
        hl, hkvl = cfg.H[l], cfg.H_kv[l]
        g = hl // hkvl

        x_in_a = cur
        xn_a, inv_rms_a = _rmsnorm_fwd_cache(x_in_a, cfg.eps_norm)
        Q = np.einsum("bnd,hkd->bhnk", xn_a, lw.WQ) + (lw.bQ[None, :, None, :] if lw.bQ is not None else 0.0)
        K = np.einsum("bnd,hkd->bhnk", xn_a, lw.WK) + (lw.bK[None, :, None, :] if lw.bK is not None else 0.0)
        V = np.einsum("bnd,hkd->bhnk", xn_a, lw.WV) + (lw.bV[None, :, None, :] if lw.bV is not None else 0.0)

        Qr = np.empty_like(Q)
        Qr[..., 0::2] = rc * Q[..., 0::2] - rs * Q[..., 1::2]
        Qr[..., 1::2] = rs * Q[..., 0::2] + rc * Q[..., 1::2]
        Kr = np.empty_like(K)
        Kr[..., 0::2] = rc * K[..., 0::2] - rs * K[..., 1::2]
        Kr[..., 1::2] = rs * K[..., 0::2] + rc * K[..., 1::2]

        Kr_e = np.repeat(Kr, g, axis=1) if g > 1 else Kr
        V_e = np.repeat(V, g, axis=1) if g > 1 else V

        S = np.einsum("bhnk,bhsk->bhns", Qr, Kr_e) * inv_sqrt_dh + causal_mask
        S = S - np.max(S, axis=-1, keepdims=True)
        P = np.exp(S)
        P /= np.sum(P, axis=-1, keepdims=True)
        ctx = np.einsum("bhns,bhsk->bhnk", P, V_e)
        attn_out = np.einsum("bhnk,hdk->bnd", ctx, lw.WO) + (lw.bO[None, None, :] if lw.bO is not None else 0.0)
        x_mid = x_in_a + attn_out

        xn_f, inv_rms_f = _rmsnorm_fwd_cache(x_mid, cfg.eps_norm)
        gate = np.einsum("bnd,fd->bnf", xn_f, lw.Wgate) + (lw.bgate[None, None, :] if lw.bgate is not None else 0.0)
        up = np.einsum("bnd,fd->bnf", xn_f, lw.Wup) + (lw.bup[None, None, :] if lw.bup is not None else 0.0)
        if cfg.activation == "silu":
            pos_g = gate >= 0
            sig = np.empty_like(gate)
            sig[pos_g] = 1.0 / (1.0 + np.exp(-gate[pos_g]))
            eg = np.exp(gate[~pos_g])
            sig[~pos_g] = eg / (1.0 + eg)
            phi = gate * sig
            dphi = sig * (1.0 + gate * (1.0 - sig))
        elif cfg.activation == "gelu":
            erf_g = erf(gate / np.sqrt(2.0))
            phi = 0.5 * gate * (1.0 + erf_g)
            dphi = 0.5 * (1.0 + erf_g) + gate * (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * gate * gate)
        else:
            raise ValueError(f"Unsupported activation: {cfg.activation}")
        hid = phi * up
        ffn_out = np.einsum("bnf,df->bnd", hid, lw.Wdown) + (lw.bdown[None, None, :] if lw.bdown is not None else 0.0)
        cur = x_mid + ffn_out

        layer_caches.append((
            x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
            x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid,
        ))

    x_pre_final = cur
    inv_rms_final = None
    if cfg.has_final_norm:
        cur, inv_rms_final = _rmsnorm_fwd_cache(x_pre_final, cfg.eps_final)
    x_pre_unemb = cur
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        cur = np.einsum("bnd,vd->bnv", x_pre_unemb, model.W_unemb)

    cache = (rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_pre_unemb)
    return cur, cache


def _jvp_pass(
    model: TransformerModelPy, dmodel: TransformerModelPy, cache, optimize_rope: bool = False
) -> np.ndarray:
    """Exact forward-mode Jacobian-vector product J(theta) @ dtheta -> dY [B, n, out_dim]."""
    rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_pre_unemb = cache
    cfg = model.config
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    dtheta_rope = dmodel.config.rope_theta if optimize_rope else None
    # d(cos(u*th)) = -u * sin(u*th) * dth, d(sin(u*th)) = +u * cos(u*th) * dth
    if optimize_rope:
        drc = -pos * rs * dtheta_rope[None, :]
        drs = pos * rc * dtheta_rope[None, :]

    dcur = np.zeros_like(x_pre_final)
    for l, (lw, dlw, lc) in enumerate(zip(model.layers, dmodel.layers, layer_caches)):
        (x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
         x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid) = lc
        hl, hkvl = cfg.H[l], cfg.H_kv[l]
        g = hl // hkvl

        dxn_a = _rmsnorm_jvp(x_in_a, dcur, inv_rms_a)
        dQ = np.einsum("bnd,hkd->bhnk", dxn_a, lw.WQ) + np.einsum("bnd,hkd->bhnk", xn_a, dlw.WQ)
        dK = np.einsum("bnd,hkd->bhnk", dxn_a, lw.WK) + np.einsum("bnd,hkd->bhnk", xn_a, dlw.WK)
        dV = np.einsum("bnd,hkd->bhnk", dxn_a, lw.WV) + np.einsum("bnd,hkd->bhnk", xn_a, dlw.WV)
        if dlw.bQ is not None: dQ = dQ + dlw.bQ[None, :, None, :]
        if dlw.bK is not None: dK = dK + dlw.bK[None, :, None, :]
        if dlw.bV is not None: dV = dV + dlw.bV[None, :, None, :]

        dQr = np.empty_like(dQ)
        dQr[..., 0::2] = rc * dQ[..., 0::2] - rs * dQ[..., 1::2]
        dQr[..., 1::2] = rs * dQ[..., 0::2] + rc * dQ[..., 1::2]
        dKr = np.empty_like(dK)
        dKr[..., 0::2] = rc * dK[..., 0::2] - rs * dK[..., 1::2]
        dKr[..., 1::2] = rs * dK[..., 0::2] + rc * dK[..., 1::2]
        if optimize_rope:
            dQr[..., 0::2] += drc * Q[..., 0::2] - drs * Q[..., 1::2]
            dQr[..., 1::2] += drs * Q[..., 0::2] + drc * Q[..., 1::2]
            dKr[..., 0::2] += drc * K[..., 0::2] - drs * K[..., 1::2]
            dKr[..., 1::2] += drs * K[..., 0::2] + drc * K[..., 1::2]

        dKr_e = np.repeat(dKr, g, axis=1) if g > 1 else dKr
        dV_e = np.repeat(dV, g, axis=1) if g > 1 else dV

        dS = (np.einsum("bhnk,bhsk->bhns", dQr, Kr_e) + np.einsum("bhnk,bhsk->bhns", Qr, dKr_e)) * inv_sqrt_dh
        dS = np.tril(dS)
        dP = P * (dS - np.sum(P * dS, axis=-1, keepdims=True))
        dctx = np.einsum("bhns,bhsk->bhnk", dP, V_e) + np.einsum("bhns,bhsk->bhnk", P, dV_e)
        dattn = np.einsum("bhnk,hdk->bnd", dctx, lw.WO) + np.einsum("bhnk,hdk->bnd", ctx, dlw.WO)
        if dlw.bO is not None: dattn = dattn + dlw.bO[None, None, :]
        dx_mid = dcur + dattn

        dxn_f = _rmsnorm_jvp(x_mid, dx_mid, inv_rms_f)
        dgate = np.einsum("bnd,fd->bnf", dxn_f, lw.Wgate) + np.einsum("bnd,fd->bnf", xn_f, dlw.Wgate)
        dup = np.einsum("bnd,fd->bnf", dxn_f, lw.Wup) + np.einsum("bnd,fd->bnf", xn_f, dlw.Wup)
        if dlw.bgate is not None: dgate = dgate + dlw.bgate[None, None, :]
        if dlw.bup is not None: dup = dup + dlw.bup[None, None, :]
        dhid = (dphi * dgate) * up + phi * dup
        dffn = np.einsum("bnf,df->bnd", dhid, lw.Wdown) + np.einsum("bnf,df->bnd", hid, dlw.Wdown)
        if dlw.bdown is not None: dffn = dffn + dlw.bdown[None, None, :]
        dcur = dx_mid + dffn

    if cfg.has_final_norm:
        dcur = _rmsnorm_jvp(x_pre_final, dcur, inv_rms_final)
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        dcur = np.einsum("bnd,vd->bnv", dcur, model.W_unemb) + np.einsum("bnd,vd->bnv", x_pre_unemb, dmodel.W_unemb)
    return dcur


def _vjp_pass(
    model: TransformerModelPy, dY: np.ndarray, cache, optimize_rope: bool = False
) -> np.ndarray:
    """Exact reverse-mode vector-Jacobian product J(theta)^T @ dY -> flat grad [P]."""
    rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_pre_unemb = cache
    cfg = model.config
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    g_cur = dY.copy()
    g_unemb = None
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        g_unemb = np.einsum("bnv,bnd->vd", g_cur, x_pre_unemb)
        g_cur = np.einsum("bnv,vd->bnd", g_cur, model.W_unemb)
    if cfg.has_final_norm:
        g_cur = _rmsnorm_vjp(x_pre_final, g_cur, inv_rms_final)

    g_rope = np.zeros_like(cfg.rope_theta) if optimize_rope else None
    g_layers: List[LayerWeights] = [None] * cfg.L  # type: ignore

    for l in range(cfg.L - 1, -1, -1):
        lw = model.layers[l]
        (x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
         x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid) = layer_caches[l]
        hl, hkvl = cfg.H[l], cfg.H_kv[l]
        g = hl // hkvl

        # FFN backward
        g_Wdown = np.einsum("bnd,bnf->df", g_cur, hid)
        g_bdown = np.sum(g_cur, axis=(0, 1)) if lw.bdown is not None else None
        g_hid = np.einsum("bnd,df->bnf", g_cur, lw.Wdown)
        g_up = g_hid * phi
        g_gate = g_hid * up * dphi
        g_Wgate = np.einsum("bnf,bnd->fd", g_gate, xn_f)
        g_Wup = np.einsum("bnf,bnd->fd", g_up, xn_f)
        g_bgate = np.sum(g_gate, axis=(0, 1)) if lw.bgate is not None else None
        g_bup = np.sum(g_up, axis=(0, 1)) if lw.bup is not None else None
        g_xnf = np.einsum("bnf,fd->bnd", g_gate, lw.Wgate) + np.einsum("bnf,fd->bnd", g_up, lw.Wup)
        g_xmid = g_cur + _rmsnorm_vjp(x_mid, g_xnf, inv_rms_f)

        # Attention backward
        g_WO = np.einsum("bnd,bhnk->hdk", g_xmid, ctx)
        g_bO = np.sum(g_xmid, axis=(0, 1)) if lw.bO is not None else None
        g_ctx = np.einsum("bnd,hdk->bhnk", g_xmid, lw.WO)
        g_P = np.einsum("bhnk,bhsk->bhns", g_ctx, V_e)
        g_Ve = np.einsum("bhns,bhnk->bhsk", P, g_ctx)
        g_S = P * (g_P - np.sum(P * g_P, axis=-1, keepdims=True))
        g_S = np.tril(g_S) * inv_sqrt_dh

        g_Qr = np.einsum("bhns,bhsk->bhnk", g_S, Kr_e)
        g_Kre = np.einsum("bhns,bhnk->bhsk", g_S, Qr)

        if g > 1:
            g_Kr = g_Kre.reshape(g_Kre.shape[0], hkvl, g, g_Kre.shape[2], dh).sum(axis=2)
            g_V = g_Ve.reshape(g_Ve.shape[0], hkvl, g, g_Ve.shape[2], dh).sum(axis=2)
        else:
            g_Kr = g_Kre
            g_V = g_Ve

        # RoPE backward: inverse rotation R^T
        g_Q = np.empty_like(g_Qr)
        g_Q[..., 0::2] = rc * g_Qr[..., 0::2] + rs * g_Qr[..., 1::2]
        g_Q[..., 1::2] = -rs * g_Qr[..., 0::2] + rc * g_Qr[..., 1::2]
        g_K = np.empty_like(g_Kr)
        g_K[..., 0::2] = rc * g_Kr[..., 0::2] + rs * g_Kr[..., 1::2]
        g_K[..., 1::2] = -rs * g_Kr[..., 0::2] + rc * g_Kr[..., 1::2]

        if optimize_rope:
            # dQr_even/dth = -u * (rs*Q_even + rc*Q_odd) = -u * Qr_odd
            # dQr_odd/dth  = +u * (rc*Q_even - rs*Q_odd) = +u * Qr_even
            g_rope += np.sum(pos[None, None, :, :] * (g_Qr[..., 1::2] * Qr[..., 0::2] - g_Qr[..., 0::2] * Qr[..., 1::2]), axis=(0, 1, 2))
            g_rope += np.sum(pos[None, None, :, :] * (g_Kr[..., 1::2] * Kr[..., 0::2] - g_Kr[..., 0::2] * Kr[..., 1::2]), axis=(0, 1, 2))

        g_WQ = np.einsum("bhnk,bnd->hkd", g_Q, xn_a)
        g_WK = np.einsum("bhnk,bnd->hkd", g_K, xn_a)
        g_WV = np.einsum("bhnk,bnd->hkd", g_V, xn_a)
        g_bQ = np.sum(g_Q, axis=(0, 2)) if lw.bQ is not None else None
        g_bK = np.sum(g_K, axis=(0, 2)) if lw.bK is not None else None
        g_bV = np.sum(g_V, axis=(0, 2)) if lw.bV is not None else None

        g_xna = (
            np.einsum("bhnk,hkd->bnd", g_Q, lw.WQ)
            + np.einsum("bhnk,hkd->bnd", g_K, lw.WK)
            + np.einsum("bhnk,hkd->bnd", g_V, lw.WV)
        )
        g_cur = g_xmid + _rmsnorm_vjp(x_in_a, g_xna, inv_rms_a)

        g_layers[l] = LayerWeights(
            WQ=g_WQ, WK=g_WK, WV=g_WV, WO=g_WO,
            Wgate=g_Wgate, Wup=g_Wup, Wdown=g_Wdown,
            bQ=g_bQ, bK=g_bK, bV=g_bV, bO=g_bO,
            bgate=g_bgate, bup=g_bup, bdown=g_bdown,
        )

    parts = []
    for glw in g_layers:
        parts.extend([glw.WQ.ravel(), glw.WK.ravel(), glw.WV.ravel(), glw.WO.ravel(),
                      glw.Wgate.ravel(), glw.Wup.ravel(), glw.Wdown.ravel()])
        for b in (glw.bQ, glw.bK, glw.bV, glw.bO, glw.bgate, glw.bup, glw.bdown):
            if b is not None:
                parts.append(b.ravel())
    if g_unemb is not None:
        parts.append(g_unemb.ravel())
    if optimize_rope and g_rope is not None:
        parts.append(g_rope.ravel())
    return np.concatenate(parts)


@dataclass
class PolishReport:
    init_max_res: float
    final_max_res: float
    n_outer_iters: int
    n_queries: int


def polish_model_gauss_newton(
    oracle: TransformerOracle,
    model_init: TransformerModelPy,
    n_seqs: Optional[int] = None,
    seq_len: int = 8,
    max_iters: int = 2000,
    cg_max_iters: int = 120,
    optimize_rope: bool = False,
    target_res: float = 1e-12,
    seed: int = 777,
) -> Tuple[TransformerModelPy, PolishReport]:
    """Memory-safe (< 30 MB RAM) normal-scale (eta = 1) multi-stage dynamically-scaled L-BFGS-B
    + Matrix-Free Gauss-Newton-CG polisher!

    Dynamically re-scaling the least-squares objective by 1/loss between L-BFGS-B stages prevents
    float64 line-search underflow near loss ~ 1e-16 and drives errors all the way down to
    ~1e-12..1e-14 in pure binary64 using only O(P / (n*out_dim)) normal-scale oracle queries!
    """
    cfg = model_init.config
    d = cfg.d
    out_dim = oracle.out_dim
    theta = _pack_params(model_init, optimize_rope=optimize_rope)
    P = theta.size

    if n_seqs is None:
        # Strong overdetermination: ~2.6 * P scalar equations from normal-scale eta=1 queries
        n_seqs = max(48, int(np.ceil(2.6 * P / (seq_len * out_dim))))
        n_seqs = min(n_seqs, 420)

    rng = np.random.default_rng(seed)
    X_pol = rng.normal(0.0, 1.0, size=(n_seqs, seq_len, d))
    scales = rng.uniform(0.3, 3.0, size=(n_seqs, seq_len, 1))
    X_pol = X_pol / np.maximum(np.linalg.norm(X_pol, axis=-1, keepdims=True), 1e-12) * np.sqrt(d) * scales

    q_before = oracle.query_count
    Y_target = oracle.raw_eval(X_pol)  # Normal-scale eta=1 oracle queries!
    n_q = oracle.query_count - q_before

    cur_model = model_init
    Y_pred, cache = _forward_with_cache(cur_model, X_pol)
    res = Y_pred - Y_target
    cur_loss = 0.5 * float(np.sum(res * res))
    init_max_res = float(np.max(np.abs(res)))

    total_iters = 0
    # Split max_iters into up to 3 dynamically-rescaled L-BFGS-B stages (maxcor=60 keeps RAM < 25 MB)
    if max_iters > 0:
        b1 = max(1, max_iters // 2)
        b2 = max(1, max_iters // 4)
        b3 = max(1, max_iters - b1 - b2)
        stage_budgets = [b1, b2, b3] if max_iters >= 60 else [max_iters]
    else:
        stage_budgets = []
    for budget in stage_budgets:
        max_r = float(np.max(np.abs(res)))
        if max_r <= target_res:
            break
        # Dynamic rescale so initial loss of each stage is O(1.0) -> clean line search all the way to 1e-28!
        scale = 1.0 / max(cur_loss, 1e-28)
        scale = min(scale, 1e24)

        def _fun_grad(t):
            mc = _unpack_params(cur_model, t, optimize_rope=optimize_rope)
            Yp, ca = _forward_with_cache(mc, X_pol)
            r = Yp - Y_target
            loss_s = 0.5 * scale * float(np.sum(r * r))
            g_s = scale * _vjp_pass(mc, r, ca, optimize_rope=optimize_rope)
            return loss_s, g_s

        r_opt = minimize(
            _fun_grad,
            theta,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": budget, "maxcor": 60, "ftol": 1e-30, "gtol": 1e-14},
        )
        total_iters += int(r_opt.nit)
        cand_model = _unpack_params(cur_model, r_opt.x, optimize_rope=optimize_rope)
        Y_c, cache_c = _forward_with_cache(cand_model, X_pol)
        res_c = Y_c - Y_target
        loss_c = 0.5 * float(np.sum(res_c * res_c))
        if loss_c < cur_loss:
            theta, cur_model, Y_pred, cache, res, cur_loss = (
                r_opt.x.copy(), cand_model, Y_c, cache_c, res_c, loss_c
            )
        if r_opt.nit < 5:
            break

    # Final rapid Matrix-Free Gauss-Newton-CG steps (quadratic local convergence!)
    if float(np.max(np.abs(res))) > target_res and cg_max_iters > 0:
        lam = max(1e-14, 1e-6 * float(np.max(np.abs(res))))
        for _ in range(5):
            max_r = float(np.max(np.abs(res)))
            if max_r <= target_res:
                break
            g = -_vjp_pass(cur_model, res, cache, optimize_rope=optimize_rope)
            g_norm = float(np.linalg.norm(g))
            if g_norm < 1e-16:
                break
            cg_tol = 1e-4 * g_norm
            delta = np.zeros(P, dtype=np.float64)
            r_cg = g.copy()
            p_cg = r_cg.copy()
            rs_old = float(np.dot(r_cg, r_cg))
            for _ in range(cg_max_iters):
                Jp = _jvp_pass(cur_model, _unpack_params(cur_model, p_cg, optimize_rope=optimize_rope), cache, optimize_rope=optimize_rope)
                Ap = _vjp_pass(cur_model, Jp, cache, optimize_rope=optimize_rope) + lam * p_cg
                pAp = float(np.dot(p_cg, Ap))
                if pAp <= 1e-30:
                    break
                a = rs_old / pAp
                delta += a * p_cg
                r_cg -= a * Ap
                rs_new = float(np.dot(r_cg, r_cg))
                if np.sqrt(rs_new) < cg_tol:
                    break
                p_cg = r_cg + (rs_new / rs_old) * p_cg
                rs_old = rs_new
            for step_scale in (1.0, 0.5, 0.25):
                cand_theta = theta + step_scale * delta
                cand_model = _unpack_params(cur_model, cand_theta, optimize_rope=optimize_rope)
                Y_c, cache_c = _forward_with_cache(cand_model, X_pol)
                res_c = Y_c - Y_target
                loss_c = 0.5 * float(np.sum(res_c * res_c))
                if loss_c < cur_loss:
                    theta, cur_model, Y_pred, cache, res, cur_loss = (
                        cand_theta, cand_model, Y_c, cache_c, res_c, loss_c
                    )
                    lam = max(lam * 0.1, 1e-16)
                    break
            else:
                lam *= 10.0

    rep = PolishReport(
        init_max_res=init_max_res,
        final_max_res=float(np.max(np.abs(res))),
        n_outer_iters=total_iters,
        n_queries=n_q,
    )
    return cur_model, rep
