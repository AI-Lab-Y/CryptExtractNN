"""Opt 4C: Normal-Scale (eta = 1) Chunked Exact Full-Objective Matrix-Free L-BFGS-B + Gauss-Newton-CG.

Refines an algebraically extracted model straight down to binary64 precision using normal-scale
oracle queries (eta = 1, ZERO finite differences, ZERO artificial sequence-count caps).

Key features:
  - Full BLAS-3 DGEMM (`@` / `matmul`) vectorized forward, exact VJP (reverse-mode), and exact JVP (forward-mode).
  - Exact chunked full-objective accumulation across arbitrary `n_seqs = ceil(2.6 * P / (n * out_dim))`
    so even 20M-parameter 32-layer models evaluate the EXACT full objective with bounded working set.
  - Supports standard models, Final-RMSNorm (with or without unembedding / `gamma_final`), GQA,
    additive biases, SiLU/GELU activations, and unknown RoPE frequencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize
from scipy.special import erfc


def _erfc_subnormal_safe(u: np.ndarray) -> np.ndarray:
    """Evaluate erfc(u) preserving IEEE-754 double subnormals for u > 26 (matching C libm)."""
    is_scalar = (np.ndim(u) == 0)
    arr = np.asarray(u, dtype=np.float64)
    if is_scalar:
        uv = float(arr)
        return math.erfc(uv) if uv > 26.0 else float(erfc(uv))
    out = np.array(erfc(arr), dtype=np.float64)
    tail = arr > 26.0
    if np.any(tail):
        out[tail] = np.fromiter((math.erfc(float(v)) for v in arr[tail]), dtype=np.float64, count=int(np.sum(tail)))
    return out

from ..model import LayerWeights, TransformerConfig, TransformerModelPy
from ..oracle import TransformerOracle


def _pack_params(model: TransformerModelPy, optimize_rope: bool = False) -> np.ndarray:
    parts = []
    for lw in model.layers:
        parts.extend([
            lw.WQ.ravel(), lw.WK.ravel(), lw.WV.ravel(), lw.WO.ravel(),
            lw.Wgate.ravel(), lw.Wup.ravel(), lw.Wdown.ravel(),
        ])
        for b in (lw.bQ, lw.bK, lw.bV, lw.bO, lw.bgate, lw.bup, lw.bdown):
            if b is not None:
                parts.append(b.ravel())
    if model.gamma_final is not None:
        parts.append(model.gamma_final.ravel())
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
    gamma_final = None
    if template.gamma_final is not None:
        sz = template.gamma_final.size
        gamma_final = theta[ptr : ptr + sz].reshape(template.gamma_final.shape).copy()
        ptr += sz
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
        use_biases=template.config.use_biases,
        use_rmsnorm_gains=(gamma_final is not None),
        activation=template.config.activation,
    )
    return TransformerModelPy(config=cfg, layers=new_layers, gamma_final=gamma_final, W_unemb=W_unemb)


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
    """BLAS-3 vectorized forward pass storing layer activations for exact VJP and JVP."""
    B, n, d = X.shape
    Bn = B * n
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
        df = cfg.d_ffn[l]

        x_in_a = cur
        xn_a, inv_rms_a = _rmsnorm_fwd_cache(x_in_a, cfg.eps_norm)
        xn_a_2d = xn_a.reshape(Bn, d)

        Q = (xn_a_2d @ lw.WQ.reshape(hl * dh, d).T).reshape(B, n, hl, dh).transpose(0, 2, 1, 3)
        K = (xn_a_2d @ lw.WK.reshape(hkvl * dh, d).T).reshape(B, n, hkvl, dh).transpose(0, 2, 1, 3)
        V = (xn_a_2d @ lw.WV.reshape(hkvl * dh, d).T).reshape(B, n, hkvl, dh).transpose(0, 2, 1, 3)
        if lw.bQ is not None:
            Q = Q + lw.bQ[None, :, None, :]
        if lw.bK is not None:
            K = K + lw.bK[None, :, None, :]
        if lw.bV is not None:
            V = V + lw.bV[None, :, None, :]

        Qr = np.empty_like(Q)
        Qr[..., 0::2] = rc * Q[..., 0::2] - rs * Q[..., 1::2]
        Qr[..., 1::2] = rs * Q[..., 0::2] + rc * Q[..., 1::2]
        Kr = np.empty_like(K)
        Kr[..., 0::2] = rc * K[..., 0::2] - rs * K[..., 1::2]
        Kr[..., 1::2] = rs * K[..., 0::2] + rc * K[..., 1::2]

        Kr_e = np.repeat(Kr, g, axis=1) if g > 1 else Kr
        V_e = np.repeat(V, g, axis=1) if g > 1 else V

        S = np.matmul(Qr, Kr_e.transpose(0, 1, 3, 2)) * inv_sqrt_dh + causal_mask
        S = S - np.max(S, axis=-1, keepdims=True)
        P = np.exp(S)
        P /= np.sum(P, axis=-1, keepdims=True)
        ctx = np.matmul(P, V_e)  # [B, hl, n, dh]

        WO_2d = lw.WO.transpose(1, 0, 2).reshape(d, hl * dh)
        ctx_2d = ctx.transpose(0, 2, 1, 3).reshape(Bn, hl * dh)
        attn_out = (ctx_2d @ WO_2d.T).reshape(B, n, d)
        if lw.bO is not None:
            attn_out = attn_out + lw.bO[None, None, :]
        x_mid = x_in_a + attn_out

        xn_f, inv_rms_f = _rmsnorm_fwd_cache(x_mid, cfg.eps_norm)
        xn_f_2d = xn_f.reshape(Bn, d)
        gate = (xn_f_2d @ lw.Wgate.T).reshape(B, n, df)
        up = (xn_f_2d @ lw.Wup.T).reshape(B, n, df)
        if lw.bgate is not None:
            gate = gate + lw.bgate[None, None, :]
        if lw.bup is not None:
            up = up + lw.bup[None, None, :]

        if cfg.activation == "silu":
            pos_g = gate >= 0
            sig = np.empty_like(gate)
            sig[pos_g] = 1.0 / (1.0 + np.exp(-gate[pos_g]))
            eg = np.exp(gate[~pos_g])
            sig[~pos_g] = eg / (1.0 + eg)
            phi = gate * sig
            dphi = sig * (1.0 + gate * (1.0 - sig))
        elif cfg.activation == "gelu":
            erfc_neg = _erfc_subnormal_safe(-gate / np.sqrt(2.0))
            phi = 0.5 * gate * erfc_neg
            dphi = 0.5 * erfc_neg + gate * (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * gate * gate)
        else:
            raise ValueError(f"Unsupported activation: {cfg.activation}")
        hid = phi * up
        ffn_out = (hid.reshape(Bn, df) @ lw.Wdown.T).reshape(B, n, d)
        if lw.bdown is not None:
            ffn_out = ffn_out + lw.bdown[None, None, :]
        cur = x_mid + ffn_out

        layer_caches.append((
            x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
            x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid,
        ))

    x_pre_final = cur
    inv_rms_final = None
    x_norm_final = None
    if cfg.has_final_norm:
        x_norm_final, inv_rms_final = _rmsnorm_fwd_cache(x_pre_final, cfg.eps_final)
        cur = x_norm_final * model.gamma_final[None, None, :] if model.gamma_final is not None else x_norm_final
    x_pre_unemb = cur
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        cur = (x_pre_unemb.reshape(Bn, d) @ model.W_unemb.T).reshape(B, n, cfg.vocab_size)

    cache = (rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_norm_final, x_pre_unemb)
    return cur, cache


def _jvp_pass(
    model: TransformerModelPy, dmodel: TransformerModelPy, cache, optimize_rope: bool = False
) -> np.ndarray:
    """Exact BLAS-3 forward-mode Jacobian-vector product J(theta) @ dtheta -> dY [B, n, out_dim]."""
    rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_norm_final, x_pre_unemb = cache
    B, n, d = x_pre_final.shape
    Bn = B * n
    cfg = model.config
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)
    dtheta_rope = dmodel.config.rope_theta if optimize_rope else None
    if optimize_rope:
        drc = -pos * rs * dtheta_rope[None, :]
        drs = pos * rc * dtheta_rope[None, :]

    dcur = np.zeros_like(x_pre_final)
    for l, (lw, dlw, lc) in enumerate(zip(model.layers, dmodel.layers, layer_caches)):
        (x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
         x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid) = lc
        hl, hkvl = cfg.H[l], cfg.H_kv[l]
        g = hl // hkvl
        df = cfg.d_ffn[l]

        dxn_a = _rmsnorm_jvp(x_in_a, dcur, inv_rms_a)
        dxn_a_2d = dxn_a.reshape(Bn, d)
        xn_a_2d = xn_a.reshape(Bn, d)

        dQ = (
            dxn_a_2d @ lw.WQ.reshape(hl * dh, d).T + xn_a_2d @ dlw.WQ.reshape(hl * dh, d).T
        ).reshape(B, n, hl, dh).transpose(0, 2, 1, 3)
        dK = (
            dxn_a_2d @ lw.WK.reshape(hkvl * dh, d).T + xn_a_2d @ dlw.WK.reshape(hkvl * dh, d).T
        ).reshape(B, n, hkvl, dh).transpose(0, 2, 1, 3)
        dV = (
            dxn_a_2d @ lw.WV.reshape(hkvl * dh, d).T + xn_a_2d @ dlw.WV.reshape(hkvl * dh, d).T
        ).reshape(B, n, hkvl, dh).transpose(0, 2, 1, 3)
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

        dS = (
            np.matmul(dQr, Kr_e.transpose(0, 1, 3, 2))
            + np.matmul(Qr, dKr_e.transpose(0, 1, 3, 2))
        ) * inv_sqrt_dh
        dS = np.tril(dS)
        dP = P * (dS - np.sum(P * dS, axis=-1, keepdims=True))
        dctx = np.matmul(dP, V_e) + np.matmul(P, dV_e)

        WO_2d = lw.WO.transpose(1, 0, 2).reshape(d, hl * dh)
        dWO_2d = dlw.WO.transpose(1, 0, 2).reshape(d, hl * dh)
        dctx_2d = dctx.transpose(0, 2, 1, 3).reshape(Bn, hl * dh)
        ctx_2d = ctx.transpose(0, 2, 1, 3).reshape(Bn, hl * dh)
        dattn = (dctx_2d @ WO_2d.T + ctx_2d @ dWO_2d.T).reshape(B, n, d)
        if dlw.bO is not None: dattn = dattn + dlw.bO[None, None, :]
        dx_mid = dcur + dattn

        dxn_f = _rmsnorm_jvp(x_mid, dx_mid, inv_rms_f)
        dxn_f_2d = dxn_f.reshape(Bn, d)
        xn_f_2d = xn_f.reshape(Bn, d)
        dgate = (dxn_f_2d @ lw.Wgate.T + xn_f_2d @ dlw.Wgate.T).reshape(B, n, df)
        dup = (dxn_f_2d @ lw.Wup.T + xn_f_2d @ dlw.Wup.T).reshape(B, n, df)
        if dlw.bgate is not None: dgate = dgate + dlw.bgate[None, None, :]
        if dlw.bup is not None: dup = dup + dlw.bup[None, None, :]
        dhid = (dphi * dgate) * up + phi * dup
        dffn = (dhid.reshape(Bn, df) @ lw.Wdown.T + hid.reshape(Bn, df) @ dlw.Wdown.T).reshape(B, n, d)
        if dlw.bdown is not None: dffn = dffn + dlw.bdown[None, None, :]
        dcur = dx_mid + dffn

    if cfg.has_final_norm:
        dcur_norm = _rmsnorm_jvp(x_pre_final, dcur, inv_rms_final)
        if model.gamma_final is not None:
            dcur = dcur_norm * model.gamma_final[None, None, :] + x_norm_final * dmodel.gamma_final[None, None, :]
        else:
            dcur = dcur_norm
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        dcur = (
            dcur.reshape(Bn, d) @ model.W_unemb.T + x_pre_unemb.reshape(Bn, d) @ dmodel.W_unemb.T
        ).reshape(B, n, cfg.vocab_size)
    return dcur


def _vjp_pass(
    model: TransformerModelPy, dY: np.ndarray, cache, optimize_rope: bool = False
) -> np.ndarray:
    """Exact BLAS-3 reverse-mode vector-Jacobian product J(theta)^T @ dY -> flat grad [P]."""
    rc, rs, pos, layer_caches, x_pre_final, inv_rms_final, x_norm_final, x_pre_unemb = cache
    B, n, d = x_pre_final.shape
    Bn = B * n
    cfg = model.config
    dh = cfg.d_head
    inv_sqrt_dh = 1.0 / np.sqrt(dh)

    g_cur = dY.copy()
    g_unemb = None
    if cfg.vocab_size > 0 and model.W_unemb is not None:
        g_cur_2d = g_cur.reshape(Bn, cfg.vocab_size)
        g_unemb = g_cur_2d.T @ x_pre_unemb.reshape(Bn, d)
        g_cur = (g_cur_2d @ model.W_unemb).reshape(B, n, d)

    g_gamma_final = None
    if cfg.has_final_norm:
        if model.gamma_final is not None:
            g_gamma_final = np.sum(g_cur * x_norm_final, axis=(0, 1))
            g_cur = g_cur * model.gamma_final[None, None, :]
        g_cur = _rmsnorm_vjp(x_pre_final, g_cur, inv_rms_final)

    g_rope = np.zeros_like(cfg.rope_theta) if optimize_rope else None
    g_layers: List[LayerWeights] = [None] * cfg.L  # type: ignore

    for l in range(cfg.L - 1, -1, -1):
        lw = model.layers[l]
        (x_in_a, xn_a, inv_rms_a, Q, K, Qr, Kr, Kr_e, V_e, P, ctx,
         x_mid, xn_f, inv_rms_f, gate, up, phi, dphi, hid) = layer_caches[l]
        hl, hkvl = cfg.H[l], cfg.H_kv[l]
        g = hl // hkvl
        df = cfg.d_ffn[l]

        # FFN backward (pure BLAS-3 DGEMM!)
        g_cur_2d = g_cur.reshape(Bn, d)
        hid_2d = hid.reshape(Bn, df)
        xn_f_2d = xn_f.reshape(Bn, d)

        g_Wdown = g_cur_2d.T @ hid_2d
        g_bdown = np.sum(g_cur, axis=(0, 1)) if lw.bdown is not None else None
        g_hid = (g_cur_2d @ lw.Wdown).reshape(B, n, df)
        g_up = g_hid * phi
        g_gate = g_hid * up * dphi
        g_gate_2d = g_gate.reshape(Bn, df)
        g_up_2d = g_up.reshape(Bn, df)
        g_Wgate = g_gate_2d.T @ xn_f_2d
        g_Wup = g_up_2d.T @ xn_f_2d
        g_bgate = np.sum(g_gate, axis=(0, 1)) if lw.bgate is not None else None
        g_bup = np.sum(g_up, axis=(0, 1)) if lw.bup is not None else None
        g_xnf = (g_gate_2d @ lw.Wgate + g_up_2d @ lw.Wup).reshape(B, n, d)
        g_xmid = g_cur + _rmsnorm_vjp(x_mid, g_xnf, inv_rms_f)

        # Attention backward (pure BLAS-3 DGEMM!)
        g_xmid_2d = g_xmid.reshape(Bn, d)
        ctx_2d = ctx.transpose(0, 2, 1, 3).reshape(Bn, hl * dh)
        WO_2d = lw.WO.transpose(1, 0, 2).reshape(d, hl * dh)
        g_WO = (g_xmid_2d.T @ ctx_2d).reshape(d, hl, dh).transpose(1, 0, 2)
        g_bO = np.sum(g_xmid, axis=(0, 1)) if lw.bO is not None else None
        g_ctx = (g_xmid_2d @ WO_2d).reshape(B, n, hl, dh).transpose(0, 2, 1, 3)

        g_P = np.matmul(g_ctx, V_e.transpose(0, 1, 3, 2))
        g_Ve = np.matmul(P.transpose(0, 1, 3, 2), g_ctx)
        g_S = P * (g_P - np.sum(P * g_P, axis=-1, keepdims=True))
        g_S = np.tril(g_S) * inv_sqrt_dh

        g_Qr = np.matmul(g_S, Kr_e)
        g_Kre = np.matmul(g_S.transpose(0, 1, 3, 2), Qr)

        if g > 1:
            g_Kr = g_Kre.reshape(B, hkvl, g, n, dh).sum(axis=2)
            g_V = g_Ve.reshape(B, hkvl, g, n, dh).sum(axis=2)
        else:
            g_Kr = g_Kre
            g_V = g_Ve

        g_Q = np.empty_like(g_Qr)
        g_Q[..., 0::2] = rc * g_Qr[..., 0::2] + rs * g_Qr[..., 1::2]
        g_Q[..., 1::2] = -rs * g_Qr[..., 0::2] + rc * g_Qr[..., 1::2]
        g_K = np.empty_like(g_Kr)
        g_K[..., 0::2] = rc * g_Kr[..., 0::2] + rs * g_Kr[..., 1::2]
        g_K[..., 1::2] = -rs * g_Kr[..., 0::2] + rc * g_Kr[..., 1::2]

        if optimize_rope:
            g_rope += np.sum(pos[None, None, :, :] * (g_Qr[..., 1::2] * Qr[..., 0::2] - g_Qr[..., 0::2] * Qr[..., 1::2]), axis=(0, 1, 2))
            g_rope += np.sum(pos[None, None, :, :] * (g_Kr[..., 1::2] * Kr[..., 0::2] - g_Kr[..., 0::2] * Kr[..., 1::2]), axis=(0, 1, 2))

        xn_a_2d = xn_a.reshape(Bn, d)
        g_Q_2d = g_Q.transpose(0, 2, 1, 3).reshape(Bn, hl * dh)
        g_K_2d = g_K.transpose(0, 2, 1, 3).reshape(Bn, hkvl * dh)
        g_V_2d = g_V.transpose(0, 2, 1, 3).reshape(Bn, hkvl * dh)

        g_WQ = (g_Q_2d.T @ xn_a_2d).reshape(hl, dh, d)
        g_WK = (g_K_2d.T @ xn_a_2d).reshape(hkvl, dh, d)
        g_WV = (g_V_2d.T @ xn_a_2d).reshape(hkvl, dh, d)
        g_bQ = np.sum(g_Q, axis=(0, 2)) if lw.bQ is not None else None
        g_bK = np.sum(g_K, axis=(0, 2)) if lw.bK is not None else None
        g_bV = np.sum(g_V, axis=(0, 2)) if lw.bV is not None else None

        g_xna = (
            g_Q_2d @ lw.WQ.reshape(hl * dh, d)
            + g_K_2d @ lw.WK.reshape(hkvl * dh, d)
            + g_V_2d @ lw.WV.reshape(hkvl * dh, d)
        ).reshape(B, n, d)
        g_cur = g_xmid + _rmsnorm_vjp(x_in_a, g_xna, inv_rms_a)

        g_layers[l] = LayerWeights(
            WQ=g_WQ, WK=g_WK, WV=g_WV, WO=g_WO,
            Wgate=g_Wgate, Wup=g_Wup, Wdown=g_Wdown,
            bQ=g_bQ, bK=g_bK, bV=g_bV, bO=g_bO,
            bgate=g_bgate, bup=g_bup, bdown=g_bdown,
        )

    parts = []
    for glw in g_layers:
        parts.extend([
            glw.WQ.ravel(), glw.WK.ravel(), glw.WV.ravel(), glw.WO.ravel(),
            glw.Wgate.ravel(), glw.Wup.ravel(), glw.Wdown.ravel(),
        ])
        for b in (glw.bQ, glw.bK, glw.bV, glw.bO, glw.bgate, glw.bup, glw.bdown):
            if b is not None:
                parts.append(b.ravel())
    if g_gamma_final is not None:
        parts.append(g_gamma_final.ravel())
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
    lbfgs_iters: int = 0
    gn_outer_iters: int = 0
    gn_cg_iters: int = 0
    n_seqs_requested: int = 0
    n_seqs_used: int = 0
    batch_chunk: int = 0


def _lbfgs_64bit(
    fun_grad,
    x0: np.ndarray,
    maxiter: int = 80,
    maxcor: int = 24,
    gtol: float = 1e-14,
) -> Tuple[np.ndarray, int]:
    """Pure-NumPy 64-bit-indexed Two-Loop L-BFGS with Armijo backtracking line search.

    Immune to SciPy's signed 32-bit `lbfgsb.c` workspace offset overflow (which triggers
    above P ~ 11.6M at maxcor=80, e.g. 24L-48L width-256 normal Transformers).
    """
    x = x0.copy()
    f, g = fun_grad(x)
    s_hist: List[np.ndarray] = []
    y_hist: List[np.ndarray] = []
    rho_hist: List[float] = []
    nit = 0

    for _ in range(maxiter):
        g_norm = float(np.linalg.norm(g))
        if not np.isfinite(f) or not np.isfinite(g_norm) or g_norm <= gtol:
            break
        q = g.copy()
        k = len(s_hist)
        alphas = [0.0] * k
        for i in range(k - 1, -1, -1):
            a = rho_hist[i] * float(np.dot(s_hist[i], q))
            alphas[i] = a
            q -= a * y_hist[i]
        if k > 0:
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = (1.0 / (rho_hist[-1] * yy)) if yy > 1e-30 else 1.0
            r = gamma * q
        else:
            # Exact quadratic Cauchy initial step scale: handles steep scaled objectives near a solution!
            cauchy = 2.0 * max(f, 1e-30) / max(g_norm * g_norm, 1e-30)
            r = q * min(1.0 / max(g_norm, 1.0), cauchy)
        for i in range(k):
            beta = rho_hist[i] * float(np.dot(y_hist[i], r))
            r += s_hist[i] * (alphas[i] - beta)
        p = -r
        slope = float(np.dot(g, p))
        if slope >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            cauchy = 2.0 * max(f, 1e-30) / max(g_norm * g_norm, 1e-30)
            p = -g * min(1.0 / max(g_norm, 1.0), cauchy)
            slope = float(np.dot(g, p))

        step = 1.0
        accepted = False
        f_new, g_new, x_new = f, g, x
        for _ls in range(30):
            x_c = x + step * p
            f_c, g_c = fun_grad(x_c)
            if np.isfinite(f_c) and f_c <= f + 1e-4 * step * slope:
                x_new, f_new, g_new = x_c, f_c, g_c
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        nit += 1
        s_vec = x_new - x
        y_vec = g_new - g
        sy = float(np.dot(s_vec, y_vec))
        sn = float(np.linalg.norm(s_vec))
        yn = float(np.linalg.norm(y_vec))
        if sy > 1e-18 * sn * yn:
            if len(s_hist) == maxcor:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)
        x, f, g = x_new, f_new, g_new
        if sn <= 1e-15 * max(1.0, float(np.linalg.norm(x))):
            break
    return x, nit


def polish_model_gauss_newton(
    oracle: TransformerOracle,
    model_init: TransformerModelPy,
    n_seqs: Optional[int] = None,
    seq_len: Optional[int] = None,
    max_iters: int = 2000,
    cg_max_iters: int = 120,
    optimize_rope: bool = False,
    target_res: float = 1e-12,
    seed: int = 777,
) -> Tuple[TransformerModelPy, PolishReport]:
    """Exact Chunked Full-Objective Normal-Scale (eta = 1) Multi-Stage L-BFGS + Matrix-Free GN-CG Polisher!

    Automatically absorbs any unabsorbed per-layer RMSNorm gains prior to optimization so
    forward/VJP/JVP remain exact, removes artificial sequence-count caps (`n_seqs <= 420`),
    and automatically switches to 64-bit-indexed Two-Loop L-BFGS whenever SciPy's signed
    32-bit `lbfgsb.c` workspace offset would approach `INT32_MAX`!
    """
    if any((lw.gamma_attn is not None or lw.gamma_ffn is not None) for lw in model_init.layers):
        model_init = model_init.absorb_rmsnorm_gains()
    cfg = model_init.config
    d = cfg.d
    out_dim = oracle.out_dim
    theta = _pack_params(model_init, optimize_rope=optimize_rope)
    P = theta.size

    scipy_maxcor = 80
    scipy_ws_needed = (2 * scipy_maxcor + 12) * P + 11 * scipy_maxcor * scipy_maxcor + 8 * scipy_maxcor
    use_lbfgs_64 = scipy_ws_needed >= 2_000_000_000

    if seq_len is None:
        seq_len = 16 if P >= 2_000_000 else 12

    n_seqs_req = max(48, int(np.ceil(2.6 * P / (seq_len * out_dim)))) if n_seqs is None else int(n_seqs)
    n_seqs_use = n_seqs_req

    # Compute chunk size keeping per-chunk activation cache <= 1 GiB (exact full objective, zero cap!)
    bytes_per_seq = max(
        1,
        sum(
            seq_len * (5 * df + 4 * d + 8 * hl * cfg.d_head + 2 * hl * seq_len) * 8
            for hl, df in zip(cfg.H, cfg.d_ffn)
        ),
    )
    batch_chunk = max(8, min(n_seqs_use, int((1024 * 1024 * 1024) // bytes_per_seq)))
    keep_cache_for_gn = (n_seqs_use * bytes_per_seq <= 3 * 1024 * 1024 * 1024)

    rng = np.random.default_rng(seed)
    X_pol = rng.normal(0.0, 1.0, size=(n_seqs_use, seq_len, d))
    scales = rng.uniform(0.3, 3.0, size=(n_seqs_use, seq_len, 1))
    X_pol = X_pol / np.maximum(np.linalg.norm(X_pol, axis=-1, keepdims=True), 1e-12) * np.sqrt(d) * scales

    q_before = oracle.query_count
    Y_target = oracle.raw_eval(X_pol)
    n_q = oracle.query_count - q_before

    def _eval_loss_maxr(model_c: TransformerModelPy) -> Tuple[float, float]:
        loss_tot = 0.0
        max_r = 0.0
        for s0 in range(0, n_seqs_use, batch_chunk):
            s1 = min(n_seqs_use, s0 + batch_chunk)
            Yp, _ = _forward_with_cache(model_c, X_pol[s0:s1])
            r = Yp - Y_target[s0:s1]
            loss_tot += 0.5 * float(np.sum(r * r))
            mr = float(np.max(np.abs(r)))
            if mr > max_r:
                max_r = mr
        return loss_tot, max_r

    def _eval_loss_grad_maxr(model_c: TransformerModelPy, save_caches: bool = False):
        loss_tot = 0.0
        max_r = 0.0
        grad_tot = np.zeros(P, dtype=np.float64)
        caches = [] if save_caches else None
        for s0 in range(0, n_seqs_use, batch_chunk):
            s1 = min(n_seqs_use, s0 + batch_chunk)
            Yp, ca = _forward_with_cache(model_c, X_pol[s0:s1])
            r = Yp - Y_target[s0:s1]
            loss_tot += 0.5 * float(np.sum(r * r))
            mr = float(np.max(np.abs(r)))
            if mr > max_r:
                max_r = mr
            grad_tot += _vjp_pass(model_c, r, ca, optimize_rope=optimize_rope)
            if save_caches:
                caches.append((s0, s1, ca))
        return loss_tot, grad_tot, max_r, caches

    cur_model = model_init
    cur_loss, cur_max_res = _eval_loss_maxr(cur_model)
    init_max_res = cur_max_res

    lbfgs_iters = 0
    if max_iters > 0 and cur_max_res > target_res:
        b1 = max(1, max_iters // 2)
        b2 = max(1, max_iters // 4)
        b3 = max(1, max_iters - b1 - b2)
        stage_budgets = [b1, b2, b3] if max_iters >= 60 else [max_iters]
    else:
        stage_budgets = []

    for budget in stage_budgets:
        if cur_max_res <= target_res:
            break
        scale = min(1.0 / max(cur_loss, 1e-28), 1e24)

        def _fun_grad(t):
            mc = _unpack_params(cur_model, t, optimize_rope=optimize_rope)
            l_val, g_val, _, _ = _eval_loss_grad_maxr(mc, save_caches=False)
            return scale * l_val, scale * g_val

        if use_lbfgs_64:
            x_opt, nit_stage = _lbfgs_64bit(_fun_grad, theta, maxiter=budget, maxcor=24, gtol=1e-14)
        else:
            r_opt = minimize(
                _fun_grad,
                theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": budget, "maxcor": scipy_maxcor, "ftol": 0.0, "gtol": 1e-14},
            )
            x_opt, nit_stage = r_opt.x, int(r_opt.nit)
        lbfgs_iters += nit_stage
        cand_model = _unpack_params(cur_model, x_opt, optimize_rope=optimize_rope)
        loss_c, maxr_c = _eval_loss_maxr(cand_model)
        if loss_c < cur_loss:
            theta, cur_model, cur_loss, cur_max_res = x_opt.copy(), cand_model, loss_c, maxr_c
        if nit_stage < 5:
            break

    # Final rapid Matrix-Free Gauss-Newton-CG steps (exact chunked full-objective!)
    gn_outer_iters = 0
    gn_cg_iters = 0
    if cur_max_res > target_res and cg_max_iters > 0:
        lam = max(1e-14, 1e-6 * cur_max_res)
        for _ in range(5):
            if cur_max_res <= target_res:
                break
            gn_outer_iters += 1
            _, g_pos, _, saved_caches = _eval_loss_grad_maxr(cur_model, save_caches=keep_cache_for_gn)
            g = -g_pos
            g_norm = float(np.linalg.norm(g))
            if g_norm < 1e-16:
                break
            cg_tol = 1e-4 * g_norm
            delta = np.zeros(P, dtype=np.float64)
            r_cg = g.copy()
            p_cg = r_cg.copy()
            rs_old = float(np.dot(r_cg, r_cg))

            for _ in range(cg_max_iters):
                gn_cg_iters += 1
                dp_model = _unpack_params(cur_model, p_cg, optimize_rope=optimize_rope)
                Ap = lam * p_cg
                if saved_caches is not None:
                    for _, _, ca in saved_caches:
                        Jp = _jvp_pass(cur_model, dp_model, ca, optimize_rope=optimize_rope)
                        Ap += _vjp_pass(cur_model, Jp, ca, optimize_rope=optimize_rope)
                else:
                    for s0 in range(0, n_seqs_use, batch_chunk):
                        s1 = min(n_seqs_use, s0 + batch_chunk)
                        _, ca = _forward_with_cache(cur_model, X_pol[s0:s1])
                        Jp = _jvp_pass(cur_model, dp_model, ca, optimize_rope=optimize_rope)
                        Ap += _vjp_pass(cur_model, Jp, ca, optimize_rope=optimize_rope)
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

            saved_caches = None
            for step_scale in (1.0, 0.5, 0.25):
                cand_theta = theta + step_scale * delta
                cand_model = _unpack_params(cur_model, cand_theta, optimize_rope=optimize_rope)
                loss_c, maxr_c = _eval_loss_maxr(cand_model)
                if loss_c < cur_loss:
                    theta, cur_model, cur_loss, cur_max_res = cand_theta, cand_model, loss_c, maxr_c
                    lam = max(lam * 0.1, 1e-16)
                    break
            else:
                lam *= 10.0

    rep = PolishReport(
        init_max_res=init_max_res,
        final_max_res=cur_max_res,
        n_outer_iters=lbfgs_iters,
        n_queries=n_q,
        lbfgs_iters=lbfgs_iters,
        gn_outer_iters=gn_outer_iters,
        gn_cg_iters=gn_cg_iters,
        n_seqs_requested=n_seqs_req,
        n_seqs_used=n_seqs_use,
        batch_chunk=batch_chunk,
    )
    return cur_model, rep
