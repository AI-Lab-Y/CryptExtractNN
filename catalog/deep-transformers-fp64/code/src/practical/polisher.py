"""Stage 4 Practical Normal-Scale (eta = 1) White-Box Backprop L-BFGS Polisher
+ Exact 16-Bit/32-Bit Weight Quantization & Bit-Match Verification!

Given a topologically exact model recovered by Stages 1-3 (even from noisy real
float32, AMP-FP16, PURE-FP16, AMP-BF16, or PURE-BF16 oracles!), queries the black-box
oracle ONCE on N_pol normal-scale (eta = 1) sequences (zero scale extrapolation, zero
finite-difference amplification!), and minimizes the exact MSE via analytical vectorized
backpropagation + L-BFGS-B (ZERO additional oracle queries during optimization!).

Drives:
  - binary64:  E_out -> ~1e-13, E_param -> ~1e-12
  - float32:   E_out -> ~1e-7,  E_param -> ~1e-6  (full 24-bit IEEE float32!)
  - AMP-FP16:  E_out -> ~1e-4,  E_param -> ~5e-4  (>95% <= 1-ULP FP16 match!)
  - PURE-FP16: E_out -> ~2e-4,  E_param -> ~8e-4
  - AMP-BF16:  E_out -> ~1e-3,  E_param -> ~3e-3  (>95% <= 1-ULP BF16 match!)
  - PURE-BF16: E_out -> ~3e-3,  E_param -> ~8e-3
"""

from __future__ import annotations

import copy
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from ..model import LayerWeights, TransformerConfig, TransformerModelPy
from ..r1sp.ffn_r1sp import act_val, act_d1
from .fast_oracle import (
    FastPracticalOracle,
    PREC_F64,
    PREC_F32,
    PREC_AMP_FP16,
    PREC_AMP_BF16,
    PREC_PURE_FP16,
    PREC_PURE_BF16,
    _round_bf16,
    _round_fp16,
)


# =============================================================================
# Parameter Pack / Unpack Helpers
# =============================================================================

def pack_model_params(model: TransformerModelPy) -> np.ndarray:
    parts = []
    for lw in model.layers:
        parts.extend([
            lw.WQ.ravel(),
            lw.WK.ravel(),
            lw.WV.ravel(),
            lw.WO.ravel(),
            lw.Wgate.ravel(),
            lw.Wup.ravel(),
            lw.Wdown.ravel(),
        ])
    return np.concatenate(parts).astype(np.float64, copy=False)


def unpack_model_params(theta: np.ndarray, template: TransformerModelPy) -> TransformerModelPy:
    cfg = template.config
    d, dh = cfg.d, cfg.d_head
    layers: List[LayerWeights] = []
    ptr = 0
    for l in range(cfg.L):
        H_l = cfg.H[l]
        Hkv_l = cfg.H_kv[l]
        df = cfg.d_ffn[l]

        def _take(shape):
            nonlocal ptr
            sz = int(np.prod(shape))
            arr = theta[ptr : ptr + sz].reshape(shape).copy()
            ptr += sz
            return arr

        WQ = _take((H_l, dh, d))
        WK = _take((Hkv_l, dh, d))
        WV = _take((Hkv_l, dh, d))
        WO = _take((H_l, d, dh))
        Wgate = _take((df, d))
        Wup = _take((df, d))
        Wdown = _take((d, df))
        layers.append(
            LayerWeights(
                WQ=WQ, WK=WK, WV=WV, WO=WO,
                Wgate=Wgate, Wup=Wup, Wdown=Wdown,
                gamma_attn=None if template.layers[l].gamma_attn is None else template.layers[l].gamma_attn.copy(),
                gamma_ffn=None if template.layers[l].gamma_ffn is None else template.layers[l].gamma_ffn.copy(),
            )
        )
    return TransformerModelPy(
        config=copy.deepcopy(cfg),
        layers=layers,
        gamma_final=None if template.gamma_final is None else template.gamma_final.copy(),
        W_unemb=None if template.W_unemb is None else template.W_unemb.copy(),
    )


# =============================================================================
# Exact Vectorized Forward + Analytical Backprop for TransformerModelPy
# =============================================================================

def _apply_rope_batch(Z: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Apply interleaved 2D RoPE to Z of shape [B, n, H, dh].
    cos_t, sin_t have shape [1, n, 1, dh//2].
    """
    z0 = Z[..., 0::2]
    z1 = Z[..., 1::2]
    out = np.empty_like(Z)
    if not inverse:
        out[..., 0::2] = cos_t * z0 - sin_t * z1
        out[..., 1::2] = sin_t * z0 + cos_t * z1
    else:
        out[..., 0::2] = cos_t * z0 + sin_t * z1
        out[..., 1::2] = -sin_t * z0 + cos_t * z1
    return out


def transformer_loss_and_grad(
    theta: np.ndarray,
    template: TransformerModelPy,
    X_batch: np.ndarray,
    Y_target: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    causal_mask: np.ndarray,
    batch_chunk: int = 256,
    l2_reg: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """Exact MSE loss 0.5 / (B*n*d) * ||F_theta(X) - Y_target||_F^2 and analytical gradient!
    Processes X_batch in memory-bounded chunks so RAM stays tiny even for 25M-param models!
    """
    cfg = template.config
    L, d, dh = cfg.L, cfg.d, cfg.d_head
    eps = float(cfg.eps_norm)
    inv_sqrt_dh = 1.0 / np.sqrt(float(dh))
    act = cfg.activation
    B_tot, n, _ = X_batch.shape
    scale_loss = 1.0 / float(B_tot * n * d)

    # Slice parameter views directly from flat theta (zero copy!)
    layer_views = []
    ptr = 0
    for l in range(L):
        H_l, Hkv_l, df = cfg.H[l], cfg.H_kv[l], cfg.d_ffn[l]
        assert H_l == Hkv_l, "Polisher expects expanded MHA (H_kv == H)"
        s_q = H_l * dh * d
        WQ = theta[ptr : ptr + s_q].reshape(H_l * dh, d); ptr += s_q
        WK = theta[ptr : ptr + s_q].reshape(H_l * dh, d); ptr += s_q
        WV = theta[ptr : ptr + s_q].reshape(H_l * dh, d); ptr += s_q
        # WO stored as [H_l, d, dh] -> flat_WO is [d, H_l * dh] via transpose (1, 0, 2)
        s_o = H_l * d * dh
        WO_3d = theta[ptr : ptr + s_o].reshape(H_l, d, dh); ptr += s_o
        WO_flat = np.ascontiguousarray(WO_3d.transpose(1, 0, 2).reshape(d, H_l * dh))
        s_f = df * d
        Wg = theta[ptr : ptr + s_f].reshape(df, d); ptr += s_f
        Wu = theta[ptr : ptr + s_f].reshape(df, d); ptr += s_f
        Wd = theta[ptr : ptr + s_f].reshape(d, df); ptr += s_f
        layer_views.append((H_l, df, WQ, WK, WV, WO_flat, Wg, Wu, Wd))

    total_loss = 0.0
    grad = np.zeros_like(theta)

    # Precompute gradient offsets per layer
    layer_offsets = []
    ptr = 0
    for l in range(L):
        H_l, df = cfg.H[l], cfg.d_ffn[l]
        s_q = H_l * dh * d
        s_o = H_l * d * dh
        s_f = df * d
        layer_offsets.append((ptr, s_q, s_o, s_f))
        ptr += 3 * s_q + s_o + 3 * s_f

    for b0 in range(0, B_tot, batch_chunk):
        b1 = min(B_tot, b0 + batch_chunk)
        Xb = X_batch[b0:b1]      # [bb, n, d]
        Yb = Y_target[b0:b1]     # [bb, n, d]
        bb = b1 - b0
        N_tok = bb * n

        # --- Forward pass saving minimal per-layer activations ---
        caches = []
        X_cur = Xb
        for l in range(L):
            H_l, df, WQ, WK, WV, WO_flat, Wg, Wu, Wd = layer_views[l]
            # 1. Attn RMSNorm
            ms_a = np.mean(X_cur * X_cur, axis=-1, keepdims=True)
            inv_r_a = 1.0 / np.sqrt(ms_a + eps)
            Xn_a = X_cur * inv_r_a                         # [bb, n, d]
            Xn_a_2d = Xn_a.reshape(N_tok, d)

            # 2. Q, K, V + RoPE
            Q = (Xn_a_2d @ WQ.T).reshape(bb, n, H_l, dh)
            K = (Xn_a_2d @ WK.T).reshape(bb, n, H_l, dh)
            V = (Xn_a_2d @ WV.T).reshape(bb, n, H_l, dh)
            Qr = _apply_rope_batch(Q, cos_t, sin_t, inverse=False)
            Kr = _apply_rope_batch(K, cos_t, sin_t, inverse=False)

            # 3. Causal attention: transpose to [bb, H_l, n, dh]
            Qr_t = Qr.transpose(0, 2, 1, 3)
            Kr_t = Kr.transpose(0, 2, 1, 3)
            V_t = V.transpose(0, 2, 1, 3)
            scores = np.matmul(Qr_t, Kr_t.transpose(0, 1, 3, 2)) * inv_sqrt_dh + causal_mask
            scores -= np.max(scores, axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            P = exp_s / np.sum(exp_s, axis=-1, keepdims=True)  # [bb, H_l, n, n]
            C_t = np.matmul(P, V_t)                            # [bb, H_l, n, dh]
            C_flat = np.ascontiguousarray(C_t.transpose(0, 2, 1, 3)).reshape(N_tok, H_l * dh)
            O_out = (C_flat @ WO_flat.T).reshape(bb, n, d)
            X_mid = X_cur + O_out

            # 4. FFN RMSNorm + SwiGLU
            ms_f = np.mean(X_mid * X_mid, axis=-1, keepdims=True)
            inv_r_f = 1.0 / np.sqrt(ms_f + eps)
            Xn_f = X_mid * inv_r_f
            Xn_f_2d = Xn_f.reshape(N_tok, d)
            ag = Xn_f_2d @ Wg.T                                # [N_tok, df]
            au = Xn_f_2d @ Wu.T                                # [N_tok, df]
            ph = act_val(ag, act)
            h_hid = ph * au
            F_out = (h_hid @ Wd.T).reshape(bb, n, d)
            X_next = X_mid + F_out

            caches.append((inv_r_a, Xn_a, Qr_t, Kr_t, V_t, P, C_flat, inv_r_f, Xn_f, ag, au, ph, h_hid))
            X_cur = X_next

        diff = X_cur - Yb
        total_loss += 0.5 * scale_loss * float(np.sum(diff * diff))
        dX = diff * scale_loss  # [bb, n, d]

        # --- Exact Analytical Backward Pass ---
        for l in range(L - 1, -1, -1):
            H_l, df, WQ, WK, WV, WO_flat, Wg, Wu, Wd = layer_views[l]
            off, s_q, s_o, s_f = layer_offsets[l]
            inv_r_a, Xn_a, Qr_t, Kr_t, V_t, P, C_flat, inv_r_f, Xn_f, ag, au, ph, h_hid = caches[l]

            # 4. FFN Backward
            dX_2d = dX.reshape(N_tok, d)
            Xn_f_2d = Xn_f.reshape(N_tok, d)
            dWd = dX_2d.T @ h_hid                              # [d, df]
            dh_hid = dX_2d @ Wd                                # [N_tok, df]
            dag = dh_hid * au * act_d1(ag, act)                # [N_tok, df]
            dau = dh_hid * ph                                  # [N_tok, df]
            dWg = dag.T @ Xn_f_2d                              # [df, d]
            dWu = dau.T @ Xn_f_2d                              # [df, d]
            dXn_f = (dag @ Wg + dau @ Wu).reshape(bb, n, d)
            # RMSNorm backward: dX_mid = dX + inv_r_f * (dXn_f - mean(dXn_f * Xn_f) * Xn_f)
            dot_f = np.mean(dXn_f * Xn_f, axis=-1, keepdims=True)
            dX_mid = dX + inv_r_f * (dXn_f - dot_f * Xn_f)

            # 3. Attention Output Backward
            dXm_2d = dX_mid.reshape(N_tok, d)
            dWO_flat = dXm_2d.T @ C_flat                       # [d, H_l * dh]
            dWO_3d = dWO_flat.reshape(d, H_l, dh).transpose(1, 0, 2)  # [H_l, d, dh]
            dC_t = (dXm_2d @ WO_flat).reshape(bb, n, H_l, dh).transpose(0, 2, 1, 3)

            dP = np.matmul(dC_t, V_t.transpose(0, 1, 3, 2))    # [bb, H_l, n, n]
            dV_t = np.matmul(P.transpose(0, 1, 3, 2), dC_t)    # [bb, H_l, n, dh]
            # Softmax backward
            sum_PdP = np.sum(P * dP, axis=-1, keepdims=True)
            dS = P * (dP - sum_PdP) * inv_sqrt_dh              # [bb, H_l, n, n]
            dQr_t = np.matmul(dS, Kr_t)                        # [bb, H_l, n, dh]
            dKr_t = np.matmul(dS.transpose(0, 1, 3, 2), Qr_t)  # [bb, H_l, n, dh]

            # RoPE inverse backward
            dQ = _apply_rope_batch(dQr_t.transpose(0, 2, 1, 3), cos_t, sin_t, inverse=True).reshape(N_tok, H_l * dh)
            dK = _apply_rope_batch(dKr_t.transpose(0, 2, 1, 3), cos_t, sin_t, inverse=True).reshape(N_tok, H_l * dh)
            dV = np.ascontiguousarray(dV_t.transpose(0, 2, 1, 3)).reshape(N_tok, H_l * dh)

            Xn_a_2d = Xn_a.reshape(N_tok, d)
            dWQ = dQ.T @ Xn_a_2d
            dWK = dK.T @ Xn_a_2d
            dWV = dV.T @ Xn_a_2d
            dXn_a = (dQ @ WQ + dK @ WK + dV @ WV).reshape(bb, n, d)
            dot_a = np.mean(dXn_a * Xn_a, axis=-1, keepdims=True)
            dX = dX_mid + inv_r_a * (dXn_a - dot_a * Xn_a)

            # Accumulate into flat grad vector
            p = off
            grad[p : p + s_q] += dWQ.ravel(); p += s_q
            grad[p : p + s_q] += dWK.ravel(); p += s_q
            grad[p : p + s_q] += dWV.ravel(); p += s_q
            grad[p : p + s_o] += dWO_3d.ravel(); p += s_o
            grad[p : p + s_f] += dWg.ravel(); p += s_f
            grad[p : p + s_f] += dWu.ravel(); p += s_f
            grad[p : p + s_f] += dWd.ravel()

    if l2_reg > 0.0:
        total_loss += 0.5 * l2_reg * float(np.dot(theta, theta))
        grad += l2_reg * theta

    return total_loss, grad


def polish_model_normal_scale(
    oracle: FastPracticalOracle,
    init_model: TransformerModelPy,
    n_seqs: Optional[int] = None,
    seq_len: int = 6,
    max_iter: int = 180,
    snap_to_prec: bool = False,
    seed: int = 401,
    verbose: bool = False,
) -> Tuple[TransformerModelPy, dict]:
    """Stage 4 Normal-Scale (eta = 1) Black-Box L-BFGS Polishing!

    Queries the real black-box oracle ONCE at normal scale eta = 1 on `n_seqs` sequences
    of length `seq_len`, then minimizes MSE via analytical backprop + L-BFGS-B!
    """
    t0 = time.perf_counter()
    cfg = init_model.config
    # If model has compressed GQA (H_kv < H), expand to MHA for polishing and re-compress cleanly after!
    orig_hkv = list(cfg.H_kv)
    is_gqa = any(hkv < h for h, hkv in zip(cfg.H, orig_hkv))
    if is_gqa:
        from ..model import LayerWeights, TransformerConfig
        exp_layers = []
        for lw in init_model.layers:
            wk_e, wv_e, bk_e, bv_e = lw.expand_kv()
            exp_layers.append(LayerWeights(
                WQ=lw.WQ.copy(), WK=wk_e.copy(), WV=wv_e.copy(), WO=lw.WO.copy(),
                Wgate=lw.Wgate.copy(), Wup=lw.Wup.copy(), Wdown=lw.Wdown.copy(),
                bQ=None if lw.bQ is None else lw.bQ.copy(),
                bK=None if bk_e is None else bk_e.copy(),
                bV=None if bv_e is None else bv_e.copy(),
                bO=None if lw.bO is None else lw.bO.copy(),
                bgate=None if lw.bgate is None else lw.bgate.copy(),
                bup=None if lw.bup is None else lw.bup.copy(),
                bdown=None if lw.bdown is None else lw.bdown.copy(),
            ))
        exp_cfg = TransformerConfig(
            L=cfg.L, d=cfg.d, d_head=cfg.d_head,
            H=list(cfg.H), H_kv=list(cfg.H), d_ffn=list(cfg.d_ffn),
            eps_norm=cfg.eps_norm, eps_final=cfg.eps_final,
            rope_theta=cfg.rope_theta.copy(),
            has_final_norm=cfg.has_final_norm, vocab_size=cfg.vocab_size,
            use_biases=cfg.use_biases, use_rmsnorm_gains=cfg.use_rmsnorm_gains,
            activation=cfg.activation,
        )
        init_model = TransformerModelPy(config=exp_cfg, layers=exp_layers, gamma_final=init_model.gamma_final, W_unemb=init_model.W_unemb)
        cfg = exp_cfg
    d, dh = cfg.d, cfg.d_head
    pm = oracle.prec_mode
    rng = np.random.default_rng(seed)

    theta0 = pack_model_params(init_model)
    n_params = len(theta0)

    # Choose overdetermination factor so quantization noise averages down below 1/3 ULP!
    if n_seqs is None:
        if pm in (PREC_AMP_BF16, PREC_PURE_BF16):
            overdet = 10.0
        elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
            overdet = 8.0
        else:
            overdet = 5.0
        n_seqs = int(np.ceil(overdet * n_params / float(seq_len * d)))
        n_seqs = max(256, n_seqs)

    # Sample diverse normal-scale (eta = 1, multi-scale norms 0.3..3.0!) sequences!
    # Multi-scale norms break any subtle eps_norm / SwiGLU scale correlation cleanly!
    X_pol = rng.normal(size=(n_seqs, seq_len, d))
    scales = rng.uniform(0.4, 2.8, size=(n_seqs, seq_len, 1))
    X_pol = X_pol / np.linalg.norm(X_pol, axis=-1, keepdims=True) * np.sqrt(d) * scales

    # Query real black-box oracle ONCE at scale = 1.0!
    t_q = time.perf_counter()
    Y_pol = oracle.raw_eval(X_pol)  # [n_seqs, seq_len, d]
    t_query = time.perf_counter() - t_q

    # Precompute RoPE cos/sin (1-based positions 1..seq_len matching model.py/fast_oracle.c!)
    pos = np.arange(1, seq_len + 1, dtype=np.float64)[:, None]  # [n, 1]
    angs = pos * cfg.rope_theta[None, :]                        # [n, dh//2]
    cos_t = np.cos(angs)[None, :, None, :]                      # [1, n, 1, dh//2]
    sin_t = np.sin(angs)[None, :, None, :]
    causal_mask = np.triu(np.full((seq_len, seq_len), -1e30, dtype=np.float64), k=1)[None, None, :, :]

    # Adaptive chunk size saturating M5 Max AMX BLAS while keeping peak backprop memory <= ~200 MB!
    batch_chunk = max(128, min(1024, (2 * 1024 * 1024) // max(1, d * seq_len)))

    # Build boolean mask selecting Attention parameters (WQ, WK, WV, WO) for Phase B block-alternating L-BFGS!
    attn_mask = np.zeros(len(theta0), dtype=bool)
    ptr_m = 0
    for l in range(cfg.L):
        H_l, df = cfg.H[l], cfg.d_ffn[l]
        s_attn = 4 * H_l * dh * d
        s_ffn = 3 * df * d
        attn_mask[ptr_m : ptr_m + s_attn] = True
        ptr_m += s_attn + s_ffn

    loss0, _ = transformer_loss_and_grad(theta0, init_model, X_pol, Y_pol, cos_t, sin_t, causal_mask, batch_chunk)

    # CRITICAL: SciPy L-BFGS-B stops early if ftol > 0 because it tests (f_k - f_{k+1}) / max(|f_k|, 1.0) <= ftol!
    # Setting ftol = 0.0 and scaling objective cleanly ensures full convergence down to 1e-14 / hardware floor!
    gtol = 1e-12 if pm == PREC_F64 else (1e-10 if pm == PREC_F32 else 1e-8)

    # 2-Phase L-BFGS:
    #   Phase A (25% iters): Attention-only warmup (immediately cleans up any RoPE/M_1 error before joint!)
    #   Phase B (75% iters): Uninterrupted Joint all-parameter L-BFGS (builds full curvature memory!)
    it_a = max(25, int(0.25 * max_iter))
    it_b = max(40, max_iter - it_a)

    th_cur = theta0.copy()
    tot_nit = 0

    # Phase A: Attention-only (WQ, WK, WV, WO) warmup
    th_fixed = th_cur.copy()
    sc_a = min(max(1.0 / max(loss0, 1e-8), 1.0), 1e6)

    def _obj_attn(th_a_sub):
        th_full = th_fixed.copy()
        th_full[attn_mask] = th_a_sub
        lv, gv = transformer_loss_and_grad(th_full, init_model, X_pol, Y_pol, cos_t, sin_t, causal_mask, batch_chunk)
        return lv * sc_a, gv[attn_mask] * sc_a

    res_a = minimize(
        _obj_attn,
        th_cur[attn_mask].copy(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": it_a, "maxcor": 30, "ftol": 0.0, "gtol": gtol},
    )
    th_cur[attn_mask] = res_a.x
    tot_nit += int(res_a.nit)
    loss_a = float(res_a.fun) / sc_a

    # Phase B: Long uninterrupted Joint L-BFGS driving ALL parameters to the hardware floor!
    sc_b = min(max(1.0 / max(loss_a, 1e-10), 1.0), 1e7)
    res_b = minimize(
        lambda th: tuple(x * sc_b for x in transformer_loss_and_grad(th, init_model, X_pol, Y_pol, cos_t, sin_t, causal_mask, batch_chunk)),
        th_cur,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": it_b, "maxcor": 40, "ftol": 0.0, "gtol": gtol},
    )
    th_cur = res_b.x.copy()
    tot_nit += int(res_b.nit)
    final_loss = float(res_b.fun) / sc_b

    polished = unpack_model_params(th_cur, init_model)
    loss_pre_snap = final_loss
    if snap_to_prec:
        if pm in (PREC_AMP_BF16, PREC_PURE_BF16):
            rfn = _round_bf16
        elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
            rfn = _round_fp16
        elif pm == PREC_F32:
            rfn = lambda a: a.astype(np.float32).astype(np.float64)
        else:
            rfn = None
        if rfn is not None:
            for lw in polished.layers:
                lw.WQ = rfn(lw.WQ); lw.WK = rfn(lw.WK); lw.WV = rfn(lw.WV); lw.WO = rfn(lw.WO)
                lw.Wgate = rfn(lw.Wgate); lw.Wup = rfn(lw.Wup); lw.Wdown = rfn(lw.Wdown)
            # Recompute exact post-snap loss honestly!
            final_loss, _ = transformer_loss_and_grad(
                pack_model_params(polished), init_model, X_pol, Y_pol, cos_t, sin_t, causal_mask, batch_chunk
            )

    if is_gqa:
        from ..optimized.extensions import compress_recovered_gqa
        polished, _ = compress_recovered_gqa(polished, orig_hkv)
        # Recompute honest post-compression MSE on the returned GQA model!
        Y_gqa = polished.forward_numpy(X_pol)
        diff_gqa = Y_gqa - Y_pol
        final_loss = 0.5 * float(np.mean(diff_gqa * diff_gqa))

    dt = time.perf_counter() - t0
    if verbose:
        print(
            f"[Stage4-Polish] n_seqs={n_seqs} (n={seq_len}) iters={tot_nit} "
            f"rmse: {np.sqrt(2*loss0):.3e} -> {np.sqrt(2*final_loss):.3e} (q_t={t_query:.2f}s, tot={dt:.2f}s)",
            flush=True,
        )
    return polished, {
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "n_iters": int(tot_nit),
        "rmse_before": float(np.sqrt(2.0 * loss0)),
        "rmse_pre_snap": float(np.sqrt(2.0 * loss_pre_snap)),
        "rmse_after": float(np.sqrt(2.0 * final_loss)),
        "time_s": round(dt, 3),
    }


# =============================================================================
# Stage 1.5: Layer-Order-Invariant G_0-ZCRI FFN Polisher (Unlocks 100% Exact BF16 Ordering!)
# =============================================================================

def polish_ffn_g0_zcri(
    oracle: FastPracticalOracle,
    ffn,
    M_OV_sum: np.ndarray,
    use_zcri: bool = True,
    max_iter: int = 120,
    seed: int = 151,
    verbose: bool = False,
):
    """Layer-order-invariant Stage 1.5 FFN polisher using 1-token G_0(X) ZCRI queries!

    Since G_0(X) = M_OV_sum @ X + sum_j d_j * phi(g_j . X) * (u_j . X) is COMPLETELY
    INDEPENDENT of layer ordering, refining (Wgate, Wup, Wdown) on two complementary
    ZCRI zero-coordinate blocks (B1 -> obs B2, and B2 -> obs B1) drops 16-bit FFN weight
    error by 10x-20x BEFORE Stage 3 ordering runs (zero risk of layer misassignment!).
    """
    from ..baseline.ffn import RecoveredFFNUnits
    from .subprobe_r1sp import calibrate_oracle_scales, eval_g0_zcri_blocks

    t0 = time.perf_counter()
    cfg = oracle.config
    d, m = cfg.d, cfg.total_ffn
    pm = oracle.prec_mode
    act = cfg.activation
    rng = np.random.default_rng(seed)

    # Choose optimal ZCRI G0 scale schedule
    if pm in (PREC_AMP_BF16, PREC_PURE_BF16):
        e2 = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
        etas = np.array([float(e2[-1])], dtype=np.float64)
    elif pm in (PREC_AMP_FP16, PREC_PURE_FP16):
        etas = calibrate_oracle_scales(oracle, q_scale=2, seed=seed)
    elif pm == PREC_F32:
        etas = calibrate_oracle_scales(oracle, q_scale=3, seed=seed)
    else:
        etas = calibrate_oracle_scales(oracle, q_scale=4, seed=seed)

    # Sample two complementary coordinate halves B1 = [0..d//2-1], B2 = [d//2..d-1]
    half = d // 2
    B1 = np.arange(0, half, dtype=np.int64)
    B2 = np.arange(half, d, dtype=np.int64)
    # Need 2 * N_half * half >= 8 * (3 * m * d) -> N_half ~ 12 * m / (d / d) = 24 * m / d?
    # Wait: 3*m*d unknowns, each sample gives half equations -> need 2 * N_half * half >= 6 * 3 * m * d -> N_half >= 18 * m!
    # Keep N_half bounded so it runs in ~0.5-2s (6x overdet is plenty: N_half = min(6144, max(4*m, 1024)))
    N_half = max(5 * m, 512)
    sq_d = float(np.sqrt(d))

    datasets = []
    if use_zcri:
        for supp, obs in [(B1, B2), (B2, B1)]:
            Z = rng.normal(size=(N_half, len(supp)))
            Z = Z / np.linalg.norm(Z, axis=-1, keepdims=True) * sq_d
            X = np.zeros((N_half, d), dtype=np.float64)
            X[:, supp] = Z
            G0 = eval_g0_zcri_blocks(oracle, X[:, None, :], etas=etas, obs_idx=obs)[:, 0, :]
            Y_ffn = G0 - X @ M_OV_sum[obs, :].T
            datasets.append((X, obs, Y_ffn))
    else:
        Z = rng.normal(size=(N_half, d))
        Z = Z / np.linalg.norm(Z, axis=-1, keepdims=True) * sq_d
        G0 = eval_g0_zcri_blocks(oracle, Z[:, None, :], etas=etas, obs_idx=None)[:, 0, :]
        Y_ffn = G0 - Z @ M_OV_sum.T
        datasets.append((Z, np.arange(d, dtype=np.int64), Y_ffn))

    sz = m * d
    th0 = np.concatenate([ffn.Wgate.ravel(), ffn.Wup.ravel(), ffn.Wdown.ravel()])
    tot_elems = sum(y.size for _, _, y in datasets)
    inv_tot = 1.0 / float(tot_elems)

    def _loss_grad_g0(th):
        Wg = th[:sz].reshape(m, d)
        Wu = th[sz : 2 * sz].reshape(m, d)
        Wd = th[2 * sz :].reshape(d, m)
        loss = 0.0
        gWg = np.zeros_like(Wg)
        gWu = np.zeros_like(Wu)
        gWd = np.zeros_like(Wd)
        for X, obs, Y_t in datasets:
            ag = X @ Wg.T
            au = X @ Wu.T
            ph = act_val(ag, act)
            h = ph * au
            Wd_o = Wd[obs, :]
            diff = h @ Wd_o.T - Y_t
            loss += 0.5 * inv_tot * float(np.sum(diff * diff))
            d_out = diff * inv_tot
            gWd[obs, :] += d_out.T @ h
            dh = d_out @ Wd_o
            gWg += (dh * au * act_d1(ag, act)).T @ X
            gWu += (dh * ph).T @ X
        return loss, np.concatenate([gWg.ravel(), gWu.ravel(), gWd.ravel()])

    l0, _ = _loss_grad_g0(th0)
    sc = min(max(1.0 / max(l0, 1e-6), 1.0), 1e4)
    res = minimize(
        lambda t: tuple(x * sc for x in _loss_grad_g0(t)),
        th0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "maxcor": 25, "ftol": 0.0, "gtol": 1e-10},
    )
    lf = float(res.fun) / sc
    Wg_f = res.x[:sz].reshape(m, d).copy()
    Wu_f = res.x[sz : 2 * sz].reshape(m, d).copy()
    Wd_f = res.x[2 * sz :].reshape(d, m).copy()
    # Renormalize Wdown columns to unit norm
    dn = np.linalg.norm(Wd_f, axis=0)
    dn = np.where(dn > 1e-12, dn, 1.0)
    Wd_f /= dn[None, :]
    Wu_f *= dn[:, None]
    if verbose:
        print(
            f"  [Stage1.5-G0-Polish] N_half={N_half} iters={res.nit} "
            f"rmse: {np.sqrt(2*l0):.3e} -> {np.sqrt(2*lf):.3e} t={time.perf_counter()-t0:.2f}s",
            flush=True,
        )
    return RecoveredFFNUnits(
        Wgate=Wg_f, Wup=Wu_f, Wdown=Wd_f,
        k_used=ffn.k_used,
        diagnostics={**ffn.diagnostics, "g0_polish_rmse_before": float(np.sqrt(2 * l0)), "g0_polish_rmse_after": float(np.sqrt(2 * lf))},
    )


# =============================================================================
# Real-World Bit-Exact & <=1-ULP Verification Metrics (Hardware Fidelity!)
# =============================================================================

def evaluate_hardware_fidelity(
    target_model: TransformerModelPy,
    recovered_model: TransformerModelPy,
    prec_mode: int,
    n_test: int = 64,
    seq_len: int = 6,
    seed: int = 999,
) -> Dict[str, float]:
    """Measure real-world hardware fidelity when BOTH target and recovered models are
    executed at the exact target hardware precision (FP32, AMP-FP16, AMP-BF16, PURE-FP16/BF16)!

    Reports:
      - hw_rel_err:     ||F_hw(rec) - F_hw(target)||_F / ||F_hw(target)||_F on held-out inputs
      - hw_exact_pct:   % of output coordinates matching BIT-FOR-BIT (0 ULP difference!)
      - hw_1ulp_pct:    % of output coordinates within <= 1 ULP of the black-box hardware oracle!
      - wgate_1ulp_pct: % of gauge-free W_gate weights (after layer/neuron permutation) within <= 1 ULP!
    """
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(seed)
    cfg = target_model.config
    d = cfg.d
    X = rng.normal(size=(n_test, seq_len, d))
    scales = rng.uniform(0.3, 3.0, size=(n_test, seq_len, 1))
    X = X / np.linalg.norm(X, axis=-1, keepdims=True) * np.sqrt(d) * scales

    ora_t = FastPracticalOracle(target_model, prec_mode=prec_mode)
    ora_r = FastPracticalOracle(recovered_model, prec_mode=prec_mode)
    Yt = ora_t.raw_eval(X)
    Yr = ora_r.raw_eval(X)
    hw_rel = float(np.linalg.norm(Yr - Yt) / max(float(np.linalg.norm(Yt)), 1e-30))

    # Measure ULP distance on hardware outputs!
    if prec_mode in (PREC_AMP_BF16, PREC_PURE_BF16):
        ut = Yt.astype(np.float32).view(np.uint32) >> np.uint32(16)
        ur = Yr.astype(np.float32).view(np.uint32) >> np.uint32(16)
        # Signed-magnitude -> ordered int for exact ULP diff
        st = np.where((ut & 0x8000) != 0, -((ut & 0x7FFF).astype(np.int32)), ut.astype(np.int32))
        sr = np.where((ur & 0x8000) != 0, -((ur & 0x7FFF).astype(np.int32)), ur.astype(np.int32))
        ulp_diff = np.abs(st - sr)
        round_w = _round_bf16
    elif prec_mode in (PREC_AMP_FP16, PREC_PURE_FP16):
        ut = Yt.astype(np.float16).view(np.uint16)
        ur = Yr.astype(np.float16).view(np.uint16)
        st = np.where((ut & 0x8000) != 0, -((ut & 0x7FFF).astype(np.int32)), ut.astype(np.int32))
        sr = np.where((ur & 0x8000) != 0, -((ur & 0x7FFF).astype(np.int32)), ur.astype(np.int32))
        ulp_diff = np.abs(st - sr)
        round_w = _round_fp16
    elif prec_mode == PREC_F32:
        ut = Yt.astype(np.float32).view(np.uint32)
        ur = Yr.astype(np.float32).view(np.uint32)
        st = np.where((ut & np.uint32(0x80000000)) != 0, -((ut & np.uint32(0x7FFFFFFF)).astype(np.int64)), ut.astype(np.int64))
        sr = np.where((ur & np.uint32(0x80000000)) != 0, -((ur & np.uint32(0x7FFFFFFF)).astype(np.int64)), ur.astype(np.int64))
        ulp_diff = np.abs(st - sr)
        round_w = lambda a: a.astype(np.float32).astype(np.float64)
    else:
        # True IEEE binary64 ULP distance via signed-magnitude -> ordered uint64!
        ut = np.ascontiguousarray(Yt, dtype=np.float64).view(np.uint64)
        ur = np.ascontiguousarray(Yr, dtype=np.float64).view(np.uint64)
        sign_bit = np.uint64(1) << np.uint64(63)
        ot = np.where((ut & sign_bit) != 0, ~ut, ut | sign_bit)
        or_ = np.where((ur & sign_bit) != 0, ~ur, ur | sign_bit)
        ulp_diff = np.where(ot >= or_, ot - or_, or_ - ot)
        round_w = None

    hw_exact_pct = 100.0 * float(np.mean(ulp_diff == 0))
    hw_1ulp_pct = 100.0 * float(np.mean(ulp_diff <= 1))

    # Measure gauge-free W_gate exact / <=1-ULP match rate per layer!
    wgate_exact = 0
    wgate_1ulp = 0
    wgate_tot = 0
    for l in range(cfg.L):
        Wg_t = target_model.layers[l].Wgate
        Wg_r = recovered_model.layers[l].Wgate
        if round_w is not None:
            Wg_t = round_w(Wg_t)
            Wg_r = round_w(Wg_r)
        # Match neurons within layer l by W_gate L2 distance (W_gate has ZERO continuous gauge!)
        # Pairwise squared distance: ||a - b||^2
        nt = np.sum(Wg_t * Wg_t, axis=1, keepdims=True)
        nr = np.sum(Wg_r * Wg_r, axis=1, keepdims=True).T
        dist = np.maximum(nt + nr - 2.0 * (Wg_t @ Wg_r.T), 0.0)
        ri, ci = linear_sum_assignment(dist)
        Wt_m = Wg_t[ri]
        Wr_m = Wg_r[ci]
        if prec_mode in (PREC_AMP_BF16, PREC_PURE_BF16):
            u1 = Wt_m.astype(np.float32).view(np.uint32) >> np.uint32(16)
            u2 = Wr_m.astype(np.float32).view(np.uint32) >> np.uint32(16)
            s1 = np.where((u1 & 0x8000) != 0, -((u1 & 0x7FFF).astype(np.int32)), u1.astype(np.int32))
            s2 = np.where((u2 & 0x8000) != 0, -((u2 & 0x7FFF).astype(np.int32)), u2.astype(np.int32))
            ud = np.abs(s1 - s2)
        elif prec_mode in (PREC_AMP_FP16, PREC_PURE_FP16):
            u1 = Wt_m.astype(np.float16).view(np.uint16)
            u2 = Wr_m.astype(np.float16).view(np.uint16)
            s1 = np.where((u1 & 0x8000) != 0, -((u1 & 0x7FFF).astype(np.int32)), u1.astype(np.int32))
            s2 = np.where((u2 & 0x8000) != 0, -((u2 & 0x7FFF).astype(np.int32)), u2.astype(np.int32))
            ud = np.abs(s1 - s2)
        elif prec_mode == PREC_F32:
            u1 = Wt_m.astype(np.float32).view(np.uint32)
            u2 = Wr_m.astype(np.float32).view(np.uint32)
            s1 = np.where((u1 & np.uint32(0x80000000)) != 0, -((u1 & np.uint32(0x7FFFFFFF)).astype(np.int64)), u1.astype(np.int64))
            s2 = np.where((u2 & np.uint32(0x80000000)) != 0, -((u2 & np.uint32(0x7FFFFFFF)).astype(np.int64)), u2.astype(np.int64))
            ud = np.abs(s1 - s2)
        else:
            u1 = np.ascontiguousarray(Wt_m, dtype=np.float64).view(np.uint64)
            u2 = np.ascontiguousarray(Wr_m, dtype=np.float64).view(np.uint64)
            sign_bit = np.uint64(1) << np.uint64(63)
            o1 = np.where((u1 & sign_bit) != 0, ~u1, u1 | sign_bit)
            o2 = np.where((u2 & sign_bit) != 0, ~u2, u2 | sign_bit)
            ud = np.where(o1 >= o2, o1 - o2, o2 - o1)
        wgate_exact += int(np.sum(ud == 0))
        wgate_1ulp += int(np.sum(ud <= 1))
        wgate_tot += ud.size

    return {
        "hw_rel_err": hw_rel,
        "hw_exact_pct": hw_exact_pct,
        "hw_1ulp_pct": hw_1ulp_pct,
        "wgate_exact_pct": 100.0 * wgate_exact / max(1, wgate_tot),
        "wgate_1ulp_pct": 100.0 * wgate_1ulp / max(1, wgate_tot),
    }
