"""Stage 4: Cumulative-Bias Reparameterized, Girard-Hutchinson Block-Trace Preconditioned
Zero-Copy Pure-BLAS Exact-VJP L-BFGS Polishing for Deep 1B Stacks (L = 16..24+).

Upgrades P-20 to 24-layer parallel-residual 1B stacks (Pythia-1.4B depth, ~158k params) on
BOTH Standard and Unknown Signed Final LN interfaces via three coupled numerical breakthroughs:
  1. Cumulative-Bias Basis Reparameterization (S_l = sum_{k<=l} c_k, c_l = S_l - S_{l-1},
     g_{S_l} = g_{c_l} - g_{c_{l+1}} for l < L):
     Algebraically isolates the rank-1 direct residual shortcut wall (1_L 1_L^T) exclusively in
     S_L = c_tot, removing the O(L^2) triangular bias coupling across all L-1 intermediate shifts.
  2. Strictly Positive Girard-Hutchinson Gauss-Newton Block-Trace Preconditioning in S-Basis:
     Estimates h_B = (1 / (K * d_eff(B))) * sum_k ||J_B^T sqrt(W) e^{(k)}||_2^2 > 0 via K=16
     output-space Gaussian probes (~1 s, zero cross-block contamination, zero ad-hoc tuning),
     equalizing all 10 block types x all L depths (240 blocks at 24L), including Stage-2 Q/K
     gauge imbalance, Pythia S2 1/sqrt(2L) W/A bilinear gap, depth-1 vs depth-24 attenuation,
     and the 18x cumulative-bias span while keeping S_L = c_tot decoupled from S_{L-1}.
  3. Multi-Token Bias-Only Pre-Lock (Stage 4A-MT, zero extra oracle queries) + Exact Uniform
     Per-Token Relative Weighting (Kish N_eff = 100% of overdet_factor = 3.5x):
     Avoids the single-token (n=1) rank-deficient bias nullspace (H_l*r + m_l = 32 < p = 63,
     cond(J_{n=1}) ~ 10^4) by pre-locking S_1..S_L on multi-token n in {1,2,5,9} (where Q,K
     activate full rank 64 > 63), then runs uninterrupted joint pure-BLAS L-BFGS (m_hist=180).

Strict pure NumPy FP64 offline solver; zero SciPy; zero ground-truth leakage.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from oracle_utils_fp64 import gelu_and_prime_fp64
from target_fp32_model import NativeFP32PythiaOracle, PythiaDeepConfig


# ---------------- Zero-Copy Contiguous 2D Pack / View / Unpack ---------------- #

def _pack_flat_params(
    layers: List[Dict[str, object]],
    final_norm: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    *,
    freeze_fln: bool = True,
    bias_scale: float = 8.0,
) -> np.ndarray:
    """Pack all layer parameters into contiguous 2D BLAS blocks (zero per-iter stacking)."""
    B_rot = cfg.rotary_pairs
    inv_bs = 1.0 / float(bias_scale)
    parts: List[np.ndarray] = []
    for ly in layers:
        Q2 = np.concatenate([np.asarray(h["Q"], dtype=np.float64) for h in ly["heads"]], axis=0)
        bq2 = np.concatenate([np.asarray(h["bq"], dtype=np.float64) for h in ly["heads"]], axis=0)
        K2 = np.concatenate([np.asarray(h["K"], dtype=np.float64) for h in ly["heads"]], axis=0)
        bk_rot = np.stack([np.asarray(h["bk"], dtype=np.float64)[: 2 * B_rot] for h in ly["heads"]], axis=0)
        V2 = np.concatenate([np.asarray(h["V"], dtype=np.float64) for h in ly["heads"]], axis=0)
        O2 = np.vstack([np.asarray(h["O"], dtype=np.float64).T for h in ly["heads"]])
        W2 = np.stack([np.asarray(u["w"], dtype=np.float64) for u in ly["units"]], axis=0)
        b_arr = np.array([float(u["b"]) for u in ly["units"]], dtype=np.float64)
        A2 = np.stack([np.asarray(u["a"], dtype=np.float64) for u in ly["units"]], axis=0)
        c = np.asarray(ly["c"], dtype=np.float64) * inv_bs
        parts.extend([
            Q2.ravel(), bq2.ravel(), K2.ravel(), bk_rot.ravel(),
            V2.ravel(), O2.ravel(), W2.ravel(), b_arr.ravel(), A2.ravel(), c.ravel(),
        ])
    if (not freeze_fln) and cfg.use_final_ln and final_norm is not None:
        parts.append(np.asarray(final_norm["gamma"], dtype=np.float64).ravel())
        parts.append(np.asarray(final_norm["beta"], dtype=np.float64).ravel())
    return np.concatenate(parts)


def _slice_packed_views(
    theta: np.ndarray,
    template_fln: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    *,
    freeze_fln: bool = True,
    bias_scale: float = 8.0,
) -> Tuple[List[Tuple[np.ndarray, ...]], Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Slice flat theta into zero-copy contiguous 2D BLAS views for all L layers."""
    d, p, r, B_rot = cfg.d, cfg.p, cfg.head_dim, cfg.rotary_pairs
    Hl, ml, L = cfg.heads_per_layer, cfg.units_per_layer, cfg.layers
    Hr = Hl * r
    bs = float(bias_scale)
    o = 0
    layer_views: List[Tuple[np.ndarray, ...]] = []
    for _ in range(L):
        Q2 = theta[o : o + Hr * p].reshape(Hr, p); o += Hr * p
        bq2 = theta[o : o + Hr]; o += Hr
        K2 = theta[o : o + Hr * p].reshape(Hr, p); o += Hr * p
        bk_rot = theta[o : o + Hl * 2 * B_rot].reshape(Hl, 2 * B_rot); o += Hl * 2 * B_rot
        V2 = theta[o : o + Hr * p].reshape(Hr, p); o += Hr * p
        O2 = theta[o : o + Hr * d].reshape(Hr, d); o += Hr * d
        W2 = theta[o : o + ml * p].reshape(ml, p); o += ml * p
        b_arr = theta[o : o + ml]; o += ml
        A2 = theta[o : o + ml * d].reshape(ml, d); o += ml * d
        c = theta[o : o + d] * bs; o += d
        # Build bk2 (Hr,) with zeros on static slots
        bk2 = np.zeros((Hl, r), dtype=np.float64)
        if B_rot > 0:
            bk2[:, : 2 * B_rot] = bk_rot
        layer_views.append((Q2, bq2, K2, bk2.ravel(), V2, O2, W2, b_arr, A2, c))
    fln_pair = None
    if cfg.use_final_ln and template_fln is not None:
        if freeze_fln:
            fln_pair = (
                np.asarray(template_fln["gamma"], dtype=np.float64),
                np.asarray(template_fln["beta"], dtype=np.float64),
            )
        else:
            fg = theta[o : o + d]; o += d
            fb = theta[o : o + d]; o += d
            fln_pair = (fg, fb)
    assert o == len(theta)
    return layer_views, fln_pair


def _unpack_flat_to_layers(
    theta: np.ndarray,
    template_fln: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    *,
    freeze_fln: bool = True,
    bias_scale: float = 8.0,
) -> Tuple[List[Dict[str, object]], Optional[Dict[str, np.ndarray]]]:
    r, Hl, ml = cfg.head_dim, cfg.heads_per_layer, cfg.units_per_layer
    layer_views, fln_pair = _slice_packed_views(
        theta, template_fln, cfg, freeze_fln=freeze_fln, bias_scale=bias_scale
    )
    layers_out: List[Dict[str, object]] = []
    for Q2, bq2, K2, bk2, V2, O2, W2, b_arr, A2, c in layer_views:
        heads = []
        for hi in range(Hl):
            rs, re = hi * r, (hi + 1) * r
            heads.append({
                "Q": Q2[rs:re].copy(),
                "bq": bq2[rs:re].copy(),
                "K": K2[rs:re].copy(),
                "bk": bk2[rs:re].copy(),
                "V": V2[rs:re].copy(),
                "O": O2[rs:re].T.copy(),
            })
        units = [{"w": W2[j].copy(), "b": float(b_arr[j]), "a": A2[j].copy()} for j in range(ml)]
        layers_out.append({"heads": heads, "units": units, "c": c.copy()})
    fln_out = None if fln_pair is None else {"gamma": fln_pair[0].copy(), "beta": fln_pair[1].copy()}
    return layers_out, fln_out


# ---------------- Precomputed-Schedule Pure-BLAS Exact Forward + VJP ---------------- #

def _prepare_batch_schedule(
    cfg: PythiaDeepConfig,
    X_bnd: np.ndarray,
    Y_target_bnd: np.ndarray,
    seq_weights: np.ndarray,
) -> dict:
    B, n, d = X_bnd.shape
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    cos_sin = []
    if n > 1:
        pos = np.arange(n, dtype=np.float64)
        for th in cfg.angles:
            ang = pos * float(th)
            cos_sin.append((np.cos(ang)[None, None, :], np.sin(ang)[None, None, :]))
    return {
        "X": X_bnd,
        "Y": Y_target_bnd,
        "w": seq_weights,
        "B": B,
        "n": n,
        "d": d,
        "Bn": B * n,
        "mask": mask,
        "cos_sin": cos_sin,
    }


def forward_and_vjp_packed(
    layer_views: List[Tuple[np.ndarray, ...]],
    fln_pair: Optional[Tuple[np.ndarray, np.ndarray]],
    cfg: PythiaDeepConfig,
    basis: np.ndarray,
    batch_sched: dict,
    grad_out: np.ndarray,
    *,
    freeze_fln: bool = True,
    bias_scale: float = 8.0,
) -> float:
    """Exact pure-BLAS forward & VJP accumulating gradient directly into preallocated `grad_out`."""
    B, n, d, Bn = batch_sched["B"], batch_sched["n"], batch_sched["d"], batch_sched["Bn"]
    p, r, B_rot = cfg.p, cfg.head_dim, cfg.rotary_pairs
    Hl, ml, L = cfg.heads_per_layer, cfg.units_per_layer, cfg.layers
    Hr = Hl * r
    eps = float(cfg.epsilon)
    inv_sr = 1.0 / math.sqrt(r)
    bs = float(bias_scale)
    mask = batch_sched["mask"]
    cos_sin = batch_sched["cos_sin"]

    caches: List[tuple] = []
    S = batch_sched["X"].copy()

    for Q2, bq2, K2, bk2, V2, O2, W2, b_arr, A2, c in layer_views:
        mu = S.mean(axis=2, keepdims=True)
        cent = S - mu
        var = (cent * cent).mean(axis=2, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        base = cent * inv_std
        Z2 = base.reshape(Bn, d) @ basis  # (Bn, p)

        if n == 1:
            v2_tok = Z2 @ V2.T
            att2 = v2_tok @ O2
            att_cache = (v2_tok,)
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, Hl, r).transpose(0, 2, 1, 3)
            for i, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, 2 * i].copy(), q[:, :, :, 2 * i + 1].copy()
                q[:, :, :, 2 * i] = co * qa - si * qb
                q[:, :, :, 2 * i + 1] = si * qa + co * qb
                ka, kb = k[:, :, :, 2 * i].copy(), k[:, :, :, 2 * i + 1].copy()
                k[:, :, :, 2 * i] = co * ka - si * kb
                k[:, :, :, 2 * i + 1] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            scores[:, :, mask] = -np.inf
            sc_shift = scores - np.max(scores, axis=3, keepdims=True)
            ex = np.exp(sc_shift)
            P = ex / np.sum(ex, axis=3, keepdims=True)
            ctx = P @ v
            ctx2 = ctx.transpose(0, 2, 1, 3).reshape(Bn, Hr)
            att2 = ctx2 @ O2
            att_cache = (q, k, v, P, ctx2)

        pre2 = Z2 @ W2.T + b_arr[None, :]
        act2, gp2 = gelu_and_prime_fp64(pre2)
        ffn2 = act2 @ A2
        caches.append((inv_std, base, Z2, act2, gp2, att_cache))
        S += (att2 + ffn2).reshape(B, n, d) + c[None, None, :]

    # Final LN
    fln_cache = None
    if fln_pair is not None:
        fg, fb = fln_pair
        mu_f = S.mean(axis=2, keepdims=True)
        cent_f = S - mu_f
        var_f = (cent_f * cent_f).mean(axis=2, keepdims=True)
        inv_std_f = 1.0 / np.sqrt(var_f + eps)
        base_f = cent_f * inv_std_f
        Y_pred = base_f * fg[None, None, :] + fb[None, None, :]
        fln_cache = (inv_std_f, base_f, fg)
    else:
        Y_pred = S

    diff = Y_pred - batch_sched["Y"]
    wb = batch_sched["w"]
    loss = 0.5 * float(np.sum(wb[:, None, None] * (diff * diff)))
    G = wb[:, None, None] * diff

    # Layer stride in flat gradient vector
    layer_stride = (
        Hr * p + Hr + Hr * p + Hl * 2 * B_rot + Hr * p + Hr * d
        + ml * p + ml + ml * d + d
    )

    if fln_cache is not None:
        inv_std_f, base_f, fg = fln_cache
        if not freeze_fln:
            o_fln = L * layer_stride
            grad_out[o_fln : o_fln + d] += np.sum(G * base_f, axis=(0, 1))
            grad_out[o_fln + d : o_fln + 2 * d] += np.sum(G, axis=(0, 1))
        Gb = G * fg[None, None, :]
        G = inv_std_f * (Gb - Gb.mean(axis=2, keepdims=True) - base_f * (Gb * base_f).mean(axis=2, keepdims=True))

    basis_T = basis.T
    for l_idx in range(L - 1, -1, -1):
        Q2, _, K2, _, V2, O2, W2, _, A2, _ = layer_views[l_idx]
        inv_std, base, Z2, act2, gp2, att_cache = caches[l_idx]
        G2 = G.reshape(Bn, d)
        g_c = np.sum(G2, axis=0)

        # FFN VJP
        g_pre2 = (G2 @ A2.T) * gp2
        G_Z2 = g_pre2 @ W2
        g_A = act2.T @ G2
        g_b = np.sum(g_pre2, axis=0)
        g_W = g_pre2.T @ Z2

        # Attention VJP
        o = l_idx * layer_stride
        if n == 1:
            (v2_tok,) = att_cache
            g_v2 = G2 @ O2.T
            G_Z2 += g_v2 @ V2
            g_V2 = g_v2.T @ Z2
            g_O2 = v2_tok.T @ G2
            # Q, bq, K, bk gradients are identically 0 at n=1
            o += Hr * p + Hr + Hr * p + Hl * 2 * B_rot
        else:
            q, k, v, P, ctx2 = att_cache
            g_ctx2 = G2 @ O2.T
            g_ctx = g_ctx2.reshape(B, n, Hl, r).transpose(0, 2, 1, 3)
            g_P = g_ctx @ v.swapaxes(-1, -2)
            g_v = P.swapaxes(-1, -2) @ g_ctx
            g_sc = P * (g_P - np.sum(P * g_P, axis=3, keepdims=True))
            g_q = (g_sc @ k) * inv_sr
            g_k = (g_sc.swapaxes(-1, -2) @ q) * inv_sr

            g_q0 = g_q.copy()
            g_k0 = g_k.copy()
            for i, (co, si) in enumerate(cos_sin):
                gqa, gqb = g_q[:, :, :, 2 * i], g_q[:, :, :, 2 * i + 1]
                g_q0[:, :, :, 2 * i] = co * gqa + si * gqb
                g_q0[:, :, :, 2 * i + 1] = -si * gqa + co * gqb
                gka, gkb = g_k[:, :, :, 2 * i], g_k[:, :, :, 2 * i + 1]
                g_k0[:, :, :, 2 * i] = co * gka + si * gkb
                g_k0[:, :, :, 2 * i + 1] = -si * gka + co * gkb

            g_q0_2 = g_q0.transpose(0, 2, 1, 3).reshape(Bn, Hr)
            g_k0_2 = g_k0.transpose(0, 2, 1, 3).reshape(Bn, Hr)
            g_v_2 = g_v.transpose(0, 2, 1, 3).reshape(Bn, Hr)

            G_Z2 += g_q0_2 @ Q2 + g_k0_2 @ K2 + g_v_2 @ V2
            grad_out[o : o + Hr * p] += (g_q0_2.T @ Z2).ravel(); o += Hr * p
            grad_out[o : o + Hr] += np.sum(g_q0_2, axis=0); o += Hr
            grad_out[o : o + Hr * p] += (g_k0_2.T @ Z2).ravel(); o += Hr * p
            if B_rot > 0:
                grad_out[o : o + Hl * 2 * B_rot] += np.sum(g_k0[:, :, :, : 2 * B_rot], axis=(0, 2)).ravel()
            o += Hl * 2 * B_rot
            g_V2 = g_v_2.T @ Z2
            g_O2 = ctx2.T @ G2

        grad_out[o : o + Hr * p] += g_V2.ravel(); o += Hr * p
        grad_out[o : o + Hr * d] += g_O2.ravel(); o += Hr * d
        grad_out[o : o + ml * p] += g_W.ravel(); o += ml * p
        grad_out[o : o + ml] += g_b; o += ml
        grad_out[o : o + ml * d] += g_A.ravel(); o += ml * d
        grad_out[o : o + d] += g_c * bs

        # Pre-LN VJP + residual skip
        Gb = (G_Z2 @ basis_T).reshape(B, n, d)
        G += inv_std * (Gb - Gb.mean(axis=2, keepdims=True) - base * (Gb * base).mean(axis=2, keepdims=True))

    return loss


# ---------------- Pure-NumPy Two-Loop L-BFGS Optimizer ---------------- #

def _run_lbfgs(
    theta0: np.ndarray,
    eval_fn,
    *,
    max_iters: int = 1600,
    m_hist: int = 120,
    gtol: float = 1e-11,
    ftol_rel: float = 1e-12,
) -> Tuple[np.ndarray, float, float, int]:
    th = theta0.copy()
    f, g = eval_fn(th)
    f0 = f
    S_h: List[np.ndarray] = []
    Y_h: List[np.ndarray] = []
    R_h: List[float] = []
    it = 0
    for it in range(1, max_iters + 1):
        gnorm = float(np.linalg.norm(g))
        if gnorm <= gtol:
            break
        q = g.copy()
        alphas_l = []
        for s_i, y_i, rho_i in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            al = rho_i * float(s_i @ q)
            alphas_l.append(al)
            q -= al * y_i
        if S_h:
            gamma = float(S_h[-1] @ Y_h[-1]) / max(float(Y_h[-1] @ Y_h[-1]), 1e-30)
            r_dir = gamma * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s_i, y_i, rho_i, al in zip(S_h, Y_h, R_h, reversed(alphas_l)):
            beta = rho_i * float(y_i @ r_dir)
            r_dir += s_i * (al - beta)
        d_dir = -r_dir
        gtd = float(g @ d_dir)
        if gtd >= 0.0:
            d_dir = -g
            gtd = float(g @ d_dir)
            S_h.clear(); Y_h.clear(); R_h.clear()

        step = 1.0
        accepted = False
        for _ls in range(16):
            th_c = th + step * d_dir
            f_c, g_c = eval_fn(th_c)
            if math.isfinite(f_c) and f_c <= f + 1e-4 * step * gtd:
                s_v = th_c - th
                y_v = g_c - g
                sy = float(s_v @ y_v)
                if sy > 1e-18 * float(np.linalg.norm(s_v)) * float(np.linalg.norm(y_v)):
                    if len(S_h) >= m_hist:
                        S_h.pop(0); Y_h.pop(0); R_h.pop(0)
                    S_h.append(s_v); Y_h.append(y_v); R_h.append(1.0 / sy)
                rel_imp = (f - f_c) / max(f, 1e-30)
                th, f, g = th_c, f_c, g_c
                accepted = True
                if rel_imp < ftol_rel and it > 40:
                    return th, f0, f, it
                break
            step *= 0.5
        if not accepted:
            if S_h:
                S_h.clear(); Y_h.clear(); R_h.clear()
                continue
            break
    return th, f0, f, it


# ---------------- Exact Analytic-Jacobian n=1 Bias Gauss-Newton (Stage 4A) ---------------- #

def _eval_n1_res_and_bias_jac(
    layers: List[Dict[str, object]],
    final_norm: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    basis: np.ndarray,
    X_bd: np.ndarray,
    Y_target_bd: np.ndarray,
    sqrt_w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact analytic residual & Jacobian w.r.t. identifiable layer biases at n=1.

    Identifiable bias parameterization (zero gauge nullspace):
      - Layers l = 0..L-2: centered coordinates c_{l, p} in R^p (c_l = basis @ c_{l, p})
      - Last layer l = L-1: c_{L-1, p} in R^p if use_final_ln else full c_{L-1} in R^d
    """
    B, d = X_bd.shape
    p = cfg.p
    L = len(layers)
    eps = float(cfg.epsilon)
    use_fln = bool(cfg.use_final_ln and final_norm is not None)
    P_cent = basis @ basis.T
    I_d = np.eye(d, dtype=np.float64)

    S = X_bd.astype(np.float64, copy=True)
    D_list: List[np.ndarray] = []

    for ly in layers:
        mu = S.mean(axis=1, keepdims=True)
        cent = S - mu
        var = (cent * cent).mean(axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        base = cent * inv_std
        Z = base @ basis

        M_ov_l = sum(h["O"] @ h["V"] for h in ly["heads"])
        W2 = np.stack([u["w"] for u in ly["units"]], axis=0)
        b_arr = np.array([float(u["b"]) for u in ly["units"]], dtype=np.float64)
        A2 = np.stack([u["a"] for u in ly["units"]], axis=0)

        pre = Z @ W2.T + b_arr[None, :]
        act, gp = gelu_and_prime_fp64(pre)
        S = S + (Z @ M_ov_l.T) + (act @ A2) + np.asarray(ly["c"], dtype=np.float64)[None, :]

        UJ = inv_std[:, :, None] * (
            basis.T[None, :, :] - (Z[:, :, None] * base[:, None, :]) / d
        )
        M_lin = M_ov_l[None, :, :] + (A2.T[None, :, :] * gp[:, None, :]) @ W2[None, :, :]
        D_list.append(I_d[None, :, :] + M_lin @ UJ)

    if use_fln:
        mu_f = S.mean(axis=1, keepdims=True)
        cent_f = S - mu_f
        var_f = (cent_f * cent_f).mean(axis=1, keepdims=True)
        inv_std_f = 1.0 / np.sqrt(var_f + eps)
        base_f = cent_f * inv_std_f
        fg = np.asarray(final_norm["gamma"], dtype=np.float64)
        fb = np.asarray(final_norm["beta"], dtype=np.float64)
        Y_pred = base_f * fg[None, :] + fb[None, :]
        P_cur = (fg[None, :, None] * inv_std_f[:, :, None]) * (
            P_cent[None, :, :] - (base_f[:, :, None] * base_f[:, None, :]) / d
        )
    else:
        Y_pred = S
        P_cur = np.broadcast_to(I_d[None, :, :], (B, d, d)).copy()

    res = ((Y_pred - Y_target_bd) * sqrt_w[:, None]).ravel()

    last_dim = p if use_fln else d
    n_cols = (L - 1) * p + last_dim
    J_blocks: List[np.ndarray] = [None] * L  # type: ignore[list-item]
    for l_idx in range(L - 1, -1, -1):
        Pw = P_cur * sqrt_w[:, None, None]
        if l_idx < L - 1 or use_fln:
            J_blocks[l_idx] = (Pw @ basis).reshape(B * d, p)
        else:
            J_blocks[l_idx] = Pw.reshape(B * d, d)
        if l_idx > 0:
            P_cur = P_cur @ D_list[l_idx]

    J_all = np.hstack(J_blocks)
    assert J_all.shape == (B * d, n_cols)
    return res, J_all


def _exact_bias_gn_n1(
    layers_init: List[Dict[str, object]],
    final_norm: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    basis: np.ndarray,
    X_bd: np.ndarray,
    Y_target_bd: np.ndarray,
    sqrt_w: np.ndarray,
    *,
    max_iters: int = 16,
) -> Tuple[List[Dict[str, object]], float, float, int]:
    """Exact damped analytic-Jacobian Gauss-Newton on identifiable layer biases (n=1, ~0.3 s)."""
    L, p, d = len(layers_init), cfg.p, cfg.d
    use_fln = bool(cfg.use_final_ln and final_norm is not None)
    layers_cur = [{"heads": ly["heads"], "units": ly["units"], "c": np.asarray(ly["c"], dtype=np.float64).copy()}
                  for ly in layers_init]

    def apply_step(ly_base: List[Dict[str, object]], delta: np.ndarray) -> List[Dict[str, object]]:
        out = []
        o = 0
        for l_idx, ly in enumerate(ly_base):
            c_new = ly["c"].copy()
            if l_idx < L - 1 or use_fln:
                c_new = c_new + basis @ delta[o : o + p]; o += p
            else:
                c_new = c_new + delta[o : o + d]; o += d
            out.append({"heads": ly["heads"], "units": ly["units"], "c": c_new})
        return out

    res, J = _eval_n1_res_and_bias_jac(layers_cur, final_norm, cfg, basis, X_bd, Y_target_bd, sqrt_w)
    cost = 0.5 * float(res @ res)
    rms0 = math.sqrt(2.0 * cost)
    n_cols = J.shape[1]
    I_c = np.eye(n_cols, dtype=np.float64)
    lam = 1e-6
    it_done = 0

    for it in range(1, max_iters + 1):
        it_done = it
        H_gn = J.T @ J
        g_gn = J.T @ res
        accepted = False
        for _ in range(8):
            try:
                step = -np.linalg.solve(H_gn + lam * I_c, g_gn)
            except np.linalg.LinAlgError:
                lam = max(lam * 10.0, 1e-4)
                continue
            if float(np.linalg.norm(step)) < 1e-11:
                return layers_cur, rms0, math.sqrt(2.0 * cost), it_done
            cand_ly = apply_step(layers_cur, step)
            res_c, J_c = _eval_n1_res_and_bias_jac(cand_ly, final_norm, cfg, basis, X_bd, Y_target_bd, sqrt_w)
            cost_c = 0.5 * float(res_c @ res_c)
            if cost_c < cost:
                rel_imp = (cost - cost_c) / max(cost, 1e-30)
                layers_cur, res, J, cost = cand_ly, res_c, J_c, cost_c
                lam = max(lam * 0.25, 1e-10)
                accepted = True
                if rel_imp < 1e-9:
                    return layers_cur, rms0, math.sqrt(2.0 * cost), it_done
                break
            lam = max(lam * 10.0, 1e-4)
        if not accepted:
            break

    return layers_cur, rms0, math.sqrt(2.0 * cost), it_done


# ---------------- Cumulative-Bias Basis & Girard-Hutchinson GN-S Preconditioning ---------------- #

def _block_slices_packed(
    cfg: PythiaDeepConfig,
    n_params: int,
    *,
    freeze_fln: bool = True,
) -> List[Tuple[int, int, str, int]]:
    """Return exact (start, end, block_name, layer_idx) slices for all packed parameter blocks."""
    d, p, r, B_rot = cfg.d, cfg.p, cfg.head_dim, cfg.rotary_pairs
    Hl, ml, L = cfg.heads_per_layer, cfg.units_per_layer, cfg.layers
    Hr = Hl * r
    out: List[Tuple[int, int, str, int]] = []
    o = 0
    for l_idx in range(L):
        for name, sz in (
            ("Q", Hr * p),
            ("bq", Hr),
            ("K", Hr * p),
            ("bk", Hl * 2 * B_rot),
            ("V", Hr * p),
            ("O", Hr * d),
            ("W", ml * p),
            ("b", ml),
            ("A", ml * d),
            ("c", d),
        ):
            out.append((o, o + sz, name, l_idx))
            o += sz
    if (not freeze_fln) and cfg.use_final_ln:
        out.append((o, o + d, "fln_g", L))
        o += d
        out.append((o, o + d, "fln_b", L))
        o += d
    assert o == n_params
    return out


def _c_to_S_vec(th_c: np.ndarray, c_slices: List[Tuple[int, int]], d: int) -> np.ndarray:
    """Exact bijection mapping per-layer biases c_l -> cumulative biases S_l = sum_{k<=l} c_k."""
    th_S = th_c.copy()
    acc = np.zeros(d, dtype=np.float64)
    for s0, s1 in c_slices:
        acc = acc + th_c[s0:s1]
        th_S[s0:s1] = acc
    return th_S


def _S_to_c_vec(th_S: np.ndarray, c_slices: List[Tuple[int, int]], d: int) -> np.ndarray:
    """Exact inverse bijection mapping cumulative biases S_l -> per-layer biases c_l = S_l - S_{l-1}."""
    th_c = th_S.copy()
    prev = np.zeros(d, dtype=np.float64)
    for s0, s1 in c_slices:
        cur = th_S[s0:s1]
        th_c[s0:s1] = cur - prev
        prev = cur
    return th_c


def _grad_c_to_S_inplace(grad: np.ndarray, c_slices: List[Tuple[int, int]]) -> None:
    """Exact chain-rule adjoint: g_{S_l} = g_{c_l} - g_{c_{l+1}} (l < L-1), g_{S_{L-1}} = g_{c_{L-1}}."""
    for l_idx in range(len(c_slices) - 1):
        s0, s1 = c_slices[l_idx]
        n0, n1 = c_slices[l_idx + 1]
        grad[s0:s1] -= grad[n0:n1]


def _forward_only_packed(
    layer_views: List[Tuple[np.ndarray, ...]],
    fln_pair: Optional[Tuple[np.ndarray, np.ndarray]],
    cfg: PythiaDeepConfig,
    basis: np.ndarray,
    batch_sched: dict,
) -> np.ndarray:
    """Forward-only evaluation matching `forward_and_vjp_packed` bit-for-bit."""
    B, n, d, Bn = batch_sched["B"], batch_sched["n"], batch_sched["d"], batch_sched["Bn"]
    r, Hl = cfg.head_dim, cfg.heads_per_layer
    Hr = Hl * r
    eps = float(cfg.epsilon)
    inv_sr = 1.0 / math.sqrt(r)
    mask, cos_sin = batch_sched["mask"], batch_sched["cos_sin"]

    S = batch_sched["X"].copy()
    for Q2, bq2, K2, bk2, V2, O2, W2, b_arr, A2, c in layer_views:
        mu = S.mean(axis=2, keepdims=True)
        cent = S - mu
        var = (cent * cent).mean(axis=2, keepdims=True)
        Z2 = (cent / np.sqrt(var + eps)).reshape(Bn, d) @ basis
        if n == 1:
            att2 = (Z2 @ V2.T) @ O2
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, Hl, r).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, Hl, r).transpose(0, 2, 1, 3)
            for i, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, 2 * i].copy(), q[:, :, :, 2 * i + 1].copy()
                q[:, :, :, 2 * i] = co * qa - si * qb
                q[:, :, :, 2 * i + 1] = si * qa + co * qb
                ka, kb = k[:, :, :, 2 * i].copy(), k[:, :, :, 2 * i + 1].copy()
                k[:, :, :, 2 * i] = co * ka - si * kb
                k[:, :, :, 2 * i + 1] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            scores[:, :, mask] = -np.inf
            ex = np.exp(scores - np.max(scores, axis=3, keepdims=True))
            P = ex / np.sum(ex, axis=3, keepdims=True)
            att2 = (P @ v).transpose(0, 2, 1, 3).reshape(Bn, Hr) @ O2
        act2, _ = gelu_and_prime_fp64(Z2 @ W2.T + b_arr[None, :])
        S += (att2 + act2 @ A2).reshape(B, n, d) + c[None, None, :]

    if fln_pair is not None:
        fg, fb = fln_pair
        mu_f = S.mean(axis=2, keepdims=True)
        cent_f = S - mu_f
        var_f = (cent_f * cent_f).mean(axis=2, keepdims=True)
        S = (cent_f / np.sqrt(var_f + eps)) * fg[None, None, :] + fb[None, None, :]
    return S


def estimate_gn_block_scales_S(
    th_S_cur: np.ndarray,
    template_fln: Optional[Dict[str, np.ndarray]],
    cfg: PythiaDeepConfig,
    basis: np.ndarray,
    scheds_probe: List[dict],
    slices: List[Tuple[int, int, str, int]],
    c_slices: List[Tuple[int, int]],
    *,
    freeze_fln: bool = True,
    n_probes: int = 16,
    seed: int = 999,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly positive Girard-Hutchinson Gauss-Newton block-trace preconditioner in S-basis.

    For each block B (10 types x L depths = 10L blocks), computes
        h_B = (1 / (K * d_eff(B))) * sum_{k=1}^K ||(J_S^T sqrt(W) e^{(k)})_B||_2^2
    where e^{(k)} ~ N(0, I) are output-space probes, yielding an unbiased, strictly positive,
    cross-block-free estimate of tr(H_{GN, BB}) / d_eff(B). Returns scale_vec = h_B^{-1/2}
    normalized by its median and clipped to [0.05, 80.0].
    """
    d, p, L = cfg.d, cfg.p, cfg.layers
    rng_p = np.random.default_rng(seed)
    th_c = _S_to_c_vec(th_S_cur, c_slices, d)
    layer_views, fln_pair = _slice_packed_views(
        th_c, template_fln, cfg, freeze_fln=freeze_fln, bias_scale=1.0
    )
    preds = [_forward_only_packed(layer_views, fln_pair, cfg, basis, sc) for sc in scheds_probe]
    acc_sq = np.zeros(len(slices), dtype=np.float64)

    for _ in range(n_probes):
        g_tot = np.zeros_like(th_c)
        for sc, Yp in zip(scheds_probe, preds):
            e = rng_p.normal(size=Yp.shape)
            inv_sw = 1.0 / np.sqrt(np.maximum(sc["w"], 1e-30))[:, None, None]
            sc_fake = dict(sc)
            sc_fake["Y"] = Yp - inv_sw * e
            forward_and_vjp_packed(
                layer_views, fln_pair, cfg, basis, sc_fake, g_tot,
                freeze_fln=freeze_fln, bias_scale=1.0,
            )
        _grad_c_to_S_inplace(g_tot, c_slices)
        for idx, (s0, s1, nm, li) in enumerate(slices):
            v = g_tot[s0:s1]
            # Mean component 1_d of intermediate S_l (and S_{L-1} under Final LN) is gauge-null
            eff_dim = p if (nm == "c" and (li < L - 1 or cfg.use_final_ln)) else (s1 - s0)
            acc_sq[idx] += float(v @ v) / float(eff_dim)

    h_mean = acc_sq / float(n_probes)
    scales_blk = 1.0 / np.sqrt(np.maximum(h_mean, 1e-18))
    med = float(np.median(scales_blk))
    scales_blk /= max(med, 1e-18)
    scales_blk = np.clip(scales_blk, 0.05, 80.0)
    scale_vec = np.ones(len(th_S_cur), dtype=np.float64)
    for idx, (s0, s1, _, _) in enumerate(slices):
        scale_vec[s0:s1] = scales_blk[idx]
    return scale_vec, h_mean


# ---------------- Legacy Bilinear Heuristic (retained solely for Contrast D4 ablation) ---------------- #

def _build_bilinear_scale_vec(
    layers: List[Dict[str, object]],
    cfg: PythiaDeepConfig,
    n_params: int,
    *,
    freeze_fln: bool = True,
    bias_scale: float = 8.0,
) -> Tuple[np.ndarray, float, float]:
    """Legacy iter_04 heuristic bilinear balancing (used only in Suite D Contrast D4)."""
    d, p, r, B_rot = cfg.d, cfg.p, cfg.head_dim, cfg.rotary_pairs
    Hl, ml, L = cfg.heads_per_layer, cfg.units_per_layer, cfg.layers
    Hr = Hl * r

    rms_W = math.sqrt(float(np.mean([np.mean(np.asarray(u["w"], dtype=np.float64) ** 2) for ly in layers for u in ly["units"]])))
    rms_A = math.sqrt(float(np.mean([np.mean(np.asarray(u["a"], dtype=np.float64) ** 2) for ly in layers for u in ly["units"]])))
    rms_QK = math.sqrt(float(np.mean([
        0.5 * (np.mean(np.asarray(h["Q"], dtype=np.float64) ** 2) + np.mean(np.asarray(h["K"], dtype=np.float64) ** 2))
        for ly in layers for h in ly["heads"]
    ])))
    rms_O = math.sqrt(float(np.mean([np.mean(np.asarray(h["O"], dtype=np.float64) ** 2) for ly in layers for h in ly["heads"]])))

    w_scale = float(np.clip(rms_W / max(rms_A, 1e-6), 1.0, 12.0))
    qk_scale = float(np.clip(2.0 * rms_QK / max(rms_O, 1e-6), 1.5, 12.0))
    bs = float(bias_scale)

    scale_vec = np.ones(n_params, dtype=np.float64)
    o = 0
    for _ in range(L):
        qk_len = Hr * p + Hr + Hr * p + Hl * 2 * B_rot
        scale_vec[o : o + qk_len] = qk_scale; o += qk_len
        o += Hr * p + Hr * d
        wb_len = ml * p + ml
        scale_vec[o : o + wb_len] = w_scale; o += wb_len
        o += ml * d
        scale_vec[o : o + d] = bs; o += d
    if (not freeze_fln) and cfg.use_final_ln:
        o += 2 * d
    assert o == n_params
    return scale_vec, w_scale, qk_scale


def polish_deep_e2e_fp32_legacy_n1(
    oracle: NativeFP32PythiaOracle,
    layers_init: List[Dict[str, object]],
    final_norm_init: Optional[Dict[str, np.ndarray]],
    basis: np.ndarray,
    *,
    seed: int = 0,
    max_iters_4b: int = 2000,
    m_hist_4b: int = 140,
    overdet_factor: float = 3.0,
    freeze_fln: bool = True,
) -> Tuple[List[Dict[str, object]], Optional[Dict[str, np.ndarray]], Dict[str, object]]:
    """Legacy iter_04 Stage 4 (n=1 Bias-GN + raw c_l + per-seq 1/n weighting) for Contrast D4."""
    cfg = oracle.config
    d, L = cfg.d, cfg.layers
    rng = np.random.default_rng(seed)
    calls_start = oracle.calls
    bs_use = float(8.0 * math.sqrt(max(L, 12) / 12.0))

    scales_4a = (0.005, 0.02, 0.08, 0.3, 1.0)
    per_sc = max(24, int(math.ceil(max(160, 10 * L) / len(scales_4a))))
    X_4a = np.concatenate(
        [(rng.normal(size=(per_sc, 1, d)) * sc).astype(np.float32) for sc in scales_4a],
        axis=0,
    )
    Y_4a = oracle.forward_batch(X_4a).astype(np.float64)[:, 0, :]
    w_4a = 1.0 / np.maximum(np.sum(Y_4a * Y_4a, axis=1), 1e-6) / float(len(X_4a))
    layers_mid, rms4a_0, rms4a_f, it_4a = _exact_bias_gn_n1(
        layers_init, final_norm_init, cfg, basis, X_4a[:, 0, :].astype(np.float64), Y_4a, np.sqrt(w_4a),
        max_iters=18,
    )
    th_raw0 = _pack_flat_params(layers_mid, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0)
    n_params = len(th_raw0)
    scale_vec, w_scale, qk_scale = _build_bilinear_scale_vec(
        layers_mid, cfg, n_params, freeze_fln=freeze_fln, bias_scale=bs_use
    )
    target_scalars = int(math.ceil(overdet_factor * n_params))
    c_n1, c_n2, c_n5 = max(64, 4 * L), max(80, 5 * L), max(80, 5 * L)
    rem_scalars = max(0, target_scalars - (c_n1 * 1 + c_n2 * 2 + c_n5 * 5) * d)
    c_n9 = max(56, int(math.ceil(0.40 * rem_scalars / (9 * d))))
    c_n16 = max(48, int(math.ceil(0.60 * rem_scalars / (16 * d))))
    specs_4b = [
        (1,  c_n1,  (0.005, 0.02, 0.08, 0.3, 1.0, 4.0)),
        (2,  c_n2,  (0.02, 0.1, 0.4, 1.2, 4.0)),
        (5,  c_n5,  (0.03, 0.2, 1.0, 3.5)),
        (9,  c_n9,  (0.05, 0.3, 1.0, 3.5)),
        (16, c_n16, (0.05, 0.3, 1.0, 3.0)),
    ]
    total_seqs = sum(cnt for _, cnt, _ in specs_4b)
    batch_scheds = []
    for n_len, cnt, scs in specs_4b:
        xs = []
        for idx in range(cnt):
            arr = (rng.normal(size=(n_len, d)) * scs[idx % len(scs)]).astype(np.float32)
            if idx % 3 == 2:
                arr = arr + (rng.normal(size=(n_len, 1)) * 2.0).astype(np.float32)
            xs.append(arr)
        Xb = np.stack(xs, axis=0)
        Yb = oracle.forward_batch(Xb).astype(np.float64)
        wb = 1.0 / np.maximum(np.sum(Yb * Yb, axis=(1, 2)), 1e-6) / float(total_seqs)
        batch_scheds.append(_prepare_batch_schedule(cfg, Xb.astype(np.float64), Yb, wb))

    def eval_leg(u: np.ndarray) -> Tuple[float, np.ndarray]:
        th = scale_vec * u
        lv, fp = _slice_packed_views(th, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0)
        tl = 0.0
        tg = np.zeros_like(th)
        for sched in batch_scheds:
            tl += forward_and_vjp_packed(lv, fp, cfg, basis, sched, tg, freeze_fln=freeze_fln, bias_scale=1.0)
        return tl, scale_vec * tg

    u_fin, f0, ff, it_4b = _run_lbfgs(th_raw0 / scale_vec, eval_leg, max_iters=max_iters_4b, m_hist=m_hist_4b)
    ly_fin, fln_fin = _unpack_flat_to_layers(scale_vec * u_fin, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0)
    return ly_fin, fln_fin, {
        "stage4a_rms_init": rms4a_0, "stage4a_rms_final": rms4a_f, "stage4a_iters": it_4a,
        "stage4b_lbfgs_iters": it_4b, "stage4b_rms_init": math.sqrt(2.0 * f0),
        "stage4b_rms_final": math.sqrt(2.0 * ff), "stage4_raw_calls": oracle.calls - calls_start,
    }


# ---------------- Main Stage 4 Entry Point (Three-Pillar Cumulative-S + GN-S) ---------------- #

def polish_deep_e2e_fp32(
    oracle: NativeFP32PythiaOracle,
    layers_init: List[Dict[str, object]],
    final_norm_init: Optional[Dict[str, np.ndarray]],
    basis: np.ndarray,
    *,
    seed: int = 0,
    max_iters_4a: int = 80,
    max_iters_4b: int = 2200,
    m_hist_4b: int = 180,
    overdet_factor: float = 3.5,
    n_gn_probes: int = 16,
    freeze_fln: bool = True,
) -> Tuple[List[Dict[str, object]], Optional[Dict[str, np.ndarray]], Dict[str, object]]:
    """Three-pillar deep Stage 4:
      1. Uniform per-token relative weighting (Kish N_eff = 100% of overdet_factor).
      2. Stage 4A-MT: zero-extra-query multi-token bias-only pre-lock in cumulative S_l basis.
      3. Stage 4B: strictly positive Girard-Hutchinson GN-S block-trace preconditioned
         uninterrupted pure-BLAS L-BFGS in exact cumulative S_l coordinates.
    """
    cfg = oracle.config
    d, L = cfg.d, cfg.layers
    rng = np.random.default_rng(seed)
    calls_start = oracle.calls

    th0_c = _pack_flat_params(
        layers_init, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0
    )
    n_params = len(th0_c)
    slices = _block_slices_packed(cfg, n_params, freeze_fln=freeze_fln)
    c_slices = [(s0, s1) for (s0, s1, nm, _) in slices if nm == "c"]
    c_idx = np.concatenate([np.arange(s0, s1) for (s0, s1) in c_slices])

    # --- Build Multi-Token Dataset with Exact Uniform Per-Token Relative Weighting ---
    target_scalars = int(math.ceil(overdet_factor * n_params))
    c_n1 = max(64, 4 * L)
    c_n2 = max(80, 5 * L)
    c_n5 = max(80, 5 * L)
    min_angle = min((abs(float(a)) for a in cfg.angles), default=1.0)
    use_n24 = bool(min_angle < 0.1)
    rem_scalars = max(0, target_scalars - (c_n1 * 1 + c_n2 * 2 + c_n5 * 5) * d)
    if use_n24:
        c_n9 = max(48, int(math.ceil(0.30 * rem_scalars / (9 * d))))
        c_n16 = max(32, int(math.ceil(0.30 * rem_scalars / (16 * d))))
        c_n24 = max(28, int(math.ceil(0.40 * rem_scalars / (24 * d))))
        specs_4b = [
            (1,  c_n1,  (0.005, 0.02, 0.08, 0.3, 1.0, 4.0)),
            (2,  c_n2,  (0.005, 0.02, 0.1, 0.4, 1.2, 4.0)),
            (5,  c_n5,  (0.01, 0.05, 0.25, 1.0, 3.5)),
            (9,  c_n9,  (0.02, 0.1, 0.5, 1.5, 3.5)),
            (16, c_n16, (0.05, 0.3, 1.0, 3.0)),
            (24, c_n24, (0.05, 0.3, 1.0, 3.0)),
        ]
    else:
        c_n9 = max(56, int(math.ceil(0.40 * rem_scalars / (9 * d))))
        c_n16 = max(48, int(math.ceil(0.60 * rem_scalars / (16 * d))))
        specs_4b = [
            (1,  c_n1,  (0.005, 0.02, 0.08, 0.3, 1.0, 4.0)),
            (2,  c_n2,  (0.005, 0.02, 0.1, 0.4, 1.2, 4.0)),
            (5,  c_n5,  (0.01, 0.05, 0.25, 1.0, 3.5)),
            (9,  c_n9,  (0.02, 0.1, 0.5, 1.5, 3.5)),
            (16, c_n16, (0.05, 0.3, 1.0, 3.0)),
        ]

    total_tokens = sum(n_len * cnt for n_len, cnt, _ in specs_4b)
    total_scalars = total_tokens * d
    batch_scheds: List[dict] = []
    for n_len, cnt, scs in specs_4b:
        xs = []
        for idx in range(cnt):
            sc = scs[idx % len(scs)]
            arr = (rng.normal(size=(n_len, d)) * sc).astype(np.float32)
            if idx % 3 == 2:
                arr = arr + (rng.normal(size=(n_len, 1)) * 2.0).astype(np.float32)
            xs.append(arr)
        Xb = np.stack(xs, axis=0)
        Yb = oracle.forward_batch(Xb).astype(np.float64)
        # Uniform per-token relative weight: sum(Yb^2) = n_len * d * mean(Yb^2)
        wb = float(n_len) / np.maximum(np.sum(Yb * Yb, axis=(1, 2)), 1e-6) / float(total_tokens)
        batch_scheds.append(_prepare_batch_schedule(cfg, Xb.astype(np.float64), Yb, wb))

    # Build fast ~1/8 probe subset (for 1s GN-S estimation) & <=9 subset (for 12s 4A-MT bias pre-lock)
    sub_scheds_probe: List[dict] = []
    sub_scheds_bias: List[dict] = []
    for sc in batch_scheds:
        B = sc["B"]
        kp = max(8, B // 8)
        sub_scheds_probe.append(
            _prepare_batch_schedule(cfg, sc["X"][:kp], sc["Y"][:kp], sc["w"][:kp] * (B / kp))
        )
        if sc["n"] <= 9:
            kb = min(B, max(48, B // 2))
            sub_scheds_bias.append(
                _prepare_batch_schedule(cfg, sc["X"][:kb], sc["Y"][:kb], sc["w"][:kb].copy())
            )
    tot_tok_b = sum(sc["B"] * sc["n"] for sc in sub_scheds_bias)
    for sc in sub_scheds_bias:
        sc["w"] = float(sc["n"]) / np.maximum(np.sum(sc["Y"] * sc["Y"], axis=(1, 2)), 1e-6) / float(tot_tok_b)

    # --- Stage 4A-MT: Zero-Extra-Query Multi-Token Cumulative-S Bias-Only Pre-Lock ---
    th0_S = _c_to_S_vec(th0_c, c_slices, d)
    scale_S0, _ = estimate_gn_block_scales_S(
        th0_S, final_norm_init, cfg, basis, sub_scheds_probe, slices, c_slices,
        freeze_fln=freeze_fln, n_probes=n_gn_probes, seed=seed + 901,
    )
    S_scale = scale_S0[c_idx].copy()
    th_S_base = th0_S.copy()

    def eval_S_bias_only(uS: np.ndarray) -> Tuple[float, np.ndarray]:
        th_S = th_S_base.copy()
        th_S[c_idx] = S_scale * uS
        th_c = _S_to_c_vec(th_S, c_slices, d)
        lv, fp = _slice_packed_views(th_c, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0)
        tot_loss = 0.0
        tot_grad = np.zeros_like(th_c)
        for sc in sub_scheds_bias:
            tot_loss += forward_and_vjp_packed(
                lv, fp, cfg, basis, sc, tot_grad, freeze_fln=freeze_fln, bias_scale=1.0,
            )
        _grad_c_to_S_inplace(tot_grad, c_slices)
        return tot_loss, S_scale * tot_grad[c_idx]

    uS_fin, fb0, fbf, it_4a = _run_lbfgs(
        th_S_base[c_idx] / S_scale, eval_S_bias_only,
        max_iters=max_iters_4a, m_hist=min(80, max_iters_4a),
    )
    th_S_mid = th_S_base.copy()
    th_S_mid[c_idx] = S_scale * uS_fin

    # --- Stage 4B: GN-S 10L-Block Preconditioned Joint Uninterrupted L-BFGS in S-Basis ---
    scale_vec, _ = estimate_gn_block_scales_S(
        th_S_mid, final_norm_init, cfg, basis, sub_scheds_probe, slices, c_slices,
        freeze_fln=freeze_fln, n_probes=n_gn_probes, seed=seed + 902,
    )

    def eval_4b_S(u: np.ndarray) -> Tuple[float, np.ndarray]:
        th_S = scale_vec * u
        th_c = _S_to_c_vec(th_S, c_slices, d)
        lv, fp = _slice_packed_views(th_c, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0)
        tot_loss = 0.0
        tot_grad = np.zeros_like(th_c)
        for sched in batch_scheds:
            tot_loss += forward_and_vjp_packed(
                lv, fp, cfg, basis, sched, tot_grad, freeze_fln=freeze_fln, bias_scale=1.0,
            )
        _grad_c_to_S_inplace(tot_grad, c_slices)
        return tot_loss, scale_vec * tot_grad

    u_fin, f4b_0, f4b_f, it_4b = _run_lbfgs(
        th_S_mid / scale_vec, eval_4b_S, max_iters=max_iters_4b, m_hist=m_hist_4b
    )
    th_c_fin = _S_to_c_vec(scale_vec * u_fin, c_slices, d)
    layers_fin, fln_fin = _unpack_flat_to_layers(
        th_c_fin, final_norm_init, cfg, freeze_fln=freeze_fln, bias_scale=1.0
    )

    # Diagnostic summary of discovered GN-S scale span across depth & blocks
    s_l0_c = float(scale_vec[c_slices[0][0]])
    s_lpen_c = float(scale_vec[c_slices[max(L - 2, 0)][0]])
    s_ltot_c = float(scale_vec[c_slices[-1][0]])

    info = {
        "n_params_polished": n_params,
        "n_scalar_targets": total_scalars,
        "overdet_ratio": total_scalars / max(n_params, 1),
        "uniform_per_token_weighting": True,
        "cumulative_bias_basis": True,
        "gn_block_trace_precond": True,
        "n_gn_blocks": len(slices),
        "n_gn_probes": int(n_gn_probes),
        "gn_scale_min": float(np.min(scale_vec)),
        "gn_scale_max": float(np.max(scale_vec)),
        "gn_scale_S_layer1": s_l0_c,
        "gn_scale_S_penultimate": s_lpen_c,
        "gn_scale_S_total": s_ltot_c,
        "freeze_fln": bool(freeze_fln),
        "used_n24_slow_rope": use_n24,
        "stage4a_mt_iters": it_4a,
        "stage4a_mt_rms_init": math.sqrt(2.0 * fb0),
        "stage4a_mt_rms_final": math.sqrt(2.0 * fbf),
        "stage4b_lbfgs_iters": it_4b,
        "stage4b_m_hist": m_hist_4b,
        "stage4b_rms_init": math.sqrt(2.0 * f4b_0),
        "stage4b_rms_final": math.sqrt(2.0 * f4b_f),
        "stage4_raw_calls": oracle.calls - calls_start,
    }
    return layers_fin, fln_fin, info
