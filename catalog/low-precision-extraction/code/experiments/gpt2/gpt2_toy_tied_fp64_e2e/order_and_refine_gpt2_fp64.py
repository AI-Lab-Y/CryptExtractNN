"""Stages 4, 5, and 6 for Track 1A (GPT-2 / OPT) in Online FP64:
  - Stage 4  : Serial 2L-sublayer ordering via high-ratio T_x^perp (with APE p_0 & Final LN).
  - Stage 5A : Finite-scale n=1 + n=2 analytic-backprop polish of (p_0, c_{A,l}, c_{F,l}).
  - Stage 5B : Zero-difference O(1) multi-length analytic-backprop L-BFGS-B joint refinement.
  - Stage 6  : Interface B Theorem 2 exact tied-vocabulary decoupling E(s, r) via O(d)
               discrete 2-token queries (recovering gamma_f, beta_f, and ALL unseen tokens).

Zero Ground-Truth Leakage. Strictly IEEE-754 float64.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares, minimize

from model_gpt2_fp64 import GPT2Config
from oracle_tangent_fp64 import TangentLimitFP64Oracle, gelu_derivs


# ======================================================================================
# Canonical 1A Model Forward & Exact Reverse-Mode Backpropagation (Centered R^p Coords)
# ======================================================================================
def _ln_p_fwd(h: np.ndarray, d: int, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    """Centered unit LayerNorm in R^p: z = h / sqrt(||h||^2 / d + eps)."""
    v = np.sum(h * h, axis=-1, keepdims=True) / float(d) + eps
    inv_s = 1.0 / np.sqrt(v)
    return h * inv_s, inv_s


def _ln_p_bwd(gz: np.ndarray, z: np.ndarray, inv_s: np.ndarray, d: int) -> np.ndarray:
    """Exact VJP of _ln_p_fwd."""
    dot = np.sum(gz * z, axis=-1, keepdims=True) / float(d)
    return inv_s * (gz - dot * z)


def canonical_forward_batch(
    model: Dict[str, object],
    X_in: np.ndarray,
    *,
    return_uc: bool = False,
) -> np.ndarray:
    """Evaluate canonical 1A GPT-2 model on continuous batch X_in of shape (B, n, d)."""
    cfg: GPT2Config = model["cfg"]
    U: np.ndarray = model["U"]
    d, p, r = int(cfg.d), int(cfg.p), int(cfg.r)
    eps = float(cfg.eps)
    inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0
    act_name = str(cfg.activation)

    X = np.asarray(X_in, dtype=np.float64)
    if X.ndim == 2:
        X = X[None, :, :]
    B, n, _ = X.shape
    h = X @ U  # (B, n, p)
    if cfg.use_ape:
        h = h + model["W_pos_c"][:n][None, :, :]

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    for lyr in model["layers"]:
        z1, _ = _ln_p_fwd(h, d, eps)
        att = np.broadcast_to(lyr["c_A"][None, None, :], (B, n, p)).copy()
        for hd in lyr["heads"]:
            q = np.einsum("bnp,rp->bnr", z1, hd["Q_eff"]) + hd["bQ_eff"][None, None, :]
            k = np.einsum("bnp,rp->bnr", z1, hd["K_eff"])
            v = np.einsum("bnp,rp->bnr", z1, hd["V_eff"])
            sc = np.einsum("bqr,bkr->bqk", q, k) * inv_sr
            sc = np.where(mask[None, :, :], -np.inf, sc)
            mx = np.max(sc, axis=-1, keepdims=True)
            ex = np.exp(sc - mx)
            pr = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx = np.einsum("bqk,bkr->bqr", pr, v)
            att = att + np.einsum("bqr,pr->bqp", ctx, hd["O_eff"])
        h = h + att

        z2, _ = _ln_p_fwd(h, d, eps)
        pre = np.einsum("bnp,mp->bnm", z2, lyr["W1_eff"]) + lyr["b1_eff"][None, None, :]
        act, _, _, _ = gelu_derivs(pre, act_name)
        ffn = np.einsum("bnm,pm->bnp", act, lyr["W2_eff"]) + lyr["c_F"][None, None, :]
        h = h + ffn

    uf, _ = _ln_p_fwd(h, d, eps)
    if return_uc:
        return uf
    if cfg.interface == "fln":
        return (uf @ U.T) * model["gamma_f"][None, None, :] + model["beta_f"][None, None, :]
    return uf @ model["W_head"].T + model["b_head"][None, None, :]


def canonical_loss_and_grads(
    model: Dict[str, object],
    X_in: np.ndarray,
    Y_target: np.ndarray,
    *,
    target_is_uc: bool = False,
    weight_per_seq: Optional[np.ndarray] = None,
    need_input_grad: bool = False,
) -> Tuple[float, Dict[str, object], Optional[np.ndarray]]:
    """Exact forward + reverse-mode analytic backprop returning (loss, param_grads, dX_or_None)."""
    cfg: GPT2Config = model["cfg"]
    U: np.ndarray = model["U"]
    d, p, r = int(cfg.d), int(cfg.p), int(cfg.r)
    eps = float(cfg.eps)
    inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0
    act_name = str(cfg.activation)

    X = np.asarray(X_in, dtype=np.float64)
    B, n, _ = X.shape
    h = X @ U
    if cfg.use_ape:
        h = h + model["W_pos_c"][:n][None, :, :]

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    caches = []
    for lyr in model["layers"]:
        z1, inv_s1 = _ln_p_fwd(h, d, eps)
        att = np.broadcast_to(lyr["c_A"][None, None, :], (B, n, p)).copy()
        h_caches = []
        for hd in lyr["heads"]:
            q = np.einsum("bnp,rp->bnr", z1, hd["Q_eff"]) + hd["bQ_eff"][None, None, :]
            k = np.einsum("bnp,rp->bnr", z1, hd["K_eff"])
            v = np.einsum("bnp,rp->bnr", z1, hd["V_eff"])
            sc = np.einsum("bqr,bkr->bqk", q, k) * inv_sr
            sc = np.where(mask[None, :, :], -np.inf, sc)
            mx = np.max(sc, axis=-1, keepdims=True)
            ex = np.exp(sc - mx)
            pr = ex / np.sum(ex, axis=-1, keepdims=True)
            ctx = np.einsum("bqk,bkr->bqr", pr, v)
            att = att + np.einsum("bqr,pr->bqp", ctx, hd["O_eff"])
            h_caches.append((q, k, v, pr, ctx))
        h_mid = h + att

        z2, inv_s2 = _ln_p_fwd(h_mid, d, eps)
        pre = np.einsum("bnp,mp->bnm", z2, lyr["W1_eff"]) + lyr["b1_eff"][None, None, :]
        act, dact, _, _ = gelu_derivs(pre, act_name)
        ffn = np.einsum("bnm,pm->bnp", act, lyr["W2_eff"]) + lyr["c_F"][None, None, :]
        h = h_mid + ffn
        caches.append((z1, inv_s1, h_caches, z2, inv_s2, act, dact))

    uf, inv_sf = _ln_p_fwd(h, d, eps)
    if target_is_uc:
        pred = uf
    elif cfg.interface == "fln":
        uf_d = uf @ U.T
        pred = uf_d * model["gamma_f"][None, None, :] + model["beta_f"][None, None, :]
    else:
        pred = uf @ model["W_head"].T + model["b_head"][None, None, :]

    diff = pred - Y_target
    if weight_per_seq is not None:
        w = weight_per_seq[:, None, None]
        loss = 0.5 * float(np.sum(w * diff * diff))
        g_pred = w * diff
    else:
        loss = 0.5 * float(np.sum(diff * diff))
        g_pred = diff

    grads: Dict[str, object] = {}
    if target_is_uc:
        g_uf = g_pred
    elif cfg.interface == "fln":
        grads["gamma_f"] = np.sum(g_pred * uf_d, axis=(0, 1))
        grads["beta_f"] = np.sum(g_pred, axis=(0, 1))
        g_uf = (g_pred * model["gamma_f"][None, None, :]) @ U
    else:
        grads["W_head"] = np.einsum("bnv,bnp->vp", g_pred, uf)
        grads["b_head"] = np.sum(g_pred, axis=(0, 1))
        g_uf = g_pred @ model["W_head"]

    g_h = _ln_p_bwd(g_uf, uf, inv_sf, d)
    layer_grads = [None] * int(cfg.L)
    for li in range(int(cfg.L) - 1, -1, -1):
        lyr = model["layers"][li]
        z1, inv_s1, h_caches, z2, inv_s2, act, dact = caches[li]

        # FFN backward
        g_cF = np.sum(g_h, axis=(0, 1))
        g_W2 = np.einsum("bnp,bnm->pm", g_h, act)
        g_act = np.einsum("bnp,pm->bnm", g_h, lyr["W2_eff"])
        g_pre = g_act * dact
        g_b1 = np.sum(g_pre, axis=(0, 1))
        g_W1 = np.einsum("bnm,bnp->mp", g_pre, z2)
        g_z2 = np.einsum("bnm,mp->bnp", g_pre, lyr["W1_eff"])
        g_h_mid = g_h + _ln_p_bwd(g_z2, z2, inv_s2, d)

        # Attention backward
        g_cA = np.sum(g_h_mid, axis=(0, 1))
        g_z1 = np.zeros_like(z1)
        head_grads = []
        for hi, hd in enumerate(lyr["heads"]):
            q, k, v, pr, ctx = h_caches[hi]
            g_O = np.einsum("bqp,bqr->pr", g_h_mid, ctx)
            g_ctx = np.einsum("bqp,pr->bqr", g_h_mid, hd["O_eff"])
            g_pr = np.einsum("bqr,bkr->bqk", g_ctx, v)
            g_v = np.einsum("bqk,bqr->bkr", pr, g_ctx)
            dot_p = np.sum(g_pr * pr, axis=-1, keepdims=True)
            g_sc = pr * (g_pr - dot_p) * inv_sr
            g_q = np.einsum("bqk,bkr->bqr", g_sc, k)
            g_k = np.einsum("bqk,bqr->bkr", g_sc, q)

            g_Q = np.einsum("bnr,bnp->rp", g_q, z1)
            g_bQ = np.sum(g_q, axis=(0, 1))
            g_K = np.einsum("bnr,bnp->rp", g_k, z1)
            g_V = np.einsum("bnr,bnp->rp", g_v, z1)
            g_z1 = (
                g_z1
                + np.einsum("bnr,rp->bnp", g_q, hd["Q_eff"])
                + np.einsum("bnr,rp->bnp", g_k, hd["K_eff"])
                + np.einsum("bnr,rp->bnp", g_v, hd["V_eff"])
            )
            head_grads.append({
                "Q_eff": g_Q,
                "K_eff": g_K,
                "bQ_eff": g_bQ,
                "O_eff": g_O,
                "V_eff": g_V,
            })

        g_h = g_h_mid + _ln_p_bwd(g_z1, z1, inv_s1, d)
        layer_grads[li] = {
            "heads": head_grads,
            "c_A": g_cA,
            "W1_eff": g_W1,
            "b1_eff": g_b1,
            "W2_eff": g_W2,
            "c_F": g_cF,
        }

    grads["layers"] = layer_grads
    if cfg.use_ape:
        g_pos = np.zeros_like(model["W_pos_c"])
        g_pos[:n] = np.sum(g_h, axis=0)
        grads["W_pos_c"] = g_pos
    dX = (g_h @ U.T) if need_input_grad else None
    return loss, grads, dX


# ======================================================================================
# Stage 4: Serial 2L-Sublayer Ordering via High-Ratio T_x^perp
# ======================================================================================
def stage4_order_serial_layers_fp64(
    tlo: TangentLimitFP64Oracle,
    heads: List[Dict[str, np.ndarray]],
    units: List[Dict[str, object]],
    *,
    seed: int = 501,
) -> Tuple[List[int], List[int], np.ndarray, Dict[str, object]]:
    """Assign all H heads and M FFN units to serial layers 0..L-1 via high-ratio T_x^perp."""
    cfg = tlo.oracle.config
    d, p, L = int(cfg.d), int(cfg.p), int(cfg.L)
    H_per, m_per = int(cfg.H_per), int(cfg.m_per)
    H_tot, M_tot = len(heads), len(units)
    act_name = str(cfg.activation)

    if L == 1:
        return [0] * H_tot, [0] * M_tot, np.zeros(p, dtype=np.float64), {
            "queries": 0,
            "trivial_single_layer": True,
        }

    rng = np.random.default_rng(seed)
    n_u = H_tot * (H_tot - 1)
    n_v = H_tot * M_tot
    n_c = H_tot * p
    n_unk = n_u + n_v + n_c
    # Each pair gives p - 1 independent scalar equations
    N_pairs = max(int(math.ceil(2.3 * n_unk / max(p - 1, 1))) + 24, 96)

    # Multi-radius pairs so heads are unsaturated even on Phase-1 M2/M3 scales!
    ys = rng.normal(size=(N_pairs, p))
    ys *= math.sqrt(d) / np.linalg.norm(ys, axis=1, keepdims=True)
    xs = np.empty((N_pairs, p), dtype=np.float64)
    n1 = N_pairs // 3
    n2 = (2 * N_pairs) // 3
    for i in range(N_pairs):
        yu = ys[i] / math.sqrt(d)
        v = rng.normal(size=p)
        v -= float(np.dot(v, yu)) * yu
        v /= max(float(np.linalg.norm(v)), 1e-12)
        if i < n1:
            th = float(rng.uniform(0.12, 0.40))
        elif i < n2:
            th = float(rng.uniform(0.40, 1.00))
        else:
            th = float(rng.uniform(1.00, math.pi - 0.12))
        xs[i] = math.sqrt(d) * (math.cos(th) * yu + math.sin(th) * v)

    q_before = tlo.oracle.calls
    Tx_obs = tlo.tx_perp_batch(xs, ys)  # (N_pairs, p)
    q_used = tlo.oracle.calls - q_before

    # Build linear design matrix for (U_{h,h'}, V_{h,j}, C_h)
    W_mat = np.array([u["w"] for u in units], dtype=np.float64)  # (M, p)
    b_vec = np.array([u["b"] for u in units], dtype=np.float64)  # (M,)
    A_mat = np.array([u["a"] for u in units], dtype=np.float64)  # (M, p)
    F_x, _, _, _ = gelu_derivs(xs @ W_mat.T + b_vec[None, :], act_name)  # (N, M)

    u_pairs = [(h, hp) for h in range(H_tot) for hp in range(H_tot) if hp != h]
    Des = np.zeros((N_pairs * p, n_unk), dtype=np.float64)
    I_p = np.eye(p, dtype=np.float64)

    for i in range(N_pairs):
        x, y = xs[i], ys[i]
        Jx = I_p - np.outer(x, x) / float(d)
        Jy = I_p - np.outer(y, y) / float(d)
        dx = x - y
        # Precompute B_h(x, y) = Jy [pi_h M_h + pi_h(1-pi_h) (M_h dx) g_h^T] Jx
        B_list = []
        Mx_list = [hd["M"] @ x for hd in heads]
        for hd in heads:
            g_h = hd["A"].T @ y + hd["k"]
            ds = float(g_h @ dx)
            pi_h = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, ds))))
            M_dx = hd["M"] @ dx
            Bh = Jy @ (pi_h * hd["M"] + (pi_h * (1.0 - pi_h)) * np.outer(M_dx, g_h)) @ Jx
            B_list.append(Bh)

        row_slice = slice(i * p, (i + 1) * p)
        # U columns
        for col_u, (h, hp) in enumerate(u_pairs):
            Des[row_slice, col_u] = B_list[h] @ Mx_list[hp]
        # V columns: B_h @ (F_x[i, j] * a_j)
        col_v0 = n_u
        for h in range(H_tot):
            BA_h = B_list[h] @ A_mat.T  # (p, M)
            Des[row_slice, col_v0 + h * M_tot : col_v0 + (h + 1) * M_tot] = BA_h * F_x[i][None, :]
        # C columns: B_h @ I_p
        col_c0 = n_u + n_v
        for h in range(H_tot):
            Des[row_slice, col_c0 + h * p : col_c0 + (h + 1) * p] = B_list[h]

    theta = np.linalg.lstsq(Des, Tx_obs.ravel(), rcond=None)[0]
    fit_rel = float(np.linalg.norm(Des @ theta - Tx_obs.ravel()) / max(float(np.linalg.norm(Tx_obs)), 1e-30))

    U_mat = np.zeros((H_tot, H_tot), dtype=np.float64)
    for col_u, (h, hp) in enumerate(u_pairs):
        U_mat[h, hp] = theta[col_u]
    V_mat = theta[n_u : n_u + n_v].reshape(H_tot, M_tot)
    C_mat = theta[n_u + n_v :].reshape(H_tot, p)

    V_bin = (V_mat > 0.5).astype(np.int64)
    U_bin = (U_mat > 0.5).astype(np.int64)
    np.fill_diagonal(U_bin, 0)
    v_max_dist = float(np.max(np.abs(V_mat - V_bin)))
    u_max_dist = float(np.max(np.abs(U_mat - U_bin)))

    # Assign head layers from row sums of V_bin (and verify exact counts + U_bin consistency!)
    head_scores = np.sum(V_mat, axis=1)
    head_order = np.argsort(head_scores)
    head_layers = [-1] * H_tot
    for l_idx in range(L):
        for h in head_order[l_idx * H_per : (l_idx + 1) * H_per]:
            head_layers[int(h)] = l_idx

    # Assign neuron layers from column sums of V_bin (Layer 0 has highest score (L-1)*H_per, Layer L-1 has 0!)
    unit_scores = np.sum(V_mat, axis=0)
    unit_order = np.argsort(-unit_scores)
    unit_layers = [-1] * M_tot
    for l_idx in range(L):
        for j in unit_order[l_idx * m_per : (l_idx + 1) * m_per]:
            unit_layers[int(j)] = l_idx

    # Verify exact binary matrix consistency V_bin[h, j] == 1[unit_layers[j] < head_layers[h]]
    V_expected = np.array([[1 if unit_layers[j] < head_layers[h] else 0 for j in range(M_tot)] for h in range(H_tot)])
    U_expected = np.array([[1 if head_layers[hp] < head_layers[h] else 0 for hp in range(H_tot)] for h in range(H_tot)])
    v_mismatches = int(np.sum(V_bin != V_expected))
    u_mismatches = int(np.sum(U_bin != U_expected))
    if v_mismatches > 0 or u_mismatches > 0:
        raise RuntimeError(
            f"Stage 4 ordering consistency failed: V_mismatches={v_mismatches}/{H_tot*M_tot}, "
            f"U_mismatches={u_mismatches}/{H_tot*H_tot}, v_dist={v_max_dist:.3e}, u_dist={u_max_dist:.3e}"
        )

    # Layer-0 heads directly estimate centered APE p_0 via C_h; layers l >= 1 give p_0 + sum_{l'<l} (c_A + c_F)!
    C_layer = np.zeros((L, p), dtype=np.float64)
    for l_idx in range(L):
        lh = [h for h in range(H_tot) if head_layers[h] == l_idx]
        C_layer[l_idx] = np.mean(C_mat[lh], axis=0)
    p0_init = C_layer[0].copy() if cfg.use_ape else np.zeros(p, dtype=np.float64)

    diag = {
        "queries": q_used,
        "N_pairs": N_pairs,
        "design_shape": list(Des.shape),
        "tx_fit_rel_residual": fit_rel,
        "V_max_dist_to_binary": v_max_dist,
        "U_max_dist_to_binary": u_max_dist,
        "V_mismatches": v_mismatches,
        "U_mismatches": u_mismatches,
        "C_layer_est": C_layer,
    }
    return head_layers, unit_layers, p0_init, diag


# ======================================================================================
# Stage 5A (Bias + p_0 Finite-Scale Polish) & Stage 5B (Multi-Length O(1) Joint L-BFGS)
# ======================================================================================
def assemble_canonical_model(
    cfg: GPT2Config,
    U: np.ndarray,
    s0: Dict[str, object],
    delta_p: np.ndarray,
    p0_init: np.ndarray,
    heads: List[Dict[str, np.ndarray]],
    units: List[Dict[str, object]],
    head_layers: List[int],
    unit_layers: List[int],
    *,
    c_layer_est: Optional[np.ndarray] = None,
    c_total_est: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    p, L = int(cfg.p), int(cfg.L)
    W_pos_c = (delta_p + p0_init[None, :]).copy() if cfg.use_ape else np.zeros((int(cfg.max_seq_len), p), dtype=np.float64)
    # Warm-start per-layer bias sums s_l = c_{A,l} + c_{F,l} from Stage 4 C_layer_est + Stage 3 c_total_est!
    # Note: c_total_est = p_0 + sum_{l=0}^{L-1} (c_{A,l} + c_{F,l}) and c_layer_est[L-1] = p_0 + sum_{l=0}^{L-2} (c_{A,l} + c_{F,l}),
    # so c_total_est - c_layer_est[L-1] = c_{A,L-1} + c_{F,L-1} with exact p_0 cancellation!
    s_layer = np.zeros((L, p), dtype=np.float64)
    if c_layer_est is not None and c_layer_est.shape == (L, p):
        for li in range(L - 1):
            s_layer[li] = c_layer_est[li + 1] - c_layer_est[li]
        if c_total_est is not None:
            s_layer[L - 1] = c_total_est - c_layer_est[L - 1]
    elif L == 1 and c_total_est is not None:
        s_layer[0] = (c_total_est - p0_init).copy()

    layers = []
    for li in range(L):
        l_heads = [{k: v.copy() for k, v in heads[h].items()} for h in range(len(heads)) if head_layers[h] == li]
        l_units = [units[j] for j in range(len(units)) if unit_layers[j] == li]
        W1_eff = np.array([u["w"] for u in l_units], dtype=np.float64)  # (m_per, p)
        b1_eff = np.array([u["b"] for u in l_units], dtype=np.float64)  # (m_per,)
        W2_eff = np.column_stack([u["a"] for u in l_units])             # (p, m_per)
        layers.append({
            "heads": l_heads,
            "c_A": 0.5 * s_layer[li].copy(),
            "W1_eff": W1_eff,
            "b1_eff": b1_eff,
            "W2_eff": W2_eff,
            "c_F": 0.5 * s_layer[li].copy(),
        })
    model = {
        "cfg": cfg,
        "U": U.copy(),
        "W_pos_c": W_pos_c,
        "layers": layers,
    }
    if cfg.interface == "fln":
        model["gamma_f"] = s0["gamma"].copy()
        model["beta_f"] = s0["beta"].copy()
    else:
        model["W_head"] = s0["W_head"].copy()
        model["b_head"] = s0["b_head"].copy()
    return model


def _copy_model(model: Dict[str, object]) -> Dict[str, object]:
    out = {
        "cfg": model["cfg"],
        "U": model["U"].copy(),
        "W_pos_c": model["W_pos_c"].copy(),
        "layers": [
            {
                "heads": [{k: v.copy() for k, v in hd.items()} for hd in lyr["heads"]],
                "c_A": lyr["c_A"].copy(),
                "W1_eff": lyr["W1_eff"].copy(),
                "b1_eff": lyr["b1_eff"].copy(),
                "W2_eff": lyr["W2_eff"].copy(),
                "c_F": lyr["c_F"].copy(),
            }
            for lyr in model["layers"]
        ],
    }
    if model["cfg"].interface == "fln":
        out["gamma_f"] = model["gamma_f"].copy()
        out["beta_f"] = model["beta_f"].copy()
    else:
        out["W_head"] = model["W_head"].copy()
        out["b_head"] = model["b_head"].copy()
        if "E" in model:
            out["E"] = model["E"].copy()
        if "gamma_f" in model:
            out["gamma_f"] = model["gamma_f"].copy()
            out["beta_f"] = model["beta_f"].copy()
    return out


def stage5a_recover_biases_and_p0_fp64(
    tlo: TangentLimitFP64Oracle,
    model_init: Dict[str, object],
    *,
    seed: int = 601,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 5A: Finite-scale n=1 + n=2 Trust-Region Gauss-Newton polish of (p_0, c_{A,l}, c_{F,l})."""
    cfg = tlo.oracle.config
    d, p, L = int(cfg.d), int(cfg.p), int(cfg.L)
    rng = np.random.default_rng(seed)
    q_before = tlo.oracle.calls

    # Collect 60 n=1 + 25 n=2 finite-scale O(1) queries across scales {0.02, 0.08, 0.3, 1.0, 2.5}
    # Small scale 0.02 provides high leverage on ker(W1) components of (c_A - c_F) through LN2 denominator!
    scales = (0.02, 0.08, 0.3, 1.0, 2.5)
    X1 = np.concatenate([rng.normal(scale=sc, size=(12, 1, d)) for sc in scales], axis=0)
    Y1_uc = tlo.uc(X1)
    X2 = np.concatenate([rng.normal(scale=sc, size=(5, 2, d)) for sc in scales], axis=0)
    Y2_uc = tlo.uc(X2)
    q_used = tlo.oracle.calls - q_before

    model = _copy_model(model_init)
    delta_p_fixed = (model["W_pos_c"] - model["W_pos_c"][0:1]).copy() if cfg.use_ape else None

    def pack_b(m_obj):
        parts = []
        if cfg.use_ape:
            parts.append(m_obj["W_pos_c"][0].copy())
        for lyr in m_obj["layers"]:
            parts.append(lyr["c_A"].copy())
            parts.append(lyr["c_F"].copy())
        return np.concatenate(parts)

    def set_b(m_obj, th):
        pos = 0
        if cfg.use_ape:
            p0 = th[pos : pos + p]; pos += p
            m_obj["W_pos_c"] = delta_p_fixed + p0[None, :]
        for lyr in m_obj["layers"]:
            lyr["c_A"] = th[pos : pos + p].copy(); pos += p
            lyr["c_F"] = th[pos : pos + p].copy(); pos += p

    def res_fn(th):
        set_b(model, th)
        r1 = (canonical_forward_batch(model, X1, return_uc=True) - Y1_uc).ravel()
        r2 = (canonical_forward_batch(model, X2, return_uc=True) - Y2_uc).ravel()
        return np.concatenate([r1, r2])

    th0 = pack_b(model)
    norm_y = math.sqrt(float(np.sum(Y1_uc ** 2) + np.sum(Y2_uc ** 2)))
    init_rel = float(np.linalg.norm(res_fn(th0)) / max(norm_y, 1e-30))
    sol = least_squares(
        res_fn, th0, method="trf", x_scale="jac",
        ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=35,
    )
    set_b(model, sol.x)
    fin_rel = float(np.linalg.norm(sol.fun) / max(norm_y, 1e-30))
    return model, {
        "queries": q_used,
        "n_bias_vars": len(th0),
        "init_rel": init_rel,
        "final_rel": fin_rel,
        "nfev": int(sol.nfev),
    }


def _pack_all_canonical(model: Dict[str, object], *, include_head: bool) -> np.ndarray:
    cfg: GPT2Config = model["cfg"]
    parts = []
    if cfg.use_ape:
        parts.append(model["W_pos_c"].ravel())
    for lyr in model["layers"]:
        for hd in lyr["heads"]:
            parts.extend([hd["Q_eff"].ravel(), hd["K_eff"].ravel(), hd["bQ_eff"].ravel(),
                          hd["O_eff"].ravel(), hd["V_eff"].ravel()])
        parts.extend([lyr["c_A"].ravel(), lyr["W1_eff"].ravel(), lyr["b1_eff"].ravel(),
                      lyr["W2_eff"].ravel(), lyr["c_F"].ravel()])
    if include_head:
        if cfg.interface == "fln":
            parts.extend([model["gamma_f"].ravel(), model["beta_f"].ravel()])
        else:
            parts.extend([model["W_head"].ravel(), model["b_head"].ravel()])
    return np.concatenate(parts)


def _unpack_all_canonical(model: Dict[str, object], th: np.ndarray, *, include_head: bool) -> None:
    cfg: GPT2Config = model["cfg"]
    d, p, r, L, H_per, m_per = int(cfg.d), int(cfg.p), int(cfg.r), int(cfg.L), int(cfg.H_per), int(cfg.m_per)
    inv_sr = 1.0 / math.sqrt(r) if cfg.use_inv_sqrt_r else 1.0
    pos = 0
    if cfg.use_ape:
        sz = int(cfg.max_seq_len) * p
        model["W_pos_c"] = th[pos : pos + sz].reshape(int(cfg.max_seq_len), p).copy()
        pos += sz
    for li in range(L):
        lyr = model["layers"][li]
        for hi in range(H_per):
            hd = lyr["heads"][hi]
            hd["Q_eff"] = th[pos : pos + r * p].reshape(r, p).copy(); pos += r * p
            hd["K_eff"] = th[pos : pos + r * p].reshape(r, p).copy(); pos += r * p
            hd["bQ_eff"] = th[pos : pos + r].copy(); pos += r
            hd["O_eff"] = th[pos : pos + p * r].reshape(p, r).copy(); pos += p * r
            hd["V_eff"] = th[pos : pos + r * p].reshape(r, p).copy(); pos += r * p
            hd["M"] = hd["O_eff"] @ hd["V_eff"]
            hd["A"] = inv_sr * (hd["Q_eff"].T @ hd["K_eff"])
            hd["k"] = inv_sr * (hd["K_eff"].T @ hd["bQ_eff"])
        lyr["c_A"] = th[pos : pos + p].copy(); pos += p
        lyr["W1_eff"] = th[pos : pos + m_per * p].reshape(m_per, p).copy(); pos += m_per * p
        lyr["b1_eff"] = th[pos : pos + m_per].copy(); pos += m_per
        lyr["W2_eff"] = th[pos : pos + p * m_per].reshape(p, m_per).copy(); pos += p * m_per
        lyr["c_F"] = th[pos : pos + p].copy(); pos += p
    if include_head:
        if cfg.interface == "fln":
            model["gamma_f"] = th[pos : pos + d].copy(); pos += d
            model["beta_f"] = th[pos : pos + d].copy(); pos += d
        else:
            V = int(cfg.vocab_size)
            model["W_head"] = th[pos : pos + V * p].reshape(V, p).copy(); pos += V * p
            model["b_head"] = th[pos : pos + V].copy(); pos += V


def _pack_grads_canonical(grads: Dict[str, object], cfg: GPT2Config, *, include_head: bool) -> np.ndarray:
    parts = []
    if cfg.use_ape:
        parts.append(grads["W_pos_c"].ravel())
    for lyr_g in grads["layers"]:
        for hg in lyr_g["heads"]:
            parts.extend([hg["Q_eff"].ravel(), hg["K_eff"].ravel(), hg["bQ_eff"].ravel(),
                          hg["O_eff"].ravel(), hg["V_eff"].ravel()])
        parts.extend([lyr_g["c_A"].ravel(), lyr_g["W1_eff"].ravel(), lyr_g["b1_eff"].ravel(),
                      lyr_g["W2_eff"].ravel(), lyr_g["c_F"].ravel()])
    if include_head:
        if cfg.interface == "fln":
            parts.extend([grads["gamma_f"].ravel(), grads["beta_f"].ravel()])
        else:
            parts.extend([grads["W_head"].ravel(), grads["b_head"].ravel()])
    return np.concatenate(parts)


def _trf_bias_snap_zero_query(
    model: Dict[str, object],
    short_batches: List[Tuple[np.ndarray, np.ndarray]],
    *,
    target_is_uc: bool,
    max_nfev: int = 20,
) -> Tuple[float, int]:
    """Zero-extra-query Trust-Region Gauss-Newton snap of (c_{A,l}, c_{F,l}) on already-queried short batches.

    Resolves the O(10^4-10^6)-conditioned ker(W1) curvature valley between c_{A,l} and c_{F,l}
    that slows first-order L-BFGS-B, using zero additional oracle calls.
    """
    cfg: GPT2Config = model["cfg"]
    p, L = int(cfg.p), int(cfg.L)

    def pack_cf() -> np.ndarray:
        parts = []
        for lyr in model["layers"]:
            parts.append(lyr["c_A"].copy())
            parts.append(lyr["c_F"].copy())
        return np.concatenate(parts)

    def set_cf(th: np.ndarray) -> None:
        pos = 0
        for lyr in model["layers"]:
            lyr["c_A"] = th[pos : pos + p].copy(); pos += p
            lyr["c_F"] = th[pos : pos + p].copy(); pos += p

    def res_cf(th: np.ndarray) -> np.ndarray:
        set_cf(th)
        chunks = []
        for Xs, Ys in short_batches:
            pred = canonical_forward_batch(model, Xs, return_uc=target_is_uc)
            chunks.append((pred - Ys).ravel())
        return np.concatenate(chunks)

    th0 = pack_cf()
    norm_y = math.sqrt(sum(float(np.sum(Ys * Ys)) for _, Ys in short_batches))
    sol = least_squares(
        res_cf, th0, method="trf", x_scale="jac",
        ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=max_nfev,
    )
    set_cf(sol.x)
    return float(np.linalg.norm(sol.fun) / max(norm_y, 1e-30)), int(sol.nfev)


def stage5b_multitoken_refine_fp64(
    tlo: TangentLimitFP64Oracle,
    model_init: Dict[str, object],
    *,
    seed: int = 701,
    maxiter: int = 2800,
    with_bias_trf_snap: bool = True,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Stage 5B (U4): Zero-difference O(1) multi-length analytic-backprop L-BFGS-B joint refinement,
    interleaved with zero-extra-query Trust-Region Gauss-Newton bias snaps to eliminate ker(W1) stalls."""
    cfg = tlo.oracle.config
    d, N_max = int(cfg.d), int(cfg.max_seq_len)
    rng = np.random.default_rng(seed)
    q_before = tlo.oracle.calls

    # Build balanced multi-length, multi-scale O(1) dataset covering up to N_max
    lengths = sorted(set([1, 2, 4, min(8, N_max), N_max]))
    scales = (0.05, 0.25, 1.0, 3.0)
    batches = []
    for n_len in lengths:
        b_per_sc = 14 if n_len <= 4 else (10 if n_len <= 8 else 8)
        Xs = np.concatenate([rng.normal(scale=sc, size=(b_per_sc, n_len, d)) for sc in scales], axis=0)
        if cfg.interface == "fln":
            Ys = tlo.oracle.forward_batch(Xs)
        else:
            # For Interface B, optimize on exact u_c (p-dim) first since W_head, b_head are ~1e-14!
            Ys = tlo.uc(Xs)
        # Scale-balanced inverse-energy weights per sequence
        w_seq = 1.0 / np.maximum(np.sum(Ys * Ys, axis=(1, 2)), 1e-12)
        batches.append((Xs, Ys, w_seq))
    q_used = tlo.oracle.calls - q_before

    model = _copy_model(model_init)
    include_head = (cfg.interface == "fln")
    target_is_uc = (cfg.interface == "logits")

    def eval_lg(th: np.ndarray) -> Tuple[float, np.ndarray]:
        _unpack_all_canonical(model, th, include_head=include_head)
        tot_loss = 0.0
        tot_g = None
        for Xs, Ys, w_seq in batches:
            l_b, g_b, _ = canonical_loss_and_grads(model, Xs, Ys, target_is_uc=target_is_uc, weight_per_seq=w_seq)
            g_vec = _pack_grads_canonical(g_b, cfg, include_head=include_head)
            tot_loss += l_b
            tot_g = g_vec if tot_g is None else (tot_g + g_vec)
        return tot_loss, tot_g

    n_seqs = sum(b[0].shape[0] for b in batches)
    th0 = _pack_all_canonical(model, include_head=include_head)
    l0, _ = eval_lg(th0)

    # Pass 1: Joint L-BFGS-B polish (up to 65% of maxiter budget)
    it1 = int(round(0.65 * maxiter)) if with_bias_trf_snap else int(maxiter)
    it2 = max(0, int(maxiter) - it1)
    res1 = minimize(eval_lg, th0, method="L-BFGS-B", jac=True,
                    options={"maxiter": it1, "maxcor": 50, "ftol": 1e-32, "gtol": 1e-15})
    _unpack_all_canonical(model, res1.x, include_head=include_head)
    tot_nit = int(res1.nit)
    fin_fun = float(res1.fun)
    trf_nfev_tot = 0

    # Pass 2 & 3 (0 extra oracle queries!): TRF bias snap -> continuation L-BFGS-B -> final TRF snap
    short_batches = [(b[0], b[1]) for b in batches if b[0].shape[1] <= 2]
    if with_bias_trf_snap and short_batches and math.sqrt(2.0 * fin_fun / max(n_seqs, 1)) > 1e-11:
        _, nf1 = _trf_bias_snap_zero_query(model, short_batches, target_is_uc=target_is_uc, max_nfev=20)
        trf_nfev_tot += nf1
        if it2 > 0:
            th1 = _pack_all_canonical(model, include_head=include_head)
            res2 = minimize(eval_lg, th1, method="L-BFGS-B", jac=True,
                            options={"maxiter": it2, "maxcor": 50, "ftol": 1e-32, "gtol": 1e-15})
            _unpack_all_canonical(model, res2.x, include_head=include_head)
            tot_nit += int(res2.nit)
            fin_fun = float(res2.fun)
        if math.sqrt(2.0 * fin_fun / max(n_seqs, 1)) > 1e-11:
            _, nf2 = _trf_bias_snap_zero_query(model, short_batches, target_is_uc=target_is_uc, max_nfev=15)
            trf_nfev_tot += nf2
            fin_fun, _ = eval_lg(_pack_all_canonical(model, include_head=include_head))

    return model, {
        "queries": q_used,
        "n_params": len(th0),
        "lengths": lengths,
        "maxiter_budget": int(maxiter),
        "init_rms_rel": math.sqrt(2.0 * l0 / max(n_seqs, 1)),
        "final_rms_rel": math.sqrt(2.0 * fin_fun / max(n_seqs, 1)),
        "nit": tot_nit,
        "bias_trf_nfev": trf_nfev_tot,
    }


# ======================================================================================
# Stage 6 (Interface B): Theorem 2 Exact Tied-Vocabulary Decoupling E(s, r)
# ======================================================================================
def stage6_decouple_tied_vocab_fp64(
    tlo: TangentLimitFP64Oracle,
    model_backbone: Dict[str, object],
    *,
    seed: int = 801,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Recover (gamma_f, beta_f, E) including ALL unseen vocabulary tokens using O(d) discrete queries."""
    cfg = tlo.oracle.config
    if cfg.interface != "logits":
        return model_backbone, {"skipped_interface_fln": True}

    d, p, V = int(cfg.d), int(cfg.p), int(cfg.vocab_size)
    U = model_backbone["U"]
    W_h = model_backbone["W_head"]
    b_h = model_backbone["b_head"]
    W_pinv = tlo.s0["W_pinv"]

    # Query ONLY K_disc = min(V - 1, d + 4) tokens in 2-token pairs (leaving V - K_disc strictly unseen!)
    K_disc = min(V - 1, d + 4)
    tok_pairs = np.array([[i, (i + 1) % K_disc] for i in range(K_disc)], dtype=np.int64)
    dc_before = tlo.oracle.discrete_calls
    Y_disc_logits = tlo.oracle.forward_tokens(tok_pairs)  # (K_disc, 2, V)
    dc_used = tlo.oracle.discrete_calls - dc_before
    Y_disc_uc = np.einsum("pv,bnv->bnp", W_pinv, Y_disc_logits - b_h[None, None, :])
    y_norm = max(float(np.linalg.norm(Y_disc_uc)), 1e-30)

    def build_E_from_sr(s: np.ndarray, r: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        sum_r = float(np.sum(r))
        if abs(sum_r) < 1e-12:
            sum_r = 1e-12 if sum_r >= 0.0 else -1e-12
        a_vec = (float(d) / sum_r) * (b_h - W_h @ (U.T @ r))
        M_mat = W_h @ U.T + np.outer(a_vec, np.ones(d, dtype=np.float64)) / float(d)
        E_mat = M_mat * s[None, :]
        return E_mat, M_mat, a_vec, sum_r

    def lg_sr(th: np.ndarray) -> Tuple[float, np.ndarray]:
        s = th[:d]
        r = th[d:]
        E_mat, M_mat, a_vec, sum_r = build_E_from_sr(s, r)
        X_emb = E_mat[tok_pairs]
        loss, _, dX = canonical_loss_and_grads(
            model_backbone, X_emb, Y_disc_uc, target_is_uc=True, need_input_grad=True
        )
        G_E = np.zeros((V, d), dtype=np.float64)
        np.add.at(G_E, tok_pairs[:, 0], dX[:, 0, :])
        np.add.at(G_E, tok_pairs[:, 1], dX[:, 1, :])
        g_s = np.sum(G_E * M_mat, axis=0)
        g_a = (G_E @ s) / float(d)
        g_r = -(float(d) / sum_r) * (U @ (W_h.T @ g_a)) - (float(np.dot(g_a, a_vec)) / sum_r) * np.ones(d)
        return loss, np.concatenate([g_s, g_r])

    def res_sr(th: np.ndarray) -> np.ndarray:
        s = th[:d]
        r = th[d:]
        E_mat, _, _, _ = build_E_from_sr(s, r)
        X_emb = E_mat[tok_pairs]
        pred_uc = canonical_forward_batch(model_backbone, X_emb, return_uc=True)
        return (pred_uc - Y_disc_uc).ravel()

    rng = np.random.default_rng(seed)
    # Phase 6A: Fast analytic-gradient L-BFGS-B across both signs of lambda = mean(r)
    # (never diverges across the sum(r)=0 pole; locks signs of s and basin of r!)
    starts = []
    for c_lam in (0.005, -0.005, 0.03, -0.03, 0.10, -0.10):
        starts.append(np.concatenate([np.ones(d), np.full(d, c_lam)]))
    for c_lam in (0.015, -0.015, 0.06, -0.06):
        starts.append(np.concatenate([np.ones(d) + rng.normal(scale=0.05, size=d),
                                      np.full(d, c_lam) + rng.normal(scale=0.02, size=d)]))

    candidates: List[Tuple[float, np.ndarray]] = []
    for st in starts:
        res = minimize(lg_sr, st, method="L-BFGS-B", jac=True,
                       options={"maxiter": 450, "maxcor": 25, "ftol": 1e-30, "gtol": 1e-13})
        cur_rel = math.sqrt(2.0 * max(float(res.fun), 0.0)) / y_norm
        candidates.append((cur_rel, res.x.copy()))
        if cur_rel < 1e-10:
            break

    # Phase 6B: Bounded Trust-Region Gauss-Newton polish from top-2 L-BFGS-B basins!
    # Conquers ill-conditioning when |lambda| ~ 1e-3 without ever crossing sum(r)=0 pole!
    candidates.sort(key=lambda item: item[0])
    best_rel = candidates[0][0]
    best_th = candidates[0][1]
    for cur_rel, th_c in candidates[:2]:
        if best_rel < 1e-10:
            break
        lb = th_c - 3.0
        ub = th_c + 3.0
        sol = least_squares(
            res_sr, th_c, method="trf", bounds=(lb, ub), x_scale="jac",
            ftol=1e-14, xtol=1e-14, gtol=1e-14, max_nfev=45,
        )
        trf_rel = float(np.linalg.norm(sol.fun) / y_norm)
        if trf_rel < best_rel:
            best_rel = trf_rel
            best_th = sol.x.copy()

    s_opt = best_th[:d]
    r_opt = best_th[d:]
    E_hat, _, _, _ = build_E_from_sr(s_opt, r_opt)
    gamma_f_hat = 1.0 / s_opt
    beta_f_hat = r_opt / s_opt
    disc_fit_rel = best_rel

    model_out = _copy_model(model_backbone)
    model_out["E"] = E_hat
    model_out["gamma_f"] = gamma_f_hat
    model_out["beta_f"] = beta_f_hat
    diag = {
        "discrete_queries": dc_used,
        "queried_token_ids": list(range(K_disc)),
        "n_unseen_tokens": V - K_disc,
        "lambda_recovered": float(np.mean(r_opt)),
        "discrete_uc_fit_rel": disc_fit_rel,
    }
    return model_out, diag
