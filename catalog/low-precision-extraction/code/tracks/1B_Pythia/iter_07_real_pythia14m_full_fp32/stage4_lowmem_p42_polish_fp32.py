"""Stage 4 (Goal 4 / Gate A-2): Low-Memory Three-Pillar P-42 Full-Backbone Polish
(1,175,226 canonical params, exact Q_A/R_A 50,304-dim Logits projection, chunked <=512-token
exact VJP, cumulative S-basis + 60-block GN-S trace preconditioner, m_hist=50).

Phase-3 Milestone R2 (`iter_07_real_pythia14m_full_fp32`).
OOM Iron Rule 3 strictly enforced (<= 2 CPU cores, Peak RSS <= 2.2 GiB):
  - Never caches 50,304-dim Raw Logits: projects via exact reduced QR `A_hat = Q_A @ R_A`
    (cond(Q_A) = 1.0) so `||(z_L - z_tgt) A_hat^T||_2 == ||z_L R_A^T - (Y_logits - b_hat) Q_A||_2`.
  - Exact unbiased full-batch gradient accumulation over <=512-token chunks (< 60 MB temp).
  - Protected Two-Phase P-42 Schedule:
      Phase 4A-FFN (55 iters, m_hist=40): unlock only (W, b, A, c_l in S-basis), Attention frozen.
      Phase 4B-Joint (180 iters, m_hist=50): unlock all 1,175,226 params with 60-block GN-S.
  - Uses clean scale distribution sc in (0.25, 0.55, 1.0, 2.2) for n<=32 and (0.40, 1.0, 2.0)
    for n=128 (with 0.35x damped weight on sc<=0.30) to avoid small-variance gradient explosion
    while improving nat_scale & random jointly.

Strictly zero ground-truth leakage, pure-NumPy IEEE-754 FP64 offline arithmetic (zero SciPy).
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from stage2_real_ffn_full127_fp32 import gelu_and_prime_fp64
from target_real_pythia14m_fp32 import RealPythia14MFP32Oracle

D_FULL = 128
P_CENT = 127
L_LAYERS = 6
H_L = 4
R_HEAD = 32
HR = H_L * R_HEAD   # 128
B_ROT = 4
M_L = 512
EPS_LN = 1e-5
ANGLES = (1.0, 0.1, 0.01, 0.001)

LAYER_STRIDE = (
    HR * P_CENT + HR + HR * P_CENT + H_L * 2 * B_ROT + HR * P_CENT + HR * P_CENT
    + M_L * P_CENT + M_L + M_L * P_CENT + P_CENT
)
N_PARAMS = L_LAYERS * LAYER_STRIDE  # 1,175,226 exact identifiable canonical backbone params


# ---------------- Parameter Pack / Unpack & Cumulative S-Basis ---------------- #

def pack_canonical_layers(layers: List[Dict[str, np.ndarray]]) -> np.ndarray:
    out = np.empty(N_PARAMS, dtype=np.float64)
    o = 0
    for ly in layers:
        for arr in (
            ly["Q2"], ly["bq2"], ly["K2"],
            ly["bk2"].reshape(H_L, R_HEAD)[:, : 2 * B_ROT],
            ly["V2"], ly["O2"], ly["W2"], ly["b2"], ly["A2"], ly["c_p"],
        ):
            flat = np.asarray(arr, dtype=np.float64).ravel()
            out[o : o + len(flat)] = flat
            o += len(flat)
    assert o == N_PARAMS
    return out


def slice_canonical_views(theta: np.ndarray) -> List[Tuple[np.ndarray, ...]]:
    views = []
    o = 0
    for _ in range(L_LAYERS):
        Q2 = theta[o : o + HR * P_CENT].reshape(HR, P_CENT); o += HR * P_CENT
        bq2 = theta[o : o + HR]; o += HR
        K2 = theta[o : o + HR * P_CENT].reshape(HR, P_CENT); o += HR * P_CENT
        bk_rot = theta[o : o + H_L * 2 * B_ROT].reshape(H_L, 2 * B_ROT); o += H_L * 2 * B_ROT
        V2 = theta[o : o + HR * P_CENT].reshape(HR, P_CENT); o += HR * P_CENT
        O2 = theta[o : o + HR * P_CENT].reshape(HR, P_CENT); o += HR * P_CENT
        W2 = theta[o : o + M_L * P_CENT].reshape(M_L, P_CENT); o += M_L * P_CENT
        b2 = theta[o : o + M_L]; o += M_L
        A2 = theta[o : o + M_L * P_CENT].reshape(M_L, P_CENT); o += M_L * P_CENT
        c_p = theta[o : o + P_CENT]; o += P_CENT
        bk2 = np.zeros((H_L, R_HEAD), dtype=np.float64)
        bk2[:, : 2 * B_ROT] = bk_rot
        views.append((Q2, bq2, K2, bk2.ravel(), V2, O2, W2, b2, A2, c_p))
    assert o == N_PARAMS
    return views


def unpack_canonical_layers(theta: np.ndarray) -> List[Dict[str, np.ndarray]]:
    out = []
    for Q2, bq2, K2, bk2, V2, O2, W2, b2, A2, c_p in slice_canonical_views(theta):
        out.append({
            "Q2": Q2.copy(), "bq2": bq2.copy(), "K2": K2.copy(), "bk2": bk2.copy(),
            "V2": V2.copy(), "O2": O2.copy(), "W2": W2.copy(), "b2": b2.copy(),
            "A2": A2.copy(), "c_p": c_p.copy(),
        })
    return out


def block_slices_canonical() -> Tuple[List[Tuple[int, int, str, int]], List[Tuple[int, int]]]:
    slices = []
    o = 0
    for l_idx in range(L_LAYERS):
        for name, sz in (
            ("Q", HR * P_CENT), ("bq", HR), ("K", HR * P_CENT), ("bk", H_L * 2 * B_ROT),
            ("V", HR * P_CENT), ("O", HR * P_CENT), ("W", M_L * P_CENT), ("b", M_L),
            ("A", M_L * P_CENT), ("c", P_CENT),
        ):
            slices.append((o, o + sz, name, l_idx))
            o += sz
    assert o == N_PARAMS
    c_slices = [(s0, s1) for (s0, s1, nm, _) in slices if nm == "c"]
    return slices, c_slices


def c_to_S(th_c: np.ndarray, c_slices: List[Tuple[int, int]]) -> np.ndarray:
    th_S = th_c.copy()
    acc = np.zeros(P_CENT, dtype=np.float64)
    for s0, s1 in c_slices:
        acc = acc + th_c[s0:s1]
        th_S[s0:s1] = acc
    return th_S


def S_to_c(th_S: np.ndarray, c_slices: List[Tuple[int, int]]) -> np.ndarray:
    th_c = th_S.copy()
    prev = np.zeros(P_CENT, dtype=np.float64)
    for s0, s1 in c_slices:
        cur = th_S[s0:s1]
        th_c[s0:s1] = cur - prev
        prev = cur
    return th_c


def grad_c_to_S_inplace(grad: np.ndarray, c_slices: List[Tuple[int, int]]) -> None:
    for l_idx in range(len(c_slices) - 1):
        s0, s1 = c_slices[l_idx]
        n0, n1 = c_slices[l_idx + 1]
        grad[s0:s1] -= grad[n0:n1]


# ---------------- Chunked Exact-VJP Forward/Backward (`rotate_half` + `R_A` Loss) ---------------- #

def make_chunked_schedules(
    X_S0_bnd: np.ndarray,
    Y_tgt_r: np.ndarray,
    seq_w: np.ndarray,
    max_tokens_per_chunk: int = 512,
) -> List[dict]:
    B, n, _ = X_S0_bnd.shape
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
    cos_sin = []
    if n > 1:
        pos = np.arange(n, dtype=np.float64)
        for th in ANGLES:
            ang = pos * th
            cos_sin.append((np.cos(ang)[None, None, :], np.sin(ang)[None, None, :]))
    step = max(1, max_tokens_per_chunk // n)
    out = []
    for s in range(0, B, step):
        e = min(B, s + step)
        bc = e - s
        out.append({
            "X": np.ascontiguousarray(X_S0_bnd[s:e]),
            "Y": np.ascontiguousarray(Y_tgt_r[s:e]),
            "w": np.ascontiguousarray(seq_w[s:e]),
            "B": bc, "n": n, "Bn": bc * n,
            "mask": mask, "cos_sin": cos_sin,
        })
    return out


def forward_only_chunk(
    layer_views: List[Tuple[np.ndarray, ...]],
    R_A: np.ndarray,
    sched: dict,
) -> np.ndarray:
    B, n, Bn = sched["B"], sched["n"], sched["Bn"]
    mask, cos_sin = sched["mask"], sched["cos_sin"]
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    S = sched["X"].copy()
    for Q2, bq2, K2, bk2, V2, O2, W2, b2, A2, c_p in layer_views:
        var = np.sum(S * S, axis=2, keepdims=True) / float(D_FULL)
        Z2 = (S / np.sqrt(var + EPS_LN)).reshape(Bn, P_CENT)
        if n == 1:
            att2 = (Z2 @ V2.T) @ O2
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
            for nu, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, nu].copy(), q[:, :, :, nu + B_ROT].copy()
                q[:, :, :, nu] = co * qa - si * qb
                q[:, :, :, nu + B_ROT] = si * qa + co * qb
                ka, kb = k[:, :, :, nu].copy(), k[:, :, :, nu + B_ROT].copy()
                k[:, :, :, nu] = co * ka - si * kb
                k[:, :, :, nu + B_ROT] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            scores[:, :, mask] = -np.inf
            ex = np.exp(scores - np.max(scores, axis=3, keepdims=True))
            P = ex / np.sum(ex, axis=3, keepdims=True)
            att2 = (P @ v).transpose(0, 2, 1, 3).reshape(Bn, HR) @ O2
        act2, _ = gelu_and_prime_fp64(Z2 @ W2.T + b2[None, :])
        S += (att2 + act2 @ A2).reshape(B, n, P_CENT) + c_p[None, None, :]
    var_f = np.sum(S * S, axis=2, keepdims=True) / float(D_FULL)
    z_L = S / np.sqrt(var_f + EPS_LN)
    return z_L @ R_A.T


def forward_and_vjp_chunk(
    layer_views: List[Tuple[np.ndarray, ...]],
    R_A: np.ndarray,
    sched: dict,
    grad_out: np.ndarray,
) -> float:
    """Exact pure-BLAS forward & VJP accumulating into `grad_out` (chunked <= 512 tokens)."""
    B, n, Bn = sched["B"], sched["n"], sched["Bn"]
    mask, cos_sin = sched["mask"], sched["cos_sin"]
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    caches = []
    S = sched["X"].copy()

    for Q2, bq2, K2, bk2, V2, O2, W2, b2, A2, c_p in layer_views:
        var = np.sum(S * S, axis=2, keepdims=True) / float(D_FULL)
        inv_std = 1.0 / np.sqrt(var + EPS_LN)
        Z = S * inv_std
        Z2 = Z.reshape(Bn, P_CENT)
        if n == 1:
            v2_tok = Z2 @ V2.T
            att2 = v2_tok @ O2
            att_cache = (v2_tok,)
        else:
            q = (Z2 @ Q2.T + bq2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            k = (Z2 @ K2.T + bk2[None, :]).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3).copy()
            v = (Z2 @ V2.T).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
            for nu, (co, si) in enumerate(cos_sin):
                qa, qb = q[:, :, :, nu].copy(), q[:, :, :, nu + B_ROT].copy()
                q[:, :, :, nu] = co * qa - si * qb
                q[:, :, :, nu + B_ROT] = si * qa + co * qb
                ka, kb = k[:, :, :, nu].copy(), k[:, :, :, nu + B_ROT].copy()
                k[:, :, :, nu] = co * ka - si * kb
                k[:, :, :, nu + B_ROT] = si * ka + co * kb
            scores = (q @ k.swapaxes(-1, -2)) * inv_sr
            scores[:, :, mask] = -np.inf
            ex = np.exp(scores - np.max(scores, axis=3, keepdims=True))
            P = ex / np.sum(ex, axis=3, keepdims=True)
            ctx2 = (P @ v).transpose(0, 2, 1, 3).reshape(Bn, HR)
            att2 = ctx2 @ O2
            att_cache = (q, k, v, P, ctx2)
        act2, gp2 = gelu_and_prime_fp64(Z2 @ W2.T + b2[None, :])
        caches.append((inv_std, Z, Z2, act2, gp2, att_cache))
        S += (att2 + act2 @ A2).reshape(B, n, P_CENT) + c_p[None, None, :]

    var_f = np.sum(S * S, axis=2, keepdims=True) / float(D_FULL)
    inv_std_f = 1.0 / np.sqrt(var_f + EPS_LN)
    z_L = S * inv_std_f
    diff = (z_L @ R_A.T) - sched["Y"]
    wb = sched["w"]
    loss = 0.5 * float(np.sum(wb[:, None, None] * (diff * diff)))
    G_zL = (wb[:, None, None] * diff) @ R_A
    G = inv_std_f * (G_zL - (np.sum(G_zL * z_L, axis=2, keepdims=True) / float(D_FULL)) * z_L)

    for l_idx in range(L_LAYERS - 1, -1, -1):
        Q2, _, K2, _, V2, O2, W2, _, A2, _ = layer_views[l_idx]
        inv_std, Z, Z2, act2, gp2, att_cache = caches[l_idx]
        G2 = G.reshape(Bn, P_CENT)

        g_pre2 = (G2 @ A2.T) * gp2
        G_Z2 = g_pre2 @ W2
        g_A = act2.T @ G2
        g_b = np.sum(g_pre2, axis=0)
        g_W = g_pre2.T @ Z2
        g_c = np.sum(G2, axis=0)

        o = l_idx * LAYER_STRIDE
        if n == 1:
            (v2_tok,) = att_cache
            g_v2 = G2 @ O2.T
            G_Z2 += g_v2 @ V2
            g_V2 = g_v2.T @ Z2
            g_O2 = v2_tok.T @ G2
            o += HR * P_CENT + HR + HR * P_CENT + H_L * 2 * B_ROT
        else:
            q, k, v, P, ctx2 = att_cache
            g_ctx = (G2 @ O2.T).reshape(B, n, H_L, R_HEAD).transpose(0, 2, 1, 3)
            g_P = g_ctx @ v.swapaxes(-1, -2)
            g_v = P.swapaxes(-1, -2) @ g_ctx
            g_sc = P * (g_P - np.sum(P * g_P, axis=3, keepdims=True))
            g_q = (g_sc @ k) * inv_sr
            g_k = (g_sc.swapaxes(-1, -2) @ q) * inv_sr

            g_q0 = g_q.copy()
            g_k0 = g_k.copy()
            for nu, (co, si) in enumerate(cos_sin):
                gqa, gqb = g_q[:, :, :, nu], g_q[:, :, :, nu + B_ROT]
                g_q0[:, :, :, nu] = co * gqa + si * gqb
                g_q0[:, :, :, nu + B_ROT] = -si * gqa + co * gqb
                gka, gkb = g_k[:, :, :, nu], g_k[:, :, :, nu + B_ROT]
                g_k0[:, :, :, nu] = co * gka + si * gkb
                g_k0[:, :, :, nu + B_ROT] = -si * gka + co * gkb

            g_q0_2 = g_q0.transpose(0, 2, 1, 3).reshape(Bn, HR)
            g_k0_2 = g_k0.transpose(0, 2, 1, 3).reshape(Bn, HR)
            g_v_2 = g_v.transpose(0, 2, 1, 3).reshape(Bn, HR)

            G_Z2 += g_q0_2 @ Q2 + g_k0_2 @ K2 + g_v_2 @ V2
            grad_out[o : o + HR * P_CENT] += (g_q0_2.T @ Z2).ravel(); o += HR * P_CENT
            grad_out[o : o + HR] += np.sum(g_q0_2, axis=0); o += HR
            grad_out[o : o + HR * P_CENT] += (g_k0_2.T @ Z2).ravel(); o += HR * P_CENT
            grad_out[o : o + H_L * 2 * B_ROT] += np.sum(g_k0[:, :, :, : 2 * B_ROT], axis=(0, 2)).ravel(); o += H_L * 2 * B_ROT
            g_V2 = g_v_2.T @ Z2
            g_O2 = ctx2.T @ G2

        grad_out[o : o + HR * P_CENT] += g_V2.ravel(); o += HR * P_CENT
        grad_out[o : o + HR * P_CENT] += g_O2.ravel(); o += HR * P_CENT
        grad_out[o : o + M_L * P_CENT] += g_W.ravel(); o += M_L * P_CENT
        grad_out[o : o + M_L] += g_b; o += M_L
        grad_out[o : o + M_L * P_CENT] += g_A.ravel(); o += M_L * P_CENT
        grad_out[o : o + P_CENT] += g_c

        G_Z = G_Z2.reshape(B, n, P_CENT)
        G += inv_std * (G_Z - (np.sum(G_Z * Z, axis=2, keepdims=True) / float(D_FULL)) * Z)

    return loss


def verify_vjp_gradient(seed: int = 123) -> float:
    """Self-test checking exact analytical VJP vs central finite differences across all 10 block types."""
    rng = np.random.default_rng(seed)
    th = 0.08 * rng.standard_normal(N_PARAMS)
    R_A = rng.standard_normal((P_CENT, P_CENT)) * 0.2
    X_s = rng.standard_normal((2, 6, P_CENT))
    Y_s = rng.standard_normal((2, 6, P_CENT))
    wb = np.array([0.4, 0.6], dtype=np.float64) / float(np.sum(Y_s * Y_s))
    sched = make_chunked_schedules(X_s, Y_s, wb, max_tokens_per_chunk=64)[0]
    g_an = np.zeros(N_PARAMS, dtype=np.float64)
    forward_and_vjp_chunk(slice_canonical_views(th), R_A, sched, g_an)

    slices, _ = block_slices_canonical()
    eps_fd = 1e-6
    max_rel = 0.0
    g_tmp = np.zeros(N_PARAMS, dtype=np.float64)
    seen_types = set()
    for s0, s1, nm, _ in slices:
        if nm in seen_types:
            continue
        seen_types.add(nm)
        # Pick largest-gradient entry in block so finite difference isn't dominated by 0-gradient roundoff
        idx = int(s0 + np.argmax(np.abs(g_an[s0:s1])))
        tp = th.copy(); tp[idx] += eps_fd
        tm = th.copy(); tm[idx] -= eps_fd
        g_tmp.fill(0.0); lp = forward_and_vjp_chunk(slice_canonical_views(tp), R_A, sched, g_tmp)
        g_tmp.fill(0.0); lm = forward_and_vjp_chunk(slice_canonical_views(tm), R_A, sched, g_tmp)
        g_fd = (lp - lm) / (2.0 * eps_fd)
        rel = abs(g_fd - g_an[idx]) / max(abs(g_an[idx]), 1e-12)
        max_rel = max(max_rel, rel)
    return max_rel


def estimate_gn_block_scales_S(
    th_S_cur: np.ndarray,
    R_A: np.ndarray,
    probe_chunks: List[dict],
    slices: List[Tuple[int, int, str, int]],
    c_slices: List[Tuple[int, int]],
    *,
    n_probes: int = 12,
    seed: int = 999,
) -> np.ndarray:
    """Strictly positive Girard-Hutchinson 60-block GN-S trace preconditioner."""
    rng_p = np.random.default_rng(seed)
    th_c = S_to_c(th_S_cur, c_slices)
    lv = slice_canonical_views(th_c)
    preds = [forward_only_chunk(lv, R_A, sc) for sc in probe_chunks]
    acc_sq = np.zeros(len(slices), dtype=np.float64)
    g_tot = np.zeros_like(th_c)
    for _ in range(n_probes):
        g_tot.fill(0.0)
        for sc, Yp in zip(probe_chunks, preds):
            e = rng_p.standard_normal(Yp.shape)
            inv_sw = 1.0 / np.sqrt(np.maximum(sc["w"], 1e-30))[:, None, None]
            sc_fake = dict(sc)
            sc_fake["Y"] = Yp - inv_sw * e
            forward_and_vjp_chunk(lv, R_A, sc_fake, g_tot)
        grad_c_to_S_inplace(g_tot, c_slices)
        for idx, (s0, s1, _, _) in enumerate(slices):
            v = g_tot[s0:s1]
            acc_sq[idx] += float(v @ v) / float(s1 - s0)
    h_mean = acc_sq / float(n_probes)
    scales_blk = 1.0 / np.sqrt(np.maximum(h_mean, 1e-18))
    scales_blk /= max(float(np.median(scales_blk)), 1e-18)
    scales_blk = np.clip(scales_blk, 0.05, 80.0)
    scale_vec = np.ones(N_PARAMS, dtype=np.float64)
    for idx, (s0, s1, _, _) in enumerate(slices):
        scale_vec[s0:s1] = scales_blk[idx]
    return scale_vec


def run_lbfgs_lowmem(
    u0: np.ndarray,
    eval_fn,
    *,
    max_iters: int = 200,
    m_hist: int = 50,
    gtol: float = 1e-10,
    ftol_rel: float = 1e-9,
    time_budget_sec: float = 660.0,
    label: str = "4B",
    verbose: bool = True,
) -> Tuple[np.ndarray, float, float, int]:
    t0 = time.perf_counter()
    u = u0.copy()
    f, g = eval_fn(u)
    f0 = f
    S_h: List[np.ndarray] = []
    Y_h: List[np.ndarray] = []
    R_h: List[float] = []
    it = 0
    for it in range(1, max_iters + 1):
        if (time.perf_counter() - t0) > time_budget_sec:
            break
        gnorm = float(np.linalg.norm(g))
        if gnorm <= gtol:
            break
        q = g.copy()
        als = []
        for s_i, y_i, rho_i in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            al = rho_i * float(s_i @ q)
            als.append(al)
            q -= al * y_i
        if S_h:
            gam = float(S_h[-1] @ Y_h[-1]) / max(float(Y_h[-1] @ Y_h[-1]), 1e-30)
            r_dir = gam * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s_i, y_i, rho_i, al in zip(S_h, Y_h, R_h, reversed(als)):
            r_dir += s_i * (al - rho_i * float(y_i @ r_dir))
        d_dir = -r_dir
        gtd = float(g @ d_dir)
        if gtd >= 0.0:
            d_dir = -g
            gtd = float(g @ d_dir)
            S_h.clear(); Y_h.clear(); R_h.clear()

        step = 1.0
        f_new, g_new = f, g
        accepted = False
        for _ls in range(14):
            u_cand = u + step * d_dir
            f_cand, g_cand = eval_fn(u_cand)
            if math.isfinite(f_cand) and f_cand <= f + 1e-4 * step * gtd:
                u, f_new, g_new = u_cand, f_cand, g_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        s_vec = step * d_dir
        y_vec = g_new - g
        sy = float(s_vec @ y_vec)
        if sy > 1e-24:
            if len(S_h) >= m_hist:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(s_vec); Y_h.append(y_vec); R_h.append(1.0 / sy)
        rel_imp = abs(f - f_new) / max(abs(f), 1e-30)
        f, g = f_new, g_new
        if verbose and (it == 1 or it % 25 == 0 or it == max_iters):
            print(f"    [{label}] iter {it:3d}/{max_iters} | rel_rms={math.sqrt(max(2.0*f,0.0)):.4e} | {time.perf_counter()-t0:.1f}s")
        if it > 20 and rel_imp < ftol_rel:
            break
    return u, f0, f, it


def _build_stage4_dataset(
    oracle: RealPythia14MFP32Oracle,
    basis: np.ndarray,
    Q_A: np.ndarray,
    b_hat: np.ndarray,
    *,
    seed: int,
) -> Tuple[List[dict], List[dict], int]:
    """Query clean multi-length multi-scale training dataset projected via exact Q_A (zero 50,304-dim cache!)."""
    rng = np.random.default_rng(seed)
    # 34,376 tokens = 3.71x overdetermined; sc=0.25 mildly damped (0.35x) so nat_scale improves without hijacking sc=1.0!
    specs = [
        (1,  400, (0.25, 0.55, 1.0, 2.2)),
        (2,  500, (0.25, 0.55, 1.0, 2.2)),
        (5,  600, (0.25, 0.55, 1.0, 2.2)),
        (9,  600, (0.25, 0.55, 1.0, 2.2)),
        (16, 640, (0.25, 0.55, 1.0, 2.2)),
        (32, 320, (0.25, 0.55, 1.0, 2.2)),
        (128, 32, (0.40, 1.0, 2.0)),
    ]
    tot_tokens = sum(n * cnt for n, cnt, _ in specs)
    all_chunks: List[dict] = []
    probe_chunks: List[dict] = []
    w_sum = 0.0
    raw_items = []
    for n_len, cnt, scs in specs:
        sc_arr = np.array([scs[i % len(scs)] for i in range(cnt)], dtype=np.float64)
        Xb = np.stack([(rng.standard_normal((n_len, D_FULL)) * sc_arr[i]).astype(np.float32) for i in range(cnt)], axis=0)
        Yr = np.empty((cnt, n_len, P_CENT), dtype=np.float64)
        step = max(1, 256 // n_len)
        for s in range(0, cnt, step):
            Yr[s : min(cnt, s + step)] = (
                oracle.forward_batch(Xb[s : min(cnt, s + step)]).astype(np.float64) - b_hat[None, None, :]
            ) @ Q_A
        Xs = (Xb.astype(np.float64).reshape(cnt * n_len, D_FULL) @ basis).reshape(cnt, n_len, P_CENT)
        # Uniform per-token relative weight with 0.35x damping on sc <= 0.30 to prevent small-scale hijacking
        sc_wt = np.where(sc_arr <= 0.30, 0.35, 1.0)
        wb_raw = sc_wt * float(n_len) / np.maximum(np.sum(Yr * Yr, axis=(1, 2)), 1e-6)
        w_sum += float(np.sum(sc_wt * float(n_len)))
        raw_items.append((Xs, Yr, wb_raw, cnt))
    for Xs, Yr, wb_raw, cnt in raw_items:
        wb = wb_raw / w_sum
        all_chunks.extend(make_chunked_schedules(Xs, Yr, wb, max_tokens_per_chunk=512))
        kp = max(4, cnt // 12)
        probe_chunks.extend(make_chunked_schedules(Xs[:kp], Yr[:kp], wb[:kp] * (cnt / kp), max_tokens_per_chunk=512))
    return all_chunks, probe_chunks, tot_tokens


# ---------------- Full Stage 4 Pipeline + Suite D4 Random-Init Baseline ---------------- #

def run_stage4_lowmem_p42_polish(
    oracle: RealPythia14MFP32Oracle,
    basis: np.ndarray,
    A_hat: np.ndarray,
    b_hat: np.ndarray,
    layers_init: List[Dict[str, np.ndarray]],
    *,
    seed: int = 202655,
    iters_ffn: int = 55,
    iters_joint: int = 180,
    time_budget_joint: float = 660.0,
    also_run_random_init: bool = False,
    verbose: bool = True,
) -> Dict[str, object]:
    """Protected Two-Phase P-42 Low-Memory Stage 4 Full-Backbone Polish (1,175,226 params)."""
    t0 = time.perf_counter()
    calls_start = oracle.calls
    Q_A, R_A = np.linalg.qr(A_hat, mode="reduced")
    chunks, probe_chunks, tot_tokens = _build_stage4_dataset(oracle, basis, Q_A, b_hat, seed=seed)
    overdet = float(tot_tokens * P_CENT) / float(N_PARAMS)
    if verbose:
        print(f"  [Stage 4 Data] {tot_tokens:,} tokens ({overdet:.2f}x overdet) in {time.perf_counter()-t0:.1f}s")

    slices, c_slices = block_slices_canonical()
    ffn_c_slices = [(s0, s1) for (s0, s1, name, _) in slices if name in ("W", "b", "A", "c")]
    ffn_c_idx = np.concatenate([np.arange(s0, s1) for s0, s1 in ffn_c_slices])

    th0_S = c_to_S(pack_canonical_layers(layers_init), c_slices)
    g_buf = np.zeros(N_PARAMS, dtype=np.float64)

    # Phase 4A-FFN: Unlock ONLY (W, b, A, c_l in S-basis), Attention frozen
    sc_full = estimate_gn_block_scales_S(th0_S, R_A, probe_chunks, slices, c_slices, n_probes=10, seed=seed + 11)
    sc_fc = sc_full[ffn_c_idx].copy()
    th_base = th0_S.copy()

    def ef_ffn(u_fc: np.ndarray):
        th = th_base.copy()
        th[ffn_c_idx] = sc_fc * u_fc
        lv = slice_canonical_views(S_to_c(th, c_slices))
        tl = 0.0
        g_buf.fill(0.0)
        for ch in chunks:
            tl += forward_and_vjp_chunk(lv, R_A, ch, g_buf)
        grad_c_to_S_inplace(g_buf, c_slices)
        return tl, sc_fc * g_buf[ffn_c_idx]

    u_fc, f0_fc, ff_fc, it_fc = run_lbfgs_lowmem(
        th_base[ffn_c_idx] / sc_fc, ef_ffn, max_iters=iters_ffn, m_hist=40,
        time_budget_sec=240.0, label="4A-FFN", verbose=verbose,
    )
    th_mid = th_base.copy()
    th_mid[ffn_c_idx] = sc_fc * u_fc
    layers_mid = unpack_canonical_layers(S_to_c(th_mid, c_slices))
    del sc_full, sc_fc, th_base, u_fc
    gc.collect()

    # Phase 4B-Joint: Unlock ALL 1,175,226 params with refreshed 60-block GN-S
    sc_p1 = estimate_gn_block_scales_S(th_mid, R_A, probe_chunks, slices, c_slices, n_probes=12, seed=seed + 22)

    def ef_joint(u: np.ndarray):
        lv = slice_canonical_views(S_to_c(sc_p1 * u, c_slices))
        tl = 0.0
        g_buf.fill(0.0)
        for ch in chunks:
            tl += forward_and_vjp_chunk(lv, R_A, ch, g_buf)
        grad_c_to_S_inplace(g_buf, c_slices)
        return tl, sc_p1 * g_buf

    u_p1, f0_j, ff_j, it_j = run_lbfgs_lowmem(
        th_mid / sc_p1, ef_joint, max_iters=iters_joint, m_hist=50,
        time_budget_sec=time_budget_joint, label="4B-Joint", verbose=verbose,
    )
    layers_polished = unpack_canonical_layers(S_to_c(sc_p1 * u_p1, c_slices))
    del sc_p1, u_p1
    gc.collect()

    # Optional Suite D4 Contrast: Random-Init Stage 4 on the EXACT SAME dataset & GN-S optimizer!
    d4_random = None
    if also_run_random_init:
        if verbose:
            print("  [Suite D4 Contrast] Running Random-Init Stage 4 on EXACT SAME dataset...")
        rng_r = np.random.default_rng(seed + 7777)
        th_rand_c = np.zeros(N_PARAMS, dtype=np.float64)
        for s0, s1, nm, _ in slices:
            std_b = 0.08 if nm in ("Q", "K", "V", "O", "W", "A") else 0.02
            th_rand_c[s0:s1] = rng_r.normal(scale=std_b, size=s1 - s0)
        th_rand_S = c_to_S(th_rand_c, c_slices)
        sc_r = estimate_gn_block_scales_S(th_rand_S, R_A, probe_chunks, slices, c_slices, n_probes=10, seed=seed + 33)

        def ef_rand(u: np.ndarray):
            lv = slice_canonical_views(S_to_c(sc_r * u, c_slices))
            tl = 0.0
            g_buf.fill(0.0)
            for ch in chunks:
                tl += forward_and_vjp_chunk(lv, R_A, ch, g_buf)
            grad_c_to_S_inplace(g_buf, c_slices)
            return tl, sc_r * g_buf

        u_r, f0_r, ff_r, it_r = run_lbfgs_lowmem(
            th_rand_S / sc_r, ef_rand, max_iters=120, m_hist=45,
            time_budget_sec=420.0, label="D4-Rand", verbose=verbose,
        )
        layers_rand = unpack_canonical_layers(S_to_c(sc_r * u_r, c_slices))
        d4_random = {
            "layers": layers_rand,
            "rel_rms_init": float(math.sqrt(max(2.0 * f0_r, 0.0))),
            "rel_rms_final": float(math.sqrt(max(2.0 * ff_r, 0.0))),
            "iters": int(it_r),
        }
        del sc_r, u_r

    del chunks, probe_chunks, Q_A, R_A, g_buf
    gc.collect()

    return {
        "layers_mid_ffn": layers_mid,
        "layers_polished": layers_polished,
        "d4_random": d4_random,
        "meta": {
            "total_tokens": int(tot_tokens),
            "overdet_ratio": float(overdet),
            "n_params": int(N_PARAMS),
            "ffn_phase_iters": int(it_fc),
            "ffn_rel_rms_init": float(math.sqrt(max(2.0 * f0_fc, 0.0))),
            "ffn_rel_rms_final": float(math.sqrt(max(2.0 * ff_fc, 0.0))),
            "joint_phase_iters": int(it_j),
            "joint_rel_rms_init": float(math.sqrt(max(2.0 * f0_j, 0.0))),
            "joint_rel_rms_final": float(math.sqrt(max(2.0 * ff_j, 0.0))),
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(oracle.calls - calls_start),
        },
    }
