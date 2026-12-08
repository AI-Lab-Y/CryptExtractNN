"""Stage 1 (Phase-4 Strict-L3): Full-128-Dim Pre-Final-LN 24-Head Attention Recovery
with Zero-Query Linear OV Refit, True-Matched-Logit Sharp-Head Sensing (L0H3), and
q=2 Multi-Copy Prefix Amplification (P-52) -> Canonical Full-128-Dim rotate_half Factors.

Key Phase-4 Upgrades over Phase-3 (`iter_07`):
  1. Direct Full-128-Dim LR-OV (NO Final-LN radial projection, NO S_y output split):
     recovers all 128 output rows (including the 128th mean-direction output!) directly
     with >25x s24/s25 spectral gap.
  2. Zero-Query Lag-1 Linear Full-128-Dim M_OV Refit (`P-34` Step 2D upgraded to 128d):
     refits all 24 rank-32 M_ov_full matrices directly from clean Lag-1 differences
     G_0([X, Y]) - G_0([Y]) (where FFN cancels identically!) before final Q/K readout.
  3. 4-Scale Lag-1 Sensing (antipodal + a=0.40, 0.14, 0.05) + True-Matched-Logit Pass 2:
     uses Pass-1 unsaturated anchors (y, x_0, pi_0) to project base_x onto the exact
     true iso-logit hyperplane g_k^T (base_x - x_0) = -logit(pi_0) where s_1(y, base_x) ==
     s_0(y, y) (pi_h ≈ 0.50 dead center even for sharp RoPE head L0H3 where s_1(y,y) != s_0(y,y)!).
  4. Full q=2 (32, 64) Multi-Copy Prefix Amplification across ALL 3 templates (S, M, L)
     including tight chords (a=0.08) + multi-start exact LSE 520-param solver.

Strictly zero ground-truth leakage; online queries strictly audited native IEEE-754 FP32;
offline solving IEEE-754 FP64 (pure NumPy, zero SciPy).
"""

from __future__ import annotations

import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from prefln_oracle_helper_p5 import (
    ANGLES,
    D_FULL,
    H_TOT,
    P_CENT,
    PreFLNOracleHelper,
    R_HEAD,
)


def _gpu_dev() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- Pure-NumPy Two-Loop L-BFGS ---------------- #

def _lbfgs_minimize(fun_grad, x0: np.ndarray, *, max_iters: int = 320, m_hist: int = 28, gtol: float = 1e-9):
    x = x0.copy()
    f, g = fun_grad(x)
    s_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    rho_list: List[float] = []
    for _ in range(max_iters):
        gnorm = float(np.linalg.norm(g))
        if gnorm < gtol:
            break
        q = g.copy()
        alphas: List[float] = []
        for s, y, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho * float(s @ q)
            alphas.append(a)
            q -= a * y
        if s_list:
            gamma = float(s_list[-1] @ y_list[-1]) / max(float(y_list[-1] @ y_list[-1]), 1e-30)
            r_dir = gamma * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s, y, rho, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            b = rho * float(y @ r_dir)
            r_dir += s * (a - b)
        p_dir = -r_dir
        dg = float(g @ p_dir)
        if dg >= 0.0:
            p_dir = -g
            dg = -float(g @ g)
            s_list.clear()
            y_list.clear()
            rho_list.clear()
        step = 1.0
        f_new, g_new = f, g
        accepted = False
        for _ls in range(14):
            x_cand = x + step * p_dir
            f_cand, g_cand = fun_grad(x_cand)
            if math.isfinite(f_cand) and f_cand <= f + 1e-4 * step * dg:
                x, f_new, g_new = x_cand, f_cand, g_cand
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        sv = step * p_dir
        yv = g_new - g
        sy = float(sv @ yv)
        if sy > 1e-24:
            if len(s_list) >= m_hist:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(sv)
            y_list.append(yv)
            rho_list.append(1.0 / sy)
        f, g = f_new, g_new
    return x, f


# ---------------- Step 1A Helpers: Full-128-Dim Multi-Lag LR-OV & SVT-AP ---------------- #

def _top_r_energy_and_proj(mat: np.ndarray, r: int) -> Tuple[float, np.ndarray]:
    U, s, Vt = np.linalg.svd(mat, full_matrices=False)
    e = float(np.sum(s[:r] ** 2))
    proj = (U[:, :r] * s[None, :r]) @ Vt[:r, :]
    return e, proj


def _refine_rank_r_steffensen(
    c0: np.ndarray, Q_ov: np.ndarray, d_out: int, K_in: int, r: int, max_iters: int = 45
) -> Tuple[np.ndarray, float, np.ndarray]:
    c = c0 / max(float(np.linalg.norm(c0)), 1e-30)

    def ap_step(cv: np.ndarray):
        X = (Q_ov @ cv).reshape(d_out, K_in)
        e, Y = _top_r_energy_and_proj(X, r)
        cn = Q_ov.T @ Y.ravel()
        nrm = float(np.linalg.norm(cn))
        return (cv, e, Y) if nrm < 1e-30 else (cn / nrm, e, Y)

    for _ in range(max_iters):
        c1, _, _ = ap_step(c)
        c2, e1, _ = ap_step(c1)
        if float(c1 @ c) < 0.0:
            c1 = -c1
        if float(c2 @ c1) < 0.0:
            c2 = -c2
        d1, d2 = c1 - c, c2 - c1
        dd = d2 - d1
        dd_sq = float(dd @ dd)
        accepted = False
        if dd_sq > 1e-24:
            alpha = -float(d1 @ dd) / dd_sq
            if 1.05 <= alpha <= 16.0:
                ca = c + alpha * d1
                na = float(np.linalg.norm(ca))
                if na > 1e-12:
                    ca /= na
                    _, ea, _ = ap_step(ca)
                    if ea > e1 + 1e-13:
                        c = ca
                        accepted = True
        if not accepted:
            c = c2
        if float(np.linalg.norm(d2)) < 1e-11:
            break

    X_fin = (Q_ov @ c).reshape(d_out, K_in)
    e_fin, Y_fin = _top_r_energy_and_proj(X_fin, r)
    Y_fin /= max(float(np.linalg.norm(Y_fin)), 1e-30)
    return c, e_fin, Y_fin


def fixed_q_svt_pursuit(
    Q_ov: np.ndarray,
    d_out: int,
    K_in: int,
    H: int,
    r: int,
    *,
    lam_svt: float = 0.05,
    seed: int = 17,
    max_rounds: int = 28,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[float]]:
    """Soft-Thresholding Nuclear-Norm Pursuit (`SVT-AP`) + Rank-r Steffensen Polish."""
    rng = np.random.default_rng(seed)
    found_c: List[np.ndarray] = []
    found_M: List[np.ndarray] = []
    found_e: List[float] = []
    Z_orth = np.zeros((H, 0), dtype=np.float64)

    def refine_svt(c0: np.ndarray):
        c = c0 / max(float(np.linalg.norm(c0)), 1e-30)
        for _ in range(30):
            X = (Q_ov @ c).reshape(d_out, K_in)
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            st = np.maximum(s[:r] - lam_svt * s[0], 0.0)
            if float(np.sum(st)) < 1e-12:
                st = s[:r]
            Y = (U[:, :r] * st[None, :]) @ Vt[:r, :]
            cn = Q_ov.T @ Y.ravel()
            nrm = float(np.linalg.norm(cn))
            if nrm < 1e-30:
                break
            c = cn / nrm
        return _refine_rank_r_steffensen(c, Q_ov, d_out, K_in, r, max_iters=45)

    def try_add(c_cand: np.ndarray, tau_acc: float, tau_dedup: float = 0.90) -> bool:
        nonlocal Z_orth
        c_ref, e_ref, M_ref = refine_svt(c_cand)
        if e_ref < tau_acc:
            return False
        for c_prev in found_c:
            if abs(float(c_ref @ c_prev)) >= tau_dedup:
                return False
        found_c.append(c_ref)
        found_M.append(M_ref)
        found_e.append(e_ref)
        v = c_ref.copy()
        if Z_orth.shape[1] > 0:
            v -= Z_orth @ (Z_orth.T @ v)
            v -= Z_orth @ (Z_orth.T @ v)
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            Z_orth = np.column_stack([Z_orth, v / nv])
        return True

    for rnd in range(max_rounds):
        if len(found_c) >= H:
            break
        if H - Z_orth.shape[1] <= 3 and Z_orth.shape[1] == len(found_c):
            P_null = np.eye(H) - Z_orth @ Z_orth.T
            evals, evecs = np.linalg.eigh(P_null)
            tau_ns = 0.96 if rnd < max_rounds - 3 else 0.90
            for idx in range(H - 1, -1, -1):
                if evals[idx] > 0.5:
                    try_add(evecs[:, idx], tau_acc=tau_ns)
                    if len(found_c) >= H:
                        break
            if len(found_c) >= H:
                break

        b = 48
        C = rng.normal(size=(b, H))
        if Z_orth.shape[1] > 0:
            C -= (C @ Z_orth) @ Z_orth.T
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
        n_rep = np.linspace(0, 14 if rnd < 10 else 20, b).astype(np.int64)
        T_ap = 28 if rnd < 10 else 38
        for t in range(T_ap):
            X = (C @ Q_ov.T).reshape(b, d_out, K_in)
            U, s, Vt = np.linalg.svd(X, full_matrices=False)
            st = np.maximum(s[:, :r] - lam_svt * s[:, :1], 0.0)
            Y = (U[:, :, :r] * st[:, None, :]) @ Vt[:, :r, :]
            C = Y.reshape(b, -1) @ Q_ov
            if Z_orth.shape[1] > 0:
                m = t < n_rep
                if np.any(m):
                    Cr = C[m]
                    C[m] = Cr - (Cr @ Z_orth) @ Z_orth.T
            C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)

        X = (C @ Q_ov.T).reshape(b, d_out, K_in)
        s_fin = np.linalg.svd(X, full_matrices=False, compute_uv=False)
        energies = np.sum(s_fin[:, :r] ** 2, axis=1)
        order = np.argsort(-energies)
        tau_acc = 0.985 if rnd < 12 else (0.975 if rnd < 18 else 0.95)
        for idx in order[:10]:
            if Z_orth.shape[1] > 0 and float(np.linalg.norm(Z_orth.T @ C[idx])) > 0.992:
                continue
            try_add(C[idx], tau_acc=tau_acc)
            if len(found_c) >= H:
                break

    return found_c, found_M, found_e


def _eval_lrov_full128_rich(
    helper: PreFLNOracleHelper,
    Y_anc: np.ndarray,
    E_in: np.ndarray,
    t1: float,
    t2: float,
    etas: Sequence[float],
    *,
    lag: int = 1,
) -> np.ndarray:
    """Full-128-dim 2-pt t-Richardson LR-OV derivative block at `lag >= 1` -> (128 * K_in, N)."""
    d, p = helper.d, helper.p
    K_in = E_in.shape[1]
    N = len(Y_anc)

    def _one_t(t_s: float) -> np.ndarray:
        sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
        delta_in = (t_s * math.sqrt(d)) * E_in.T  # (K_in, p)
        denom = 2.0 * t_s * sc * math.sqrt(d)
        out = np.empty((d * K_in, N), dtype=np.float64)
        for a in range(N):
            ya = Y_anc[a]
            Xp = sc * (ya[None, :] + delta_in)
            Xm = sc * (ya[None, :] - delta_in)
            Yr = np.broadcast_to(ya[None, :], (K_in, p))
            if lag == 1:
                Gp = helper.eval_G0_n2_pos1(Xp, Yr, etas)
                Gn = helper.eval_G0_n2_pos1(Xm, Yr, etas)
            else:
                chk = max(1, 1024 // (lag + 1))
                Gp = helper.eval_G0_multicopy_pos(Xp, Yr, 1, (lag,), etas, chunk_seqs=chk)[:, 0, :]
                Gn = helper.eval_G0_multicopy_pos(Xm, Yr, 1, (lag,), etas, chunk_seqs=chk)[:, 0, :]
            D_full = (Gp - Gn) / denom  # (K_in, 128)
            out[:, a] = D_full.T.ravel()  # (128, K_in)
        return out

    b1 = _one_t(t1)
    b2 = _one_t(t2)
    r2 = (t2 / t1) ** 2
    w1, w2 = r2 / (r2 - 1.0), -1.0 / (r2 - 1.0)
    return w1 * b1 + w2 * b2


@torch.no_grad()
def _refit_M_ov_full128_linear(
    dG_all: np.ndarray,   # (N_obs, 128)
    dX_all: np.ndarray,   # (N_obs, 127)
    Pi_all: np.ndarray,   # (N_obs, H)
    M_prev: np.ndarray,   # (H, 128, 127)
    r: int = R_HEAD,
) -> np.ndarray:
    """Zero-query exact GPU FP64 linear full-128-dim M_OV refit from Lag-1 observations
    G_0([X, Y]) - G_0([Y]) = sum_h pi_h * M_ov_full[h] @ (X - Y) (FFN cancels identically!)."""
    dev = _gpu_dev()
    N_obs, d = dG_all.shape
    p = dX_all.shape[1]
    H = Pi_all.shape[1]
    ok = np.all(np.isfinite(Pi_all) & (Pi_all > -0.15) & (Pi_all < 1.15), axis=1)
    idx = np.where(ok)[0]
    if len(idx) < 4 * H * p:
        return M_prev.copy()

    Hp = H * p
    H_mat = torch.zeros((Hp, Hp), dtype=torch.float64, device=dev)
    G_rhs = torch.zeros((Hp, d), dtype=torch.float64, device=dev)
    chunk = 4096
    for s in range(0, len(idx), chunk):
        sl = idx[s : min(len(idx), s + chunk)]
        Pi_t = torch.from_numpy(Pi_all[sl]).to(dev, dtype=torch.float64)
        dX_t = torch.from_numpy(dX_all[sl]).to(dev, dtype=torch.float64)
        Y_t = torch.from_numpy(dG_all[sl]).to(dev, dtype=torch.float64)
        F = (Pi_t.unsqueeze(2) * dX_t.unsqueeze(1)).reshape(len(sl), Hp)
        H_mat += F.T @ F
        G_rhs += F.T @ Y_t
    reg = max(1e-8 * float(torch.trace(H_mat).item()) / float(Hp), 1e-10)
    H_mat.diagonal().add_(reg)
    W_sol = torch.linalg.solve(H_mat, G_rhs).view(H, p, d).permute(0, 2, 1).cpu().numpy()
    del H_mat, G_rhs
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    M_ref = np.empty_like(M_prev)
    for h_i in range(H):
        Uh, sh, Vth = np.linalg.svd(W_sol[h_i], full_matrices=False)
        M_ref[h_i] = (Uh[:, :r] * sh[None, :r]) @ Vth[:r, :]
    return M_ref


@torch.no_grad()
def _fit_rank_r_lbfgs(
    Y_aug: np.ndarray,
    X_key: np.ndarray,
    vals: np.ndarray,
    weights: np.ndarray,
    r: int,
    *,
    ridge: float = 1e-8,
    max_iters: int = 340,
    init_M: np.ndarray | None = None,
) -> Tuple[np.ndarray, float]:
    """GPU FP64 L-BFGS rank-r matrix sensing returning M_1 in R^{(p+1) x p} (~30x faster than CPU!)."""
    dev = _gpu_dev()
    p1 = Y_aug.shape[1]
    p = X_key.shape[1]
    w2 = weights * weights
    w2n = w2 / max(float(np.sum(w2)), 1e-30)

    Y_t = torch.from_numpy(np.ascontiguousarray(Y_aug)).to(dev, dtype=torch.float64)
    X_t = torch.from_numpy(np.ascontiguousarray(X_key)).to(dev, dtype=torch.float64)
    v_t = torch.from_numpy(np.ascontiguousarray(vals)).to(dev, dtype=torch.float64)
    w2_t = torch.from_numpy(np.ascontiguousarray(w2n)).to(dev, dtype=torch.float64)

    if init_M is not None:
        M0_t = torch.from_numpy(np.ascontiguousarray(init_M)).to(dev, dtype=torch.float64)
    else:
        M0_t = (Y_t.T * (w2_t * v_t).unsqueeze(0)) @ X_t
    U0, s0, Vt0 = torch.linalg.svd(M0_t, full_matrices=False)
    sq = torch.sqrt(torch.clamp(s0[:r], min=1e-8))
    LQ0 = U0[:, :r] * sq.unsqueeze(0)
    LK0 = sq.unsqueeze(1) * Vt0[:r, :]
    nq = p1 * r
    x = torch.cat([LQ0.reshape(-1), LK0.reshape(-1)])

    def fun_grad(xv: torch.Tensor):
        LQ = xv[:nq].view(p1, r)
        LK = xv[nq:].view(r, p)
        U = Y_t @ LQ
        V = X_t @ LK.T
        res = torch.sum(U * V, dim=1) - v_t
        wr = w2_t * res
        loss = 0.5 * float(torch.dot(wr, res).item()) + 0.5 * ridge * float((torch.sum(LQ * LQ) + torch.sum(LK * LK)).item())
        gLQ = Y_t.T @ (wr.unsqueeze(1) * V) + ridge * LQ
        gLK = (wr.unsqueeze(1) * U).T @ X_t + ridge * LK
        return loss, torch.cat([gLQ.reshape(-1), gLK.reshape(-1)])

    f, g = fun_grad(x)
    s_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    rho_list: List[float] = []
    for it in range(max_iters):
        gnorm = float(torch.linalg.norm(g).item())
        if gnorm < 1e-9:
            break
        q = g.clone()
        als: List[float] = []
        for s_v, y_v, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rho * float(torch.dot(s_v, q).item())
            als.append(a)
            q = q - a * y_v
        if s_list:
            gam = float(torch.dot(s_list[-1], y_list[-1]).item()) / max(float(torch.dot(y_list[-1], y_list[-1]).item()), 1e-30)
            r_dir = gam * q
        else:
            r_dir = q / max(gnorm, 1.0)
        for s_v, y_v, rho, a in zip(s_list, y_list, rho_list, reversed(als)):
            r_dir = r_dir + s_v * (a - rho * float(torch.dot(y_v, r_dir).item()))
        p_dir = -r_dir
        dg = float(torch.dot(g, p_dir).item())
        if dg >= 0.0:
            p_dir = -g
            dg = -float(torch.dot(g, g).item())
            s_list.clear(); y_list.clear(); rho_list.clear()
        step = 1.0
        f_new, g_new = f, g
        accepted = False
        for _ls in range(12):
            xc = x + step * p_dir
            fc, gc_v = fun_grad(xc)
            if math.isfinite(fc) and fc <= f + 1e-4 * step * dg:
                x, f_new, g_new = xc, fc, gc_v
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        sv = step * p_dir
        yv = g_new - g
        sy = float(torch.dot(sv, yv).item())
        if sy > 1e-24:
            if len(s_list) >= 28:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)
            s_list.append(sv); y_list.append(yv); rho_list.append(1.0 / sy)
        rel_imp = abs(f - f_new) / max(abs(f), 1e-30)
        f, g = f_new, g_new
        if it > 25 and rel_imp < 1e-9:
            break

    LQ = x[:nq].view(p1, r)
    LK = x[nq:].view(r, p)
    M1 = (LQ @ LK).cpu().numpy()
    pred = torch.sum((Y_t @ LQ) * (X_t @ LK.T), dim=1)
    w_t = torch.from_numpy(np.ascontiguousarray(weights)).to(dev, dtype=torch.float64)
    rel = float(torch.linalg.norm(w_t * (pred - v_t)).item() / max(float(torch.linalg.norm(w_t * v_t).item()), 1e-30))
    return M1, rel


# ---------------- Multi-Copy Exact LSE RoPE Solver (520 Params, Multi-Start) ---------------- #

def _lse_and_weights(U, V, base, Qm, Km, bk, cos_tab, sin_tab, cos1, sin1):
    Uq = np.einsum("mr,bdr->mbd", U, Qm)
    Vk = np.einsum("mr,bdr->mbd", V, Km)
    c_lin = Uq[:, :, 0] * Vk[:, :, 0] + Uq[:, :, 1] * Vk[:, :, 1]
    s_lin = Uq[:, :, 0] * Vk[:, :, 1] - Uq[:, :, 1] * Vk[:, :, 0]
    c_b = Uq[:, :, 0] * bk[None, :, 0] + Uq[:, :, 1] * bk[None, :, 1]
    s_b = Uq[:, :, 0] * bk[None, :, 1] - Uq[:, :, 1] * bk[None, :, 0]

    base_adj = base - np.sum(c_lin * cos1[None, :] + s_lin * sin1[None, :], axis=1)
    c_tot = c_lin + c_b
    s_tot = s_lin + s_b
    ell = base_adj[:, None] + c_tot @ cos_tab.T + s_tot @ sin_tab.T
    mx = np.max(ell, axis=1, keepdims=True)
    ex = np.exp(ell - mx)
    sum_ex = np.sum(ex, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(sum_ex[:, 0])
    P = ex / sum_ex
    ec = P @ cos_tab
    es = P @ sin_tab
    return lse, Uq, Vk, ec, es


def _accum_lse_grad(g_lse, U, V, Uq, Vk, bk, ec, es, cos1, sin1, gQ, gK, gbk):
    gc_lin = g_lse[:, None] * (ec - cos1[None, :])
    gs_lin = g_lse[:, None] * (es - sin1[None, :])
    gc_b = g_lse[:, None] * ec
    gs_b = g_lse[:, None] * es

    gUq = np.empty_like(Uq)
    gVk = np.empty_like(Vk)
    gUq[:, :, 0] = gc_lin * Vk[:, :, 0] + gs_lin * Vk[:, :, 1] + gc_b * bk[None, :, 0] + gs_b * bk[None, :, 1]
    gUq[:, :, 1] = gc_lin * Vk[:, :, 1] - gs_lin * Vk[:, :, 0] + gc_b * bk[None, :, 1] - gs_b * bk[None, :, 0]
    gVk[:, :, 0] = gc_lin * Uq[:, :, 0] - gs_lin * Uq[:, :, 1]
    gVk[:, :, 1] = gc_lin * Uq[:, :, 1] + gs_lin * Uq[:, :, 0]

    gQ += np.einsum("mbd,mr->bdr", gUq, U)
    gK += np.einsum("mbd,mr->bdr", gVk, V)
    gbk[:, 0] += np.sum(gc_b * Uq[:, :, 0] - gs_b * Uq[:, :, 1], axis=0)
    gbk[:, 1] += np.sum(gc_b * Uq[:, :, 1] + gs_b * Uq[:, :, 0], axis=0)


def fit_sequential_multicopy_lse_rope(
    U32: np.ndarray,
    s32: np.ndarray,
    V32: np.ndarray,
    groups_by_tpl: Dict[str, List[Dict[str, object]]],
    single_by_tpl: Dict[str, List[Dict[str, object]]],
    angles: Tuple[float, ...],
    *,
    ridge_c3: float = 1e-2,
    ridge_bq_f3: float = 5e-5,
    seed: int = 0,
    check_grad: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray], np.ndarray, float]:
    """100% Black-Box Two-Stage Sequential Multi-Copy LSE RoPE Solver (520 params) with Ghost-Free C_3 Penalty."""
    B = len(angles)
    r = len(s32)
    cos1 = np.array([math.cos(th) for th in angles], dtype=np.float64)
    sin1 = np.array([math.sin(th) for th in angles], dtype=np.float64)
    n_q = B * 2 * r
    n_bk = B * 2

    def _prep_diff(grps, target_weight: float):
        tw = sum(float(np.sum(g["w2"])) for g in grps)
        if tw <= 0.0:
            return []
        out = []
        for g in grps:
            if len(g["target"]) == 0:
                continue
            U, V1, V2 = g["U"], g["V1"], g["V2"]
            out.append({
                "U": U, "V1": V1, "V2": V2,
                "b1": np.sum((U * s32[None, :]) * V1, axis=1),
                "b2": np.sum((U * s32[None, :]) * V2, axis=1),
                "tgt": g["target"],
                "w2n": target_weight * g["w2"] / tw,
                "cx": g["cos_tab"], "sx": g["sin_tab"],
            })
        return out

    def _prep_sing(grps, target_weight: float):
        tw = sum(float(np.sum(g["w2"])) for g in grps)
        if tw <= 0.0:
            return []
        out = []
        for g in grps:
            if len(g["target"]) == 0:
                continue
            U, Vx, Vy = g["U"], g["Vx"], g["Vy"]
            out.append({
                "U": U, "Vx": Vx, "Vy": Vy,
                "bx": np.sum((U * s32[None, :]) * Vx, axis=1),
                "by": np.sum((U * s32[None, :]) * Vy, axis=1),
                "tgt": g["target"],
                "w2n": target_weight * g["w2"] / tw,
                "cx": g["cos_x"], "sx": g["sin_x"],
                "cy": g["cos_y"], "sy": g["sin_y"],
            })
        return out

    pre_dS = _prep_diff(groups_by_tpl.get("S", []), 0.40)
    pre_dM = _prep_diff(groups_by_tpl.get("M", []), 0.25)
    pre_dL = _prep_diff(groups_by_tpl.get("L", []), 0.30)

    pre_s1 = _prep_sing(single_by_tpl.get("lag1", []), 0.14)
    pre_sS = _prep_sing(single_by_tpl.get("S", []), 0.18)
    pre_sM = _prep_sing(single_by_tpl.get("M", []), 0.16)
    pre_sL = _prep_sing(single_by_tpl.get("L", []), 0.16)

    u_bq = U32[-1]
    bq_norm = float(np.linalg.norm(u_bq))
    u_bq_hat = u_bq / max(bq_norm, 1e-12)

    def make_fg(d_list, s_list, ridge_y: float, ridge_bq: float, ridge_bk: float, rc3: float = 0.0, freeze_f3: bool = False, only_f3: bool = False):
        def fun_grad(x: np.ndarray):
            Qm = x[:n_q].reshape(B, 2, r).copy()
            Km = x[n_q : 2 * n_q].reshape(B, 2, r).copy()
            bk = x[2 * n_q :].reshape(B, 2).copy()
            if freeze_f3:
                Qm[3] = 0.0
                Km[3] = 0.0
                bk[3] = 0.0

            loss = 0.5 * ridge_bk * float(np.dot(bk.ravel(), bk.ravel()))
            gQ = np.zeros_like(Qm)
            gK = np.zeros_like(Km)
            gbk = ridge_bk * bk
            for nu in range(B):
                if freeze_f3 and nu == 3:
                    continue
                ry = ridge_y if nu < 3 else (ridge_y * 2.5)
                rb = ridge_bq if nu == 3 else ridge_y
                for d_i in range(2):
                    qv = Qm[nu, d_i]
                    proj_bq = float(qv @ u_bq_hat) * u_bq_hat
                    q_perp = qv - proj_bq
                    loss += 0.5 * ry * float(q_perp @ q_perp) + 0.5 * rb * float(proj_bq @ proj_bq)
                    gQ[nu, d_i] += ry * q_perp + rb * proj_bq
                    kv = Km[nu, d_i]
                    rk = ridge_bq if nu == 3 else ridge_y
                    loss += 0.5 * rk * float(kv @ kv)
                    gK[nu, d_i] += rk * kv

            # Ghost-Free C_3 Frobenius Penalty: 0.5 * rc3 * ||C_3||_F^2 (eliminates collinear C_3 / -N_stat
            # anti-cancelling ghosts while leaving S_3 = q0 k1^T - q1 k0^T 100% unpenalized!)
            if (not freeze_f3) and rc3 > 0.0:
                q0, q1 = Qm[3, 0], Qm[3, 1]
                k0, k1 = Km[3, 0], Km[3, 1]
                C3 = np.outer(q0, k0) + np.outer(q1, k1)
                loss += 0.5 * rc3 * float(np.sum(C3 * C3))
                gQ[3, 0] += rc3 * (C3 @ k0)
                gQ[3, 1] += rc3 * (C3 @ k1)
                gK[3, 0] += rc3 * (C3.T @ q0)
                gK[3, 1] += rc3 * (C3.T @ q1)

            for gp in d_list:
                l1, Uq1, Vk1, ec1, es1 = _lse_and_weights(gp["U"], gp["V1"], gp["b1"], Qm, Km, bk, gp["cx"], gp["sx"], cos1, sin1)
                l2, Uq2, Vk2, ec2, es2 = _lse_and_weights(gp["U"], gp["V2"], gp["b2"], Qm, Km, bk, gp["cx"], gp["sx"], cos1, sin1)
                res = (l1 - l2) - gp["tgt"]
                wr = gp["w2n"] * res
                loss += 0.5 * float(np.dot(wr, res))
                _accum_lse_grad(wr, gp["U"], gp["V1"], Uq1, Vk1, bk, ec1, es1, cos1, sin1, gQ, gK, gbk)
                _accum_lse_grad(-wr, gp["U"], gp["V2"], Uq2, Vk2, bk, ec2, es2, cos1, sin1, gQ, gK, gbk)

            for gp in s_list:
                lx, Uqx, Vkx, ecx, esx = _lse_and_weights(gp["U"], gp["Vx"], gp["bx"], Qm, Km, bk, gp["cx"], gp["sx"], cos1, sin1)
                ly, Uqy, Vky, ecy, esy = _lse_and_weights(gp["U"], gp["Vy"], gp["by"], Qm, Km, bk, gp["cy"], gp["sy"], cos1, sin1)
                res = (lx - ly) - gp["tgt"]
                wr = gp["w2n"] * res
                loss += 0.5 * float(np.dot(wr, res))
                _accum_lse_grad(wr, gp["U"], gp["Vx"], Uqx, Vkx, bk, ecx, esx, cos1, sin1, gQ, gK, gbk)
                _accum_lse_grad(-wr, gp["U"], gp["Vy"], Uqy, Vky, bk, ecy, esy, cos1, sin1, gQ, gK, gbk)

            if freeze_f3:
                gQ[3] = 0.0
                gK[3] = 0.0
                gbk[3] = 0.0
            elif only_f3:
                gQ[:3] = 0.0
                gK[:3] = 0.0
                gbk[:3] = 0.0
            return loss, np.concatenate([gQ.ravel(), gK.ravel(), gbk.ravel()])
        return fun_grad

    rng = np.random.default_rng(seed)

    if check_grad:
        fg_chk = make_fg(pre_dS + pre_dM + pre_dL, pre_s1 + pre_sS + pre_sM + pre_sL, 3e-5, ridge_bq_f3, 5e-6, rc3=ridge_c3)
        xt = 0.15 * rng.standard_normal(2 * n_q + n_bk)
        _, g0 = fg_chk(xt)
        eps_fd = 1e-6
        max_e = 0.0
        for idx in rng.choice(len(xt), size=16, replace=False):
            xp = xt.copy(); xp[idx] += eps_fd
            xm = xt.copy(); xm[idx] -= eps_fd
            g_fd = (fg_chk(xp)[0] - fg_chk(xm)[0]) / (2.0 * eps_fd)
            max_e = max(max_e, abs(g_fd - g0[idx]) / max(abs(g0[idx]), 1e-6))
        assert max_e < 1e-6, f"Multi-copy LSE gradient check failed: {max_e}"

    # Stage A: Fit f0, f1, f2 + bk[0:3] cleanly on S + M
    fg_A = make_fg(pre_dS + pre_dM, pre_s1 + pre_sS + pre_sM, ridge_y=2e-5, ridge_bq=2e-5, ridge_bk=5e-6, freeze_f3=True)
    best_xA, best_fA = None, float("inf")
    for sc_init in (0.12, 0.25):
        x0 = sc_init * rng.standard_normal(2 * n_q + n_bk)
        x0[:n_q].reshape(B, 2, r)[3] = 0.0
        x0[n_q : 2 * n_q].reshape(B, 2, r)[3] = 0.0
        x0[2 * n_q :].reshape(B, 2)[3] = 0.0
        xc, fc = _lbfgs_minimize(fg_A, x0, max_iters=220, m_hist=24)
        if fc < best_fA:
            best_xA, best_fA = xc, fc

    # Stage B: Residual on Template L -> black-box b_q-row + bilinear spectral inits for f3
    QmA = best_xA[:n_q].reshape(B, 2, r).copy()
    KmA = best_xA[n_q : 2 * n_q].reshape(B, 2, r).copy()
    bkA = best_xA[2 * n_q :].reshape(B, 2).copy()
    QmA[3] = 0.0
    KmA[3] = 0.0
    bkA[3] = 0.0

    U_res_l, V_res_l, y_res_l, sw_res_l = [], [], [], []
    for gp in pre_dL:
        l1, *_ = _lse_and_weights(gp["U"], gp["V1"], gp["b1"], QmA, KmA, bkA, gp["cx"], gp["sx"], cos1, sin1)
        l2, *_ = _lse_and_weights(gp["U"], gp["V2"], gp["b2"], QmA, KmA, bkA, gp["cx"], gp["sx"], cos1, sin1)
        sin_m = float(np.mean(gp["sx"][:, 3]))
        res = gp["tgt"] - (l1 - l2)
        U_res_l.append(gp["U"])
        V_res_l.append((gp["V1"] - gp["V2"]) * sin_m)
        y_res_l.append(res)
        sw_res_l.append(np.sqrt(gp["w2n"]))

    cand_x0s = []
    if U_res_l:
        Ua = np.vstack(U_res_l)
        Va = np.vstack(V_res_l)
        ya = np.concatenate(y_res_l)
        swa = np.concatenate(sw_res_l)
        Vw = Va * swa[:, None]
        yw = ya * swa
        H_v = Vw.T @ Vw + (1e-2 * float(np.trace(Vw.T @ Vw)) / r + 1e-8) * np.eye(r)
        k_bq = np.linalg.solve(H_v, Vw.T @ yw)
        if bq_norm > 1e-6:
            kn = float(np.linalg.norm(k_bq))
            scale_bal = math.sqrt(max(kn / bq_norm, 1e-6))
            x_i1 = best_xA.copy()
            Q1 = x_i1[:n_q].reshape(B, 2, r)
            K1 = x_i1[n_q : 2 * n_q].reshape(B, 2, r)
            Q1[3, 0] = u_bq_hat * scale_bal
            Q1[3, 1] = 0.05 * rng.standard_normal(r)
            K1[3, 1] = k_bq / max(bq_norm * scale_bal, 1e-6)
            K1[3, 0] = 0.05 * rng.standard_normal(r)
            cand_x0s.append(x_i1)
        M_sp = (Ua.T * (swa * swa * ya)[None, :]) @ Va / max(float(np.sum(swa * swa)), 1e-12)
        u0, s0, vt0 = np.linalg.svd(M_sp, full_matrices=False)
        x_i2 = best_xA.copy()
        Q2 = x_i2[:n_q].reshape(B, 2, r)
        K2 = x_i2[n_q : 2 * n_q].reshape(B, 2, r)
        sc0 = math.sqrt(max(float(s0[0]), 1e-4))
        Q2[3, 0] = u0[:, 0] * sc0
        K2[3, 1] = vt0[0] * sc0
        Q2[3, 1] = 0.05 * rng.standard_normal(r)
        K2[3, 0] = 0.05 * rng.standard_normal(r)
        cand_x0s.append(x_i2)
        # Add one clean random perturbation start for f3
        x_i3 = best_xA.copy()
        x_i3[:n_q].reshape(B, 2, r)[3] = 0.12 * rng.standard_normal((2, r))
        x_i3[n_q : 2 * n_q].reshape(B, 2, r)[3] = 0.12 * rng.standard_normal((2, r))
        cand_x0s.append(x_i3)
    else:
        x_fb = best_xA.copy()
        x_fb[:n_q].reshape(B, 2, r)[3] = 0.05 * rng.standard_normal((2, r))
        x_fb[n_q : 2 * n_q].reshape(B, 2, r)[3] = 0.05 * rng.standard_normal((2, r))
        x_fb[2 * n_q :].reshape(B, 2)[3] = 0.02 * rng.standard_normal(2)
        cand_x0s.append(x_fb)

    if pre_dL or pre_sL:
        fg_B1 = make_fg(pre_dL, pre_sL, ridge_y=5e-5, ridge_bq=ridge_bq_f3, ridge_bk=5e-6, rc3=ridge_c3, only_f3=True)
        fg_B2 = make_fg(
            pre_dS + pre_dM + pre_dL,
            pre_s1 + pre_sS + pre_sM + pre_sL,
            ridge_y=2e-5, ridge_bq=ridge_bq_f3, ridge_bk=5e-6, rc3=ridge_c3,
        )
        best_x, best_f = None, float("inf")
        for x_init in cand_x0s[:2]:
            xw, _ = _lbfgs_minimize(fg_B1, x_init, max_iters=100, m_hist=20)
            xf, ff = _lbfgs_minimize(fg_B2, xw, max_iters=240, m_hist=26)
            if ff < best_f:
                best_x, best_f = xf, ff
    else:
        x_sc = best_xA.copy()
        x_sc[:n_q].reshape(B, 2, r)[3] = 0.05 * rng.standard_normal((2, r))
        x_sc[n_q : 2 * n_q].reshape(B, 2, r)[3] = 0.05 * rng.standard_normal((2, r))
        x_sc[2 * n_q :].reshape(B, 2)[3] = 0.02 * rng.standard_normal(2)
        fg_B2 = make_fg(pre_dS + pre_dM, pre_s1 + pre_sS + pre_sM, ridge_y=2e-5, ridge_bq=ridge_bq_f3, ridge_bk=5e-6, rc3=ridge_c3)
        best_x, best_f = _lbfgs_minimize(fg_B2, x_sc, max_iters=280, m_hist=28)

    Qm = best_x[:n_q].reshape(B, 2, r)
    Km = best_x[n_q : 2 * n_q].reshape(B, 2, r)
    bk = best_x[2 * n_q :].reshape(B, 2)
    C_core, S_core = [], []
    N_core = np.diag(s32).copy()
    for nu, th in enumerate(angles):
        Cn = np.outer(Qm[nu, 0], Km[nu, 0]) + np.outer(Qm[nu, 1], Km[nu, 1])
        Sn = np.outer(Qm[nu, 0], Km[nu, 1]) - np.outer(Qm[nu, 1], Km[nu, 0])
        C_core.append(Cn)
        S_core.append(Sn)
        N_core -= math.cos(th) * Cn + math.sin(th) * Sn
    return Qm, Km, bk, C_core, S_core, N_core, best_f


def factor_rotate_half_canonical_head(
    U32: np.ndarray,
    V32: np.ndarray,
    Qm: np.ndarray,
    Km: np.ndarray,
    bk: np.ndarray,
    N_core: np.ndarray,
    r: int = R_HEAD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact canonical GPT-NeoX `rotate_half` factorization -> (Q [r x p], bq [r], K [r x p], bk [r])."""
    B = Qm.shape[0]
    rot_ndims = 2 * B
    r_stat = r - rot_ndims
    p = U32.shape[0] - 1
    sr4 = r ** 0.25

    Q_aug = np.zeros((r, p + 1), dtype=np.float64)
    K_mat = np.zeros((r, p), dtype=np.float64)
    bk_full = np.zeros(r, dtype=np.float64)

    for nu in range(B):
        Q_aug[nu] = sr4 * (U32 @ Qm[nu, 0])
        Q_aug[nu + B] = sr4 * (U32 @ Qm[nu, 1])
        K_mat[nu] = sr4 * (Km[nu, 0] @ V32)
        K_mat[nu + B] = sr4 * (Km[nu, 1] @ V32)
        bk_full[nu] = sr4 * bk[nu, 0]
        bk_full[nu + B] = sr4 * bk[nu, 1]

    Un, sn, Vtn = np.linalg.svd(N_core, full_matrices=False)
    sq = np.sqrt(np.maximum(sn[:r_stat], 0.0)) * sr4
    Q_aug[rot_ndims:] = (U32 @ (Un[:, :r_stat] * sq[None, :])).T
    K_mat[rot_ndims:] = (sq[:, None] * Vtn[:r_stat, :]) @ V32
    return Q_aug[:, :p].copy(), Q_aug[:, p].copy(), K_mat, bk_full


def factor_ov_full128_balanced(M_stack_full: np.ndarray, r: int = R_HEAD) -> Tuple[np.ndarray, np.ndarray]:
    """Balanced rank-r SVD factorization O_full[h].T @ V_p[h] = M_stack_full[h] (128 x 127)."""
    H, d, p = M_stack_full.shape
    O_full = np.empty((H, r, d), dtype=np.float64)
    V_p = np.empty((H, r, p), dtype=np.float64)
    for h_i in range(H):
        Uh, sh, Vth = np.linalg.svd(M_stack_full[h_i], full_matrices=False)
        sq = np.sqrt(np.maximum(sh[:r], 0.0))
        O_full[h_i] = (Uh[:, :r] * sq[None, :]).T  # (r, 128)
        V_p[h_i] = sq[:, None] * Vth[:r, :]        # (r, 127)
    return O_full, V_p


def _lse_worker_head(args):
    """Top-level pure-NumPy worker for parallel per-head LSE RoPE fitting."""
    j, U32, s32, V32, groups_by_tpl, single_by_tpl, angles, seed_j, check_grad, r, ridge_c3, ridge_bq_f3 = args
    Qm, Km, bk, _, _, Nc, _ = fit_sequential_multicopy_lse_rope(
        U32, s32, V32, groups_by_tpl, single_by_tpl, angles,
        ridge_c3=ridge_c3, ridge_bq_f3=ridge_bq_f3, seed=seed_j, check_grad=check_grad,
    )
    Qh, bqh, Kh, bkh = factor_rotate_half_canonical_head(U32, V32, Qm, Km, bk, Nc, r=r)
    return j, Qh, bqh, Kh, bkh


# ---------------- Full Stage 1 Pipeline ---------------- #

def recover_stage1_prefln_attention(
    helper: PreFLNOracleHelper,
    *,
    ridge_c3: float = 1e-2,
    ridge_bq_f3: float = 5e-5,
    etas_q2: Tuple[float, ...] = (32.0, 64.0),
    t_pair: Tuple[float, float] = (0.04, 0.08),
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, object]:
    """Complete black-box Phase-4 Stage 1 recovery of all 24 full-128-dim Pythia-14M heads."""
    t0 = time.perf_counter()
    cfg = helper.oracle.config
    d, p, H, r = cfg.d, cfg.p, cfg.head_count, cfg.head_dim
    angles = helper.angles
    rng = np.random.default_rng(seed)
    calls_start = helper.oracle.calls
    toks_start = helper.oracle.tokens_queried

    # --- Step 1A: Full-128-Dim Multi-Lag (1, 5, 15) + 2-pt t-Richardson LR-OV + SVT-AP ---
    t1a = time.perf_counter()
    dy, K_in = 12, 56
    N1, N5, N15 = 90, 28, 16
    t1, t2 = float(t_pair[0]), float(t_pair[1])
    Q_split, _ = np.linalg.qr(rng.standard_normal((p, p)))
    S_y, E_all = Q_split[:, :dy], Q_split[:, dy:]
    E_in, E_rem = E_all[:, :K_in], E_all[:, K_in:]
    U_y = rng.standard_normal((N1 + N5 + N15, dy))
    U_y *= math.sqrt(d) / np.linalg.norm(U_y, axis=1, keepdims=True)
    Y_anc = U_y @ S_y.T

    Y_1 = _eval_lrov_full128_rich(helper, Y_anc[:N1], E_in, t1, t2, etas_q2, lag=1)
    Y_5 = _eval_lrov_full128_rich(helper, Y_anc[N1 : N1 + N5], E_in, t1, t2, etas_q2, lag=5)
    Y_15 = _eval_lrov_full128_rich(helper, Y_anc[N1 + N5 :], E_in, t1, t2, etas_q2, lag=15)
    Y_ee = np.hstack([Y_1, Y_5, Y_15])  # (128 * 56, 134)

    U_ov, s_ov, _ = np.linalg.svd(Y_ee, full_matrices=False)
    Q_ov = U_ov[:, :H].copy()
    sv_gap = float(s_ov[H - 1] / max(float(s_ov[H]), 1e-30))
    _, unit_M, found_e = fixed_q_svt_pursuit(Q_ov, d, K_in, H, r, lam_svt=0.05, seed=seed + 17, max_rounds=28)
    assert len(unit_M) == H, f"SVT-AP found only {len(unit_M)}/{H} heads"
    B_unit = np.stack([M.ravel() for M in unit_M], axis=1)
    C_2a = np.linalg.lstsq(B_unit, Y_ee, rcond=None)[0].T  # (N_tot, H)
    if verbose:
        print(f"  [Stage 1A] {time.perf_counter()-t1a:.1f}s | full-128d s24/s25={sv_gap:.2f}x | found={len(unit_M)}/{H} min_e={min(found_e):.5f}")

    # --- Step 1B: Length-3 Signed Scale + Full-128-Dim E_rem & S_y Completion ---
    t1b = time.perf_counter()
    N_3, r_sh = 40, 6
    U3 = rng.standard_normal((N_3, dy))
    U3 *= math.sqrt(d) / np.linalg.norm(U3, axis=1, keepdims=True)
    Y3 = U3 @ S_y.T
    V_sh, _ = np.linalg.qr(rng.standard_normal((K_in, r_sh)), mode="reduced")
    V_sh = V_sh.T  # (r_sh, K_in)
    A_sh = np.empty((r_sh * d, H), dtype=np.float64)
    for h_i in range(H):
        A_sh[:, h_i] = (unit_M[h_i] @ V_sh.T).T.ravel()

    def _l3_deriv(t_s: float):
        sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
        den = 2.0 * t_s * sc * math.sqrt(d)
        R21 = np.empty((N_3, r_sh, d), dtype=np.float64)
        R31 = np.empty((N_3, r_sh, d), dtype=np.float64)
        R32 = np.empty((N_3, r_sh, d), dtype=np.float64)
        for si in range(r_sh):
            v_p = V_sh[si] @ E_in.T
            zp = sc * (Y3 + (t_s * math.sqrt(d)) * v_p[None, :])
            zm = sc * (Y3 - (t_s * math.sqrt(d)) * v_p[None, :])
            R21[:, si, :] = (helper.eval_G0_n2_pos1(zp, Y3, etas_q2) - helper.eval_G0_n2_pos1(zm, Y3, etas_q2)) / den
            R31[:, si, :] = (helper.eval_G0_seq_last(np.stack([Y3, zp, Y3], axis=1), etas_q2) - helper.eval_G0_seq_last(np.stack([Y3, zm, Y3], axis=1), etas_q2)) / den
            R32[:, si, :] = (helper.eval_G0_seq_last(np.stack([zp, Y3, Y3], axis=1), etas_q2) - helper.eval_G0_seq_last(np.stack([zm, Y3, Y3], axis=1), etas_q2)) / den
        return R21, R31, R32

    R21_a, R31_a, R32_a = _l3_deriv(t1)
    R21_b, R31_b, R32_b = _l3_deriv(t2)
    r2_r = (t2 / t1) ** 2
    wr1, wr2 = r2_r / (r2_r - 1.0), -1.0 / (r2_r - 1.0)
    c21 = np.linalg.lstsq(A_sh, (wr1 * R21_a + wr2 * R21_b).reshape(N_3, -1).T, rcond=None)[0].T
    c31 = np.linalg.lstsq(A_sh, (wr1 * R31_a + wr2 * R31_b).reshape(N_3, -1).T, rcond=None)[0].T
    c32 = np.linalg.lstsq(A_sh, (wr1 * R32_a + wr2 * R32_b).reshape(N_3, -1).T, rcond=None)[0].T

    alphas = np.empty(H, dtype=np.float64)
    for h_i in range(H):
        c21_h, c31_h, c32_h = c21[:, h_i], c31[:, h_i], c32[:, h_i]
        good = np.abs(c21_h) > 0.05 * max(float(np.max(np.abs(c21_h))), 1e-12)
        p32_est = np.zeros(N_3)
        p32_est[good] = 1.0 - c31_h[good] / c21_h[good]
        good &= (p32_est > 0.05) & (p32_est < 0.96)
        ratios = c32_h[good] / p32_est[good]
        med = float(np.median(ratios))
        mad = float(np.median(np.abs(ratios - med))) + 1e-6 * abs(med)
        inl = good & (np.abs(c32_h / np.where(good, p32_est, 1.0) - med) <= 3.5 * mad)
        dc_h = c21_h[inl] - c31_h[inl]
        alphas[h_i] = float((dc_h @ (c21_h[inl] * c32_h[inl])) / max(float(dc_h @ dc_h), 1e-30))

    M_full_Ein = [alphas[h_i] * unit_M[h_i] for h_i in range(H)]  # (128, 56) each!
    P_2a = C_2a / alphas[None, :]

    # Complete E_rem (59 cols) directly in full 128 output dims
    idx_comp = np.concatenate([np.arange(24), N1 + np.arange(14), N1 + N5 + np.arange(8)])
    P_comp = P_2a[idx_comp]
    K_rem = E_rem.shape[1]

    def _rem_pass(t_s: float):
        sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
        den = 2.0 * t_s * sc * math.sqrt(d)
        d_rem = (t_s * math.sqrt(d)) * E_rem.T
        out = np.empty((len(idx_comp), d * K_rem), dtype=np.float64)
        for ii, a in enumerate(idx_comp):
            ya = Y_anc[a]
            lag_a = 1 if a < N1 else (5 if a < N1 + N5 else 15)
            Xp, Xm = sc * (ya[None, :] + d_rem), sc * (ya[None, :] - d_rem)
            Yr = np.broadcast_to(ya[None, :], (K_rem, p))
            if lag_a == 1:
                Gp = helper.eval_G0_n2_pos1(Xp, Yr, etas_q2)
                Gn = helper.eval_G0_n2_pos1(Xm, Yr, etas_q2)
            else:
                chk = max(1, 1024 // (lag_a + 1))
                Gp = helper.eval_G0_multicopy_pos(Xp, Yr, 1, (lag_a,), etas_q2, chunk_seqs=chk)[:, 0, :]
                Gn = helper.eval_G0_multicopy_pos(Xm, Yr, 1, (lag_a,), etas_q2, chunk_seqs=chk)[:, 0, :]
            out[ii] = ((Gp - Gn) / den).T.ravel()
        return out

    Y_rem = wr1 * _rem_pass(t1) + wr2 * _rem_pass(t2)
    M_Erem_full = np.linalg.lstsq(P_comp, Y_rem, rcond=None)[0].reshape(H, d, K_rem)

    # Complete S_y (12 cols) directly in full 128 output dims using anchors in S_y2 = E_in[:, :dy]
    S_y2 = E_in[:, :dy]
    N_y2 = 44
    U2 = rng.standard_normal((N_y2, dy))
    U2 *= math.sqrt(d) / np.linalg.norm(U2, axis=1, keepdims=True)
    Y2_anc = U2 @ S_y2.T
    A_p2 = np.empty((6 * d, H), dtype=np.float64)
    for h_i in range(H):
        A_p2[:, h_i] = M_full_Ein[h_i][:, dy : dy + 6].T.ravel()

    def _sy_pass(t_s: float):
        sc = 1.0 / math.sqrt(1.0 + t_s * t_s)
        den = 2.0 * t_s * sc * math.sqrt(d)
        d18 = (t_s * math.sqrt(d)) * np.vstack([E_in[:, dy : dy + 6].T, S_y.T])
        rp = np.empty((N_y2, 6 * d), dtype=np.float64)
        rs = np.empty((N_y2, d * dy), dtype=np.float64)
        for a in range(N_y2):
            ya = Y2_anc[a]
            lag_a = 1 if a < 26 else 5
            Xp, Xm = sc * (ya[None, :] + d18), sc * (ya[None, :] - d18)
            Yr = np.broadcast_to(ya[None, :], (18, p))
            if lag_a == 1:
                Gp = helper.eval_G0_n2_pos1(Xp, Yr, etas_q2)
                Gn = helper.eval_G0_n2_pos1(Xm, Yr, etas_q2)
            else:
                Gp = helper.eval_G0_multicopy_pos(Xp, Yr, 1, (lag_a,), etas_q2, chunk_seqs=64)[:, 0, :]
                Gn = helper.eval_G0_multicopy_pos(Xm, Yr, 1, (lag_a,), etas_q2, chunk_seqs=64)[:, 0, :]
            D18 = (Gp - Gn) / den  # (18, 128)
            rp[a], rs[a] = D18[:6].ravel(), D18[6:].T.ravel()
        return rp, rs

    rp1, rs1 = _sy_pass(t1)
    rp2, rs2 = _sy_pass(t2)
    P_y2 = np.linalg.lstsq(A_p2, (wr1 * rp1 + wr2 * rp2).T, rcond=None)[0].T
    M_Sy_full = np.linalg.lstsq(P_y2, wr1 * rs1 + wr2 * rs2, rcond=None)[0].reshape(H, d, dy)

    M_ov_raw = []
    for h_i in range(H):
        Uh, sh, Vth = np.linalg.svd(M_full_Ein[h_i], full_matrices=False)
        U32_o = Uh[:, :r]
        V_in = sh[:r, None] * Vth[:r, :]
        V_rem = U32_o.T @ M_Erem_full[h_i]
        V_sy = U32_o.T @ M_Sy_full[h_i]
        M_ov_raw.append(U32_o @ (np.hstack([V_sy, V_in, V_rem]) @ Q_split.T))
    M_stack_init = np.stack(M_ov_raw, axis=0)  # (24, 128, 127)
    if verbose:
        print(f"  [Stage 1B] {time.perf_counter()-t1b:.1f}s | Full-128d completion -> 24x(128x127) rank-32 M_OV")

    # --- Step 1C: 4-Scale Lag-1 M_1 + Zero-Query Linear M_OV Refit + True-Matched-Logit Pass 2 ---
    t1c = time.perf_counter()
    N_ant, N_tc1, N_tc2, N_tc3 = 10000, 7000, 7000, 6000
    N_qk = N_ant + N_tc1 + N_tc2 + N_tc3
    Y_qk = rng.standard_normal((N_qk, p))
    Y_qk *= math.sqrt(d) / np.linalg.norm(Y_qk, axis=1, keepdims=True)
    U_qk = rng.standard_normal((N_qk, p))
    U_qk[N_ant:] -= (np.sum(U_qk[N_ant:] * Y_qk[N_ant:], axis=1, keepdims=True) / float(d)) * Y_qk[N_ant:]
    U_qk *= math.sqrt(d) / np.linalg.norm(U_qk, axis=1, keepdims=True)

    a1, a2, a3 = 0.40, 0.14, 0.05
    s1, s2, s3 = 1.0 / math.sqrt(1.0 + a1 * a1), 1.0 / math.sqrt(1.0 + a2 * a2), 1.0 / math.sqrt(1.0 + a3 * a3)
    Xp_qk = np.empty((N_qk, p), dtype=np.float64)
    Xm_qk = np.empty((N_qk, p), dtype=np.float64)
    cscale_qk = np.empty(N_qk, dtype=np.float64)
    Xp_qk[:N_ant], Xm_qk[:N_ant], cscale_qk[:N_ant] = U_qk[:N_ant], -U_qk[:N_ant], 2.0
    sl1 = slice(N_ant, N_ant + N_tc1)
    Xp_qk[sl1], Xm_qk[sl1], cscale_qk[sl1] = s1 * (Y_qk[sl1] + a1 * U_qk[sl1]), s1 * (Y_qk[sl1] - a1 * U_qk[sl1]), 2.0 * a1 * s1
    sl2 = slice(N_ant + N_tc1, N_ant + N_tc1 + N_tc2)
    Xp_qk[sl2], Xm_qk[sl2], cscale_qk[sl2] = s2 * (Y_qk[sl2] + a2 * U_qk[sl2]), s2 * (Y_qk[sl2] - a2 * U_qk[sl2]), 2.0 * a2 * s2
    sl3 = slice(N_ant + N_tc1 + N_tc2, N_qk)
    Xp_qk[sl3], Xm_qk[sl3], cscale_qk[sl3] = s3 * (Y_qk[sl3] + a3 * U_qk[sl3]), s3 * (Y_qk[sl3] - a3 * U_qk[sl3]), 2.0 * a3 * s3

    dp_all = np.empty((N_qk, d), dtype=np.float64)
    dm_all = np.empty((N_qk, d), dtype=np.float64)
    for s in range(0, N_qk, 1000):
        e = min(N_qk, s + 1000)
        Yb, Xpb, Xmb = Y_qk[s:e], Xp_qk[s:e], Xm_qk[s:e]
        Gp = helper.eval_G0_n2_pos1(Xpb, Yb, etas_q2)
        Gm = helper.eval_G0_n2_pos1(Xmb, Yb, etas_q2)
        G1 = helper.eval_G0_n1(Yb, etas_q2)
        dp_all[s:e] = Gp - G1
        dm_all[s:e] = Gm - G1

    @torch.no_grad()
    def _readout_probs(M_use: np.ndarray, dXp: np.ndarray, dXm: np.ndarray, dp_v: np.ndarray, dm_v: np.ndarray):
        dev = _gpu_dev()
        N_cur = len(dXp)
        Pp = np.empty((N_cur, H), dtype=np.float64)
        Pm = np.empty((N_cur, H), dtype=np.float64)
        Rnp = np.empty((N_cur, H), dtype=np.float64)
        Rnm = np.empty((N_cur, H), dtype=np.float64)
        M_t = torch.from_numpy(np.ascontiguousarray(M_use)).to(dev, dtype=torch.float64)  # (H, 128, 127)
        I_H = torch.eye(H, dtype=torch.float64, device=dev)
        for s in range(0, N_cur, 2048):
            e = min(N_cur, s + 2048)
            dXp_t = torch.from_numpy(np.ascontiguousarray(dXp[s:e])).to(dev, dtype=torch.float64)
            dXm_t = torch.from_numpy(np.ascontiguousarray(dXm[s:e])).to(dev, dtype=torch.float64)
            dp_t = torch.from_numpy(np.ascontiguousarray(dp_v[s:e])).to(dev, dtype=torch.float64)
            dm_t = torch.from_numpy(np.ascontiguousarray(dm_v[s:e])).to(dev, dtype=torch.float64)
            Rp = torch.einsum("hij,bj->bih", M_t, dXp_t)  # (bs, 128, 24)
            Rm = torch.einsum("hij,bj->bih", M_t, dXm_t)
            Qp, Tp = torch.linalg.qr(Rp, mode="reduced")
            rhs_p = torch.bmm(Qp.transpose(1, 2), dp_t.unsqueeze(2))
            Pp[s:e] = torch.linalg.solve_triangular(Tp, rhs_p, upper=True).squeeze(2).cpu().numpy()
            Tp_inv = torch.linalg.solve_triangular(Tp, I_H.expand(e - s, H, H), upper=True)
            Rnp[s:e] = torch.linalg.norm(Tp_inv, dim=2).cpu().numpy()

            Qm, Tm = torch.linalg.qr(Rm, mode="reduced")
            rhs_m = torch.bmm(Qm.transpose(1, 2), dm_t.unsqueeze(2))
            Pm[s:e] = torch.linalg.solve_triangular(Tm, rhs_m, upper=True).squeeze(2).cpu().numpy()
            Tm_inv = torch.linalg.solve_triangular(Tm, I_H.expand(e - s, H, H), upper=True)
            Rnm[s:e] = torch.linalg.norm(Tm_inv, dim=2).cpu().numpy()
        return Pp, Pm, Rnp, Rnm

    dXp_qk = Xp_qk - Y_qk
    dXm_qk = Xm_qk - Y_qk
    Pi_pos, Pi_neg, Rn_pos, Rn_neg = _readout_probs(M_stack_init, dXp_qk, dXm_qk, dp_all, dm_all)

    # Zero-Query Alternating 2-step Full-128-Dim Linear M_OV Refit (P-34 Step 2D!)
    M_stack = M_stack_init.copy()
    for _ref_it in range(2):
        M_stack = _refit_M_ov_full128_linear(
            np.vstack([dp_all, dm_all]),
            np.vstack([dXp_qk, dXm_qk]),
            np.vstack([Pi_pos, Pi_neg]),
            M_stack,
            r=r,
        )
        Pi_pos, Pi_neg, Rn_pos, Rn_neg = _readout_probs(M_stack, dXp_qk, dXm_qk, dp_all, dm_all)

    ov_delta = float(np.linalg.norm(M_stack - M_stack_init) / np.linalg.norm(M_stack_init))
    if ov_delta > 0.15:
        # Pure black-box guard: when std(pi_h) << 1 (e.g. small-init uniform softmax p~0.5),
        # ridge-regularized joint M_OV refit shrinks individual heads; preserve Stage-1B M_OV!
        M_stack = M_stack_init.copy()
        Pi_pos, Pi_neg, Rn_pos, Rn_neg = _readout_probs(M_stack, dXp_qk, dXm_qk, dp_all, dm_all)
    O_full, V_p = factor_ov_full128_balanced(M_stack, r=r)
    del dp_all, dm_all, dXp_qk, dXm_qk

    Y_aug_qk = np.column_stack([Y_qk, np.ones(N_qk)])
    M1_list, fit_rels = [], []
    for h_i in range(H):
        pp, pm = Pi_pos[:, h_i], Pi_neg[:, h_i]
        valid = (pp > 0.012) & (pp < 0.988) & (pm > 0.012) & (pm < 0.988)
        iv = np.where(valid)[0]
        if len(iv) < 8000:
            valid = (pp > 0.003) & (pp < 0.997) & (pm > 0.003) & (pm < 0.997)
            iv = np.where(valid)[0]
        pp_v, pm_v = pp[iv], pm[iv]
        dlogit = (np.log(pp_v / (1.0 - pp_v)) - np.log(pm_v / (1.0 - pm_v))) / cscale_qk[iv]
        var_v = ((Rn_pos[iv, h_i] / (pp_v * (1.0 - pp_v))) ** 2 + (Rn_neg[iv, h_i] / (pm_v * (1.0 - pm_v))) ** 2) / (cscale_qk[iv] ** 2)
        w_v = np.minimum(1.0 / np.sqrt(np.maximum(var_v, 1e-12)), 1e9)
        w_v = np.minimum(w_v, float(np.percentile(w_v, 95)))
        M1_h, rel_h = _fit_rank_r_lbfgs(Y_aug_qk[iv], U_qk[iv], dlogit, w_v, r, ridge=1e-8, max_iters=340)
        M1_list.append(M1_h)
        fit_rels.append(rel_h)

    if verbose:
        print(f"    [Stage 1C-P1] {time.perf_counter()-t1c:.1f}s | OV_refit_delta={ov_delta:.4f} | P1 M1 fit_rel med={np.median(fit_rels):.4f} max={np.max(fit_rels):.4f}")

    # Black-Box True-Matched-Logit Pass 2 on top-8 highest fit_rel heads (breaks L0H3 saturation!)
    worst_bb = np.argsort(fit_rels)[::-1][:8]
    N_tgt_each = 1600
    Y_tg_l, Xp_tg_l, Xm_tg_l, dX_tg_l = [], [], [], []
    for h_i in worst_bb:
        # Find Pass-1 unsaturated anchors (y, x_0, pi_0) where logit(pi_0) = s_1(y, x_0) - s_0(y, y) is KNOWN!
        pp, pm = Pi_pos[:, h_i], Pi_neg[:, h_i]
        idx_p = np.where((pp > 0.003) & (pp < 0.997))[0]
        idx_m = np.where((pm > 0.003) & (pm < 0.997))[0]
        Y_anc_h = np.vstack([Y_qk[idx_p], Y_qk[idx_m]])
        X0_anc_h = np.vstack([Xp_qk[idx_p], Xm_qk[idx_m]])
        pi0_anc_h = np.concatenate([pp[idx_p], pm[idx_m]])
        if len(Y_anc_h) == 0:
            continue
        ell0_h = np.log(pi0_anc_h / (1.0 - pi0_anc_h))
        # Sample N_tgt_each anchors (with replacement if fewer available)
        sel = rng.choice(len(Y_anc_h), size=N_tgt_each, replace=(len(Y_anc_h) < N_tgt_each))
        Yb = Y_anc_h[sel]
        X0b = X0_anc_h[sel]
        ell0b = ell0_h[sel]
        gk = np.column_stack([Yb, np.ones(N_tgt_each)]) @ M1_list[h_i]  # (N_tgt_each, 127)
        gk_norm = np.maximum(np.linalg.norm(gk, axis=1, keepdims=True), 1e-12)
        gk_hat = gk / gk_norm
        # True iso-logit projection: dot(base_x, gk_hat) = dot(X0, gk_hat) - ell0 / ||gk|| -> s_1(y, base_x) == s_0(y, y)!
        raw_proj = np.sum(X0b * gk_hat, axis=1, keepdims=True) - (ell0b[:, None] / gk_norm)
        max_proj = 0.90 * math.sqrt(d)
        proj_clamped = np.clip(raw_proj, -max_proj, max_proj)
        v_orth = rng.standard_normal((N_tgt_each, p))
        v_orth -= np.sum(v_orth * gk_hat, axis=1, keepdims=True) * gk_hat
        v_orth /= np.maximum(np.linalg.norm(v_orth, axis=1, keepdims=True), 1e-12)
        rem_rad = np.sqrt(np.maximum(float(d) - proj_clamped * proj_clamped, 1.0))
        base_x = proj_clamped * gk_hat + rem_rad * v_orth
        u_r = rng.standard_normal((N_tgt_each, p))
        u_r -= (np.sum(u_r * base_x, axis=1, keepdims=True) / float(d)) * base_x
        u_r *= math.sqrt(d) / np.linalg.norm(u_r, axis=1, keepdims=True)
        # Half ultra-tight a=0.06, half moderate a=0.14
        a_vec = np.where(np.arange(N_tgt_each) < N_tgt_each // 2, 0.06, 0.14)[:, None]
        st_a = 1.0 / np.sqrt(1.0 + a_vec * a_vec)
        Xp_b = st_a * (base_x + a_vec * u_r)
        Xm_b = st_a * (base_x - a_vec * u_r)
        Y_tg_l.append(Yb); Xp_tg_l.append(Xp_b); Xm_tg_l.append(Xm_b); dX_tg_l.append(Xp_b - Xm_b)

    Y_tg = np.vstack(Y_tg_l)
    Xp_tg = np.vstack(Xp_tg_l)
    Xm_tg = np.vstack(Xm_tg_l)
    dX_tg = np.vstack(dX_tg_l)
    N_tgt = len(Y_tg)
    dp_tg = np.empty((N_tgt, d), dtype=np.float64)
    dm_tg = np.empty((N_tgt, d), dtype=np.float64)
    for s in range(0, N_tgt, 1000):
        e = min(N_tgt, s + 1000)
        Yb, Xpb, Xmb = Y_tg[s:e], Xp_tg[s:e], Xm_tg[s:e]
        Gp = helper.eval_G0_n2_pos1(Xpb, Yb, etas_q2)
        Gm = helper.eval_G0_n2_pos1(Xmb, Yb, etas_q2)
        G1 = helper.eval_G0_n1(Yb, etas_q2)
        dp_tg[s:e] = Gp - G1
        dm_tg[s:e] = Gm - G1
    Pi_tp, Pi_tm, Rn_tp, Rn_tm = _readout_probs(M_stack, Xp_tg - Y_tg, Xm_tg - Y_tg, dp_tg, dm_tg)
    del dp_tg, dm_tg

    Y_aug_all = np.vstack([Y_aug_qk, np.column_stack([Y_tg, np.ones(N_tgt)])])
    dX_all = np.vstack([Xp_qk - Xm_qk, dX_tg])
    Pi_p_all = np.vstack([Pi_pos, Pi_tp])
    Pi_m_all = np.vstack([Pi_neg, Pi_tm])
    Rn_p_all = np.vstack([Rn_pos, Rn_tp])
    Rn_m_all = np.vstack([Rn_neg, Rn_tm])

    M1_boost = []
    fit_rels_post = []
    for h_i in range(H):
        pp, pm = Pi_p_all[:, h_i], Pi_m_all[:, h_i]
        valid = (pp > 0.012) & (pp < 0.988) & (pm > 0.012) & (pm < 0.988)
        iv = np.where(valid)[0]
        if len(iv) < 8000:
            valid = (pp > 0.003) & (pp < 0.997) & (pm > 0.003) & (pm < 0.997)
            iv = np.where(valid)[0]
        pp_v, pm_v = pp[iv], pm[iv]
        dlogit = np.log(pp_v / (1.0 - pp_v)) - np.log(pm_v / (1.0 - pm_v))
        var_v = (Rn_p_all[iv, h_i] / (pp_v * (1.0 - pp_v))) ** 2 + (Rn_m_all[iv, h_i] / (pm_v * (1.0 - pm_v))) ** 2
        w_v = 1.0 / np.sqrt(np.maximum(var_v, 1e-12))
        w_v = np.minimum(w_v, float(np.percentile(w_v, 95)))
        M1_h, rel_h = _fit_rank_r_lbfgs(
            Y_aug_all[iv], dX_all[iv], dlogit, w_v, r, ridge=1e-8, max_iters=380, init_M=M1_list[h_i]
        )
        M1_boost.append(M1_h)
        fit_rels_post.append(rel_h)
    M1_all = np.stack(M1_boost, axis=0)
    if verbose:
        print(
            f"  [Stage 1C] {time.perf_counter()-t1c:.1f}s | OV_refit_delta={ov_delta:.4f} | "
            f"M1 fit_rel med={np.median(fit_rels_post):.4f} max={np.max(fit_rels_post):.4f} (worst_bb={worst_bb.tolist()})"
        )

    # --- Step 1D: Multi-Copy Prefix Amplification (S/M q=2, L matched q=1 eta=64 + Tight Chords!) ---
    t1d = time.perf_counter()
    templates = [
        ("S", 1,   (1, 2, 3, 5, 10, 20), 420, (180, 140, 100), 0.22, 0.08, 16),
        ("M", 32,  (63, 127, 255),       300, (100, 100, 100), 0.22, 0.08, 8),
        ("L", 192, (383, 767, 1343),     210, (70,  70,  70),  0.22, 0.08, 2),
    ]
    mc_data: Dict[str, Dict[str, np.ndarray]] = {}
    for name, K_x, pos_list, N_t, (n_ant, n_med, n_tig), a_med, a_tig, chk in templates:
        ts = time.perf_counter()
        assert n_ant + n_med + n_tig == N_t
        Yt = rng.standard_normal((N_t, p))
        Yt *= math.sqrt(d) / np.linalg.norm(Yt, axis=1, keepdims=True)
        Ut = rng.standard_normal((N_t, p))
        Ut[n_ant:] -= (np.sum(Ut[n_ant:] * Yt[n_ant:], axis=1, keepdims=True) / float(d)) * Yt[n_ant:]
        Ut *= math.sqrt(d) / np.linalg.norm(Ut, axis=1, keepdims=True)
        X1t = np.empty((N_t, p), dtype=np.float64)
        X2t = np.empty((N_t, p), dtype=np.float64)
        X1t[:n_ant], X2t[:n_ant] = Ut[:n_ant], -Ut[:n_ant]
        if n_med > 0:
            sc_m = 1.0 / math.sqrt(1.0 + a_med * a_med)
            slm = slice(n_ant, n_ant + n_med)
            X1t[slm] = sc_m * (Yt[slm] + a_med * Ut[slm])
            X2t[slm] = sc_m * (Yt[slm] - a_med * Ut[slm])
        if n_tig > 0:
            sc_t = 1.0 / math.sqrt(1.0 + a_tig * a_tig)
            slt = slice(n_ant + n_med, N_t)
            X1t[slt] = sc_t * (Yt[slt] + a_tig * Ut[slt])
            X2t[slt] = sc_t * (Yt[slt] - a_tig * Ut[slt])

        # Matched eta=etas_q2[-1] baseline for Template L so O(1/eta) G_1 cancels identically in 2x less time!
        etas_use = (float(etas_q2[-1]),) if name == "L" else etas_q2
        G1t = helper.eval_G0_n1(Yt, etas_use)
        G1_x = helper.eval_G0_multicopy_pos(X1t, Yt, K_x, pos_list, etas_use, chunk_seqs=chk)
        G2_x = helper.eval_G0_multicopy_pos(X2t, Yt, K_x, pos_list, etas_use, chunk_seqs=chk)

        Pi1 = np.empty((N_t, len(pos_list), H), dtype=np.float64)
        Pi2 = np.empty((N_t, len(pos_list), H), dtype=np.float64)
        Rn1 = np.empty((N_t, H), dtype=np.float64)
        Rn2 = np.empty((N_t, H), dtype=np.float64)
        R1 = np.einsum("hij,bj->bih", M_stack, X1t - Yt)  # (N_t, 128, 24), NO radial projection!
        R2 = np.einsum("hij,bj->bih", M_stack, X2t - Yt)
        for bi in range(N_t):
            Q1, T1 = np.linalg.qr(R1[bi], mode="reduced")
            Rn1[bi] = np.linalg.norm(np.linalg.inv(T1), axis=1)
            Q2, T2 = np.linalg.qr(R2[bi], mode="reduced")
            Rn2[bi] = np.linalg.norm(np.linalg.inv(T2), axis=1)
            for li in range(len(pos_list)):
                Pi1[bi, li] = np.linalg.solve(T1, Q1.T @ (G1_x[bi, li] - G1t[bi]))
                Pi2[bi, li] = np.linalg.solve(T2, Q2.T @ (G2_x[bi, li] - G1t[bi]))
        mc_data[name] = {"Y": Yt, "X1": X1t, "X2": X2t, "Pi1": Pi1, "Pi2": Pi2, "Rn1": Rn1, "Rn2": Rn2}
        if verbose:
            ok_last = float(np.mean((Pi1[:, -1, :] > 0.012) & (Pi1[:, -1, :] < 0.988) & (Pi2[:, -1, :] > 0.012) & (Pi2[:, -1, :] < 0.988)))
            print(f"    Template {name} (K_x={K_x:3d}, n={max(pos_list)+1:4d}, N={N_t}, q={len(etas_use)}): {time.perf_counter()-ts:.1f}s | last-pos usable={100*ok_last:.1f}%")

    # Fit Two-Stage Sequential Multi-Copy LSE RoPE + Canonical rotate_half Factorization (12-worker parallel!)
    t_fit = time.perf_counter()
    trig = {}
    for name, K_x, pos_list, *_ in templates:
        for pos in pos_list:
            lx = np.arange(pos - K_x + 1, pos + 1, dtype=np.float64)
            ly = np.arange(0, pos - K_x + 1, dtype=np.float64)
            trig[(name, pos)] = (
                np.cos(np.outer(lx, angles)), np.sin(np.outer(lx, angles)),
                np.cos(np.outer(ly, angles)), np.sin(np.outer(ly, angles)),
            )

    idx_sub1 = np.linspace(0, len(Y_qk) - 1, 2000, dtype=np.int64)
    Y_sub1_aug = np.column_stack([Y_qk[idx_sub1], np.ones(len(idx_sub1))])
    Xp_sub1, Xm_sub1, Y_sub1 = Xp_qk[idx_sub1], Xm_qk[idx_sub1], Y_qk[idx_sub1]
    c1_x, s1_x = np.cos(np.outer([1.0], angles)), np.sin(np.outer([1.0], angles))
    c1_y, s1_y = np.cos(np.outer([0.0], angles)), np.sin(np.outer([0.0], angles))

    Q_fac = np.empty((H, r, p), dtype=np.float64)
    bq_fac = np.empty((H, r), dtype=np.float64)
    K_fac = np.empty((H, r, p), dtype=np.float64)
    bk_fac = np.empty((H, r), dtype=np.float64)

    worker_jobs = []
    for j in range(H):
        U32, s32, V32 = np.linalg.svd(M1_all[j], full_matrices=False)
        U32, s32, V32 = U32[:, :r].copy(), s32[:r].copy(), V32[:r, :].copy()

        groups_by_tpl: Dict[str, List[Dict[str, object]]] = {"S": [], "M": [], "L": []}
        single_by_tpl: Dict[str, List[Dict[str, object]]] = {"lag1": [], "S": [], "M": [], "L": []}
        for nm, K_x, pos_list, *_ in templates:
            md = mc_data[nm]
            U_iso = np.column_stack([md["Y"], np.ones(len(md["Y"]))]) @ U32
            V1_iso, V2_iso, Vy_iso = md["X1"] @ V32.T, md["X2"] @ V32.T, md["Y"] @ V32.T
            for li, pos in enumerate(pos_list):
                cx, sx, cy, sy = trig[(nm, pos)]
                p1, p2, r1, r2 = md["Pi1"][:, li, j], md["Pi2"][:, li, j], md["Rn1"][:, j], md["Rn2"][:, j]
                p_lo = 0.006 if nm == "L" else 0.012
                iv = np.where((p1 > p_lo) & (p1 < 1.0 - p_lo) & (p2 > p_lo) & (p2 < 1.0 - p_lo))[0]
                if len(iv) > 0:
                    dl = np.log(p1[iv] / (1.0 - p1[iv])) - np.log(p2[iv] / (1.0 - p2[iv]))
                    var = (r1[iv] / (p1[iv] * (1.0 - p1[iv]))) ** 2 + (r2[iv] / (p2[iv] * (1.0 - p2[iv]))) ** 2
                    w2 = 1.0 / np.maximum(var, 1e-12)
                    w2 = np.minimum(w2, float(np.percentile(w2, 95)) if len(w2) > 5 else 1e6)
                    groups_by_tpl[nm].append({
                        "U": U_iso[iv], "V1": V1_iso[iv], "V2": V2_iso[iv],
                        "target": dl, "w2": w2, "cos_tab": cx, "sin_tab": sx,
                    })
                for px_a, Vx_i, rx_a in ((p1, V1_iso, r1), (p2, V2_iso, r2)):
                    ivs = np.where((px_a > p_lo) & (px_a < 1.0 - p_lo))[0]
                    if len(ivs) > 0:
                        lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                        w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                        w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                        if nm == "L" and len(ivs) > 100:
                            top = np.argsort(-w2s)[:100]
                            ivs, lg, w2s = ivs[top], lg[top], w2s[top]
                        single_by_tpl[nm].append({
                            "U": U_iso[ivs], "Vx": Vx_i[ivs], "Vy": Vy_iso[ivs],
                            "target": lg, "w2": w2s, "cos_x": cx, "sin_x": sx, "cos_y": cy, "sin_y": sy,
                        })

        U_s1 = Y_sub1_aug @ U32
        V1_s1, V2_s1, Vy_s1 = Xp_sub1 @ V32.T, Xm_sub1 @ V32.T, Y_sub1 @ V32.T
        for px_a, Vx_i, rx_a in ((Pi_pos[idx_sub1, j], V1_s1, Rn_pos[idx_sub1, j]),
                                 (Pi_neg[idx_sub1, j], V2_s1, Rn_neg[idx_sub1, j])):
            ivs = np.where((px_a > 0.015) & (px_a < 0.985))[0]
            if len(ivs) > 0:
                lg = np.log(px_a[ivs] / (1.0 - px_a[ivs]))
                w2s = 1.0 / np.maximum((rx_a[ivs] / (px_a[ivs] * (1.0 - px_a[ivs]))) ** 2, 1e-12)
                w2s = np.minimum(w2s, float(np.percentile(w2s, 95)) if len(w2s) > 5 else 1e6)
                single_by_tpl["lag1"].append({
                    "U": U_s1[ivs], "Vx": Vx_i[ivs], "Vy": Vy_s1[ivs],
                    "target": lg, "w2": w2s, "cos_x": c1_x, "sin_x": s1_x, "cos_y": c1_y, "sin_y": s1_y,
                })

        worker_jobs.append((j, U32, s32, V32, groups_by_tpl, single_by_tpl, angles, seed + 800 + j, (j == 0), r, ridge_c3, ridge_bq_f3))

    mp_ctx = multiprocessing.get_context("spawn")
    import os
    _mw = min(4, int(os.environ.get('P5_POOL_WORKERS', '4')))
    with ProcessPoolExecutor(max_workers=_mw, mp_context=mp_ctx) as ex:
        for j, Qh, bqh, Kh, bkh in ex.map(_lse_worker_head, worker_jobs):
            Q_fac[j], bq_fac[j], K_fac[j], bk_fac[j] = Qh, bqh, Kh, bkh

    if verbose:
        print(f"  [Stage 1D] {time.perf_counter()-t1d:.1f}s (LSE fit {time.perf_counter()-t_fit:.1f}s) | 24/24 full-128d rotate_half heads factorized")

    return {
        "M_stack_full": M_stack,      # (24, 128, 127)
        "M_stack_init": M_stack_init, # (24, 128, 127) before zero-query linear refit (for Suite D!)
        "O_full": O_full,             # (24, 32, 128)
        "V_p": V_p,                   # (24, 32, 127)
        "M1_all": M1_all,             # (24, 128, 127)
        "M1_pass1": np.stack(M1_list, axis=0),  # before True-Matched-Logit Pass 2 (for Suite D!)
        "Q_p": Q_fac,                 # (24, 32, 127)
        "bq": bq_fac,                 # (24, 32)
        "K_p": K_fac,                 # (24, 32, 127)
        "bk": bk_fac,                 # (24, 32)
        "meta": {
            "sv_gap": sv_gap,
            "min_svt_energy": float(min(found_e)),
            "ov_refit_delta": ov_delta,
            "m1_fit_rel_med": float(np.median(fit_rels_post)),
            "m1_fit_rel_max": float(np.max(fit_rels_post)),
            "worst_bb_pass1": worst_bb.tolist(),
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(helper.oracle.calls - calls_start),
            "oracle_tokens": int(helper.oracle.tokens_queried - toks_start),
        },
    }
