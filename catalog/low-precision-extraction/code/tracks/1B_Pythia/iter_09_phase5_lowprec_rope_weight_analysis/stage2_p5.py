"""Stage 2 (Phase-4 Strict-L3): Full-128-Dim Pre-Final-LN 3,072-Neuron GELU FFN Recovery
(GPU FP64 R1SP + Functional Residual Deflation + 78d W_rest Lift + GPU Full-128d G_0 Polish
 & Black-Box Residual Neuron Birth / Anti-Parallel Pair Unmixing).

Key Phase-4 Breakthroughs over Phase-3 (`iter_07`):
  1. Direct Full-128-Dim J_1 (NO Final-LN radial projection -> ZERO I_rect mode, ALL 128 output
     dimensions of a_j observed directly in Step 2A, completely eliminating Step 2D-2 A_S lift!).
  2. High-Threshold GPU FP64 R1SP (`tau_dedup = 0.965` vs Phase-3 `0.86`) + Functional-Space
     Residual Deflation (`Y_res = Y - J_hat_clean(z)` instead of matrix-space projection Q_cl),
     preventing false deduplication/shadowing of Layer-3 anti-parallel near-cancelling pairs
     (e.g. L3#324/#357 at ov=0.9027 and the Layer-3 opposite-input cluster at ov=0.80..0.89).
  3. RTX 4090 GPU `torch.float64` Full-128-Dim G_0 L-BFGS Polish (`N_off = 48,000`, q=2 (48,96)
     at 7.8e-5 FP32 floor) + 100% Black-Box Residual Neuron Birth / Duplicate Replacement:
     any missing neuron or unsplit pair leaves a concentrated >1000x-SNR bump in R(z), which is
     extracted by residual SVD + GPU 1-neuron GELU fit and jointly refined to ~1e-4 G_0 floor.

Strictly zero ground-truth leakage; online queries strictly audited native IEEE-754 FP32;
offline solving IEEE-754 FP64 (NumPy + PyTorch CUDA FP64, zero SciPy).
"""

from __future__ import annotations

import gc
import math
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import torch

from prefln_oracle_helper_p5 import (
    D_FULL,
    INV_SQRT2,
    INV_SQRT2PI,
    M_TOT,
    P_CENT,
    PreFLNOracleHelper,
    extrapolator_weights,
    gelu_and_prime_fp64,
    gelu_even_psi_fp64,
    gelu_prime_and_d2_fp64,
)


def _gpu_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- GPU FP64 Pre-Allocated Fixed-Q R1SP + Exact SVD-Free Schur-GN ---------------- #

def _householder_tangent_basis(u: np.ndarray) -> np.ndarray:
    d = len(u)
    v = u.copy()
    v[0] += 1.0 if u[0] >= 0.0 else -1.0
    nv2 = float(v @ v)
    if nv2 < 1e-30:
        return np.eye(d, dtype=np.float64)[:, 1:]
    T = -(2.0 / nv2) * np.outer(v, v[1:])
    T[1:, :] += np.eye(d - 1, dtype=np.float64)
    return T


def _schur_gn_r1_gpu(
    u0_t: torch.Tensor,      # (d_out,) float64 on device
    B_md_k: torch.Tensor,    # (m_sub * d_out, k)
    B_d: torch.Tensor,       # (d_out, m_sub * k)
    m_sub: int,
    d_out: int,
    k: int,
    I_dm1: torch.Tensor,
    *,
    max_iters: int = 8,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact SVD-Free Schur-Gram Gauss-Newton for r=1 on GPU FP64."""
    u = u0_t / torch.clamp(torch.linalg.norm(u0_t), min=1e-30)

    def eval_u(uv: torch.Tensor):
        M = (uv @ B_d).view(m_sub, k).T  # (k, m_sub)
        G = M @ M.T                       # (k, k)
        evals, evecs = torch.linalg.eigh(G)
        return M, evals.flip(0), evecs.flip(1)

    M, s2, U_m = eval_u(u)
    s1_sq = float(s2[0].item())
    lam = 1e-8

    for _ in range(max_iters):
        s1 = math.sqrt(max(s1_sq, 1e-16))
        l1 = U_m[:, 0]
        w1 = s1 * l1
        U_perp = U_m[:, 1:]
        d_perp = torch.clamp(1.0 - s2[1:], min=1e-6)

        # Householder tangent basis on device
        v = u.clone()
        v[0] = v[0] + (1.0 if float(u[0].item()) >= 0.0 else -1.0)
        nv2 = float((v @ v).item())
        if nv2 < 1e-30:
            T_u = torch.eye(d_out, dtype=torch.float64, device=u.device)[:, 1:]
        else:
            T_u = -(2.0 / nv2) * torch.outer(v, v[1:])
            T_u[1:, :] = T_u[1:, :] + I_dm1

        Bw1 = (B_md_k @ w1).view(m_sub, d_out)
        C1 = Bw1 @ T_u
        Y1 = M @ C1
        Z_p = U_perp.T @ Y1

        H_schur = s1_sq * I_dm1 - (C1.T @ C1) - (Z_p.T * (1.0 / d_perp).unsqueeze(0)) @ Z_p
        b_schur = -s1 * (Y1.T @ l1)
        if float(torch.linalg.norm(b_schur).item()) < 1e-10:
            break

        H_sym = 0.5 * (H_schur + H_schur.T)
        accepted = False
        for _try in range(4):
            try:
                xi = torch.linalg.solve(H_sym + lam * I_dm1, -b_schur)
            except RuntimeError:
                lam = max(lam * 10.0, 1e-6)
                continue
            sn = float(torch.linalg.norm(xi).item())
            if sn > 0.5:
                xi = xi * (0.5 / sn)
            alpha = 1.0
            for _bt in range(3):
                uc = u + alpha * (T_u @ xi)
                uc = uc / torch.clamp(torch.linalg.norm(uc), min=1e-30)
                Mc, s2c, Uc = eval_u(uc)
                s2c0 = float(s2c[0].item())
                if s2c0 > s1_sq + 1e-13:
                    imp = s2c0 - s1_sq
                    u, M, s2, U_m, s1_sq = uc, Mc, s2c, Uc, s2c0
                    lam = max(lam * 0.25, 1e-9)
                    accepted = True
                    if imp < 1e-10:
                        return u.cpu().numpy(), U_m[:, 0].cpu().numpy(), math.sqrt(max(s1_sq, 0.0))
                    break
                alpha *= 0.5
            if accepted:
                break
            lam = max(lam * 10.0, 1e-6)
        if not accepted:
            break

    return u.cpu().numpy(), U_m[:, 0].cpu().numpy(), math.sqrt(max(s1_sq, 0.0))


@torch.no_grad()
def fixed_q_r1sp_gpu(
    Q_np: np.ndarray,
    d_out: int,
    k_in: int,
    *,
    max_units: int = M_TOT,
    max_rounds: int = 240,
    batch_size: int = 192,
    tau_accept: float = 0.980,
    tau_dedup: float = 0.965,
    seed: int = 42,
    time_budget_sec: float = 180.0,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GPU FP64 Fixed-Q r=1 R1SP + Exact Schur-GN (NO I_rect mode; high tau_dedup preserves pairs!)."""
    dev = _gpu_device()
    t_start = time.perf_counter()
    m_sub = Q_np.shape[1]
    B_flat = torch.from_numpy(np.ascontiguousarray(Q_np.T)).to(dev, dtype=torch.float64)  # (m_sub, d_out*k_in)
    B = B_flat.view(m_sub, d_out, k_in)
    B_md_k = B.reshape(m_sub * d_out, k_in).contiguous()
    B_d = B.permute(1, 0, 2).reshape(d_out, m_sub * k_in).contiguous()
    I_dm1 = torch.eye(d_out - 1, dtype=torch.float64, device=dev)

    Z_buf = torch.empty((m_sub, min(m_sub, max_units + 8)), dtype=torch.float64, device=dev)
    n_z = 0
    U_buf = np.empty((max_units, d_out), dtype=np.float64)
    W_buf = np.empty((max_units, k_in), dtype=np.float64)
    S_buf = np.empty(max_units, dtype=np.float64)
    n_found = 0

    rng = np.random.default_rng(seed)

    def try_add(u_init_t: torch.Tensor) -> bool:
        nonlocal n_z, n_found
        u_ref, w_ref, s_ref = _schur_gn_r1_gpu(u_init_t, B_md_k, B_d, m_sub, d_out, k_in, I_dm1, max_iters=8)
        if s_ref < tau_accept:
            return False
        if n_found > 0:
            ov = np.abs(U_buf[:n_found] @ u_ref) * np.abs(W_buf[:n_found] @ w_ref)
            if float(np.max(ov)) >= tau_dedup:
                return False
        U_buf[n_found] = u_ref
        W_buf[n_found] = w_ref
        S_buf[n_found] = s_ref
        n_found += 1
        if n_z < Z_buf.shape[1]:
            uw = torch.from_numpy(np.outer(u_ref, w_ref).ravel()).to(dev, dtype=torch.float64)
            c_vec = B_flat @ uw
            if n_z > 0:
                Zv = Z_buf[:, :n_z]
                c_vec = c_vec - Zv @ (Zv.T @ c_vec)
                c_vec = c_vec - Zv @ (Zv.T @ c_vec)
            nc = float(torch.linalg.norm(c_vec).item())
            if nc > 1e-8:
                Z_buf[:, n_z] = c_vec / nc
                n_z += 1
        return True

    stale_rounds = 0
    for rnd in range(max_rounds):
        if n_found >= max_units or (time.perf_counter() - t_start) > time_budget_sec:
            break
        b = batch_size
        C = torch.from_numpy(rng.normal(size=(b, m_sub))).to(dev, dtype=torch.float64)
        if n_z > 0:
            Zv = Z_buf[:, :n_z]
            C = C - (C @ Zv) @ Zv.T
        C = C / torch.clamp(torch.linalg.norm(C, dim=1, keepdim=True), min=1e-12)
        n_rep = torch.linspace(0, 14, b, device=dev).long()
        T_ap = 20

        v_p = torch.from_numpy(rng.normal(size=(b, k_in))).to(dev, dtype=torch.float64)
        v_p = v_p / torch.clamp(torch.linalg.norm(v_p, dim=1, keepdim=True), min=1e-12)
        for t in range(T_ap):
            X = (C @ B_flat).view(b, d_out, k_in)
            for _pi in range(2):
                u_p = torch.bmm(X, v_p.unsqueeze(2)).squeeze(2)
                u_p = u_p / torch.clamp(torch.linalg.norm(u_p, dim=1, keepdim=True), min=1e-12)
                v_p = torch.bmm(X.transpose(1, 2), u_p.unsqueeze(2)).squeeze(2)
                sig_p = torch.linalg.norm(v_p, dim=1, keepdim=True)
                v_p = v_p / torch.clamp(sig_p, min=1e-12)
            Y1 = (sig_p.unsqueeze(2) * u_p.unsqueeze(2) * v_p.unsqueeze(1)).reshape(b, d_out * k_in)
            C = Y1 @ B_flat.T
            if n_z > 0:
                mask = t < n_rep
                if bool(mask.any().item()):
                    Cr = C[mask]
                    Zv = Z_buf[:, :n_z]
                    C[mask] = Cr - (Cr @ Zv) @ Zv.T
            C = C / torch.clamp(torch.linalg.norm(C, dim=1, keepdim=True), min=1e-12)

        X = (C @ B_flat).view(b, d_out, k_in)
        u_p = torch.bmm(X, v_p.unsqueeze(2)).squeeze(2)
        u_p = u_p / torch.clamp(torch.linalg.norm(u_p, dim=1, keepdim=True), min=1e-12)
        v_p = torch.bmm(X.transpose(1, 2), u_p.unsqueeze(2)).squeeze(2)
        scores = torch.linalg.norm(v_p, dim=1).cpu().numpy()
        v_p_np = (v_p / torch.clamp(torch.linalg.norm(v_p, dim=1, keepdim=True), min=1e-12)).cpu().numpy()
        u_p_np = u_p.cpu().numpy()
        order = np.argsort(-scores)
        added = 0
        for idx in order:
            if scores[idx] < tau_accept - 0.16:
                break
            if n_found > 0:
                if float(np.max(np.abs(U_buf[:n_found] @ u_p_np[idx]) * np.abs(W_buf[:n_found] @ v_p_np[idx]))) >= tau_dedup:
                    continue
            if try_add(u_p[idx]):
                added += 1
            if n_found >= max_units or (time.perf_counter() - t_start) > time_budget_sec:
                break

        stale_rounds = 0 if added > 0 else stale_rounds + 1
        if verbose and (rnd % 20 == 0 or stale_rounds >= 5):
            print(f"      R1SP-GPU rnd {rnd:3d}: +{added:3d} (total={n_found:4d}, top={scores[order[0]]:.4f}) | {time.perf_counter()-t_start:.1f}s")
        if stale_rounds >= 7:
            break

    del B_flat, B, B_md_k, B_d, Z_buf, I_dm1
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return U_buf[:n_found].copy(), W_buf[:n_found].copy(), S_buf[:n_found].copy()


# ---------------- Scale-Invariant Marquardt-LM 1D GELU' Ridge Regression ---------------- #

def _fit_1d_gelu_ridge(U_a: np.ndarray, y_sig: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Scale-invariant Marquardt-LM 1D GELU' ridge regression -> (w_S, b, alpha, R^2)."""
    N_a, dc = U_a.shape
    y = y_sig - float(np.mean(y_sig))
    ys = float(np.std(y))
    if ys < 1e-18:
        return np.zeros(dc), 0.0, 0.0, 0.0
    yn = y / ys
    yn2 = float(yn @ yn)

    g1 = (U_a.T @ yn) / float(N_a)
    gn = float(np.linalg.norm(g1))
    if gn < 1e-18:
        return np.zeros(dc), 0.0, 0.0, 0.0
    d_hat = g1 / gn
    proj = U_a @ d_hat

    cands = []
    for rho in (0.12, 0.25, 0.45, 0.75, 1.20):
        for b0 in (-0.8, -0.3, 0.0, 0.3, 0.8):
            gp, _ = gelu_prime_and_d2_fp64(rho * proj + b0)
            gpc = gp - float(np.mean(gp))
            den = float(gpc @ gpc)
            if den < 1e-18:
                continue
            al = float(gpc @ yn) / den
            res = yn - al * gpc
            r2 = 1.0 - float(res @ res) / yn2
            cands.append((r2, rho, b0, al))
    if not cands:
        return np.zeros(dc), 0.0, 0.0, 0.0
    cands.sort(key=lambda x: -x[0])

    starts = [cands[0]]
    for c in cands[1:]:
        if abs(c[2] - cands[0][2]) >= 0.5 or abs(c[1] - cands[0][1]) >= 0.3:
            starts.append(c)
            break

    I_p = np.eye(dc + 3, dtype=np.float64)
    best_out = (np.zeros(dc), 0.0, 0.0, -1.0)
    for _, rho0, b_cur, al_cur in starts:
        w_cur = rho0 * d_hat
        c0_cur = -al_cur * float(np.mean(gelu_prime_and_d2_fp64(U_a @ w_cur + b_cur)[0]))
        lam = 1e-6
        for _ in range(30):
            s = U_a @ w_cur + b_cur
            gp, gpp = gelu_prime_and_d2_fp64(s)
            res = al_cur * gp + c0_cur - yn
            loss = float(res @ res)
            J = np.empty((N_a, dc + 3), dtype=np.float64)
            agpp = al_cur * gpp
            J[:, :dc] = agpp[:, None] * U_a
            J[:, dc] = agpp
            J[:, dc + 1] = gp
            J[:, dc + 2] = 1.0
            H_gn = J.T @ J
            g_gn = J.T @ res
            d_H = np.diag(np.diag(H_gn)) + 1e-8 * I_p
            accepted = False
            converged = False
            for _tr in range(5):
                try:
                    step = -np.linalg.solve(H_gn + lam * d_H, g_gn)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue
                wn = w_cur + step[:dc]
                bn = b_cur + float(step[dc])
                aln = al_cur + float(step[dc + 1])
                c0n = c0_cur + float(step[dc + 2])
                gpn, _ = gelu_prime_and_d2_fp64(U_a @ wn + bn)
                ln = float(np.sum((aln * gpn + c0n - yn) ** 2))
                if ln < loss:
                    w_cur, b_cur, al_cur, c0_cur = wn, bn, aln, c0n
                    lam = max(lam * 0.25, 1e-10)
                    accepted = True
                    if (loss - ln) / max(loss, 1e-30) < 1e-9:
                        converged = True
                    break
                lam *= 10.0
            if not accepted or converged:
                break

        gp_f, _ = gelu_prime_and_d2_fp64(U_a @ w_cur + b_cur)
        r2_f = 1.0 - float(np.sum((al_cur * gp_f + c0_cur - yn) ** 2)) / yn2
        if r2_f > best_out[3]:
            best_out = (w_cur, b_cur, al_cur * ys, r2_f)
        if r2_f > 0.9985:
            break

    return best_out


def _fit_1d_gelu_ridge_chunk(args):
    """Top-level pure-NumPy chunk worker for parallel 1D GELU' ridge regression."""
    U_a, C_chunk = args
    n_c = len(C_chunk)
    dc = U_a.shape[1]
    wS = np.empty((n_c, dc), dtype=np.float64)
    b = np.empty(n_c, dtype=np.float64)
    al = np.empty(n_c, dtype=np.float64)
    r2 = np.empty(n_c, dtype=np.float64)
    for j in range(n_c):
        wS[j], b[j], al[j], r2[j] = _fit_1d_gelu_ridge(U_a, C_chunk[j])
    return wS, b, al, r2


def _fit_1d_gelu_ridge_parallel(U_a: np.ndarray, C_mat: np.ndarray, max_workers: int = 4):
    n = len(C_mat)
    n_chunks = min(max_workers * 2, max(1, n // 64))
    splits = np.array_split(np.arange(n), n_chunks)
    tasks = [(U_a, C_mat[sp].copy()) for sp in splits if len(sp) > 0]
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx) as ex:
        outs = list(ex.map(_fit_1d_gelu_ridge_chunk, tasks))
    return (
        np.vstack([o[0] for o in outs]),
        np.concatenate([o[1] for o in outs]),
        np.concatenate([o[2] for o in outs]),
        np.concatenate([o[3] for o in outs]),
    )


# ---------------- GPU FP64 Full-128-Dim G_0 Polish + Residual Neuron Birth / Splitting ---------------- #

def _torch_gelu_and_prime(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    cdf = 0.5 * (1.0 + torch.erf(x * INV_SQRT2))
    pdf = torch.exp(-0.5 * x * x) * INV_SQRT2PI
    return x * cdf, cdf + x * pdf


@torch.no_grad()
def _gpu_lbfgs_g0_full128(
    W_np: np.ndarray,      # (m, 127)
    b_np: np.ndarray,      # (m,)
    A_np: np.ndarray,      # (m, 128)
    c_np: np.ndarray,      # (128,)
    Z_t: torch.Tensor,     # (N, 127) on GPU
    Y_t: torch.Tensor,     # (N, 128) on GPU
    *,
    max_iters: int = 300,
    m_hist: int = 90,
    chunk: int = 8192,
    verbose: bool = True,
    label: str = "G0-GPU",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Ultra-fast RTX 4090 GPU FP64 L-BFGS polishing (W [m x 127], b [m], A [m x 128], c [128])
    on direct full-128-dim G_0 (NO radial projection!)."""
    dev = Z_t.device
    m, p = W_np.shape
    d = A_np.shape[1]
    N = Z_t.shape[0]
    nW, nb, nA, nc = m * p, m, m * d, d

    rms_w = float(np.sqrt(np.mean(W_np * W_np)))
    rms_a = float(np.sqrt(np.mean(A_np * A_np)))
    s_w = float(np.clip(rms_w / max(rms_a, 1e-6), 1.0, 12.0))
    inv_sw = 1.0 / s_w
    y_norm = float(torch.linalg.norm(Y_t).item())
    inv_Nd = 1.0 / float(N * d)

    def pack(Wm, bv, Am, cv) -> torch.Tensor:
        return torch.cat([(Wm * inv_sw).reshape(-1), (bv * inv_sw).reshape(-1), Am.reshape(-1), cv.reshape(-1)])

    def unpack(th: torch.Tensor):
        o = 0
        Wm = th[o : o + nW].view(m, p) * s_w; o += nW
        bv = th[o : o + nb] * s_w; o += nb
        Am = th[o : o + nA].view(m, d); o += nA
        cv = th[o : o + nc]
        return Wm, bv, Am, cv

    def loss_and_grad(th: torch.Tensor) -> Tuple[float, torch.Tensor]:
        Wm, bv, Am, cv = unpack(th)
        loss = 0.0
        g_Wm = torch.zeros_like(Wm)
        g_bv = torch.zeros_like(bv)
        g_Am = torch.zeros_like(Am)
        g_cv = torch.zeros_like(cv)
        WT = Wm.T
        AT = Am.T
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            Zb = Z_t[s:e]
            Yb = Y_t[s:e]
            pre = Zb @ WT + bv.unsqueeze(0)
            act, gp = _torch_gelu_and_prime(pre)
            res = act @ Am + cv.unsqueeze(0) - Yb
            loss += 0.5 * inv_Nd * float(torch.sum(res * res).item())
            g_raw = inv_Nd * res
            g_cv = g_cv + torch.sum(g_raw, dim=0)
            g_Am = g_Am + act.T @ g_raw
            g_pre = (g_raw @ AT) * gp
            g_bv = g_bv + torch.sum(g_pre, dim=0)
            g_Wm = g_Wm + g_pre.T @ Zb
        grad = torch.cat([(g_Wm * s_w).reshape(-1), (g_bv * s_w).reshape(-1), g_Am.reshape(-1), g_cv.reshape(-1)])
        return loss, grad

    th = pack(
        torch.from_numpy(W_np).to(dev, dtype=torch.float64),
        torch.from_numpy(b_np).to(dev, dtype=torch.float64),
        torch.from_numpy(A_np).to(dev, dtype=torch.float64),
        torch.from_numpy(c_np).to(dev, dtype=torch.float64),
    )
    t0 = time.perf_counter()
    f, g = loss_and_grad(th)
    rel0 = math.sqrt(max(2.0 * f * float(N * d), 0.0)) / max(y_norm, 1e-30)

    s_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []
    rho_list: List[float] = []
    it_done = 0
    for it in range(1, max_iters + 1):
        it_done = it
        gnorm = float(torch.linalg.norm(g).item())
        if gnorm < 1e-12:
            break
        q = g.clone()
        alphas: List[float] = []
        for sv, yv, rho in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            al = rho * float(torch.dot(sv, q).item())
            alphas.append(al)
            q = q - al * yv
        if s_list:
            gam = float(torch.dot(s_list[-1], y_list[-1]).item()) / max(float(torch.dot(y_list[-1], y_list[-1]).item()), 1e-30)
            r_v = gam * q
        else:
            r_v = q / max(gnorm, 1.0)
        for sv, yv, rho, al in zip(s_list, y_list, rho_list, reversed(alphas)):
            r_v = r_v + sv * (al - rho * float(torch.dot(yv, r_v).item()))
        d_vec = -r_v
        dg = float(torch.dot(d_vec, g).item())
        if dg >= 0.0:
            s_list.clear(); y_list.clear(); rho_list.clear()
            d_vec = -g / max(gnorm, 1.0)
            dg = float(torch.dot(d_vec, g).item())
        step = 1.0
        accepted = False
        th_n, f_n, g_n = th, f, g
        for _ in range(14):
            th_c = th + step * d_vec
            f_c, g_c = loss_and_grad(th_c)
            if math.isfinite(f_c) and f_c <= f + 1e-4 * step * dg:
                th_n, f_n, g_n = th_c, f_c, g_c
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        sv = th_n - th
        yv = g_n - g
        sy = float(torch.dot(sv, yv).item())
        rel_imp = abs(f - f_n) / max(abs(f), 1e-30)
        th, f, g = th_n, f_n, g_n
        if sy > 1e-26:
            if len(s_list) >= m_hist:
                s_list.pop(0); y_list.pop(0); rho_list.pop(0)
            s_list.append(sv); y_list.append(yv); rho_list.append(1.0 / sy)
        if verbose and (it == 1 or it % 50 == 0 or it == max_iters):
            rcur = math.sqrt(max(2.0 * f * float(N * d), 0.0)) / max(y_norm, 1e-30)
            print(f"    [{label}] iter {it:3d}/{max_iters} | G0_rel={rcur:.4e} | {time.perf_counter()-t0:.1f}s")
        if it > 25 and rel_imp < 1e-10:
            break

    Wf, bf, Af, cf = unpack(th)
    relf = math.sqrt(max(2.0 * f * float(N * d), 0.0)) / max(y_norm, 1e-30)
    return Wf.cpu().numpy(), bf.cpu().numpy(), Af.cpu().numpy(), cf.cpu().numpy(), rel0, relf, it_done


@torch.no_grad()
def _birth_residual_neurons_gpu(
    Z_t: torch.Tensor,     # (N, 127)
    R_t: torch.Tensor,     # (N, 128) current G_0 residual
    n_birth: int,
    *,
    seed: int = 777,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """100% Black-Box Sequential Residual Neuron Birth on GPU FP64:
    Repeatedly extracts the strongest single GELU neuron (w, b, a) explaining R(z) = Y_ffn - Y_hat
    via residual SVD + Stein/2nd-moment input init + GPU L-BFGS, unmasking missing & anti-parallel pairs!"""
    dev = Z_t.device
    N, p = Z_t.shape
    d = R_t.shape[1]
    rng = np.random.default_rng(seed)
    R_cur = R_t.clone()
    W_new = np.zeros((n_birth, p), dtype=np.float64)
    b_new = np.zeros(n_birth, dtype=np.float64)
    A_new = np.zeros((n_birth, d), dtype=np.float64)

    for k_b in range(n_birth):
        # 1) Top output direction a_hat of current residual R_cur
        # Subtract linear part (const + Z) just for finding nonlinear peak direction!
        G_r = R_cur.T @ R_cur  # (128, 128)
        evals, evecs = torch.linalg.eigh(G_r)
        # Try top-3 output directions + random restarts to pick highest-energy single GELU neuron
        best_gain = -1.0
        best_tuple = None
        for cand_i in range(4):
            if cand_i < 3:
                a_hat = evecs[:, -(cand_i + 1)]
                r_1d = R_cur @ a_hat  # (N,)
                r_c = r_1d - r_1d.mean()
                # Stein 1st + 2nd moment input direction: w ~ E[r_c * z] or top eigvec of E[r_c * (z z^T - I)]
                w1 = (Z_t.T @ r_c) / float(N)
                if float(torch.linalg.norm(w1).item()) > 1e-10:
                    w_init = w1 / torch.linalg.norm(w1) * 0.8
                else:
                    w_init = torch.from_numpy(rng.normal(scale=0.08, size=p)).to(dev, dtype=torch.float64)
                # Also try 2nd-moment direction on cand_i == 2
                if cand_i == 2:
                    # Top eigenvector of Z^T diag(r_c) Z
                    M2 = (Z_t.T * r_c.unsqueeze(0)) @ Z_t / float(N)
                    ev2, ec2 = torch.linalg.eigh(M2)
                    idx_m = 0 if abs(float(ev2[0].item())) > abs(float(ev2[-1].item())) else -1
                    w_init = ec2[:, idx_m] * 0.8
                b_init = 0.0
            else:
                a_hat = evecs[:, -1]
                w_init = torch.from_numpy(rng.normal(scale=0.08, size=p)).to(dev, dtype=torch.float64)
                b_init = float(rng.uniform(-0.4, 0.4))

            # Fast 1-neuron VarPro (a_opt(w, b) = (R_cur^T act) / (act^T act)!) via GPU L-BFGS on (w, b) in R^{128}!
            x_cur = torch.cat([w_init, torch.tensor([b_init], dtype=torch.float64, device=dev)])

            def fg_1n(xb: torch.Tensor):
                wv, bv = xb[:p], xb[p]
                pre = Z_t @ wv + bv
                act, gp = _torch_gelu_and_prime(pre)
                aa = float(torch.dot(act, act).item()) + 1e-10
                rta = R_cur.T @ act  # (128,)
                # Objective to minimize: - ||R^T act||^2 / ||act||^2 (exact max variance explained!)
                val = -float(torch.dot(rta, rta).item()) / aa
                a_opt = rta / aa
                # Exact gradient: d/d(act) [-||R^T act||^2 / ||act||^2] = -2 (R a_opt - ||a_opt||^2 act) / aa * aa?
                # Wait: let g(act) = - (act^T R R^T act) / (act^T act) = -||a_opt||^2 * aa / aa...
                # d(-N/D) = -(2 R rta * D - N * 2 act) / D^2 = -2 (R a_opt - ||a_opt||^2 act) / D ... wait:
                # rta = R^T act, a_opt = rta / D, N/D = rta^T a_opt = ||a_opt||^2 * D
                # d(-N/D)/d(act) = (-2 R rta + 2 (N/D) act) / D = -2 (R a_opt - ||a_opt||^2 act)!!
                g_act = -2.0 * (R_cur @ a_opt - float(torch.dot(a_opt, a_opt).item()) * act)
                g_pre = g_act * gp
                g_w = Z_t.T @ g_pre
                g_b = torch.sum(g_pre).unsqueeze(0)
                return val, torch.cat([g_w, g_b])

            f_c, g_c = fg_1n(x_cur)
            sl_1, yl_1, rl_1 = [], [], []
            for _it in range(45):
                gn = float(torch.linalg.norm(g_c).item())
                if gn < 1e-10:
                    break
                q = g_c.clone()
                als = []
                for sv, yv, rho in zip(reversed(sl_1), reversed(yl_1), reversed(rl_1)):
                    al = rho * float(torch.dot(sv, q).item()); als.append(al); q = q - al * yv
                rv = (float(torch.dot(sl_1[-1], yl_1[-1]).item()) / max(float(torch.dot(yl_1[-1], yl_1[-1]).item()), 1e-30)) * q if sl_1 else q / max(gn, 1.0)
                for sv, yv, rho, al in zip(sl_1, yl_1, rl_1, reversed(als)):
                    rv = rv + sv * (al - rho * float(torch.dot(yv, rv).item()))
                dv = -rv
                dg = float(torch.dot(dv, g_c).item())
                if dg >= 0.0:
                    sl_1.clear(); yl_1.clear(); rl_1.clear(); dv = -g_c / max(gn, 1.0); dg = float(torch.dot(dv, g_c).item())
                st = 1.0
                acc = False
                for _ls in range(10):
                    xn = x_cur + st * dv
                    fn, gn_v = fg_1n(xn)
                    if math.isfinite(fn) and fn <= f_c + 1e-4 * st * dg:
                        acc = True; break
                    st *= 0.5
                if not acc:
                    break
                sv_1, yv_1 = xn - x_cur, gn_v - g_c
                sy_1 = float(torch.dot(sv_1, yv_1).item())
                x_cur, f_c, g_c = xn, fn, gn_v
                if sy_1 > 1e-24:
                    if len(sl_1) >= 15:
                        sl_1.pop(0); yl_1.pop(0); rl_1.pop(0)
                    sl_1.append(sv_1); yl_1.append(yv_1); rl_1.append(1.0 / sy_1)
            gain = -f_c
            if gain > best_gain:
                wv, bv = x_cur[:p], x_cur[p]
                act, _ = _torch_gelu_and_prime(Z_t @ wv + bv)
                a_opt = (R_cur.T @ act) / (float(torch.dot(act, act).item()) + 1e-10)
                best_gain = gain
                best_tuple = (wv.clone(), float(bv.item()), a_opt.clone(), act.clone())

        wv, bv_f, a_opt, act = best_tuple
        W_new[k_b] = wv.cpu().numpy()
        b_new[k_b] = bv_f
        A_new[k_b] = a_opt.cpu().numpy()
        R_cur = R_cur - torch.outer(act, a_opt)
        if verbose and (k_b < 5 or (k_b + 1) % 10 == 0 or k_b == n_birth - 1):
            print(f"      [Birth {k_b+1:2d}/{n_birth}] gain={best_gain:.4e} | ||w||={np.linalg.norm(W_new[k_b]):.3f} ||a||={np.linalg.norm(A_new[k_b]):.3f} b={bv_f:+.3f} | rem_R={float(torch.linalg.norm(R_cur).item()):.3e}")

    return W_new, b_new, A_new


# ---------------- P-60: Psi-Decoupled Analytic 1-Layer GPU LM-GNCG + Ghost-Pair Birth + Sign Closure ---------------- #

def _torch_psi_and_prime(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact even part of GELU: psi(s) = 0.5*s*erf(s/sqrt(2)), psi'(s) = 0.5*erf(s/sqrt(2)) + s*pdf(s)."""
    erf_s = torch.erf(s * INV_SQRT2)
    pdf_s = torch.exp(-0.5 * s * s) * INV_SQRT2PI
    return 0.5 * s * erf_s, 0.5 * erf_s + s * pdf_s


def _gpu_lbfgs_psi_g0(
    W0: np.ndarray,
    b0: np.ndarray,
    A0: np.ndarray,
    L0: np.ndarray,
    c0: np.ndarray,
    Z_t: torch.Tensor,
    G0_t: torch.Tensor,
    *,
    max_iters: int = 160,
    m_hist: int = 80,
    chunk_n: int = 8192,
    verbose: bool = True,
    label: str = "Psi-Warm",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """GPU FP64 L-BFGS minimizing 0.5 * ||Z @ L^T + c + psi(Z @ W^T + b) @ A - G0||_F^2 / ||G0||_F^2."""
    t0 = time.perf_counter()
    dev = Z_t.device
    N, p = Z_t.shape
    d = G0_t.shape[1]
    m_cur = len(W0)
    y_norm2 = float(torch.sum(G0_t * G0_t).item())
    inv = 1.0 / max(y_norm2, 1e-30)

    nW, nb, nA, nL, nc = m_cur * p, m_cur, m_cur * d, d * p, d
    n_tot = nW + nb + nA + nL + nc

    def pack_t(W_np, b_np, A_np, L_np, c_np):
        return torch.from_numpy(
            np.concatenate([W_np.ravel(), b_np.ravel(), A_np.ravel(), L_np.ravel(), c_np.ravel()])
        ).to(dev, dtype=torch.float64)

    def unpack_t(th: torch.Tensor):
        o = 0
        W = th[o : o + nW].view(m_cur, p); o += nW
        b = th[o : o + nb]; o += nb
        A = th[o : o + nA].view(m_cur, d); o += nA
        L = th[o : o + nL].view(d, p); o += nL
        c = th[o : o + nc]
        return W, b, A, L, c

    sc = torch.ones(n_tot, dtype=torch.float64, device=dev)
    sc[nW : nW + nb] = 0.8
    sc[nW + nb : nW + nb + nA] = 0.5
    sc[nW + nb + nA : nW + nb + nA + nL] = 0.4
    sc[nW + nb + nA + nL :] = 0.6

    @torch.no_grad()
    def fg(u: torch.Tensor):
        th = sc * u
        W, b, A, L, c = unpack_t(th)
        WT, LT, AT = W.T, L.T, A.T
        gW = torch.zeros_like(W); gb = torch.zeros_like(b); gA = torch.zeros_like(A)
        gL = torch.zeros_like(L); gc = torch.zeros_like(c)
        sse = 0.0
        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            Zc = Z_t[s_i:e_i]
            psi_v, psi_p = _torch_psi_and_prime(Zc @ WT + b.unsqueeze(0))
            R = Zc @ LT + psi_v @ A + c.unsqueeze(0) - G0_t[s_i:e_i]
            sse += float(torch.sum(R * R).item())
            gc += R.sum(dim=0)
            gL += R.T @ Zc
            gA += psi_v.T @ R
            gpre = (R @ AT) * psi_p
            gb += gpre.sum(dim=0)
            gW += gpre.T @ Zc
        loss = 0.5 * sse * inv
        grad = torch.cat([gW.ravel(), gb.ravel(), gA.ravel(), gL.ravel(), gc.ravel()]) * inv
        return loss, sc * grad

    u = pack_t(W0, b0, A0, L0, c0) / sc
    f, g = fg(u)
    f0 = f
    S_h: List[torch.Tensor] = []
    Y_h: List[torch.Tensor] = []
    R_h: List[float] = []
    it = 0
    for it in range(1, max_iters + 1):
        gn = float(torch.linalg.norm(g).item())
        if gn < 1e-11:
            break
        q = g.clone()
        als: List[float] = []
        for s_i, y_i, r_i in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            al = r_i * float(torch.dot(s_i, q).item()); als.append(al); q = q - al * y_i
        if S_h:
            gam = float(torch.dot(S_h[-1], Y_h[-1]).item()) / max(float(torch.dot(Y_h[-1], Y_h[-1]).item()), 1e-30)
            r_dir = gam * q
        else:
            r_dir = q / max(gn, 1.0)
        for s_i, y_i, r_i, al in zip(S_h, Y_h, R_h, reversed(als)):
            r_dir = r_dir + s_i * (al - r_i * float(torch.dot(y_i, r_dir).item()))
        d_dir = -r_dir
        gtd = float(torch.dot(g, d_dir).item())
        if gtd >= 0.0:
            d_dir = -g; gtd = float(torch.dot(g, d_dir).item())
            S_h.clear(); Y_h.clear(); R_h.clear()
        step = 1.0; accepted = False; f_new, g_new = f, g
        for _ in range(12):
            u_c = u + step * d_dir
            f_c, g_c = fg(u_c)
            if math.isfinite(f_c) and f_c <= f + 1e-4 * step * gtd:
                u, f_new, g_new = u_c, f_c, g_c; accepted = True; break
            step *= 0.5
        if not accepted:
            break
        sv = step * d_dir; yv = g_new - g; sy = float(torch.dot(sv, yv).item())
        if sy > 1e-26:
            if len(S_h) >= m_hist:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(sv); Y_h.append(yv); R_h.append(1.0 / sy)
        rel_imp = abs(f - f_new) / max(abs(f), 1e-30)
        f, g = f_new, g_new
        if verbose and (it == 1 or it % 50 == 0 or it == max_iters):
            print(f"    [{label}] iter {it:3d}/{max_iters} | psi_G0_rel={math.sqrt(max(2.0*f,0.0)):.4e} | {time.perf_counter()-t0:.1f}s")
        if it > 30 and rel_imp < 1e-9:
            break

    W, b, A, L, c = unpack_t(sc * u)
    return (
        W.cpu().numpy(), b.cpu().numpy(), A.cpu().numpy(), L.cpu().numpy(), c.cpu().numpy(),
        math.sqrt(max(2.0 * f0, 0.0)), math.sqrt(max(2.0 * f, 0.0)), it,
    )


def _gpu_gncg_psi_g0(
    W0: np.ndarray,
    b0: np.ndarray,
    A0: np.ndarray,
    L0: np.ndarray,
    c0: np.ndarray,
    Z_t: torch.Tensor,
    G0_t: torch.Tensor,
    *,
    max_outer: int = 15,
    cg_iters: int = 50,
    lam_init: float = 1e-4,
    chunk_n: int = 8192,
    verbose: bool = True,
    label: str = "Psi-GNCG",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int]:
    """Exact Analytic 1-Layer Matrix-Free Levenberg-Marquardt Gauss-Newton-CG on GPU FP64 (`P-60`)."""
    t0 = time.perf_counter()
    dev = Z_t.device
    N, p = Z_t.shape
    d = G0_t.shape[1]
    m_cur = len(W0)
    y_norm2 = float(torch.sum(G0_t * G0_t).item())
    inv = 1.0 / max(y_norm2, 1e-30)
    nW, nb, nA, nL, nc = m_cur * p, m_cur, m_cur * d, d * p, d

    def pack_t(W_np, b_np, A_np, L_np, c_np):
        return torch.from_numpy(
            np.concatenate([W_np.ravel(), b_np.ravel(), A_np.ravel(), L_np.ravel(), c_np.ravel()])
        ).to(dev, dtype=torch.float64)

    def unpack_t(th: torch.Tensor):
        o = 0
        W = th[o : o + nW].view(m_cur, p); o += nW
        b = th[o : o + nb]; o += nb
        A = th[o : o + nA].view(m_cur, d); o += nA
        L = th[o : o + nL].view(d, p); o += nL
        c = th[o : o + nc]
        return W, b, A, L, c

    @torch.no_grad()
    def eval_loss_grad_and_diag(th: torch.Tensor, compute_diag: bool = False):
        W, b, A, L, c = unpack_t(th)
        WT, LT, AT = W.T, L.T, A.T
        gW = torch.zeros_like(W); gb = torch.zeros_like(b); gA = torch.zeros_like(A)
        gL = torch.zeros_like(L); gc = torch.zeros_like(c)
        sse = 0.0
        sum_psi2 = torch.zeros(m_cur, dtype=torch.float64, device=dev) if compute_diag else None
        sum_psip2 = torch.zeros(m_cur, dtype=torch.float64, device=dev) if compute_diag else None
        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            Zc = Z_t[s_i:e_i]
            psi_v, psi_p = _torch_psi_and_prime(Zc @ WT + b.unsqueeze(0))
            R = Zc @ LT + psi_v @ A + c.unsqueeze(0) - G0_t[s_i:e_i]
            sse += float(torch.sum(R * R).item())
            gc += R.sum(dim=0)
            gL += R.T @ Zc
            gA += psi_v.T @ R
            gpre = (R @ AT) * psi_p
            gb += gpre.sum(dim=0)
            gW += gpre.T @ Zc
            if compute_diag:
                sum_psi2 += torch.sum(psi_v * psi_v, dim=0)
                sum_psip2 += torch.sum(psi_p * psi_p, dim=0)
        loss = 0.5 * sse * inv
        grad = torch.cat([gW.ravel(), gb.ravel(), gA.ravel(), gL.ravel(), gc.ravel()]) * inv
        if not compute_diag:
            return loss, grad, None
        a_n2 = torch.sum(A * A, dim=1)
        dW = (a_n2 * sum_psip2 * (float(d) / float(p)) * inv).clamp(min=1e-12)
        db = (a_n2 * sum_psip2 * inv).clamp(min=1e-12)
        dA = (sum_psi2 * inv).clamp(min=1e-12)
        dL = torch.full((nL,), float(N * d / p) * inv, dtype=torch.float64, device=dev)
        dc = torch.full((nc,), float(N) * inv, dtype=torch.float64, device=dev)
        diag_vec = torch.cat([
            dW.unsqueeze(1).expand(m_cur, p).ravel(), db,
            dA.unsqueeze(1).expand(m_cur, d).ravel(), dL, dc,
        ])
        return loss, grad, 1.0 / torch.sqrt(diag_vec)

    @torch.no_grad()
    def eval_loss_only(th: torch.Tensor) -> float:
        W, b, A, L, c = unpack_t(th)
        WT, LT = W.T, L.T
        sse = 0.0
        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            Zc = Z_t[s_i:e_i]
            psi_v, _ = _torch_psi_and_prime(Zc @ WT + b.unsqueeze(0))
            R = Zc @ LT + psi_v @ A + c.unsqueeze(0) - G0_t[s_i:e_i]
            sse += float(torch.sum(R * R).item())
        return 0.5 * sse * inv

    @torch.no_grad()
    def gvp_u(W, b, A, sc_vec, v_u: torch.Tensor, lam: float) -> torch.Tensor:
        dW, db, dA, dL, dc = unpack_t(sc_vec * v_u)
        WT, AT, dWT, dLT = W.T, A.T, dW.T, dL.T
        gW = torch.zeros_like(W); gb = torch.zeros_like(b); gA = torch.zeros_like(A)
        gL = torch.zeros_like(dL); gc = torch.zeros_like(dc)
        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            Zc = Z_t[s_i:e_i]
            psi_v, psi_p = _torch_psi_and_prime(Zc @ WT + b.unsqueeze(0))
            dpre = Zc @ dWT + db.unsqueeze(0)
            df = Zc @ dLT + dc.unsqueeze(0) + psi_v @ dA + (psi_p * dpre) @ A
            gc += df.sum(dim=0)
            gL += df.T @ Zc
            gA += psi_v.T @ df
            gpre = (df @ AT) * psi_p
            gb += gpre.sum(dim=0)
            gW += gpre.T @ Zc
        gv_th = torch.cat([gW.ravel(), gb.ravel(), gA.ravel(), gL.ravel(), gc.ravel()]) * inv
        return sc_vec * gv_th + lam * v_u

    th = pack_t(W0, b0, A0, L0, c0)
    f, g_th, sc_vec = eval_loss_grad_and_diag(th, compute_diag=True)
    f0 = f
    lam = lam_init
    steps_done = 0
    for k in range(1, max_outer + 1):
        steps_done = k
        W, b, A, L, c = unpack_t(th)
        b_rhs = -(sc_vec * g_th)
        bnorm = float(torch.linalg.norm(b_rhs).item())
        if bnorm < 1e-12:
            break
        cg_tol = min(0.12, max(0.015, 0.08 * math.sqrt(min(bnorm, 1.0)))) * bnorm
        x = torch.zeros_like(th)
        r = b_rhs.clone()
        p_cg = r.clone()
        rs_old = float(torch.dot(r, r).item())
        cg_it = 0
        for cg_it in range(1, cg_iters + 1):
            Ap = gvp_u(W, b, A, sc_vec, p_cg, lam)
            pAp = float(torch.dot(p_cg, Ap).item())
            if pAp <= 1e-30:
                break
            al = rs_old / pAp
            x = x + al * p_cg
            r = r - al * Ap
            rs_new = float(torch.dot(r, r).item())
            if math.sqrt(max(rs_new, 0.0)) <= cg_tol:
                break
            p_cg = r + (rs_new / max(rs_old, 1e-30)) * p_cg
            rs_old = rs_new
        pred_red = 0.5 * float(torch.dot(b_rhs, x).item() + torch.dot(x, r).item())
        dth = sc_vec * x
        step = 1.0; accepted = False; f_new = f
        for _ in range(7):
            f_cand = eval_loss_only(th + step * dth)
            if math.isfinite(f_cand) and f_cand < f:
                f_new = f_cand; accepted = True; break
            step *= 0.5
        if accepted:
            rho = (f - f_new) / max(pred_red * step, 1e-30)
            th = th + step * dth
            f, g_th, sc_vec = eval_loss_grad_and_diag(th, compute_diag=True)
            if step == 1.0 and rho > 0.65:
                lam = max(lam * 0.3, 1e-9)
            elif rho < 0.25 or step < 1.0:
                lam = min(lam * 3.0, 1e2)
            if verbose and (k == 1 or k % 4 == 0 or k == max_outer or math.sqrt(max(2.0 * f, 0.0)) < 7.2e-5):
                print(f"    [{label}] step {k:2d}/{max_outer} (cg={cg_it:2d}, st={step:.2f}, rho={rho:.2f}, lam={lam:.1e}) | psi_G0_rel={math.sqrt(max(2.0*f,0.0)):.4e} | {time.perf_counter()-t0:.1f}s")
            if math.sqrt(max(2.0 * f, 0.0)) < 7.2e-5:
                break
        else:
            lam = min(lam * 6.0, 1e3)

    W, b, A, L, c = unpack_t(th)
    return (
        W.cpu().numpy(), b.cpu().numpy(), A.cpu().numpy(), L.cpu().numpy(), c.cpu().numpy(),
        math.sqrt(max(2.0 * f0, 0.0)), math.sqrt(max(2.0 * f, 0.0)), steps_done,
    )


def _birth_one_psi_neuron_gpu(
    Z_t: torch.Tensor, R_t: torch.Tensor, rng_np: np.random.Generator,
    Q_lin_sub: torch.Tensor | None = None,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """2nd-moment weighted covariance spectral birth + affine-orthogonal VarPro-LBFGS for one missing psi-neuron (`P-60`)."""
    dev = Z_t.device
    N, p = Z_t.shape
    N_sub = min(N, 24000) if Q_lin_sub is None else int(Q_lin_sub.shape[0])
    Zs = Z_t[:N_sub]
    Rs = R_t[:N_sub]
    if Q_lin_sub is None:
        Q_lin_sub, _ = torch.linalg.qr(
            torch.cat([torch.ones((N_sub, 1), dtype=torch.float64, device=dev), Zs], dim=1), mode="reduced"
        )
    scale_full = float(N) / float(N_sub)

    with torch.no_grad():
        _, evecs = torch.linalg.eigh(Rs.T @ Rs)
        top_v = evecs[:, -12:]
        proj_R = Rs @ top_v
        cands_w = []
        for k in range(12):
            pk = proj_R[:, k]
            pk_c = pk - pk.mean()
            M_cov = (Zs * pk_c.unsqueeze(1)).T @ Zs / float(N_sub)
            _, vc = torch.linalg.eigh(M_cov)
            for idx_e in (-1, -2, 0, 1):
                w_dir = vc[:, idx_e]
                cands_w.append(0.45 * w_dir)
                cands_w.append(0.75 * w_dir)
            # Squared-residual covariance E[r^2 z z^T] stays strictly nonzero even for large-|b| or anti-parallel dipoles!
            if k < 6:
                pk_sq = pk_c * pk_c
                pk_sq = pk_sq - pk_sq.mean()
                M_sq = (Zs * pk_sq.unsqueeze(1)).T @ Zs / float(N_sub)
                _, vsq = torch.linalg.eigh(M_sq)
                for idx_e in (-1, -2):
                    w_dir = vsq[:, idx_e]
                    cands_w.append(0.55 * w_dir)
                    cands_w.append(1.10 * w_dir)
        for _ in range(32):
            rw = torch.from_numpy(rng_np.standard_normal(p)).to(dev, dtype=torch.float64)
            cands_w.append(rw * (0.5 / torch.linalg.norm(rw)))
        W_cand = torch.stack(cands_w, dim=0)
        # Keep top-3 distinct (w, b) seeds across broad (||w||, b) range so high-||w|| / large-|b| neurons are never missed
        top_seeds: List[Tuple[float, torch.Tensor, float]] = []
        S_base = Zs @ W_cand.T
        for w_mult in (1.0, 2.2):
            S_cand = S_base * w_mult
            for b_try in (-1.8, -1.0, -0.4, 0.0, 0.4, 1.0, 1.8):
                psi_c, _ = _torch_psi_and_prime(S_cand + b_try)
                psi_nl = psi_c - Q_lin_sub @ (Q_lin_sub.T @ psi_c)
                raw_n2 = torch.clamp(torch.sum(psi_c * psi_c, dim=0), min=1e-18)
                denom = torch.clamp(torch.sum(psi_nl * psi_nl, dim=0), min=1e-18)
                rho_c = denom / raw_n2
                Rt_psi = Rs.T @ psi_nl
                gains = torch.where(rho_c >= 2e-3, torch.sum(Rt_psi * Rt_psi, dim=0) / denom, torch.zeros_like(denom))
                top_vals, top_idxs = torch.topk(gains, k=min(3, len(gains)))
                for gv_t, bi_t in zip(top_vals, top_idxs):
                    gv = float(gv_t.item())
                    bi = int(bi_t.item())
                    top_seeds.append((gv, W_cand[bi].clone() * w_mult, float(b_try)))
        top_seeds.sort(key=lambda x: -x[0])
        chosen_seeds: List[Tuple[torch.Tensor, float]] = []
        for _, ws, bs in top_seeds:
            if all(
                abs(float(torch.dot(ws, wc).item()) / max(float(torch.linalg.norm(ws).item() * torch.linalg.norm(wc).item()), 1e-12)) < 0.85
                or abs(bs - bc) > 0.35
                for wc, bc in chosen_seeds
            ):
                chosen_seeds.append((ws, bs))
                if len(chosen_seeds) >= 3:
                    break

    best_gain_f = -1.0
    best_out = None
    for w_init, b_init in chosen_seeds:
        w_var = w_init.clone().requires_grad_(True)
        b_var = torch.tensor(b_init, dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w_var, b_var], lr=0.8, max_iter=35, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            psi_v, _ = _torch_psi_and_prime(Zs @ w_var + b_var)
            psi_nl = psi_v - Q_lin_sub @ (Q_lin_sub.T @ psi_v)
            den = torch.dot(psi_nl, psi_nl).clamp(min=1e-18)
            rho_v = den / torch.dot(psi_v, psi_v).clamp(min=1e-18)
            a_opt = (Rs.T @ psi_nl) / den
            wn = torch.linalg.norm(w_var)
            pen = (
                1e4 * torch.relu(0.18 - wn) ** 2
                + 1e2 * torch.relu(wn - 10.0) ** 2
                + 1e2 * torch.relu(torch.abs(b_var) - 2.0) ** 2
                + 1e5 * torch.relu(2e-3 - rho_v) ** 2
            )
            loss = -torch.dot(a_opt, a_opt) * den + pen
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            w_f, b_f = w_var.detach(), b_var.detach()
            psi_sub, _ = _torch_psi_and_prime(Zs @ w_f + b_f)
            psi_snl = psi_sub - Q_lin_sub @ (Q_lin_sub.T @ psi_sub)
            den_s = torch.dot(psi_snl, psi_snl).clamp(min=1e-18)
            a_f = (Rs.T @ psi_snl) / den_s
            gain_f = float((torch.dot(a_f, a_f) * den_s).item()) * scale_full
            if gain_f > best_gain_f:
                best_gain_f = gain_f
                best_out = (w_f.cpu().numpy(), float(b_f.item()), a_f.cpu().numpy(), gain_f)
    return best_out


def _opt_merge_psi_pair_gpu(
    Z_sub: torch.Tensor,
    wi: np.ndarray,
    bi: float,
    ai: np.ndarray,
    wj: np.ndarray,
    bj: float,
    aj: np.ndarray,
    scale_fac: float,
    dev: torch.device,
    Q_lin_sub: torch.Tensor | None = None,
) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """Exact rank-2 affine-orthogonal optimal 1-neuron psi-merge across both b-valleys (`P-60`)."""
    with torch.no_grad():
        if Q_lin_sub is None:
            Q_lin_sub, _ = torch.linalg.qr(
                torch.cat([torch.ones((Z_sub.shape[0], 1), dtype=torch.float64, device=dev), Z_sub], dim=1),
                mode="reduced",
            )
        wi_t = torch.from_numpy(wi).to(dev, dtype=torch.float64)
        wj_t = torch.from_numpy(wj).to(dev, dtype=torch.float64)
        ai_t = torch.from_numpy(ai).to(dev, dtype=torch.float64)
        aj_t = torch.from_numpy(aj).to(dev, dtype=torch.float64)
        pi, _ = _torch_psi_and_prime(Z_sub @ wi_t + float(bi))
        pj, _ = _torch_psi_and_prime(Z_sub @ wj_t + float(bj))
        pi_c = pi - Q_lin_sub @ (Q_lin_sub.T @ pi)
        pj_c = pj - Q_lin_sub @ (Q_lin_sub.T @ pj)
        pipi = torch.dot(pi_c, pi_c)
        pjpj = torch.dot(pj_c, pj_c)
        pipj = torch.dot(pi_c, pj_c)
        aiai = torch.dot(ai_t, ai_t)
        ajaj = torch.dot(aj_t, aj_t)
        aiaj = torch.dot(ai_t, aj_t)
        T_norm2 = pipi * aiai + 2.0 * pipj * aiaj + pjpj * ajaj
        w_dom = wi_t.clone() if float((pipi * aiai).item()) >= float((pjpj * ajaj).item()) else wj_t.clone()
        b_dom = float(bi) if float((pipi * aiai).item()) >= float((pjpj * ajaj).item()) else float(bj)
        uw = w_dom / torch.linalg.norm(w_dom).clamp(min=1e-12)
        seeds = [(w_dom, b_dom), (0.55 * uw, 0.35), (0.55 * uw, -0.35)]

    best_cost = float("inf")
    best_res = (wi.copy(), float(bi), ai.copy())
    for w0, b0 in seeds:
        w_v = w0.clone().requires_grad_(True)
        b_v = torch.tensor(b0, dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w_v, b_v], lr=0.8, max_iter=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            pv, _ = _torch_psi_and_prime(Z_sub @ w_v + b_v)
            pc = pv - Q_lin_sub @ (Q_lin_sub.T @ pv)
            den = torch.dot(pc, pc).clamp(min=1e-18)
            a_opt = (torch.dot(pi_c, pc) * ai_t + torch.dot(pj_c, pc) * aj_t) / den
            wn = torch.linalg.norm(w_v)
            pen = 1e4 * torch.relu(0.18 - wn) ** 2 + 1e2 * torch.relu(wn - 10.0) ** 2
            loss = (T_norm2 - torch.dot(a_opt, a_opt) * den).clamp(min=0.0) + pen
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pv, _ = _torch_psi_and_prime(Z_sub @ w_v + b_v)
            pc = pv - Q_lin_sub @ (Q_lin_sub.T @ pv)
            den = torch.dot(pc, pc).clamp(min=1e-18)
            a_opt = (torch.dot(pi_c, pc) * ai_t + torch.dot(pj_c, pc) * aj_t) / den
            cost = max(float((T_norm2 - torch.dot(a_opt, a_opt) * den).item()), 0.0) * scale_fac
            if cost < best_cost:
                best_cost = cost
                best_res = (w_v.detach().cpu().numpy(), float(b_v.detach().item()), a_opt.detach().cpu().numpy())
    return best_cost, best_res[0], best_res[1], best_res[2]


def _escape_psi_dipole_gpu(
    Z_sub: torch.Tensor,
    R_nl_sub: torch.Tensor,
    wi: np.ndarray,
    bi: float,
    ai: np.ndarray,
    wj: np.ndarray,
    bj: float,
    aj: np.ndarray,
    dev: torch.device,
    Q_lin_sub: torch.Tensor,
) -> Tuple[float, float, Tuple[np.ndarray, float, np.ndarray], Tuple[np.ndarray, float, np.ndarray]]:
    """Multi-valley 2-neuron affine-orthogonal psi refit escaping wrong-b-sign dipole traps (`P-60`)."""
    with torch.no_grad():
        wi_t = torch.from_numpy(wi).to(dev, dtype=torch.float64)
        wj_t = torch.from_numpy(wj).to(dev, dtype=torch.float64)
        ai_t = torch.from_numpy(ai).to(dev, dtype=torch.float64)
        aj_t = torch.from_numpy(aj).to(dev, dtype=torch.float64)
        pi, _ = _torch_psi_and_prime(Z_sub @ wi_t + float(bi))
        pj, _ = _torch_psi_and_prime(Z_sub @ wj_t + float(bj))
        pair_psi = torch.outer(pi, ai_t) + torch.outer(pj, aj_t)
        T_tot = R_nl_sub + (pair_psi - Q_lin_sub @ (Q_lin_sub.T @ pair_psi))
        base_err = float(torch.sum(R_nl_sub * R_nl_sub).item())
        uw = wi_t / torch.linalg.norm(wi_t).clamp(min=1e-12)
        eye2 = torch.eye(2, dtype=torch.float64, device=dev)

    best_err = float("inf")
    best_pair = ((wi.copy(), float(bi), ai.copy()), (wj.copy(), float(bj), aj.copy()))
    for b1_0, b2_0 in ((0.35, -0.35), (0.50, -0.20), (0.20, -0.50)):
        w1 = (0.55 * uw).clone().requires_grad_(True)
        w2 = (0.55 * uw).clone().requires_grad_(True)
        b1 = torch.tensor(b1_0, dtype=torch.float64, device=dev, requires_grad=True)
        b2 = torch.tensor(b2_0, dtype=torch.float64, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w1, w2, b1, b2], lr=0.8, max_iter=45, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            p1, _ = _torch_psi_and_prime(Z_sub @ w1 + b1)
            p1 = p1 - Q_lin_sub @ (Q_lin_sub.T @ p1)
            p2, _ = _torch_psi_and_prime(Z_sub @ w2 + b2)
            p2 = p2 - Q_lin_sub @ (Q_lin_sub.T @ p2)
            P = torch.stack([p1, p2], dim=1)
            A2 = torch.linalg.solve(P.T @ P + 1e-10 * eye2, P.T @ T_tot)
            wn1, wn2 = torch.linalg.norm(w1), torch.linalg.norm(w2)
            pen = (
                1e4 * (torch.relu(0.18 - wn1) ** 2 + torch.relu(0.18 - wn2) ** 2)
                + 1e2 * (torch.relu(wn1 - 10.0) ** 2 + torch.relu(wn2 - 10.0) ** 2)
            )
            diff = T_tot - P @ A2
            loss = torch.sum(diff * diff) + pen
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            p1, _ = _torch_psi_and_prime(Z_sub @ w1 + b1)
            p1 = p1 - Q_lin_sub @ (Q_lin_sub.T @ p1)
            p2, _ = _torch_psi_and_prime(Z_sub @ w2 + b2)
            p2 = p2 - Q_lin_sub @ (Q_lin_sub.T @ p2)
            P = torch.stack([p1, p2], dim=1)
            A2 = torch.linalg.solve(P.T @ P + 1e-10 * eye2, P.T @ T_tot)
            err = float(torch.sum((T_tot - P @ A2) ** 2).item())
            if err < best_err:
                best_err = err
                best_pair = (
                    (w1.detach().cpu().numpy(), float(b1.detach().item()), A2[0].detach().cpu().numpy()),
                    (w2.detach().cpu().numpy(), float(b2.detach().item()), A2[1].detach().cpu().numpy()),
                )
    return base_err, best_err, best_pair[0], best_pair[1]


# ---------------- Full Stage 2 Pipeline ---------------- #

def recover_stage2_prefln_ffn_full128(
    helper: PreFLNOracleHelper,
    M_ov_sum_full: np.ndarray,  # (128, 127)
    *,
    seed: int = 202612,
    t_step: float = 0.02,
    etas_j1: Tuple[float, ...] = (48.0, 96.0),
    etas_g0: Tuple[float, ...] = (48.0, 96.0),
    use_functional_deflation: bool = True,
    use_residual_birth: bool = True,
    use_psi_gncg: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """Complete black-box Phase-4 Stage 2 recovery of all 3,072 full-128-dim Pythia-14M FFN neurons."""
    t0 = time.perf_counter()
    cfg = helper.oracle.config
    d, p, m = cfg.d, cfg.p, cfg.unit_count
    calls_start = helper.oracle.calls
    toks_start = helper.oracle.tokens_queried
    dev = _gpu_device()

    dc, k_in, N_a = 26, 52, 4400
    w_ex = extrapolator_weights(etas_j1, order=0)

    rng = np.random.default_rng(seed)
    Q_sp, _ = np.linalg.qr(rng.standard_normal((p, p)))
    S_bas = Q_sp[:, :dc]
    T_in = Q_sp[:, dc : dc + k_in]
    T_rest = Q_sp[:, dc + k_in :]
    ST_in = Q_sp[:, : dc + k_in]
    k_rest = T_rest.shape[1]

    U_a = rng.standard_normal((N_a, dc))
    U_a *= math.sqrt(d) / np.linalg.norm(U_a, axis=1, keepdims=True)
    Z_anc = U_a @ S_bas.T

    # --- Step 2A: Streaming q=2 (48, 96) Centered FULL-128-Dim J_1 (ZERO I_rect mode!) ---
    t2a = time.perf_counter()
    sc = 1.0 / math.sqrt(1.0 + t_step * t_step)
    den = 2.0 * t_step * sc * math.sqrt(d)
    delta_in = (t_step * math.sqrt(d)) * T_in.T  # (52, 127)
    Y = np.zeros((d * k_in, N_a), dtype=np.float64)  # (6656, 4400)
    for wi, eta in zip(w_ex, etas_j1):
        for s in range(0, N_a, 8):
            e = min(N_a, s + 8)
            bs = e - s
            za_blk = Z_anc[s:e]
            Zp = sc * (za_blk[:, None, :] + delta_in[None, :, :])
            Zm = sc * (za_blk[:, None, :] - delta_in[None, :, :])
            Zb = np.concatenate([Zp.reshape(bs * k_in, p), Zm.reshape(bs * k_in, p)], axis=0)
            q32 = (float(eta) * (Zb @ helper.basis_T))[:, None, :].astype(np.float32)
            y32 = helper._batched_eval(q32, max_tokens=2048)[:, 0, :].astype(np.float64)
            ge = y32 - q32[:, 0, :].astype(np.float64)
            D_full = (ge[: bs * k_in].reshape(bs, k_in, d) - ge[bs * k_in :].reshape(bs, k_in, d)) / den  # (bs, 52, 128)
            Y[:, s:e] += wi * D_full.transpose(0, 2, 1).reshape(bs, d * k_in).T

    Y_mean = Y.mean(axis=1).copy()
    Y -= Y_mean[:, None]

    # GPU FP64 Gram SVD (instant!)
    Y_t = torch.from_numpy(Y).to(dev, dtype=torch.float64)
    G_gram = Y_t.T @ Y_t
    evals_t, evecs_t = torch.linalg.eigh(G_gram)
    del G_gram
    evals_t, evecs_t = evals_t.flip(0), evecs_t.flip(1)
    s_vals = torch.sqrt(torch.clamp(evals_t, min=0.0)).cpu().numpy()
    m_sub = m  # EXACT rank 3,072 (NO I_rect radial mode!)
    Q_full_t = Y_t @ (evecs_t[:, :m_sub] / torch.clamp(torch.sqrt(torch.clamp(evals_t[:m_sub], min=0.0)), min=1e-30).unsqueeze(0))
    Q_full_t, _ = torch.linalg.qr(Q_full_t, mode="reduced")
    Q_full = Q_full_t.cpu().numpy()
    del Q_full_t, evals_t, evecs_t, Y_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    noise_med = float(np.median(s_vals[m + 20 : N_a - 50]))
    if verbose:
        print(f"  [Stage 2A] {time.perf_counter()-t2a:.1f}s | full-128d s[3072]/noise={s_vals[m-1]/max(noise_med,1e-30):.2f}x (s3072={s_vals[m-1]:.3e}, s3073={s_vals[m]:.3e})")

    # --- Step 2B-1: Pass 1 High-Threshold GPU FP64 R1SP (tau_dedup=0.965 preserves L3 pairs!) ---
    t2b = time.perf_counter()
    tau_dd = 0.965 if use_functional_deflation else 0.86
    u1, w1, s1 = fixed_q_r1sp_gpu(
        Q_full, d, k_in, max_units=m, max_rounds=240, batch_size=192,
        tau_accept=0.980, tau_dedup=tau_dd, seed=seed + 42, time_budget_sec=180.0, verbose=verbose,
    )

    # Fit 1D GELU' ridge on Pass-1 neurons to separate strictly clean neurons from any mixed/anti-parallel ones
    B1 = np.empty((d * k_in, len(u1)), dtype=np.float64)
    for j in range(len(u1)):
        B1[:, j] = np.outer(u1[j], w1[j]).ravel()
    # Solve on GPU FP64 (< 0.2s!)
    B1_t = torch.from_numpy(B1).to(dev, dtype=torch.float64)
    Y_t = torch.from_numpy(Y).to(dev, dtype=torch.float64)
    G1_t = B1_t.T @ B1_t + 1e-6 * torch.eye(len(u1), dtype=torch.float64, device=dev)
    C1 = torch.linalg.solve(G1_t, B1_t.T @ Y_t).cpu().numpy()
    del B1_t, G1_t, Y_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wS_p1, b_p1, al_p1, r2_p1 = _fit_1d_gelu_ridge_parallel(U_a, C1, max_workers=4)
    del C1

    # Strictly clean neurons (high R^2 -> NOT contaminated by an unextracted anti-parallel partner!)
    clean_p1 = (s1 >= 0.985) & (r2_p1 >= 0.93)
    u_c1, w_c1, s_c1 = u1[clean_p1], w1[clean_p1], s1[clean_p1]

    # --- Step 2B-2: Functional-Space Residual Deflation Pass 2 (ZERO matrix-space shadowing!) ---
    if use_functional_deflation:
        # Subtract exact fitted functional Jacobian of clean Pass-1 neurons from Y!
        gp_cl = gelu_prime_and_d2_fp64(U_a @ wS_p1[clean_p1].T + b_p1[clean_p1][None, :])[0]  # (N_a, n_cl)
        gp_cl -= gp_cl.mean(axis=0, keepdims=True)
        C_pred_cl = (al_p1[clean_p1][:, None] * gp_cl.T)  # (n_cl, N_a)
        B_cl = B1[:, clean_p1]  # (6656, n_cl)
        Y_res = Y - B_cl @ C_pred_cl
        del gp_cl, C_pred_cl, B_cl
    else:
        # Phase-3 ablation baseline: matrix-space projection deflation
        Q_cl, _ = np.linalg.qr(B1[:, clean_p1], mode="reduced")
        Y_res = Y - Q_cl @ (Q_cl.T @ Y)
        del Q_cl
    del B1

    Yr_t = torch.from_numpy(Y_res).to(dev, dtype=torch.float64)
    er_t, vr_t = torch.linalg.eigh(Yr_t.T @ Yr_t)
    er_t, vr_t = er_t.flip(0), vr_t.flip(1)
    sr_t = torch.sqrt(torch.clamp(er_t, min=0.0))
    n_rem = m - len(u_c1)
    K_res = min(400, max(120, n_rem + 60))
    Q_res_t = Yr_t @ (vr_t[:, :K_res] / torch.clamp(sr_t[:K_res], min=1e-30).unsqueeze(0))
    Q_res_t, _ = torch.linalg.qr(Q_res_t, mode="reduced")
    Q_res = Q_res_t.cpu().numpy()
    del Yr_t, er_t, vr_t, sr_t, Q_res_t, Y_res
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    u_r, w_r, _ = fixed_q_r1sp_gpu(
        Q_res, d, k_in, max_units=K_res, max_rounds=140, batch_size=192,
        tau_accept=0.55, tau_dedup=tau_dd, seed=seed + 999, time_budget_sec=45.0, verbose=False,
    )
    del Q_res

    # Refine Pass-2 candidates directly in full Q_full via GPU Schur-GN
    B_flat_f = torch.from_numpy(np.ascontiguousarray(Q_full.T)).to(dev, dtype=torch.float64)
    B_f = B_flat_f.view(m_sub, d, k_in)
    B_md_k_f = B_f.reshape(m_sub * d, k_in).contiguous()
    B_d_f = B_f.permute(1, 0, 2).reshape(d, m_sub * k_in).contiguous()
    I_dm1_f = torch.eye(d - 1, dtype=torch.float64, device=dev)

    u_list, w_list, s_list = list(u_c1), list(w_c1), list(s_c1)
    U_cur, W_cur = u_c1.copy(), w_c1.copy()
    added_p2 = 0
    for j in range(len(u_r)):
        u_in_t = torch.from_numpy(u_r[j]).to(dev, dtype=torch.float64)
        ur_p, wr_p, sr_p = _schur_gn_r1_gpu(u_in_t, B_md_k_f, B_d_f, m_sub, d, k_in, I_dm1_f, max_iters=10)
        if sr_p < 0.94:
            continue
        if len(U_cur) > 0 and float(np.max(np.abs(U_cur @ ur_p) * np.abs(W_cur @ wr_p))) >= tau_dd:
            continue
        u_list.append(ur_p)
        w_list.append(wr_p)
        s_list.append(sr_p)
        U_cur = np.vstack([U_cur, ur_p[None, :]]) if len(U_cur) > 0 else ur_p[None, :]
        W_cur = np.vstack([W_cur, wr_p[None, :]]) if len(W_cur) > 0 else wr_p[None, :]
        added_p2 += 1
        if len(u_list) >= m:
            break

    # Recover any remaining non-clean Pass-1 neurons (e.g. an anti-parallel pair member that had lower R^2 before partner was added!)
    if len(u_list) < m:
        rem_p1 = np.where(~clean_p1)[0]
        rem_ord = rem_p1[np.argsort(-(s1[rem_p1] * np.sqrt(np.maximum(r2_p1[rem_p1], 0.0))))]
        for idx in rem_ord:
            if s1[idx] < 0.96 or r2_p1[idx] < 0.40:
                continue
            if len(U_cur) > 0 and float(np.max(np.abs(U_cur @ u1[idx]) * np.abs(W_cur @ w1[idx]))) >= tau_dd:
                continue
            u_list.append(u1[idx])
            w_list.append(w1[idx])
            s_list.append(s1[idx])
            U_cur = np.vstack([U_cur, u1[idx][None, :]])
            W_cur = np.vstack([W_cur, w1[idx][None, :]])
            if len(u_list) >= m:
                break

    del Q_full, B_flat_f, B_f, B_md_k_f, B_d_f, I_dm1_f, U_cur, W_cur
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    u_ext = np.stack(u_list, axis=0)   # (n_ext, 128) — FULL 128 output dims!
    w_ext = np.stack(w_list, axis=0)   # (n_ext, 52)
    s_ext = np.array(s_list, dtype=np.float64)
    n_ext = len(u_ext)
    if verbose:
        print(f"  [Stage 2B] {time.perf_counter()-t2b:.1f}s | Pass1={len(u1)} (clean={len(u_c1)}), Pass2_func_defl=+{added_p2} -> merged={n_ext}/{m}")

    # --- Step 2C: Full 1D GELU' Ridge + Exact Sign/Scale Closure in Full 128 Dims ---
    t2c = time.perf_counter()
    B_ext = np.empty((d * k_in, n_ext), dtype=np.float64)
    for j in range(n_ext):
        B_ext[:, j] = np.outer(u_ext[j], w_ext[j]).ravel()
    B_t = torch.from_numpy(B_ext).to(dev, dtype=torch.float64)
    Y_t = torch.from_numpy(Y).to(dev, dtype=torch.float64)
    G_bb = B_t.T @ B_t + 1e-7 * torch.eye(n_ext, dtype=torch.float64, device=dev)
    C_act = torch.linalg.solve(G_bb, B_t.T @ Y_t).cpu().numpy()
    M_ov_blk = (M_ov_sum_full @ T_in).ravel()  # (128 * 52,)
    ym_t = torch.from_numpy(Y_mean - M_ov_blk).to(dev, dtype=torch.float64)
    c_mean = torch.linalg.solve(G_bb, B_t.T @ ym_t).cpu().numpy()
    del B_t, G_bb, Y_t, ym_t, B_ext, Y
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wS_raw, b_raw, al_raw, r2_rec = _fit_1d_gelu_ridge_parallel(U_a, C_act, max_workers=4)
    del C_act

    # Full-128-dim G_0(Z_anc) -> even-part Hadamard normal equations directly in R^{128} (NO radial projection!)
    G0_full = helper.eval_G0_n1(Z_anc, etas_g0)  # (N_a, 128)
    Q_lin_a, _ = np.linalg.qr(np.column_stack([np.ones(N_a), U_a]), mode="reduced")
    G0_nl = G0_full - Q_lin_a @ (Q_lin_a.T @ G0_full)
    Psi_nl = gelu_even_psi_fp64(U_a @ wS_raw.T + b_raw[None, :])
    Psi_nl -= Q_lin_a @ (Q_lin_a.T @ Psi_nl)

    clean_b = (s_ext >= 0.96) & (r2_rec >= 0.70)
    idx_c = np.where(clean_b)[0]
    beta_rec = np.zeros(n_ext, dtype=np.float64)
    Psi_c_t = torch.from_numpy(Psi_nl[:, idx_c]).to(dev, dtype=torch.float64)
    u_c_t = torch.from_numpy(u_ext[idx_c]).to(dev, dtype=torch.float64)
    G0_nl_t = torch.from_numpy(G0_nl).to(dev, dtype=torch.float64)
    H_beta = (Psi_c_t.T @ Psi_c_t) * (u_c_t @ u_c_t.T)
    g_beta = torch.sum(Psi_c_t * (G0_nl_t @ u_c_t.T), dim=0)
    H_beta = H_beta + torch.diag(torch.clamp(1e-6 * torch.diag(H_beta), min=1e-7))
    beta_c = torch.linalg.solve(H_beta, g_beta).cpu().numpy()
    beta_rec[idx_c] = beta_c
    idx_t = np.where(~clean_b)[0]
    if len(idx_t) > 0:
        G0_res = G0_nl - (Psi_nl[:, idx_c] * beta_c[None, :]) @ u_ext[idx_c]
        Psi_t = Psi_nl[:, idx_t]
        beta_rec[idx_t] = np.sum(Psi_t * (G0_res @ u_ext[idx_t].T), axis=0) / np.maximum(np.sum(Psi_t * Psi_t, axis=0), 1e-12)
    del Psi_c_t, u_c_t, G0_nl_t, H_beta, g_beta, Psi_nl, G0_nl
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    e_plus = np.mean(gelu_prime_and_d2_fp64(U_a @ wS_raw.T + b_raw[None, :])[0], axis=0)
    s_flip = np.where(np.abs(c_mean - al_raw * e_plus) <= np.abs(c_mean + al_raw * (1.0 - e_plus)), 1.0, -1.0)
    wS_signed = s_flip[:, None] * wS_raw
    b_signed = s_flip * b_raw
    A_full_signed = beta_rec[:, None] * u_ext  # (n_ext, 128) — COMPLETE FULL-128-DIM A_j!
    safe_beta = np.where(np.abs(beta_rec) > 1e-4, beta_rec, np.where(beta_rec >= 0.0, 1e-4, -1e-4))
    wT_signed = ((s_flip * al_raw) / safe_beta)[:, None] * w_ext
    if verbose:
        print(f"  [Stage 2C] {time.perf_counter()-t2c:.1f}s | R^2 med={np.median(r2_rec):.5f} (>0.95: {int(np.sum(r2_rec>0.95))}/{n_ext}, >0.90: {int(np.sum(r2_rec>0.90))}/{n_ext})")

    # --- Step 2D: Full-Rank 78-Dim (S + T_in) q=2 Centered W_rest Lift (NO A_S lift needed!) ---
    t2d = time.perf_counter()
    lift_mask = (r2_rec >= 0.55) & (np.abs(beta_rec) > 3e-4)
    idx_l = np.where(lift_mask)[0]
    n_l = len(idx_l)
    w78_l = np.hstack([wS_signed[idx_l], wT_signed[idx_l]])
    b_l = b_signed[idx_l]
    a_full_l = A_full_signed[idx_l]  # (n_l, 128) — FULL 128 dims -> 2.6x more rows than k_rest=49!

    N_lift = 360
    U_78 = rng.standard_normal((N_lift, dc + k_in))
    U_78 *= math.sqrt(d) / np.linalg.norm(U_78, axis=1, keepdims=True)
    Z_78 = U_78 @ ST_in.T
    delta_rest = (t_step * math.sqrt(d)) * T_rest.T  # (49, 127)
    J_fr = np.zeros((N_lift, d, k_rest), dtype=np.float64)
    for wi, eta in zip(w_ex, etas_j1):
        for s in range(0, N_lift, 8):
            e = min(N_lift, s + 8)
            bs = e - s
            za = Z_78[s:e]
            Zp = sc * (za[:, None, :] + delta_rest[None, :, :])
            Zm = sc * (za[:, None, :] - delta_rest[None, :, :])
            Zb = np.concatenate([Zp.reshape(bs * k_rest, p), Zm.reshape(bs * k_rest, p)], axis=0)
            q32 = (float(eta) * (Zb @ helper.basis_T))[:, None, :].astype(np.float32)
            y32 = helper._batched_eval(q32, max_tokens=2048)[:, 0, :].astype(np.float64)
            ge = y32 - q32[:, 0, :].astype(np.float64)
            Dr = ((ge[: bs * k_rest].reshape(bs, k_rest, d) - ge[bs * k_rest :].reshape(bs, k_rest, d)) / den).transpose(0, 2, 1)
            J_fr[s:e] += wi * Dr

    J_fr -= J_fr.mean(axis=0, keepdims=True)
    C_78 = gelu_prime_and_d2_fp64(U_78 @ w78_l.T + b_l[None, :])[0]
    C_78_c = C_78 - C_78.mean(axis=0, keepdims=True)

    # Exact closed-form GPU solve (NO radial lambda_a projection term without Final LN!)
    a_t = torch.from_numpy(a_full_l).to(dev, dtype=torch.float64)
    C78_t = torch.from_numpy(C_78_c).to(dev, dtype=torch.float64)
    Jfr_t = torch.from_numpy(J_fr).to(dev, dtype=torch.float64)
    H_rr = (a_t @ a_t.T) * (C78_t.T @ C78_t)
    H_rr = H_rr + torch.diag(torch.clamp(1e-6 * torch.diag(H_rr), min=1e-7))
    # G_rr[j, r] = sum_a C_78_c[a, j] * (a_full_l[j] @ J_fr[a, :, r])
    # Compute aJ[a, j, r] = sum_d a[j, d] * J_fr[a, d, r] via batched matmul -> then sum_a C_78_c[a, j] * aJ[a, j, r]
    G_rr = torch.zeros((n_l, k_rest), dtype=torch.float64, device=dev)
    for a_i in range(N_lift):
        G_rr += C78_t[a_i].unsqueeze(1) * (a_t @ Jfr_t[a_i])
    wRest_l = torch.linalg.solve(H_rr, G_rr).cpu().numpy()
    del a_t, C78_t, Jfr_t, H_rr, G_rr, J_fr
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    wRest_signed = np.zeros((n_ext, k_rest), dtype=np.float64)
    wRest_signed[idx_l] = wRest_l
    W_full = np.hstack([wS_signed, wT_signed, wRest_signed]) @ Q_sp.T  # (n_ext, 127)
    A_full = A_full_signed.copy()                                       # (n_ext, 128)

    # Exact zero-query full-128-dim total bias c_tot_full from G0_full (NO radial projection!)
    Phi_anc = gelu_and_prime_fp64(U_a @ wS_signed.T + b_signed[None, :])[0]
    c_tot_full = np.mean(G0_full - (Z_anc @ M_ov_sum_full.T) - (Phi_anc @ A_full), axis=0)
    del Phi_anc, G0_full
    if verbose:
        print(f"  [Stage 2D] {time.perf_counter()-t2d:.1f}s | Full-rank 78d W_rest (n_clean={n_l}, full-128d A already exact!)")

    W_pre = W_full.copy()
    b_pre = b_signed.copy()
    A_pre = A_full.copy()
    c_pre = c_tot_full.copy()

    # --- Step 2E: RTX 4090 GPU FP64 Full-128-Dim Psi-Decoupled LM-GNCG + Ghost-Pair Birth + Linear Sign Closure (P-60) ---
    W_p, b_p, A_p, c_p, rel0, rel1, it1, n_born = run_stage2e_psi_polish(
        helper,
        M_ov_sum_full,
        W_full,
        b_signed,
        A_full,
        c_tot_full,
        etas_g0=etas_g0,
        rng=rng,
        dev=dev,
        use_psi_gncg=use_psi_gncg,
        use_residual_birth=use_residual_birth,
        verbose=verbose,
    )

    return {
        "W_pre": W_pre,
        "b_pre": b_pre,
        "A_pre": A_pre,
        "c_tot_pre": c_pre,
        "W_pol": W_p,          # (3072, 127)
        "b_pol": b_p,          # (3072,)
        "A_pol": A_p,          # (3072, 128) FULL 128 dims!
        "c_tot_pol": c_p,      # (128,) FULL 128 dims!
        "n_ext_raw": int(n_ext),
        "n_pass1_raw": int(len(u1)),
        "n_pass2_added": int(added_p2),
        "n_born": int(n_born),
        "meta": {
            "s3072_noise_ratio": float(s_vals[m - 1] / max(noise_med, 1e-30)),
            "r2_med": float(np.median(r2_rec)),
            "g0_rel_pre": float(rel0),
            "g0_rel_post": float(rel1),
            "polish_iters": int(it1),
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(helper.oracle.calls - calls_start),
            "oracle_tokens": int(helper.oracle.tokens_queried - toks_start),
        },
    }


def _refit_affine_psi_gpu(
    Z_t: torch.Tensor,
    G0_t: torch.Tensor,
    W_np: np.ndarray,
    b_np: np.ndarray,
    A_np: np.ndarray,
    X_lin_full: torch.Tensor,
    XtX_full: torch.Tensor,
    dev: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact simultaneous closed-form least-squares refit of (L_cur, c_cur) after unit updates (`P-60`)."""
    N_off = Z_t.shape[0]
    with torch.no_grad():
        R_raw = G0_t.clone()
        Wt = torch.from_numpy(W_np.T).to(dev, dtype=torch.float64)
        bt = torch.from_numpy(b_np).to(dev, dtype=torch.float64)
        At = torch.from_numpy(A_np).to(dev, dtype=torch.float64)
        for s_i in range(0, N_off, 8192):
            e_i = min(N_off, s_i + 8192)
            pv, _ = _torch_psi_and_prime(Z_t[s_i:e_i] @ Wt + bt.unsqueeze(0))
            R_raw[s_i:e_i] -= pv @ At
        B_aff = torch.linalg.solve(XtX_full, X_lin_full.T @ R_raw)
        c_new = B_aff[0].cpu().numpy()
        L_new = B_aff[1:].T.cpu().numpy()
        del R_raw, Wt, bt, At, B_aff
    return L_new, c_new


def run_stage2e_psi_polish(
    helper: PreFLNOracleHelper,
    M_ov_sum_full: np.ndarray,
    W_full: np.ndarray,
    b_signed: np.ndarray,
    A_full: np.ndarray,
    c_tot_full: np.ndarray,
    *,
    etas_g0: Tuple[float, ...] = (48.0, 96.0),
    rng: np.random.Generator,
    dev: torch.device | None = None,
    use_psi_gncg: bool = True,
    use_residual_birth: bool = True,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, int, int]:
    """Step 2E (`P-60`): GPU FP64 Psi-Decoupled LM-GNCG + Affine-Orthogonal Schur-LOO/Parity-Ghost Birth + Sign Closure."""
    if dev is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = D_FULL
    p = P_CENT
    m = M_TOT
    t2e = time.perf_counter()
    N_off = 48000
    Z_off = rng.standard_normal((N_off, p))
    Z_off *= math.sqrt(d) / np.linalg.norm(Z_off, axis=1, keepdims=True)
    G0_off = helper.eval_G0_n1(Z_off, etas_g0)  # (48000, 128) at ~7.8e-5 FP32 floor!

    Z_t = torch.from_numpy(Z_off).to(dev, dtype=torch.float64)
    n_born = 0
    it1 = 0

    if use_psi_gncg:
        G0_t = torch.from_numpy(G0_off).to(dev, dtype=torch.float64)
        del Z_off, G0_off
        W_cur = W_full.copy()
        b_cur = b_signed.copy()
        A_cur = A_full.copy()
        # Handle any seed where R1SP returned > m or < m raw units before psi-polish
        if len(W_cur) > m:
            ord_s = np.argsort(-(np.linalg.norm(W_cur, axis=1) * np.linalg.norm(A_cur, axis=1)))[:m]
            W_cur, b_cur, A_cur = W_cur[ord_s], b_cur[ord_s], A_cur[ord_s]
        L_cur = M_ov_sum_full + 0.5 * (A_cur.T @ W_cur)
        c_cur = c_tot_full + 0.5 * (b_cur @ A_cur)

        W_cur, b_cur, A_cur, L_cur, c_cur, rel0, rel1, it_w = _gpu_lbfgs_psi_g0(
            W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
            max_iters=150, m_hist=80, verbose=verbose, label="Psi-Warm",
        )
        it1 += it_w
        W_cur, b_cur, A_cur, L_cur, c_cur, _, rel1, st_0 = _gpu_gncg_psi_g0(
            W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
            max_outer=12, cg_iters=45, lam_init=1e-3, verbose=verbose, label="Psi-GNCG0",
        )
        it1 += st_0

        if use_residual_birth:
            Z_sub_m = Z_t[:16384]
            scale_fac_m = float(N_off) / 16384.0
            Q_lin_sub, _ = torch.linalg.qr(
                torch.cat([torch.ones((16384, 1), dtype=torch.float64, device=dev), Z_sub_m], dim=1),
                mode="reduced",
            )
            X_lin_full = torch.cat([torch.ones((N_off, 1), dtype=torch.float64, device=dev), Z_t], dim=1)
            XtX_full = X_lin_full.T @ X_lin_full
            for br in range(14):
                a_n = np.linalg.norm(A_cur, axis=1)
                w_n = np.linalg.norm(W_cur, axis=1)
                med_a = float(np.median(a_n))
                with torch.no_grad():
                    Wc_t = torch.from_numpy(W_cur.T).to(dev, dtype=torch.float64)
                    bc_t = torch.from_numpy(b_cur).to(dev, dtype=torch.float64)
                    psi_s, _ = _torch_psi_and_prime(Z_sub_m @ Wc_t + bc_t.unsqueeze(0))
                    # Exact affine-orthogonal nonlinear component (strips fake linear energy from high-|b| ghosts!)
                    psi_s_c = psi_s - Q_lin_sub @ (Q_lin_sub.T @ psi_s)
                    psi_n2 = torch.sum(psi_s_c * psi_s_c, dim=0).cpu().numpy() * scale_fac_m
                    psi_raw_n2 = torch.sum(psi_s * psi_s, dim=0).cpu().numpy() * scale_fac_m
                    rho_nl = psi_n2 / np.maximum(psi_raw_n2, 1e-18)
                    e_nl = (a_n ** 2) * psi_n2
                med_e = float(np.median(e_nl))

                Wu = W_cur / np.maximum(w_n[:, None], 1e-30)
                Au = A_cur / np.maximum(a_n[:, None], 1e-30)
                cosA = Au @ Au.T
                cosW = Wu @ Wu.T
                np.fill_diagonal(cosA, 0.0)

                bad = set()
                merged_dups = 0
                iu, ju = np.where((np.triu(cosA, k=1) > 0.92) & (np.abs(np.triu(cosW, k=1)) > 0.92))
                for i_d, j_d in zip(iu, ju):
                    if i_d in bad or j_d in bad:
                        continue
                    sgn_w = 1.0 if cosW[i_d, j_d] >= 0.0 else -1.0
                    if abs(b_cur[i_d] - sgn_w * b_cur[j_d]) < 0.25:
                        keep_i, drop_i = (int(i_d), int(j_d)) if a_n[i_d] >= a_n[j_d] else (int(j_d), int(i_d))
                        sgn_kd = 1.0 if cosW[keep_i, drop_i] >= 0.0 else -1.0
                        wk = a_n[keep_i] / max(a_n[keep_i] + a_n[drop_i], 1e-30)
                        W_cur[keep_i] = wk * W_cur[keep_i] + (1.0 - wk) * (sgn_kd * W_cur[drop_i])
                        b_cur[keep_i] = wk * b_cur[keep_i] + (1.0 - wk) * (sgn_kd * b_cur[drop_i])
                        A_cur[keep_i] = A_cur[keep_i] + A_cur[drop_i]
                        bad.add(drop_i)
                        merged_dups += 1

                cancelled_pairs = 0
                iu_c, ju_c = np.where((np.triu(cosA, k=1) < -0.92) & (np.abs(np.triu(cosW, k=1)) > 0.95))
                for i_c, j_c in zip(iu_c, ju_c):
                    if i_c in bad or j_c in bad:
                        continue
                    with torch.no_grad():
                        ti = torch.outer(psi_s_c[:, i_c], torch.from_numpy(A_cur[i_c]).to(dev, dtype=torch.float64))
                        tj = torch.outer(psi_s_c[:, j_c], torch.from_numpy(A_cur[j_c]).to(dev, dtype=torch.float64))
                        net_e = float(torch.sum((ti + tj) ** 2).item()) * scale_fac_m
                        sum_e = e_nl[i_c] + e_nl[j_c]
                        if net_e < 0.15 * sum_e and net_e < 0.12 * med_e:
                            bad.add(int(i_c)); bad.add(int(j_c)); cancelled_pairs += 1

                for j in range(len(W_cur)):
                    if j not in bad and (
                        a_n[j] < 0.18 * med_a
                        or e_nl[j] < 0.015 * med_e
                        or rho_nl[j] < 5e-4
                        or a_n[j] > 10.0 * med_a
                    ):
                        bad.add(j)

                # Exact GELU Linear-Parity Collinear Dipole Escape (P-60): once G_0 is converged
                # (< 2.5e-3), any genuine GELU neuron satisfies |s_cont[j]| ~= 1 in
                # 0.5*sum s_j a_j w_j^T = L_cur - M_ov_sum_full. Collinear pairs with |s_cont[j]| < 0.45
                # flag a wrong-b-sign dipole trap and are escaped via multi-valley 2-unit psi refit
                # (strictly monotone: accepts collapse-to-1 if err <= 1.02*base, or 2-unit escape ONLY
                # if err < 0.985*base -> guaranteed loop-free!). Isolated weak units are left strictly
                # to monotone Schur-LOO Opt-Exchange below (never blindly pruned).
                parity_ghosts = 0
                escaped_dipoles = 0
                if len(bad) == 0 and 1.6e-4 < rel1 < 2.5e-3:
                    with torch.no_grad():
                        A_pt = torch.from_numpy(A_cur).to(dev, dtype=torch.float64)
                        W_pt = torch.from_numpy(W_cur).to(dev, dtype=torch.float64)
                        L_pt = torch.from_numpy(L_cur - M_ov_sum_full).to(dev, dtype=torch.float64)
                        H_ps = 0.25 * (A_pt @ A_pt.T) * (W_pt @ W_pt.T)
                        g_ps = 0.5 * torch.sum((A_pt @ L_pt) * W_pt, dim=1)
                        s_pc = torch.linalg.solve(
                            H_ps + 1e-8 * torch.eye(len(W_cur), dtype=torch.float64, device=dev), g_ps
                        ).cpu().numpy()
                        del A_pt, W_pt, L_pt, H_ps, g_ps
                    abs_sc = np.abs(s_pc)
                    viol = np.where(abs_sc < 0.45)[0]
                    if len(viol) > 0:
                        viol = viol[np.argsort(abs_sc[viol])[:4]]
                        handled = set()
                        R_nl_sub = None
                        for vj_raw in viol:
                            vj = int(vj_raw)
                            if vj in handled or vj in bad:
                                continue
                            # Search for strongest collinear partner (|cosW| > 0.70 and |cosA| > 0.70)
                            cW_row = np.abs(cosW[vj]).copy()
                            cA_row = np.abs(cosA[vj])
                            cW_row[vj] = 0.0
                            for h_i in handled:
                                cW_row[h_i] = 0.0
                            for b_i in bad:
                                cW_row[b_i] = 0.0
                            cand_mask = (cW_row > 0.70) & (cA_row > 0.70)
                            if np.any(cand_mask):
                                nb = int(np.argmax(np.where(cand_mask, cW_row, -1.0)))
                                if R_nl_sub is None:
                                    with torch.no_grad():
                                        R_sub = G0_t[:16384] - psi_s @ torch.from_numpy(A_cur).to(dev, dtype=torch.float64)
                                        R_nl_sub = R_sub - Q_lin_sub @ (Q_lin_sub.T @ R_sub)
                                base_e, best_e, p1, p2 = _escape_psi_dipole_gpu(
                                    Z_sub_m, R_nl_sub,
                                    W_cur[nb], float(b_cur[nb]), A_cur[nb],
                                    W_cur[vj], float(b_cur[vj]), A_cur[vj],
                                    dev, Q_lin_sub,
                                )
                                w1_n, b1_n, a1_n = p1
                                w2_n, b2_n, a2_n = p2
                                na1, na2 = float(np.linalg.norm(a1_n)), float(np.linalg.norm(a2_n))
                                is_collapse = min(na1, na2) < 0.18 * med_a
                                if (is_collapse and best_e < base_e * 1.02) or (not is_collapse and best_e < base_e * 0.985):
                                    handled.add(nb); handled.add(vj)
                                    if is_collapse:
                                        w_k, b_k, a_k = (w1_n, b1_n, a1_n) if na1 >= na2 else (w2_n, b2_n, a2_n)
                                        W_cur[nb], b_cur[nb], A_cur[nb] = w_k, b_k, a_k
                                        bad.add(vj)
                                        parity_ghosts += 1
                                        if verbose:
                                            print(
                                                f"  [Stage 2E Parity-Dipole Rnd {br+1}] collapsed fake dipole ({nb},{vj}) "
                                                f"[|s|={abs_sc[vj]:.3f}, err {base_e:.3f}->{best_e:.3f}] -> kept 1 unit + freed slot {vj}"
                                            )
                                    else:
                                        W_cur[nb], b_cur[nb], A_cur[nb] = w1_n, b1_n, a1_n
                                        W_cur[vj], b_cur[vj], A_cur[vj] = w2_n, b2_n, a2_n
                                        escaped_dipoles += 1
                                        if verbose:
                                            print(
                                                f"  [Stage 2E Parity-Dipole Rnd {br+1}] escaped wrong-valley dipole ({nb},{vj}) "
                                                f"[|s|={abs_sc[vj]:.3f}, err {base_e:.3f}->{best_e:.3f}, ||a||=({na1:.3f},{na2:.3f})]"
                                            )
                                    # Refresh R_nl_sub incrementally if another dipole follows
                                    with torch.no_grad():
                                        Wc_t = torch.from_numpy(W_cur.T).to(dev, dtype=torch.float64)
                                        bc_t = torch.from_numpy(b_cur).to(dev, dtype=torch.float64)
                                        psi_s, _ = _torch_psi_and_prime(Z_sub_m @ Wc_t + bc_t.unsqueeze(0))
                                        R_sub = G0_t[:16384] - psi_s @ torch.from_numpy(A_cur).to(dev, dtype=torch.float64)
                                        R_nl_sub = R_sub - Q_lin_sub @ (Q_lin_sub.T @ R_sub)

                keep_mask = np.ones(len(W_cur), dtype=bool)
                for bi in bad:
                    keep_mask[bi] = False
                idx_keep = np.where(keep_mask)[0]

                with torch.no_grad():
                    R_t = G0_t.clone()
                    Wk_t = torch.from_numpy(W_cur[idx_keep].T).to(dev, dtype=torch.float64)
                    bk_t = torch.from_numpy(b_cur[idx_keep]).to(dev, dtype=torch.float64)
                    Ak_t = torch.from_numpy(A_cur[idx_keep]).to(dev, dtype=torch.float64)
                    for s_i in range(0, N_off, 8192):
                        e_i = min(N_off, s_i + 8192)
                        pv, _ = _torch_psi_and_prime(Z_t[s_i:e_i] @ Wk_t + bk_t.unsqueeze(0))
                        R_t[s_i:e_i] -= pv @ Ak_t
                    B_aff = torch.linalg.solve(XtX_full, X_lin_full.T @ R_t)
                    R_t -= X_lin_full @ B_aff
                    c_cur = B_aff[0].cpu().numpy()
                    L_cur = B_aff[1:].T.cpu().numpy()

                n_need = m - len(idx_keep)
                if n_need == 0 and escaped_dipoles > 0:
                    del R_t
                    L_cur, c_cur = _refit_affine_psi_gpu(Z_t, G0_t, W_cur, b_cur, A_cur, X_lin_full, XtX_full, dev)
                    W_cur, b_cur, A_cur, L_cur, c_cur, _, rel1, st_b = _gpu_gncg_psi_g0(
                        W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
                        max_outer=14, cg_iters=55, lam_init=1e-4, verbose=verbose, label=f"Psi-GNCG-D{br+1}",
                    )
                    it1 += st_b
                    if rel1 < 1.0e-4:
                        break
                    continue
                if n_need == 0 and rel1 > 1.6e-4:
                    # Exact Black-Box Affine-Orthogonal Schur-LOO + Rank-2 Optimal-Merge Energy Exchange (P-60):
                    # Compares (1) exact Schur Leave-One-Out removal cost Delta_LOO(j) = ||a_j||^2 / (H_psi^{-1})_{jj}
                    # (exposing standalone high-|b| ghosts and k-way collinear duplicates) and (2) exact rank-2
                    # nonlinear pair merge cost against the best affine-orthogonal born neuron gain g_b!
                    with torch.no_grad():
                        H_psi = psi_s_c.T @ psi_s_c
                        jit_h = 1e-10 * float(torch.mean(torch.diag(H_psi)).item())
                        H_psi_inv = torch.linalg.inv(
                            H_psi + jit_h * torch.eye(len(W_cur), dtype=torch.float64, device=dev)
                        )
                        d_hinv = torch.clamp(torch.diag(H_psi_inv), min=1e-18).cpu().numpy()
                        loo_costs = (np.sum(A_cur * A_cur, axis=1) / d_hinv) * scale_fac_m
                    weak_j = int(np.argmin(loo_costs))
                    cost_weak = float(loo_costs[weak_j])
                    iu_m, ju_m = np.where((np.abs(np.triu(cosW, k=1)) > 0.72) & (np.abs(np.triu(cosA, k=1)) > 0.70))
                    best_mc, best_mp, best_mpar = float("inf"), None, None
                    for i_p, j_p in zip(iu_m, ju_m):
                        c_m, wm, bm, am = _opt_merge_psi_pair_gpu(
                            Z_sub_m, W_cur[i_p], float(b_cur[i_p]), A_cur[i_p],
                            W_cur[j_p], float(b_cur[j_p]), A_cur[j_p], scale_fac_m, dev,
                            Q_lin_sub=Q_lin_sub,
                        )
                        if c_m < best_mc:
                            best_mc, best_mp, best_mpar = c_m, (int(i_p), int(j_p)), (wm, bm, am)
                    w_b, b_b, a_b, g_b = _birth_one_psi_neuron_gpu(Z_t, R_t, rng, Q_lin_sub=Q_lin_sub)
                    cost_min = min(cost_weak, best_mc)
                    if g_b > 1.15 * cost_min:
                        if best_mc < cost_weak and best_mp is not None and best_mpar is not None:
                            i_p, j_p = best_mp
                            wm, bm, am = best_mpar
                            if verbose:
                                print(
                                    f"  [Stage 2E Opt-Exchange Rnd {br+1}] merging split pair ({i_p},{j_p}) "
                                    f"[merge_cost={best_mc:.3e} < birth_gain={g_b:.3e} < loo={cost_weak:.3e}] + birthing 1 unit"
                                )
                            W_cur[i_p], b_cur[i_p], A_cur[i_p] = wm, bm, am
                            W_cur[j_p], b_cur[j_p], A_cur[j_p] = w_b, b_b, a_b
                        else:
                            if verbose:
                                print(
                                    f"  [Stage 2E Opt-Exchange Rnd {br+1}] Schur-LOO replacing unit {weak_j} "
                                    f"[loo_cost={cost_weak:.3e} < birth_gain={g_b:.3e}] + birthing 1 unit"
                                )
                            # Exact closed-form Schur update of A_{-weak_j} before inserting the born unit
                            col_w = H_psi_inv[:, weak_j].cpu().numpy()
                            A_cur = A_cur - np.outer(col_w / float(col_w[weak_j]), A_cur[weak_j])
                            W_cur[weak_j], b_cur[weak_j], A_cur[weak_j] = w_b, b_b, a_b
                        n_born += 1
                        del R_t, H_psi, H_psi_inv
                        L_cur, c_cur = _refit_affine_psi_gpu(Z_t, G0_t, W_cur, b_cur, A_cur, X_lin_full, XtX_full, dev)
                        W_cur, b_cur, A_cur, L_cur, c_cur, _, rel1, st_b = _gpu_gncg_psi_g0(
                            W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
                            max_outer=16, cg_iters=60, lam_init=1e-4, verbose=verbose, label=f"Psi-GNCG-E{br+1}",
                        )
                        it1 += st_b
                        if rel1 < 1.0e-4:
                            break
                        continue
                    else:
                        del R_t, H_psi, H_psi_inv; break
                if n_need <= 0:
                    del R_t; break

                if verbose:
                    rel_R = float(torch.linalg.norm(R_t).item() / max(float(torch.linalg.norm(G0_t).item()), 1e-30))
                    print(f"  [Stage 2E Psi-Birth Rnd {br+1}] merged_dups={merged_dups}, cancelled_pairs={cancelled_pairs}, bad={len(bad)}, spawning n_need={n_need} (rel_R={rel_R:.4e})")
                W_b_l, b_b_l, A_b_l = [], [], []
                for _kb in range(n_need):
                    w_b, b_b, a_b, _gb = _birth_one_psi_neuron_gpu(Z_t, R_t, rng, Q_lin_sub=Q_lin_sub)
                    W_b_l.append(w_b); b_b_l.append(b_b); A_b_l.append(a_b)
                    with torch.no_grad():
                        pv, _ = _torch_psi_and_prime(Z_t @ torch.from_numpy(w_b).to(dev, dtype=torch.float64) + float(b_b))
                        R_t -= torch.outer(pv, torch.from_numpy(a_b).to(dev, dtype=torch.float64))
                        R_t -= X_lin_full @ torch.linalg.solve(XtX_full, X_lin_full.T @ R_t)
                W_cur = np.vstack([W_cur[idx_keep], np.stack(W_b_l)])
                b_cur = np.concatenate([b_cur[idx_keep], np.array(b_b_l)])
                A_cur = np.vstack([A_cur[idx_keep], np.stack(A_b_l)])
                n_born += n_need
                del R_t
                L_cur, c_cur = _refit_affine_psi_gpu(Z_t, G0_t, W_cur, b_cur, A_cur, X_lin_full, XtX_full, dev)
                W_cur, b_cur, A_cur, L_cur, c_cur, _, rel1, st_b = _gpu_gncg_psi_g0(
                    W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
                    max_outer=14, cg_iters=55, lam_init=1e-4, verbose=verbose, label=f"Psi-GNCG-B{br+1}",
                )
                it1 += st_b
                if rel1 < 1.0e-4:
                    break

        if len(W_cur) < m:
            n_pad = m - len(W_cur)
            W_cur = np.vstack([W_cur, rng.normal(scale=0.05, size=(n_pad, p))])
            b_cur = np.concatenate([b_cur, np.zeros(n_pad, dtype=np.float64)])
            A_cur = np.vstack([A_cur, rng.normal(scale=1e-4, size=(n_pad, d))])

        W_cur, b_cur, A_cur, L_cur, c_cur, _, rel1, st_f = _gpu_gncg_psi_g0(
            W_cur, b_cur, A_cur, L_cur, c_cur, Z_t, G0_t,
            max_outer=10, cg_iters=60, lam_init=3e-5, verbose=verbose, label="Psi-GNCG-Final",
        )
        it1 += st_f

        # Exact One-Shot Linear Sign Closure (0.5 * sum_j s_j a_j w_j^T = L_cur - M_ov_sum_full)
        L_ffn_obs = L_cur - M_ov_sum_full
        A_t = torch.from_numpy(A_cur).to(dev, dtype=torch.float64)
        W_t = torch.from_numpy(W_cur).to(dev, dtype=torch.float64)
        L_t = torch.from_numpy(L_ffn_obs).to(dev, dtype=torch.float64)
        H_s = 0.25 * (A_t @ A_t.T) * (W_t @ W_t.T)
        g_s = 0.5 * torch.sum((A_t @ L_t) * W_t, dim=1)
        s_cont = torch.linalg.solve(H_s + 1e-8 * torch.eye(m, dtype=torch.float64, device=dev), g_s).cpu().numpy()
        s_hat = np.where(s_cont >= 0.0, 1.0, -1.0)
        s_t = torch.from_numpy(s_hat).to(dev, dtype=torch.float64)
        diag_H = torch.diag(H_s)
        for _ in range(8):
            df = -4.0 * s_t * ((H_s @ s_t) - g_s - diag_H * s_t)
            mv, bj = torch.min(df, dim=0)
            if float(mv.item()) >= -1e-12:
                break
            s_t[bj] = -s_t[bj]
        s_hat = s_t.cpu().numpy()
        W_p = s_hat[:, None] * W_cur
        b_p = s_hat * b_cur
        A_p = A_cur.copy()
        c_p = c_cur - 0.5 * (b_p @ A_p)
        if verbose:
            print(f"  [Linear Sign Closure] |s_cont| min={np.min(np.abs(s_cont)):.3f}, p01={np.percentile(np.abs(s_cont), 1):.3f}, med={np.median(np.abs(s_cont)):.3f}")
        del Z_t, G0_t, A_t, W_t, L_t, H_s, g_s, s_t
    else:
        Y_ffn_off = G0_off - (Z_off @ M_ov_sum_full.T)
        del G0_off, Z_off
        Y_t = torch.from_numpy(Y_ffn_off).to(dev, dtype=torch.float64)
        del Y_ffn_off
        W_p, b_p, A_p, c_p, rel0, rel1, it1 = _gpu_lbfgs_g0_full128(
            W_full, b_signed, A_full, c_tot_full, Z_t, Y_t,
            max_iters=220, m_hist=80, verbose=verbose, label="G0-Pass1",
        )
        if len(W_p) < m:
            n_pad = m - len(W_p)
            W_p = np.vstack([W_p, rng.normal(scale=0.05, size=(n_pad, p))])
            b_p = np.concatenate([b_p, np.zeros(n_pad, dtype=np.float64)])
            A_p = np.vstack([A_p, rng.normal(scale=1e-4, size=(n_pad, d))])
        W_p, b_p, A_p, c_p, _, rel1, it_b = _gpu_lbfgs_g0_full128(
            W_p, b_p, A_p, c_p, Z_t, Y_t,
            max_iters=300, m_hist=100, verbose=verbose, label="G0-Pass2",
        )
        it1 += it_b
        del Z_t, Y_t

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    if verbose:
        print(f"  [Stage 2E] {time.perf_counter()-t2e:.1f}s ({it1} total iters/steps, n_born={n_born}) | full-128d G0_rel: {rel0:.4e} -> {rel1:.4e}")
    return W_p, b_p, A_p, c_p, rel0, rel1, it1, n_born
