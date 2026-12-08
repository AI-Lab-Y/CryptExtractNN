"""Stage 4 (Phase-4 Strict-L3): RTX 4090 GPU FP64 Multi-Scale Pure Zero-Cliff + Randomized Nystrom-PCG +
Overdetermined Exact Per-Token Cauchy-L-BFGS Polish (`P-62`, `P-63`, `P-64`, `P-65`), Interleaved
with `Stage 3.5-v2` Mean-Centered GN-Quadratic Exact Discrete Layer-Swap Search (`P-61`).

Targets all `1,179,067` lossless full-128-dim canonical parameters of real pretrained
`EleutherAI/pythia-14m` (`X_0 -> X_6`).

ZERO-LEAKAGE CONTRACT (TRACK_SPEC.md §7.2):
  - 100% of Stage 4 training, validation, and Stage 3.5 swap-probe batches are generated EXCLUSIVELY
    from pure random synthetic Gaussian / mean-shift continuous vectors (`rng.standard_normal`).
  - `embed_in` (`RealTok`), `final_layer_norm`, and `embed_out` are NEVER imported, loaded, or accessed.
  - 100% of online target queries go strictly through `RealPythia14MPreFLNFP32Oracle` (shared_tools-audited
    native IEEE-754 `np.float32`, zero GPU TF32 ambiguity).
  - Offline optimization runs on RTX 4090 GPU in pure IEEE-754 `torch.float64` (zero SciPy).
"""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD

from prefln_oracle_helper_p5 import (
    angles_from_rotary_base,
    ANGLES,
    B_ROT,
    D_FULL,
    EPS_LN,
    H_L,
    HR_DIM,
    INV_SQRT2,
    L_LAYERS,
    M_L,
    P_CENT,
    R_HEAD,
)
from stage3_p5 import run_stage35_gpu_discrete_swap_search
from target_pythia14m_prefln_fp32_p5 import Pythia14MPreFLNFP32Oracle

LAYER_STRIDE = (
    HR_DIM * P_CENT        # Q2: 16,256
    + HR_DIM               # bq2: 128
    + HR_DIM * P_CENT      # K2: 16,256
    + H_L * 2 * B_ROT      # bk_rot: 32
    + HR_DIM * P_CENT      # V2: 16,256
    + HR_DIM * D_FULL      # O_full: 16,384 (FULL 128 dims!)
    + M_L * P_CENT         # W2: 65,024
    + M_L                  # b2: 512
    + M_L * D_FULL         # A_full: 65,536 (FULL 128 dims!)
    + P_CENT               # c_p: 127
)  # = 196,511
N_PARAMS = L_LAYERS * LAYER_STRIDE + 1  # = 1,179,067 exact identifiable canonical DOFs!


def _gpu_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------- Exact 1,179,067 Pack / Unpack, Cumulative S-Basis & 169-Block Slices ---------------- #

def pack_full128_canonical(layers: List[Dict[str, np.ndarray]]) -> np.ndarray:
    out = np.empty(N_PARAMS, dtype=np.float64)
    o = 0
    for ly in layers:
        for arr in (
            ly["Q2"],
            ly["bq2"],
            ly["K2"],
            ly["bk2"].reshape(H_L, R_HEAD)[:, : 2 * B_ROT],
            ly["V2"],
            ly["O_full"],
            ly["W2"],
            ly["b2"],
            ly["A_full"],
            ly["c_p"],
        ):
            flat = np.asarray(arr, dtype=np.float64).ravel()
            out[o : o + len(flat)] = flat
            o += len(flat)
    out[o] = float(np.mean(layers[-1]["c_canon_full"]))
    o += 1
    assert o == N_PARAMS
    return out


def unpack_full128_canonical(theta: np.ndarray, basis: np.ndarray) -> List[Dict[str, np.ndarray]]:
    out = []
    o = 0
    c_mean_sum = float(theta[-1])
    for l_idx in range(L_LAYERS):
        Q2 = theta[o : o + HR_DIM * P_CENT].reshape(HR_DIM, P_CENT).copy(); o += HR_DIM * P_CENT
        bq2 = theta[o : o + HR_DIM].copy(); o += HR_DIM
        K2 = theta[o : o + HR_DIM * P_CENT].reshape(HR_DIM, P_CENT).copy(); o += HR_DIM * P_CENT
        bk_rot = theta[o : o + H_L * 2 * B_ROT].reshape(H_L, 2 * B_ROT); o += H_L * 2 * B_ROT
        bk2 = np.zeros((H_L, R_HEAD), dtype=np.float64)
        bk2[:, : 2 * B_ROT] = bk_rot
        V2 = theta[o : o + HR_DIM * P_CENT].reshape(HR_DIM, P_CENT).copy(); o += HR_DIM * P_CENT
        O_full = theta[o : o + HR_DIM * D_FULL].reshape(HR_DIM, D_FULL).copy(); o += HR_DIM * D_FULL
        W2 = theta[o : o + M_L * P_CENT].reshape(M_L, P_CENT).copy(); o += M_L * P_CENT
        b2 = theta[o : o + M_L].copy(); o += M_L
        A_full = theta[o : o + M_L * D_FULL].reshape(M_L, D_FULL).copy(); o += M_L * D_FULL
        c_p = theta[o : o + P_CENT].copy(); o += P_CENT
        c_full = c_p @ basis.T
        if l_idx == L_LAYERS - 1:
            c_full = c_full + c_mean_sum
        out.append({
            "Q2": Q2, "bq2": bq2, "K2": K2, "bk2": bk2.ravel(), "V2": V2, "O_full": O_full,
            "W2": W2, "b2": b2, "A_full": A_full, "c_p": c_p, "c_canon_full": c_full,
        })
    assert o + 1 == N_PARAMS
    return out


def block_slices_per_head_169() -> Tuple[List[Tuple[int, int, str, int]], List[Tuple[int, int]]]:
    """169-block partition: per-head (Q, bq, K, bk, V, O_full) + per-layer (W, b, A_full, c_p) + c_mean_sum."""
    slices: List[Tuple[int, int, str, int]] = []
    c_slices: List[Tuple[int, int]] = []
    o = 0
    for l_idx in range(L_LAYERS):
        for h in range(H_L):
            sz = R_HEAD * P_CENT; slices.append((o, o + sz, f"Q_h{h}", l_idx)); o += sz
        for h in range(H_L):
            sz = R_HEAD; slices.append((o, o + sz, f"bq_h{h}", l_idx)); o += sz
        for h in range(H_L):
            sz = R_HEAD * P_CENT; slices.append((o, o + sz, f"K_h{h}", l_idx)); o += sz
        for h in range(H_L):
            sz = 2 * B_ROT; slices.append((o, o + sz, f"bk_h{h}", l_idx)); o += sz
        for h in range(H_L):
            sz = R_HEAD * P_CENT; slices.append((o, o + sz, f"V_h{h}", l_idx)); o += sz
        for h in range(H_L):
            sz = R_HEAD * D_FULL; slices.append((o, o + sz, f"O_h{h}", l_idx)); o += sz
        for nm, sz in (("W", M_L * P_CENT), ("b", M_L), ("A", M_L * D_FULL), ("c", P_CENT)):
            slices.append((o, o + sz, nm, l_idx))
            if nm == "c":
                c_slices.append((o, o + sz))
            o += sz
    slices.append((o, o + 1, "c_mean", L_LAYERS - 1))
    o += 1
    assert o == N_PARAMS and len(slices) == 169
    return slices, c_slices


def indices_by_prefix(slices: List[Tuple[int, int, str, int]], prefixes: set) -> np.ndarray:
    idx = []
    for s0, s1, nm, _ in slices:
        pref = nm.split("_")[0] if nm != "c_mean" else "c_mean"
        if pref in prefixes:
            idx.append(np.arange(s0, s1))
    return np.concatenate(idx)


def c_to_S_t(th_c: torch.Tensor, c_slices: List[Tuple[int, int]]) -> torch.Tensor:
    th_S = th_c.clone()
    acc = torch.zeros(P_CENT, dtype=torch.float64, device=th_c.device)
    for s0, s1 in c_slices:
        acc = acc + th_c[s0:s1]
        th_S[s0:s1] = acc
    return th_S


def S_to_c_t(th_S: torch.Tensor, c_slices: List[Tuple[int, int]]) -> torch.Tensor:
    th_c = th_S.clone()
    prev = torch.zeros(P_CENT, dtype=torch.float64, device=th_S.device)
    for s0, s1 in c_slices:
        cur = th_S[s0:s1]
        th_c[s0:s1] = cur - prev
        prev = cur
    return th_c


def grad_c_to_S_inplace_t(grad: torch.Tensor, c_slices: List[Tuple[int, int]]) -> None:
    for l_idx in range(len(c_slices) - 1):
        s0, s1 = c_slices[l_idx]
        n0, n1 = c_slices[l_idx + 1]
        grad[s0:s1] -= grad[n0:n1]


# ---------------- GPU FP64 Differentiable Forward (Full 128-Dim X_0 -> X_6, fwAD-Compatible!) ---------------- #

def _slice_views_t(theta: torch.Tensor, U_T: torch.Tensor):
    views = []
    o = 0
    c_mean_sum = theta[-1]
    for l_idx in range(L_LAYERS):
        Q2 = theta[o : o + HR_DIM * P_CENT].view(HR_DIM, P_CENT); o += HR_DIM * P_CENT
        bq2 = theta[o : o + HR_DIM]; o += HR_DIM
        K2 = theta[o : o + HR_DIM * P_CENT].view(HR_DIM, P_CENT); o += HR_DIM * P_CENT
        bk_rot = theta[o : o + H_L * 2 * B_ROT].view(H_L, 2 * B_ROT); o += H_L * 2 * B_ROT
        V2 = theta[o : o + HR_DIM * P_CENT].view(HR_DIM, P_CENT); o += HR_DIM * P_CENT
        O_full = theta[o : o + HR_DIM * D_FULL].view(HR_DIM, D_FULL); o += HR_DIM * D_FULL
        W2 = theta[o : o + M_L * P_CENT].view(M_L, P_CENT); o += M_L * P_CENT
        b2 = theta[o : o + M_L]; o += M_L
        A_full = theta[o : o + M_L * D_FULL].view(M_L, D_FULL); o += M_L * D_FULL
        c_p = theta[o : o + P_CENT]; o += P_CENT
        c_full = c_p @ U_T
        if l_idx == L_LAYERS - 1:
            c_full = c_full + c_mean_sum
        views.append((Q2, bq2, K2, bk_rot, V2, O_full, W2, b2, A_full, c_full))
    return views


def _forward_chunk_gpu(views, U_t: torch.Tensor, ch: dict) -> torch.Tensor:
    B, n, Bn = ch["B"], ch["n"], ch["Bn"]
    mask, cos_sin = ch["mask"], ch["cos_sin"]
    inv_sr = 1.0 / math.sqrt(R_HEAD)
    H = ch["X"]
    for Q2, bq2, K2, bk_rot, V2, O_full, W2, b2, A_full, c_full in views:
        S = (H.reshape(Bn, D_FULL) @ U_t).view(B, n, P_CENT)
        var = torch.sum(S * S, dim=2, keepdim=True) / float(D_FULL)
        Z2 = (S * torch.rsqrt(var + EPS_LN)).reshape(Bn, P_CENT)
        if n == 1:
            att = (Z2 @ V2.T) @ O_full
        else:
            q = (Z2 @ Q2.T + bq2.unsqueeze(0)).view(B, n, H_L, R_HEAD).transpose(1, 2)
            k_lin = (Z2 @ K2.T).view(B, n, H_L, R_HEAD).transpose(1, 2)
            k_rot_in = k_lin[:, :, :, : 2 * B_ROT] + bk_rot.view(1, H_L, 1, 2 * B_ROT)
            k_pass = k_lin[:, :, :, 2 * B_ROT :]
            q_rot_in = q[:, :, :, : 2 * B_ROT]
            q_pass = q[:, :, :, 2 * B_ROT :]

            co_all, si_all = cos_sin
            qa, qb = q_rot_in[:, :, :, :B_ROT], q_rot_in[:, :, :, B_ROT:]
            q_rot = torch.cat([co_all * qa - si_all * qb, si_all * qa + co_all * qb], dim=-1)
            ka, kb = k_rot_in[:, :, :, :B_ROT], k_rot_in[:, :, :, B_ROT:]
            k_rot = torch.cat([co_all * ka - si_all * kb, si_all * ka + co_all * kb], dim=-1)

            q_full = torch.cat([q_rot, q_pass], dim=-1)
            k_full = torch.cat([k_rot, k_pass], dim=-1)
            v = (Z2 @ V2.T).view(B, n, H_L, R_HEAD).transpose(1, 2)

            scores = (q_full @ k_full.transpose(-1, -2)) * inv_sr
            scores = scores.masked_fill(mask, float("-inf"))
            P = torch.softmax(scores, dim=-1)
            att = (P @ v).transpose(1, 2).reshape(Bn, HR_DIM) @ O_full
        pre = Z2 @ W2.T + b2.unsqueeze(0)
        act = 0.5 * pre * (1.0 + torch.erf(pre * INV_SQRT2))
        ffn = act @ A_full
        H = H + (ffn + att).view(B, n, D_FULL) + c_full.view(1, 1, D_FULL)
    return H


def make_gpu_chunks(
    X_bnd: np.ndarray,
    Y_bnd: np.ndarray,
    seq_w: np.ndarray,
    dev: torch.device,
    *,
    max_tokens_per_chunk: int = 4096,
    angles: Sequence[float] = ANGLES,
) -> List[dict]:
    B, n, _ = X_bnd.shape
    if n > 1:
        mask = torch.triu(torch.ones((n, n), dtype=torch.bool, device=dev), diagonal=1)
        pos = torch.arange(n, dtype=torch.float64, device=dev)
        ang = torch.outer(pos, torch.tensor(angles, dtype=torch.float64, device=dev))
        cos_sin = (torch.cos(ang).view(1, 1, n, B_ROT), torch.sin(ang).view(1, 1, n, B_ROT))
    else:
        mask, cos_sin = None, None
    step = max(1, max_tokens_per_chunk // n)
    out = []
    for s in range(0, B, step):
        e = min(B, s + step)
        bc = e - s
        out.append({
            "X": torch.from_numpy(np.ascontiguousarray(X_bnd[s:e].astype(np.float64))).to(dev, dtype=torch.float64),
            "Y": torch.from_numpy(np.ascontiguousarray(Y_bnd[s:e].astype(np.float64))).to(dev, dtype=torch.float64),
            "w": torch.from_numpy(np.ascontiguousarray(seq_w[s:e].astype(np.float64))).to(dev, dtype=torch.float64),
            "B": bc, "n": n, "Bn": bc * n,
            "mask": mask, "cos_sin": cos_sin,
        })
    return out


# ---------------- Exact VJP, Forward-AD JVP & GvP Mathematical Self-Checks ---------------- #

def verify_gpu_vjp_gradient(basis: np.ndarray, seed: int = 123) -> float:
    """Self-test checking exact PyTorch FP64 autograd VJP vs central FD across all 11 canonical block types."""
    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    th0 = torch.from_numpy(0.06 * rng.standard_normal(N_PARAMS)).to(dev, dtype=torch.float64)
    U_t = torch.from_numpy(basis).to(dev, dtype=torch.float64)
    U_T = U_t.T.contiguous()
    X_s = rng.standard_normal((2, 6, D_FULL))
    Y_s = rng.standard_normal((2, 6, D_FULL))
    wb = np.array([0.4, 0.6], dtype=np.float64) / float(np.sum(Y_s * Y_s))
    ch = make_gpu_chunks(X_s, Y_s, wb, dev, max_tokens_per_chunk=64)[0]

    def loss_only(tv: torch.Tensor) -> float:
        with torch.no_grad():
            pred = _forward_chunk_gpu(_slice_views_t(tv, U_T), U_t, ch)
            diff = pred - ch["Y"]
            return 0.5 * float(torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff)).item())

    th_g = th0.clone().requires_grad_(True)
    pred = _forward_chunk_gpu(_slice_views_t(th_g, U_T), U_t, ch)
    diff = pred - ch["Y"]
    loss = 0.5 * torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff))
    loss.backward()
    g_an = th_g.grad.detach().cpu().numpy()

    slices, _ = block_slices_per_head_169()
    seen_prefix = set()
    max_rel = 0.0
    eps_fd = 5e-6
    for s0, s1, nm, _ in slices:
        pref = nm.split("_")[0] if nm != "c_mean" else "c_mean"
        if pref in seen_prefix:
            continue
        seen_prefix.add(pref)
        idx = int(s0 + np.argmax(np.abs(g_an[s0:s1])))
        tp = th0.clone(); tp[idx] += eps_fd
        tm = th0.clone(); tm[idx] -= eps_fd
        g_fd = (loss_only(tp) - loss_only(tm)) / (2.0 * eps_fd)
        rel = abs(g_fd - g_an[idx]) / max(abs(g_an[idx]), 1e-12)
        max_rel = max(max_rel, rel)
    return max_rel


def verify_gpu_jvp_gvp_operators(basis: np.ndarray, seed: int = 124) -> Tuple[float, float]:
    """Self-test checking exact Forward-AD JVP vs central FD (< 1e-6) and GvP symmetry (< 1e-12)."""
    dev = _gpu_device()
    rng = np.random.default_rng(seed)
    th0 = torch.from_numpy(0.05 * rng.standard_normal(N_PARAMS)).to(dev, dtype=torch.float64)
    v1 = torch.from_numpy(rng.standard_normal(N_PARAMS) / math.sqrt(N_PARAMS)).to(dev, dtype=torch.float64)
    v2 = torch.from_numpy(rng.standard_normal(N_PARAMS) / math.sqrt(N_PARAMS)).to(dev, dtype=torch.float64)
    U_t = torch.from_numpy(basis).to(dev, dtype=torch.float64)
    U_T = U_t.T.contiguous()
    X_s = rng.standard_normal((2, 6, D_FULL))
    Y_s = rng.standard_normal((2, 6, D_FULL))
    wb = np.array([0.4, 0.6], dtype=np.float64) / float(np.sum(Y_s * Y_s))
    ch = make_gpu_chunks(X_s, Y_s, wb, dev, max_tokens_per_chunk=64)[0]

    with fwAD.dual_level():
        dual_th = fwAD.make_dual(th0, v1)
        _, jv_ad = fwAD.unpack_dual(_forward_chunk_gpu(_slice_views_t(dual_th, U_T), U_t, ch))
    eps = 1e-6
    with torch.no_grad():
        fp = _forward_chunk_gpu(_slice_views_t(th0 + eps * v1, U_T), U_t, ch)
        fm = _forward_chunk_gpu(_slice_views_t(th0 - eps * v1, U_T), U_t, ch)
    jv_fd = (fp - fm) / (2.0 * eps)
    jvp_rel = float(torch.linalg.norm(jv_ad - jv_fd).item() / max(float(torch.linalg.norm(jv_fd).item()), 1e-12))

    def _gvp(v_t: torch.Tensor) -> torch.Tensor:
        th_var = th0.detach().clone().requires_grad_(True)
        with fwAD.dual_level():
            dual_th = fwAD.make_dual(th_var, v_t)
            primal, jv = fwAD.unpack_dual(_forward_chunk_gpu(_slice_views_t(dual_th, U_T), U_t, ch))
        (primal * (ch["w"].view(-1, 1, 1) * jv.detach())).sum().backward()
        return th_var.grad.detach()

    g1 = _gvp(v1)
    g2 = _gvp(v2)
    lhs = float(torch.dot(v2, g1).item())
    rhs = float(torch.dot(v1, g2).item())
    sym_rel = abs(lhs - rhs) / max(abs(lhs), 1e-30)
    return jvp_rel, sym_rel


# ---------------- P-62: 14,011-Group Per-Row Unit-Diagonal GH Preconditioners ---------------- #

def _group_h_perrow_14011(h_raw: torch.Tensor) -> torch.Tensor:
    h_grouped = torch.empty_like(h_raw)
    o = 0
    for _l in range(L_LAYERS):
        sz = HR_DIM * P_CENT
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(HR_DIM, P_CENT).mean(dim=1, keepdim=True).expand(HR_DIM, P_CENT).reshape(-1); o += sz
        h_grouped[o : o + HR_DIM] = h_raw[o : o + HR_DIM]; o += HR_DIM
        sz = HR_DIM * P_CENT
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(HR_DIM, P_CENT).mean(dim=1, keepdim=True).expand(HR_DIM, P_CENT).reshape(-1); o += sz
        sz = H_L * 2 * B_ROT
        h_grouped[o : o + sz] = h_raw[o : o + sz]; o += sz
        sz = HR_DIM * P_CENT
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(HR_DIM, P_CENT).mean(dim=1, keepdim=True).expand(HR_DIM, P_CENT).reshape(-1); o += sz
        sz = HR_DIM * D_FULL
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(HR_DIM, D_FULL).mean(dim=1, keepdim=True).expand(HR_DIM, D_FULL).reshape(-1); o += sz
        sz = M_L * P_CENT
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(M_L, P_CENT).mean(dim=1, keepdim=True).expand(M_L, P_CENT).reshape(-1); o += sz
        h_grouped[o : o + M_L] = h_raw[o : o + M_L]; o += M_L
        sz = M_L * D_FULL
        h_grouped[o : o + sz] = h_raw[o : o + sz].view(M_L, D_FULL).mean(dim=1, keepdim=True).expand(M_L, D_FULL).reshape(-1); o += sz
        h_grouped[o : o + P_CENT] = h_raw[o : o + P_CENT]; o += P_CENT
    h_grouped[o : o + 1] = h_raw[o : o + 1]; o += 1
    assert o == N_PARAMS
    pos = h_grouped[h_grouped > 0.0]
    h_med = max(float(torch.median(pos).item()), 1e-18)
    return 1.0 / torch.sqrt(torch.clamp(h_grouped, min=h_med * 1e-7, max=h_med * 1e7))


def estimate_gn_perrow_unit_scales_S_gpu(
    th_S_t: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    probe_chunks: List[dict],
    c_slices: List[Tuple[int, int]],
    *,
    n_probes: int = 24,
    seed: int = 321,
) -> torch.Tensor:
    """P-62: Exact 14,011-group per-row unit-diagonal GH preconditioner for L2 Gauss-Newton."""
    dev = th_S_t.device
    th_c_base = S_to_c_t(th_S_t, c_slices).detach()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    acc_sq = torch.zeros(N_PARAMS, dtype=torch.float64, device=dev)
    for _ in range(n_probes):
        th_var = th_c_base.clone().requires_grad_(True)
        for ch in probe_chunks:
            pred = _forward_chunk_gpu(_slice_views_t(th_var, U_T), U_t, ch)
            e = torch.randn(pred.shape, dtype=torch.float64, device=dev, generator=gen)
            sw = torch.sqrt(torch.clamp(ch["w"], min=1e-30)).view(-1, 1, 1)
            torch.sum(pred * (sw * e)).backward()
        g_tot = th_var.grad.detach()
        grad_c_to_S_inplace_t(g_tot, c_slices)
        acc_sq += g_tot * g_tot
    return _group_h_perrow_14011(acc_sq / float(n_probes))


def estimate_irls_perrow_scales_gpu(
    th_S_t: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    probe_chunks: List[dict],
    c_slices: List[Tuple[int, int]],
    *,
    n_probes: int = 24,
    seed: int = 321,
) -> torch.Tensor:
    """P-62 + P-65: Exact 14,011-group per-row unit-diagonal GH preconditioner for Cauchy-IRLS GN."""
    dev = th_S_t.device
    th_c_base = S_to_c_t(th_S_t, c_slices).detach()
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    acc_sq = torch.zeros(N_PARAMS, dtype=torch.float64, device=dev)
    for _ in range(n_probes):
        th_var = th_c_base.clone().requires_grad_(True)
        for ch in probe_chunks:
            pred = _forward_chunk_gpu(_slice_views_t(th_var, U_T), U_t, ch)
            e = torch.randn(pred.shape, dtype=torch.float64, device=dev, generator=gen)
            sw = torch.sqrt(torch.clamp(ch["w_eff_tok"], min=1e-30)).unsqueeze(2)
            torch.sum(pred * (sw * e)).backward()
        g_tot = th_var.grad.detach()
        grad_c_to_S_inplace_t(g_tot, c_slices)
        acc_sq += g_tot * g_tot
    return _group_h_perrow_14011(acc_sq / float(n_probes))


# ---------------- Strictly Synthetic Multi-Scale & Cauchy-IRLS Dataset Builders (ZERO GT!) ---------------- #

def build_pool_with_rich_probes(
    oracle: Pythia14MPreFLNFP32Oracle,
    specs: Sequence[Tuple[int, int, Sequence[Tuple[float, float]]]],
    *,
    seed: int,
    dev: torch.device,
    probe_div: int = 6,
    angles: Sequence[float] = ANGLES,
) -> Tuple[List[dict], List[dict], int, int]:
    """Query strictly synthetic Gaussian / mean-shift sequences from audited native FP32 oracle."""
    rng = np.random.default_rng(seed)
    raw = []
    tot_tok = 0
    w_sum = 0.0
    for n_len, cnt, modes in specs:
        tot_tok += n_len * cnt
        Xb = np.empty((cnt, n_len, D_FULL), dtype=np.float32)
        for i in range(cnt):
            sc, sh = modes[i % len(modes)]
            Xb[i] = (rng.standard_normal((n_len, D_FULL)) * sc + sh).astype(np.float32)
        Yb = np.empty((cnt, n_len, D_FULL), dtype=np.float64)
        step = max(1, 2048 // n_len)
        for s in range(0, cnt, step):
            e = min(cnt, s + step)
            Yb[s:e] = oracle.forward_batch(Xb[s:e]).astype(np.float64)
        inv_y2 = 1.0 / np.maximum(np.sum(Yb * Yb, axis=(1, 2)), 1e-6)
        wb_raw = float(n_len) * inv_y2
        w_sum += float(cnt * n_len)
        raw.append((Xb, Yb, wb_raw, cnt, n_len))

    chunks, probes = [], []
    p_tok = 0
    for Xb, Yb, wb_raw, cnt, n_len in raw:
        wb = wb_raw / w_sum
        mtc = 8192 if n_len <= 32 else (1024 if n_len >= 1024 else (2048 if n_len >= 512 else 4096))
        chunks.extend(make_gpu_chunks(Xb, Yb, wb, dev, max_tokens_per_chunk=mtc, angles=angles))
        kp = max(3, min(cnt, max(4, cnt // probe_div)))
        p_tok += kp * n_len
        probes.extend(make_gpu_chunks(Xb[:kp], Yb[:kp], wb[:kp] * (float(cnt) / float(kp)), dev, max_tokens_per_chunk=mtc, angles=angles))
    return chunks, probes, tot_tok, p_tok


def build_irls_multiscale_pool(
    oracle: Pythia14MPreFLNFP32Oracle,
    specs: Sequence[Tuple[int, int, Sequence[Tuple[float, float]]]],
    *,
    seed: int,
    dev: torch.device,
    probe_div: int = 10,
    angles: Sequence[float] = ANGLES,
) -> Tuple[List[dict], List[dict], int, int]:
    """Query strictly synthetic multi-scale pool storing per-token y2 and group IDs for exact Cauchy-MM."""
    rng = np.random.default_rng(seed)
    chunks, probes = [], []
    tot_tok, p_tok = 0, 0
    gid = 0
    for n_len, cnt, modes in specs:
        tot_tok += n_len * cnt
        Xb = np.empty((cnt, n_len, D_FULL), dtype=np.float32)
        mode_ids = np.empty(cnt, dtype=np.int64)
        for i in range(cnt):
            mi = i % len(modes)
            mode_ids[i] = mi
            sc, sh = modes[mi]
            Xb[i] = (rng.standard_normal((n_len, D_FULL)) * sc + sh).astype(np.float32)
        Yb = np.empty((cnt, n_len, D_FULL), dtype=np.float64)
        step = max(1, 2048 // n_len)
        for s in range(0, cnt, step):
            e = min(cnt, s + step)
            Yb[s:e] = oracle.forward_batch(Xb[s:e]).astype(np.float64)
        y2_tok = np.maximum(np.sum(Yb * Yb, axis=2), 1e-6)
        w0_seq = np.ones(cnt, dtype=np.float64)
        mtc = 8192 if n_len <= 32 else (1024 if n_len >= 1024 else (2048 if n_len >= 512 else 4096))
        chs_n = make_gpu_chunks(Xb, Yb, w0_seq, dev, max_tokens_per_chunk=mtc, angles=angles)
        off = 0
        for ch in chs_n:
            bc = ch["B"]
            ch["y2_tok"] = torch.from_numpy(np.ascontiguousarray(y2_tok[off : off + bc])).to(dev, dtype=torch.float64)
            ch["mode_ids"] = torch.from_numpy(np.ascontiguousarray(mode_ids[off : off + bc])).to(dev, dtype=torch.long)
            ch["gid_base"] = gid
            ch["n_modes"] = len(modes)
            off += bc
            chunks.append(ch)
        kp = max(len(modes), min(cnt, max(4, cnt // probe_div)))
        p_tok += kp * n_len
        prs_n = make_gpu_chunks(Xb[:kp], Yb[:kp], w0_seq[:kp], dev, max_tokens_per_chunk=mtc, angles=angles)
        off = 0
        for ch in prs_n:
            bc = ch["B"]
            ch["y2_tok"] = torch.from_numpy(np.ascontiguousarray(y2_tok[off : off + bc])).to(dev, dtype=torch.float64)
            ch["mode_ids"] = torch.from_numpy(np.ascontiguousarray(mode_ids[off : off + bc])).to(dev, dtype=torch.long)
            ch["gid_base"] = gid
            ch["n_modes"] = len(modes)
            ch["probe_scale"] = float(cnt) / float(kp)
            off += bc
            probes.append(ch)
        gid += len(modes)

    for ch in chunks:
        ch["w0_tok"] = torch.full((ch["B"], ch["n"]), 1.0 / float(tot_tok), dtype=torch.float64, device=dev)
        ch["w"] = torch.mean(ch["w0_tok"] / ch["y2_tok"], dim=1)
    for ch in probes:
        ch["w0_tok"] = torch.full((ch["B"], ch["n"]), ch["probe_scale"] / float(tot_tok), dtype=torch.float64, device=dev)
        ch["w"] = torch.mean(ch["w0_tok"] / ch["y2_tok"], dim=1)
    return chunks, probes, tot_tok, p_tok


@torch.no_grad()
def calibrate_cauchy_thresholds(
    th_S_t: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    c_slices: List[Tuple[int, int]],
    chunks: List[dict],
    probes: List[dict],
    *,
    c_mult: float = 2.2,
    c_floor: float = 1e-4,
    bal_clip: Tuple[float, float] = (0.50, 2.0),
) -> Tuple[dict, dict]:
    """100% black-box per-(n_len, scale) median residuals, Cauchy thresholds c2, and gentle group balance."""
    views = _slice_views_t(S_to_c_t(th_S_t, c_slices), U_T)
    grp_r: Dict[int, list] = {}
    for ch in chunks:
        diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
        r_tok = torch.sqrt(torch.sum(diff * diff, dim=2) / ch["y2_tok"]).cpu().numpy()
        mids = ch["mode_ids"].cpu().numpy()
        for mi in range(ch["n_modes"]):
            sel = (mids == mi)
            if np.any(sel):
                grp_r.setdefault(ch["gid_base"] + mi, []).append(r_tok[sel].ravel())

    grp_med, grp_c2 = {}, {}
    for g, arrs in grp_r.items():
        rm = float(np.median(np.concatenate(arrs)))
        grp_med[g] = rm
        cv = max(c_mult * rm, c_floor)
        grp_c2[g] = cv * cv

    g_med_all = float(np.median(list(grp_med.values())))
    grp_bal = {
        g: float(np.clip((g_med_all / max(rm, 1e-6)) ** 2, bal_clip[0], bal_clip[1]))
        for g, rm in grp_med.items()
    }
    for ch_list in (chunks, probes):
        for ch in ch_list:
            mids = ch["mode_ids"].cpu().numpy()
            c2_arr = np.array([grp_c2[ch["gid_base"] + int(mi)] for mi in mids], dtype=np.float64)
            bal_arr = np.array([grp_bal[ch["gid_base"] + int(mi)] for mi in mids], dtype=np.float64)
            ch["c2_tok"] = torch.from_numpy(c2_arr).to(th_S_t.device, dtype=torch.float64).unsqueeze(1).expand(ch["B"], ch["n"])
            ch["w_bal_tok"] = ch["w0_tok"] * torch.from_numpy(bal_arr).to(th_S_t.device, dtype=torch.float64).unsqueeze(1)
    return grp_med, grp_c2


@torch.no_grad()
def update_irls_weights(
    th_S_t: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    c_slices: List[Tuple[int, int]],
    ch_list: List[dict],
) -> Tuple[float, float]:
    """Compute exact SPD IRLS Gauss-Newton per-token weights w_eff = (w_bal / y2) / (1 + u / c2)."""
    views = _slice_views_t(S_to_c_t(th_S_t, c_slices), U_T)
    psi_mins, psi_means = [], []
    for ch in ch_list:
        diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
        u = torch.sum(diff * diff, dim=2) / ch["y2_tok"]
        psi = 1.0 / (1.0 + u / ch["c2_tok"])
        ch["w_eff_tok"] = (ch["w_bal_tok"] / ch["y2_tok"]) * psi
        psi_mins.append(float(psi.min().item()))
        psi_means.append(float(psi.mean().item()))
    return min(psi_mins), float(np.mean(psi_means))


@torch.no_grad()
def _eval_l2_rms(th_S_t, U_t, U_T, c_slices, chunks) -> float:
    views = _slice_views_t(S_to_c_t(th_S_t, c_slices), U_T)
    tl = 0.0
    for ch in chunks:
        diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
        tl += 0.5 * float(torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff)).item())
    return math.sqrt(max(2.0 * tl, 0.0))


@torch.no_grad()
def _eval_cauchy_rms(th_S_t, U_t, U_T, c_slices, chunks) -> float:
    views = _slice_views_t(S_to_c_t(th_S_t, c_slices), U_T)
    tl = 0.0
    for ch in chunks:
        diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
        u_rel = torch.sum(diff * diff, dim=2) / ch["y2_tok"]
        tl += 0.5 * float(torch.sum(ch["w_bal_tok"] * ch["c2_tok"] * torch.log1p(u_rel / ch["c2_tok"])).item())
    return math.sqrt(max(2.0 * tl, 0.0))


# ---------------- P-64: Frangella-Tropp-Udell Randomized Nystrom Preconditioner & Solvers ---------------- #

def build_nystrom_precond_gpu(
    gvp_raw_fn,
    dim: int,
    r_nys: int,
    dev: torch.device,
    *,
    seed: int = 123,
    verbose: bool = True,
    label: str = "Nys",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact Frangella-Tropp-Udell (2023) Shift-Stabilized Randomized Nystrom Preconditioner on GPU FP64."""
    t0 = time.perf_counter()
    with torch.no_grad():
        gen = torch.Generator(device=dev); gen.manual_seed(seed)
        Om, _ = torch.linalg.qr(torch.randn((dim, r_nys), dtype=torch.float64, device=dev, generator=gen), mode="reduced")
        Y = torch.empty((dim, r_nys), dtype=torch.float64, device=dev)
    for j in range(r_nys):
        Y[:, j] = gvp_raw_fn(Om[:, j]).detach()
    with torch.no_grad():
        nu = 1e-10 * float(torch.linalg.norm(Y).item()) + 1e-14
        Y_nu = Y + nu * Om
        B = Om.T @ Y_nu
        B = 0.5 * (B + B.T)
        evals_B, V_B = torch.linalg.eigh(B)
        thr = max(float(evals_B[-1].item()) * 1e-12, 1e-16)
        keep = evals_B > thr
        V_k = V_B[:, keep]
        s_k = torch.sqrt(evals_B[keep])
        C = (Y_nu @ V_k) / s_k.unsqueeze(0)
        del Om, Y, Y_nu, B
        Q_C, R_C = torch.linalg.qr(C, mode="reduced")
        del C
        U_R, S_C, _ = torch.linalg.svd(R_C, full_matrices=False)
        U_nys = Q_C @ U_R
        del Q_C, R_C, U_R
        lam_nys = torch.clamp(S_C * S_C - nu, min=0.0)
        pos = lam_nys > 1e-12
        U_nys = U_nys[:, pos].contiguous()
        lam_nys = lam_nys[pos].contiguous()
        if verbose and len(lam_nys) > 0:
            ln = lam_nys.cpu().numpy()
            k = len(ln)
            idxs = sorted(set([0, min(9, k - 1), min(31, k - 1), min(63, k - 1), min(127, k - 1), k - 1]))
            summary = ", ".join(f"#{i + 1}={ln[i]:.1e}" for i in idxs)
            print(f"    [{label}-Nystrom] r={k}/{r_nys} built in {time.perf_counter()-t0:.1f}s | evals: {summary}")
    return U_nys, lam_nys


def run_gpu_lm_gncg_perrow(
    th_S_init: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    chunks: List[dict],
    probes: List[dict],
    c_slices: List[Tuple[int, int]],
    *,
    active_idx_np: Optional[np.ndarray] = None,
    max_outer: int = 18,
    cg_schedule: Sequence[int] = (60, 120, 180),
    cg_step_div: int = 4,
    cg_rel_tol: float = 5e-3,
    lam_init: float = 1e-2,
    refresh_every: int = 6,
    n_probes: int = 24,
    stop_rel_drop: float = 1e-5,
    time_budget_sec: float = 140.0,
    seed: int = 321,
    verbose: bool = True,
    label: str = "PerRow-LM-GNCG",
) -> Tuple[torch.Tensor, float, float]:
    """Exact Forward-AD JVP + Reverse-AD VJP Matrix-Free LM-GNCG with 14,011-Group Per-Row Preconditioning."""
    t0 = time.perf_counter()
    dev = th_S_init.device
    is_full = active_idx_np is None
    idx_t = None if is_full else torch.from_numpy(active_idx_np).to(dev, dtype=torch.long)

    sc_all = estimate_gn_perrow_unit_scales_S_gpu(th_S_init, U_t, U_T, probes, c_slices, n_probes=n_probes, seed=seed)
    th_S_base = th_S_init.detach().clone()
    sc = sc_all if is_full else sc_all[idx_t].clone()
    u = (th_S_base / sc).clone() if is_full else (th_S_base[idx_t] / sc).clone()

    def build_th_S(u_t: torch.Tensor) -> torch.Tensor:
        if is_full:
            return sc * u_t
        ts = th_S_base.clone(); ts[idx_t] = sc * u_t; return ts

    def build_dth_S(v_t: torch.Tensor) -> torch.Tensor:
        if is_full:
            return sc * v_t
        ds = torch.zeros(N_PARAMS, dtype=torch.float64, device=dev); ds[idx_t] = sc * v_t; return ds

    @torch.no_grad()
    def eval_loss_only(u_t: torch.Tensor) -> float:
        views = _slice_views_t(S_to_c_t(build_th_S(u_t), c_slices), U_T)
        tl = 0.0
        for ch in chunks:
            diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
            tl += 0.5 * float(torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff)).item())
        return tl

    def eval_loss_grad(u_t: torch.Tensor) -> Tuple[float, torch.Tensor]:
        th_c = S_to_c_t(build_th_S(u_t), c_slices).detach().requires_grad_(True)
        tl = 0.0
        for ch in chunks:
            diff = _forward_chunk_gpu(_slice_views_t(th_c, U_T), U_t, ch) - ch["Y"]
            lc = 0.5 * torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff))
            lc.backward(); tl += float(lc.item())
        gc_t = th_c.grad.detach(); grad_c_to_S_inplace_t(gc_t, c_slices)
        return tl, (sc * gc_t) if is_full else (sc * gc_t[idx_t])

    def gvp(th_c_base: torch.Tensor, v_u: torch.Tensor) -> torch.Tensor:
        dth_c = S_to_c_t(build_dth_S(v_u), c_slices).detach()
        th_var = th_c_base.detach().requires_grad_(True)
        for ch in chunks:
            with fwAD.dual_level():
                dual_th = fwAD.make_dual(th_var, dth_c)
                primal, jv = fwAD.unpack_dual(_forward_chunk_gpu(_slice_views_t(dual_th, U_T), U_t, ch))
            (primal * (ch["w"].view(-1, 1, 1) * jv.detach())).sum().backward()
        gc_t = th_var.grad.detach(); grad_c_to_S_inplace_t(gc_t, c_slices)
        return (sc * gc_t) if is_full else (sc * gc_t[idx_t])

    f, g = eval_loss_grad(u)
    f0 = f
    lam = lam_init
    if verbose:
        print(f"    [{label}] start | rel_rms={math.sqrt(max(2.0*f,0.0)):.4e} | lam={lam:.1e} | {time.perf_counter()-t0:.1f}s")

    for k in range(1, max_outer + 1):
        if (time.perf_counter() - t0) > time_budget_sec:
            break
        if refresh_every > 0 and k > 1 and (k - 1) % refresh_every == 0:
            th_S_cur = build_th_S(u).detach()
            sc_all = estimate_gn_perrow_unit_scales_S_gpu(th_S_cur, U_t, U_T, probes, c_slices, n_probes=n_probes, seed=seed + k)
            th_S_base = th_S_cur.clone()
            sc = sc_all if is_full else sc_all[idx_t].clone()
            u = (th_S_base / sc).clone() if is_full else (th_S_base[idx_t] / sc).clone()
            f, g = eval_loss_grad(u)

        th_c_base = S_to_c_t(build_th_S(u), c_slices).detach()
        cg_max = cg_schedule[min(len(cg_schedule) - 1, (k - 1) // cg_step_div)]
        b_rhs = -g
        bnorm = float(torch.linalg.norm(b_rhs).item())
        if bnorm < 1e-13:
            break
        cg_tol = cg_rel_tol * bnorm
        x = torch.zeros_like(u); r = b_rhs.clone(); p = r.clone()
        rs_old = float(torch.dot(r, r).item())
        cg_it = 0
        for cg_it in range(1, cg_max + 1):
            Ap = gvp(th_c_base, p) + lam * p
            pAp = float(torch.dot(p, Ap).item())
            if pAp <= 1e-30:
                break
            al = rs_old / pAp
            x = x + al * p; r = r - al * Ap
            rs_new = float(torch.dot(r, r).item())
            if math.sqrt(rs_new) <= cg_tol:
                break
            p = r + (rs_new / max(rs_old, 1e-30)) * p
            rs_old = rs_new

        pred_red = 0.5 * float(torch.dot(b_rhs, x).item() + torch.dot(x, r).item())
        step = 1.0; accepted = False; f_new = f
        for _ in range(7):
            fc = eval_loss_only(u + step * x)
            if math.isfinite(fc) and fc < f:
                f_new = fc; accepted = True; break
            step *= 0.5
        if accepted:
            rho = (f - f_new) / max(pred_red * step, 1e-30)
            rel_drop = (f - f_new) / max(f, 1e-30)
            u = u + step * x
            f, g = eval_loss_grad(u)
            if step == 1.0 and rho > 0.65:
                lam = max(lam * 0.25, 1e-10)
            elif rho < 0.25 or step < 1.0:
                lam = min(lam * 3.0, 1e2)
            if verbose and (k <= 3 or k % 3 == 0 or k == max_outer):
                print(
                    f"    [{label}] step {k:2d}/{max_outer} (cg={cg_it:3d}, st={step:.2f}, rho={rho:.2f}, lam={lam:.1e}) "
                    f"| rel_rms={math.sqrt(max(2.0*f,0.0)):.4e} | {time.perf_counter()-t0:.1f}s"
                )
            if k >= 3 and rel_drop < stop_rel_drop:
                break
        else:
            lam = min(lam * 6.0, 1e3)
    return build_th_S(u).detach(), f0, f


def run_gpu_nys_lm_gncg(
    th_S_init: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    chunks: List[dict],
    probes: List[dict],
    val_hi: List[dict],
    val_lo_c: List[dict],
    val_long: List[dict],
    c_slices: List[Tuple[int, int]],
    *,
    active_idx_np: Optional[np.ndarray] = None,
    r_nys: int = 200,
    max_outer: int = 4,
    cg_schedule: Sequence[int] = (75, 90, 100, 110),
    cg_rel_tol: float = 0.015,
    lam_init: float = 3e-4,
    lam_min: float = 5e-5,
    refresh_nys_every: int = 0,
    n_probes: int = 24,
    time_budget_sec: float = 820.0,
    seed: int = 321,
    verbose: bool = True,
    label: str = "Nys-GNCG",
) -> Tuple[torch.Tensor, float, float]:
    """P-64: Probe-Sketched Nystrom-Preconditioned Exact Full-Pool LM-GNCG on GPU FP64."""
    t0 = time.perf_counter()
    dev = th_S_init.device
    is_full = active_idx_np is None
    idx_t = None if is_full else torch.from_numpy(active_idx_np).to(dev, dtype=torch.long)
    dim = N_PARAMS if is_full else len(active_idx_np)

    sc_all = estimate_gn_perrow_unit_scales_S_gpu(th_S_init, U_t, U_T, probes, c_slices, n_probes=n_probes, seed=seed)
    th_S_base = th_S_init.detach().clone()
    sc = sc_all if is_full else sc_all[idx_t].clone()
    u = (th_S_base / sc).clone() if is_full else (th_S_base[idx_t] / sc).clone()

    def build_th_S(u_t: torch.Tensor) -> torch.Tensor:
        if is_full:
            return sc * u_t
        ts = th_S_base.clone(); ts[idx_t] = sc * u_t; return ts

    def build_dth_S(v_t: torch.Tensor) -> torch.Tensor:
        if is_full:
            return sc * v_t
        ds = torch.zeros(N_PARAMS, dtype=torch.float64, device=dev); ds[idx_t] = sc * v_t; return ds

    @torch.no_grad()
    def eval_loss_only(u_t: torch.Tensor) -> float:
        views = _slice_views_t(S_to_c_t(build_th_S(u_t), c_slices), U_T)
        tl = 0.0
        for ch in chunks:
            diff = _forward_chunk_gpu(views, U_t, ch) - ch["Y"]
            tl += 0.5 * float(torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff)).item())
        return tl

    def eval_loss_grad(u_t: torch.Tensor) -> Tuple[float, torch.Tensor]:
        th_c = S_to_c_t(build_th_S(u_t), c_slices).detach().requires_grad_(True)
        tl = 0.0
        for ch in chunks:
            diff = _forward_chunk_gpu(_slice_views_t(th_c, U_T), U_t, ch) - ch["Y"]
            lc = 0.5 * torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff))
            lc.backward(); tl += float(lc.item())
        gc_t = th_c.grad.detach(); grad_c_to_S_inplace_t(gc_t, c_slices)
        return tl, (sc * gc_t) if is_full else (sc * gc_t[idx_t])

    def gvp_on(ch_list: List[dict], th_c_base: torch.Tensor, v_u: torch.Tensor) -> torch.Tensor:
        dth_c = S_to_c_t(build_dth_S(v_u), c_slices).detach()
        th_var = th_c_base.detach().requires_grad_(True)
        for ch in ch_list:
            with fwAD.dual_level():
                dual_th = fwAD.make_dual(th_var, dth_c)
                primal, jv = fwAD.unpack_dual(_forward_chunk_gpu(_slice_views_t(dual_th, U_T), U_t, ch))
            (primal * (ch["w"].view(-1, 1, 1) * jv.detach())).sum().backward()
        gc_t = th_var.grad.detach(); grad_c_to_S_inplace_t(gc_t, c_slices)
        return (sc * gc_t) if is_full else (sc * gc_t[idx_t])

    f, g = eval_loss_grad(u)
    f0 = f
    lam = lam_init
    if verbose:
        vh = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_hi)
        vlc = _eval_cauchy_rms(build_th_S(u), U_t, U_T, c_slices, val_lo_c)
        vL = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_long)
        print(f"    [{label}] start | train={math.sqrt(max(2.0*f,0.0)):.4e} | val_hi={vh:.4e} | val_loC={vlc:.4e} | val_long={vL:.4e} | {time.perf_counter()-t0:.1f}s")

    th_c_0 = S_to_c_t(build_th_S(u), c_slices).detach()
    U_nys, lam_nys = build_nystrom_precond_gpu(
        lambda v: gvp_on(probes, th_c_0, v), dim, r_nys, dev, seed=700 + seed, verbose=verbose, label=label,
    )

    for k in range(1, max_outer + 1):
        if (time.perf_counter() - t0) > time_budget_sec:
            break
        th_c_base = S_to_c_t(build_th_S(u), c_slices).detach()
        if refresh_nys_every > 0 and k > 1 and (k - 1) % refresh_nys_every == 0:
            del U_nys, lam_nys
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            U_nys, lam_nys = build_nystrom_precond_gpu(
                lambda v: gvp_on(probes, th_c_base, v), dim, r_nys, dev, seed=700 + seed + k, verbose=verbose, label=f"{label}-R{k}",
            )
        cg_max = cg_schedule[min(len(cg_schedule) - 1, k - 1)]
        mu_bulk = max(float(lam_nys[-1].item()), 1e-6)
        w_nys = ((mu_bulk + lam) / (lam_nys + lam)) - 1.0
        def apply_Pinv(v_in: torch.Tensor) -> torch.Tensor:
            return v_in + U_nys @ (w_nys * (U_nys.T @ v_in))

        b_rhs = -g
        bnorm = float(torch.linalg.norm(b_rhs).item())
        if bnorm < 1e-13:
            break
        cg_tol = cg_rel_tol * bnorm
        x = torch.zeros_like(u); r = b_rhs.clone(); z = apply_Pinv(r); p = z.clone()
        rz_old = float(torch.dot(r, z).item())
        cg_it = 0; rnorm = bnorm
        for cg_it in range(1, cg_max + 1):
            Ap = gvp_on(chunks, th_c_base, p) + lam * p
            pAp = float(torch.dot(p, Ap).item())
            if pAp <= 1e-30:
                break
            al = rz_old / pAp
            x = x + al * p; r = r - al * Ap
            rnorm = float(torch.linalg.norm(r).item())
            if rnorm <= cg_tol:
                break
            z = apply_Pinv(r)
            rz_new = float(torch.dot(r, z).item())
            if rz_new <= 1e-30:
                break
            p = z + (rz_new / max(rz_old, 1e-30)) * p
            rz_old = rz_new

        pred_red = 0.5 * float(torch.dot(b_rhs, x).item() + torch.dot(x, r).item())
        step = 1.0; accepted = False; f_new = f
        for _ in range(7):
            fc = eval_loss_only(u + step * x)
            if math.isfinite(fc) and fc < f:
                f_new = fc; accepted = True; break
            step *= 0.5
        if accepted:
            rho = (f - f_new) / max(pred_red * step, 1e-30)
            u = u + step * x
            f, g = eval_loss_grad(u)
            if step == 1.0 and rho > 0.65:
                lam = max(lam * 0.35, lam_min)
            elif rho < 0.25 or step < 1.0:
                lam = min(lam * 3.0, 1e2)
            if verbose:
                vh = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_hi)
                vlc = _eval_cauchy_rms(build_th_S(u), U_t, U_T, c_slices, val_lo_c)
                vL = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_long)
                print(
                    f"    [{label}] step {k:2d}/{max_outer} (pcg={cg_it:3d}, r/b={rnorm/bnorm:.2e}, st={step:.2f}, rho={rho:.2f}, lam={lam:.1e}) "
                    f"| train={math.sqrt(max(2.0*f,0.0)):.4e} | val_hi={vh:.4e} | val_loC={vlc:.4e} | val_long={vL:.4e} | {time.perf_counter()-t0:.1f}s"
                )
        else:
            lam = min(lam * 5.0, 1e3)
            if verbose:
                print(f"    [{label}] step {k:2d}/{max_outer} REJECT -> lam={lam:.1e} | {time.perf_counter()-t0:.1f}s")

    del U_nys, lam_nys
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return build_th_S(u).detach(), f0, f


def run_gpu_perrow_lbfgs(
    th_S_init: torch.Tensor,
    U_t: torch.Tensor,
    U_T: torch.Tensor,
    chunks: List[dict],
    probes: List[dict],
    val_hi: List[dict],
    val_lo_c: List[dict],
    val_long: List[dict],
    c_slices: List[Tuple[int, int]],
    *,
    active_idx_np: Optional[np.ndarray] = None,
    use_cauchy: bool = False,
    c_mult: float = 2.2,
    bal_clip: Tuple[float, float] = (0.50, 2.0),
    max_iters: int = 200,
    m_hist: int = 200,
    n_probes: int = 24,
    time_budget_sec: float = 420.0,
    log_every: int = 25,
    seed: int = 11,
    verbose: bool = True,
    label: str = "PerRow-LBFGS",
) -> Tuple[torch.Tensor, float, float, int]:
    """P-62 / P-65: 14,011-Group Per-Row Unit-Diagonal GPU FP64 L-BFGS (both L2 Zero-Cliff & Direct C^inf Cauchy!)."""
    t0 = time.perf_counter()
    dev = th_S_init.device
    is_full = active_idx_np is None
    idx_t = None if is_full else torch.from_numpy(active_idx_np).to(dev, dtype=torch.long)

    pmin, pmean = 1.0, 1.0
    if use_cauchy:
        calibrate_cauchy_thresholds(th_S_init, U_t, U_T, c_slices, chunks, probes, c_mult=c_mult, bal_clip=bal_clip)
        pmin, pmean = update_irls_weights(th_S_init, U_t, U_T, c_slices, probes)
        sc_all = estimate_irls_perrow_scales_gpu(th_S_init, U_t, U_T, probes, c_slices, n_probes=n_probes, seed=seed)
    else:
        sc_all = estimate_gn_perrow_unit_scales_S_gpu(th_S_init, U_t, U_T, probes, c_slices, n_probes=n_probes, seed=seed)

    th_S_base = th_S_init.detach().clone()
    sc = sc_all if is_full else sc_all[idx_t].clone()
    u = (th_S_base / sc).clone() if is_full else (th_S_base[idx_t] / sc).clone()

    def build_th_S(u_t: torch.Tensor) -> torch.Tensor:
        if is_full:
            return sc * u_t
        ts = th_S_base.clone(); ts[idx_t] = sc * u_t; return ts

    def eval_fn(u_t: torch.Tensor) -> Tuple[float, torch.Tensor]:
        th_c = S_to_c_t(build_th_S(u_t), c_slices).detach().requires_grad_(True)
        tl = 0.0
        for ch in chunks:
            diff = _forward_chunk_gpu(_slice_views_t(th_c, U_T), U_t, ch) - ch["Y"]
            if use_cauchy:
                u_rel = torch.sum(diff * diff, dim=2) / ch["y2_tok"]
                lc = 0.5 * torch.sum(ch["w_bal_tok"] * ch["c2_tok"] * torch.log1p(u_rel / ch["c2_tok"]))
            else:
                lc = 0.5 * torch.sum(ch["w"].view(-1, 1, 1) * (diff * diff))
            lc.backward(); tl += float(lc.item())
        gc_t = th_c.grad.detach(); grad_c_to_S_inplace_t(gc_t, c_slices)
        return tl, (sc * gc_t) if is_full else (sc * gc_t[idx_t])

    f, g = eval_fn(u)
    f0 = f
    if verbose:
        vh = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_hi)
        vlc = _eval_cauchy_rms(build_th_S(u), U_t, U_T, c_slices, val_lo_c)
        vL = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_long)
        psi_str = f" | psi(min={pmin:.3f},mean={pmean:.3f})" if use_cauchy else ""
        print(f"    [{label}] start | obj={math.sqrt(max(2.0*f,0.0)):.4e}{psi_str} | val_hi={vh:.4e} | val_loC={vlc:.4e} | val_long={vL:.4e} | {time.perf_counter()-t0:.1f}s")

    init_alpha = 5e-5 if use_cauchy else 2e-4
    init_step_cap = 0.01 if use_cauchy else 0.15
    S_h: List[torch.Tensor] = []
    Y_h: List[torch.Tensor] = []
    R_h: List[float] = []
    it = 0
    for it in range(1, max_iters + 1):
        if (time.perf_counter() - t0) > time_budget_sec:
            break
        gnorm = float(torch.linalg.norm(g).item())
        if gnorm < 1e-12:
            break
        q = g.clone(); als: List[float] = []
        for s_i, y_i, rho_i in zip(reversed(S_h), reversed(Y_h), reversed(R_h)):
            al = rho_i * float(torch.dot(s_i, q).item()); als.append(al); q = q - al * y_i
        if S_h:
            gam = float(torch.dot(S_h[-1], Y_h[-1]).item()) / max(float(torch.dot(Y_h[-1], Y_h[-1]).item()), 1e-30)
            r_dir = gam * q
        else:
            alpha0 = min(init_alpha, init_step_cap / max(gnorm, 1e-12))
            r_dir = alpha0 * q
        for s_i, y_i, rho_i, al in zip(S_h, Y_h, R_h, reversed(als)):
            r_dir = r_dir + s_i * (al - rho_i * float(torch.dot(y_i, r_dir).item()))
        d_dir = -r_dir; gtd = float(torch.dot(g, d_dir).item())
        if gtd >= 0.0:
            S_h.clear(); Y_h.clear(); R_h.clear()
            alpha0 = min(init_alpha, init_step_cap / max(gnorm, 1e-12))
            d_dir = -alpha0 * g
            gtd = float(torch.dot(g, d_dir).item())

        step = 1.0; accepted = False; f_new, g_new = f, g
        for _ in range(24):
            fc, gc_c = eval_fn(u + step * d_dir)
            if math.isfinite(fc) and fc <= f + 1e-4 * step * gtd:
                u = u + step * d_dir; f_new, g_new = fc, gc_c; accepted = True; break
            step *= 0.5
        if not accepted and S_h:
            S_h.clear(); Y_h.clear(); R_h.clear()
            alpha0 = min(init_alpha, init_step_cap / max(gnorm, 1e-12))
            d_dir = -alpha0 * g
            gtd = float(torch.dot(g, d_dir).item())
            step = 1.0
            for _ in range(24):
                fc, gc_c = eval_fn(u + step * d_dir)
                if math.isfinite(fc) and fc <= f + 1e-4 * step * gtd:
                    u = u + step * d_dir; f_new, g_new = fc, gc_c; accepted = True; break
                step *= 0.5
        if not accepted:
            if verbose:
                print(f"    [{label}] iter {it:3d}: line search exhausted -> stop")
            break
        s_vec = step * d_dir; y_vec = g_new - g; sy = float(torch.dot(s_vec, y_vec).item())
        if sy > 1e-26:
            if len(S_h) >= m_hist:
                S_h.pop(0); Y_h.pop(0); R_h.pop(0)
            S_h.append(s_vec); Y_h.append(y_vec); R_h.append(1.0 / sy)
        rel_imp = abs(f - f_new) / max(abs(f), 1e-30)
        f, g = f_new, g_new
        if verbose and (it == 1 or it % log_every == 0 or it == max_iters):
            vh = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_hi)
            vlc = _eval_cauchy_rms(build_th_S(u), U_t, U_T, c_slices, val_lo_c)
            vL = _eval_l2_rms(build_th_S(u), U_t, U_T, c_slices, val_long)
            print(
                f"    [{label}] iter {it:3d}/{max_iters} (st={step:.2f}) | obj={math.sqrt(max(2.0*f,0.0)):.4e} "
                f"| val_hi={vh:.4e} | val_loC={vlc:.4e} | val_long={vL:.4e} | {time.perf_counter()-t0:.1f}s"
            )
        if it > 35 and rel_imp < 1e-8:
            break

    del S_h, Y_h, R_h
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return build_th_S(u).detach(), f0, f, it


# ---------------- Full Phase-4 Strict-L3 Stage 4 + Stage 3.5-v2 Pipeline ---------------- #

def run_stage4_gpu_multiscale_l3_polish(
    oracle: Pythia14MPreFLNFP32Oracle,
    basis: np.ndarray,
    layers_init: List[Dict[str, np.ndarray]],
    *,
    seed: int = 202634,
    enable_stage35_swaps: bool = True,
    enable_lowscale_curriculum: bool = True,
    enable_cauchy_irls: bool = True,
    also_run_random_init: bool = False,
    resume_pre46_theta_c: Optional[np.ndarray] = None,
    resume_pre46_layers_mid: Optional[List[Dict[str, np.ndarray]]] = None,
    verbose: bool = True,
) -> Dict[str, object]:
    """Complete GPU FP64 Phase-4 Strict-L3 Stage 4 + Stage 3.5-v2 pipeline (~168 min on RTX 4090)."""
    t0 = time.perf_counter()
    dev = _gpu_device()
    angles = angles_from_rotary_base(float(oracle.config.rotary_emb_base), oracle.config.rotary_ndims)
    calls_start = oracle.calls
    toks_start = oracle.tokens_queried
    U_t = torch.from_numpy(basis).to(dev, dtype=torch.float64)
    U_T = U_t.T.contiguous()
    slices, c_slices = block_slices_per_head_169()

    idx_bias = indices_by_prefix(slices, {"c", "c_mean"})
    idx_ffnc = indices_by_prefix(slices, {"W", "b", "A", "c", "c_mean"})
    idx_qkc = indices_by_prefix(slices, {"Q", "bq", "K", "bk", "c", "c_mean"})

    if resume_pre46_theta_c is not None:
        th_S = c_to_S_t(torch.from_numpy(np.asarray(resume_pre46_theta_c, dtype=np.float64)).to(dev, dtype=torch.float64), c_slices)
    else:
        th_S = c_to_S_t(torch.from_numpy(pack_full128_canonical(layers_init)).to(dev, dtype=torch.float64), c_slices)
    meta_phases: Dict[str, object] = {}

    # Strictly synthetic black-box live monitors (ZERO embed_in!)
    val_hi, _, _, _ = build_pool_with_rich_probes(oracle, [(16, 128, ((1.0, 0.0),)), (128, 32, ((1.0, 0.0),))], seed=seed + 901, dev=dev, probe_div=4, angles=angles)
    val_lo_c, val_lo_pr, _, _ = build_irls_multiscale_pool(oracle, [(1, 600, ((0.02, 0.0),)), (16, 128, ((0.02, 0.0),)), (128, 32, ((0.02, 0.0),))], seed=seed + 902, dev=dev, probe_div=4, angles=angles)
    calibrate_cauchy_thresholds(th_S, U_t, U_T, c_slices, val_lo_c, val_lo_pr, c_mult=2.2, bal_clip=(1.0, 1.0))
    val_long, _, _, _ = build_pool_with_rich_probes(oracle, [(512, 8, ((1.0, 0.0),)), (1024, 6, ((1.0, 0.0),))], seed=seed + 903, dev=dev, probe_div=4, angles=angles)

    modes_n1_ms = ((0.006, 0.0), (0.012, 0.0), (0.025, 0.0), (0.060, 0.0), (0.15, 0.0), (0.45, 0.0), (1.0, 0.0), (2.0, 0.0), (1.0, 3.0))
    modes_lo = ((0.020, 0.0), (0.035, 0.0))
    modes_mh = ((0.080, 0.0), (0.30, 0.0), (1.0, 0.0))
    modes_lg = ((0.80, 0.0), (1.20, 0.0))
    specs_ms = [
        (1,    24000, ((0.02, 0.0), (0.06, 0.0), (0.25, 0.0), (1.0, 0.0))),  # 24,000
        (16,   2400,  modes_lo),  # 38,400 sc<=0.035
        (32,   1200,  modes_lo),  # 38,400 sc<=0.035
        (64,   450,   modes_lo),  # 28,800 sc<=0.035
        (128,  250,   modes_lo),  # 32,000 sc<=0.035 (direct n=128 low-scale!)
        (256,  160,   modes_lo),  # 40,960 sc<=0.035 (direct n=256 low-scale!)
        (32,   1500,  modes_mh),  # 48,000
        (128,  300,   modes_mh),  # 38,400
        (512,  48,    modes_lg),  # 24,576
        (1024, 52,    modes_lg),  # 53,248 (heavy n=1024 protection!)
    ]  # 366,784 tokens!

    swap_logs: List[Dict[str, object]] = []
    tok_40a = tok_41a = tok_41b = tok_42a = tok_42b = tok_42c = tok_43 = tok_44 = tok_45a = tok_45b = tok_45c = 0
    tok_46a = tok_46b = tok_46c = tok_46d = 0
    d_random = None

    if resume_pre46_theta_c is None:
        # --- Phase 4.0a: Exact-Bias-GN (763 bias params ONLY, keeping Stage 1/2 W, A, OV 100% pristine!) ---
        modes_n1_b = ((0.012, 0.0), (0.025, 0.0), (0.06, 0.0), (0.15, 0.0), (0.45, 0.0), (1.0, 0.0), (2.0, 0.0), (1.0, 3.0))
        ch_n1_b, pr_n1_b, tok_40a, _ = build_pool_with_rich_probes(oracle, [(1, 8000, modes_n1_b)], seed=seed + 11, dev=dev, probe_div=8, angles=angles)
        th_S, f0_b, ff_b = run_gpu_lm_gncg_perrow(
            th_S, U_t, U_T, ch_n1_b, pr_n1_b, c_slices,
            active_idx_np=idx_bias, max_outer=18, cg_schedule=(60, 120, 180), cg_step_div=4,
            cg_rel_tol=5e-3, lam_init=1e-2, refresh_every=6, n_probes=24, stop_rel_drop=1e-5,
            time_budget_sec=130.0, seed=seed + 12, verbose=verbose, label="4.0a-Bias-GN",
        )
        meta_phases["p40a_bias_rms"] = [math.sqrt(max(2.0 * f0_b, 0.0)), math.sqrt(max(2.0 * ff_b, 0.0))]

        # --- Stage 3.5-v2: Mean-Centered GN-Quadratic Exact GPU Discrete Layer-Swap Search (P-61 -> 3,072/3,072!) ---
        n1_post_rms = math.sqrt(max(2.0 * ff_b, 0.0))
        layers_cur = unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)
        if enable_stage35_swaps:
            ch_sw, _, _, _ = build_pool_with_rich_probes(oracle, [(1, 2000, modes_n1_b)], seed=seed + 21, dev=dev, probe_div=5, angles=angles)
            layers_cur, sw_info = run_stage35_gpu_discrete_swap_search(
                layers_cur, basis, ch_sw, max_sweeps=10, top_d1_refit_pairs=16, check_head_swaps=True,
                verbose=verbose, label="Stage3.5-v2", angles=angles,
            )
            swap_logs.append({"round": 0, **sw_info})
            del ch_sw
            th_S = c_to_S_t(torch.from_numpy(pack_full128_canonical(layers_cur)).to(dev, dtype=torch.float64), c_slices)
            n_moves = sw_info["head_swaps_accepted"] + sw_info["unit_swaps_accepted"] + sw_info["unit_cycles_accepted"]
            if n_moves > 0:
                th_S, f0_r, ff_r = run_gpu_lm_gncg_perrow(
                    th_S, U_t, U_T, ch_n1_b, pr_n1_b, c_slices,
                    active_idx_np=idx_bias, max_outer=12, cg_schedule=(80, 140, 180), cg_step_div=4,
                    cg_rel_tol=5e-3, lam_init=1e-3, refresh_every=6, n_probes=24, stop_rel_drop=1e-5,
                    time_budget_sec=90.0, seed=seed + 22, verbose=verbose, label="4.0b-BiasResnap",
                )
                n1_post_rms = math.sqrt(max(2.0 * ff_r, 0.0))
                meta_phases["p40b_resnap_rms"] = [math.sqrt(max(2.0 * f0_r, 0.0)), n1_post_rms]
            # Safety-guard 2nd discrete swap sweep ONLY if post-resnap n=1 residual still indicates stragglers
            if n1_post_rms > 1.2e-2:
                layers_chk = unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)
                ch_sw2, _, _, _ = build_pool_with_rich_probes(oracle, [(1, 2000, modes_n1_b)], seed=seed + 35, dev=dev, probe_div=5, angles=angles)
                layers_chk, sw2_info = run_stage35_gpu_discrete_swap_search(
                    layers_chk, basis, ch_sw2, max_sweeps=8, top_d1_refit_pairs=16, check_head_swaps=True,
                    verbose=verbose, label="Stage3.5-v2-Guard", angles=angles,
                )
                swap_logs.append({"round": 1, **sw2_info})
                del ch_sw2
                if (sw2_info["head_swaps_accepted"] + sw2_info["unit_swaps_accepted"] + sw2_info["unit_cycles_accepted"]) > 0:
                    th_S = c_to_S_t(torch.from_numpy(pack_full128_canonical(layers_chk)).to(dev, dtype=torch.float64), c_slices)
                    th_S, _, ff_r2 = run_gpu_lm_gncg_perrow(
                        th_S, U_t, U_T, ch_n1_b, pr_n1_b, c_slices,
                        active_idx_np=idx_bias, max_outer=10, cg_schedule=(80, 140, 180), cg_step_div=4,
                        cg_rel_tol=5e-3, lam_init=1e-3, refresh_every=5, n_probes=24, stop_rel_drop=1e-5,
                        time_budget_sec=80.0, seed=seed + 36, verbose=verbose, label="4.0b2-BiasResnap",
                    )
                    n1_post_rms = math.sqrt(max(2.0 * ff_r2, 0.0))
        del ch_n1_b, pr_n1_b
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # NOTE: Pure High-Scale Zero-Cliff Separation Rule (`P-63` + `P-64`):
        # Never mix `sc <= 0.06` n=1 tokens into multi-token Nystrom-PCG pools (`sc=0.012` blows up `lam_max`
        # by 11.3x from 1.5e3 -> 1.7e4!). Instead run two pure high-scale (`sc=0.60..1.50`) Zero-Cliff cycles
        # (QKc-LBFGS -> Full-Joint Nys-PCG), inserting dedicated n=1 multi-scale FFN+c Nys-PCG ONLY AFTER
        # Cycle-1 Full-Joint has already locked OV ~ 1e-3, before Cycle-3 Direct Cauchy-L-BFGS (`P-65`).

        # --- Cycle 1 (Phase 4.1a & 4.1b): Pure High-Scale Zero-Cliff QKc-LBFGS -> Full-Joint Nys-PCG ---
        modes_zc1 = ((0.70, 0.0), (1.0, 0.0), (1.5, 0.0))
        specs_41a = [
            (1,    4500, modes_zc1),
            (2,    4200, modes_zc1),
            (8,    2000, modes_zc1),
            (32,   650,  modes_zc1),
            (128,  160,  modes_zc1),
            (256,  84,   modes_zc1),
            (512,  52,   modes_zc1),
            (1024, 42,   modes_zc1),
        ]
        tb = time.perf_counter()
        ch_41a, pr_41a, tok_41a, _ = build_pool_with_rich_probes(oracle, specs_41a, seed=seed + 41, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.1a Cycle-1 Zero-Cliff QKc Per-Row L-BFGS] {tok_41a:,} tokens (sc=0.70..1.5, 42 n=1024) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_41a, ff_41a, it_41a = run_gpu_perrow_lbfgs(
            th_S, U_t, U_T, ch_41a, pr_41a, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=idx_qkc, use_cauchy=False, max_iters=360, m_hist=360, n_probes=24,
            time_budget_sec=820.0, log_every=40, seed=seed + 42, verbose=verbose, label="4.1a-ZC-QKc-LBFGS",
        )
        meta_phases["p41a_zc_qkc"] = {"iters": it_41a, "rms": [math.sqrt(max(2.0 * f0_41a, 0.0)), math.sqrt(max(2.0 * ff_41a, 0.0))]}
        del ch_41a, pr_41a
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        modes_zc2 = ((0.60, 0.0), (0.95, 0.0), (1.45, 0.0))
        specs_41b = [
            (1,    6000, modes_zc2),
            (2,    6000, modes_zc2),
            (8,    2400, modes_zc2),
            (32,   750,  modes_zc2),
            (128,  200,  modes_zc2),
            (256,  100,  modes_zc2),
            (512,  56,   modes_zc2),
            (1024, 44,   modes_zc2),
        ]
        tb = time.perf_counter()
        ch_41b, pr_41b, tok_41b, _ = build_pool_with_rich_probes(oracle, specs_41b, seed=seed + 46, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.1b Cycle-1 Pure Zero-Cliff Full-Joint Nys-PCG] {tok_41b:,} tokens (sc=0.60..1.45 ONLY) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_41b, ff_41b = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_41b, pr_41b, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=None, r_nys=200, max_outer=2, cg_schedule=(70, 85),
            cg_rel_tol=0.015, lam_init=2e-4, lam_min=2e-5, refresh_nys_every=0, time_budget_sec=920.0,
            seed=seed + 47, verbose=verbose, label="4.1b-ZC-Full1-Nys",
        )
        meta_phases["p41b_zc_full1_rms"] = [math.sqrt(max(2.0 * f0_41b, 0.0)), math.sqrt(max(2.0 * ff_41b, 0.0))]
        del ch_41b, pr_41b
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # --- Cycle 2 (Phase 4.2a, 4.2b, 4.2c): Long-RoPE QKc2 -> Dedicated n=1 MS FFN+c -> Pure Zero-Cliff Full2 ---
        specs_42a = [
            (1,    4000, modes_zc1),
            (2,    3600, modes_zc1),
            (8,    1600, modes_zc1),
            (32,   550,  modes_zc1),
            (128,  160,  modes_zc1),
            (256,  96,   modes_zc1),
            (512,  64,   modes_zc1),
            (1024, 64,   modes_zc1),
        ]
        tb = time.perf_counter()
        ch_42a, pr_42a, tok_42a, _ = build_pool_with_rich_probes(oracle, specs_42a, seed=seed + 51, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.2a Cycle-2 Long-Heavy Zero-Cliff QKc Per-Row L-BFGS] {tok_42a:,} tokens (64 n=512, 64 n=1024) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_42a, ff_42a, it_42a = run_gpu_perrow_lbfgs(
            th_S, U_t, U_T, ch_42a, pr_42a, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=idx_qkc, use_cauchy=False, max_iters=600, m_hist=550, n_probes=24,
            time_budget_sec=1500.0, log_every=50, seed=seed + 52, verbose=verbose, label="4.2a-ZC-QKc2-LBFGS",
        )
        meta_phases["p42a_zc_qkc2"] = {"iters": it_42a, "rms": [math.sqrt(max(2.0 * f0_42a, 0.0)), math.sqrt(max(2.0 * ff_42a, 0.0))]}
        del ch_42a, pr_42a
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        tb = time.perf_counter()
        ch_42b, pr_42b, tok_42b, _ = build_pool_with_rich_probes(oracle, [(1, 108000, modes_n1_ms)], seed=seed + 55, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.2b Dedicated n=1 MS FFN+c Nys-PCG] {tok_42b:,} synthetic n=1 tokens (post-OV lock!) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_42b, ff_42b = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_42b, pr_42b, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=idx_ffnc, r_nys=180, max_outer=3, cg_schedule=(80, 90, 100),
            cg_rel_tol=0.01, lam_init=1e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=400.0,
            seed=seed + 56, verbose=verbose, label="4.2b-n1-FFNc-Nys",
        )
        meta_phases["p42b_n1_ffnc_rms"] = [math.sqrt(max(2.0 * f0_42b, 0.0)), math.sqrt(max(2.0 * ff_42b, 0.0))]
        del ch_42b, pr_42b
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        specs_42c = [
            (1,    6000, modes_zc2),
            (2,    5600, modes_zc2),
            (8,    2200, modes_zc2),
            (32,   700,  modes_zc2),
            (128,  180,  modes_zc2),
            (256,  96,   modes_zc2),
            (512,  60,   modes_zc2),
            (1024, 52,   modes_zc2),
        ]
        tb = time.perf_counter()
        ch_42c, pr_42c, tok_42c, _ = build_pool_with_rich_probes(oracle, specs_42c, seed=seed + 58, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.2c Cycle-2 Pure Zero-Cliff Full-Joint Nys-PCG] {tok_42c:,} tokens (sc=0.60..1.45, 52 n=1024) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_42c, ff_42c = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_42c, pr_42c, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=None, r_nys=220, max_outer=2, cg_schedule=(75, 90),
            cg_rel_tol=0.015, lam_init=1.5e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=1050.0,
            seed=seed + 59, verbose=verbose, label="4.2c-ZC-Full2-Nys",
        )
        meta_phases["p42c_zc_full2_rms"] = [math.sqrt(max(2.0 * f0_42c, 0.0)), math.sqrt(max(2.0 * ff_42c, 0.0))]
        layers_mid = unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)
        del ch_42c, pr_42c
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        calibrate_cauchy_thresholds(th_S, U_t, U_T, c_slices, val_lo_c, val_lo_pr, c_mult=2.2, bal_clip=(1.0, 1.0))

        # --- Cycle 3 (Phases 4.3, 4.4, 4.5a, 4.5b, 4.5c): Multi-Scale Cauchy + 2nd-Order Lock ---
        if enable_lowscale_curriculum:
            tb = time.perf_counter()
            ch_43, pr_43, tok_43, _ = build_irls_multiscale_pool(oracle, specs_ms, seed=seed + 61, dev=dev, probe_div=10, angles=angles)
            if verbose:
                print(f"  [4.3 Overdet-367K Multi-Scale Full-Joint {'Cauchy' if enable_cauchy_irls else 'NaiveL2'}-L-BFGS] {tok_43:,} tokens in {time.perf_counter()-tb:.1f}s")
            th_S, f0_43b, ff_43b, it_43b = run_gpu_perrow_lbfgs(
                th_S, U_t, U_T, ch_43, pr_43, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=None, use_cauchy=enable_cauchy_irls, c_mult=2.2, bal_clip=(0.50, 2.0),
                max_iters=165, m_hist=165, n_probes=24, time_budget_sec=680.0, log_every=25,
                seed=seed + 63, verbose=verbose, label="4.3-MS-Full",
            )
            meta_phases["p43_ms_full"] = {"iters": it_43b, "rms": [math.sqrt(max(2.0 * f0_43b, 0.0)), math.sqrt(max(2.0 * ff_43b, 0.0))]}
            del ch_43, pr_43
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            tb = time.perf_counter()
            ch_44, pr_44, tok_44, _ = build_irls_multiscale_pool(oracle, specs_ms, seed=seed + 71, dev=dev, probe_div=10, angles=angles)
            if verbose:
                print(f"  [4.4 Fresh-Pool Overdet-367K Full-Joint {'Cauchy' if enable_cauchy_irls else 'NaiveL2'}-L-BFGS] {tok_44:,} fresh tokens in {time.perf_counter()-tb:.1f}s")
            th_S, f0_44, ff_44, it_44 = run_gpu_perrow_lbfgs(
                th_S, U_t, U_T, ch_44, pr_44, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=None, use_cauchy=enable_cauchy_irls, c_mult=2.2, bal_clip=(0.50, 2.0),
                max_iters=165, m_hist=165, n_probes=24, time_budget_sec=680.0, log_every=25,
                seed=seed + 72, verbose=verbose, label="4.4-FreshMS-Full",
            )
            meta_phases["p44_fresh_full"] = {"iters": it_44, "rms": [math.sqrt(max(2.0 * f0_44, 0.0)), math.sqrt(max(2.0 * ff_44, 0.0))]}
            del ch_44, pr_44
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            tb = time.perf_counter()
            ch_45a, pr_45a, tok_45a, _ = build_pool_with_rich_probes(oracle, [(1, 144000, modes_n1_ms)], seed=seed + 75, dev=dev, probe_div=6, angles=angles)
            if verbose:
                print(f"  [4.5a Second-Order Post-Cauchy n=1 MS FFN+c Nys-PCG] {tok_45a:,} synthetic n=1 tokens in {time.perf_counter()-tb:.1f}s")
            th_S, f0_45a, ff_45a = run_gpu_nys_lm_gncg(
                th_S, U_t, U_T, ch_45a, pr_45a, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=idx_ffnc, r_nys=220, max_outer=3, cg_schedule=(85, 95, 105),
                cg_rel_tol=0.01, lam_init=1e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=560.0,
                seed=seed + 76, verbose=verbose, label="4.5a-n1-FFNc-Nys",
            )
            meta_phases["p45a_n1_ffnc_rms"] = [math.sqrt(max(2.0 * f0_45a, 0.0)), math.sqrt(max(2.0 * ff_45a, 0.0))]
            del ch_45a, pr_45a
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            modes_45b = ((0.25, 0.0), (0.60, 0.0), (1.0, 0.0), (1.5, 0.0))
            specs_45b = [
                (1,    12000, ((0.03, 0.0), (0.15, 0.0), (0.60, 0.0), (1.20, 0.0))),
                (2,    12000, modes_45b),
                (8,    4500,  modes_45b),
                (32,   1400,  modes_45b),
                (128,  320,   modes_45b),
                (256,  160,   modes_45b),
                (512,  20,    modes_lg),
                (1024, 16,    modes_lg),
            ]
            tb = time.perf_counter()
            ch_45b, pr_45b, tok_45b, _ = build_pool_with_rich_probes(oracle, specs_45b, seed=seed + 77, dev=dev, probe_div=6, angles=angles)
            if verbose:
                print(f"  [4.5b Second-Order Full-Joint Precision-Lock Nys-PCG] {tok_45b:,} tokens in {time.perf_counter()-tb:.1f}s")
            th_S, f0_45b, ff_45b = run_gpu_nys_lm_gncg(
                th_S, U_t, U_T, ch_45b, pr_45b, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=None, r_nys=220, max_outer=2, cg_schedule=(85, 100),
                cg_rel_tol=0.015, lam_init=1e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=920.0,
                seed=seed + 78, verbose=verbose, label="4.5b-FullLock-Nys",
            )
            meta_phases["p45b_full_lock_rms"] = [math.sqrt(max(2.0 * f0_45b, 0.0)), math.sqrt(max(2.0 * ff_45b, 0.0))]
            del ch_45b, pr_45b
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            tb = time.perf_counter()
            ch_45c, pr_45c, tok_45c, _ = build_irls_multiscale_pool(oracle, specs_ms, seed=seed + 79, dev=dev, probe_div=10, angles=angles)
            if verbose:
                print(f"  [4.5c Cycle-3 Fresh-Pool 367K Full-Joint {'Cauchy' if enable_cauchy_irls else 'NaiveL2'}-L-BFGS] {tok_45c:,} fresh tokens in {time.perf_counter()-tb:.1f}s")
            th_S, f0_45c, ff_45c, it_45c = run_gpu_perrow_lbfgs(
                th_S, U_t, U_T, ch_45c, pr_45c, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=None, use_cauchy=enable_cauchy_irls, c_mult=2.2, bal_clip=(0.50, 2.0),
                max_iters=145, m_hist=145, n_probes=24, time_budget_sec=600.0, log_every=25,
                seed=seed + 80, verbose=verbose, label="4.5c-Cauchy-Finish",
            )
            meta_phases["p45c_cauchy_finish"] = {"iters": it_45c, "rms": [math.sqrt(max(2.0 * f0_45c, 0.0)), math.sqrt(max(2.0 * ff_45c, 0.0))]}
            del ch_45c, pr_45c
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    else:
        layers_mid = resume_pre46_layers_mid if resume_pre46_layers_mid is not None else unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)

    # --- Cycle 4 (Phases 4.6a, 4.6b, 4.6c, 4.6d): n=1 FFNc Lock -> Long-RoPE QKc Unmix -> 2nd-Order Full-Joint Lock -> Cauchy Finish ---
    if enable_lowscale_curriculum:
        # Phase 4.6a: Fresh n=1 Multi-Scale FFN+c Nys-PCG -> locks W ~ 6.4e-4, A ~ 1.05e-3
        tb = time.perf_counter()
        ch_46a, pr_46a, tok_46a, _ = build_pool_with_rich_probes(oracle, [(1, 144000, modes_n1_ms)], seed=seed + 85, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.6a Final 2nd-Order n=1 MS FFN+c Nys-PCG] {tok_46a:,} synthetic n=1 tokens in {time.perf_counter()-tb:.1f}s")
        th_S, f0_46a, ff_46a = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_46a, pr_46a, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=idx_ffnc, r_nys=220, max_outer=3, cg_schedule=(85, 95, 105),
            cg_rel_tol=0.01, lam_init=1e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=560.0,
            seed=seed + 86, verbose=verbose, label="4.6a-n1-FFNc-Nys",
        )
        meta_phases["p46a_n1_ffnc_rms"] = [math.sqrt(max(2.0 * f0_46a, 0.0)), math.sqrt(max(2.0 * ff_46a, 0.0))]
        del ch_46a, pr_46a
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Phase 4.6b: Balanced Short+Long-RoPE QKc Per-Row GN-Scaled L-BFGS (BEFORE FullLock-Nys!)
        # Includes n=2, 8 (locks M_1 cleanly) + 60x n=512 & 80x n=1024; m_hist=450 & 560+ iters fills
        # the ~240-dim secant Hessian of slow-RoPE (theta2/theta3/bk_rot vs N_stat) for superlinear drop!
        modes_46b = ((0.65, 0.0), (1.0, 0.0), (1.45, 0.0))
        specs_46b = [
            (2,    3000, modes_46b),  #   6,000 (M_1 anchor!)
            (8,    1200, modes_46b),  #   9,600 (M_1..M_7 anchor!)
            (32,   360,  modes_46b),  #  11,520
            (128,  120,  modes_46b),  #  15,360
            (256,  60,   modes_46b),  #  15,360
            (512,  60,   modes_46b),  #  30,720 (heavy n=512 RoPE!)
            (1024, 80,   modes_46b),  #  81,920 (heavy 80x n=1024 slow-RoPE!)
        ]  # 170,480 pure high-scale Zero-Cliff tokens (~3.3s/iter on RTX 4090 -> ~570 iters in 1900s!)
        tb = time.perf_counter()
        ch_46b, pr_46b, tok_46b, _ = build_pool_with_rich_probes(oracle, specs_46b, seed=seed + 93, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.6b Balanced Short+Long-RoPE QKc Per-Row L-BFGS] {tok_46b:,} tokens (n=2..1024, 60x512 + 80x1024, m_hist=450) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_46b, ff_46b, it_46b = run_gpu_perrow_lbfgs(
            th_S, U_t, U_T, ch_46b, pr_46b, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=idx_qkc, use_cauchy=False, max_iters=600, m_hist=450, n_probes=24,
            time_budget_sec=1900.0, log_every=50, seed=seed + 94, verbose=verbose, label="4.6b-LongRoPE-QKc",
        )
        meta_phases["p46b_longrope_qkc"] = {"iters": it_46b, "rms": [math.sqrt(max(2.0 * f0_46b, 0.0)), math.sqrt(max(2.0 * ff_46b, 0.0))]}
        del ch_46b, pr_46b
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Phase 4.6c: Second-Order Full-Joint Precision-Lock Nys-PCG (locks ALL 1,179,067 params -> dof_med <= 9.2e-4 while preserving n=1024!)
        modes_46c = ((0.25, 0.0), (0.60, 0.0), (1.0, 0.0), (1.5, 0.0))
        specs_46c = [
            (1,    12000, ((0.03, 0.0), (0.15, 0.0), (0.60, 0.0), (1.20, 0.0))),
            (2,    12000, modes_46c),  # 24,000
            (8,    4500,  modes_46c),  # 36,000
            (32,   1400,  modes_46c),  # 44,800
            (128,  320,   modes_46c),  # 40,960
            (256,  160,   modes_46c),  # 40,960
            (512,  24,    modes_lg),   # 12,288 (n=512 lock without diluting W/A!)
            (1024, 28,    modes_lg),   # 28,672 (n=1024 lock without diluting W/A!)
        ]  # 239,680 tokens
        tb = time.perf_counter()
        ch_46c, pr_46c, tok_46c, _ = build_pool_with_rich_probes(oracle, specs_46c, seed=seed + 87, dev=dev, probe_div=6, angles=angles)
        if verbose:
            print(f"  [4.6c Final 2nd-Order Full-Joint Precision-Lock Nys-PCG] {tok_46c:,} tokens (24x n=512 & 28x n=1024!) in {time.perf_counter()-tb:.1f}s")
        th_S, f0_46c, ff_46c = run_gpu_nys_lm_gncg(
            th_S, U_t, U_T, ch_46c, pr_46c, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=None, r_nys=220, max_outer=2, cg_schedule=(90, 105),
            cg_rel_tol=0.015, lam_init=1e-4, lam_min=1e-5, refresh_nys_every=0, time_budget_sec=1050.0,
            seed=seed + 88, verbose=verbose, label="4.6c-FullLock-Nys",
        )
        meta_phases["p46c_fastfull_rms"] = [math.sqrt(max(2.0 * f0_46c, 0.0)), math.sqrt(max(2.0 * ff_46c, 0.0))]
        del ch_46c, pr_46c
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Phase 4.6d: Final Fresh-Pool 391K Full-Joint Exact Cauchy-L-BFGS Finish (locks RealTok & sv002 while keeping dof_med <= 9.6e-4 & n1024 <= 8.5e-4!)
        specs_46d = [
            (1,    24000, ((0.02, 0.0), (0.06, 0.0), (0.25, 0.0), (1.0, 0.0))),
            (16,   2400,  modes_lo),
            (32,   1200,  modes_lo),
            (64,   450,   modes_lo),
            (128,  250,   modes_lo),
            (256,  160,   modes_lo),
            (32,   1500,  modes_mh),
            (128,  300,   modes_mh),
            (512,  64,    modes_lg),  # 32,768 (n=512 protection!)
            (1024, 68,    modes_lg),  # 69,632 (n=1024 protection!)
        ]  # 391,360 tokens
        tb = time.perf_counter()
        ch_46d, pr_46d, tok_46d, _ = build_irls_multiscale_pool(oracle, specs_46d, seed=seed + 89, dev=dev, probe_div=10, angles=angles)
        if verbose:
            print(f"  [4.6d Final Fresh-Pool 391K Full-Joint {'Cauchy' if enable_cauchy_irls else 'NaiveL2'}-L-BFGS] {tok_46d:,} fresh tokens in {time.perf_counter()-tb:.1f}s")
        th_S, f0_46d, ff_46d, it_46d = run_gpu_perrow_lbfgs(
            th_S, U_t, U_T, ch_46d, pr_46d, val_hi, val_lo_c, val_long, c_slices,
            active_idx_np=None, use_cauchy=enable_cauchy_irls, c_mult=2.2, bal_clip=(0.50, 2.0),
            max_iters=95, m_hist=120, n_probes=24, time_budget_sec=540.0, log_every=25,
            seed=seed + 90, verbose=verbose, label="4.6d-Cauchy-Finish",
        )
        meta_phases["p46d_cauchy_finish"] = {"iters": it_46d, "rms": [math.sqrt(max(2.0 * f0_46d, 0.0)), math.sqrt(max(2.0 * ff_46d, 0.0))]}

        # Optional Suite D5 Random-Init Contrast on EXACT SAME 391K Pool-4.6d dataset!
        if also_run_random_init:
            if verbose:
                print("  [Suite D5 Contrast] Running Random-Init GPU Stage 4 on EXACT SAME 391K Pool-4.6d dataset...")
            rng_r = np.random.default_rng(seed + 7777)
            th_rand_c = np.zeros(N_PARAMS, dtype=np.float64)
            for s0, s1, nm, _ in slices:
                pref = nm.split("_")[0]
                std_b = 0.08 if pref in ("Q", "K", "V", "O", "W", "A") else 0.02
                th_rand_c[s0:s1] = rng_r.normal(scale=std_b, size=s1 - s0)
            th_rand_S = c_to_S_t(torch.from_numpy(th_rand_c).to(dev, dtype=torch.float64), c_slices)
            th_rand_S, f0_r, ff_r, it_r = run_gpu_perrow_lbfgs(
                th_rand_S, U_t, U_T, ch_46d, pr_46d, val_hi, val_lo_c, val_long, c_slices,
                active_idx_np=None, use_cauchy=enable_cauchy_irls, c_mult=2.2, bal_clip=(0.50, 2.0),
                max_iters=180, m_hist=150, n_probes=24, time_budget_sec=480.0, log_every=30,
                seed=seed + 92, verbose=verbose, label="D5-RandInit",
            )
            layers_rand = unpack_full128_canonical(S_to_c_t(th_rand_S, c_slices).cpu().numpy(), basis)
            d_random = {
                "layers": layers_rand,
                "rel_rms_init": float(math.sqrt(max(2.0 * f0_r, 0.0))),
                "rel_rms_final": float(math.sqrt(max(2.0 * ff_r, 0.0))),
                "iters": int(it_r),
            }
        del ch_46d, pr_46d

    layers_polished = unpack_full128_canonical(S_to_c_t(th_S, c_slices).cpu().numpy(), basis)

    del val_hi, val_lo_c, val_lo_pr, val_long, U_t, U_T
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    tot_tokens = tok_40a + tok_41a + tok_41b + tok_42a + tok_42b + tok_42c + tok_43 + tok_44 + tok_45a + tok_45b + tok_45c + tok_46a + tok_46b + tok_46c + tok_46d
    return {
        "layers_mid": layers_mid,
        "layers_polished": layers_polished,
        "swap_logs": swap_logs,
        "d_random": d_random,
        "meta": {
            "total_tokens": int(tot_tokens),
            "overdet_ratio": float(tot_tokens * D_FULL) / float(N_PARAMS),
            "n_params": int(N_PARAMS),
            "enable_stage35_swaps": bool(enable_stage35_swaps),
            "enable_lowscale_curriculum": bool(enable_lowscale_curriculum),
            "enable_cauchy_irls": bool(enable_cauchy_irls),
            "phases": meta_phases,
            "elapsed_sec": float(time.perf_counter() - t0),
            "oracle_calls": int(oracle.calls - calls_start),
            "oracle_tokens": int(oracle.tokens_queried - toks_start),
        },
    }
