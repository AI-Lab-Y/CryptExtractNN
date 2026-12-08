"""
Track 3A Iteration 03 — Strictly Native IEEE-754 FP32 Canonical ReLU Dual-Stack T5
Model, StrictDtypeAuditor, Zero-Leakage Oracle, Analytical FP64 Solver Engine, and
Post-Hoc L3 Evaluator.

Separated Precision Policy:
  - Target Forward: STRICT native IEEE-754 np.float32 (every weight, gain, bias,
    scalar constant, and intermediate tensor audited at runtime by StrictDtypeAuditor;
    black-box oracle rejects non-float32 inputs so attacker cannot smuggle >32-bit inputs).
  - Recovery Solver: STRICT IEEE-754 np.float64 (zero >64-bit arithmetic; AST +
    sys.modules + runtime float64/finiteness audit).
"""
from __future__ import annotations

import ast
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from t5_fp32_online_model import (
    StrictDtypeAuditor,
    T5Config,
    T5ModelFP32,
    build_fp32_replica_from_canon,
    make_blackbox_oracle_fp32,
    reachable_bucket_info,
    relative_position_bucket_t5,
    rms_norm_fp32_audited,
    verify_fp32_32bit_accumulation,
)


FORBIDDEN_SYS_MODULES = frozenset({
    "mpmath", "gmpy", "gmpy2", "bigfloat", "flint", "sympy",
})
FORBIDDEN_HIGH_PREC_MODULES = frozenset({
    "mpmath", "gmpy", "gmpy2", "bigfloat", "flint", "decimal", "fractions", "sympy",
})
FORBIDDEN_HIGH_PREC_ATTRS = frozenset({
    "float128", "longdouble", "clongdouble", "complex256", "Decimal", "Fraction",
})


# ==============================================================================
# 1. Offline Solver Precision Auditors (Online FP32 Model lives in t5_fp32_online_model.py)
# ==============================================================================

def audit_fp64_solver_runtime(arrays=None, label: str = "", scan_dir: Optional[str] = None) -> None:
    """Audit that the solver strictly uses <= IEEE-754 FP64 (zero >64-bit modules/arrays)."""
    loaded = [m for m in FORBIDDEN_SYS_MODULES if m in sys.modules]
    if loaded:
        raise RuntimeError(f"[FP64SolverAudit:{label}] Forbidden high-precision modules loaded: {loaded}")
    if arrays is not None:
        for i, arr in enumerate(arrays):
            if arr is None:
                continue
            a = np.asarray(arr)
            if a.dtype != np.float64:
                raise TypeError(
                    f"[FP64SolverAudit:{label}] array[{i}] has dtype {a.dtype}, expected float64"
                )
            if not np.all(np.isfinite(a)):
                raise ValueError(f"[FP64SolverAudit:{label}] array[{i}] contains non-finite values")
    if scan_dir is not None:
        for fname in sorted(os.listdir(scan_dir)):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(scan_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=fpath)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        if root in FORBIDDEN_HIGH_PREC_MODULES:
                            raise RuntimeError(f"[ASTAudit] Forbidden import '{alias.name}' in {fname}")
                elif isinstance(node, ast.ImportFrom):
                    if node.module:
                        root = node.module.split(".")[0]
                        if root in FORBIDDEN_HIGH_PREC_MODULES:
                            raise RuntimeError(f"[ASTAudit] Forbidden import-from '{node.module}' in {fname}")
                elif isinstance(node, ast.Attribute):
                    if node.attr in FORBIDDEN_HIGH_PREC_ATTRS:
                        raise RuntimeError(f"[ASTAudit] Forbidden attribute '.{node.attr}' in {fname}")


def collect_recovered_n1_arrays(rec: Dict) -> List[np.ndarray]:
    arrs = [rec["g_dec"]]
    for stack in ("dec", "enc"):
        for k in ("B", "W", "V"):
            arrs.extend(rec[stack][k])
    arrs.extend(rec["C"])
    return arrs


def collect_recovered_l3_arrays(rec_canon: Dict) -> List[np.ndarray]:
    arrs = [rec_canon["dec_g"], rec_canon["enc_bias"], rec_canon["dec_bias"]]
    for blk in rec_canon["enc"]:
        arrs.extend(blk.values())
    for blk in rec_canon["dec"]:
        arrs.extend(blk.values())
    return arrs


# ==============================================================================
# 4. FP64 Solver Helpers & Analytical Multi-Token Forward / JVP / VJP Engine
# ==============================================================================

def rms_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + float(eps))
    return x / r


def rms_jac(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = x.shape[0]
    r2 = float(np.mean(x * x) + float(eps))
    r = math.sqrt(r2)
    return (np.eye(d, dtype=np.float64) - np.outer(x, x) / (d * r2)) / r


def softmax_np(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z_max = np.max(z, axis=axis, keepdims=True)
    e = np.exp(z - z_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def _rms_fwd_jvp(x, dx=None, eps=1e-6):
    r2 = np.mean(x * x, axis=-1, keepdims=True) + float(eps)
    r = np.sqrt(r2)
    y = x / r
    if dx is None:
        return y, (x, r, r2)
    xdx = np.mean(x * dx, axis=-1, keepdims=True)
    dy = dx / r - x * (xdx / (r * r2))
    return y, dy, (x, r, r2)


def _rms_vjp(gy, cache):
    x, r, r2 = cache
    d = x.shape[-1]
    dot = np.sum(gy * x, axis=-1, keepdims=True) / (d * r * r2)
    return gy / r - x * dot


def _attn_fwd(xq, xkv, qW, kW, vW, oW, bias_mat=None, causal=False):
    q = np.einsum("bnd,hdr->bhnr", xq, qW)
    k = np.einsum("bmd,hdr->bhmr", xkv, kW)
    v = np.einsum("bmd,hdr->bhmr", xkv, vW)
    sc = np.einsum("bhnr,bhmr->bhnm", q, k)
    if bias_mat is not None:
        sc = sc + bias_mat[None, :, :, :]
    if causal:
        n, m = xq.shape[1], xkv.shape[1]
        mask = np.arange(m)[None, :] > np.arange(n)[:, None]
        sc = np.where(mask[None, None, :, :], -np.inf, sc)
    sm = np.max(sc, axis=-1, keepdims=True)
    w = np.exp(sc - sm)
    w = w / np.sum(w, axis=-1, keepdims=True)
    ctx = np.einsum("bhnm,bhmr->bhnr", w, v)
    out = np.einsum("bhnr,hrd->bnd", ctx, oW)
    return out, (xq, xkv, qW, kW, vW, oW, q, k, v, w, ctx)


def _attn_jvp(dxq, dxkv, dqW, dkW, dvW, doW, dbias_mat, cache):
    xq, xkv, qW, kW, vW, oW, q, k, v, w, ctx = cache
    dq = np.einsum("bnd,hdr->bhnr", dxq, qW) + np.einsum("bnd,hdr->bhnr", xq, dqW)
    dk = np.einsum("bmd,hdr->bhmr", dxkv, kW) + np.einsum("bmd,hdr->bhmr", xkv, dkW)
    dv = np.einsum("bmd,hdr->bhmr", dxkv, vW) + np.einsum("bmd,hdr->bhmr", xkv, dvW)
    dsc = np.einsum("bhnr,bhmr->bhnm", dq, k) + np.einsum("bhnr,bhmr->bhnm", q, dk)
    if dbias_mat is not None:
        dsc = dsc + dbias_mat[None, :, :, :]
    dw = w * (dsc - np.sum(w * dsc, axis=-1, keepdims=True))
    dctx = np.einsum("bhnm,bhmr->bhnr", dw, v) + np.einsum("bhnm,bhmr->bhnr", w, dv)
    return np.einsum("bhnr,hrd->bnd", dctx, oW) + np.einsum("bhnr,hrd->bnd", ctx, doW)


def _attn_vjp(gout, cache, need_bias=False):
    xq, xkv, qW, kW, vW, oW, q, k, v, w, ctx = cache
    goW = np.einsum("bhnr,bnd->hrd", ctx, gout)
    gctx = np.einsum("bnd,hrd->bhnr", gout, oW)
    gw = np.einsum("bhnr,bhmr->bhnm", gctx, v)
    gv = np.einsum("bhnm,bhnr->bhmr", w, gctx)
    gsc = w * (gw - np.sum(w * gw, axis=-1, keepdims=True))
    gbias = np.sum(gsc, axis=0) if need_bias else None
    gq = np.einsum("bhnm,bhmr->bhnr", gsc, k)
    gk = np.einsum("bhnm,bhnr->bhmr", gsc, q)
    gqW = np.einsum("bnd,bhnr->hdr", xq, gq)
    gxq = np.einsum("bhnr,hdr->bnd", gq, qW)
    gkW = np.einsum("bmd,bhmr->hdr", xkv, gk)
    gxkv = np.einsum("bhmr,hdr->bmd", gk, kW)
    gvW = np.einsum("bmd,bhmr->hdr", xkv, gv)
    gxkv = gxkv + np.einsum("bhmr,hdr->bmd", gv, vW)
    return gxq, gxkv, gqW, gkW, gvW, goW, gbias


def canon_fwd(p, cfg: T5Config, Xe, Yd, fixed_M=None):
    nd = Yd.shape[1]
    dp = np.arange(nd, dtype=np.int64)
    db = relative_position_bucket_t5(dp[None, :] - dp[:, None], False, cfg.buckets, cfg.max_distance)
    dec_bmat = p["dec_bias"][:, db]
    enc_caches = []
    enc_bkt = None
    if fixed_M is None:
        ne = Xe.shape[1]
        ep = np.arange(ne, dtype=np.int64)
        enc_bkt = relative_position_bucket_t5(ep[None, :] - ep[:, None], True, cfg.buckets, cfg.max_distance)
        enc_bmat = p["enc_bias"][:, enc_bkt]
        x = Xe
        for blk in p["enc"]:
            h1, c_n1 = _rms_fwd_jvp(x, eps=cfg.eps)
            a_out, c_att = _attn_fwd(h1, h1, blk["q"], blk["k"], blk["v"], blk["o"], enc_bmat, causal=False)
            x1 = x + a_out
            h2, c_n2 = _rms_fwd_jvp(x1, eps=cfg.eps)
            z = h2 @ blk["wi"]
            mask = (z > 0.0).astype(np.float64)
            x = x1 + (z * mask) @ blk["wo"]
            enc_caches.append((c_n1, c_att, c_n2, h2, z, mask))
        M, c_n_enc = _rms_fwd_jvp(x, eps=cfg.eps)
    else:
        M, c_n_enc = fixed_M, None

    dec_caches = []
    y = Yd
    for blk in p["dec"]:
        h1, c_n1 = _rms_fwd_jvp(y, eps=cfg.eps)
        sa, c_sa = _attn_fwd(h1, h1, blk["sq"], blk["sk"], blk["sv"], blk["so"], dec_bmat, causal=True)
        y1 = y + sa
        h2, c_n2 = _rms_fwd_jvp(y1, eps=cfg.eps)
        ca, c_ca = _attn_fwd(h2, M, blk["cq"], blk["ck"], blk["cv"], blk["co"], None, causal=False)
        y2 = y1 + ca
        h3, c_n3 = _rms_fwd_jvp(y2, eps=cfg.eps)
        z = h3 @ blk["wi"]
        mask = (z > 0.0).astype(np.float64)
        y = y2 + (z * mask) @ blk["wo"]
        dec_caches.append((c_n1, c_sa, c_n2, c_ca, c_n3, h3, z, mask))
    yf, c_nf = _rms_fwd_jvp(y, eps=cfg.eps)
    out = yf * p["dec_g"][None, None, :]
    return out, (enc_bkt, db, enc_caches, c_n_enc, dec_caches, c_nf, yf, fixed_M is not None)


def canon_jvp(p, dp_dict, cfg: T5Config, Xe, Yd, cache):
    enc_bkt, db, enc_caches, c_n_enc, dec_caches, c_nf, yf, is_fixed_M = cache
    if not is_fixed_M:
        d_enc_bmat = dp_dict["enc_bias"][:, enc_bkt]
        dx = np.zeros_like(Xe)
        for blk, dblk, (c_n1, c_att, c_n2, h2, z, mask) in zip(p["enc"], dp_dict["enc"], enc_caches):
            _, dh1, _ = _rms_fwd_jvp(c_n1[0], dx, eps=cfg.eps)
            da = _attn_jvp(dh1, dh1, dblk["q"], dblk["k"], dblk["v"], dblk["o"], d_enc_bmat, c_att)
            dx1 = dx + da
            _, dh2, _ = _rms_fwd_jvp(c_n2[0], dx1, eps=cfg.eps)
            dz = dh2 @ blk["wi"] + h2 @ dblk["wi"]
            dx = dx1 + (dz * mask) @ blk["wo"] + (z * mask) @ dblk["wo"]
        _, dM, _ = _rms_fwd_jvp(c_n_enc[0], dx, eps=cfg.eps)
    else:
        dM = np.zeros_like(dec_caches[0][3][1])

    d_dec_bmat = dp_dict["dec_bias"][:, db]
    dy = np.zeros_like(Yd)
    for blk, dblk, (c_n1, c_sa, c_n2, c_ca, c_n3, h3, z, mask) in zip(p["dec"], dp_dict["dec"], dec_caches):
        _, dh1, _ = _rms_fwd_jvp(c_n1[0], dy, eps=cfg.eps)
        dsa = _attn_jvp(dh1, dh1, dblk["sq"], dblk["sk"], dblk["sv"], dblk["so"], d_dec_bmat, c_sa)
        dy1 = dy + dsa
        _, dh2, _ = _rms_fwd_jvp(c_n2[0], dy1, eps=cfg.eps)
        dca = _attn_jvp(dh2, dM, dblk["cq"], dblk["ck"], dblk["cv"], dblk["co"], None, c_ca)
        dy2 = dy1 + dca
        _, dh3, _ = _rms_fwd_jvp(c_n3[0], dy2, eps=cfg.eps)
        dz = dh3 @ blk["wi"] + h3 @ dblk["wi"]
        dy = dy2 + (dz * mask) @ blk["wo"] + (z * mask) @ dblk["wo"]
    _, dyf, _ = _rms_fwd_jvp(c_nf[0], dy, eps=cfg.eps)
    return dyf * p["dec_g"][None, None, :] + yf * dp_dict["dec_g"][None, None, :]


def canon_vjp(p, cfg: T5Config, gout, cache):
    enc_bkt, db, enc_caches, c_n_enc, dec_caches, c_nf, yf, is_fixed_M = cache
    H, B = cfg.heads, cfg.buckets
    gp = {
        "dec_g": np.sum(gout * yf, axis=(0, 1)),
        "enc_bias": np.zeros((H, B), dtype=np.float64),
        "dec_bias": np.zeros((H, B), dtype=np.float64),
        "enc": [None] * cfg.enc_layers,
        "dec": [None] * cfg.dec_layers,
    }
    gyf = gout * p["dec_g"][None, None, :]
    gy = _rms_vjp(gyf, c_nf)
    gM = np.zeros_like(dec_caches[0][3][1])
    for l in range(cfg.dec_layers - 1, -1, -1):
        blk = p["dec"][l]
        c_n1, c_sa, c_n2, c_ca, c_n3, h3, z, mask = dec_caches[l]
        gwo = np.einsum("bnm,bnd->md", z * mask, gy)
        gz = (gy @ blk["wo"].T) * mask
        gwi = np.einsum("bnd,bnm->dm", h3, gz)
        gh3 = gz @ blk["wi"].T
        gy2 = gy + _rms_vjp(gh3, c_n3)
        gh2, gM_l, gcq, gck, gcv, gco, _ = _attn_vjp(gy2, c_ca, need_bias=False)
        gM = gM + gM_l
        gy1 = gy2 + _rms_vjp(gh2, c_n2)
        gh1_q, gh1_k, gsq, gsk, gsv, gso, g_dbmat = _attn_vjp(gy1, c_sa, need_bias=True)
        for h in range(H):
            np.add.at(gp["dec_bias"][h], db, g_dbmat[h])
        gy = gy1 + _rms_vjp(gh1_q + gh1_k, c_n1)
        gp["dec"][l] = {
            "sq": gsq, "sk": gsk, "sv": gsv, "so": gso,
            "cq": gcq, "ck": gck, "cv": gcv, "co": gco,
            "wi": gwi, "wo": gwo,
        }
    if not is_fixed_M:
        gx = _rms_vjp(gM, c_n_enc)
        for l in range(cfg.enc_layers - 1, -1, -1):
            blk = p["enc"][l]
            c_n1, c_att, c_n2, h2, z, mask = enc_caches[l]
            gwo = np.einsum("bnm,bnd->md", z * mask, gx)
            gz = (gx @ blk["wo"].T) * mask
            gwi = np.einsum("bnd,bnm->dm", h2, gz)
            gh2 = gz @ blk["wi"].T
            gx1 = gx + _rms_vjp(gh2, c_n2)
            gh1_q, gh1_k, gq, gk, gv, go, g_ebmat = _attn_vjp(gx1, c_att, need_bias=True)
            for h in range(H):
                np.add.at(gp["enc_bias"][h], enc_bkt, g_ebmat[h])
            gx = gx1 + _rms_vjp(gh1_q + gh1_k, c_n1)
            gp["enc"][l] = {"q": gq, "k": gk, "v": gv, "o": go, "wi": gwi, "wo": gwo}
    else:
        for l in range(cfg.enc_layers):
            blk = p["enc"][l]
            gp["enc"][l] = {k: np.zeros_like(v) for k, v in blk.items()}
    return gp


def factor_rank_r(M: np.ndarray, r: int) -> Tuple[np.ndarray, np.ndarray]:
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    sr = np.sqrt(np.maximum(s[:r], 0.0))
    return (U[:, :r] * sr[None, :]).astype(np.float64), (sr[:, None] * Vt[:r, :]).astype(np.float64)


# ==============================================================================
# 5. Post-Hoc Evaluators (Stage A n=1 & Complete L3 Multi-Token + FP32 Replica)
# ==============================================================================

def _align_ffn_layer(W_true_dm, V_true_md, W_rec_dm, V_rec_md):
    Wt = W_true_dm.T.copy()
    Vt = V_true_md.copy()
    Wr = W_rec_dm.T.copy()
    Vr = V_rec_md.copy()
    nt = np.linalg.norm(Wt, axis=1, keepdims=True)
    Wt_u = Wt / nt; Vt_s = Vt * nt
    nr = np.linalg.norm(Wr, axis=1, keepdims=True)
    Wr_u = Wr / nr; Vr_s = Vr * nr
    ri, ci = linear_sum_assignment(-np.abs(Wt_u @ Wr_u.T))
    signed_dots = np.sum(Wt_u[ri] * Wr_u[ci], axis=1)
    n_correct_sign = int(np.sum(signed_dots > 0.0))
    n_total = int(Wt.shape[0])
    w_l2_err = float(np.max(np.linalg.norm(Wt_u[ri] - Wr_u[ci], axis=1)))
    v_rel_err = float(
        np.max(np.linalg.norm(Vt_s[ri] - Vr_s[ci], axis=1) / np.maximum(np.linalg.norm(Vt_s[ri], axis=1), 1e-12))
    )
    return {
        "n_total": n_total, "n_correct_sign": n_correct_sign,
        "sign_acc": n_correct_sign / float(n_total),
        "max_W_l2_err": w_l2_err, "max_V_rel_err": v_rel_err,
    }


def _extract_true_canonical_invariants(model: T5ModelFP32) -> Dict[str, object]:
    """Post-hoc ground-truth canonical invariants computed from FP32 target weights cast to FP64."""
    cfg = model.cfg
    d, H, Le, Ld = cfg.d, cfg.heads, cfg.enc_layers, cfg.dec_layers
    enc_VO = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_QK = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_Wi, enc_Wo, B_enc = [], [], []
    for l, blk in enumerate(model.enc_blocks):
        g1 = blk["g1"].astype(np.float64); g2 = blk["g2"].astype(np.float64)
        for h in range(H):
            enc_VO[l, h] = (g1[:, None] * blk["self"]["v"][h].astype(np.float64)) @ blk["self"]["o"][h].astype(np.float64)
            enc_QK[l, h] = (g1[:, None] * blk["self"]["q"][h].astype(np.float64)) @ (
                blk["self"]["k"][h].astype(np.float64).T * g1[None, :]
            )
        B_enc.append(np.sum(enc_VO[l], axis=0).T)
        enc_Wi.append(g2[:, None] * blk["wi"].astype(np.float64))
        enc_Wo.append(blk["wo"].astype(np.float64))

    dec_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_Wi, dec_Wo, B_dec, C_cross = [], [], [], []
    g_enc = model.enc_g.astype(np.float64)
    for l, blk in enumerate(model.dec_blocks):
        g1 = blk["g1"].astype(np.float64); g2 = blk["g2"].astype(np.float64); g3 = blk["g3"].astype(np.float64)
        for h in range(H):
            dec_VO[l, h] = (g1[:, None] * blk["self"]["v"][h].astype(np.float64)) @ blk["self"]["o"][h].astype(np.float64)
            dec_QK[l, h] = (g1[:, None] * blk["self"]["q"][h].astype(np.float64)) @ (
                blk["self"]["k"][h].astype(np.float64).T * g1[None, :]
            )
            cross_VO[l, h] = (g_enc[:, None] * blk["cross"]["v"][h].astype(np.float64)) @ blk["cross"]["o"][h].astype(np.float64)
            cross_QK[l, h] = (g2[:, None] * blk["cross"]["q"][h].astype(np.float64)) @ (
                blk["cross"]["k"][h].astype(np.float64).T * g_enc[None, :]
            )
        B_dec.append(np.sum(dec_VO[l], axis=0).T)
        C_cross.append(np.sum(cross_VO[l], axis=0).T)
        dec_Wi.append(g3[:, None] * blk["wi"].astype(np.float64))
        dec_Wo.append(blk["wo"].astype(np.float64))

    enc_bias = (model.enc_bias.astype(np.float64) - model.enc_bias[:, 0:1].astype(np.float64))
    enc_bias[:, cfg.buckets // 2] = 0.0
    dec_bias = (model.dec_bias.astype(np.float64) - model.dec_bias[:, 0:1].astype(np.float64))
    return {
        "dec_g": model.dec_g.astype(np.float64).copy(),
        "B_enc": B_enc, "B_dec": B_dec, "C_cross": C_cross,
        "enc_VO": enc_VO, "enc_QK": enc_QK, "enc_Wi": enc_Wi, "enc_Wo": enc_Wo,
        "dec_VO": dec_VO, "dec_QK": dec_QK, "cross_VO": cross_VO, "cross_QK": cross_QK,
        "dec_Wi": dec_Wi, "dec_Wo": dec_Wo,
        "enc_bias": enc_bias, "dec_bias": dec_bias,
    }


def evaluate_recovered_n1_fp32(model: T5ModelFP32, rec_n1: Dict, eval_seed: int = 88888) -> Dict[str, object]:
    """Post-hoc Stage A (n=1 dual-stack) canonical parameter & unseen FP32 functional evaluator."""
    cfg = model.cfg
    tr = _extract_true_canonical_invariants(model)
    g_rel = float(np.linalg.norm(rec_n1["g_dec"] - tr["dec_g"]) / np.linalg.norm(tr["dec_g"]))
    dec_B_errs = [float(np.linalg.norm(rec_n1["dec"]["B"][l] - tr["B_dec"][l]) / np.linalg.norm(tr["B_dec"][l])) for l in range(cfg.dec_layers)]
    enc_B_errs = [float(np.linalg.norm(rec_n1["enc"]["B"][l] - tr["B_enc"][l]) / np.linalg.norm(tr["B_enc"][l])) for l in range(cfg.enc_layers)]
    C_errs = [float(np.linalg.norm(rec_n1["C"][l] - tr["C_cross"][l]) / np.linalg.norm(tr["C_cross"][l])) for l in range(cfg.dec_layers)]
    dec_ffn = [_align_ffn_layer(tr["dec_Wi"][l], tr["dec_Wo"][l], rec_n1["dec"]["W"][l].T, rec_n1["dec"]["V"][l]) for l in range(cfg.dec_layers)]
    enc_ffn = [_align_ffn_layer(tr["enc_Wi"][l], tr["enc_Wo"][l], rec_n1["enc"]["W"][l].T, rec_n1["enc"]["V"][l]) for l in range(cfg.enc_layers)]

    # Unseen n=1 multi-scale check directly against native FP32 target!
    rng = np.random.default_rng(eval_seed)
    max_abs = 0.0
    for sc in (0.1, 0.5, 1.5, 5.0, 20.0):
        xe32 = (sc * rng.standard_normal((64, 1, cfg.d))).astype(np.float32)
        yd32 = (sc * rng.standard_normal((64, 1, cfg.d))).astype(np.float32)
        y_true = model.forward_full(xe32, yd32)[:, 0, :].astype(np.float64)
        # Forward recovered n=1
        x = xe32[:, 0, :].astype(np.float64)
        for l in range(cfg.enc_layers):
            x = x + rms_norm(x, cfg.eps) @ rec_n1["enc"]["B"][l].T
            x = x + np.maximum(0.0, rms_norm(x, cfg.eps) @ rec_n1["enc"]["W"][l].T) @ rec_n1["enc"]["V"][l]
        z_enc = rms_norm(x, cfg.eps)
        y = yd32[:, 0, :].astype(np.float64)
        for l in range(cfg.dec_layers):
            y = y + rms_norm(y, cfg.eps) @ rec_n1["dec"]["B"][l].T + z_enc @ rec_n1["C"][l].T
            y = y + np.maximum(0.0, rms_norm(y, cfg.eps) @ rec_n1["dec"]["W"][l].T) @ rec_n1["dec"]["V"][l]
        y_pred = rms_norm(y, cfg.eps) * rec_n1["g_dec"][None, :]
        max_abs = max(max_abs, float(np.max(np.abs(y_pred - y_true))))

    n_sign_ok = sum(x["n_correct_sign"] for x in dec_ffn + enc_ffn)
    n_sign_tot = sum(x["n_total"] for x in dec_ffn + enc_ffn)
    worst_param = max(
        [g_rel] + dec_B_errs + enc_B_errs + C_errs
        + [x["max_W_l2_err"] for x in dec_ffn + enc_ffn]
        + [x["max_V_rel_err"] for x in dec_ffn + enc_ffn]
    )
    return {
        "g_dec_rel_err": g_rel, "dec_B_errs": dec_B_errs, "enc_B_errs": enc_B_errs, "C_errs": C_errs,
        "dec_ffn": dec_ffn, "enc_ffn": enc_ffn,
        "signs_correct": n_sign_ok, "signs_total": n_sign_tot,
        "worst_n1_param_err": worst_param, "unseen_n1_max_abs": max_abs,
    }


def evaluate_recovered_l3_fp32(model: T5ModelFP32, rec_canon: Dict, eval_seed: int = 99999) -> Dict[str, object]:
    """Strict post-hoc L3 evaluator: canonical gauge invariants + native FP32 replica unseen multi-length tests."""
    cfg = model.cfg
    audit_fp64_solver_runtime(collect_recovered_l3_arrays(rec_canon), label="eval_l3_recovered")
    tr = _extract_true_canonical_invariants(model)

    d, H, Le, Ld = cfg.d, cfg.heads, cfg.enc_layers, cfg.dec_layers
    rc_enc_VO = np.zeros((Le, H, d, d), dtype=np.float64)
    rc_enc_QK = np.zeros((Le, H, d, d), dtype=np.float64)
    rc_dec_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    rc_dec_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    rc_cross_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    rc_cross_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    for l, blk in enumerate(rec_canon["enc"]):
        for h in range(H):
            rc_enc_VO[l, h] = blk["v"][h] @ blk["o"][h]
            rc_enc_QK[l, h] = blk["q"][h] @ blk["k"][h].T
    for l, blk in enumerate(rec_canon["dec"]):
        for h in range(H):
            rc_dec_VO[l, h] = blk["sv"][h] @ blk["so"][h]
            rc_dec_QK[l, h] = blk["sq"][h] @ blk["sk"][h].T
            rc_cross_VO[l, h] = blk["cv"][h] @ blk["co"][h]
            rc_cross_QK[l, h] = blk["cq"][h] @ blk["ck"][h].T

    rc_enc_bias = rec_canon["enc_bias"] - rec_canon["enc_bias"][:, 0:1]
    rc_enc_bias[:, cfg.buckets // 2] = 0.0
    rc_dec_bias = rec_canon["dec_bias"] - rec_canon["dec_bias"][:, 0:1]
    binfo = reachable_bucket_info(cfg)

    # 1. g_dec
    g_dec_rel = float(np.linalg.norm(rec_canon["dec_g"] - tr["dec_g"]) / np.linalg.norm(tr["dec_g"]))
    # 2. FFN
    dec_ffn = [_align_ffn_layer(tr["dec_Wi"][l], tr["dec_Wo"][l], rec_canon["dec"][l]["wi"], rec_canon["dec"][l]["wo"]) for l in range(Ld)]
    enc_ffn = [_align_ffn_layer(tr["enc_Wi"][l], tr["enc_Wo"][l], rec_canon["enc"][l]["wi"], rec_canon["enc"][l]["wo"]) for l in range(Le)]

    # 3. Decoder Self-Attn (SINGLE global cross-layer head permutation!)
    dec_bkts = binfo["dec_buckets"]
    cost_d = np.zeros((H, H), dtype=np.float64)
    for hr in range(H):
        for ht in range(H):
            cost_d[hr, ht] = sum(
                np.linalg.norm(rc_dec_VO[l, hr] - tr["dec_VO"][l, ht]) / np.linalg.norm(tr["dec_VO"][l, ht])
                + np.linalg.norm(rc_dec_QK[l, hr] - tr["dec_QK"][l, ht]) / np.linalg.norm(tr["dec_QK"][l, ht])
                for l in range(Ld)
            ) + np.linalg.norm(rc_dec_bias[hr, dec_bkts] - tr["dec_bias"][ht, dec_bkts])
    _, perm_dec = linear_sum_assignment(cost_d)
    dec_vo_max_rel = float(max(
        np.linalg.norm(rc_dec_VO[l, h] - tr["dec_VO"][l, perm_dec[h]]) / np.linalg.norm(tr["dec_VO"][l, perm_dec[h]])
        for l in range(Ld) for h in range(H)
    ))
    dec_qk_max_rel = float(max(
        np.linalg.norm(rc_dec_QK[l, h] - tr["dec_QK"][l, perm_dec[h]]) / np.linalg.norm(tr["dec_QK"][l, perm_dec[h]])
        for l in range(Ld) for h in range(H)
    ))
    dec_bias_diff = rc_dec_bias[:, dec_bkts] - tr["dec_bias"][perm_dec][:, dec_bkts]
    dec_bias_max_abs = float(np.max(np.abs(dec_bias_diff)))

    # 4. Cross-Attn (per-layer head permutation)
    cross_vo_errs, cross_qk_errs = [], []
    for l in range(Ld):
        cost_c = np.zeros((H, H), dtype=np.float64)
        for hr in range(H):
            for ht in range(H):
                cost_c[hr, ht] = (
                    np.linalg.norm(rc_cross_VO[l, hr] - tr["cross_VO"][l, ht]) / np.linalg.norm(tr["cross_VO"][l, ht])
                    + np.linalg.norm(rc_cross_QK[l, hr] - tr["cross_QK"][l, ht]) / np.linalg.norm(tr["cross_QK"][l, ht])
                )
        _, perm_c = linear_sum_assignment(cost_c)
        for h in range(H):
            cross_vo_errs.append(float(np.linalg.norm(rc_cross_VO[l, h] - tr["cross_VO"][l, perm_c[h]]) / np.linalg.norm(tr["cross_VO"][l, perm_c[h]])))
            cross_qk_errs.append(float(np.linalg.norm(rc_cross_QK[l, h] - tr["cross_QK"][l, perm_c[h]]) / np.linalg.norm(tr["cross_QK"][l, perm_c[h]])))
    cross_vo_max_rel = float(max(cross_vo_errs))
    cross_qk_max_rel = float(max(cross_qk_errs))

    # 5. Encoder Self-Attn (SINGLE global cross-layer head permutation!)
    enc_bkts = binfo["enc_buckets"]
    cost_e = np.zeros((H, H), dtype=np.float64)
    for hr in range(H):
        for ht in range(H):
            cost_e[hr, ht] = sum(
                np.linalg.norm(rc_enc_VO[l, hr] - tr["enc_VO"][l, ht]) / np.linalg.norm(tr["enc_VO"][l, ht])
                + np.linalg.norm(rc_enc_QK[l, hr] - tr["enc_QK"][l, ht]) / np.linalg.norm(tr["enc_QK"][l, ht])
                for l in range(Le)
            ) + np.linalg.norm(rc_enc_bias[hr, enc_bkts] - tr["enc_bias"][ht, enc_bkts])
    _, perm_enc = linear_sum_assignment(cost_e)
    enc_vo_max_rel = float(max(
        np.linalg.norm(rc_enc_VO[l, h] - tr["enc_VO"][l, perm_enc[h]]) / np.linalg.norm(tr["enc_VO"][l, perm_enc[h]])
        for l in range(Le) for h in range(H)
    ))
    enc_qk_max_rel = float(max(
        np.linalg.norm(rc_enc_QK[l, h] - tr["enc_QK"][l, perm_enc[h]]) / np.linalg.norm(tr["enc_QK"][l, perm_enc[h]])
        for l in range(Le) for h in range(H)
    ))
    enc_bias_diff = rc_enc_bias[:, enc_bkts] - tr["enc_bias"][perm_enc][:, enc_bkts]
    enc_bias_max_abs = float(np.max(np.abs(enc_bias_diff)))

    # 6. Unseen multi-length multi-scale end-to-end test (400 seqs, strictly FP32 inputs!)
    # Compare BOTH: (a) native FP32 replica vs native FP32 oracle, and (b) FP64 canon vs native FP32 oracle.
    rep_fp32 = build_fp32_replica_from_canon(rec_canon, cfg)
    rng = np.random.default_rng(eval_seed)
    length_pairs = [(1, 1), (3, 4), (7, 5), (12, 10), (24, 26)]
    scales = [0.1, 0.5, 1.5, 5.0, 20.0]
    n_per = 16  # 5 * 5 * 16 = 400 unseen sequence pairs
    per_length_fp32 = {}
    per_length_fp64 = {}
    worst_abs_fp32 = 0.0
    worst_rel_fp32 = 0.0
    worst_abs_fp64 = 0.0
    worst_rel_fp64 = 0.0
    for ne, nd in length_pairs:
        ma32 = mr32 = ma64 = mr64 = 0.0
        for sc in scales:
            xe32 = (sc * rng.standard_normal((n_per, ne, d))).astype(np.float32)
            yd32 = (sc * rng.standard_normal((n_per, nd, d))).astype(np.float32)
            y_true = model.forward_full(xe32, yd32).astype(np.float64)
            y_rep32 = rep_fp32.forward_full(xe32, yd32).astype(np.float64)
            y_can64, _ = canon_fwd(rec_canon, cfg, xe32.astype(np.float64), yd32.astype(np.float64))

            d32 = np.abs(y_rep32 - y_true)
            d64 = np.abs(y_can64 - y_true)
            tnrm = float(np.linalg.norm(y_true))
            ma32 = max(ma32, float(np.max(d32)))
            mr32 = max(mr32, float(np.linalg.norm(d32) / max(tnrm, 1e-12)))
            ma64 = max(ma64, float(np.max(d64)))
            mr64 = max(mr64, float(np.linalg.norm(d64) / max(tnrm, 1e-12)))
        per_length_fp32[f"({ne},{nd})"] = {"max_abs": ma32, "max_rel": mr32}
        per_length_fp64[f"({ne},{nd})"] = {"max_abs": ma64, "max_rel": mr64}
        worst_abs_fp32 = max(worst_abs_fp32, ma32)
        worst_rel_fp32 = max(worst_rel_fp32, mr32)
        worst_abs_fp64 = max(worst_abs_fp64, ma64)
        worst_rel_fp64 = max(worst_rel_fp64, mr64)

    n_sign_ok = sum(x["n_correct_sign"] for x in dec_ffn + enc_ffn)
    n_sign_tot = sum(x["n_total"] for x in dec_ffn + enc_ffn)
    worst_canon_param_err = max(
        g_dec_rel, dec_vo_max_rel, dec_qk_max_rel, dec_bias_max_abs,
        cross_vo_max_rel, cross_qk_max_rel,
        enc_vo_max_rel, enc_qk_max_rel, enc_bias_max_abs,
        max(x["max_W_l2_err"] for x in dec_ffn + enc_ffn),
        max(x["max_V_rel_err"] for x in dec_ffn + enc_ffn),
    )

    l3_pass = bool(
        n_sign_ok == n_sign_tot
        and worst_canon_param_err <= 1e-3
        and worst_abs_fp32 <= 5e-5
        and worst_abs_fp64 <= 5e-5
    )
    return {
        "l3_pass": l3_pass,
        "signs_correct": n_sign_ok,
        "signs_total": n_sign_tot,
        "g_dec_rel_err": g_dec_rel,
        "dec_ffn": dec_ffn,
        "enc_ffn": enc_ffn,
        "dec_self": {
            "vo_max_rel": dec_vo_max_rel, "qk_max_rel": dec_qk_max_rel,
            "bias_max_abs": dec_bias_max_abs, "n_buckets": H * len(dec_bkts),
        },
        "dec_cross": {"vo_max_rel": cross_vo_max_rel, "qk_max_rel": cross_qk_max_rel},
        "enc_self": {
            "vo_max_rel": enc_vo_max_rel, "qk_max_rel": enc_qk_max_rel,
            "bias_max_abs": enc_bias_max_abs, "n_buckets": H * len(enc_bkts),
        },
        "worst_canon_param_err": worst_canon_param_err,
        "unseen_fp32_replica_max_abs": worst_abs_fp32,
        "unseen_fp32_replica_max_rel": worst_rel_fp32,
        "unseen_fp64_canon_max_abs": worst_abs_fp64,
        "unseen_fp64_canon_max_rel": worst_rel_fp64,
        "unseen_per_length_fp32": per_length_fp32,
        "unseen_per_length_fp64": per_length_fp64,
        "replica_checked_fp32_ops": int(rep_fp32.auditor.checked_ops),
    }


def run_negative_audit_traps(scan_dir: Optional[str] = None) -> Dict[str, bool]:
    """Comprehensive negative trap suite (FP32 target silent-upcast traps + FP64 solver ceiling traps)."""
    cfg = T5Config(enc_layers=2, dec_layers=2, d=8, heads=2, dkv=4, dff=16, buckets=8, max_distance=8)
    m = T5ModelFP32(cfg, seed=7, strict_audit=True)
    q, _ = make_blackbox_oracle_fp32(m)
    xe32 = np.ones((1, 2, 8), dtype=np.float32)
    yd32 = np.ones((1, 2, 8), dtype=np.float32)
    res: Dict[str, bool] = {}

    def expect_raise(name, fn, exc=(TypeError, ValueError, RuntimeError)):
        try:
            fn()
            res[name] = False
        except exc:
            res[name] = True

    # Target FP32 silent-upcasting & finiteness traps (10 traps)
    expect_raise("fp32_trap_xe_fp64", lambda: q(xe32.astype(np.float64), yd32))
    expect_raise("fp32_trap_yd_fp64", lambda: q(xe32, yd32.astype(np.float64)))
    bad = xe32.copy(); bad[0, 0, 0] = np.float32(np.nan)
    expect_raise("fp32_trap_nan_in", lambda: q(bad, yd32))
    bad2 = yd32.copy(); bad2[0, 0, 0] = np.float32(np.inf)
    expect_raise("fp32_trap_inf_in", lambda: q(xe32, bad2))
    m2 = T5ModelFP32(cfg, seed=7); m2.eps_s = 1e-6
    expect_raise("fp32_trap_pyfloat_eps", lambda: m2.forward_full(xe32, yd32))
    m3 = T5ModelFP32(cfg, seed=7); m3.dec_blocks[0]["wi"] = m3.dec_blocks[0]["wi"].astype(np.float64)
    expect_raise("fp32_trap_weight_fp64", lambda: m3.forward_full(xe32, yd32))
    m4 = T5ModelFP32(cfg, seed=7); m4.enc_bias = m4.enc_bias.astype(np.float64)
    expect_raise("fp32_trap_bias_fp64", lambda: m4.forward_full(xe32, yd32))
    m5 = T5ModelFP32(cfg, seed=7); m5.dec_g = m5.dec_g.astype(np.float64)
    expect_raise("fp32_trap_gain_fp64", lambda: m5.forward_full(xe32, yd32))
    m6 = T5ModelFP32(cfg, seed=7); m6.dec_blocks[0]["g1"] = m6.dec_blocks[0]["g1"].astype(np.float16)
    expect_raise("fp32_trap_gain_fp16", lambda: m6.forward_full(xe32, yd32))
    ovf = np.full((1, 2, 8), np.float32(1e25), dtype=np.float32)
    expect_raise("fp32_trap_overflow", lambda: q(xe32, ovf))

    # Solver FP64 ceiling & config traps (6 traps)
    expect_raise("solver_trap_fp32_arr", lambda: audit_fp64_solver_runtime([np.ones(4, dtype=np.float32)], "t"))
    expect_raise("solver_trap_nan_arr", lambda: audit_fp64_solver_runtime([np.array([np.nan], dtype=np.float64)], "t"))
    expect_raise("cfg_trap_1layer", lambda: T5Config(enc_layers=1, dec_layers=2, d=8, heads=2, dkv=4, dff=16, buckets=8, max_distance=8))
    expect_raise("cfg_trap_1head", lambda: T5Config(enc_layers=2, dec_layers=2, d=8, heads=1, dkv=8, dff=16, buckets=8, max_distance=8))
    expect_raise("cfg_trap_dkv1", lambda: T5Config(enc_layers=2, dec_layers=2, d=4, heads=4, dkv=1, dff=8, buckets=8, max_distance=8))
    expect_raise("cfg_trap_bad_buckets", lambda: T5Config(enc_layers=2, dec_layers=2, d=8, heads=2, dkv=4, dff=16, buckets=6, max_distance=8))

    if scan_dir is not None:
        audit_fp64_solver_runtime(scan_dir=scan_dir, label="ast_scan")
    return res
