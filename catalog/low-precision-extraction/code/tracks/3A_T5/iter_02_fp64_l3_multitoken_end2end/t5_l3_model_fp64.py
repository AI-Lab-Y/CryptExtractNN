"""Canonical ReLU T5 Dual-Stack Model, Strict Zero-Leakage Multi-Token FP64 Oracle,
Analytical Multi-Token JVP/VJP Engine, and Post-Hoc L3 Canonical Evaluator.

All computations strictly use IEEE-754 float64 (NumPy / SciPy).
No arbitrary-precision libraries (mpmath, gmpy2, sympy, decimal, fractions) or >64-bit floats are allowed.
Target parameters live privately inside the black-box oracle closure and are never exposed
to any recovery routine; they are inspected only by the post-recovery evaluator.
"""
import ast
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


BANNED_EXTERNAL_MODULES = ("mpmath", "gmpy2", "sympy", "bigfloat", "flint", "mpfr")
BANNED_IMPORT_MODULES = BANNED_EXTERNAL_MODULES + ("decimal", "fractions")
BANNED_DTYPE_ATTRS = ("float128", "longdouble", "clongdouble", "float96", "complex256")


def collect_recovered_n1_arrays(rec):
    """Collect every numeric tensor in a recovered n=1 dual-stack dictionary."""
    arrs = [rec["g_dec"]]
    arrs.extend(rec["C"])
    for stack_name in ("dec", "enc"):
        for key in ("B", "W", "V"):
            arrs.extend(rec[stack_name][key])
    return arrs


def collect_recovered_l3_arrays(rec_canon):
    """Collect every numeric tensor in a recovered canonical multi-token L3 dictionary."""
    arrs = [rec_canon["dec_g"], rec_canon["enc_bias"], rec_canon["dec_bias"]]
    for blk in rec_canon["enc"]:
        for k in ("q", "k", "v", "o", "wi", "wo"):
            arrs.append(blk[k])
    for blk in rec_canon["dec"]:
        for k in ("sq", "sk", "sv", "so", "cq", "ck", "cv", "co", "wi", "wo"):
            arrs.append(blk[k])
    return arrs


def audit_fp64_runtime(arrays=(), label="runtime", check_source_dir=None):
    """Verify strict <= IEEE-754 FP64 compliance, zero arbitrary-precision modules, and finiteness."""
    for mod in BANNED_EXTERNAL_MODULES:
        if mod in sys.modules:
            raise AssertionError(
                f"[{label}] Precision policy violation: banned module '{mod}' is loaded"
            )
    if check_source_dir is not None:
        src_dir = Path(check_source_dir)
        for pyf in sorted(src_dir.glob("*.py")):
            tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] in BANNED_IMPORT_MODULES:
                            raise AssertionError(
                                f"[{label}] Banned import '{alias.name}' in {pyf.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    if (node.module or "").split(".")[0] in BANNED_IMPORT_MODULES:
                        raise AssertionError(
                            f"[{label}] Banned from-import '{node.module}' in {pyf.name}"
                        )
                    for alias in node.names:
                        if alias.name in BANNED_DTYPE_ATTRS:
                            raise AssertionError(
                                f"[{label}] Banned dtype import '{alias.name}' in {pyf.name}"
                            )
                elif isinstance(node, ast.Attribute) and node.attr in BANNED_DTYPE_ATTRS:
                    raise AssertionError(
                        f"[{label}] Banned dtype attribute '{node.attr}' in {pyf.name}"
                    )
                elif isinstance(node, ast.Name) and node.id in BANNED_DTYPE_ATTRS:
                    raise AssertionError(
                        f"[{label}] Banned dtype name '{node.id}' in {pyf.name}"
                    )
    for idx, arr in enumerate(arrays):
        if isinstance(arr, np.ndarray):
            if arr.dtype != np.float64:
                raise AssertionError(
                    f"[{label}] Array[{idx}] dtype={arr.dtype}, expected float64"
                )
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"[{label}] Array[{idx}] contains non-finite values")
        elif isinstance(arr, np.floating):
            if arr.dtype != np.float64:
                raise AssertionError(
                    f"[{label}] Scalar[{idx}] dtype={arr.dtype}, expected float64"
                )
            if not np.isfinite(arr):
                raise AssertionError(f"[{label}] Scalar[{idx}] is non-finite")


def relative_position_bucket_t5(relative_position, bidirectional, num_buckets=16, max_distance=16):
    """Official T5 exact + logarithmic relative position buckets (key_pos - query_pos)."""
    rp = np.asarray(relative_position, dtype=np.int64)
    if bidirectional:
        half = num_buckets // 2
        offset = (rp > 0).astype(np.int64) * half
        dist = np.abs(rp)
        n = half
    else:
        offset = np.zeros_like(rp, dtype=np.int64)
        dist = np.maximum(-rp, 0)
        n = num_buckets
    max_exact = n // 2
    dist_f = np.maximum(dist, max_exact).astype(np.float64)
    log_bins = max_exact + (
        np.log(dist_f / float(max_exact))
        / math.log(float(max_distance) / float(max_exact))
        * float(n - max_exact)
    ).astype(np.int64)
    log_bins = np.minimum(log_bins, n - 1)
    return offset + np.where(dist < max_exact, dist, log_bins)


def reachable_bucket_info(cfg):
    """Return exact reachable non-zero relative position buckets and first-hit distances."""
    B, D_max = cfg.buckets, cfg.max_distance
    # Causal Decoder: rel = j - i <= 0 -> dist = i - j >= 1
    dec_first = {}
    for dist in range(1, max(2 * D_max, B) + 4):
        b = int(relative_position_bucket_t5(np.array([[-dist]]), False, B, D_max)[0, 0])
        if b not in dec_first and b != 0:
            dec_first[b] = dist
    # Bidirectional Encoder: rel = j - i in {..., -1, +1, ...}; bucket 0 is dist=0, bucket B//2 is unreachable
    enc_first = {}
    for dist in range(1, max(2 * D_max, B) + 4):
        for sgn in (-1, +1):
            b = int(relative_position_bucket_t5(np.array([[sgn * dist]]), True, B, D_max)[0, 0])
            if b not in enc_first and b != 0:
                enc_first[b] = (dist, sgn)
    return {
        "dec_buckets": sorted(dec_first.keys()),
        "dec_first_dist": dec_first,
        "dec_max_dist": max(dec_first.values()),
        "enc_buckets": sorted(enc_first.keys()),
        "enc_first_dist": enc_first,
        "enc_max_dist": max(v[0] for v in enc_first.values()),
    }


def rms_norm(x, eps=1e-6):
    """Row-wise RMSNorm without mean subtraction, strictly float64."""
    r = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / r


def rms_jac(x, eps=1e-6):
    """Exact Jacobian dN(x)/dx for 1D vector x in R^d."""
    d = x.shape[0]
    r2 = float(np.dot(x, x)) / d + eps
    r = math.sqrt(r2)
    return (np.eye(d, dtype=np.float64) - np.outer(x, x) / (d * r2)) / r


def softmax_np(x, axis=-1):
    """Numerically stable float64 softmax."""
    xm = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - xm)
    return e / np.sum(e, axis=axis, keepdims=True)


@dataclass(frozen=True)
class T5Config:
    d: int = 16
    heads: int = 4
    dkv: int = 4
    dff: int = 32
    enc_layers: int = 3
    dec_layers: int = 3
    buckets: int = 16
    max_distance: int = 16
    eps: float = 1e-6

    def __post_init__(self):
        if self.d < 4 or self.dff <= self.d:
            raise ValueError("Require d >= 4 and overcomplete FFN (dff > d)")
        if self.enc_layers < 2 or self.dec_layers < 2:
            raise ValueError("Require enc_layers >= 2 and dec_layers >= 2 for multi-layer spectral splitting")
        if self.heads < 2 or self.dkv < 2 or self.heads * self.dkv != self.d:
            raise ValueError("Require heads >= 2, dkv >= 2, and heads * dkv == d")
        if self.buckets % 4 != 0 or self.max_distance <= self.buckets // 2:
            raise ValueError(
                "Require official T5 bucket parameters: 4 | buckets and max_distance > buckets/2"
            )


class T5ModelFP64:
    """Canonical Pre-RMSNorm + Official RelPosBias + ReLU Dual-Stack T5 in strict IEEE-754 FP64.

    Explicitly includes independent non-unit random pre-RMSNorm gains (g1, g2, g3),
    encoder final gain (enc_g), and decoder final gain (dec_g).
    """

    def __init__(self, cfg: T5Config, seed: int = 7, weight_scale: str = "t5like"):
        self.cfg = cfg
        self.seed = int(seed)
        self.weight_scale = weight_scale
        rng = np.random.default_rng(self.seed)
        d, H, r, m = cfg.d, cfg.heads, cfg.dkv, cfg.dff
        if weight_scale == "t5like":
            sqk, sv, so, swi, swo, gstd, bstd = (
                1.0 / math.sqrt(d),
                1.0 / math.sqrt(d),
                1.0 / math.sqrt(H * r),
                1.0 / math.sqrt(d),
                1.0 / math.sqrt(m),
                0.2,
                0.5,
            )
        elif weight_scale == "t5_archive":
            sqk, sv, so, swi, swo, gstd, bstd = (
                0.8 / math.sqrt(d),
                0.8 / math.sqrt(d),
                0.4 / math.sqrt(H * r),
                0.8 / math.sqrt(d),
                0.4 / math.sqrt(m),
                0.1,
                0.25,
            )
        else:
            raise ValueError(f"Unknown weight_scale: {weight_scale}")

        def make_attn():
            return {
                "q": (rng.standard_normal((H, d, r)) * sqk).astype(np.float64),
                "k": (rng.standard_normal((H, d, r)) * sqk).astype(np.float64),
                "v": (rng.standard_normal((H, d, r)) * sv).astype(np.float64),
                "o": (rng.standard_normal((H, r, d)) * so).astype(np.float64),
            }

        self.enc_blocks = []
        for _ in range(cfg.enc_layers):
            self.enc_blocks.append({
                "g1": (1.0 + gstd * rng.standard_normal(d)).astype(np.float64),
                "self": make_attn(),
                "g2": (1.0 + gstd * rng.standard_normal(d)).astype(np.float64),
                "wi": (rng.standard_normal((d, m)) * swi).astype(np.float64),
                "wo": (rng.standard_normal((m, d)) * swo).astype(np.float64),
            })
        self.enc_g = (1.0 + gstd * rng.standard_normal(d)).astype(np.float64)

        self.dec_blocks = []
        for _ in range(cfg.dec_layers):
            self.dec_blocks.append({
                "g1": (1.0 + gstd * rng.standard_normal(d)).astype(np.float64),
                "self": make_attn(),
                "g2": (1.0 + gstd * rng.standard_normal(d)).astype(np.float64),
                "cross": make_attn(),
                "g3": (1.0 + gstd * rng.standard_normal(d)).astype(np.float64),
                "wi": (rng.standard_normal((d, m)) * swi).astype(np.float64),
                "wo": (rng.standard_normal((m, d)) * swo).astype(np.float64),
            })
        self.dec_g = (1.0 + gstd * rng.standard_normal(d)).astype(np.float64)
        self.enc_bias = (rng.standard_normal((H, cfg.buckets)) * bstd).astype(np.float64)
        self.dec_bias = (rng.standard_normal((H, cfg.buckets)) * bstd).astype(np.float64)

    def _attention_full(self, xq, xkv, attn, bias=None, causal=False):
        q = np.einsum("bnd,hdk->bhnk", xq, attn["q"])
        k = np.einsum("bmd,hdk->bhmk", xkv, attn["k"])
        v = np.einsum("bmd,hdk->bhmk", xkv, attn["v"])
        scores = np.einsum("bhnk,bhmk->bhnm", q, k)
        if bias is not None:
            scores = scores + bias[None, :, :, :]
        if causal:
            n, m = xq.shape[1], xkv.shape[1]
            mask = np.arange(m)[None, :] > np.arange(n)[:, None]
            scores = np.where(mask[None, None, :, :], -np.inf, scores)
        smax = np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores - smax)
        w = w / np.sum(w, axis=-1, keepdims=True)
        h = np.einsum("bhnm,bhmk->bhnk", w, v)
        return np.einsum("bhnk,hkd->bnd", h, attn["o"])

    def forward_full(self, xe, yd):
        """General multi-token forward pass: xe (B, ne, d), yd (B, nd, d) -> (B, nd, d)."""
        xe = np.asarray(xe, dtype=np.float64)
        yd = np.asarray(yd, dtype=np.float64)
        squeeze = False
        if xe.ndim == 2 and yd.ndim == 2:
            xe = xe[None, :, :]
            yd = yd[None, :, :]
            squeeze = True
        ne, nd = xe.shape[1], yd.shape[1]
        ep = np.arange(ne, dtype=np.int64)
        dp = np.arange(nd, dtype=np.int64)
        eb = relative_position_bucket_t5(
            ep[None, :] - ep[:, None], True, self.cfg.buckets, self.cfg.max_distance
        )
        db = relative_position_bucket_t5(
            dp[None, :] - dp[:, None], False, self.cfg.buckets, self.cfg.max_distance
        )
        ebias = self.enc_bias[:, eb]
        dbias = self.dec_bias[:, db]

        x = xe
        for blk in self.enc_blocks:
            h1 = rms_norm(x, self.cfg.eps) * blk["g1"][None, None, :]
            x = x + self._attention_full(h1, h1, blk["self"], bias=ebias, causal=False)
            h2 = rms_norm(x, self.cfg.eps) * blk["g2"][None, None, :]
            x = x + np.maximum(0.0, h2 @ blk["wi"]) @ blk["wo"]
        mem = rms_norm(x, self.cfg.eps) * self.enc_g[None, None, :]

        y = yd
        for blk in self.dec_blocks:
            h1 = rms_norm(y, self.cfg.eps) * blk["g1"][None, None, :]
            y = y + self._attention_full(h1, h1, blk["self"], bias=dbias, causal=True)
            h2 = rms_norm(y, self.cfg.eps) * blk["g2"][None, None, :]
            y = y + self._attention_full(h2, mem, blk["cross"], bias=None, causal=False)
            h3 = rms_norm(y, self.cfg.eps) * blk["g3"][None, None, :]
            y = y + np.maximum(0.0, h3 @ blk["wi"]) @ blk["wo"]
        out = rms_norm(y, self.cfg.eps) * self.dec_g[None, None, :]
        return out[0] if squeeze else out

    def all_weight_arrays(self):
        arrs = [self.enc_g, self.dec_g, self.enc_bias, self.dec_bias]
        for blk in self.enc_blocks:
            arrs.extend([blk["g1"], blk["g2"], blk["wi"], blk["wo"]])
            arrs.extend(blk["self"].values())
        for blk in self.dec_blocks:
            arrs.extend([blk["g1"], blk["g2"], blk["g3"], blk["wi"], blk["wo"]])
            arrs.extend(blk["self"].values())
            arrs.extend(blk["cross"].values())
        return arrs


def make_blackbox_oracle_full(cfg: T5Config, seed: int, weight_scale: str = "t5like"):
    """Create a strict zero-leakage multi-token black-box oracle closure.

    Exposes ONLY query_full(xe, yd) and get_stats(). Never exposes target parameters.
    The hidden model is returned separately SOLELY for post-recovery evaluation.
    """
    model = T5ModelFP64(cfg, seed=seed, weight_scale=weight_scale)
    audit_fp64_runtime(model.all_weight_arrays(), label=f"target_init_seed{seed}")
    stats = {
        "queries": 0,
        "token_evals": 0,
        "max_xe_norm": 0.0,
        "max_yd_norm": 0.0,
        "max_ne_seen": 0,
        "max_nd_seen": 0,
    }

    def query_full(xe, yd):
        xe_a = np.asarray(xe)
        yd_a = np.asarray(yd)
        if xe_a.dtype != np.float64 or yd_a.dtype != np.float64:
            raise AssertionError(
                f"Oracle inputs must be float64, got {xe_a.dtype}, {yd_a.dtype}"
            )
        if not (np.all(np.isfinite(xe_a)) and np.all(np.isfinite(yd_a))):
            raise AssertionError("Oracle inputs contain non-finite values")
        squeeze = False
        if xe_a.ndim == 2 and yd_a.ndim == 2:
            xe_b = xe_a[None, :, :]
            yd_b = yd_a[None, :, :]
            squeeze = True
        elif xe_a.ndim == 3 and yd_a.ndim == 3:
            xe_b = xe_a
            yd_b = yd_a
        else:
            raise ValueError(
                f"Expected 2D (n,d) or 3D (B,n,d) arrays, got {xe_a.shape}, {yd_a.shape}"
            )
        if xe_b.shape[0] != yd_b.shape[0] or xe_b.shape[2] != cfg.d or yd_b.shape[2] != cfg.d:
            raise ValueError(f"Shape mismatch: xe={xe_b.shape}, yd={yd_b.shape}, d={cfg.d}")
        bsz, ne, _ = xe_b.shape
        nd = yd_b.shape[1]
        stats["queries"] += int(bsz)
        stats["token_evals"] += int(bsz * (ne + nd))
        stats["max_ne_seen"] = max(stats["max_ne_seen"], int(ne))
        stats["max_nd_seen"] = max(stats["max_nd_seen"], int(nd))
        if bsz > 0:
            stats["max_xe_norm"] = max(
                stats["max_xe_norm"], float(np.max(np.linalg.norm(xe_b, axis=-1)))
            )
            stats["max_yd_norm"] = max(
                stats["max_yd_norm"], float(np.max(np.linalg.norm(yd_b, axis=-1)))
            )
        out = model.forward_full(xe_b, yd_b)
        if out.dtype != np.float64:
            raise AssertionError(f"Oracle output dtype={out.dtype}, expected float64")
        if not np.all(np.isfinite(out)):
            raise AssertionError("Oracle output contains non-finite values")
        return out[0] if squeeze else out

    def get_stats():
        return dict(stats)

    oracle = {"cfg": cfg, "query_full": query_full, "get_stats": get_stats}
    return oracle, model


# ==============================================================================
# Canonical Multi-Token Forward, Analytical JVP, and Analytical VJP Engine
# ==============================================================================

def _rms_fwd_jvp(x, dx=None, eps=1e-6):
    r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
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
    """Canonical multi-token forward pass (all internal g=1, enc_g=1, dec_g free).

    If fixed_M is provided (shape (B, ne, d)), bypasses the Encoder and uses fixed_M directly.
    """
    nd = Yd.shape[1]
    dp = np.arange(nd, dtype=np.int64)
    db = relative_position_bucket_t5(
        dp[None, :] - dp[:, None], False, cfg.buckets, cfg.max_distance
    )
    dec_bmat = p["dec_bias"][:, db]
    enc_caches = []
    enc_bkt = None
    if fixed_M is None:
        ne = Xe.shape[1]
        ep = np.arange(ne, dtype=np.int64)
        enc_bkt = relative_position_bucket_t5(
            ep[None, :] - ep[:, None], True, cfg.buckets, cfg.max_distance
        )
        enc_bmat = p["enc_bias"][:, enc_bkt]
        x = Xe
        for blk in p["enc"]:
            h1, c_n1 = _rms_fwd_jvp(x, eps=cfg.eps)
            a_out, c_att = _attn_fwd(
                h1, h1, blk["q"], blk["k"], blk["v"], blk["o"], enc_bmat, causal=False
            )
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
        sa, c_sa = _attn_fwd(
            h1, h1, blk["sq"], blk["sk"], blk["sv"], blk["so"], dec_bmat, causal=True
        )
        y1 = y + sa
        h2, c_n2 = _rms_fwd_jvp(y1, eps=cfg.eps)
        ca, c_ca = _attn_fwd(
            h2, M, blk["cq"], blk["ck"], blk["cv"], blk["co"], None, causal=False
        )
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
    """Exact analytical Jacobian-vector product J(p) @ dp for canonical multi-token T5."""
    enc_bkt, db, enc_caches, c_n_enc, dec_caches, c_nf, yf, is_fixed_M = cache
    if not is_fixed_M:
        d_enc_bmat = dp_dict["enc_bias"][:, enc_bkt]
        dx = np.zeros_like(Xe)
        for blk, dblk, (c_n1, c_att, c_n2, h2, z, mask) in zip(
            p["enc"], dp_dict["enc"], enc_caches
        ):
            _, dh1, _ = _rms_fwd_jvp(c_n1[0], dx, eps=cfg.eps)
            da = _attn_jvp(
                dh1, dh1, dblk["q"], dblk["k"], dblk["v"], dblk["o"], d_enc_bmat, c_att
            )
            dx1 = dx + da
            _, dh2, _ = _rms_fwd_jvp(c_n2[0], dx1, eps=cfg.eps)
            dz = dh2 @ blk["wi"] + h2 @ dblk["wi"]
            dx = dx1 + (dz * mask) @ blk["wo"] + (z * mask) @ dblk["wo"]
        _, dM, _ = _rms_fwd_jvp(c_n_enc[0], dx, eps=cfg.eps)
    else:
        dM = np.zeros_like(dec_caches[0][3][1])

    d_dec_bmat = dp_dict["dec_bias"][:, db]
    dy = np.zeros_like(Yd)
    for blk, dblk, (c_n1, c_sa, c_n2, c_ca, c_n3, h3, z, mask) in zip(
        p["dec"], dp_dict["dec"], dec_caches
    ):
        _, dh1, _ = _rms_fwd_jvp(c_n1[0], dy, eps=cfg.eps)
        dsa = _attn_jvp(
            dh1, dh1, dblk["sq"], dblk["sk"], dblk["sv"], dblk["so"], d_dec_bmat, c_sa
        )
        dy1 = dy + dsa
        _, dh2, _ = _rms_fwd_jvp(c_n2[0], dy1, eps=cfg.eps)
        dca = _attn_jvp(
            dh2, dM, dblk["cq"], dblk["ck"], dblk["cv"], dblk["co"], None, c_ca
        )
        dy2 = dy1 + dca
        _, dh3, _ = _rms_fwd_jvp(c_n3[0], dy2, eps=cfg.eps)
        dz = dh3 @ blk["wi"] + h3 @ dblk["wi"]
        dy = dy2 + (dz * mask) @ blk["wo"] + (z * mask) @ dblk["wo"]
    _, dyf, _ = _rms_fwd_jvp(c_nf[0], dy, eps=cfg.eps)
    return dyf * p["dec_g"][None, None, :] + yf * dp_dict["dec_g"][None, None, :]


def canon_vjp(p, cfg: T5Config, gout, cache):
    """Exact analytical adjoint J(p)^T @ gout for canonical multi-token T5."""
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


def factor_rank_r(M, r):
    """Factor a (d, d) matrix M into best rank-r factors A (d, r), B (r, d) with A @ B ~ M."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    sr = np.sqrt(np.maximum(s[:r], 0.0))
    A = (U[:, :r] * sr[None, :]).astype(np.float64)
    B = (sr[:, None] * Vt[:r, :]).astype(np.float64)
    return A, B


# ==============================================================================
# Post-Hoc L3 Canonical Gauge Invariant & Unseen Multi-Length Evaluator
# ==============================================================================

def _align_ffn_layer(W_true_dm, V_true_md, W_rec_dm, V_rec_md):
    """Canonical ReLU FFN neuron alignment (exact positive-scale gauge; sign NOT absorbed)."""
    # Convert to neuron rows: W_t (m, d), V_t (m, d)
    Wt = W_true_dm.T.copy()
    Vt = V_true_md.copy()
    Wr = W_rec_dm.T.copy()
    Vr = V_rec_md.copy()
    # Normalize each neuron so ||w_j||_2 = 1, absorb positive scale into v_j
    nt = np.linalg.norm(Wt, axis=1, keepdims=True)
    Wt_u = Wt / nt
    Vt_s = Vt * nt
    nr = np.linalg.norm(Wr, axis=1, keepdims=True)
    Wr_u = Wr / nr
    Vr_s = Vr * nr

    # Unsigned directional matching first, then strict sign audit
    dots = np.abs(Wt_u @ Wr_u.T)
    ri, ci = linear_sum_assignment(-dots)
    signed_dots = np.sum(Wt_u[ri] * Wr_u[ci], axis=1)
    n_correct_sign = int(np.sum(signed_dots > 0.0))
    n_total = int(Wt.shape[0])
    w_l2_err = float(np.max(np.linalg.norm(Wt_u[ri] - Wr_u[ci], axis=1)))
    v_rel_err = float(
        np.max(
            np.linalg.norm(Vt_s[ri] - Vr_s[ci], axis=1)
            / np.maximum(np.linalg.norm(Vt_s[ri], axis=1), 1e-12)
        )
    )
    return {
        "n_total": n_total,
        "n_correct_sign": n_correct_sign,
        "sign_acc": n_correct_sign / float(n_total),
        "max_W_l2_err": w_l2_err,
        "max_V_rel_err": v_rel_err,
    }


def _extract_true_canonical_invariants(model: T5ModelFP64):
    """Compute exact ground-truth canonical gauge invariants (post-hoc audit only)."""
    cfg = model.cfg
    d, H, Le, Ld = cfg.d, cfg.heads, cfg.enc_layers, cfg.dec_layers
    enc_VO = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_QK = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_Wi, enc_Wo = [], []
    for l, blk in enumerate(model.enc_blocks):
        g1, g2 = blk["g1"], blk["g2"]
        for h in range(H):
            enc_VO[l, h] = (g1[:, None] * blk["self"]["v"][h]) @ blk["self"]["o"][h]
            enc_QK[l, h] = (g1[:, None] * blk["self"]["q"][h]) @ (
                blk["self"]["k"][h].T * g1[None, :]
            )
        enc_Wi.append((g2[:, None] * blk["wi"]).astype(np.float64))
        enc_Wo.append(blk["wo"].astype(np.float64))

    dec_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_Wi, dec_Wo = [], []
    g_enc = model.enc_g
    for l, blk in enumerate(model.dec_blocks):
        g1, g2, g3 = blk["g1"], blk["g2"], blk["g3"]
        for h in range(H):
            dec_VO[l, h] = (g1[:, None] * blk["self"]["v"][h]) @ blk["self"]["o"][h]
            dec_QK[l, h] = (g1[:, None] * blk["self"]["q"][h]) @ (
                blk["self"]["k"][h].T * g1[None, :]
            )
            cross_VO[l, h] = (g_enc[:, None] * blk["cross"]["v"][h]) @ blk["cross"]["o"][h]
            cross_QK[l, h] = (g2[:, None] * blk["cross"]["q"][h]) @ (
                blk["cross"]["k"][h].T * g_enc[None, :]
            )
        dec_Wi.append((g3[:, None] * blk["wi"]).astype(np.float64))
        dec_Wo.append(blk["wo"].astype(np.float64))

    enc_bias = (model.enc_bias - model.enc_bias[:, 0:1]).astype(np.float64)
    enc_bias[:, cfg.buckets // 2] = 0.0
    dec_bias = (model.dec_bias - model.dec_bias[:, 0:1]).astype(np.float64)
    return {
        "dec_g": model.dec_g.copy(),
        "enc_VO": enc_VO, "enc_QK": enc_QK, "enc_Wi": enc_Wi, "enc_Wo": enc_Wo,
        "dec_VO": dec_VO, "dec_QK": dec_QK, "cross_VO": cross_VO, "cross_QK": cross_QK,
        "dec_Wi": dec_Wi, "dec_Wo": dec_Wo,
        "enc_bias": enc_bias, "dec_bias": dec_bias,
    }


def _extract_rec_canonical_invariants(rec_canon, cfg: T5Config):
    d, H, Le, Ld = cfg.d, cfg.heads, cfg.enc_layers, cfg.dec_layers
    enc_VO = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_QK = np.zeros((Le, H, d, d), dtype=np.float64)
    enc_Wi, enc_Wo = [], []
    for l, blk in enumerate(rec_canon["enc"]):
        for h in range(H):
            enc_VO[l, h] = blk["v"][h] @ blk["o"][h]
            enc_QK[l, h] = blk["q"][h] @ blk["k"][h].T
        enc_Wi.append(blk["wi"])
        enc_Wo.append(blk["wo"])

    dec_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_VO = np.zeros((Ld, H, d, d), dtype=np.float64)
    cross_QK = np.zeros((Ld, H, d, d), dtype=np.float64)
    dec_Wi, dec_Wo = [], []
    for l, blk in enumerate(rec_canon["dec"]):
        for h in range(H):
            dec_VO[l, h] = blk["sv"][h] @ blk["so"][h]
            dec_QK[l, h] = blk["sq"][h] @ blk["sk"][h].T
            cross_VO[l, h] = blk["cv"][h] @ blk["co"][h]
            cross_QK[l, h] = blk["cq"][h] @ blk["ck"][h].T
        dec_Wi.append(blk["wi"])
        dec_Wo.append(blk["wo"])

    enc_bias = (rec_canon["enc_bias"] - rec_canon["enc_bias"][:, 0:1]).astype(np.float64)
    enc_bias[:, cfg.buckets // 2] = 0.0
    dec_bias = (rec_canon["dec_bias"] - rec_canon["dec_bias"][:, 0:1]).astype(np.float64)
    return {
        "dec_g": rec_canon["dec_g"],
        "enc_VO": enc_VO, "enc_QK": enc_QK, "enc_Wi": enc_Wi, "enc_Wo": enc_Wo,
        "dec_VO": dec_VO, "dec_QK": dec_QK, "cross_VO": cross_VO, "cross_QK": cross_QK,
        "dec_Wi": dec_Wi, "dec_Wo": dec_Wo,
        "enc_bias": enc_bias, "dec_bias": dec_bias,
    }


def evaluate_recovered_l3(model: T5ModelFP64, rec_canon, eval_seed: int = 99999):
    """Strict post-hoc L3 evaluator: all canonical gauge invariants + unseen multi-length tests."""
    cfg = model.cfg
    audit_fp64_runtime(collect_recovered_l3_arrays(rec_canon), label="eval_l3_recovered")
    tr = _extract_true_canonical_invariants(model)
    rc = _extract_rec_canonical_invariants(rec_canon, cfg)
    binfo = reachable_bucket_info(cfg)
    H, Le, Ld = cfg.heads, cfg.enc_layers, cfg.dec_layers

    # 1. Final Decoder RMSNorm gain (unique)
    g_dec_rel = float(np.linalg.norm(rc["dec_g"] - tr["dec_g"]) / np.linalg.norm(tr["dec_g"]))

    # 2. FFN layers (exact positive scale gauge + 100% sign audit)
    dec_ffn = [
        _align_ffn_layer(tr["dec_Wi"][l], tr["dec_Wo"][l], rc["dec_Wi"][l], rc["dec_Wo"][l])
        for l in range(Ld)
    ]
    enc_ffn = [
        _align_ffn_layer(tr["enc_Wi"][l], tr["enc_Wo"][l], rc["enc_Wi"][l], rc["enc_Wo"][l])
        for l in range(Le)
    ]

    # 3. Decoder Self-Attention: SINGLE global head permutation across ALL Ld layers + dec_bias!
    dec_bkts = binfo["dec_buckets"]
    cost_d = np.zeros((H, H), dtype=np.float64)
    for hr in range(H):
        for ht in range(H):
            c = sum(
                np.linalg.norm(rc["dec_VO"][l, hr] - tr["dec_VO"][l, ht])
                / np.linalg.norm(tr["dec_VO"][l, ht])
                + np.linalg.norm(rc["dec_QK"][l, hr] - tr["dec_QK"][l, ht])
                / np.linalg.norm(tr["dec_QK"][l, ht])
                for l in range(Ld)
            )
            c += np.linalg.norm(rc["dec_bias"][hr, dec_bkts] - tr["dec_bias"][ht, dec_bkts])
            cost_d[hr, ht] = c
    _, perm_dec = linear_sum_assignment(cost_d)
    dec_vo_max_rel = float(
        max(
            np.linalg.norm(rc["dec_VO"][l, h] - tr["dec_VO"][l, perm_dec[h]])
            / np.linalg.norm(tr["dec_VO"][l, perm_dec[h]])
            for l in range(Ld)
            for h in range(H)
        )
    )
    dec_qk_max_rel = float(
        max(
            np.linalg.norm(rc["dec_QK"][l, h] - tr["dec_QK"][l, perm_dec[h]])
            / np.linalg.norm(tr["dec_QK"][l, perm_dec[h]])
            for l in range(Ld)
            for h in range(H)
        )
    )
    dec_bias_diff = rc["dec_bias"][:, dec_bkts] - tr["dec_bias"][perm_dec][:, dec_bkts]
    dec_bias_max_abs = float(np.max(np.abs(dec_bias_diff)))
    dec_bias_rel = float(
        np.linalg.norm(dec_bias_diff) / max(np.linalg.norm(tr["dec_bias"][perm_dec][:, dec_bkts]), 1e-12)
    )

    # 4. Cross-Attention: per-layer head permutation (no shared bias across layers)
    cross_vo_errs, cross_qk_errs = [], []
    for l in range(Ld):
        cost_c = np.zeros((H, H), dtype=np.float64)
        for hr in range(H):
            for ht in range(H):
                cost_c[hr, ht] = (
                    np.linalg.norm(rc["cross_VO"][l, hr] - tr["cross_VO"][l, ht])
                    / np.linalg.norm(tr["cross_VO"][l, ht])
                    + np.linalg.norm(rc["cross_QK"][l, hr] - tr["cross_QK"][l, ht])
                    / np.linalg.norm(tr["cross_QK"][l, ht])
                )
        _, perm_c = linear_sum_assignment(cost_c)
        for h in range(H):
            cross_vo_errs.append(
                float(
                    np.linalg.norm(rc["cross_VO"][l, h] - tr["cross_VO"][l, perm_c[h]])
                    / np.linalg.norm(tr["cross_VO"][l, perm_c[h]])
                )
            )
            cross_qk_errs.append(
                float(
                    np.linalg.norm(rc["cross_QK"][l, h] - tr["cross_QK"][l, perm_c[h]])
                    / np.linalg.norm(tr["cross_QK"][l, perm_c[h]])
                )
            )
    cross_vo_max_rel = max(cross_vo_errs)
    cross_qk_max_rel = max(cross_qk_errs)

    # 5. Encoder Self-Attention: SINGLE global head permutation across ALL Le layers + enc_bias!
    enc_bkts = binfo["enc_buckets"]
    cost_e = np.zeros((H, H), dtype=np.float64)
    for hr in range(H):
        for ht in range(H):
            c = sum(
                np.linalg.norm(rc["enc_VO"][l, hr] - tr["enc_VO"][l, ht])
                / np.linalg.norm(tr["enc_VO"][l, ht])
                + np.linalg.norm(rc["enc_QK"][l, hr] - tr["enc_QK"][l, ht])
                / np.linalg.norm(tr["enc_QK"][l, ht])
                for l in range(Le)
            )
            c += np.linalg.norm(rc["enc_bias"][hr, enc_bkts] - tr["enc_bias"][ht, enc_bkts])
            cost_e[hr, ht] = c
    _, perm_enc = linear_sum_assignment(cost_e)
    enc_vo_max_rel = float(
        max(
            np.linalg.norm(rc["enc_VO"][l, h] - tr["enc_VO"][l, perm_enc[h]])
            / np.linalg.norm(tr["enc_VO"][l, perm_enc[h]])
            for l in range(Le)
            for h in range(H)
        )
    )
    enc_qk_max_rel = float(
        max(
            np.linalg.norm(rc["enc_QK"][l, h] - tr["enc_QK"][l, perm_enc[h]])
            / np.linalg.norm(tr["enc_QK"][l, perm_enc[h]])
            for l in range(Le)
            for h in range(H)
        )
    )
    enc_bias_diff = rc["enc_bias"][:, enc_bkts] - tr["enc_bias"][perm_enc][:, enc_bkts]
    enc_bias_max_abs = float(np.max(np.abs(enc_bias_diff)))
    enc_bias_rel = float(
        np.linalg.norm(enc_bias_diff) / max(np.linalg.norm(tr["enc_bias"][perm_enc][:, enc_bkts]), 1e-12)
    )

    worst_param_rel = float(
        max(
            [
                g_dec_rel,
                dec_vo_max_rel, dec_qk_max_rel, dec_bias_rel, dec_bias_max_abs,
                cross_vo_max_rel, cross_qk_max_rel,
                enc_vo_max_rel, enc_qk_max_rel, enc_bias_rel, enc_bias_max_abs,
            ]
            + [x["max_W_l2_err"] for x in dec_ffn + enc_ffn]
            + [x["max_V_rel_err"] for x in dec_ffn + enc_ffn]
        )
    )

    # 6. Independent Unseen Multi-Length Multi-Scale End-to-End Verification
    # Includes (24, 26) strictly exceeding max_distance=16 & all recovery lengths!
    rng = np.random.default_rng(eval_seed)
    length_pairs = [(1, 1), (3, 4), (7, 5), (12, 10), (max(24, cfg.max_distance + 8), max(26, cfg.max_distance + 10))]
    scales = (0.1, 0.5, 1.5, 5.0, 20.0)
    n_per_cell = 16
    per_length = {}
    unseen_max_abs = 0.0
    unseen_max_rel = 0.0
    total_seqs = 0
    total_tokens = 0
    for ne, nd in length_pairs:
        cell_max_abs = 0.0
        cell_max_rel = 0.0
        for sc in scales:
            Xe = (rng.standard_normal((n_per_cell, ne, cfg.d)) * sc).astype(np.float64)
            Yd = (rng.standard_normal((n_per_cell, nd, cfg.d)) * sc).astype(np.float64)
            y_true = model.forward_full(Xe, Yd)
            y_pred, _ = canon_fwd(rec_canon, cfg, Xe, Yd)
            diff = y_pred - y_true
            m_abs = float(np.max(np.abs(diff)))
            m_rel = float(
                np.linalg.norm(diff) / max(np.linalg.norm(y_true), 1e-12)
            )
            cell_max_abs = max(cell_max_abs, m_abs)
            cell_max_rel = max(cell_max_rel, m_rel)
            total_seqs += n_per_cell
            total_tokens += n_per_cell * nd
        per_length[f"({ne},{nd})"] = {
            "max_abs": cell_max_abs,
            "max_rel": cell_max_rel,
        }
        unseen_max_abs = max(unseen_max_abs, cell_max_abs)
        unseen_max_rel = max(unseen_max_rel, cell_max_rel)

    all_signs_correct = (
        all(x["n_correct_sign"] == x["n_total"] for x in dec_ffn)
        and all(x["n_correct_sign"] == x["n_total"] for x in enc_ffn)
    )
    l3_pass = bool(
        all_signs_correct
        and unseen_max_abs <= 1e-7
        and worst_param_rel <= 1e-6
    )

    return {
        "cfg": asdict(cfg),
        "g_dec_rel_err": g_dec_rel,
        "dec_ffn": dec_ffn,
        "enc_ffn": enc_ffn,
        "all_signs_correct": all_signs_correct,
        "dec_self": {
            "VO_max_rel": dec_vo_max_rel,
            "QK_max_rel": dec_qk_max_rel,
            "bias_max_abs": dec_bias_max_abs,
            "bias_rel": dec_bias_rel,
            "n_buckets_checked": len(dec_bkts) * H,
        },
        "cross": {
            "VO_max_rel": cross_vo_max_rel,
            "QK_max_rel": cross_qk_max_rel,
        },
        "enc_self": {
            "VO_max_rel": enc_vo_max_rel,
            "QK_max_rel": enc_qk_max_rel,
            "bias_max_abs": enc_bias_max_abs,
            "bias_rel": enc_bias_rel,
            "n_buckets_checked": len(enc_bkts) * H,
        },
        "worst_canon_param_err": worst_param_rel,
        "unseen_multilength": {
            "total_seqs": total_seqs,
            "total_dec_tokens": total_tokens,
            "max_abs": unseen_max_abs,
            "max_rel": unseen_max_rel,
            "per_length": per_length,
        },
        "l3_pass": l3_pass,
    }
