"""Stage 2.5: joint, layer-free refinement of all heads and neurons on G0.

G0 is a sum over heads and neurons that all see the same normalized tokens, so it
does not depend on the layer order.  We can therefore refit every component together
BEFORE Stage 3.  Two kinds of sequences are used:
  - short random sequences, which fix OV, the FFN and the fast RoPE blocks;
  - long random sequences, which separate the slow RoPE blocks (short lags cannot).

The solver is damped Gauss-Newton.  Each step is solved by conjugate gradients with a
block preconditioner (one block per head, one block per neuron).
Only public oracle calls (eval_G0) are used, and all of them are counted.
"""
from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple
import numpy as np

from ..baseline.attention import RecoveredAttentionHeads
from ..baseline.ffn import RecoveredFFNUnits
from .ffn_r1sp import act_d1, act_val


def _sphere_tokens(rng, B: int, n: int, d: int) -> np.ndarray:
    X = rng.normal(size=(B, n, d))
    return X / np.linalg.norm(X, axis=-1, keepdims=True) * np.sqrt(d)


class _Batch:
    """One block of equal-length sequences with its measured G0."""

    def __init__(self, X: np.ndarray, G0: np.ndarray, theta: np.ndarray):
        self.X, self.G0 = X, G0
        n = X.shape[1]
        ang = np.arange(1, n + 1, dtype=np.float64)[:, None] * theta[None, :]
        self.rc, self.rs = np.cos(ang), np.sin(ang)
        self.mask = np.triu(np.full((n, n), -np.inf), k=1)


def _rot(b: _Batch, A: np.ndarray, sign: float = 1.0) -> np.ndarray:
    out = np.empty_like(A)
    out[..., 0::2] = b.rc * A[..., 0::2] - sign * b.rs * A[..., 1::2]
    out[..., 1::2] = sign * b.rs * A[..., 0::2] + b.rc * A[..., 1::2]
    return out


class JointG0:
    def __init__(self, attn, ffn, activation: str):
        self.H, self.dh, self.d = attn.WQ.shape
        self.m = ffn.Wgate.shape[0]
        self.act = activation
        self.isq = 1.0 / np.sqrt(self.dh)
        self.sa = self.H * self.dh * self.d
        self.sf = self.m * self.d
        self.P = 4 * self.sa + 3 * self.sf

    def pack(self, q, k, v, o, g, u, w) -> np.ndarray:
        # WO is stored as [H, dh, d] (transposed), Wdown as [m, d] (transposed)
        return np.concatenate([x.ravel() for x in (q, k, v, o, g, u, w)])

    def unpack(self, t):
        sa, sf, sh = self.sa, self.sf, (self.H, self.dh, self.d)
        a = [t[i * sa:(i + 1) * sa].reshape(sh) for i in range(4)]
        o = 4 * sa
        f = [t[o + i * sf:o + (i + 1) * sf].reshape(self.m, self.d) for i in range(3)]
        return (*a, *f)

    def _split(self, M2, B, n):
        return M2.reshape(B, n, self.H, self.dh).transpose(0, 2, 1, 3)

    def forward(self, p, b: _Batch):
        q, k, v, o, g, u, w = p
        B, n, d = b.X.shape
        X2 = b.X.reshape(B * n, d)
        hd = self.H * self.dh
        Qr = _rot(b, self._split(X2 @ q.reshape(hd, d).T, B, n))
        Kr = _rot(b, self._split(X2 @ k.reshape(hd, d).T, B, n))
        V = self._split(X2 @ v.reshape(hd, d).T, B, n)
        S = np.matmul(Qr, Kr.transpose(0, 1, 3, 2)) * self.isq + b.mask
        S -= S.max(axis=-1, keepdims=True)
        Pw = np.exp(S)
        Pw /= Pw.sum(axis=-1, keepdims=True)
        ctx = np.matmul(Pw, V)
        ctx2 = ctx.transpose(0, 2, 1, 3).reshape(B * n, hd)
        ag, au = X2 @ g.T, X2 @ u.T
        ph, dph = act_val(ag, self.act), act_d1(ag, self.act)
        hid = ph * au
        Y = ctx2 @ o.reshape(hd, d) + hid @ w
        return Y - b.G0.reshape(B * n, d), (X2, Qr, Kr, V, Pw, ctx, ctx2, au, ph, dph, hid)

    def residual(self, p, b: _Batch) -> np.ndarray:
        return self.forward(p, b)[0]

    def jvp(self, p, dp, b: _Batch, c):
        q, k, v, o, g, u, w = p
        dq, dk, dv, do, dg, du, dw = dp
        X2, Qr, Kr, V, Pw, ctx, ctx2, au, ph, dph, hid = c
        B, n, d = b.X.shape
        hd = self.H * self.dh
        dQ = _rot(b, self._split(X2 @ dq.reshape(hd, d).T, B, n))
        dK = _rot(b, self._split(X2 @ dk.reshape(hd, d).T, B, n))
        dV = self._split(X2 @ dv.reshape(hd, d).T, B, n)
        dS = (np.matmul(dQ, Kr.transpose(0, 1, 3, 2)) + np.matmul(Qr, dK.transpose(0, 1, 3, 2))) * self.isq
        dP = Pw * (dS - np.sum(Pw * dS, axis=-1, keepdims=True))
        dctx = (np.matmul(dP, V) + np.matmul(Pw, dV)).transpose(0, 2, 1, 3).reshape(B * n, hd)
        dhid = dph * (X2 @ dg.T) * au + ph * (X2 @ du.T)
        return dctx @ o.reshape(hd, d) + ctx2 @ do.reshape(hd, d) + dhid @ w + hid @ dw

    def vjp(self, p, R, b: _Batch, c):
        q, k, v, o, g, u, w = p
        X2, Qr, Kr, V, Pw, ctx, ctx2, au, ph, dph, hid = c
        B, n, d = b.X.shape
        hd = self.H * self.dh
        go = ctx2.T @ R
        gctx = self._split(R @ o.reshape(hd, d).T, B, n)
        gP = np.matmul(gctx, V.transpose(0, 1, 3, 2))
        gV = np.matmul(Pw.transpose(0, 1, 3, 2), gctx)
        gS = Pw * (gP - np.sum(Pw * gP, axis=-1, keepdims=True)) * self.isq
        gQ = _rot(b, np.matmul(gS, Kr), -1.0)
        gK = _rot(b, np.matmul(gS.transpose(0, 1, 3, 2), Qr), -1.0)
        f = lambda A: A.transpose(0, 2, 1, 3).reshape(B * n, hd).T @ X2
        gh = R @ w.T
        return np.concatenate([f(gQ).ravel(), f(gK).ravel(), f(gV).ravel(), go.ravel(),
                               ((gh * dph * au).T @ X2).ravel(), ((gh * ph).T @ X2).ravel(),
                               (hid.T @ R).ravel()])

    # ---- block preconditioner -------------------------------------------------
    def head_blocks(self, p, batches, caches, rng, tok_per_batch: int):
        """Cholesky factors of each head's Gram matrix from sampled tokens."""
        q, k, v, o, *_ = p
        H, dh, d = self.H, self.dh, self.d
        nb = 4 * dh * d
        G = np.zeros((H, nb, nb))
        tot = 0
        for b, c in zip(batches, caches):
            X2, Qr, Kr, V, Pw, ctx, ctx2, *_ = c
            B, n, _ = b.X.shape
            # later tokens carry the long lags; sample uniformly over all tokens
            pick = rng.choice(B * n, size=min(tok_per_batch, B * n), replace=False)
            for idx in pick:
                s, t = divmod(int(idx), n)
                x = b.X[s, :t + 1]                                  # [T, d]
                pw = Pw[s, :, t, :t + 1]                            # [H, T]
                OV = np.matmul(V[s, :, :t + 1], o)                  # [H, T, d]
                cx = np.matmul(pw[:, None, :], OV)[:, 0]            # [H, d]
                Dv = OV - cx[:, None, :]
                pD = pw[:, :, None] * Dv                            # [H, T, d]
                Cq = np.matmul(Kr[s, :, :t + 1].transpose(0, 2, 1), pD) * self.isq   # [H, dh, d]
                rcq, rsq = b.rc[t], b.rs[t]
                Cq2 = np.empty_like(Cq)
                Cq2[:, 0::2] = rcq[None, :, None] * Cq[:, 0::2] + rsq[None, :, None] * Cq[:, 1::2]
                Cq2[:, 1::2] = -rsq[None, :, None] * Cq[:, 0::2] + rcq[None, :, None] * Cq[:, 1::2]
                JQ = Cq2[:, :, None, :] * x[t][None, None, :, None]                   # [H, dh, d, d]
                qt = Qr[s, :, t]                                    # [H, dh]
                qb = np.empty((H, t + 1, dh))
                qb[:, :, 0::2] = b.rc[:t + 1] * qt[:, None, 0::2] + b.rs[:t + 1] * qt[:, None, 1::2]
                qb[:, :, 1::2] = -b.rs[:t + 1] * qt[:, None, 0::2] + b.rc[:t + 1] * qt[:, None, 1::2]
                A = (qb[:, :, :, None] * x[None, :, None, :]).reshape(H, t + 1, dh * d)
                JK = np.matmul(A.transpose(0, 2, 1), pD).reshape(H, dh, d, d) * self.isq
                xb = pw @ x                                         # [H, d]
                JV = xb[:, None, :, None] * o[:, :, None, :]        # [H, dh, d, d]
                JO = np.zeros((H, dh, d, d))
                ii = np.arange(d)
                JO[:, :, ii, ii] = ctx[s, :, t][:, :, None]
                J = np.concatenate([a.reshape(H, dh * d, d) for a in (JQ, JK, JV, JO)], axis=1)
                G += np.matmul(J, J.transpose(0, 2, 1))
            tot += len(pick)
        n_all = sum(b.X.shape[0] * b.X.shape[1] for b in batches)
        return G * (n_all / tot)

    def ffn_blocks(self, p, batches, caches, cap: int = 6000):
        g, u, w = p[4:]
        m, d = self.m, self.d
        G = np.zeros((m, 3 * d, 3 * d))
        ww = np.sum(w * w, axis=1)
        for b, c in zip(batches, caches):
            X2, au, ph, dph, hid = c[0], c[7], c[8], c[9], c[10]
            st = max(1, X2.shape[0] // cap)
            X, a, f, df, h = X2[::st], au[::st], ph[::st], dph[::st], hid[::st]
            for j in range(m):
                t = np.concatenate([X * (df[:, j] * a[:, j])[:, None], X * f[:, j][:, None]], axis=1)
                G[j, :2 * d, :2 * d] += st * ww[j] * (t.T @ t)
                cr = st * (t.T @ h[:, j])
                G[j, :2 * d, 2 * d:] += np.outer(cr, w[j])
                G[j, 2 * d:, 2 * d:] += st * float(h[:, j] @ h[:, j]) * np.eye(d)
        G[:, 2 * d:, :2 * d] = G[:, :2 * d, 2 * d:].transpose(0, 2, 1)
        return G


    def head_factors(self, p, batches, caches, rng, tok: int = 160):
        """Cheap head preconditioner for wide heads: each of the Q, K, V, O blocks of a head is
        approximated by a product of two small matrices (A of size d_head, B of size d)."""
        o = p[3]
        H, dh, d = self.H, self.dh, self.d
        A = [np.zeros((H, dh, dh)) for _ in range(4)]
        Bm = [np.zeros((H, d, d)) for _ in range(4)]
        cnt = 0
        for b, c in zip(batches, caches):
            Qr, Kr, V, Pw, ctx = c[1:6]
            Bn, nt, _ = b.X.shape
            for idx in rng.choice(Bn * nt, size=min(tok, Bn * nt), replace=False):
                s, t = divmod(int(idx), nt)
                x, pw = b.X[s, :t + 1], Pw[s, :, t, :t + 1]
                OV = np.matmul(V[s, :, :t + 1], o)
                cx = np.matmul(pw[:, None], OV)[:, 0]
                pD = pw[:, :, None] * (OV - cx[:, None])
                C = np.matmul(Kr[s, :, :t + 1].transpose(0, 2, 1), pD) * self.isq
                c1, s1 = b.rc[t][None, :, None], b.rs[t][None, :, None]
                C2 = np.empty_like(C)
                C2[:, 0::2] = c1 * C[:, 0::2] + s1 * C[:, 1::2]
                C2[:, 1::2] = -s1 * C[:, 0::2] + c1 * C[:, 1::2]
                A[0] += np.matmul(C2, C2.transpose(0, 2, 1))
                Bm[0] += np.outer(x[t], x[t])[None]
                qt, qb = Qr[s, :, t], np.empty((H, t + 1, dh))
                qb[:, :, 0::2] = b.rc[:t + 1] * qt[:, None, 0::2] + b.rs[:t + 1] * qt[:, None, 1::2]
                qb[:, :, 1::2] = -b.rs[:t + 1] * qt[:, None, 0::2] + b.rc[:t + 1] * qt[:, None, 1::2]
                wt = (pD ** 2).sum(2) * self.isq ** 2
                A[1] += np.einsum("hta,hts,ht->has", qb, qb, wt)
                Bm[1] += np.einsum("ta,tb,ht->hab", x, x, wt) / np.maximum(wt.sum(1), 1e-300)[:, None, None]
                xb = pw @ x
                Bm[2] += xb[:, :, None] * xb[:, None]
                ct = ctx[s, :, t]
                A[3] += ct[:, :, None] * ct[:, None]
                cnt += 1
        for k in (0, 1, 3):
            A[k] /= cnt
        for k in (0, 1, 2):
            Bm[k] /= cnt
        A[2] = np.matmul(o, o.transpose(0, 2, 1))
        Bm[3][:] = np.eye(d)
        n_all = sum(b.X.shape[0] * b.X.shape[1] for b in batches)
        out = []
        for k in range(4):
            la, Ua = np.linalg.eigh(A[k])
            lb, Ub = np.linalg.eigh(Bm[k])
            out.append((Ua, Ub, n_all * np.maximum(la, 0)[:, :, None] * np.maximum(lb, 0)[:, None, :]))
        return out


def _apply_factors(F, a, rel: float, lam: float):
    """a: [4, H, dh, d]"""
    z = np.empty_like(a)
    for k, (Ua, Ub, ev) in enumerate(F):
        mu = rel * ev.mean(axis=(1, 2), keepdims=True) + lam
        t = np.matmul(np.matmul(Ua.transpose(0, 2, 1), a[k]), Ub) / (ev + np.maximum(mu, 1e-300))
        z[k] = np.matmul(np.matmul(Ua, t), Ub.transpose(0, 2, 1))
    return z


def _inv_blocks(G, rel: float, lam: float):
    n = G.shape[-1]
    tr = np.trace(G, axis1=1, axis2=2) / n
    A = G + (rel * tr + lam)[:, None, None] * np.eye(n)
    return np.linalg.inv(A)


def estimate_gb(H: int, dh: int, d: int, m: int, specs) -> float:
    """Rough memory for the stored activations, attention weights and preconditioner blocks."""
    toks = sum(B * n for B, n in specs)
    floats = toks * (5 * H * dh + 4 * m) + H * sum(B * n * n for B, n in specs)
    nh = 4 * dh * d
    floats += 2 * m * (3 * d) ** 2 + (2 * H * nh * nh if nh <= 800 else 0)
    return 8.0 * floats / 1e9


def refine_joint_g0(oracle, attn: RecoveredAttentionHeads, ffn: RecoveredFFNUnits, activation: str = "silu",
                    seed: int = 888, max_gn: int = 8, cg_iters: int = 120, n_short: int = 8,
                    n_long: Optional[int] = None, over: float = 3.0, tok_per_batch: int = 500,
                    verbose: bool = False) -> Tuple[RecoveredAttentionHeads, RecoveredFFNUnits, dict]:
    t0 = time.perf_counter()
    d, theta = oracle.config.d, attn.rope_theta
    J = JointG0(attn, ffn, activation)
    rng = np.random.default_rng(seed)
    if n_long is None:
        # long enough that the slowest rotation is visible, but at most 168 tokens
        n_long = int(min(168, max(24, np.ceil(0.35 / max(theta.min(), 1e-6)))))
    q0 = oracle.query_count
    specs = [(int(np.ceil(over * J.P / (n_short * d))), n_short),
             (max(24, int(np.ceil(over * 4 * J.sa / (n_long * d)))), n_long)]
    # Too big for memory (wide or very deep models): do nothing, and spend no queries.
    gb, gb_max = estimate_gb(J.H, J.dh, d, J.m, specs), float(os.environ.get("TX_STAGE25_MAX_GB", "4"))
    if gb > gb_max:
        return attn, ffn, {"s25_queries": 0, "s25_kept": False, "s25_skipped": "too_large",
                           "s25_est_gb": round(gb, 2), "s25_max_gb": gb_max}
    batches: List[_Batch] = []
    for B, n in specs:
        X = _sphere_tokens(rng, B, n, d)
        batches.append(_Batch(X, oracle.eval_G0(X), theta))
    n_q = oracle.query_count - q0

    th = J.pack(attn.WQ, attn.WK, attn.WV, attn.WO.transpose(0, 2, 1), ffn.Wgate, ffn.Wup, ffn.Wdown.T)
    p = J.unpack(th)
    fc = [J.forward(p, b) for b in batches]
    loss = sum(float(np.sum(r * r)) for r, _ in fc)
    loss0, size_g0 = loss, np.sqrt(sum(float(np.sum(b.G0 ** 2)) for b in batches))
    n_res = sum(r.size for r, _ in fc)
    hist = [np.sqrt(loss / n_res)]
    lam, cg_tot, its = 0.0, 0, 0
    sh, nh = J.sa, 4 * J.dh * d
    exact_heads = nh <= 800  # the exact blocks are too slow for wider heads
    start_rel = np.sqrt(loss0) / size_g0
    skip = not np.isfinite(start_rel) or start_rel > 0.3  # start too far off: do nothing
    if skip:
        max_gn = 0
    for it in range(max_gn):
        its = it + 1
        caches = [c for _, c in fc]
        g = -sum(J.vjp(p, r, b, c) for (r, c), b in zip(fc, batches))
        Gh = J.head_blocks(p, batches, caches, rng, tok_per_batch) if exact_heads else J.head_factors(p, batches, caches, rng)
        Gf = J.ffn_blocks(p, batches, caches)
        accepted = False
        for _try in range(3):
            Mh = _inv_blocks(Gh, 1e-9, lam) if exact_heads else None
            Mf = _inv_blocks(Gf, 1e-9, lam)

            def prec(r):
                a = r[:4 * sh].reshape(4, J.H, J.dh * d).transpose(1, 0, 2).reshape(J.H, nh, 1)
                f = r[4 * sh:].reshape(3, J.m, d).transpose(1, 0, 2).reshape(J.m, 3 * d, 1)
                if exact_heads:
                    za = np.matmul(Mh, a).reshape(J.H, 4, J.dh * d).transpose(1, 0, 2).ravel()
                else:
                    za = _apply_factors(Gh, r[:4 * sh].reshape(4, J.H, J.dh, d), 1e-9, lam).ravel()
                zf = np.matmul(Mf, f).reshape(J.m, 3, d).transpose(1, 0, 2).ravel()
                return np.concatenate([za, zf])

            x = np.zeros(J.P); r = g.copy(); z = prec(r); s = z.copy(); rz = float(r @ z); rz0 = rz
            for _ in range(cg_iters):
                cg_tot += 1
                ds = J.unpack(s)
                As = lam * s
                for b, c in zip(batches, caches):
                    As = As + J.vjp(p, J.jvp(p, ds, b, c), b, c)
                sAs = float(s @ As)
                if sAs <= 0:
                    break
                al = rz / sAs
                x += al * s; r -= al * As
                z = prec(r); rz1 = float(r @ z)
                if rz1 <= 1e-12 * rz0:
                    break
                s = z + (rz1 / rz) * s; rz = rz1
            for al in (1.0, 0.5, 0.2):
                tn = th + al * x
                pn = J.unpack(tn)
                fn = [J.forward(pn, b) for b in batches]
                ln = sum(float(np.sum(rr * rr)) for rr, _ in fn)
                if ln < loss:
                    accepted = True
                    break
            if accepted:
                break
            lam = max(10 * lam, 1e-8 * loss)
        if not accepted:
            break
        drop = ln / loss
        th, p, fc, loss = tn, pn, fn, ln
        hist.append(np.sqrt(loss / n_res))
        if verbose:
            print(f"  joint-G0 it={its} rms={hist[-1]:.3e} cg={cg_tot} t={time.perf_counter()-t0:.1f}s", flush=True)
        if drop > 0.9:
            break
    end_rel = np.sqrt(loss) / size_g0
    # Keep the refit only if it clearly helped: 100x smaller error, or already at rounding level.
    kept = (not skip) and (np.sqrt(loss) <= 1e-2 * np.sqrt(loss0) or end_rel <= 1e-10)
    if not kept:
        return attn, ffn, {"s25_queries": int(n_q), "s25_rms": [float(h) for h in hist], "s25_kept": False,
                           "s25_start_rel": float(start_rel), "s25_end_rel": float(end_rel), "s25_gn": its,
                           "s25_cg": cg_tot, "s25_time_s": round(time.perf_counter() - t0, 2)}
    q, k, v, o, g_, u, w = J.unpack(th)
    WO = o.transpose(0, 2, 1).copy()
    nw = np.maximum(np.linalg.norm(w, axis=1), 1e-30)
    diag = {"s25_kept": True, "s25_start_rel": float(start_rel), "s25_end_rel": float(end_rel), "s25_queries": int(n_q), "s25_rms": [float(h) for h in hist], "s25_gn": its, "s25_cg": cg_tot,
            "s25_specs": specs, "s25_time_s": round(time.perf_counter() - t0, 2)}
    at = RecoveredAttentionHeads(M_OV=np.matmul(WO, v), WQ=q.copy(), WK=k.copy(), WV=v.copy(), WO=WO,
                                 rope_theta=theta.copy(), diagnostics={**attn.diagnostics, **diag})
    ff = RecoveredFFNUnits(Wgate=g_.copy(), Wup=u * nw[:, None], Wdown=(w / nw[:, None]).T, k_used=ffn.k_used,
                           diagnostics=dict(ffn.diagnostics))
    return at, ff, diag
