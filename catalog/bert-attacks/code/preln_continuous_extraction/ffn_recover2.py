"""FFN recovery on the sphere: full-space probes, gradient-corrected Hessians,
per-anchor joint diagonalization, signature matching, gelu'' curve fitting."""
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.linalg import eigh, null_space
from bert_core import gelu, gelu_d2


def quad_design(Z):
    iu = np.triu_indices(Z.shape[1])
    U = Z[:, iu[0]] * Z[:, iu[1]]
    off = iu[0] != iu[1]
    U[:, off] *= 2.0
    return U, iu


def anchor_data(G01, d, db, R, n_anchors, nz_extra=8, tau=0.05, npts=4, seed=0,
                verbose=False):
    rng = np.random.default_rng(seed)
    D2 = db * (db + 1) // 2
    nz = D2 + nz_extra
    tt = tau * np.arange(1, npts + 1)
    V_even = np.vander((np.array([0.0] + list(tt)))**2, npts + 1, increasing=True)
    V_odd = np.vander(tt**2, npts, increasing=True)
    Xa = np.zeros((db, n_anchors))
    Hs = np.zeros((n_anchors, d, db - 1, db - 1))
    Basis = []
    for a in range(n_anchors):
        xa = rng.standard_normal(db)
        xa = xa * R / np.linalg.norm(xa)
        Xa[:, a] = xa
        Z = rng.standard_normal((nz, db))
        Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
        P = np.stack([xa[None, :] + t * Z for t in [0.0] + list(tt)], axis=0)
        Mm = np.stack([xa[None, :] - t * Z for t in [0.0] + list(tt)], axis=0)
        P = P.reshape(-1, db).T
        Mm = Mm.reshape(-1, db).T
        FP = G01(P)
        FM = G01(Mm)
        E = 0.5 * (FP + FM).reshape(d, npts + 1, nz)
        O = 0.5 * (FP - FM).reshape(d, npts + 1, nz)
        y2 = np.einsum('t,dtk->dk', np.linalg.pinv(V_even)[1], E)
        y1 = np.einsum('t,dtk->dk', np.linalg.pinv(V_odd)[0], O[:, 1:, :] / tt[None, :, None])
        gF = np.linalg.lstsq(Z, y1.T, rcond=None)[0].T  # d x db
        alpha = Z @ xa / R**2
        Hk = 2 * y2 + 2 * alpha[None, :] * (gF @ Z.T)  # d x nz
        Pz = Z - (Z @ xa)[:, None] / R**2 * xa[None, :]
        B = null_space(xa[None, :])  # db x (db-1) tangent basis
        Basis.append(B)
        Zt = Pz @ B
        U, iu = quad_design(Zt)
        J = (Z @ xa)**2 / R**4 - np.sum(Z * Z, axis=1) / R**2
        Ua = np.concatenate([U, J[:, None]], axis=1)  # radial derivative nuisance
        sol = np.linalg.lstsq(Ua, Hk.T, rcond=None)[0]
        Hmat = sol[:-1].T  # d x D2_tangent
        for r in range(d):
            H = np.zeros((Zt.shape[1], Zt.shape[1]))
            H[iu] = Hmat[r]
            H[(iu[1], iu[0])] = Hmat[r]
            Hs[a, r] = H
        if verbose and a % 10 == 0:
            print(f"  anchor {a}", flush=True)
    return Xa, Hs, iu, Basis


def joint_diag(H, m, seed=0, n_alt=50):
    """H: d x n x n with H_r = sum_j s_rj q_j q_j^T + c_r I (q unit).
    Alternating generalized eigendecomposition with identity nuisance."""
    d, n, _ = H.shape
    rng = np.random.default_rng(seed)
    w0 = rng.standard_normal(d)
    w1 = rng.standard_normal(d)
    iu = np.triu_indices(n)
    Ivec = np.eye(n)[iu]
    Hm = H[:, iu[0], iu[1]]
    c = np.zeros(d)
    q = s = None
    resid = np.inf
    for it in range(n_alt):
        Hc = H - c[:, None, None] * np.eye(n)[None]
        B0 = np.einsum('r,rij->ij', w0, Hc)
        B1 = np.einsum('r,rij->ij', w1, Hc)
        vals, vecs = eigh(B1)
        U = vecs[:, np.argsort(np.abs(vals))[-m:]]
        A0 = U.T @ B0 @ U
        A1 = U.T @ B1 @ U
        try:
            M = A0 @ np.linalg.inv(A1)
            ev, V = np.linalg.eig(M)
        except np.linalg.LinAlgError:
            break
        q = (U @ V).real
        q = q / np.linalg.norm(q, axis=0, keepdims=True)
        S = np.stack([np.outer(q[:, j], q[:, j])[iu] for j in range(m)], axis=1)
        Sa = np.concatenate([S, Ivec[:, None]], axis=1)  # raw-entry design
        sol = np.linalg.lstsq(Sa, Hm.T, rcond=None)[0]  # (m+1) x d
        s = sol[:m].T
        c = sol[m]
        resid = np.linalg.norm(Sa @ sol - Hm.T) / np.linalg.norm(Hm)
        if resid < 1e-12:
            break
    return q, s, resid


def refine_joint_diag(H, q, m, max_nfev=150):
    """Continuous (Q,S,c) refinement for nearly full tangent-space rank."""
    d, n, _ = H.shape
    iu = np.triu_indices(n)
    Ivec = np.eye(n)[iu]
    Hm = H[:, iu[0], iu[1]]
    norm = max(np.linalg.norm(Hm), 1e-30)
    q = q / np.linalg.norm(q, axis=0, keepdims=True)
    S = np.stack([np.outer(q[:, j], q[:, j])[iu] for j in range(m)], axis=1)
    Sa = np.concatenate([S, Ivec[:, None]], axis=1)
    initial = np.linalg.lstsq(Sa, Hm.T, rcond=None)[0]
    p0 = np.concatenate([q.ravel(), initial.ravel()])

    def residual(p):
        Q = p[:n * m].reshape(n, m)
        Q = Q / np.linalg.norm(Q, axis=0, keepdims=True)
        S = np.stack([np.outer(Q[:, j], Q[:, j])[iu] for j in range(m)], axis=1)
        Sa = np.concatenate([S, Ivec[:, None]], axis=1)
        coef = p[n * m:].reshape(m + 1, d)
        return ((Sa @ coef - Hm.T) / norm).ravel()

    opt = least_squares(residual, p0, method='lm', max_nfev=max_nfev,
                        x_scale='jac')
    p = opt.x
    Q = p[:n * m].reshape(n, m)
    Q = Q / np.linalg.norm(Q, axis=0, keepdims=True)
    coef = p[n * m:].reshape(m + 1, d)
    return Q, coef[:m].T, np.linalg.norm(opt.fun)


def fit_neuron_curve(cvals, Xa, R, g0, seed=0, n_random=4, extra_g0=None):
    rng = np.random.default_rng(seed)
    db = Xa.shape[0]
    best = None
    inits = []
    g0s = [g0] if extra_g0 is None else list(extra_g0)
    for gv in g0s:
        for sgn in [1.0, -1.0]:
            for sc in [0.5, 1.0, 2.0]:
                inits.append(np.concatenate([sgn * sc * gv, [0.0, np.std(cvals) + 1e-3]]))
    for _ in range(n_random):
        inits.append(np.concatenate([rng.standard_normal(db),
                                     [0.3 * rng.standard_normal(), np.std(cvals) + 1e-3]]))
    for p0 in inits:
        def res(p):
            g, b, mu = p[:db], p[db], p[db + 1]
            nP = np.maximum(g @ g - (Xa.T @ g)**2 / R**2, 1e-12)
            return mu * gelu_d2(Xa.T @ g + b) * nP - cvals
        try:
            sol = least_squares(res, p0, method='lm', max_nfev=400)
        except Exception:
            continue
        if best is None or sol.cost < best[3]:
            best = (sol.x[:db], sol.x[db], sol.x[db + 1], sol.cost)
    return best


def recover_ffn2(G01, d, db, R, m, n_anchors=None, seed=0, verbose=False):
    if m > db - 1:
        raise ValueError(
            f'Current tangent-space joint diagonalization needs total FFN '
            f'neurons m <= d-2; received m={m}, d-2={db-1}.')
    high_rank = m > 0.75 * (db - 1)
    if n_anchors is None:
        # Each curve has db+2 unknowns.  Low-rank filtering discards about
        # half of the anchors; nearly full-rank refinement can discard more.
        n_anchors = (6 if high_rank else 4) * db + 16
    Xa, Hs, iu, Basis = anchor_data(G01, d, db, R, n_anchors, seed=seed, verbose=verbose)
    qs, ss, good = [], [], []
    for a in range(n_anchors):
        best = None
        for ds in range(5 if high_rank else 3):
            q, s, resid = joint_diag(Hs[a], m, seed=seed + 100 * a + ds)
            if best is None or resid < best[2]:
                best = (q, s, resid)
            if resid < 1e-10:
                break
        q, s, resid = best
        if high_rank and resid > 1e-10:
            q, s, resid = refine_joint_diag(Hs[a], q, m)
            if verbose:
                print(f"  anchor {a}: high-rank refinement residual {resid:.2e}", flush=True)
        if resid > 1e-7:
            if verbose:
                print(f"  anchor {a}: dropped (joint-diag residual {resid:.2e})")
            continue
        good.append(a)
        qs.append(q)
        ss.append(s)
    Xa = Xa[:, good]
    Basis = [Basis[a] for a in good]
    ss = np.array(ss)
    nanc = len(good)
    if verbose:
        print(f"  usable anchors: {nanc}")
    if nanc == 0:
        raise RuntimeError('No usable FFN anchors after joint diagonalization.')
    ref = ss[0]
    refsig = ref / np.linalg.norm(ref, axis=0, keepdims=True)
    orders = [np.arange(m)]
    keep = [0]
    for a in range(1, nanc):
        sig = ss[a] / np.linalg.norm(ss[a], axis=0, keepdims=True)
        C = 1 - np.abs(refsig.T @ sig)
        r, c = linear_sum_assignment(C)
        if C[r, c].max() > 1e-3:
            if verbose:
                print(f"  anchor {a}: dropped (signature dist {C[r,c].max():.2e})")
            continue
        orders.append(c)
        keep.append(a)
    Xa = Xa[:, keep]
    Basis = [Basis[a] for a in keep]
    S = np.stack([ss[a][:, orders[i]] for i, a in enumerate(keep)], axis=0)
    Q = np.stack([qs[a][:, orders[i]] for i, a in enumerate(keep)], axis=0)
    nanc = len(keep)
    if verbose:
        print(f"  anchors after signature filter: {nanc}")
    if nanc < 2 * (db + 2):
        raise RuntimeError(
            f'Only {nanc} consistent anchors remain, but {2 * (db + 2)} are '
            'required for an overdetermined curve fit; increase n_anchors.')
    Gs, Bs, costs = [], [], []
    Dout = np.zeros((d, m))
    for j in range(m):
        r0 = int(np.argmax(np.median(np.abs(S[:, :, j]), axis=0)))
        cvals = S[:, r0, j]
        g0 = Basis[0] @ Q[0][:, j]
        extra = [Basis[a] @ Q[a][:, j] for a in range(min(8, nanc))]
        g, b, mu, cost = fit_neuron_curve(cvals, Xa, R, g0, seed=seed + j, extra_g0=extra)
        if cost > 1e-12:
            extra_all = [Basis[a] @ Q[a][:, j] for a in range(nanc)]
            g2, b2, mu2, cost2 = fit_neuron_curve(cvals, Xa, R, g0, seed=seed + 1000 + j,
                                                 n_random=24, extra_g0=extra_all)
            if cost2 < cost:
                g, b, mu, cost = g2, b2, mu2, cost2
        # alternating refinement with tangent-projection linear constraints
        for it in range(4):
            rows, rhs = [], []
            for a in range(nanc):
                Pa = np.eye(db) - np.outer(Xa[:, a], Xa[:, a]) / R**2
                qa = Basis[a] @ Q[a][:, j]
                sgn = np.sign((Pa @ g) @ qa)
                if sgn == 0:
                    sgn = 1.0
                row = np.zeros((db, db + nanc))
                row[:, :db] = Pa
                row[:, db + a] = -sgn * qa
                rows.append(row)
                rhs.append(np.zeros(db))
            A = np.concatenate(rows, axis=0)
            bvec = np.concatenate(rhs)
            # scale anchor: keep current gate norm
            w = 10.0
            A = np.concatenate([A, w * np.concatenate([g, np.zeros(nanc)])[None, :]], axis=0)
            bvec = np.concatenate([bvec, [w * (g @ g)]])
            sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
            g_new = sol[:db]
            if np.linalg.norm(g_new) > 1e-12:
                g_new = g_new * np.linalg.norm(g) / np.linalg.norm(g_new)
            p0 = np.concatenate([g_new, [b, mu]])
            def res(p):
                gg, bb, mm = p[:db], p[db], p[db + 1]
                nP = np.maximum(gg @ gg - (Xa.T @ gg)**2 / R**2, 1e-12)
                return mm * gelu_d2(Xa.T @ gg + bb) * nP - cvals
            sol2 = least_squares(res, p0, method='lm', max_nfev=400)
            if sol2.cost < cost:
                g, b, mu, cost = sol2.x[:db], sol2.x[db], sol2.x[db + 1], sol2.cost
        Gs.append(g)
        Bs.append(b)
        costs.append(cost)
        nP = np.maximum(g @ g - (Xa.T @ g)**2 / R**2, 1e-12)
        denom = gelu_d2(Xa.T @ g + b) * nP
        Dout[:, j] = (S[:, :, j] * denom[:, None]).sum(axis=0) / (denom @ denom)
        if verbose:
            print(f"  neuron {j}: curve cost {cost:.2e}")
    return dict(G=np.array(Gs), b=np.array(Bs), D=Dout, Xa=Xa, S=S,
                curve_costs=costs)


def resolve_signs_and_c0(G01, MOs, G, b, D, d, db, R, seed=0, verbose=False):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((db, 300))
    X = X * R / np.linalg.norm(X, axis=0, keepdims=True)
    attn = sum(M @ X for M in MOs) if (MOs is not None and len(MOs) > 0) else 0.0
    base = G01(X) - attn - D @ gelu(G @ X + b[:, None])
    U = G @ X + b[:, None]
    Ac = base - base.mean(axis=1, keepdims=True)
    Uc = U - U.mean(axis=1, keepdims=True)
    Design = np.einsum('rj,jn->rnj', D, Uc).reshape(d * X.shape[1], -1)
    sol, *_ = np.linalg.lstsq(Design, -Ac.reshape(-1), rcond=None)
    theta = np.round(sol)
    if verbose:
        print("sign raw:", np.round(sol, 4))
    Gs = G * (1 - 2 * theta)[:, None]
    bs = b * (1 - 2 * theta)
    resid = G01(X) - attn - D @ gelu(Gs @ X + bs[:, None])
    c0 = resid.mean(axis=1)
    err = np.abs(resid - c0[:, None]).max()
    return Gs, bs, c0, err, sol
