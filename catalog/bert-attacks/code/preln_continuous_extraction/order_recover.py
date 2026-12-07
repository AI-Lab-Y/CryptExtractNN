"""Layer-order recovery from the G1 coefficient (single-token)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from bert_core import gelu
from scipy.special import ndtr


def gelu_d1(x):
    return ndtr(x) + x * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)


def build_G1_design(rec, B, R, X):
    """X: db x ns normalized samples. Returns design (d*ns, n_pairs + N*d)."""
    a = rec['attn']
    MOs, Mh, uh = a['MOs'], a['Mh'], a['uh']
    H = len(MOs)
    G, b, D = rec['G'], rec['b'], rec['D']
    m = len(b)
    d = D.shape[0]
    db = G.shape[1]
    N = H + m
    ns = X.shape[1]
    npair = N * (N - 1)
    A = np.zeros((d * ns, npair + N * d))
    comps = [('attn', i) for i in range(H)] + [('ffn', j) for j in range(m)]
    for s in range(ns):
        x = X[:, s]
        P = np.eye(db) - np.outer(x, x) / R**2
        J = P @ B.T  # db x d
        v, dv = [], []
        for typ, i in comps:
            if typ == 'attn':
                vv = MOs[i] @ x
                dvv = MOs[i] @ J  # d x d
            else:
                u = G[i] @ x + b[i]
                vv = D[:, i] * gelu(u)
                dvv = np.outer(D[:, i] * gelu_d1(u), G[i] @ J)
            v.append(vv)
            dv.append(dvv)
        # pair terms: theta_ij * D Psi_j [ Psi_i ]
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                col = i * (N - 1) + (j if j < i else j - 1)
                A[s * d:(s + 1) * d, col] = dv[j] @ v[i]
        # cumulative constant terms
        for j in range(N):
            A[s * d:(s + 1) * d, npair + j * d:npair + (j + 1) * d] = dv[j]
    return A, comps


def recover_order(rec, oracle, n_samples=80, seed=0, verbose=False):
    d, db, R = oracle.d, oracle.db, oracle.R
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((db, n_samples))
    X = X * R / np.linalg.norm(X, axis=0, keepdims=True)
    Y = oracle.G11(X)
    A, comps = build_G1_design(rec, oracle.B, R, X)
    sol, *_ = np.linalg.lstsq(A, Y.flatten(order='F'), rcond=None)
    N = len(comps)
    npair = N * (N - 1)
    theta = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            col = i * (N - 1) + (j if j < i else j - 1)
            theta[i, j] = sol[col]
    kappa = sol[N * (N - 1):].reshape(N, d)
    resid = np.linalg.norm(A @ sol - Y.flatten(order='F')) / np.linalg.norm(Y)
    if verbose:
        print("G1 fit residual", resid)
        print("theta rounded:\n", np.round(theta))
    return theta, kappa, resid, comps


def group_sublayers(theta, comps, kappa, c0, d, tol=0.5):
    N = len(comps)
    pred = theta > tol
    # longest-path ranks
    rank = np.zeros(N, dtype=int)
    for _ in range(N):
        changed = False
        for j in range(N):
            rj = 1 + max([rank[i] for i in range(N) if pred[i, j]] + [-1])
            if rj != rank[j]:
                rank[j] = rj
                changed = True
        if not changed:
            break
    else:
        raise RuntimeError('Recovered precedence graph contains a cycle; '
                           'check component accuracy before grouping sublayers.')
    sublayers = []
    for r in range(rank.max() + 1):
        idx = [i for i in range(N) if rank[i] == r]
        sublayers.append(idx)
    # per-sublayer constants: kappa_bar at sublayer k = sum of C_{k'<k}
    consts = []
    prev = np.zeros(d)
    for k in range(len(sublayers)):
        if k + 1 < len(sublayers):
            # All components in the next sublayer have the same cumulative
            # preceding constant.  Median aggregation suppresses LS noise.
            kb = np.median(kappa[sublayers[k + 1]], axis=0)
            consts.append(kb - prev)
            prev = kb
    consts.append(c0 - sum(consts))
    return sublayers, consts, rank
