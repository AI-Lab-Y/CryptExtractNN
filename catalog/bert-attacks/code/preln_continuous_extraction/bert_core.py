"""Core code for functionally-equivalent extraction of pre-LN bidirectional encoders."""
import numpy as np
from scipy.special import erf, expit
from scipy.optimize import least_squares

# ---------------- basic math ----------------

def gelu(x):
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))

def gelu_d2(x):
    return (2.0 - x**2) * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

def gelu_d3(x):
    return (x**3 - 4.0 * x) * np.exp(-0.5 * x**2) / np.sqrt(2 * np.pi)

def LN(X, g, b, eps=1e-5):
    mu = X.mean(axis=0, keepdims=True)
    V = X - mu
    var = (V**2).mean(axis=0, keepdims=True)
    return g[:, None] * V / np.sqrt(var + eps) + b[:, None]

# ---------------- target model ----------------

class PreLNBert:
    def __init__(self, d=16, L=2, Hl=2, dff=4, dhead=None, seed=0):
        rng = np.random.default_rng(seed)
        self.d, self.L, self.Hl, self.dff = d, L, Hl, dff
        self.dhead = dhead or d // Hl
        dh = self.dhead
        self.layers = []
        for l in range(L):
            lay = {}
            lay['g1'] = rng.uniform(0.7, 1.3, d)
            lay['b1n'] = 0.1 * rng.standard_normal(d)
            lay['g2'] = rng.uniform(0.7, 1.3, d)
            lay['b2n'] = 0.1 * rng.standard_normal(d)
            lay['Wq'] = (1.3 / np.sqrt(d)) * rng.standard_normal((Hl, dh, d))
            lay['Wk'] = (1.3 / np.sqrt(d)) * rng.standard_normal((Hl, dh, d))
            lay['Wv'] = (1.3 / np.sqrt(d)) * rng.standard_normal((Hl, dh, d))
            lay['Wo'] = (1.3 / np.sqrt(d)) * rng.standard_normal((Hl, d, dh))
            lay['bq'] = 0.3 * rng.standard_normal((Hl, dh))
            lay['bk'] = 0.3 * rng.standard_normal((Hl, dh))
            lay['bv'] = 0.3 * rng.standard_normal((Hl, dh))
            lay['bo'] = 0.3 * rng.standard_normal(d)
            lay['W1'] = (2.0 / np.sqrt(d)) * rng.standard_normal((dff, d))
            lay['b1'] = 0.5 * rng.standard_normal(dff)
            lay['W2'] = (0.35 / np.sqrt(dff)) * rng.standard_normal((d, dff))
            lay['b2'] = 0.3 * rng.standard_normal(d)
            self.layers.append(lay)

    def attn(self, N, lay, segments=None):
        n = N.shape[1]
        out = np.zeros_like(N)
        for h in range(self.Hl):
            Q = lay['Wq'][h] @ N + lay['bq'][h][:, None]
            K = lay['Wk'][h] @ N + lay['bk'][h][:, None]
            V = lay['Wv'][h] @ N + lay['bv'][h][:, None]
            S = Q.T @ K / np.sqrt(self.dhead)
            if segments is not None:
                S = S + (segments[:, None] != segments[None, :]) * (-1e30)
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            out += lay['Wo'][h] @ (V @ P.T)
        return out + lay['bo'][:, None]

    def ffn(self, N, lay):
        return lay['W2'] @ gelu(lay['W1'] @ N + lay['b1'][:, None]) + lay['b2'][:, None]

    def __call__(self, X, segments=None):
        for lay in self.layers:
            X = X + self.attn(LN(X, lay['g1'], lay['b1n']), lay, segments)
            X = X + self.ffn(LN(X, lay['g2'], lay['b2n']), lay)
        return X

# ---------------- G0 oracle ----------------

def N0dir(X, d):
    V = X - X.mean(axis=0, keepdims=True)
    return np.sqrt(d) * V / np.linalg.norm(V, axis=0, keepdims=True)

def G0_analytic(model, X):
    N = N0dir(X, model.d)
    out = np.zeros_like(X)
    for lay in model.layers:
        out += model.attn(lay['g1'][:, None] * N + lay['b1n'][:, None], lay)
        out += model.ffn(lay['g2'][:, None] * N + lay['b2n'][:, None], lay)
    return out

def scaling_fit(model, X, etas=(1e3, 2e3, 4e3, 8e3), degree=3):
    vals = np.array([model(eta * X) - eta * X for eta in etas])
    V = np.vander(1.0 / np.array(etas), degree + 1, increasing=True)
    coef, *_ = np.linalg.lstsq(V, vals.reshape(len(etas), -1), rcond=None)
    d, n = X.shape
    return coef[0].reshape(d, n), coef[1].reshape(d, n)

# ---------------- effective G0,1 test factory ----------------

def make_G01(d=16, H=4, dhead=8, m=8, seed=0):
    rng = np.random.default_rng(seed)
    db = d - 1
    MO = [((0.35 / np.sqrt(dhead)) * rng.standard_normal((d, dhead))) @
          ((1.3 / np.sqrt(d)) * rng.standard_normal((dhead, db)))
          for _ in range(H)]
    G = (2.0 / np.sqrt(d)) * rng.standard_normal((m, db))
    B = 0.5 * rng.standard_normal(m)
    D = (0.35 / np.sqrt(m)) * rng.standard_normal((d, m))
    c0 = 0.3 * rng.standard_normal(d)
    R = np.sqrt(d)
    def G01(X):
        out = np.tile(c0[:, None], (1, X.shape[1]))
        for M in MO:
            out += M @ X
        out += D @ gelu(G @ X + B[:, None])
        return out
    return dict(d=d, db=db, H=H, m=m, MO=MO, G=G, B=B, D=D, c0=c0, R=R, G01=G01)

def make_spec_attn(d=16, H=4, dhead=8, m=8, seed=0):
    spec = make_G01(d, H, dhead, m, seed)
    rng = np.random.default_rng(seed + 100)
    Mh, uh = [], []
    for h in range(H):
        Wq = (1.3 / np.sqrt(d)) * rng.standard_normal((dhead, spec['db']))
        Wk = (1.3 / np.sqrt(d)) * rng.standard_normal((dhead, spec['db']))
        Mh.append(Wq.T @ Wk / np.sqrt(dhead))
        uh.append(0.3 * rng.standard_normal(spec['db']))
    spec['Mh'], spec['uh'] = Mh, uh

    def G02_last(x, y):
        # x: db vector (moving token), y: db vector (fixed token); last-position output
        R = spec['R']
        out = spec['G01'](y[:, None])[:, 0].copy()
        for h in range(spec['H']):
            w = spec['Mh'][h].T @ y + spec['uh'][h]
            p = expit(w @ (x - y))
            out = out + p * (spec['MO'][h] @ (x - y))
        return out

    spec['G02_last'] = G02_last
    return spec

def scan_data(spec, y, z, qtheta=64, th=None):
    R = spec['R']
    y = y * R / np.linalg.norm(y)
    z = z - (z @ y) / R**2 * y
    z = z * R / np.linalg.norm(z)
    if th is None:
        th = np.linspace(-np.pi, np.pi, qtheta, endpoint=False)
    X = np.cos(th)[None, :] * y[:, None] + np.sin(th)[None, :] * z[:, None]
    base = spec['G01'](y[:, None])[:, 0]
    if 'G02_batch' in spec:
        D = (spec['G02_batch'](X, y) - base[:, None]).T
    else:
        D = np.stack([spec['G02_last'](X[:, i], y) - base for i in range(X.shape[1])], axis=0)
    return th, D

# ---------------- VarPro attention fitting ----------------

def build_M_fast(ab, c1, s1):
    logit = ab[:, 0][None, :] * c1[:, None] + ab[:, 1][None, :] * s1[:, None]
    P = expit(logit)
    return np.concatenate([P * c1[:, None], P * s1[:, None]], axis=1)

def lin_fit_fast(M, D):
    MtM = M.T @ M
    MtD = M.T @ D
    try:
        return np.linalg.solve(MtM + 1e-14 * np.eye(M.shape[1]), MtD)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(M, D, rcond=None)[0]

def varpro_polish_fast(th, D, ab0, max_nfev=120):
    H = ab0.shape[0]
    c1 = np.cos(th) - 1
    s1 = np.sin(th)
    def res(p):
        M = build_M_fast(p.reshape(H, 2), c1, s1)
        Coef = lin_fit_fast(M, D)
        return (M @ Coef - D).ravel()
    sol = least_squares(res, ab0.ravel(), method='lm', max_nfev=max_nfev)
    return sol.x.reshape(H, 2), sol.cost

def scan_fit_beam(th, D, H, seed=0, target=1e-20, beam=4, grid_angles=24, hops=8):
    rng = np.random.default_rng(seed)
    c1 = np.cos(th) - 1
    s1 = np.sin(th)
    def single_fits(Dres):
        out = []
        for phi in np.linspace(0, 2 * np.pi, grid_angles, endpoint=False):
            for Rr in [0.4, 1.2, 3.5]:
                ab = np.array([Rr * np.cos(phi), Rr * np.sin(phi)])
                P = expit(ab[0] * c1 + ab[1] * s1)
                M1 = np.stack([P * c1, P * s1], axis=1)
                Coef = lin_fit_fast(M1, Dres)
                out.append((np.linalg.norm(M1 @ Coef - Dres), ab))
        out.sort(key=lambda t: t[0])
        return out
    beams = [(np.zeros((0, 2)), D.copy(), 0.0)]
    for h in range(H):
        cand_all = []
        for ab_cur, Dres, _ in beams:
            for err, ab in single_fits(Dres)[:3]:
                cand = np.concatenate([ab_cur, ab[None, :]], axis=0)
                abp, cost = varpro_polish_fast(th, D, cand, max_nfev=150)
                M = build_M_fast(abp, c1, s1)
                Rn = D - M @ lin_fit_fast(M, D)
                cand_all.append((abp, Rn, cost))
        cand_all.sort(key=lambda t: t[2])
        beams = cand_all[:beam]
        if beams[0][2] < target:
            break
    best_ab, _, best_cost = beams[0]
    for r in range(hops):
        if best_cost < target:
            break
        cand = best_ab + (0.5 if r % 3 else 1.5) * rng.standard_normal(best_ab.shape)
        if r % 5 == 4:
            cand = best_ab.copy()
            cand[rng.integers(H)] = 2 * rng.standard_normal(2)
        abp, cost = varpro_polish_fast(th, D, cand, max_nfev=150)
        if cost < best_cost:
            best_ab, best_cost = abp, cost
    M = build_M_fast(best_ab, c1, s1)
    Coef = lin_fit_fast(M, D)
    return best_ab, Coef[:H].T, Coef[H:].T, best_cost
