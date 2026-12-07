"""End-to-end extraction for pre-LN bidirectional encoders."""
import time
import os
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment
from bert_core import PreLNBert, gelu, gelu_d2, N0dir
from attn_recover2 import recover_attention
from ffn_recover2 import recover_ffn2, resolve_signs_and_c0


def make_basis(d):
    return null_space(np.ones((1, d)))  # d x (d-1), orthonormal, mean-zero


class Oracle:
    def __init__(self, model):
        self.model = model
        self.d = model.d
        self.db = model.d - 1
        self.B = make_basis(model.d)
        self.R = np.sqrt(model.d)

    def scaling(self, Xs, degree=3, base=1e3, segments=None):
        # Xs: list of token arrays (d x n) sharing one forward call layout
        s = np.sqrt(np.mean([np.sum(X**2) / X.shape[1] for X in Xs]))
        s = max(s, 1e-8)
        etas = base / s * np.array([1.0, 2.0, 4.0, 8.0])
        vals = []
        for eta in etas:
            Yin = [eta * X for X in Xs]
            Y = self.model(np.concatenate(Yin, axis=1), segments)
            vals.append(Y - np.concatenate(Yin, axis=1))
        V = np.vander(1.0 / etas, degree + 1, increasing=True)
        coef, *_ = np.linalg.lstsq(V, np.array(vals).reshape(len(etas), -1), rcond=None)
        dtot = vals[0].shape[0]
        ntot = vals[0].shape[1]
        return coef[0].reshape(dtot, ntot), coef[1].reshape(dtot, ntot)

    def G01(self, x):
        # x: db x n -> full d output of single-token G0 (each column independent)
        X = self.B @ x
        seg = np.arange(X.shape[1])
        G0, _ = self.scaling([X], segments=seg)
        return G0

    def G02_batch(self, X, y):
        q = X.shape[1]
        XY = np.concatenate([self.B @ X, np.tile(self.B @ y[:, None], (1, q))], axis=1)
        seg = np.repeat(np.arange(q), 2)  # pair (x_i, y_i) interleaved below
        # arrange as [x0,y0,x1,y1,...] so each pair is one segment
        XY = np.empty((self.d, 2 * q))
        XY[:, 0::2] = self.B @ X
        XY[:, 1::2] = np.tile(self.B @ y[:, None], (1, q))
        G0, _ = self.scaling([XY], segments=seg)
        return G0[:, 1::2]

    def G02_last(self, x, y):
        return self.G02_batch(x[:, None], y)[:, 0]

    def G11(self, x):
        X = self.B @ x
        seg = np.arange(X.shape[1])
        # G1 is a first-order coefficient and needs a slightly larger scale
        # than G0 to suppress the next term without amplifying roundoff.
        _, G1 = self.scaling([X], segments=seg, base=3e3)
        return G1


def recover_G0_components(oracle, H, m, seed=0, verbose=True, n_jobs=1,
                          attention_cache=None, n_anchors=None, max_groups=40):
    d, db, R = oracle.d, oracle.db, oracle.R
    t0 = time.time()
    if attention_cache is not None and os.path.exists(attention_cache):
        z = np.load(attention_cache)
        attn = dict(Mh=list(z['Mh']), uh=list(z['uh']), MOs=list(z['MOs']))
        if verbose:
            print(f"resumed attention from {attention_cache}", flush=True)
    else:
        attn = recover_attention(oracle.G02_last, oracle.G01, d, db, H, R,
                                 seed=seed, verbose=verbose, n_jobs=n_jobs,
                                 max_groups=max_groups)
        if attention_cache is not None:
            np.savez(attention_cache, Mh=np.array(attn['Mh']),
                     uh=np.array(attn['uh']), MOs=np.array(attn['MOs']))
    if verbose:
        print(f"attention done in {time.time()-t0:.1f}s", flush=True)
    t0 = time.time()
    ffn = recover_ffn2(oracle.G01, d, db, R, m, n_anchors=n_anchors,
                       seed=seed, verbose=verbose)
    Gs, bs, c0, serr, raw = resolve_signs_and_c0(oracle.G01, attn['MOs'],
                                                 ffn['G'], ffn['b'], ffn['D'],
                                                 d, db, R, verbose=verbose)
    if verbose:
        print(f"ffn done in {time.time()-t0:.1f}s, sign residual {serr:.2e}", flush=True)
    if serr > 1e-5:
        raise RuntimeError(f'FFN sign/function residual is too large: {serr:.3e}')
    return dict(attn=attn, G=Gs, b=bs, D=ffn['D'], c0=c0, sign_err=serr)


class EquivModel:
    """Equivalent encoder: sequence of sublayers acting on normalized states."""

    def __init__(self, B, R, sublayers, eps=1e-5):
        self.B = B
        self.R = R
        self.sublayers = sublayers  # list of dicts
        self.eps = eps

    def __call__(self, X):
        for sl in self.sublayers:
            V = X - X.mean(axis=0, keepdims=True)
            x = self.B.T @ V
            # If V = B x, then LN uses V / sqrt(||x||^2/d + eps).
            # Keeping eps is essential for function equivalence at finite
            # input scales, even though it vanishes in the G0 scaling limit.
            N = self.R * x / np.sqrt(np.sum(x * x, axis=0, keepdims=True)
                                     + X.shape[0] * self.eps)
            if sl['type'] == 'attn':
                out = np.zeros((X.shape[0], X.shape[1]))
                for Mh, uh, MO in zip(sl['Mh'], sl['uh'], sl['MOs']):
                    S = N.T @ Mh @ N + (uh @ N)[None, :]
                    S = S - S.max(axis=1, keepdims=True)
                    P = np.exp(S)
                    P /= P.sum(axis=1, keepdims=True)
                    out += (MO @ N) @ P.T
                X = X + out + sl['const'][:, None]
            else:
                out = sl['D'] @ gelu(sl['G'] @ N + sl['b'][:, None])
                X = X + out + sl['const'][:, None]
        return X


def single_layer_sublayers(rec):
    a = rec['attn']
    attn = dict(type='attn', Mh=a['Mh'], uh=a['uh'], MOs=a['MOs'],
                const=np.zeros(rec['c0'].shape[0]))
    ffn = dict(type='ffn', G=rec['G'], b=rec['b'], D=rec['D'], const=rec['c0'])
    return [attn, ffn]


def effective_truth(model, B):
    """Ground-truth effective components per layer, in centered coordinates."""
    d = model.d
    db = d - 1
    R = np.sqrt(d)
    layers = []
    for lay in model.layers:
        g1, b1n = lay['g1'], lay['b1n']
        g2, b2n = lay['g2'], lay['b2n']
        Wqe = np.einsum('hik,k->hik', lay['Wq'], g1) @ B
        Wke = np.einsum('hik,k->hik', lay['Wk'], g1) @ B
        Wve = np.einsum('hik,k->hik', lay['Wv'], g1) @ B
        Mh, uh, MOs, chs = [], [], [], []
        for h in range(model.Hl):
            M = Wqe[h].T @ Wke[h] / np.sqrt(model.dhead)
            # Only key-dependent terms survive softmax normalization.  The
            # complementary query-dependent term is constant across keys and
            # therefore cancels, so it must not be included in u.
            u = Wke[h].T @ (lay['Wq'][h] @ b1n + lay['bq'][h]) / np.sqrt(model.dhead)
            MO = lay['Wo'][h] @ Wve[h]
            ch = lay['Wo'][h] @ (lay['Wv'][h] @ b1n + lay['bv'][h])
            Mh.append(M)
            uh.append(u)
            MOs.append(MO)
            chs.append(ch)
        Ge = (lay['W1'] * g2[None, :]) @ B
        be = lay['W1'] @ b2n + lay['b1']
        De = lay['W2']
        layers.append(dict(Mh=Mh, uh=uh, MOs=MOs, ch=np.sum(chs, axis=0) + lay['bo'],
                           G=Ge, b=be, D=De, b2=lay['b2']))
    return layers


def eval_output(model, equiv, n_tests=20, n_tokens=5, seed=0):
    rng = np.random.default_rng(seed)
    errs = []
    for _ in range(n_tests):
        X = rng.standard_normal((model.d, n_tokens))
        errs.append(np.abs(model(X) - equiv(X)).max())
    return max(errs)


def align_l1(rec, truth):
    a = rec['attn']
    H = len(truth['Mh'])
    C = np.zeros((H, H))
    for i in range(H):
        for j in range(H):
            C[i, j] = np.linalg.norm(a['Mh'][i] - truth['Mh'][j])
    r, c = linear_sum_assignment(C)
    errs = dict(M=C[r, c].max(),
                u=max(np.linalg.norm(a['uh'][i] - truth['uh'][c[i]]) for i in range(H)),
                MO=max(np.linalg.norm(a['MOs'][i] - truth['MOs'][c[i]]) for i in range(H)))
    m = truth['G'].shape[0]
    C2 = np.linalg.norm(rec['G'][:, None, :] - truth['G'][None, :, :], axis=2)
    r2, c2 = linear_sum_assignment(C2)
    errs['G'] = C2[r2, c2].max()
    errs['b'] = np.abs(rec['b'] - truth['b'][c2]).max()
    errs['D'] = np.abs(rec['D'] - truth['D'][:, c2]).max()
    errs['const'] = np.abs(rec['c0'] - truth['ch'] - truth['b2']).max()
    return errs
