
"""Shared components: small-scale Gemma-family models, black-box wrapper, SVD attack, alignment metrics.
All models fp64. Architecture components preserved; only depth / widths / vocab shrunk."""
import numpy as np
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

def rmsnorm(x, g, eps=1e-6):
    return x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + eps) * g

def gelu(x):
    """Gemma's tanh-approximated GELU, used in the GeGLU gate."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def rope_apply(x, pos, base=10000.0):
    # x: (B, T, H, hd)
    hd = x.shape[-1]
    inv = 1.0 / (base ** (np.arange(0, hd, 2) / hd))
    ang = pos[:, None] * inv[None, :]          # (T, hd/2)
    cos, sin = np.cos(ang)[None, :, None, :], np.sin(ang)[None, :, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = np.stack([x1*cos - x2*sin, x1*sin + x2*cos], axis=-1)
    return out.reshape(x.shape)

class Cfg:
    def __init__(self, **kw):
        self.d = 32; self.V = 128; self.L = 2; self.H = 4; self.KV = 4; self.m = 64
        self.swa = None            # sliding window size or None
        self.local_global = None   # e.g. (5,1): every 6th layer global (Gemma3); (1,1) alternating (Gemma2)
        self.attn_cap = None; self.final_cap = None
        self.qk_norm = False; self.dual_norm = False
        self.rope_base_local = 10000.0; self.rope_base_global = 1000000.0
        self.moe = None            # (num_experts, top_k)
        self.ple = False; self.mat_ms = None   # nested FFN width for sub-model
        self.prefix_bidir = 0      # PaliGemma: first k positions bidirectional
        self.bidirectional = False # DiffusionGemma
        self.seed = 0
        for k, v in kw.items(): setattr(self, k, v)

class Transformer:
    """Tied embeddings; logits = E @ h * (final cap). PLE / MatFormer / MoE switches."""
    def __init__(self, cfg):
        c = self.cfg = cfg; rng = np.random.default_rng(cfg.seed)
        s = lambda *sh: rng.normal(0, 0.08, sh)
        self.E = s(c.V, c.d) * 3.0                      # tied embedding / unembedding
        self.layers = []
        for l in range(c.L):
            lay = dict(Wq=s(c.d, c.d), Wk=s(c.d, c.d//c.H*c.KV), Wv=s(c.d, c.d//c.H*c.KV),
                       Wo=s(c.d, c.d), W1=s(c.d, c.m), W3=s(c.d, c.m), W2=s(c.m, c.d),
                       g1=np.ones(c.d), g2=np.ones(c.d), gq=np.ones(c.d//c.H), gk=np.ones(c.d//c.H))
            if c.dual_norm: lay.update(g3=np.ones(c.d), g4=np.ones(c.d))
            if c.moe:
                E_, K = c.moe
                lay['router'] = s(c.d, E_)
                lay['experts'] = [dict(W1=s(c.d, c.m), W3=s(c.d, c.m), W2=s(c.m, c.d)) for _ in range(E_)]
            if c.ple: lay['ple'] = s(c.V, c.d) * 0.3
            self.layers.append(lay)
        self.gf = np.ones(c.d)
        self.routing_log = None   # ground-truth expert sets (evaluation only)

    def is_global(self, l):
        lg = self.cfg.local_global
        if lg is None: return True
        loc, glob = lg
        return (l + 1) % (loc + glob) == 0

    def attn(self, x, lay, l):
        c = self.cfg; B, T, d = x.shape; H, KV = c.H, c.KV; hd = d // H
        q = x @ lay['Wq']; k = x @ lay['Wk']; v = x @ lay['Wv']
        q = q.reshape(B, T, H, hd); k = k.reshape(B, T, KV, hd); v = v.reshape(B, T, KV, hd)
        if c.qk_norm:
            q = rmsnorm(q, lay['gq']); k = rmsnorm(k, lay['gk'])
        base = c.rope_base_global if self.is_global(l) else c.rope_base_local
        pos = np.arange(T)
        q = rope_apply(q, pos, base); k = rope_apply(k, pos, base)
        k = np.repeat(k, H//KV, axis=2); v = np.repeat(v, H//KV, axis=2)
        scores = np.einsum('bthd,bshd->bhts', q, k) / np.sqrt(hd)
        if c.attn_cap: scores = c.attn_cap * np.tanh(scores / c.attn_cap)
        # mask
        mask = np.full((T, T), -np.inf)
        if c.bidirectional:
            mask[:] = 0.0
        else:
            for t in range(T):
                for s_ in range(T):
                    ok = s_ <= t
                    if c.prefix_bidir and t < c.prefix_bidir and s_ < c.prefix_bidir: ok = True
                    if not self.is_global(l) and c.swa is not None and t - s_ >= c.swa: ok = False
                    if ok: mask[t, s_] = 0.0
        scores = scores + mask[None, None]
        p = np.exp(scores - scores.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
        o = np.einsum('bhts,bshd->bthd', p, v).reshape(B, T, d)
        return o @ lay['Wo']

    def ffn(self, x, lay, sub=False, record=False):
        c = self.cfg
        if c.moe and not sub:
            E_, K = c.moe
            r = x @ lay['router']                       # (B,T,E)
            order = np.argsort(-r, axis=-1)
            top = order[..., :K]
            w = np.take_along_axis(r, top, -1)
            w = np.exp(w - w.max(-1, keepdims=True)); w /= w.sum(-1, keepdims=True)
            if record:
                self.routing_log = top.copy()
            out = np.zeros_like(x)
            for i in range(E_):
                for kk in range(K):
                    sel = (top[..., kk] == i)
                    if not sel.any(): continue
                    ex = lay['experts'][i]
                    xi = x[sel]
                    out[sel] += w[..., kk][sel][..., None] * ((gelu(xi @ ex['W1']) * (xi @ ex['W3'])) @ ex['W2'])
            return out
        ms = self.cfg.mat_ms if sub else None
        W1, W3, W2 = lay['W1'], lay['W3'], lay['W2']
        if ms is not None: W1, W3, W2 = W1[:, :ms], W3[:, :ms], W2[:ms, :]
        return (gelu(x @ W1) * (x @ W3)) @ W2

    def forward(self, ids, sub=False, return_hidden=False, record_routing=False, x0=None):
        c = self.cfg
        x = self.E[ids] * np.sqrt(c.d) if x0 is None else x0.copy()
        for l, lay in enumerate(self.layers):
            if c.ple: x = x + lay['ple'][ids]
            a = rmsnorm(x, lay['g1'])
            a = self.attn(a, lay, l)
            if c.dual_norm: a = rmsnorm(a, lay['g3'])
            x = x + a
            f = rmsnorm(x, lay['g2'])
            f = self.ffn(f, lay, sub=sub, record=record_routing and l == c.L-1)
            if c.dual_norm: f = rmsnorm(f, lay['g4'])
            x = x + f
        h = rmsnorm(x, self.gf)
        z = h @ self.E.T                                # tied
        if c.final_cap: z = c.final_cap * np.tanh(z / c.final_cap)
        if return_hidden: return z, h, x
        return z

class BlackBox:
    """Attacker-facing oracle. mode: 'logit' (raw) or 'logprob' (softmax-normalised).
       decimals: round outputs to k decimals (simulates API precision)."""
    def __init__(self, model, mode='logprob', decimals=None, sub=False):
        self.m = model; self.mode = mode; self.decimals = decimals; self.sub = sub
        self.n_queries = 0
    def query(self, ids):
        self.n_queries += 1
        z = self.m.forward(np.atleast_2d(ids), sub=self.sub)[:, -1, :]
        if self.mode == 'logprob':
            z = z - (np.log(np.sum(np.exp(z - z.max(-1, keepdims=True)), -1, keepdims=True)) + z.max(-1, keepdims=True))
        if self.decimals is not None: z = np.round(z, self.decimals)
        return z

def svd_attack(Q, d=None):
    """Q: (n, V) logprobs or raw logits. Returns What (V,d), singular values."""
    Q = Q.T                                           # (V,n)
    P = np.eye(Q.shape[0]) - np.ones((Q.shape[0], Q.shape[0]))/Q.shape[0]
    Qp = P @ Q
    U, s, _ = np.linalg.svd(Qp, full_matrices=False)
    if d is None:
        ratios = s[:-1] / np.maximum(s[1:], 1e-300)
        d = int(np.argmax(ratios[:Q.shape[0]//2])) + 1
    return U[:, :d] * s[:d], s, d

def align_metrics(What, E_true, project=True):
    """Least-squares alignment What ~= P E_true G. Returns rel-F err, max abs err, subspace angle."""
    E = E_true.copy()
    if project:
        P = np.eye(E.shape[0]) - np.ones((E.shape[0], E.shape[0]))/E.shape[0]
        E = P @ E
    G, *_ = np.linalg.lstsq(E, What, rcond=None)
    R = What - E @ G
    rel = np.linalg.norm(R) / np.linalg.norm(What)
    mx = np.max(np.abs(R)) / np.max(np.abs(What))
    Ua, *_ = np.linalg.svd(What, full_matrices=False)
    Ub, *_ = np.linalg.svd(E, full_matrices=False)
    k = min(Ua.shape[1], Ub.shape[1])
    sv = np.linalg.svd(Ua[:, :k].T @ Ub[:, :k], compute_uv=False)
    ang = np.sqrt(max(0.0, 1 - sv.min()**2))
    return dict(rel=rel, maxabs=mx, subspace_sin=ang)

def rand_prompts(n, T, V, seed=1):
    return np.random.default_rng(seed).integers(0, V, (n, T))
