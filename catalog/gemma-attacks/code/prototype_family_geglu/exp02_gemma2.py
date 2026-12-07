"""Gemma 2: GQA + 1:1 SWA/global + dual RMSNorm + attn/final soft-capping.
A: raw capped logits -> artanh inverse -> SVD (exact).
B: logprob interface, naive SVD (degraded).
C: logprob interface + alternating per-query constant / subspace refinement.
D: conditioning kappa = cosh^2(z/c), error vs logit magnitude."""
import numpy as np, json, common as C
from scipy.optimize import minimize_scalar

cfg = C.Cfg(d=32, V=128, L=4, H=4, KV=2, m=64, swa=4, local_global=(1,1),
            dual_norm=True, attn_cap=50.0, final_cap=30.0, seed=13)
m = C.Transformer(cfg); cap = cfg.final_cap
prompts = C.rand_prompts(256, 6, cfg.V, seed=11)
out = {}

bb = C.BlackBox(m, mode='logit', decimals=8)
Q = bb.query(prompts)
Z = cap * np.arctanh(np.clip(Q/cap, -1+1e-12, 1-1e-12))
What, s, d_hat = C.svd_attack(Z)
out['raw_logits_inverse'] = dict(d_hat=d_hat, **C.align_metrics(What, m.E))
print('A raw+inverse:', out['raw_logits_inverse']['rel'])

bb = C.BlackBox(m, mode='logprob', decimals=8)
Qlp = bb.query(prompts)
Wb, _, db = C.svd_attack(Qlp)
out['logprob_naive'] = dict(d_hat=db, **C.align_metrics(Wb, m.E))
print('B logprob naive:', out['logprob_naive']['rel'])

def alternating(Qlp, d, cap, iters=4):
    U0, _, _ = np.linalg.svd((Qlp-Qlp.mean(0)).T, full_matrices=False)
    Us = U0[:, :d]; hist=[]
    for it in range(iters):
        Z = np.zeros_like(Qlp)
        for i in range(Qlp.shape[0]):
            lp = Qlp[i]
            def resid(cx):
                z = cap*np.arctanh(np.clip((lp+cx)/cap, -1+1e-12, 1-1e-12))
                r = z - Us @ (Us.T @ z); return r @ r
            opt = minimize_scalar(resid, bounds=(-80,80), method='bounded', options={'xatol':1e-12})
            Z[i] = cap*np.arctanh(np.clip((lp+opt.x)/cap, -1+1e-12, 1-1e-12))
        P = np.eye(Qlp.shape[1]) - np.ones((Qlp.shape[1],Qlp.shape[1]))/Qlp.shape[1]
        U, s, _ = np.linalg.svd(P @ Z.T, full_matrices=False); Us = U[:, :d]
        hist.append(C.align_metrics(Us*s[:d], m.E)['rel'])
    return Us*s[:d], hist
Wc, hist = alternating(Qlp, 32, cap)
out['logprob_alternating'] = dict(rel=hist[-1], trajectory=hist)
print('C alternating trajectory:', ['%.2e'%h for h in hist])

rng = np.random.default_rng(3)
H = rng.normal(size=(256,32)); H /= np.linalg.norm(H,axis=1,keepdims=True)
cond = []
for zmax in [30, 60, 90, 120]:
    Zf = H @ m.E.T; Zf = Zf/np.abs(Zf).max()*zmax
    L = np.round(cap*np.tanh(Zf/cap), 8)
    Zr = cap*np.arctanh(np.clip(L/cap, -1+1e-12, 1-1e-12))
    Wd, _, _ = C.svd_attack(Zr)
    cond.append(dict(zmax=zmax, kappa=float(np.cosh(zmax/cap)**2), rel=C.align_metrics(Wd,m.E)['rel']))
    print(f'D max|z|={zmax}: kappa={cond[-1]["kappa"]:.1f}, rel={cond[-1]["rel"]:.2e}')
out['conditioning'] = cond
json.dump(out, open(C.RESULTS / "exp02.json", "w"), indent=1)


# ---- v2 (follow-up): logprob+capping CLOSED ----
# residual must constrain Pm z in col(Pm E) (not z in col(Pm E)); multi-start avoids artanh saturation minima.
def alternating_v3(Qlp, d, cap, iters=12):
    Pm = np.eye(Qlp.shape[1]) - np.ones((Qlp.shape[1],Qlp.shape[1]))/Qlp.shape[1]
    U0, _, _ = np.linalg.svd(Pm @ Qlp.T, full_matrices=False)
    Us = U0[:, :d]; hist=[]
    for it in range(iters):
        Z = np.zeros_like(Qlp)
        for i in range(Qlp.shape[0]):
            lp = Qlp[i]
            def resid(cx):
                z = cap*np.arctanh(np.clip((lp+cx)/cap, -1+1e-12, 1-1e-12))
                zp = Pm @ z; r = zp - Us @ (Us.T @ zp); return r @ r
            best = (np.inf, 0.0)
            for xs in np.linspace(-15,15,13):
                opt = minimize_scalar(resid, bounds=(xs-2.5,xs+2.5), method='bounded', options={'xatol':1e-12})
                if opt.fun < best[0]: best = (opt.fun, opt.x)
            Z[i] = cap*np.arctanh(np.clip((lp+best[1])/cap, -1+1e-12, 1-1e-12))
        U, s, _ = np.linalg.svd(Pm @ Z.T, full_matrices=False); Us = U[:, :d]
        hist.append(C.align_metrics(Us*s[:d], m.E)['rel'])
    return Us*s[:d], hist
Wv3, hist3 = alternating_v3(Qlp, 32, 30.0)
out['logprob_v3_closed'] = dict(rel=hist3[-1], trajectory=hist3)
print('v3 (closed):', ['%.2e'%h for h in hist3])
json.dump(out, open(C.RESULTS / "exp02.json", "w"), indent=1)
