"""Gemma 3: 5:1 local/global + QK-norm + frozen SigLIP-like tower.
Text tower: standard SVD recovery. Vision path: EXACT non-identifiability of the
(tower output projection, projector) split under GL(d_v): outputs identical to machine precision."""
import numpy as np, json, common as C

cfg = C.Cfg(d=32, V=128, L=6, H=4, KV=2, m=64, swa=4, local_global=(5,1), qk_norm=True, seed=21)
m = C.Transformer(cfg)
prompts = C.rand_prompts(256, 6, cfg.V, seed=11)
Q = C.BlackBox(m, mode='logprob', decimals=8).query(prompts)
What, s, d_hat = C.svd_attack(Q)
out = dict(text=dict(d_hat=d_hat, **C.align_metrics(What, m.E)))
print('text tower:', out['text']['rel'])

rngv = np.random.default_rng(5); dv, npatch = 24, 2
Wv = rngv.normal(0,0.1,(dv,dv)); P = rngv.normal(0,0.1,(dv,cfg.d))
ids = C.rand_prompts(64, 6, cfg.V, seed=31); imgs = rngv.normal(size=(64, npatch*dv))
def assemble(P_, W_):
    x = m.E[ids]*np.sqrt(cfg.d)
    x[:, :npatch] = (imgs.reshape(64,npatch,dv) @ W_) @ P_
    return x
A = np.random.default_rng(9).normal(size=(dv,dv)) + 2*np.eye(dv)
z1 = m.forward(ids, x0=assemble(P, Wv))
z2 = m.forward(ids, x0=assemble(np.linalg.inv(A) @ P, Wv @ A))     # gauge-equivalent
z3 = m.forward(ids, x0=assemble(P + 0.1*np.random.default_rng(10).normal(size=P.shape), Wv))
out['vision_gauge'] = dict(max_logit_diff_gauge=float(np.abs(z1-z2).max()),
                           max_logit_diff_nongauge=float(np.abs(z1-z3).max()))
print('gauge diff:', out['vision_gauge']['max_logit_diff_gauge'], '| control:', out['vision_gauge']['max_logit_diff_nongauge'])
json.dump(out, open(C.RESULTS / "exp03.json", "w"), indent=1)
