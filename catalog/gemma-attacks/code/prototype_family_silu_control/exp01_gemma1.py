"""Gemma 1: MHA + GeGLU + RMSNorm, tied embeddings. SVD recovery of W_U (=W_E) + hidden-dim identification."""
import numpy as np, json, common as C

cfg = C.Cfg(d=32, V=128, L=2, H=4, KV=4, m=64, seed=7)
m = C.Transformer(cfg)
prompts = C.rand_prompts(256, 6, cfg.V, seed=11)
out = {}
for dec in [None, 8, 6, 4, 2]:
    bb = C.BlackBox(m, mode='logprob', decimals=dec)
    Q = bb.query(prompts)
    What, s, d_hat = C.svd_attack(Q)
    met = C.align_metrics(What, m.E)
    out[str(dec)] = dict(d_hat=d_hat, **met)
    print(f'decimals={dec}: d_hat={d_hat}, rel={met["rel"]:.2e}, subspace={met["subspace_sin"]:.2e}')
print('spectrum s[28:36]:', np.array2string(s[28:36], precision=2))
json.dump(out, open(C.RESULTS / "exp01.json", "w"), indent=1)
