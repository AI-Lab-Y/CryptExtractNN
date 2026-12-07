"""PaliGemma: Gemma 2 backbone + bidirectional prefix (first 2 positions). Inherits soft-capping handling."""
import numpy as np, json, common as C
RDIR = C.RESULTS
cfg = C.Cfg(d=32,V=128,L=4,H=4,KV=2,m=64,swa=4,local_global=(1,1),dual_norm=True,
            attn_cap=50.0,final_cap=30.0,prefix_bidir=2,seed=111)
m = C.Transformer(cfg)
Q = C.BlackBox(m,mode='logit',decimals=8).query(C.rand_prompts(256,6,cfg.V,seed=11))
Z = 30*np.arctanh(np.clip(Q/30,-1+1e-12,1-1e-12))
W,_,d_hat = C.svd_attack(Z)
out = dict(d_hat=d_hat, **C.align_metrics(W,m.E))
print(out); json.dump(out, open(RDIR / "exp09.json","w"), indent=1)
