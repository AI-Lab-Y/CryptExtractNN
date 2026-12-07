"""Gemma 4 E (PLE, no nesting) + int4-QAT lattice snapping.
With logits rounded to as few as 2 decimals, aligned recovery error << half lattice step
=> snapping to the quantisation grid gives EXACT (zero-error) recovery.
Alignment uses ground truth (principle validation); fixing G in a real attack is future work."""
import numpy as np, json, common as C
RDIR = C.RESULTS
cfg = C.Cfg(d=32, V=128, L=2, H=4, KV=2, m=64, ple=True, qk_norm=True, seed=51)
m = C.Transformer(cfg)
scale = np.abs(m.E).max()/7.0
mq = C.Transformer(cfg); mq.E = scale*np.round(m.E/scale)
prompts = C.rand_prompts(256, 6, cfg.V, seed=11)
out = {'scale': float(scale)}
for dec in [5,4,3,2]:
    Q = C.BlackBox(mq, mode='logit', decimals=dec).query(prompts)
    U, s, _ = np.linalg.svd(Q.T, full_matrices=False)
    W = U[:, :32]*s[:32]
    G, *_ = np.linalg.lstsq(mq.E, W, rcond=None)
    Wal = W @ np.linalg.inv(G)
    pre = float(np.abs(Wal-mq.E).max())
    match = float(np.mean(np.round(Wal/scale) == mq.E/scale))
    out[str(dec)] = dict(pre_snap_maxabs=pre, lattice_match=match,
                         post_snap_maxabs=float(np.abs(scale*np.round(Wal/scale)-mq.E).max()))
    print(f'dec={dec}: pre={pre:.2e}, match={match*100:.1f}%')
json.dump(out, open(RDIR / "exp05.json","w"), indent=1)
