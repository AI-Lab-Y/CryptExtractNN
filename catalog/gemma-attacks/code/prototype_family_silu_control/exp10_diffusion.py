"""DiffusionGemma: bidirectional model, trajectory interface (T steps x L positions per query).
Efficiency: AR-style interface needs >= d+1 queries; trajectory interface succeeds with 2 queries.
Mask oracle: p(x_i | x_{-i}) depends on future tokens -> strictly stronger than AR next-token oracle."""
import numpy as np, json, common as C
RDIR = C.RESULTS
cfg = C.Cfg(d=32,V=64,L=2,H=4,KV=4,m=64,bidirectional=True,seed=121)
m = C.Transformer(cfg); MASK=cfg.V-1; Lseq,Tsteps = 12,8
rng = np.random.default_rng(123)
def logp(z): return z-(np.log(np.sum(np.exp(z-z.max(-1,keepdims=True)),-1,keepdims=True))+z.max(-1,keepdims=True))
def ar_query():
    ids = rng.integers(0,MASK,(1,Lseq))
    return np.round(logp(m.forward(ids))[:,-1,:],8)
def diff_query():
    out=[]; seq = rng.integers(0,MASK,(1,Lseq))
    for t in range(Tsteps):
        ids = seq.copy(); msk = rng.random(Lseq) < (1-t/Tsteps); ids[0,msk]=MASK
        out.append(np.round(logp(m.forward(ids))[0],8))
    return np.concatenate(out,0)
def eval_fixed(Q):
    if Q.shape[0] < 33: return None
    W,s,_ = C.svd_attack(Q,d=32); return C.align_metrics(W,m.E)
eff=[]
for nq in [2,4,8,16,32,64]:
    ma = eval_fixed(np.concatenate([ar_query() for _ in range(nq)],0))
    md = eval_fixed(np.concatenate([diff_query() for _ in range(nq)],0))
    eff.append(dict(nq=nq, ar=None if ma is None else ma, diff=md))
    print(nq, 'AR:', 'rank-insufficient' if ma is None else f'{ma["rel"]:.2e}', '| diffusion:', f'{md["rel"]:.2e}')
base = rng.integers(0,MASK,(1,Lseq))
def masked_cond(seq,pos):
    ids = seq.copy(); ids[0,pos]=MASK
    return np.exp(logp(m.forward(ids))[0,pos])
best=0
for pos in [3,5,7]:
    for k in range(6):
        s2 = base.copy(); s2[0,pos+1:]=rng.integers(0,MASK,Lseq-pos-1)
        best = max(best, 0.5*np.abs(masked_cond(base,pos)-masked_cond(s2,pos)).sum())
out = dict(efficiency=eff, mask_oracle_max_TV=float(best))
json.dump(out, open(RDIR / "exp10.json","w"), indent=1)
print('mask oracle max TV:', best)
