"""Gauge fixing via final-RMSNorm quadratic constraint.
All hidden states satisfy h^T h = d*rho^2 (rms is constant after final norm).
In recovered coordinates Hhat = G^{-1} h, so Hhat^T M Hhat = const with M = G^T G/(d rho^2).
Fit M by linear least squares (black-box), Cholesky -> G fixed up to orthogonal x scalar.
Result: Procrustes-aligned error drops from 2.23e-01 to 4.82e-07 (8-decimal raw logits)."""
import numpy as np, json, common as C
RDIR = C.RESULTS
cfg = C.Cfg(d=32,V=128,L=2,H=4,KV=4,m=64,seed=7)
m = C.Transformer(cfg)
Q = np.round(C.BlackBox(m,mode='logit').query(C.rand_prompts(1024,6,cfg.V,seed=201)),8)
U,s,_ = np.linalg.svd(Q.T, full_matrices=False)
Eh = U[:,:32]*s[:32]
Hh = (np.linalg.pinv(Eh) @ Q.T).T
d = 32; iu = np.triu_indices(d)
def qfeat(h):
    v = np.outer(h,h)[iu]; v[iu[0]!=iu[1]] *= 2.0; return v
F = np.array([qfeat(h) for h in Hh])
coef,*_ = np.linalg.lstsq(F, np.ones(len(F)), rcond=None)
M = np.zeros((d,d)); M[iu]=coef; M[(iu[1],iu[0])]=coef
L = np.linalg.cholesky(M)
Et = Eh @ np.linalg.inv(L).T
def procrustes_err(X,Y):
    U_,_,Vt_ = np.linalg.svd(Y.T@X); R = U_@Vt_
    XR = X@R.T; a = (Y*XR).sum()/(XR*XR).sum()
    return np.linalg.norm(a*XR-Y)/np.linalg.norm(Y)
out = dict(quad_fit_residual=float(np.linalg.norm(F@coef-1)/np.sqrt(len(F))),
           procrustes_before=float(procrustes_err(Eh,m.E)),
           procrustes_after=float(procrustes_err(Et,m.E)))
print(out); json.dump(out, open(RDIR / "exp11.json","w"), indent=1)


# ---- v2: the same gauge fixing after a logprob-only interface ----
# Only P@E is identifiable under logprobs: E -> E + 1 a^T is absorbed by softmax constants.
Qlp = C.BlackBox(m, mode='logprob', decimals=8).query(C.rand_prompts(1024,6,cfg.V,seed=201))
P = np.eye(cfg.V)-np.ones((cfg.V,cfg.V))/cfg.V
Qp = P@Qlp.T
Up,sp,_ = np.linalg.svd(Qp, full_matrices=False)
Ehp = Up[:,:d]*sp[:d]
Hhp = (np.linalg.pinv(Ehp)@Qp).T
Fp = np.array([qfeat(h) for h in Hhp])
coefp,*_ = np.linalg.lstsq(Fp,np.ones(len(Fp)),rcond=None)
Mp = np.zeros((d,d)); Mp[iu]=coefp; Mp[(iu[1],iu[0])]=coefp
Lp = np.linalg.cholesky(Mp)
Etp = Ehp@np.linalg.inv(Lp).T
out['logprob'] = dict(
    quad_fit_residual=float(np.linalg.norm(Fp@coefp-1)/np.sqrt(len(Fp))),
    procrustes_before=float(procrustes_err(Ehp,P@m.E)),
    procrustes_after=float(procrustes_err(Etp,P@m.E)))
print('logprob gauge:',out['logprob'])
json.dump(out, open(RDIR / "exp11.json","w"), indent=1)
