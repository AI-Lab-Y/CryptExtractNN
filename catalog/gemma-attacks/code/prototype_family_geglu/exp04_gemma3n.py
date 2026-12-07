"""Gemma 3n: MatFormer nested FFN + PLE.
Differential attack big vs nested sub-model. Identity (exact): dz = beta*zS + alpha_B * E * outerFFN,
beta = per-query scalar from final-RMSNorm coupling. Closed-form beta elimination + alternating subspace.
Control: L=2 fully nested -> pollution (limitation)."""
import numpy as np, json, common as C
RDIR = C.RESULTS
prompts = C.rand_prompts(256, 5, 128, seed=41)

def run(L):
    cfg = C.Cfg(d=32, V=128, L=L, H=4, KV=4, m=40, mat_ms=32, ple=True, seed=33)
    m = C.Transformer(cfg)
    bB = C.BlackBox(m, mode='logprob', decimals=8); bS = C.BlackBox(m, mode='logprob', decimals=8, sub=True)
    QB, QS = bB.query(prompts), bS.query(prompts)
    return m, QB, QS

m, QB, QS = run(1)
What, _, d_hat = C.svd_attack(QB)
out = dict(W_U=dict(d_hat=d_hat, **C.align_metrics(What, m.E)))

def diff_attack(dQlp, QSlp, m_out, iters=30):
    n, V = dQlp.shape
    P = np.eye(V) - np.ones((V,V))/V
    dZp, ZSp = (P @ dQlp.T).T, (P @ QSlp.T).T
    U, s, _ = np.linalg.svd(dZp.T, full_matrices=False); U = U[:, :m_out]
    for it in range(iters):
        rdZ = dZp - (dZp @ U) @ U.T; rZS = ZSp - (ZSp @ U) @ U.T
        beta = (rdZ*rZS).sum(1)/np.maximum((rZS**2).sum(1),1e-30)
        Zc = dZp - beta[:,None]*ZSp
        U, s, _ = np.linalg.svd(Zc.T, full_matrices=False); U = U[:, :m_out]
    return U*s[:m_out], s

Eout = m.E @ m.layers[0]['W2'][32:, :].T
W_raw, _, _ = C.svd_attack(QB-QS, d=8)
out['diff_naive'] = C.align_metrics(W_raw, Eout)
Wc, sc = diff_attack(QB-QS, QS, 8)
out['diff_corrected'] = C.align_metrics(Wc, Eout)
out['spectrum_corrected'] = sc[:11].tolist()
print('L=1: naive', out['diff_naive']['rel'], '-> corrected', out['diff_corrected']['rel'])

m2, QB2, QS2 = run(2)
Eout2 = m2.E @ m2.layers[1]['W2'][32:, :].T
W2c, _ = diff_attack(QB2-QS2, QS2, 8)
out['diff_L2_control'] = C.align_metrics(W2c, Eout2)
print('L=2 fully nested control:', out['diff_L2_control']['rel'])
json.dump(out, open(RDIR / "exp04.json","w"), indent=1)


# ---- v2: exact multi-layer diagnosis and per-layer control ----
# Global big/sub nesting changes every layer. An early outer-FFN perturbation is propagated
# through query-dependent later-layer Jacobians, so its final residual derivative is generically
# full rank. Only a last-layer-only perturbation retains the low-rank + per-query scalar model.
def forward_outer(model, ids, scales):
    c=model.cfg; x=model.E[ids]*np.sqrt(c.d)
    for l,lay in enumerate(model.layers):
        if c.ple: x=x+lay['ple'][ids]
        a=C.rmsnorm(x,lay['g1']); a=model.attn(a,lay,l)
        if c.dual_norm: a=C.rmsnorm(a,lay['g3'])
        x=x+a; f=C.rmsnorm(x,lay['g2'])
        W1,W3,W2=lay['W1'],lay['W3'],lay['W2']
        inner=(C.gelu(f@W1[:,:c.mat_ms])*(f@W3[:,:c.mat_ms]))@W2[:c.mat_ms,:]
        outer=(C.gelu(f@W1[:,c.mat_ms:])*(f@W3[:,c.mat_ms:]))@W2[c.mat_ms:,:]
        ff=inner+scales[l]*outer
        if c.dual_norm: ff=C.rmsnorm(ff,lay['g4'])
        x=x+ff
    return C.rmsnorm(x,model.gf)@model.E.T

def residual_outer(model, ids, scales):
    c=model.cfg; x=model.E[ids]*np.sqrt(c.d)
    for l,lay in enumerate(model.layers):
        if c.ple: x=x+lay['ple'][ids]
        a=C.rmsnorm(x,lay['g1']); a=model.attn(a,lay,l); x=x+a
        f=C.rmsnorm(x,lay['g2']); W1,W3,W2=lay['W1'],lay['W3'],lay['W2']
        inner=(C.gelu(f@W1[:,:c.mat_ms])*(f@W3[:,:c.mat_ms]))@W2[:c.mat_ms,:]
        outer=(C.gelu(f@W1[:,c.mat_ms:])*(f@W3[:,c.mat_ms:]))@W2[c.mat_ms:,:]
        x=x+inner+scales[l]*outer
    return x

def logp_rows(z):
    mx=z.max(axis=-1,keepdims=True)
    return z-(np.log(np.sum(np.exp(z-mx),axis=-1,keepdims=True))+mx)

multi=[]
for L in [2,3,6]:
    cfgx=C.Cfg(d=32,V=128,L=L,H=4,KV=4,m=40,mat_ms=32,ple=True,seed=33)
    mx=C.Transformer(cfgx)
    z0=forward_outer(mx,prompts,[0.]*L)[:,-1,:]
    q0=np.round(logp_rows(z0),8)
    # Diagnostic control: only the last layer changes width. This isolates its outer block exactly.
    qlast=np.round(logp_rows(forward_outer(mx,prompts,[0.]*(L-1)+[1.])[:,-1,:]),8)
    wl,_=diff_attack(qlast-q0,q0,8)
    eout=mx.E@mx.layers[-1]['W2'][32:,:].T
    last_metrics=C.align_metrics(wl,eout)
    # Original threat model: every layer changes width simultaneously.
    qfull=np.round(logp_rows(forward_outer(mx,prompts,[1.]*L)[:,-1,:]),8)
    wf,_=diff_attack(qfull-q0,q0,8)
    full_metrics=C.align_metrics(wf,eout)
    # Evaluation-only propagation diagnostic: first-layer derivative at the inner-only model.
    ep=1e-5
    xa=residual_outer(mx,prompts,[0.]*L)[:,-1,:]
    xb=residual_outer(mx,prompts,[ep]+[0.]*(L-1))[:,-1,:]
    sv=np.linalg.svd((xb-xa)/ep,compute_uv=False)
    rec=dict(L=L,last_layer_only_control=last_metrics,fully_nested=full_metrics,
             early_propagated_singular_values=sv[:12].tolist(),
             early_tail_over_8th=float(sv[8]/sv[7]))
    multi.append(rec)
    print('multi L=',L,'last-only',last_metrics['rel'],'fully-nested',full_metrics['rel'],
          'early tail/8th',rec['early_tail_over_8th'])
out['multilayer_v2']=multi
out['multilayer_conclusion']=('Global nesting is not a low-rank last-layer observation: early outer channels '
    'are spread by query-dependent downstream Jacobians. Last-layer-only per-layer control succeeds at L=2/3/6, '
    'but is a diagnostic capability, not assumed by the original global big/sub interface.')
json.dump(out, open(RDIR / "exp04.json","w"), indent=1)
