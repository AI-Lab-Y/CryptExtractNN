"""Gemma 4 26B-A4B style MoE (6 experts, top-2) with continuous vision probe.
Pure-image single-position queries; path sweeps localise expert-switch points;
two-stage confirmation (left/right extrapolation gap); switching-surface normal via local ray offsets.
Negative control (discrete-token detection, AUC~0.5) is documented in the report."""
import numpy as np, json, common as C
RDIR = C.RESULTS
cfg = C.Cfg(d=16, V=64, L=2, H=2, KV=2, m=24, qk_norm=True, moe=(6,2), seed=91)
m = C.Transformer(cfg)
prompts = C.rand_prompts(256, 6, cfg.V, seed=11)
What, _, d_hat = C.svd_attack(C.BlackBox(m, mode='logprob', decimals=8).query(prompts))
out = dict(W_U=dict(d_hat=d_hat, **C.align_metrics(What, m.E)))

p_in = 12; Pm = np.random.default_rng(92).normal(0,0.2,(p_in,16))
ids_img = np.zeros((1,1),dtype=int)
def fwd(x, record=False):
    emb = np.zeros((1,1,16)); emb[0,0,:] = x @ Pm
    z = m.forward(ids_img, x0=emb, record_routing=record)
    return z[0,-1,:], (np.sort(m.routing_log.ravel()) if record else None)
ts = np.linspace(-3,3,1201)
rng = np.random.default_rng(94)

def sweep(x0, dr):
    pth = x0[None,:]+ts[:,None]*dr[None,:]
    zz = np.stack([fwd(x)[0] for x in pth])
    SS = np.stack([fwd(x,record=True)[1] for x in pth])
    st = np.where((SS[1:]!=SS[:-1]).any(1))[0]
    jp = np.linalg.norm(np.diff(zz,axis=0),axis=1)
    cd = np.where(jp > 4*np.median(jp))[0]
    dt = []
    for c in cd:
        if not dt or c-dt[-1] > 3: dt.append(c)
    conf = []
    for c in dt:
        if c < 5 or c+5 >= len(zz): continue
        Bl = np.polyfit(np.arange(4), zz[c-4:c],1); Br = np.polyfit(np.arange(4), zz[c+1:c+5],1)
        if np.linalg.norm(np.polyval(Bl,4.5)-np.polyval(Br,-0.5)) > 0.5*jp[c]: conf.append(c)
    return st, np.array(conf), pth, SS

tot = dict(true=0, hit=0, det=0, fp=0)
rng_stats = np.random.default_rng(200)
for k in range(5):
    st, dt, _, _ = sweep(rng_stats.normal(size=p_in)*2.0, rng_stats.normal(size=p_in)*3.0)
    tot['true'] += len(st); tot['det'] += len(dt)
    tot['hit'] += sum(any(abs(dt-s)<=3) for s in st)
    tot['fp'] += sum(not any(abs(s-d0)<=3 for s in st) for d0 in dt)
out['multipath'] = tot
print('multipath:', tot)

# deterministic replay of the validated path for normal recovery
rngp = np.random.default_rng(94)
_ = rngp.normal(size=p_in); _ = rngp.normal(size=p_in)      # consume first two draws
x0v, drv = rngp.normal(size=p_in)*2.0, rngp.normal(size=p_in)*3.0
pth = x0v[None,:]+ts[:,None]*drv[None,:]
SS = np.stack([fwd(x,record=True)[1] for x in pth])
st = np.where((SS[1:]!=SS[:-1]).any(1))[0]
i0 = int(st[1])                                             # isolated switch (538 in reference run)
x_star = pth[i0] + 0.5*(pth[i0+1]-pth[i0])
rays = []
rngn = np.random.default_rng(97)
for k in range(40):
    v = rngn.normal(size=p_in); v /= np.linalg.norm(v)
    ss = np.linspace(-0.08,0.08,81)
    zz = np.stack([fwd(x_star+s*v)[0] for s in ss])
    jj = np.linalg.norm(np.diff(zz,axis=0),axis=1); j0 = np.argmax(jj)
    if jj[j0] > 5*np.median(jj): rays.append(0.5*(ss[j0]+ss[j0+1])*v)
_,_,Vt = np.linalg.svd(np.array(rays)-np.mean(rays,0))
n_est = Vt[-1]
set_b, set_a = set(SS[i0]), set(SS[i0+1])
i_out, i_in = list(set_b-set_a)[0], list(set_a-set_b)[0]
Wr = m.layers[-1]['router']
def router_input(x):
    emb = np.zeros((1,1,16)); emb[0,0,:] = x @ Pm
    xx = emb
    for l, lay in enumerate(m.layers):
        a = C.rmsnorm(xx,lay['g1']); xx = xx + m.attn(a,lay,l)
        if l == len(m.layers)-1: return C.rmsnorm(xx,lay['g2'])[0,0,:]
        f = C.rmsnorm(xx,lay['g2']); xx = xx + m.ffn(f,lay)
wd = Wr[:,i_out]-Wr[:,i_in]; epsn=1e-5; g = np.zeros(p_in)
for j in range(p_in):
    e = np.zeros(p_in); e[j]=epsn
    g[j] = ((router_input(x_star+e)-router_input(x_star-e)) @ wd)/(2*epsn)
out['normal_cosine'] = float(abs(n_est@g)/np.linalg.norm(g))
print('normal |cos|:', out['normal_cosine'])
json.dump(out, open(RDIR / "exp07.json","w"), indent=1)
