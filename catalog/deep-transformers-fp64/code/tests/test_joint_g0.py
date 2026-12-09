"""Checks for the joint G0 refinement (Stage 2.5). Run: python tests/test_joint_g0.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.model import TransformerConfig, TransformerModelPy
from src.oracle import TransformerOracle, BlindedOracleProxy
from src.baseline.attention import RecoveredAttentionHeads
from src.baseline.ffn import RecoveredFFNUnits
from src.r1sp.joint_g0 import JointG0, _Batch, _sphere_tokens, refine_joint_g0


def setup(L=2, d=12, H=2, dh=6, df=24, seed=5):
    cfg = TransformerConfig.uniform(L, d, H, dh, df)
    M = TransformerModelPy.random(cfg, seed=seed)
    T = M.absorb_rmsnorm_gains()
    cat = lambda n: np.concatenate([getattr(l, n) for l in T.layers], axis=0)
    WQ, WK, WV, WO, g, u = [cat(n) for n in ("WQ", "WK", "WV", "WO", "Wgate", "Wup")]
    w = np.concatenate([l.Wdown for l in T.layers], axis=1)
    at = RecoveredAttentionHeads(WQ=WQ, WK=WK, WV=WV, WO=WO, M_OV=np.matmul(WO, WV),
                                 rope_theta=cfg.rope_theta.copy(), diagnostics={})
    ff = RecoveredFFNUnits(Wgate=g, Wup=u, Wdown=w, k_used=0, diagnostics={})
    return cfg, BlindedOracleProxy(TransformerOracle(M, prec_mode=0, num_threads=4)), at, ff


def main():
    cfg, orc, at, ff = setup()
    rng = np.random.default_rng(0)
    J = JointG0(at, ff, cfg.activation)
    X = _sphere_tokens(rng, 5, 7, cfg.d)
    b = _Batch(X, orc.eval_G0(X), cfg.rope_theta)
    th = J.pack(at.WQ, at.WK, at.WV, at.WO.transpose(0, 2, 1), ff.Wgate, ff.Wup, ff.Wdown.T)
    p = J.unpack(th)
    R, c = J.forward(p, b)
    ok = []
    ok.append(("true weights reproduce measured G0", np.abs(R).max(), 1e-9))
    dt, h = rng.normal(size=th.size), 1e-6
    fd = (J.residual(J.unpack(th + h * dt), b) - J.residual(J.unpack(th - h * dt), b)) / (2 * h)
    jv = J.jvp(p, J.unpack(dt), b, c)
    ok.append(("forward derivative matches finite difference", np.linalg.norm(fd - jv) / np.linalg.norm(jv), 1e-7))
    Z = rng.normal(size=R.shape)
    ok.append(("reverse derivative is the transpose", abs((Z * jv).sum() / (J.vjp(p, Z, b, c) @ dt) - 1), 1e-11))
    Gh = J.head_blocks(p, [b], [c], rng, 10 ** 9)
    v = rng.normal(size=(4, J.dh, J.d)); hd = [np.zeros((J.H, J.dh, J.d)) for _ in range(4)]
    for i in range(4): hd[i][1] = v[i]
    z3 = [np.zeros((J.m, J.d)) for _ in range(3)]
    jj = J.jvp(p, (*hd, *z3), b, c)
    ok.append(("head block equals the true Gram block", abs(v.ravel() @ Gh[1] @ v.ravel() / (jj ** 2).sum() - 1), 1e-10))
    # sampled head blocks are an unbiased estimate, so only a loose check applies
    Gf = J.ffn_blocks(p, [b], [c])
    f = rng.normal(size=(3, J.d)); zz = [np.zeros((J.m, J.d)) for _ in range(3)]
    for i in range(3): zz[i][3] = f[i]
    jj = J.jvp(p, (*[np.zeros((J.H, J.dh, J.d))] * 4, *zz), b, c)
    ok.append(("neuron block equals the true Gram block", abs(f.ravel() @ Gf[3] @ f.ravel() / (jj ** 2).sum() - 1), 1e-10))
    n = lambda a: a + 1e-4 * rng.normal(size=a.shape)
    a0 = RecoveredAttentionHeads(WQ=n(at.WQ), WK=n(at.WK), WV=n(at.WV), WO=n(at.WO), M_OV=None,
                                 rope_theta=cfg.rope_theta.copy(), diagnostics={})
    f0 = RecoveredFFNUnits(Wgate=n(ff.Wgate), Wup=n(ff.Wup), Wdown=n(ff.Wdown), k_used=0, diagnostics={})
    q0 = orc.query_count
    a1, f1, dg = refine_joint_g0(orc, a0, f0, cfg.activation)
    used = orc.query_count - q0
    ok.append(("every query is counted", abs(used - dg["s25_queries"]), 0.5))
    ok.append(("start error 1e-4 falls: OV", np.abs(a1.M_OV - at.M_OV).max(), 1e-9))
    qk = lambda a: np.einsum("hki,hkj->hij", a.WQ, a.WK)
    ok.append(("start error 1e-4 falls: QK", np.abs(qk(a1) - qk(at)).max(), 1e-9))
    ok.append(("start error 1e-4 falls: gate", np.abs(f1.Wgate - ff.Wgate).max(), 1e-9))
    # a wrong start must be refused, and the inputs returned untouched
    wild = lambda a: rng.normal(size=a.shape)
    fw = RecoveredFFNUnits(Wgate=wild(ff.Wgate), Wup=wild(ff.Wup), Wdown=wild(ff.Wdown), k_used=0, diagnostics={})
    a2, f2, d2 = refine_joint_g0(orc, at, fw, cfg.activation)
    ok.append(("a wrong start is refused and inputs are kept", 0.0 if (not d2["s25_kept"] and a2 is at and f2 is fw) else 1.0, 0.5))
    # wide heads use the cheap preconditioner
    cfg3, orc3, at3, ff3 = setup(L=2, d=32, H=2, dh=16, df=40, seed=6)
    a0 = RecoveredAttentionHeads(WQ=n(at3.WQ), WK=n(at3.WK), WV=n(at3.WV), WO=n(at3.WO), M_OV=None,
                                 rope_theta=cfg3.rope_theta.copy(), diagnostics={})
    f0 = RecoveredFFNUnits(Wgate=n(ff3.Wgate), Wup=n(ff3.Wup), Wdown=n(ff3.Wdown), k_used=0, diagnostics={})
    a3, f3, d3 = refine_joint_g0(orc3, a0, f0, cfg3.activation)
    print(f"     wide model: kept={d3['s25_kept']} time={d3['s25_time_s']}s rms {d3['s25_rms'][0]:.1e} -> {d3['s25_rms'][-1]:.1e}")
    ok.append(("wide heads: start error 1e-4 falls: OV", np.abs(a3.M_OV - at3.M_OV).max(), 1e-7))
    ok.append(("wide heads: start error 1e-4 falls: gate", np.abs(f3.Wgate - ff3.Wgate).max(), 1e-7))
    bad = 0
    for name, val, lim in ok:
        good = val <= lim; bad += not good
        print(f"[{'PASS' if good else 'FAIL'}] {name}: {val:.2e} (limit {lim:.0e})")
    sys.exit(bad)


if __name__ == "__main__":
    main()
