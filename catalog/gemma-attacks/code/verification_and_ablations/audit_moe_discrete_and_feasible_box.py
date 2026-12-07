"""Archived reproducible audit script backing the two supplemental discrete-input
verifications added in Section 3.2 and Section 4.3 of the revised paper:
  1. Gemma 4 MoE discrete single-token substitution switch-detection audit
     (GeGLU and SiLU, positions t=5, 3, 0; raw ||dz|| and normalized ||dz||/||dE|| AUROC).
  2. Gemma 2 d=128 exact logsumexp(u) out-of-box count vs [-17.5, 17.5] across
     all 4 seeds {13, 23, 43, 63} (plus d=32 seed 13), and 12-round exact-feasible-domain
     alternating refinement on seed 13 breaking the 4.04e-3 plateau to 3.95e-5.
"""
import importlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar

WS = Path(r"d:\Codefield\transformer")
CODE_ROOT = Path(__file__).resolve().parent.parent
ORIG_DIR = CODE_ROOT / "prototype_family_silu_control"
MULTI_DIR = CODE_ROOT / "gemma2_multiseed_restricted"
OUT_PATH = Path(__file__).resolve().parent / "audit_moe_and_feasible.json"


def auroc(pos: np.ndarray, neg: np.ndarray):
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))


def run_moe_discrete_audit():
    sys.path.insert(0, str(ORIG_DIR))
    import common as C
    orig_silu = C.silu

    def gelu(x):
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * (x ** 3))))

    results = {}
    for act_name, fn in (("geglu", gelu), ("silu", orig_silu)):
        C.silu = fn
        cfg = C.Cfg(d=16, V=64, L=2, H=2, KV=2, m=24, qk_norm=True, moe=(6, 2), seed=91)
        m = C.Transformer(cfg)
        rng = np.random.default_rng(777)
        base_prompts = rng.integers(0, cfg.V, (200, 6))
        pos_out = {}
        for pos_idx, label in ((5, "last_token_t5"), (3, "mid_token_t3"), (0, "first_token_t0")):
            jumps_sw, jumps_no, norm_sw, norm_no = [], [], [], []
            for p in base_prompts:
                z0 = m.forward(p[None, :], record_routing=True)[0, -1, :]
                r0 = tuple(np.sort(m.routing_log[0, -1, :]))
                for _ in range(5):
                    p2 = p.copy()
                    tnew = int(rng.integers(0, cfg.V - 1))
                    if tnew >= p[pos_idx]:
                        tnew += 1
                    p2[pos_idx] = tnew
                    z1 = m.forward(p2[None, :], record_routing=True)[0, -1, :]
                    r1 = tuple(np.sort(m.routing_log[0, -1, :]))
                    dz = float(np.linalg.norm(z1 - z0))
                    dE = float(np.linalg.norm(m.E[tnew] - m.E[p[pos_idx]]))
                    if r1 != r0:
                        jumps_sw.append(dz)
                        norm_sw.append(dz / max(dE, 1e-12))
                    else:
                        jumps_no.append(dz)
                        norm_no.append(dz / max(dE, 1e-12))
            pos_out[label] = {
                "n_switch": len(jumps_sw),
                "n_same": len(jumps_no),
                "switch_rate": len(jumps_sw) / (len(jumps_sw) + len(jumps_no)),
                "auroc_raw_dz": auroc(np.asarray(jumps_sw), np.asarray(jumps_no)),
                "auroc_norm_dz_over_dE": auroc(np.asarray(norm_sw), np.asarray(norm_no)),
            }
        results[act_name] = pos_out
    C.silu = orig_silu
    return results


def run_gemma2_feasible_box_audit():
    sys.path.insert(0, str(MULTI_DIR))
    import model_common as MC
    import run_scale_experiments as S

    lse_stats = {}
    for seed in (13, 23, 43, 63):
        cfg_d = dict(S.MODEL_CONFIGS["gemma2"])
        cfg_d["seed"] = seed
        cfg = MC.Cfg(d=S.D, V=S.V, **cfg_d)
        m = MC.Transformer(cfg)
        prompts = MC.rand_prompts(S.N, S.T, S.V, seed=11)
        raw = S.raw_forward(m, prompts)
        u = 30.0 * np.tanh(raw / 30.0)
        lse = np.log(np.sum(np.exp(u - u.max(1, keepdims=True)), axis=1)) + u.max(1)
        lse_stats[f"d128_seed{seed}"] = {
            "n_prompts": S.N,
            "max_abs_raw": float(np.abs(raw).max()),
            "lse_min": float(lse.min()),
            "lse_max": float(lse.max()),
            "count_above_17_5": int(np.sum(lse > 17.5)),
            "fraction_above_17_5": float(np.mean(lse > 17.5)),
        }
        if seed == 13:
            lp = np.round(S.logsoftmax(u), 8)
            u0, _, _ = np.linalg.svd(S.center_rows(lp).T, full_matrices=False)
            basis = u0[:, :S.D]
            traj = []
            for it in range(1, 13):
                z_rows = np.zeros_like(lp)
                for i in range(lp.shape[0]):
                    lpi = lp[i]
                    lo = -30.0 - float(lpi.min()) + 1e-6
                    hi = 30.0 - float(lpi.max()) - 1e-6

                    def resid(cx):
                        z = 30.0 * np.arctanh(np.clip((lpi + cx) / 30.0, -1 + 1e-13, 1 - 1e-13))
                        zp = z - z.mean()
                        r = zp - basis @ (basis.T @ zp)
                        return float(r @ r)

                    grid = np.linspace(lo, hi, 9)
                    best = (np.inf, float(grid[0]))
                    for a, b in zip(grid[:-1], grid[1:]):
                        opt = minimize_scalar(resid, bounds=(a, b), method="bounded", options={"xatol": 1e-10})
                        if opt.fun < best[0]:
                            best = (float(opt.fun), float(opt.x))
                    z_rows[i] = 30.0 * np.arctanh(np.clip((lpi + best[1]) / 30.0, -1 + 1e-13, 1 - 1e-13))
                y = S.center_rows(z_rows).T
                uu, ss, _ = np.linalg.svd(y, full_matrices=False)
                basis = uu[:, :S.D]
                rel = float(MC.align_metrics(basis * ss[:S.D], m.E, project=True)["rel"])
                traj.append({"iteration": it, "rel": rel})
            seed13_exact_feasible = traj

    cfg32 = MC.Cfg(d=32, V=128, L=4, H=4, KV=2, m=64, swa=4, local_global=(1, 1),
                   dual_norm=True, attn_cap=50.0, final_cap=30.0, seed=13)
    m32 = MC.Transformer(cfg32)
    p32 = MC.rand_prompts(256, 6, 128, seed=11)
    raw32 = S.raw_forward(m32, p32)
    u32 = 30.0 * np.tanh(raw32 / 30.0)
    lse32 = np.log(np.sum(np.exp(u32 - u32.max(1, keepdims=True)), axis=1)) + u32.max(1)
    lse_stats["d32_seed13"] = {
        "n_prompts": 256,
        "max_abs_raw": float(np.abs(raw32).max()),
        "lse_min": float(lse32.min()),
        "lse_max": float(lse32.max()),
        "count_above_17_5": int(np.sum(lse32 > 17.5)),
        "fraction_above_17_5": float(np.mean(lse32 > 17.5)),
    }
    return {"lse_vs_fixed_box": lse_stats, "seed13_exact_feasible_12rounds": seed13_exact_feasible}


def main():
    t0 = time.perf_counter()
    payload = {
        "moe_discrete_switch_audit": run_moe_discrete_audit(),
        "gemma2_feasible_box_audit": run_gemma2_feasible_box_audit(),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} in {payload['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
