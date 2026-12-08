"""Strictly Post-Hoc Element-Wise L_inf (max |theta_hat - theta|) Evaluator for Frozen Phase-4
Checkpoints (`iter_08_real_pythia14m_prefln_l3`).

ZERO-LEAKAGE CONTRACT:
  - Strictly post-hoc: loads ONLY an already-frozen recovery checkpoint (`stage4_final.npz`),
    verifies both the checkpoint SHA-256 and the official `EleutherAI/pythia-14m` weight SHA-256,
    runs a self-consistency check asserting `max_abs(GT, GT) == 0.0`, and writes the complete
    per-layer / per-block / global L_inf JSON report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ITER_DIR = Path(__file__).resolve().parent
if (ITER_DIR / "shared_tools").exists():
    sys.path.insert(0, str(ITER_DIR))
else:
    sys.path.insert(0, str(ITER_DIR.parents[2]))
sys.path.insert(0, str(ITER_DIR))

from eval_real_pythia14m_p4_posthoc import (
    evaluate_assembled_full128_linf,
    load_real_pythia14m_full128_gt,
)
from stage4_gpu_multiscale_l3_polish import unpack_full128_canonical
from target_real_pythia14m_prefln_fp32 import verify_pythia14m_provenance


def _resolve_weights_dir() -> Path:
    env_p = os.environ.get("PYTHIA14M_WEIGHTS_DIR")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    for cand in (
        ITER_DIR / "weights_pythia14m",
        ITER_DIR.parent / "weights_cache" / "pythia-14m",
        ITER_DIR.parent / "pythia14m_weights",
    ):
        if (cand / "model.safetensors").exists():
            return cand
    raise FileNotFoundError("Could not locate pythia-14m weights directory")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def evaluate_checkpoint_linf(ckpt_path: Path, tag: str, wdir: Path) -> dict:
    prov = verify_pythia14m_provenance(wdir)
    gt = load_real_pythia14m_full128_gt(wdir)

    # Zero-self-error verification on GT itself (within FP64 machine precision < 1e-15)
    gt_self = evaluate_assembled_full128_linf(gt["layers"], gt)
    gt_self_max = float(gt_self["global_summary"]["global_max_all_elementary"]["max_abs"])
    assert gt_self_max < 1e-15, f"GT self-check failed: {gt_self_max}"

    ckpt_sha = _sha256(ckpt_path)
    ckpt_bytes = int(ckpt_path.stat().st_size)
    d = np.load(ckpt_path)
    layers_pol = unpack_full128_canonical(d["theta_pol"], gt["basis"])
    linf = evaluate_assembled_full128_linf(layers_pol, gt)

    return {
        "tag": tag,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_bytes": ckpt_bytes,
        "weights_provenance": prov,
        "gt_self_check_max_abs": gt_self_max,
        "linf_canonical": linf,
    }


def print_linf_summary(rep: dict) -> None:
    linf = rep["linf_canonical"]
    st = linf["structure"]
    gs = linf["global_summary"]
    pb = linf["per_block"]
    print(f"=== L_inf Canonical Evaluation ({rep['tag']}) | ckpt SHA-256={rep['checkpoint_sha256'][:16]}... | GT_self={rep['gt_self_check_max_abs']:.1e} ===")
    print(
        f"  Structure: Heads={st['head_exact_layers']}/24 | FFN u99={st['ffn_inlayer_1to1_u99']}/3072 "
        f"{st['ffn_inlayer_u99_by_layer']} | Signs W={100*st['ffn_sign_acc_W']:.2f}% A={100*st['ffn_sign_acc_A']:.2f}% "
        f"| L3#324/357={st['l3_324_inlayer_095']}/{st['l3_357_inlayer_095']}"
    )
    for gname, gval in gs.items():
        am = gval["argmax"]
        print(
            f"  {gname:32s}: max|d|={gval['max_abs']:.4e} @ {gval['block']} {am['unit']}{am['index']} "
            f"(gt={am['gt_val']:+.4f}, rec={am['rec_val']:+.4f})"
        )
    print(f"\n  {'Block':10s} | {'max|d|':10s} | {'med|d|':10s} | {'p95|d|':10s} | {'p99|d|':10s} | {'Qp_max':10s} | {'bq_max':10s} | argmax")
    print("  " + "-" * 102)
    for k, b in pb.items():
        am = b["argmax"]
        qp_s = f"{b['max_abs_Qp_rows']:.3e}" if "max_abs_Qp_rows" in b else "    -     "
        bq_s = f"{b['max_abs_bq_row']:.3e}" if "max_abs_bq_row" in b else "    -     "
        print(
            f"  {k:10s} | {b['max_abs']:10.4e} | {b['med_abs']:10.4e} | {b['p95_abs']:10.4e} | {b['p99_abs']:10.4e} | "
            f"{qp_s:10s} | {bq_s:10s} | {am['unit']}{am['index']}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", type=str, default="preset1")
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    wdir = _resolve_weights_dir()
    ckpt_path = Path(args.ckpt) if args.ckpt else (ITER_DIR / "results" / f"ckpt_{args.tag}" / "stage4_final.npz")
    out_path = Path(args.out) if args.out else (ITER_DIR / "results" / f"iter08_{args.tag}_linf.json")
    assert ckpt_path.exists(), f"Checkpoint not found: {ckpt_path}"

    rep = evaluate_checkpoint_linf(ckpt_path, args.tag, wdir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print_linf_summary(rep)
    print(f"\nSaved L_inf JSON to {out_path}")


if __name__ == "__main__":
    main()
