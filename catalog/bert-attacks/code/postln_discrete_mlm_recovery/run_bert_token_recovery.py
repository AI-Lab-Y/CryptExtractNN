"""BERT discrete-token raw-score recovery experiments (NumPy/SciPy only).

A. Base interface: discrete IDs -> complete raw MLM logits at MASK. Recover
   the affine MLM variation head after its internal LayerNorm, without weights.
B. Strong conditions: exact frozen baseline/readout; only the last Post-LN
   FFN output bias changes. Recover its centered update using target MLM scores.
C. Strong dual-readout conditions: final encoder LN beta changes and the MLM
   dense bias exactly compensates it, so MLM is invariant. A frozen, known CLS
   sentence head is additionally exposed. Recover the full beta update from
   discrete IDs -> two raw CLS scores.

Target hidden states and target weights are never used by the recovery code.
Ground truth is accessed only when constructing owner-side targets and during
post-recovery evaluation. The exactly known baseline may be evaluated locally.
"""
from __future__ import annotations

import copy
import json
import os
import platform
import time
from pathlib import Path

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import least_squares

from postln_bert_numpy import BertConfig, PostLNBertNumpy, layer_norm

D = 12
VOCAB = 32
LENGTH = 6
MASK_INDEX = 2
SEEDS = (7, 19, 37)
CFG = BertConfig(d=D, layers=2, heads=3, ffn=24, vocab=VOCAB, max_length=LENGTH, eps=1e-12)


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def make_model(seed: int) -> PostLNBertNumpy:
    return PostLNBertNumpy(CFG, seed)


def make_prompts(seed: int, count: int) -> list[tuple[int, ...]]:
    rng = np.random.default_rng(seed)
    prompts = []
    for _ in range(count):
        left = int(rng.integers(4, VOCAB))
        right = int(rng.integers(4, VOCAB))
        prompts.append((2, left, 1, 3, right, 3))
    return prompts


class BertScoreOracle:
    """Expose discrete IDs -> full raw MLM scores and optional raw CLS scores."""

    def __init__(self, model: PostLNBertNumpy, include_cls: bool = False):
        self._model = model
        self.include_cls = include_cls
        self.n_queries = 0

    def query(self, ids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray | None]:
        if len(ids) != LENGTH or ids[MASK_INDEX] != 1:
            raise ValueError("expected a length-6 discrete prompt with MASK at index 2")
        self.n_queries += 1
        z, aux, _states_not_exposed = self._model.forward(ids, MASK_INDEX)
        return np.asarray(z, dtype=np.float64), (
            np.asarray(aux, dtype=np.float64) if self.include_cls else None
        )


def predict_mlm_from_prefinal(
    baseline: PostLNBertNumpy,
    pre_final_old: np.ndarray,
    centered_delta: np.ndarray,
) -> np.ndarray:
    """Predict MASK scores after a final-FFN-bias-only update."""
    layer = baseline.layers[-1]
    q = pre_final_old - np.mean(pre_final_old) + centered_delta
    h = layer_norm(q, layer["gamma2"], layer["beta2"], baseline.cfg.eps)
    return baseline.mlm_from_state(h)


def recover_affine_mlm_head(
    oracle: BertScoreOracle,
    prompts: list[tuple[int, ...]],
) -> dict:
    """Use no weights: centered discrete-prompt SVD gives B_hat=B G."""
    Z = np.stack([oracle.query(ids)[0] for ids in prompts])
    offset = np.mean(Z, axis=0)
    Z_centered = Z - offset[None, :]
    _, singular, Vt = np.linalg.svd(Z_centered, full_matrices=False)
    raw_singular = np.linalg.svd(Z, compute_uv=False)
    r = D - 1
    if Vt.shape[0] < r:
        raise ValueError("fewer observations than the centered readout width")
    V_r = Vt[:r, :].T
    B_hat = V_r * singular[:r][None, :]
    rank_est = int(np.count_nonzero(singular > singular[0] * 1e-10))
    raw_rank_est = int(np.count_nonzero(raw_singular > raw_singular[0] * 1e-10))
    return {
        "B_hat": B_hat,
        "V_r": V_r,
        "offset": offset,
        "singular": singular,
        "raw_singular": raw_singular,
        "rank_est": rank_est,
        "raw_rank_est": raw_rank_est,
        "Z_train": Z,
    }


def evaluate_affine_mlm_head(
    model: PostLNBertNumpy,
    oracle: BertScoreOracle,
    recovered: dict,
    heldout: list[tuple[int, ...]],
) -> dict:
    """Truth enters only here for post-hoc alignment and evaluation."""
    T = null_space(np.ones((1, D)))
    B_true = (model.word * model.mlm_gamma[None, :]) @ T
    c_true = model.word @ model.mlm_beta + model.vocab_bias
    B_hat = recovered["B_hat"]
    V_r = recovered["V_r"]

    G = np.linalg.lstsq(B_true, B_hat, rcond=None)[0]
    aligned_err = rel_err(B_hat, B_true @ G)
    Q, _ = np.linalg.qr(B_true, mode="reduced")
    orth_projector = np.eye(VOCAB) - Q @ Q.T
    offset_orth_error = orth_projector @ (recovered["offset"] - c_true)
    offset_orth_true = orth_projector @ c_true
    offset_orth_rel_err = float(
        np.linalg.norm(offset_orth_error) / max(np.linalg.norm(offset_orth_true), 1e-300)
    )

    Z_new = np.stack([oracle.query(ids)[0] for ids in heldout])
    Z_new_rec = recovered["offset"] + (
        (Z_new - recovered["offset"][None, :]) @ V_r
    ) @ V_r.T
    singular = recovered["singular"]
    return {
        "training_queries": len(recovered["Z_train"]),
        "evaluation_queries": len(heldout),
        "known_hidden_width": D,
        "centered_rank_upper_bound": D - 1,
        "estimated_centered_rank_threshold_1e-10": recovered["rank_est"],
        "estimated_raw_rank_threshold_1e-10": recovered["raw_rank_est"],
        "singular_value_d_minus_1": float(singular[D - 2]),
        "singular_value_d": float(singular[D - 1]),
        "centered_singular_gap_ratio": float(singular[D - 2] / singular[D - 1]),
        "fused_affine_head_aligned_rel_err": aligned_err,
        "affine_offset_orthogonal_rel_err": offset_orth_rel_err,
        "heldout_affine_projection_rel_err": rel_err(Z_new_rec, Z_new),
        "coordinate_alignment_cond_G": float(np.linalg.cond(G)),
        "scope_note": (
            "Recovery returns B_hat=B G and an affine offset modulo col(B); "
            "it does not separately recover E, MLM gamma/beta, or vocabulary bias."
        ),
    }


def recover_ffn_bias_update(
    oracle: BertScoreOracle,
    baseline: PostLNBertNumpy,
    prompts: list[tuple[int, ...]],
) -> dict:
    """Recover centered last-FFN bias delta from target raw MLM scores only."""
    T = null_space(np.ones((1, D)))
    pre_final = []
    for ids in prompts:
        _states, cache = baseline.encode(ids, return_cache=True)
        pre_final.append(cache[-1]["pre_final"][MASK_INDEX])
    target_Z = np.stack([oracle.query(ids)[0] for ids in prompts])

    def predict(p: np.ndarray) -> np.ndarray:
        delta = T @ p
        return np.stack([
            predict_mlm_from_prefinal(baseline, u, delta) for u in pre_final
        ])

    def residual(p: np.ndarray) -> np.ndarray:
        return (predict(p) - target_Z).ravel()

    initial = np.zeros(D - 1)
    solution = least_squares(
        residual,
        initial,
        method="lm",
        max_nfev=500,
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
    )
    return {
        "centered_delta": T @ solution.x,
        "target_Z": target_Z,
        "predicted_Z": predict(solution.x),
        "baseline_Z": predict(initial),
        "success": bool(solution.success),
        "status": int(solution.status),
        "message": str(solution.message),
        "nfev": int(solution.nfev),
        "optimality": float(solution.optimality),
    }


def evaluate_ffn_bias_update(
    baseline: PostLNBertNumpy,
    target: PostLNBertNumpy,
    recovered: dict,
    prompts: list[tuple[int, ...]],
) -> dict:
    delta_true = target.layers[-1]["b2"] - baseline.layers[-1]["b2"]
    centered_true = delta_true - np.mean(delta_true)
    centered_hat = recovered["centered_delta"]
    return {
        "queries": len(prompts),
        "success": recovered["success"],
        "optimizer_status": recovered["status"],
        "optimizer_message": recovered["message"],
        "optimizer_nfev": recovered["nfev"],
        "optimality": recovered["optimality"],
        "centered_update_rel_err": rel_err(centered_hat, centered_true),
        "centered_update_max_abs_err": float(np.max(np.abs(centered_hat - centered_true))),
        "true_update_mean": float(np.mean(delta_true)),
        "recovered_update_mean": float(np.mean(centered_hat)),
        "baseline_target_logit_rel_err": rel_err(recovered["baseline_Z"], recovered["target_Z"]),
        "recovered_target_logit_rel_err": rel_err(recovered["predicted_Z"], recovered["target_Z"]),
        "recovered_target_logit_max_abs_err": float(
            np.max(np.abs(recovered["predicted_Z"] - recovered["target_Z"]))
        ),
        "conditions": (
            "Exact frozen baseline and complete MLM readout; only last Post-LN FFN output bias "
            "changes; target access is discrete IDs -> full raw MASK logits. Common-mean update "
            "is strictly invisible and is not claimed to be recovered."
        ),
    }


def recover_encoder_beta_with_cls(
    oracle: BertScoreOracle,
    baseline: PostLNBertNumpy,
    prompts: list[tuple[int, ...]],
) -> dict:
    """Recover full final encoder LN beta update using the extra CLS head."""
    cls_old = [baseline.encode(ids)[0] for ids in prompts]
    target_mlm = []
    target_aux = []
    baseline_mlm = []
    for ids in prompts:
        z, aux = oracle.query(ids)
        target_mlm.append(z)
        target_aux.append(aux)
        baseline_mlm.append(baseline.forward(ids, MASK_INDEX)[0])
    target_aux_array = np.stack(target_aux)
    mlm_invariance = float(
        np.max(np.abs(np.stack(target_mlm) - np.stack(baseline_mlm)))
    )

    def predict(delta: np.ndarray) -> np.ndarray:
        return np.stack([baseline.cls_from_state(h + delta) for h in cls_old])

    def residual(delta: np.ndarray) -> np.ndarray:
        return (predict(delta) - target_aux_array).ravel()

    initial = np.zeros(D)
    solution = least_squares(
        residual,
        initial,
        method="lm",
        max_nfev=500,
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
    )
    return {
        "delta": solution.x,
        "target_aux": target_aux_array,
        "predicted_aux": predict(solution.x),
        "baseline_aux": predict(initial),
        "mlm_invariance_max_abs": mlm_invariance,
        "success": bool(solution.success),
        "status": int(solution.status),
        "message": str(solution.message),
        "nfev": int(solution.nfev),
        "optimality": float(solution.optimality),
    }


def evaluate_encoder_beta_with_cls(
    baseline: PostLNBertNumpy,
    target: PostLNBertNumpy,
    recovered: dict,
    prompts: list[tuple[int, ...]],
) -> dict:
    delta_true = target.layers[-1]["beta2"] - baseline.layers[-1]["beta2"]
    delta_hat = recovered["delta"]
    return {
        "queries_with_mlm_and_cls": len(prompts),
        "success": recovered["success"],
        "optimizer_status": recovered["status"],
        "optimizer_message": recovered["message"],
        "optimizer_nfev": recovered["nfev"],
        "optimality": recovered["optimality"],
        "mlm_invariance_max_abs": recovered["mlm_invariance_max_abs"],
        "encoder_beta_update_rel_err": rel_err(delta_hat, delta_true),
        "encoder_beta_update_max_abs_err": float(np.max(np.abs(delta_hat - delta_true))),
        "update_mean_component_abs_err": abs(float(np.mean(delta_hat - delta_true))),
        "baseline_target_cls_rel_err": rel_err(recovered["baseline_aux"], recovered["target_aux"]),
        "recovered_target_cls_rel_err": rel_err(recovered["predicted_aux"], recovered["target_aux"]),
        "conditions": (
            "Exact frozen baseline; final encoder LN beta changes and MLM dense bias exactly "
            "compensates it, leaving MLM invariant; frozen known pooler and two-class CLS head "
            "are additionally exposed as raw scores; only the final encoder LN beta is unknown."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    output_dir = Path(__file__).resolve().parent
    affine_results = []
    ffn_results = []
    cls_results = []
    artifacts: dict[str, np.ndarray] = {}

    for seed in SEEDS:
        # A: base MLM-only recovery.
        model = make_model(seed)
        oracle = BertScoreOracle(model)
        train = make_prompts(10000 + seed, 64)
        heldout = make_prompts(20000 + seed, 16)
        recovered_head = recover_affine_mlm_head(oracle, train)
        metrics = evaluate_affine_mlm_head(model, oracle, recovered_head, heldout)
        metrics.update({"seed": seed, "dtype": "FP64", "readout": "MASK index 2"})
        affine_results.append(metrics)
        artifacts[f"B_hat_seed{seed}"] = recovered_head["B_hat"]
        T = null_space(np.ones((1, D)))
        artifacts[f"B_true_seed{seed}"] = (model.word * model.mlm_gamma[None, :]) @ T
        artifacts[f"affine_offset_recovered_seed{seed}"] = recovered_head["offset"]
        artifacts[f"affine_offset_true_seed{seed}"] = model.word @ model.mlm_beta + model.vocab_bias
        print(
            f"[Affine MLM] seed={seed} centered_rank={metrics['estimated_centered_rank_threshold_1e-10']} "
            f"aligned={metrics['fused_affine_head_aligned_rel_err']:.3e} "
            f"heldout={metrics['heldout_affine_projection_rel_err']:.3e}",
            flush=True,
        )

        # B: target MLM-only internal encoder update recovery.
        baseline = make_model(seed)
        target = copy.deepcopy(baseline)
        delta_rng = np.random.default_rng(30000 + seed)
        delta_nominal = 0.06 * delta_rng.standard_normal(D) + 0.22
        target.layers[-1]["b2"] += delta_nominal
        target_oracle = BertScoreOracle(target)
        prompts = make_prompts(40000 + seed, 12)
        recovered_ffn = recover_ffn_bias_update(target_oracle, baseline, prompts)
        ffn_metrics = evaluate_ffn_bias_update(baseline, target, recovered_ffn, prompts)
        ffn_metrics.update({"seed": seed, "dtype": "FP64"})
        ffn_results.append(ffn_metrics)
        artifacts[f"ffn_centered_update_recovered_seed{seed}"] = recovered_ffn["centered_delta"]
        effective_delta = target.layers[-1]["b2"] - baseline.layers[-1]["b2"]
        artifacts[f"ffn_centered_update_true_seed{seed}"] = effective_delta - np.mean(effective_delta)
        print(
            f"[FFN bias] seed={seed} success={ffn_metrics['success']} "
            f"centered_rel={ffn_metrics['centered_update_rel_err']:.3e} "
            f"nfev={ffn_metrics['optimizer_nfev']}",
            flush=True,
        )

        # C: MLM-blind final encoder beta update, recovered through extra CLS raw scores.
        baseline = make_model(seed)
        target = copy.deepcopy(baseline)
        delta_rng = np.random.default_rng(50000 + seed)
        delta_nominal = 0.05 * delta_rng.standard_normal(D)
        target.layers[-1]["beta2"] += delta_nominal
        target.mlm_a -= target.mlm_A @ delta_nominal
        target_oracle = BertScoreOracle(target, include_cls=True)
        prompts = make_prompts(60000 + seed, 16)
        recovered_cls = recover_encoder_beta_with_cls(target_oracle, baseline, prompts)
        cls_metrics = evaluate_encoder_beta_with_cls(baseline, target, recovered_cls, prompts)
        cls_metrics.update({"seed": seed, "dtype": "FP64"})
        cls_results.append(cls_metrics)
        artifacts[f"encoder_beta_update_recovered_seed{seed}"] = recovered_cls["delta"]
        artifacts[f"encoder_beta_update_true_seed{seed}"] = (
            target.layers[-1]["beta2"] - baseline.layers[-1]["beta2"]
        )
        print(
            f"[CLS extra] seed={seed} success={cls_metrics['success']} "
            f"mlm_inv={cls_metrics['mlm_invariance_max_abs']:.3e} "
            f"beta_rel={cls_metrics['encoder_beta_update_rel_err']:.3e} "
            f"nfev={cls_metrics['optimizer_nfev']}",
            flush=True,
        )

    result = {
        "experiment": "bert_discrete_token_raw_score_recovery",
        "date": "2026-12-01",
        "new_runs": True,
        "model_config": {
            "L": 2,
            "d": D,
            "heads": 3,
            "head_width": CFG.head_width,
            "ffn_width": 24,
            "vocab_size": VOCAB,
            "sequence_length": LENGTH,
            "mask_index": MASK_INDEX,
            "norm": "original-BERT-style Post-LN, entry LayerNorm, affine MLM LayerNorm",
            "norm_eps": 1e-12,
            "activation": "exact erf GELU",
            "tie_word_embeddings": True,
            "dropout": 0,
            "dtype": "FP64",
        },
        "base_affine_mlm_head_recovery": affine_results,
        "strong_condition_ffn_bias_update_recovery": ffn_results,
        "strong_condition_extra_cls_encoder_beta_recovery": cls_results,
        "runtime_sec": time.perf_counter() - t0,
        "numpy_version": np.__version__,
        "platform": platform.platform(),
        "source_model": str(output_dir / "postln_bert_numpy.py"),
        "scope_note": (
            "A recovers an affine fused MLM representation under the base interface. B recovers "
            "only a centered internal bias update under an exact frozen-baseline model. C uses "
            "an explicitly extra CLS raw-score interface. None is a general token-only full-BERT "
            "extraction claim, and no continuous target-input interface is used."
        ),
    }
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    np.savez_compressed(output_dir / "recovered_artifacts.npz", **artifacts)
    print(f"Saved results to {output_dir}; elapsed={result['runtime_sec']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
