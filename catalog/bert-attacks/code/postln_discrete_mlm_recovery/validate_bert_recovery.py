"""Independent artifact checks and exact-symmetry controls for BERT experiments."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

from postln_bert_numpy import BertConfig, PostLNBertNumpy

ROOT = Path(__file__).resolve().parent
D = 12


def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def log_probs(z: np.ndarray) -> np.ndarray:
    shifted = z - np.max(z)
    return shifted - np.log(np.exp(shifted).sum())


def max_score_change(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


def structural_controls() -> dict:
    cfg = BertConfig(d=D, layers=2, heads=3, ffn=24, vocab=32, max_length=6, eps=1e-12)
    base = PostLNBertNumpy(cfg, 7)
    prompt = (2, 5, 1, 3, 9, 3)
    z0, aux0, _ = base.forward(prompt)
    controls = {}

    changed = copy.deepcopy(base)
    changed.layers[0]["bk"][0, 0] += 0.25
    controls["key_bias_invariance_max_abs"] = max_score_change(z0, changed.forward(prompt)[0])

    changed = copy.deepcopy(base)
    changed.layers[0]["bo"] += 0.125
    controls["postln_attention_common_bias_invariance_max_abs"] = max_score_change(
        z0, changed.forward(prompt)[0]
    )

    changed = copy.deepcopy(base)
    changed.layers[-1]["b2"] += 0.125
    controls["postln_ffn_common_bias_invariance_max_abs"] = max_score_change(
        z0, changed.forward(prompt)[0]
    )

    delta = np.zeros(D)
    delta[0], delta[1] = 0.125, -0.0625
    changed = copy.deepcopy(base)
    changed.mlm_beta += delta
    changed.vocab_bias -= changed.word @ delta
    controls["mlm_beta_vocab_bias_compensation_max_abs"] = max_score_change(
        z0, changed.forward(prompt)[0]
    )

    changed = copy.deepcopy(base)
    changed.position -= delta[None, :]
    changed.token_type += delta[None, :]
    controls["position_token_type_transfer_max_abs"] = max_score_change(z0, changed.forward(prompt)[0])

    changed = copy.deepcopy(base)
    changed.word += delta[None, :]
    changed.position -= delta[None, :]
    z1 = changed.forward(prompt)[0]
    difference = z1 - z0
    controls["tied_word_position_transfer_raw_max_abs"] = float(np.max(np.abs(difference)))
    controls["tied_word_position_transfer_centered_max_abs"] = float(
        np.max(np.abs(difference - np.mean(difference)))
    )
    controls["tied_word_position_transfer_logprob_max_abs"] = max_score_change(
        log_probs(z0), log_probs(z1)
    )

    changed = copy.deepcopy(base)
    changed.layers[-1]["beta2"] += delta
    changed.mlm_a -= changed.mlm_A @ delta
    z1, aux1, _ = changed.forward(prompt)
    controls["encoder_beta_mlm_compensation_max_abs"] = max_score_change(z0, z1)
    controls["encoder_beta_compensated_cls_change_max_abs"] = max_score_change(aux0, aux1)

    exact_zero_names = [
        "key_bias_invariance_max_abs",
        "postln_attention_common_bias_invariance_max_abs",
        "postln_ffn_common_bias_invariance_max_abs",
        "mlm_beta_vocab_bias_compensation_max_abs",
        "position_token_type_transfer_max_abs",
        "tied_word_position_transfer_centered_max_abs",
        "tied_word_position_transfer_logprob_max_abs",
        "encoder_beta_mlm_compensation_max_abs",
    ]
    for name in exact_zero_names:
        assert controls[name] < 1e-12, (name, controls[name])
    assert controls["tied_word_position_transfer_raw_max_abs"] > 1e-8
    assert controls["encoder_beta_compensated_cls_change_max_abs"] > 1e-8
    return controls


def main() -> None:
    with open(ROOT / "results.json", encoding="utf-8") as f:
        result = json.load(f)
    artifacts = np.load(ROOT / "recovered_artifacts.npz")
    heads = result["base_affine_mlm_head_recovery"]
    ffn = result["strong_condition_ffn_bias_update_recovery"]
    cls = result["strong_condition_extra_cls_encoder_beta_recovery"]
    assert len(heads) == len(ffn) == len(cls) == 3

    for row in heads:
        seed = row["seed"]
        b_hat = artifacts[f"B_hat_seed{seed}"]
        b_true = artifacts[f"B_true_seed{seed}"]
        assert b_hat.shape == b_true.shape == (32, 11)
        assert np.isfinite(b_hat).all() and np.isfinite(b_true).all()
        g = np.linalg.lstsq(b_true, b_hat, rcond=None)[0]
        recomputed = rel_err(b_hat, b_true @ g)
        assert abs(recomputed - row["fused_affine_head_aligned_rel_err"]) < 1e-18
        assert row["estimated_centered_rank_threshold_1e-10"] == 11
        assert row["estimated_raw_rank_threshold_1e-10"] == 12
        offset_hat = artifacts[f"affine_offset_recovered_seed{seed}"]
        offset_true = artifacts[f"affine_offset_true_seed{seed}"]
        q, _ = np.linalg.qr(b_true, mode="reduced")
        projector = np.eye(32) - q @ q.T
        offset_error = np.linalg.norm(projector @ (offset_hat - offset_true)) / max(
            np.linalg.norm(projector @ offset_true), 1e-300
        )
        assert abs(offset_error - row["affine_offset_orthogonal_rel_err"]) < 1e-18

    for row in ffn:
        seed = row["seed"]
        recovered = artifacts[f"ffn_centered_update_recovered_seed{seed}"]
        truth = artifacts[f"ffn_centered_update_true_seed{seed}"]
        assert recovered.shape == truth.shape == (D,)
        assert np.isfinite(recovered).all() and np.isfinite(truth).all()
        recomputed = rel_err(recovered, truth)
        assert abs(recomputed - row["centered_update_rel_err"]) < 1e-18
        assert row["success"]

    for row in cls:
        seed = row["seed"]
        recovered = artifacts[f"encoder_beta_update_recovered_seed{seed}"]
        truth = artifacts[f"encoder_beta_update_true_seed{seed}"]
        assert recovered.shape == truth.shape == (D,)
        assert np.isfinite(recovered).all() and np.isfinite(truth).all()
        recomputed = rel_err(recovered, truth)
        assert abs(recomputed - row["encoder_beta_update_rel_err"]) < 1e-18
        assert row["success"]
        assert row["mlm_invariance_max_abs"] < 1e-12

    controls = structural_controls()
    with open(ROOT / "structural_controls.json", "w", encoding="utf-8") as f:
        json.dump(controls, f, indent=2, allow_nan=False)
    print("PASS: 3 affine-head, 3 FFN-update, and 3 CLS-assisted recovery runs")
    print("PASS: saved arrays, shapes, post-hoc errors, and structural symmetry controls")
    print(json.dumps(controls, indent=2))


if __name__ == "__main__":
    main()
