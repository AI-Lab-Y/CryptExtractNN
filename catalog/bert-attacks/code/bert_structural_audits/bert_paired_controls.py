"""Matched forward comparisons for the local randomly initialized pre-LN BERT fixture."""

from copy import deepcopy
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from audit_support import ROOT, load_model_module
from cases_mlm import _masked_case


SOURCE = "method_summary/BERT/bert_extraction_repro/bert_core.py"
SEEDS = (7, 19, 37)
PROMPTS = ((2, 3, 1, 5), (2, 9, 1, 5), (7, 3, 1, 5))
BLOCKS = np.array([0, 0, 0, 1])
TOL = 1e-12


@dataclass
class MaskedFixture:
    encoder: object
    activation: object
    word: np.ndarray
    position: np.ndarray
    dense: np.ndarray
    dense_bias: np.ndarray
    gain: np.ndarray
    beta: np.ndarray
    decoder: np.ndarray
    vocab_bias: np.ndarray

    def forward(self, ids, blocks=None):
        ids = np.asarray(ids)
        if (ids.shape != (4,) or ids.dtype.kind not in "iu" or ids[2] != 1
                or np.any(ids < 0) or np.any(ids >= len(self.word))):
            raise ValueError("Expected four toy token IDs, with MASK at index 2.")
        states = self.encoder((self.word[ids] + self.position[:4]).T, segments=blocks)
        pre_norm = self.activation(self.dense @ states[:, 2] + self.dense_bias)
        centered = pre_norm - pre_norm.mean()
        y = self.gain * centered / np.sqrt(np.mean(centered**2) + 1e-5) + self.beta
        return self.decoder @ y + self.vocab_bias


def log_probs(z):
    shifted = z - z.max()
    return shifted - np.log(np.exp(shifted).sum())


def compare(z, ref):
    lp, ref_lp = log_probs(z), log_probs(ref)
    delta = z - ref
    metrics = dict(max_abs_logits=float(np.abs(delta).max()),
                   max_abs_logprobs=float(np.abs(lp - ref_lp).max()),
                   tv=float(0.5 * np.abs(np.exp(lp) - np.exp(ref_lp)).sum()),
                   max_abs_relative_logits=float(np.abs(delta - delta.mean()).max()))
    if not all(np.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite forward output.")
    return metrics


def make_base(core, seed):
    # Same initialization and readout as cases_mlm.py; keep the parts accessible to
    # the owner so each paired change can be explicitly limited to its named arrays.
    d = 12
    encoder = core.PreLNBert(d=d, L=2, Hl=3, dff=24, seed=seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 111]))
    word = rng.normal(0, 0.35, (32, d))
    return MaskedFixture(encoder, core.gelu, word, rng.normal(0, 0.08, (16, d)),
                         rng.normal(0, 1 / np.sqrt(d), (d, d)), rng.normal(0, 0.1, d),
                         rng.uniform(0.8, 1.2, d), rng.normal(0, 0.1, d), word,
                         rng.normal(0, 0.1, 32))


def run_seed(core, seed):
    base = make_base(core, seed)
    prior = _masked_case("bert", seed)
    beta_step = np.zeros(12)
    beta_step[0] = 0.125
    moved_beta = replace(base, beta=base.beta + beta_step)
    compensated = replace(moved_beta, vocab_bias=base.vocab_bias - base.decoder @ beta_step)

    # One owner-side change redistributes a fixed vector between two input tables.
    transfer = np.zeros(12)
    transfer[:2] = [0.125, -0.0625]
    moved_word = base.word + transfer
    untied_transfer = replace(base, word=moved_word, position=base.position - transfer,
                              decoder=base.decoder.copy())
    tied_transfer = replace(untied_transfer, decoder=moved_word)

    key_bias = deepcopy(base.encoder)
    key_bias.layers[0]["bk"][0, 0] += 0.25
    value_bias = deepcopy(base.encoder)
    value_bias.layers[0]["bv"][0, 0] += 0.25
    changed_key = replace(base, encoder=key_bias)
    changed_value = replace(base, encoder=value_bias)
    final_ffn_bias = deepcopy(base.encoder)
    final_ffn_bias.layers[-1]["b2"] += 0.125
    shifted_ffn = replace(base, encoder=final_ffn_bias)

    checks = {}
    for p in PROMPTS:
        ref = base.forward(p)
        if not np.array_equal(ref, prior["scores"](np.asarray(p))):
            raise AssertionError("Baseline differs from the previously audited fixture.")
        changed_right = (*p[:3], 8)
        deltas = {
            "right_neighbor_bidirectional": compare(base.forward(changed_right), ref),
            "right_neighbor_blocked": compare(base.forward(changed_right, BLOCKS), base.forward(p, BLOCKS)),
            "mlm_beta_only": compare(moved_beta.forward(p), ref),
            "mlm_beta_and_decoder_bias": compare(compensated.forward(p), ref),
            "word_position_transfer_untied": compare(untied_transfer.forward(p), ref),
            "word_position_transfer_tied": compare(tied_transfer.forward(p), ref),
            "first_head_key_bias": compare(changed_key.forward(p), ref),
            "first_head_value_bias": compare(changed_value.forward(p), ref),
            "last_encoder_ffn_uniform_bias": compare(shifted_ffn.forward(p), ref),
        }
        for name, metrics in deltas.items():
            if name in {"right_neighbor_bidirectional", "mlm_beta_only", "first_head_value_bias",
                        "last_encoder_ffn_uniform_bias"}:
                ok = metrics["tv"] > TOL
            elif name == "word_position_transfer_tied":
                ok = (metrics["max_abs_logits"] > TOL and
                      max(metrics["max_abs_logprobs"], metrics["max_abs_relative_logits"]) < TOL)
            else:
                ok = max(metrics.values()) < TOL
            if not ok:
                raise AssertionError(f"Unexpected result for {name}, seed {seed}, input {p}: {metrics}")
            checks.setdefault(name, []).append(metrics)
    return dict(seed=seed, checks=checks)


def main():
    source = load_model_module("audit_preln_bert", ROOT / SOURCE)
    runs = [run_seed(source, seed) for seed in SEEDS]
    ranges = {}
    for name in runs[0]["checks"]:
        points = [metrics for run in runs for metrics in run["checks"][name]]
        ranges[name] = {key: [min(p[key] for p in points), max(p[key] for p in points)]
                        for key in points[0]}
    record = dict(
        encoder_source=SOURCE, dtype="float64", numpy=np.__version__, tolerance=TOL,
        config=dict(width=12, layers=2, attention_heads=3, head_width=4, ffn=24, vocab=32,
                    norm="pre-LN encoder, no embedding LayerNorm or token-type embeddings",
                    position_table="16 random absolute-position rows", mlm="dense, GELU, affine LN, tied decoder, vocabulary bias"),
        prompts=PROMPTS, right_neighbor_substitution="index 3: token 5 to 8",
        readout="full vocabulary at MASK (ID 1), zero-based index 2",
        owner_block_control="block labels [0,0,0,1] at every attention layer; not token-type IDs",
        runs=runs, ranges_over_all_nine_pairs=ranges)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in ranges.items():
        print(name, json.dumps(row))


if __name__ == "__main__":
    main()
