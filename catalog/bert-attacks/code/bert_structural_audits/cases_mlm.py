"""Synthetic masked-token readouts added to the local encoder backbones."""

import numpy as np

from audit_support import ROOT, load_model_module


def make_cases(seed):
    return [_masked_case(name, seed) for name in ("bert", "albert")]


def _masked_case(name, seed):
    d, layers, heads, intermediate, vocab = 12, 2, 3, 24, 32
    mask_position, max_length = 2, 16
    if name == "bert":
        source = "method_summary/BERT/bert_extraction_repro/bert_core.py"
        core = load_model_module("audit_preln_bert", ROOT / source)
        model = core.PreLNBert(d=d, L=layers, Hl=heads, dff=intermediate, seed=seed)
        embedding_width = d
        activate = core.gelu

        def encode(x):
            return model(x.T).T

        first = model.layers[0]
        ffn_up, ffn_bias, ffn_down = first["W1"], first["b1"], first["W2"]

    else:
        source = "method_summary/ALBERT/experiments/albert_model.py"
        core = load_model_module("audit_shared_albert", ROOT / source)
        embedding_width = 6
        model = core.ALBERTModel(E=embedding_width, d=d, L=layers, h=heads,
                                 m=intermediate, dtype=np.float64, seed=seed)
        activate = core.gelu_new
        encode = model.forward_entry
        ffn_up, ffn_bias, ffn_down = model.W1, model.b1, model.W2

    rng = np.random.default_rng(np.random.SeedSequence([seed, 111 if name == "bert" else 112]))
    table = rng.normal(0, 0.35, size=(vocab, embedding_width))
    positions = rng.normal(0, 0.08, size=(max_length, embedding_width))
    projection = rng.normal(0, 1 / np.sqrt(d), size=(embedding_width, d))
    projection_bias = rng.normal(0, 0.1, size=embedding_width)
    gamma = rng.uniform(0.8, 1.2, size=embedding_width)
    beta = rng.normal(0, 0.1, size=embedding_width)
    bias = rng.normal(0, 0.1, size=vocab)

    def feature(ids):
        if len(ids) > max_length or len(ids) <= mask_position or ids[mask_position] != 1:
            raise ValueError("This fixture predicts token ID 1 at the designated mask position.")
        x = table[ids] + positions[:len(ids)]
        hidden = encode(x)[mask_position]
        pre_norm = activate(projection @ hidden + projection_bias)
        centered = pre_norm - np.mean(pre_norm)
        return gamma * centered / np.sqrt(np.mean(centered ** 2) + 1e-5) + beta

    def scores(ids):
        return table @ feature(ids) + bias

    def reference(ids):
        return feature(ids), table, bias

    def swap_ffn_units():
        # One shared block for ALBERT; every use sees the same permutation.
        ffn_up[[0, 1]] = ffn_up[[1, 0]]
        ffn_bias[[0, 1]] = ffn_bias[[1, 0]]
        ffn_down[:, [0, 1]] = ffn_down[:, [1, 0]]

    config = dict(layers=layers, heads=heads, intermediate=intermediate, backbone_width=d,
                  embedding_width=embedding_width, readout_width=embedding_width,
                  shared_block=(name == "albert"), tied=True, vocab_bias=True,
                  fixture="synthetic discrete entry and dense-GELU-LayerNorm MLM head",
                  positional_embedding="synthetic learned absolute table (single segment)",
                  mask_token=1, mask_position_zero_based=mask_position, max_length=max_length)
    return dict(name=name, vocab=vocab, width=embedding_width, source=source,
                config=config, scores=scores, reference=reference, layernorm_gain=gamma,
                swap_ffn_units=swap_ffn_units)
