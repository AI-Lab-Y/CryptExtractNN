"""Owner-side forward controls on a randomly initialized BERT-style Post-LN encoder."""

from copy import deepcopy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


SEEDS = (7, 19, 37)
PAIRS = ((4, 5, 9), (7, 8, 10), (11, 6, 12))  # left word, two alternatives in sentence B
WIDTH, VOCAB, LENGTH = 12, 32, 6
TOL = 1e-11


def gelu_tanh(x):
    return F.gelu(x, approximate="tanh")


class ToyBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.word = nn.Embedding(VOCAB, WIDTH)
        self.position = nn.Embedding(LENGTH, WIDTH)
        self.token_type = nn.Embedding(2, WIDTH)
        self.entry_norm = nn.LayerNorm(WIDTH, eps=1e-12)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(WIDTH, 3, dim_feedforward=24, dropout=0,
                                       activation=gelu_tanh, layer_norm_eps=1e-12,
                                       batch_first=True, norm_first=False) for _ in range(2)
        ])
        self.mlm_dense = nn.Linear(WIDTH, WIDTH)
        self.mlm_norm = nn.LayerNorm(WIDTH, eps=1e-12)
        self.vocab_bias = nn.Parameter(torch.zeros(VOCAB))
        self.pooler = nn.Linear(WIDTH, WIDTH)
        self.sentence_head = nn.Linear(WIDTH, 2)

    def forward(self, tokens, hide_right_word=False):
        if len(tokens) != LENGTH or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens):
            raise ValueError("expected six integer vocabulary IDs")
        if tokens[2] != 1:
            raise ValueError("expected a mask at index 2")
        ids = torch.tensor(tokens)
        types = torch.tensor([0, 0, 0, 0, 1, 1])
        x = self.entry_norm(self.word(ids) + self.position(torch.arange(LENGTH)) + self.token_type(types))
        x = x.unsqueeze(0)
        # Owner configures this negative control. Token-type IDs alone never hide a key.
        ignored_keys = torch.tensor([[False, False, False, False, hide_right_word, False]])
        for block in self.blocks:
            x = block(x, src_key_padding_mask=ignored_keys)
        x = x.squeeze(0)
        feature = self.mlm_norm(gelu_tanh(self.mlm_dense(x[2])))
        z = F.linear(feature, self.word.weight, self.vocab_bias)
        auxiliary = self.sentence_head(torch.tanh(self.pooler(x[0])))
        return z, auxiliary, x[2]  # The activation is an owner-only reference.


def compare(first, second):
    z, aux, h = first
    z2, aux2, h2 = second
    lp, lp2 = z.log_softmax(0), z2.log_softmax(0)
    return dict(logits=(z-z2).abs().max().item(), logprobs=(lp-lp2).abs().max().item(),
                tv=(0.5 * (lp.exp()-lp2.exp()).abs().sum()).item(),
                auxiliary_tv=(0.5 * (aux.softmax(0)-aux2.softmax(0)).abs().sum()).item(),
                owner_mask_state=(h-h2).abs().max().item())


@torch.inference_mode()
def run_seed(seed):
    torch.manual_seed(seed)
    model = ToyBert().double().eval()
    # Every edit below is fixed before observing any scores.
    delta = torch.zeros(WIDTH, dtype=torch.float64)
    delta[0], delta[1] = 0.125, -0.125
    shifted = deepcopy(model)
    shifted.blocks[-1].norm2.bias.add_(delta)
    compensated = deepcopy(shifted)
    compensated.mlm_dense.bias.sub_(compensated.mlm_dense.weight @ delta)
    uniform = deepcopy(model)
    uniform.blocks[-1].linear2.bias.add_(0.125)
    nonuniform = deepcopy(model)
    nonuniform.blocks[-1].linear2.bias.add_(delta)
    runs = []
    for left, right, other in PAIRS:
        a = [2, left, 1, 3, right, 3]
        b = [2, left, 1, 3, other, 3]
        base = model(a)
        metrics = dict(
            cross_sentence=compare(base, model(b)),
            hidden_right_key=compare(model(a, True), model(b, True)),
            encoder_beta_only=compare(base, shifted(a)),
            encoder_beta_and_mlm_compensation=compare(base, compensated(a)),
            final_ffn_common_shift=compare(base, uniform(a)),
            final_ffn_centered_shift=compare(base, nonuniform(a)))
        for label in ("cross_sentence", "encoder_beta_only", "final_ffn_centered_shift"):
            if metrics[label]["tv"] <= TOL:
                raise AssertionError(f"public distribution did not change: {label}")
        for label in ("hidden_right_key", "encoder_beta_and_mlm_compensation", "final_ffn_common_shift"):
            if max(metrics[label]["logits"], metrics[label]["logprobs"]) > TOL:
                raise AssertionError(f"public MLM scores changed: {label}")
        comp = metrics["encoder_beta_and_mlm_compensation"]
        if abs(comp["owner_mask_state"] - 0.125) > TOL or comp["auxiliary_tv"] <= TOL:
            raise AssertionError("the encoder change should be visible to the independent readout")
        runs.append(dict(prompt=a, alternative=b, comparisons=metrics))
    return dict(seed=seed, pairs=runs)


def main():
    torch.set_num_threads(1)
    runs = [run_seed(seed) for seed in SEEDS]
    all_checks = [p["comparisons"] for r in runs for p in r["pairs"]]
    ranges = {label: {metric: [min(c[label][metric] for c in all_checks),
                               max(c[label][metric] for c in all_checks)]
                      for metric in all_checks[0][label]} for label in all_checks[0]}
    data = dict(config=dict(d=WIDTH, vocab=VOCAB, layers=2, heads=3, ffn=24, norm="post-LN",
                            norm_eps=1e-12, entry="word+position+token_type then LayerNorm",
                            hidden_act="tanh approximation to GELU", tied_mlm=True, dropout=0,
                            precision="float64 forward; PyTorch default random initialization then cast",
                            mask_index=2, segment_ids=[0,0,0,0,1,1],
                            auxiliary="frozen random CLS->dense->tanh->two scores, additional interface only"),
                torch=torch.__version__, seeds=SEEDS, tolerance=TOL, runs=runs, ranges=ranges)
    Path(__file__).with_suffix(".json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    for label, metrics in ranges.items():
        print(label, json.dumps(metrics))


if __name__ == "__main__":
    main()
