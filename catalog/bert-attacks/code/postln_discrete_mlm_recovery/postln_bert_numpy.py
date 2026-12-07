"""Small, exact-FP64 NumPy implementation of the original BERT computation order.

Structure: word+position+token-type embeddings -> entry LayerNorm -> serial
bidirectional Post-LN encoder blocks -> affine MLM head and CLS pooler/NSP head.
No dropout, padding, continuous external inputs, or target-side hidden oracle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def layer_norm(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    eps: float,
) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    return gamma * centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + eps) + beta


@dataclass
class BertConfig:
    d: int = 12
    layers: int = 2
    heads: int = 3
    ffn: int = 24
    vocab: int = 32
    max_length: int = 6
    eps: float = 1e-12

    @property
    def head_width(self) -> int:
        assert self.d % self.heads == 0
        return self.d // self.heads


class PostLNBertNumpy:
    def __init__(self, cfg: BertConfig, seed: int):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        d, H, dh, m, V = cfg.d, cfg.heads, cfg.head_width, cfg.ffn, cfg.vocab
        self.word = 0.35 * rng.standard_normal((V, d))
        self.position = 0.08 * rng.standard_normal((cfg.max_length, d))
        self.token_type = 0.08 * rng.standard_normal((2, d))
        self.entry_gamma = 1.0 + 0.05 * rng.standard_normal(d)
        self.entry_beta = 0.02 * rng.standard_normal(d)
        self.layers = []
        for _ in range(cfg.layers):
            layer = {
                "Wq": (1.3 / np.sqrt(d)) * rng.standard_normal((H, dh, d)),
                "bq": 0.15 * rng.standard_normal((H, dh)),
                "Wk": (1.3 / np.sqrt(d)) * rng.standard_normal((H, dh, d)),
                "bk": 0.15 * rng.standard_normal((H, dh)),
                "Wv": (1.3 / np.sqrt(d)) * rng.standard_normal((H, dh, d)),
                "bv": 0.15 * rng.standard_normal((H, dh)),
                "Wo": (1.3 / np.sqrt(d)) * rng.standard_normal((H, d, dh)),
                "bo": 0.10 * rng.standard_normal(d),
                "gamma1": 1.0 + 0.05 * rng.standard_normal(d),
                "beta1": 0.02 * rng.standard_normal(d),
                "W1": (1.4 / np.sqrt(d)) * rng.standard_normal((m, d)),
                "b1": 0.15 * rng.standard_normal(m),
                "W2": (0.7 / np.sqrt(m)) * rng.standard_normal((d, m)),
                "b2": 0.10 * rng.standard_normal(d),
                "gamma2": 1.0 + 0.05 * rng.standard_normal(d),
                "beta2": 0.02 * rng.standard_normal(d),
            }
            self.layers.append(layer)
        self.mlm_A = (1.0 / np.sqrt(d)) * rng.standard_normal((d, d))
        self.mlm_a = 0.10 * rng.standard_normal(d)
        self.mlm_gamma = 1.0 + 0.05 * rng.standard_normal(d)
        self.mlm_beta = 0.10 * rng.standard_normal(d)
        self.vocab_bias = 0.10 * rng.standard_normal(V)
        self.pooler_W = (1.0 / np.sqrt(d)) * rng.standard_normal((d, d))
        self.pooler_b = 0.10 * rng.standard_normal(d)
        self.sentence_W = (1.0 / np.sqrt(d)) * rng.standard_normal((2, d))
        self.sentence_b = 0.10 * rng.standard_normal(2)

    def attention(self, x: np.ndarray, layer: dict) -> np.ndarray:
        n = x.shape[0]
        out = np.zeros((n, self.cfg.d), dtype=np.float64)
        for h in range(self.cfg.heads):
            q = x @ layer["Wq"][h].T + layer["bq"][h]
            k = x @ layer["Wk"][h].T + layer["bk"][h]
            v = x @ layer["Wv"][h].T + layer["bv"][h]
            scores = q @ k.T / np.sqrt(self.cfg.head_width)
            scores = scores - np.max(scores, axis=1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=1, keepdims=True)
            out += (probs @ v) @ layer["Wo"][h].T
        return out + layer["bo"][None, :]

    def encode(self, ids: tuple[int, ...], return_cache: bool = False):
        ids_array = np.asarray(ids, dtype=np.int64)
        if ids_array.ndim != 1 or ids_array.size > self.cfg.max_length:
            raise ValueError("expected one discrete sequence within the position table")
        if np.any(ids_array < 0) or np.any(ids_array >= self.cfg.vocab):
            raise ValueError("token ID outside vocabulary")
        positions = np.arange(ids_array.size)
        # One fixed sentence-pair type pattern for the length-6 experiments.
        types = np.zeros(ids_array.size, dtype=np.int64)
        if ids_array.size == 6:
            types[4:] = 1
        x = self.word[ids_array] + self.position[positions] + self.token_type[types]
        x = layer_norm(x, self.entry_gamma, self.entry_beta, self.cfg.eps)
        cache = []
        for layer in self.layers:
            attn = self.attention(x, layer)
            u = layer_norm(x + attn, layer["gamma1"], layer["beta1"], self.cfg.eps)
            ff = gelu(u @ layer["W1"].T + layer["b1"]) @ layer["W2"].T + layer["b2"]
            pre_final = u + ff
            x = layer_norm(pre_final, layer["gamma2"], layer["beta2"], self.cfg.eps)
            if return_cache:
                cache.append({"attention_output": attn, "post_attn": u, "pre_final": pre_final})
        return (x, cache) if return_cache else x

    def mlm_from_state(self, h: np.ndarray) -> np.ndarray:
        transformed = gelu(self.mlm_A @ h + self.mlm_a)
        feature = layer_norm(transformed, self.mlm_gamma, self.mlm_beta, self.cfg.eps)
        return self.word @ feature + self.vocab_bias

    def cls_from_state(self, h_cls: np.ndarray) -> np.ndarray:
        pooled = np.tanh(self.pooler_W @ h_cls + self.pooler_b)
        return self.sentence_W @ pooled + self.sentence_b

    def forward(self, ids: tuple[int, ...], mask_index: int = 2):
        states = self.encode(ids)
        return self.mlm_from_state(states[mask_index]), self.cls_from_state(states[0]), states
