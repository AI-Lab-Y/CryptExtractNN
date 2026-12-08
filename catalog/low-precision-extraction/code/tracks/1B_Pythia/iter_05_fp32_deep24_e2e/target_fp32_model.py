"""Strictly Audited Native IEEE-754 FP32 Online 1B (Pythia/Phi) Target Model & Oracle.

Phase-2 Deep-Scaling Extension (`iter_05_fp32_deep24_e2e`).
Compliance Guarantees (AGENTS.md §2-3 & TRACK_SPEC.md §5):
  - 100% native IEEE-754 float32 (23-bit mantissa) across parameter storage, input
    quantization, all internal forward ops (dual Pre-LN, multi-frequency Partial RoPE,
    full-bias causal MHA, Sun fdlibm erff exact GELU <= 1 ULP, parallel residuals,
    optional unknown signed Final LN), and output return.
  - Reuses read-only `shared_tools.fp32_forward_ops` (`StrictDtypeAuditor`,
    `gelu_exact_fp32_audited`, `layer_norm_unit_fp32_audited`, `softmax_fp32_audited`).
  - Passes `audit_static_ast(..., mode="fp32_forward", forbid_scipy=True)` with ZERO
    violations (zero `float64`, zero `math`, zero `float()`, zero SciPy, zero >64-bit).
  - Zero ground-truth leakage: all target weights live strictly inside a private closure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from shared_tools.fp32_forward_ops import (
    F32,
    ONE32,
    StrictDtypeAuditor,
    gelu_exact_fp32_audited,
    layer_norm_unit_fp32_audited,
    softmax_fp32_audited,
)

NEG_INF32 = F32(-np.inf)
PI32 = F32(np.pi)


@dataclass(frozen=True)
class PythiaDeepConfig:
    d: int = 40
    layers: int = 12
    heads_per_layer: int = 2
    units_per_layer: int = 24
    head_dim: int = 8
    angles: Tuple[np.float32, ...] = (F32(1.0), F32(0.1))
    epsilon: np.float32 = F32(1e-5)
    use_final_ln: bool = False

    def __post_init__(self) -> None:
        if self.d < 5 or min(self.layers, self.heads_per_layer, self.units_per_layer) < 1:
            raise ValueError("expected positive layer widths and d >= 5")
        angles_f32 = tuple(F32(a) for a in self.angles)
        object.__setattr__(self, "angles", angles_f32)
        eps_f32 = F32(self.epsilon)
        object.__setattr__(self, "epsilon", eps_f32)
        if not angles_f32 or not 2 * len(angles_f32) <= self.head_dim <= self.d - 1:
            raise ValueError("invalid rotary/head dimensions")
        for a in angles_f32:
            if not np.isfinite(a) or not (F32(0.0) < a < PI32):
                raise ValueError("rotary angles must lie in (0, pi)")
        if not np.isfinite(eps_f32) or eps_f32 <= F32(0.0):
            raise ValueError("LayerNorm epsilon must be positive")

    @property
    def p(self) -> int:
        return self.d - 1

    @property
    def head_count(self) -> int:
        return self.layers * self.heads_per_layer

    @property
    def unit_count(self) -> int:
        return self.layers * self.units_per_layer

    @property
    def rotary_pairs(self) -> int:
        return len(self.angles)

    @property
    def static_dim(self) -> int:
        return self.head_dim - 2 * len(self.angles)

    @property
    def param_count(self) -> int:
        d, r, Hl, ml, L = self.d, self.head_dim, self.heads_per_layer, self.units_per_layer, self.layers
        per_layer = (
            4 * d                                # dual Pre-LN gamma, beta
            + Hl * (4 * r * d + 3 * r) + d       # Q, K, V, O, bq, bk, bv, att_bias
            + ml * (2 * d + 1) + d               # w, b, a, ffn_bias
        )
        return L * per_layer + (2 * d if self.use_final_ln else 0)

    def as_dict(self) -> Dict[str, object]:
        out = asdict(self)
        out["angles"] = [str(a) for a in self.angles]
        out["epsilon"] = str(self.epsilon)
        out["param_count"] = self.param_count
        return out


class NativeFP32PythiaOracle:
    """Closure-encapsulated native IEEE-754 float32 1B Pythia black-box oracle."""

    def __init__(
        self,
        config: PythiaDeepConfig,
        layers_fp32: List[Dict[str, object]],
        final_norm_fp32: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        if config.use_final_ln and final_norm_fp32 is None:
            raise ValueError("final_norm_fp32 required when config.use_final_ln=True")
        self.config = config
        self.auditor = StrictDtypeAuditor(np.float32, enabled=True)
        self.calls = 0
        self.tokens_queried = 0
        aud = self.auditor

        packed = []
        for ly in layers_fp32:
            att_n = ly["attention_norm"]
            ffn_n = ly["ffn_norm"]
            heads = ly["heads"]
            units = ly["units"]
            packed.append({
                "ag": aud.check(np.asarray(att_n["gamma"], dtype=F32).copy(), "w.ag"),
                "ab": aud.check(np.asarray(att_n["beta"], dtype=F32).copy(), "w.ab"),
                "fg": aud.check(np.asarray(ffn_n["gamma"], dtype=F32).copy(), "w.fg"),
                "fb": aud.check(np.asarray(ffn_n["beta"], dtype=F32).copy(), "w.fb"),
                "Q": aud.check(np.stack([np.asarray(h["Q"], dtype=F32) for h in heads], axis=0), "w.Q"),
                "K": aud.check(np.stack([np.asarray(h["K"], dtype=F32) for h in heads], axis=0), "w.K"),
                "V": aud.check(np.stack([np.asarray(h["V"], dtype=F32) for h in heads], axis=0), "w.V"),
                "O": aud.check(np.stack([np.asarray(h["O"], dtype=F32) for h in heads], axis=0), "w.O"),
                "bq": aud.check(np.stack([np.asarray(h["bq"], dtype=F32) for h in heads], axis=0), "w.bq"),
                "bk": aud.check(np.stack([np.asarray(h["bk"], dtype=F32) for h in heads], axis=0), "w.bk"),
                "bv": aud.check(np.stack([np.asarray(h["bv"], dtype=F32) for h in heads], axis=0), "w.bv"),
                "W": aud.check(np.stack([np.asarray(u["w"], dtype=F32) for u in units], axis=0), "w.W"),
                "b": aud.check(np.array([F32(u["b"]) for u in units], dtype=F32), "w.b"),
                "A": aud.check(np.stack([np.asarray(u["a"], dtype=F32) for u in units], axis=0), "w.A"),
                "att_bias": aud.check(np.asarray(ly["attention_bias"], dtype=F32).copy(), "w.att_b"),
                "ffn_bias": aud.check(np.asarray(ly["ffn_bias"], dtype=F32).copy(), "w.ffn_b"),
            })
        fn_g = None if final_norm_fp32 is None else aud.check(
            np.asarray(final_norm_fp32["gamma"], dtype=F32).copy(), "w.fng"
        )
        fn_b = None if final_norm_fp32 is None else aud.check(
            np.asarray(final_norm_fp32["beta"], dtype=F32).copy(), "w.fnb"
        )
        use_fln = bool(config.use_final_ln)
        inv_sqrt_r = aud.check_scalar(ONE32 / np.sqrt(F32(config.head_dim), dtype=F32), "c.inv_sr")
        eps = aud.check_scalar(config.epsilon, "c.eps")
        angles_f32 = tuple(aud.check_scalar(a, "c.angle") for a in config.angles)
        d = config.d

        def _run_forward(inputs_bnd: np.ndarray) -> np.ndarray:
            states = aud.check(inputs_bnd, "fwd.in")
            if states.ndim != 3 or states.shape[2] != d:
                raise ValueError(f"Expected shape (B, n, {d}), got {states.shape}")
            _, n, _ = states.shape
            mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
            cos_sin = []
            if n > 1:
                pos = aud.check(np.arange(n, dtype=F32), "rope.pos")
                for th in angles_f32:
                    ang = aud.check(pos * th, "rope.ang")
                    c = aud.check(np.cos(ang, dtype=F32)[None, None, :], "rope.cos")
                    s = aud.check(np.sin(ang, dtype=F32)[None, None, :], "rope.sin")
                    cos_sin.append((c, s))

            for ly in packed:
                base = layer_norm_unit_fp32_audited(states, eps, aud, axis=2)

                za = aud.check(base * ly["ag"] + ly["ab"], "ln.za")
                if n == 1:
                    v = aud.check(
                        aud.einsum("bnd,hrd->bhnr", za, ly["V"], name="att.v1_mm")
                        + ly["bv"][None, :, None, :],
                        "att.v1",
                    )
                    att = aud.check(
                        aud.einsum("bhnr,hdr->bnd", v, ly["O"], name="att.o1_mm") + ly["att_bias"],
                        "att.o1",
                    )
                else:
                    q = aud.check(
                        aud.einsum("bnd,hrd->bhnr", za, ly["Q"], name="att.q_mm")
                        + ly["bq"][None, :, None, :],
                        "att.q",
                    )
                    k = aud.check(
                        aud.einsum("bnd,hrd->bhnr", za, ly["K"], name="att.k_mm")
                        + ly["bk"][None, :, None, :],
                        "att.k",
                    )
                    v = aud.check(
                        aud.einsum("bnd,hrd->bhnr", za, ly["V"], name="att.v_mm")
                        + ly["bv"][None, :, None, :],
                        "att.v",
                    )
                    for i, (c, s) in enumerate(cos_sin):
                        qa = q[:, :, :, 2 * i].copy()
                        qb = q[:, :, :, 2 * i + 1].copy()
                        q[:, :, :, 2 * i] = c * qa - s * qb
                        q[:, :, :, 2 * i + 1] = s * qa + c * qb
                        ka = k[:, :, :, 2 * i].copy()
                        kb = k[:, :, :, 2 * i + 1].copy()
                        k[:, :, :, 2 * i] = c * ka - s * kb
                        k[:, :, :, 2 * i + 1] = s * ka + c * kb
                    aud.check(q, "att.q_rot")
                    aud.check(k, "att.k_rot")
                    scores = aud.check(
                        aud.einsum("bhnr,bhmr->bhnm", q, k, name="att.sc_mm") * inv_sqrt_r,
                        "att.scores",
                    )
                    scores[:, :, mask] = NEG_INF32
                    aud.check(scores, "att.masked", allow_neg_inf=True)
                    w = softmax_fp32_audited(scores, aud, axis=3)
                    ctx = aud.einsum("bhnm,bhmr->bhnr", w, v, name="att.ctx")
                    att = aud.check(
                        aud.einsum("bhnr,hdr->bnd", ctx, ly["O"], name="att.o_mm") + ly["att_bias"],
                        "att.out",
                    )

                zf = aud.check(base * ly["fg"] + ly["fb"], "ln.zf")
                pre = aud.check(aud.matmul(zf, ly["W"].T, name="ffn.pre_mm") + ly["b"], "ffn.pre")
                act = gelu_exact_fp32_audited(pre, aud)
                ffn = aud.check(aud.matmul(act, ly["A"], name="ffn.out_mm") + ly["ffn_bias"], "ffn.out")
                states = aud.check(states + att + ffn, "res.add")

            if use_fln:
                base = layer_norm_unit_fp32_audited(states, eps, aud, axis=2)
                states = aud.check(base * fn_g + fn_b, "fln.out")
            return states

        self._run_forward = _run_forward

    def forward(self, states_dn: np.ndarray) -> np.ndarray:
        """Single sequence forward: accepts (d, n) -> quantized to float32 -> returns (d, n) float32."""
        arr = np.asarray(states_dn, dtype=F32)
        if arr.ndim != 2 or arr.shape[0] != self.config.d:
            raise ValueError(f"Expected shape ({self.config.d}, n), got {arr.shape}")
        out = self.forward_batch(arr.T[None, :, :])[0].T
        if out.dtype != np.float32:
            raise TypeError(f"Expected float32 output, got {out.dtype}")
        return out

    def forward_batch(self, inputs_bnd: np.ndarray) -> np.ndarray:
        """Batched native float32 forward: accepts (B, n, d) -> returns (B, n, d) float32."""
        x32 = np.asarray(inputs_bnd, dtype=F32)
        if x32.ndim != 3 or x32.shape[2] != self.config.d:
            raise ValueError(f"Expected shape (B, n, {self.config.d}), got {x32.shape}")
        self.calls += int(x32.shape[0])
        self.tokens_queried += int(x32.shape[0] * x32.shape[1])
        out = self._run_forward(x32)
        if out.dtype != np.float32:
            raise TypeError(f"Expected float32 output, got {out.dtype}")
        return out
