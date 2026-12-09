"""Target Transformer model definition, random weight generator, and independent binary64 evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import erf, erfc


def default_rope_theta(d_head: int, base: float = 10000.0) -> np.ndarray:
    """Standard RoPE frequencies theta_r = base^{-2r / d_head} for r = 0, ..., d_head/2 - 1."""
    assert d_head % 2 == 0 and d_head >= 2
    half = d_head // 2
    # Paper uses distinct 2D rotations; ensure well-separated frequencies even for small d_head
    idx = np.arange(half, dtype=np.float64)
    return base ** (-2.0 * idx / d_head)


def build_rope_matrix(theta: np.ndarray, step: int = 1) -> np.ndarray:
    """Build block-diagonal RoPE rotation matrix R^{step} in R^{d_head x d_head}."""
    half = len(theta)
    dh = 2 * half
    R = np.zeros((dh, dh), dtype=np.float64)
    for r in range(half):
        ang = step * theta[r]
        c, s = np.cos(ang), np.sin(ang)
        R[2 * r, 2 * r] = c
        R[2 * r, 2 * r + 1] = -s
        R[2 * r + 1, 2 * r] = s
        R[2 * r + 1, 2 * r + 1] = c
    return R


def silu(x: np.ndarray) -> np.ndarray:
    """Numerically stable SiLU activation phi(x) = x / (1 + exp(-x))."""
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = x[pos] / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = x[~pos] * ex / (1.0 + ex)
    return out


def gelu(x: np.ndarray) -> np.ndarray:
    """Tail-stable exact GELU: phi(x) = 0.5 * x * erfc(-x / sqrt(2)), preserving double subnormals
    for both scalar and array inputs."""
    is_scalar = (np.ndim(x) == 0)
    arr = np.asarray(x, dtype=np.float64)
    u = -arr / np.sqrt(2.0)
    if is_scalar:
        uv = float(u)
        ec = math.erfc(uv) if uv > 26.0 else float(erfc(uv))
        return float(0.5 * float(arr) * ec)
    ec = np.array(erfc(u), dtype=np.float64)
    tail = u > 26.0
    if np.any(tail):
        ec[tail] = np.fromiter((math.erfc(float(v)) for v in u[tail]), dtype=np.float64, count=int(np.sum(tail)))
    return 0.5 * arr * ec


def apply_activation(x: np.ndarray, activation: str = "silu") -> np.ndarray:
    if activation == "silu":
        return silu(x)
    if activation == "gelu":
        return gelu(x)
    raise ValueError(f"Unsupported activation: {activation}")


def rmsnorm(x: np.ndarray, eps: float = 1e-6, gamma: Optional[np.ndarray] = None) -> np.ndarray:
    """Column-wise / last-axis RMSNorm: x / sqrt(mean(x^2) + eps) * gamma.
    x has shape (..., d).
    """
    ms = np.mean(x * x, axis=-1, keepdims=True)
    y = x / np.sqrt(ms + eps)
    if gamma is not None:
        y = y * gamma
    return y


@dataclass
class TransformerConfig:
    L: int
    d: int
    d_head: int
    H: List[int]
    d_ffn: List[int]
    H_kv: Optional[List[int]] = None
    eps_norm: float = 1e-6
    eps_final: float = 1e-6
    rope_theta: Optional[np.ndarray] = None
    has_final_norm: bool = False
    vocab_size: int = 0
    use_biases: bool = False
    use_rmsnorm_gains: bool = False
    activation: str = "silu"

    def __post_init__(self):
        if isinstance(self.H, int):
            self.H = [self.H] * self.L
        if isinstance(self.d_ffn, int):
            self.d_ffn = [self.d_ffn] * self.L
        if self.H_kv is None:
            self.H_kv = list(self.H)
        elif isinstance(self.H_kv, int):
            self.H_kv = [self.H_kv] * self.L
        assert len(self.H) == self.L and len(self.H_kv) == self.L and len(self.d_ffn) == self.L
        for h, hkv in zip(self.H, self.H_kv):
            assert h % hkv == 0, f"H={h} must be divisible by H_kv={hkv}"
        if self.rope_theta is None:
            self.rope_theta = default_rope_theta(self.d_head)
        else:
            self.rope_theta = np.asarray(self.rope_theta, dtype=np.float64)
            assert self.rope_theta.shape == (self.d_head // 2,)

    @property
    def total_heads(self) -> int:
        return int(sum(self.H))

    @property
    def total_ffn(self) -> int:
        return int(sum(self.d_ffn))

    @staticmethod
    def uniform(
        L: int,
        d: int,
        H1: int,
        d_head: int,
        d_ffn1: int,
        H_kv1: Optional[int] = None,
        **kwargs,
    ) -> "TransformerConfig":
        return TransformerConfig(
            L=L,
            d=d,
            d_head=d_head,
            H=[H1] * L,
            H_kv=[H1 if H_kv1 is None else H_kv1] * L,
            d_ffn=[d_ffn1] * L,
            **kwargs,
        )


@dataclass
class LayerWeights:
    """Parameters of a single Transformer layer (matching Algorithm 1)."""
    WQ: np.ndarray      # [H_l, d_head, d]
    WK: np.ndarray      # [H_kv_l, d_head, d]
    WV: np.ndarray      # [H_kv_l, d_head, d]
    WO: np.ndarray      # [H_l, d, d_head]  (WO[h] is W^{(O, l, h)} of size d x d_head)
    Wgate: np.ndarray   # [d_ffn_l, d]
    Wup: np.ndarray     # [d_ffn_l, d]
    Wdown: np.ndarray   # [d, d_ffn_l]
    gamma_attn: Optional[np.ndarray] = None  # [d]
    gamma_ffn: Optional[np.ndarray] = None   # [d]
    bQ: Optional[np.ndarray] = None          # [H_l, d_head]
    bK: Optional[np.ndarray] = None          # [H_kv_l, d_head]
    bV: Optional[np.ndarray] = None          # [H_kv_l, d_head]
    bO: Optional[np.ndarray] = None          # [d]
    bgate: Optional[np.ndarray] = None       # [d_ffn_l]
    bup: Optional[np.ndarray] = None         # [d_ffn_l]
    bdown: Optional[np.ndarray] = None       # [d]

    def flat_WO(self) -> np.ndarray:
        """Flatten WO to [d, H_l * d_head] matching C layout."""
        H_l, d, dh = self.WO.shape
        return np.ascontiguousarray(np.transpose(self.WO, (1, 0, 2)).reshape(d, H_l * dh))

    def expand_kv(self) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Expand GQA KV weights to per-query-head view [H_l, d_head, d]."""
        H_l = self.WQ.shape[0]
        H_kv_l = self.WK.shape[0]
        g = H_l // H_kv_l
        if g == 1:
            return self.WK, self.WV, self.bK, self.bV
        WK_e = np.repeat(self.WK, g, axis=0)
        WV_e = np.repeat(self.WV, g, axis=0)
        bK_e = np.repeat(self.bK, g, axis=0) if self.bK is not None else None
        bV_e = np.repeat(self.bV, g, axis=0) if self.bV is not None else None
        return WK_e, WV_e, bK_e, bV_e


@dataclass
class TransformerModelPy:
    config: TransformerConfig
    layers: List[LayerWeights]
    gamma_final: Optional[np.ndarray] = None  # [d]
    W_unemb: Optional[np.ndarray] = None      # [vocab_size, d]

    @staticmethod
    def random(
        config: TransformerConfig,
        seed: int = 42,
        weight_scale: Optional[float] = None,
    ) -> "TransformerModelPy":
        rng = np.random.default_rng(seed)
        d = config.d
        dh = config.d_head
        # Balanced scale so residual updates are O(1) and activations stay in smooth SiLU region
        s_in = (1.0 / np.sqrt(d)) if weight_scale is None else weight_scale
        layers = []
        for l in range(config.L):
            hl, hkvl, df = config.H[l], config.H_kv[l], config.d_ffn[l]
            s_o = 1.0 / np.sqrt(hl * dh)
            s_down = 1.0 / np.sqrt(df)
            lw = LayerWeights(
                WQ=rng.normal(0.0, s_in, size=(hl, dh, d)),
                WK=rng.normal(0.0, s_in, size=(hkvl, dh, d)),
                WV=rng.normal(0.0, s_in, size=(hkvl, dh, d)),
                WO=rng.normal(0.0, s_o, size=(hl, d, dh)),
                Wgate=rng.normal(0.0, s_in, size=(df, d)),
                Wup=rng.normal(0.0, s_in, size=(df, d)),
                Wdown=rng.normal(0.0, s_down, size=(d, df)),
            )
            if config.use_rmsnorm_gains:
                lw.gamma_attn = rng.uniform(0.7, 1.3, size=(d,))
                lw.gamma_ffn = rng.uniform(0.7, 1.3, size=(d,))
            if config.use_biases:
                lw.bQ = rng.normal(0.0, 0.2, size=(hl, dh))
                lw.bK = rng.normal(0.0, 0.2, size=(hkvl, dh))
                lw.bV = rng.normal(0.0, 0.2, size=(hkvl, dh))
                lw.bO = rng.normal(0.0, 0.2, size=(d,))
                lw.bgate = rng.normal(0.0, 0.2, size=(df,))
                lw.bup = rng.normal(0.0, 0.2, size=(df,))
                lw.bdown = rng.normal(0.0, 0.2, size=(d,))
            layers.append(lw)

        gamma_final = None
        if config.has_final_norm and config.use_rmsnorm_gains:
            gamma_final = rng.uniform(0.7, 1.3, size=(d,))
        W_unemb = None
        if config.vocab_size > 0:
            W_unemb = rng.normal(0.0, 1.0 / np.sqrt(d), size=(config.vocab_size, d))
        return TransformerModelPy(config=config, layers=layers, gamma_final=gamma_final, W_unemb=W_unemb)

    def absorb_rmsnorm_gains(self) -> "TransformerModelPy":
        """Return an equivalent model with gamma_attn and gamma_ffn absorbed into Q/K/V and gate/up."""
        new_layers = []
        for lw in self.layers:
            ga = lw.gamma_attn
            gf = lw.gamma_ffn
            WQ = lw.WQ * ga[None, None, :] if ga is not None else lw.WQ.copy()
            WK = lw.WK * ga[None, None, :] if ga is not None else lw.WK.copy()
            WV = lw.WV * ga[None, None, :] if ga is not None else lw.WV.copy()
            Wgate = lw.Wgate * gf[None, :] if gf is not None else lw.Wgate.copy()
            Wup = lw.Wup * gf[None, :] if gf is not None else lw.Wup.copy()
            new_layers.append(
                LayerWeights(
                    WQ=WQ, WK=WK, WV=WV, WO=lw.WO.copy(),
                    Wgate=Wgate, Wup=Wup, Wdown=lw.Wdown.copy(),
                    bQ=None if lw.bQ is None else lw.bQ.copy(),
                    bK=None if lw.bK is None else lw.bK.copy(),
                    bV=None if lw.bV is None else lw.bV.copy(),
                    bO=None if lw.bO is None else lw.bO.copy(),
                    bgate=None if lw.bgate is None else lw.bgate.copy(),
                    bup=None if lw.bup is None else lw.bup.copy(),
                    bdown=None if lw.bdown is None else lw.bdown.copy(),
                )
            )
        new_cfg = TransformerConfig(
            L=self.config.L, d=self.config.d, d_head=self.config.d_head,
            H=list(self.config.H), H_kv=list(self.config.H_kv), d_ffn=list(self.config.d_ffn),
            eps_norm=self.config.eps_norm, eps_final=self.config.eps_final,
            rope_theta=self.config.rope_theta.copy(),
            has_final_norm=self.config.has_final_norm, vocab_size=self.config.vocab_size,
            use_biases=self.config.use_biases, use_rmsnorm_gains=False,
            activation=self.config.activation,
        )
        W_unemb = None
        gamma_final_out = None
        if self.W_unemb is not None:
            W_unemb = self.W_unemb * self.gamma_final[None, :] if self.gamma_final is not None else self.W_unemb.copy()
        elif self.gamma_final is not None:
            # Final RMSNorm gain cannot be absorbed when there is no unembedding matrix; preserve it!
            gamma_final_out = self.gamma_final.copy()
            new_cfg.use_rmsnorm_gains = True
        return TransformerModelPy(config=new_cfg, layers=new_layers, gamma_final=gamma_final_out, W_unemb=W_unemb)

    def forward_numpy(self, X: np.ndarray) -> np.ndarray:
        """Independent pure-NumPy binary64 forward implementation (Algorithm 1).
        Accepts X of shape (n, d) or (B, n, d). Returns matching shape (..., n, out_dim).
        """
        single = (X.ndim == 2)
        if single:
            X = X[None, :, :]
        B, n, d = X.shape
        cfg = self.config
        dh = cfg.d_head
        half = dh // 2
        inv_sqrt_dh = 1.0 / np.sqrt(dh)

        # Precompute RoPE cos/sin for 1-indexed positions 1..n
        pos = np.arange(1, n + 1, dtype=np.float64)[:, None]  # [n, 1]
        ang = pos * cfg.rope_theta[None, :]                   # [n, half]
        rc = np.cos(ang)                                      # [n, half]
        rs = np.sin(ang)                                      # [n, half]

        causal_mask = np.triu(np.full((n, n), -np.inf, dtype=np.float64), k=1)

        cur = X.astype(np.float64, copy=True)
        for l, lw in enumerate(self.layers):
            hl = cfg.H[l]
            hkvl = cfg.H_kv[l]
            group_size = hl // hkvl

            # Attention sublayer
            Xn = rmsnorm(cur, cfg.eps_norm, lw.gamma_attn)  # [B, n, d]
            Q = np.einsum("bnd,hkd->bhnk", Xn, lw.WQ)       # [B, hl, n, dh]
            K = np.einsum("bnd,hkd->bhnk", Xn, lw.WK)       # [B, hkvl, n, dh]
            V = np.einsum("bnd,hkd->bhnk", Xn, lw.WV)       # [B, hkvl, n, dh]
            if lw.bQ is not None:
                Q = Q + lw.bQ[None, :, None, :]
            if lw.bK is not None:
                K = K + lw.bK[None, :, None, :]
            if lw.bV is not None:
                V = V + lw.bV[None, :, None, :]

            # Apply RoPE
            q_even, q_odd = Q[..., 0::2], Q[..., 1::2]
            Q_rot = np.empty_like(Q)
            Q_rot[..., 0::2] = rc[None, None, :, :] * q_even - rs[None, None, :, :] * q_odd
            Q_rot[..., 1::2] = rs[None, None, :, :] * q_even + rc[None, None, :, :] * q_odd

            k_even, k_odd = K[..., 0::2], K[..., 1::2]
            K_rot = np.empty_like(K)
            K_rot[..., 0::2] = rc[None, None, :, :] * k_even - rs[None, None, :, :] * k_odd
            K_rot[..., 1::2] = rs[None, None, :, :] * k_even + rc[None, None, :, :] * k_odd

            if group_size > 1:
                K_rot = np.repeat(K_rot, group_size, axis=1)
                V = np.repeat(V, group_size, axis=1)

            S = np.einsum("bhnk,bhsk->bhns", Q_rot, K_rot) * inv_sqrt_dh + causal_mask[None, None, :, :]
            S = S - np.max(S, axis=-1, keepdims=True)
            P = np.exp(S)
            P = P / np.sum(P, axis=-1, keepdims=True)
            ctx = np.einsum("bhns,bhsk->bhnk", P, V)  # [B, hl, n, dh]
            attn_out = np.einsum("bhnk,hdk->bnd", ctx, lw.WO)
            if lw.bO is not None:
                attn_out = attn_out + lw.bO[None, None, :]
            cur = cur + attn_out

            # FFN sublayer
            Xn = rmsnorm(cur, cfg.eps_norm, lw.gamma_ffn)
            gate = np.einsum("bnd,fd->bnf", Xn, lw.Wgate)
            up = np.einsum("bnd,fd->bnf", Xn, lw.Wup)
            if lw.bgate is not None:
                gate = gate + lw.bgate[None, None, :]
            if lw.bup is not None:
                up = up + lw.bup[None, None, :]
            hid = apply_activation(gate, cfg.activation) * up
            ffn_out = np.einsum("bnf,df->bnd", hid, lw.Wdown)
            if lw.bdown is not None:
                ffn_out = ffn_out + lw.bdown[None, None, :]
            cur = cur + ffn_out

        if cfg.has_final_norm:
            cur = rmsnorm(cur, cfg.eps_final, self.gamma_final)
        if cfg.vocab_size > 0 and self.W_unemb is not None:
            cur = np.einsum("bnd,vd->bnv", cur, self.W_unemb)

        return cur[0] if single else cur

    def G0_exact(self, X: np.ndarray) -> np.ndarray:
        """Exact analytical G0(X) (Equation 4) for testing oracle accuracy. X shape (n, d)."""
        n, d = X.shape
        cfg = self.config
        dh = cfg.d_head
        inv_sqrt_dh = 1.0 / np.sqrt(dh)
        pos = np.arange(1, n + 1, dtype=np.float64)[:, None]
        ang = pos * cfg.rope_theta[None, :]
        rc, rs = np.cos(ang), np.sin(ang)
        causal_mask = np.triu(np.full((n, n), -np.inf, dtype=np.float64), k=1)

        X0 = rmsnorm(X, eps=0.0)
        total = np.zeros_like(X0)
        for l, lw in enumerate(self.layers):
            hl, hkvl = cfg.H[l], cfg.H_kv[l]
            group_size = hl // hkvl
            Xa = X0 * lw.gamma_attn[None, :] if lw.gamma_attn is not None else X0
            Q = np.einsum("nd,hkd->hnk", Xa, lw.WQ)
            K = np.einsum("nd,hkd->hnk", Xa, lw.WK)
            V = np.einsum("nd,hkd->hnk", Xa, lw.WV)
            if lw.bQ is not None: Q = Q + lw.bQ[:, None, :]
            if lw.bK is not None: K = K + lw.bK[:, None, :]
            if lw.bV is not None: V = V + lw.bV[:, None, :]
            Q_rot = np.empty_like(Q)
            Q_rot[..., 0::2] = rc[None, :, :] * Q[..., 0::2] - rs[None, :, :] * Q[..., 1::2]
            Q_rot[..., 1::2] = rs[None, :, :] * Q[..., 0::2] + rc[None, :, :] * Q[..., 1::2]
            K_rot = np.empty_like(K)
            K_rot[..., 0::2] = rc[None, :, :] * K[..., 0::2] - rs[None, :, :] * K[..., 1::2]
            K_rot[..., 1::2] = rs[None, :, :] * K[..., 0::2] + rc[None, :, :] * K[..., 1::2]
            if group_size > 1:
                K_rot = np.repeat(K_rot, group_size, axis=0)
                V = np.repeat(V, group_size, axis=0)
            S = np.einsum("hnk,hsk->hns", Q_rot, K_rot) * inv_sqrt_dh + causal_mask[None, :, :]
            S -= np.max(S, axis=-1, keepdims=True)
            P = np.exp(S)
            P /= np.sum(P, axis=-1, keepdims=True)
            ctx = np.einsum("hns,hsk->hnk", P, V)
            a_out = np.einsum("hnk,hdk->nd", ctx, lw.WO)
            if lw.bO is not None: a_out = a_out + lw.bO[None, :]
            total += a_out

            Xf = X0 * lw.gamma_ffn[None, :] if lw.gamma_ffn is not None else X0
            gate = Xf @ lw.Wgate.T + (lw.bgate[None, :] if lw.bgate is not None else 0.0)
            up = Xf @ lw.Wup.T + (lw.bup[None, :] if lw.bup is not None else 0.0)
            f_out = (apply_activation(gate, cfg.activation) * up) @ lw.Wdown.T + (lw.bdown[None, :] if lw.bdown is not None else 0.0)
            total += f_out
        return total
