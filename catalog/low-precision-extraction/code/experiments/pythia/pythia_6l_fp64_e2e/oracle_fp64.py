"""Pure IEEE-754 float64 1B (Pythia) end-to-end black-box oracle (with optional
unknown learnable Final LayerNorm), radial G0/Tx extrapolators, canonical
network exporter, and Archive/Pythia-compatible 48-case (+ long-seq) verifier.

STRICT GUARANTEES:
  1. Target forward and solver run strictly in IEEE-754 float64 (and complex128
     for rotary SVD — dual IEEE-754 float64 lanes). Zero >64-bit arithmetic.
  2. Zero Ground-Truth Leakage: BlackBoxOracle hides all weights inside private
     closures; recovery solvers receive ONLY public config and oracle callbacks.
  3. Honest query counting: 1 token-sequence evaluation = 1 raw oracle call.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass

import numpy as np

_ERF_VEC = np.frompyfunc(math.erf, 1, 1)


def erf_fp64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    assert x.dtype == np.float64, f"Expected float64, got {x.dtype}"
    out = np.asarray(_ERF_VEC(x), dtype=np.float64)
    assert out.dtype == np.float64
    return out


def gelu_fp64(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.float64(0.5) * x * (np.float64(1.0) + erf_fp64(x / np.sqrt(np.float64(2.0))))


def audit_fp64_runtime() -> dict:
    """Runtime anti-upcasting and precision audit.

    Note: Python 3.12's NumPy internally loads stdlib `ctypes` on import, so
    `ctypes` is audited via static AST inspection over all track source files
    (see test_compliance_audit.py), while `sys.modules` bans high-precision packages.
    """
    forbidden = ("mpmath", "gmpy2", "decimal", "bigfloat")
    loaded = [m for m in forbidden if m in sys.modules]
    if loaded:
        raise RuntimeError(f"Forbidden high-precision module loaded: {loaded}")
    fi = np.finfo(np.float64)
    assert fi.bits == 64 and fi.nmant == 52, f"Unexpected float64 spec: {fi}"
    return {
        "forward_precision": "IEEE-754 float64",
        "solver_precision": "IEEE-754 float64 (complex128 for rotary SVD)",
        "float64_bits": int(fi.bits),
        "float64_nmant": int(fi.nmant),
        "float64_eps": float(fi.eps),
        "forbidden_modules_loaded": loaded,
    }


@dataclass(frozen=True)
class PythiaConfig:
    d: int = 20
    layers: int = 6
    heads_per_layer: int = 2
    units_per_layer: int = 20
    head_dim: int = 10
    angles: tuple = (1.0,)
    epsilon: float = 1e-5
    use_final_ln: bool = False

    def __post_init__(self):
        if self.d < 5 or min(self.layers, self.heads_per_layer, self.units_per_layer) < 1:
            raise ValueError("expected positive layer widths and d >= 5")
        if not self.angles or not 2 * len(self.angles) <= self.head_dim <= self.d - 1:
            raise ValueError("invalid rotary/head dimensions")
        if any(not np.isfinite(a) or not 0.0 < a < math.pi for a in self.angles):
            raise ValueError("rotary angles must lie in (0, pi)")
        if not np.isfinite(self.epsilon) or self.epsilon <= 0.0:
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

    def as_dict(self) -> dict:
        return asdict(self)


def helmert_basis_fp64(d: int) -> np.ndarray:
    basis = np.zeros((d, d - 1), dtype=np.float64)
    for j in range(d - 1):
        k = j + 1
        scale = 1.0 / math.sqrt(k * (k + 1))
        basis[:k, j] = scale
        basis[k, j] = -k * scale
    assert basis.dtype == np.float64
    return basis


def generate_pythia_target(config: PythiaConfig, seed: int) -> tuple[list[dict], dict | None]:
    """Exact bit-for-bit match to Archive/Pythia/model.py::generate for all L layers,
    plus optional final_norm (gamma_f, beta_f) drawn after layers when use_final_ln=True.
    """
    rng = np.random.default_rng(seed)
    d, r = config.d, config.head_dim
    layers = []

    def norm_params():
        return {
            "gamma": rng.uniform(0.75, 1.25, size=d).astype(np.float64),
            "beta": rng.normal(0.0, 0.12, size=d).astype(np.float64),
        }

    for _ in range(config.layers):
        heads = []
        for _ in range(config.heads_per_layer):
            heads.append({
                "Q": rng.normal(0.0, 0.40, size=(r, d)).astype(np.float64),
                "K": rng.normal(0.0, 0.40, size=(r, d)).astype(np.float64),
                "V": rng.normal(0.0, 0.32, size=(r, d)).astype(np.float64),
                "O": rng.normal(0.0, 0.32, size=(d, r)).astype(np.float64),
                "bq": rng.normal(0.0, 0.28, size=r).astype(np.float64),
                "bk": rng.normal(0.0, 0.28, size=r).astype(np.float64),
                "bv": rng.normal(0.0, 0.20, size=r).astype(np.float64),
            })
        units = [{
            "w": rng.normal(0.0, 0.40, size=d).astype(np.float64),
            "b": float(rng.normal(0.0, 0.32)),
            "a": rng.normal(0.0, 0.35, size=d).astype(np.float64),
        } for _ in range(config.units_per_layer)]
        layers.append({
            "attention_norm": norm_params(),
            "ffn_norm": norm_params(),
            "heads": heads,
            "units": units,
            "attention_bias": rng.normal(0.0, 0.10, size=d).astype(np.float64),
            "ffn_bias": rng.normal(0.0, 0.10, size=d).astype(np.float64),
        })

    final_norm = None
    if config.use_final_ln:
        # Include random signs as well as non-uniform magnitudes to test full generality
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=d)
        final_norm = {
            "gamma": (signs * rng.uniform(0.75, 1.25, size=d)).astype(np.float64),
            "beta": rng.normal(0.0, 0.12, size=d).astype(np.float64),
        }
    return layers, final_norm


def export_recovered_layers(layers: list[dict], basis: np.ndarray) -> list[dict]:
    """Lift recovered centered-coordinate layers into executable Pythia architectural slots."""
    d = basis.shape[0]
    exported = []
    for ly in layers:
        heads = []
        for h in ly["heads"]:
            heads.append({
                "Q": (np.asarray(h["Q"], dtype=np.float64) @ basis.T).astype(np.float64),
                "K": (np.asarray(h["K"], dtype=np.float64) @ basis.T).astype(np.float64),
                "V": (np.asarray(h["V"], dtype=np.float64) @ basis.T).astype(np.float64),
                "O": np.asarray(h["O"], dtype=np.float64).copy(),
                "bq": np.asarray(h["bq"], dtype=np.float64).copy(),
                "bk": np.asarray(h["bk"], dtype=np.float64).copy(),
                "bv": np.zeros(len(h["bq"]), dtype=np.float64),
            })
        exported.append({
            "attention_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "ffn_norm": {"gamma": np.ones(d, dtype=np.float64), "beta": np.zeros(d, dtype=np.float64)},
            "heads": heads,
            "units": [{
                "w": (np.asarray(u["w"], dtype=np.float64) @ basis.T).astype(np.float64),
                "b": float(u["b"]),
                "a": np.asarray(u["a"], dtype=np.float64).copy(),
            } for u in ly["units"]],
            "attention_bias": np.asarray(ly["c"], dtype=np.float64).copy(),
            "ffn_bias": np.zeros(d, dtype=np.float64),
        })
    return exported


class BlackBoxOracle:
    """Encapsulated pure IEEE-754 float64 black-box oracle (zero ground-truth exposure)."""

    def __init__(self, config: PythiaConfig, layers: list[dict], final_norm: dict | None = None):
        if config.use_final_ln and final_norm is None:
            raise ValueError("final_norm required when config.use_final_ln=True")
        self.config = config
        self.calls = 0
        self.tokens_queried = 0

        packed = []
        for ly in layers:
            packed.append({
                "ag": ly["attention_norm"]["gamma"].astype(np.float64),
                "ab": ly["attention_norm"]["beta"].astype(np.float64),
                "fg": ly["ffn_norm"]["gamma"].astype(np.float64),
                "fb": ly["ffn_norm"]["beta"].astype(np.float64),
                "Q": np.stack([h["Q"] for h in ly["heads"]], axis=0).astype(np.float64),
                "K": np.stack([h["K"] for h in ly["heads"]], axis=0).astype(np.float64),
                "V": np.stack([h["V"] for h in ly["heads"]], axis=0).astype(np.float64),
                "O": np.stack([h["O"] for h in ly["heads"]], axis=0).astype(np.float64),
                "bq": np.stack([h["bq"] for h in ly["heads"]], axis=0).astype(np.float64),
                "bk": np.stack([h["bk"] for h in ly["heads"]], axis=0).astype(np.float64),
                "bv": np.stack([h["bv"] for h in ly["heads"]], axis=0).astype(np.float64),
                "W": np.stack([u["w"] for u in ly["units"]], axis=0).astype(np.float64),
                "b": np.array([u["b"] for u in ly["units"]], dtype=np.float64),
                "A": np.stack([u["a"] for u in ly["units"]], axis=0).astype(np.float64),
                "att_bias": ly["attention_bias"].astype(np.float64),
                "ffn_bias": ly["ffn_bias"].astype(np.float64),
            })

        fn_g = None if final_norm is None else final_norm["gamma"].astype(np.float64)
        fn_b = None if final_norm is None else final_norm["beta"].astype(np.float64)
        use_fln = bool(config.use_final_ln)
        inv_sqrt_r = np.float64(1.0 / math.sqrt(config.head_dim))
        eps = np.float64(config.epsilon)
        angles = config.angles
        d = config.d

        def _forward_batch_impl(inputs_bnd: np.ndarray) -> np.ndarray:
            states = np.asarray(inputs_bnd, dtype=np.float64).copy()
            assert states.dtype == np.float64 and states.ndim == 3 and states.shape[2] == d
            B, n, _ = states.shape
            mask = np.triu(np.ones((n, n), dtype=bool), k=1) if n > 1 else None
            if n > 1:
                pos = np.arange(n, dtype=np.float64)
                cos_sin = [(np.cos(pos * th)[None, None, :], np.sin(pos * th)[None, None, :])
                           for th in angles]
            for ly in packed:
                centered = states - states.mean(axis=2, keepdims=True)
                base = centered / np.sqrt((centered * centered).mean(axis=2, keepdims=True) + eps)
                za = base * ly["ag"] + ly["ab"]
                if n == 1:
                    v = np.einsum("bnd,hrd->bhnr", za, ly["V"]) + ly["bv"][None, :, None, :]
                    att = np.einsum("bhnr,hdr->bnd", v, ly["O"]) + ly["att_bias"]
                else:
                    q = np.einsum("bnd,hrd->bhnr", za, ly["Q"]) + ly["bq"][None, :, None, :]
                    k = np.einsum("bnd,hrd->bhnr", za, ly["K"]) + ly["bk"][None, :, None, :]
                    v = np.einsum("bnd,hrd->bhnr", za, ly["V"]) + ly["bv"][None, :, None, :]
                    for i, (c, s) in enumerate(cos_sin):
                        qa, qb = q[:, :, :, 2 * i].copy(), q[:, :, :, 2 * i + 1].copy()
                        q[:, :, :, 2 * i] = c * qa - s * qb
                        q[:, :, :, 2 * i + 1] = s * qa + c * qb
                        ka, kb = k[:, :, :, 2 * i].copy(), k[:, :, :, 2 * i + 1].copy()
                        k[:, :, :, 2 * i] = c * ka - s * kb
                        k[:, :, :, 2 * i + 1] = s * ka + c * kb
                    scores = np.einsum("bhnr,bhmr->bhnm", q, k) * inv_sqrt_r
                    scores[:, :, mask] = -np.inf
                    scores -= scores.max(axis=3, keepdims=True)
                    w = np.exp(scores)
                    w /= w.sum(axis=3, keepdims=True)
                    ctx = np.einsum("bhnm,bhmr->bhnr", w, v)
                    att = np.einsum("bhnr,hdr->bnd", ctx, ly["O"]) + ly["att_bias"]
                zf = base * ly["fg"] + ly["fb"]
                pre = zf @ ly["W"].T + ly["b"]
                ffn = gelu_fp64(pre) @ ly["A"] + ly["ffn_bias"]
                states += att + ffn
            if use_fln:
                centered = states - states.mean(axis=2, keepdims=True)
                base = centered / np.sqrt((centered * centered).mean(axis=2, keepdims=True) + eps)
                states = base * fn_g + fn_b
            assert states.dtype == np.float64
            return states

        self._forward_batch_impl = _forward_batch_impl

    def forward_batch(self, inputs_bnd: np.ndarray) -> np.ndarray:
        arr = np.asarray(inputs_bnd, dtype=np.float64)
        assert arr.dtype == np.float64 and arr.ndim == 3 and arr.shape[2] == self.config.d
        self.calls += int(arr.shape[0])
        self.tokens_queried += int(arr.shape[0] * arr.shape[1])
        return self._forward_batch_impl(arr)

    def forward(self, inputs_dn: np.ndarray) -> np.ndarray:
        arr = np.asarray(inputs_dn, dtype=np.float64)
        assert arr.dtype == np.float64 and arr.ndim == 2 and arr.shape[0] == self.config.d
        return self.forward_batch(arr.T[None, :, :])[0].T


def _vandermonde_w0(points: int) -> np.ndarray:
    xs = np.array([2.0 ** (-i) for i in range(points)], dtype=np.float64)
    return np.linalg.inv(np.vander(xs, increasing=True))[0].astype(np.float64)


class RadialOracle:
    """Optimal finite-scale FP64 radial extrapolator for G0 and asymmetric first-source T_x."""

    def __init__(self, oracle: BlackBoxOracle, basis: np.ndarray, *,
                 eta0_g0: float = 512.0, points_g0: int = 5,
                 eta0_tx: float = 128.0, points_tx: int = 6, alpha_tx: float = 8.0):
        self.oracle = oracle
        self.basis = np.asarray(basis, dtype=np.float64)
        assert self.basis.dtype == np.float64
        self.eta0_g0 = float(eta0_g0)
        self.points_g0 = int(points_g0)
        self.eta0_tx = float(eta0_tx)
        self.points_tx = int(points_tx)
        self.alpha_tx = float(alpha_tx)
        self.g0_calls = 0
        self.tx_calls = 0
        self.is_tangent_projected = False
        self.out_dim = oracle.config.d

    def g0_batch(self, centered_bnp: np.ndarray, *, eta0: float | None = None,
                 points: int | None = None) -> np.ndarray:
        """centered_bnp: (B, n, p) -> returns G0(U Z) of shape (B, n, d)."""
        z = np.asarray(centered_bnp, dtype=np.float64)
        assert z.dtype == np.float64 and z.ndim == 3 and z.shape[2] == self.oracle.config.p
        self.g0_calls += int(z.shape[0])
        full = z @ self.basis.T
        e0 = self.eta0_g0 if eta0 is None else float(eta0)
        pts = self.points_g0 if points is None else int(points)
        weights = _vandermonde_w0(pts)
        etas = np.array([e0 * (2.0 ** i) for i in range(pts)], dtype=np.float64)
        out = np.zeros_like(full, dtype=np.float64)
        for eta, w in zip(etas, weights):
            q = eta * full
            out += w * (self.oracle.forward_batch(q) - q)
        assert out.dtype == np.float64
        return out

    def tx_batch(self, x_bp: np.ndarray, y_bp: np.ndarray, *,
                 eta0: float | None = None, points: int | None = None,
                 alpha: float | None = None) -> np.ndarray:
        """Asymmetric finite-scale first-source G1 readout:
             T_x(x, y) = lim_{eta->inf} (alpha/(alpha-1))*eta*(F(eta*Ux, eta*Uy)_1 - F(alpha*eta*Ux, eta*Uy)_1).
        x_bp, y_bp: (B, p) -> returns (B, d).
        """
        x = np.asarray(x_bp, dtype=np.float64)
        y = np.asarray(y_bp, dtype=np.float64)
        assert x.dtype == np.float64 and y.dtype == np.float64 and x.shape == y.shape
        B = x.shape[0]
        self.tx_calls += B
        fx = x @ self.basis.T  # (B, d)
        fy = y @ self.basis.T
        full = np.stack([fx, fy], axis=1)  # (B, 2, d)
        e0 = self.eta0_tx if eta0 is None else float(eta0)
        pts = self.points_tx if points is None else int(points)
        alp = self.alpha_tx if alpha is None else float(alpha)
        coeff = alp / (alp - 1.0)
        weights = _vandermonde_w0(pts)
        etas = np.array([e0 * (2.0 ** i) for i in range(pts)], dtype=np.float64)
        out = np.zeros((B, self.oracle.config.d), dtype=np.float64)
        for eta, w in zip(etas, weights):
            q1 = eta * full
            q2 = q1.copy()
            q2[:, 0, :] *= alp
            y1 = self.oracle.forward_batch(q1)[:, 1, :]
            y2 = self.oracle.forward_batch(q2)[:, 1, :]
            out += w * (coeff * eta) * (y1 - y2)
        assert out.dtype == np.float64
        return out


# ---------------- Pure-NumPy Hungarian Assignment (Zero SciPy Dependency) ---------------- #

def linear_sum_assignment_fp64(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cost = np.asarray(cost_matrix, dtype=np.float64)
    assert cost.ndim == 2
    n_rows, n_cols = cost.shape
    transposed = False
    if n_rows > n_cols:
        cost = cost.T
        n_rows, n_cols = cost.shape
        transposed = True
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    p = np.zeros(n_cols + 1, dtype=np.int64)
    way = np.zeros(n_cols + 1, dtype=np.int64)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, np.inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    row_ind = np.empty(n_rows, dtype=np.int64)
    col_ind = np.empty(n_rows, dtype=np.int64)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            row_ind[p[j] - 1] = p[j] - 1
            col_ind[p[j] - 1] = j - 1
    if transposed:
        return col_ind, row_ind
    return row_ind, col_ind


# ---------------- End-to-End Held-Out & Canonical Effective Parameter Verification ---------------- #

def _unique_angle_groups(angles: tuple) -> list[tuple[float, list[int]]]:
    groups: list[tuple[float, list[int]]] = []
    for pair, a in enumerate(angles):
        found = next((g for g in groups if abs(g[0] - float(a)) < 1e-12), None)
        if found is None:
            groups.append((float(a), [pair]))
        else:
            found[1].append(pair)
    return groups


def _head_effective_vec(head: dict, normalizer: dict, basis: np.ndarray,
                        angles: tuple, centered_output: bool = False) -> np.ndarray:
    gamma, beta = normalizer["gamma"], normalizer["beta"]
    r = len(head["bq"])
    inv_sr = 1.0 / math.sqrt(r)
    Q = np.column_stack(((np.asarray(head["Q"]) * gamma) @ basis, np.asarray(head["Q"]) @ beta + head["bq"]))
    K = np.column_stack(((np.asarray(head["K"]) * gamma) @ basis, np.asarray(head["K"]) @ beta + head["bk"]))
    val = np.asarray(head["O"]) @ ((np.asarray(head["V"]) * gamma) @ basis)
    if centered_output:
        val = basis.T @ (val - val.mean(axis=0, keepdims=True))
    groups = _unique_angle_groups(angles)
    rotary = []
    p1 = Q.shape[1]
    for _, pairs in groups:
        C_g = np.zeros((p1, p1), dtype=np.float64)
        S_g = np.zeros((p1, p1), dtype=np.float64)
        for j in pairs:
            q1, q2 = Q[2 * j], Q[2 * j + 1]
            k1, k2 = K[2 * j], K[2 * j + 1]
            C_g += (np.outer(q1, k1) + np.outer(q2, k2)) * inv_sr
            S_g += (np.outer(q1, k2) - np.outer(q2, k1)) * inv_sr
        rotary.extend([C_g, S_g])
    static = (Q[2 * len(angles):].T @ K[2 * len(angles):, :-1]) * inv_sr
    return np.concatenate([x.ravel() for x in [val, static, *rotary]])


def _unit_effective_vec(unit: dict, normalizer: dict, basis: np.ndarray,
                        centered_output: bool = False) -> np.ndarray:
    w, gamma, beta = np.asarray(unit["w"]), normalizer["gamma"], normalizer["beta"]
    a = np.asarray(unit["a"])
    if centered_output:
        a = basis.T @ (a - a.mean())
    return np.r_[(w * gamma) @ basis, float(w @ beta + unit["b"]), a]


def _layer_combined_bias(layer: dict) -> np.ndarray:
    norm = layer["attention_norm"]
    c = np.asarray(layer["attention_bias"], dtype=np.float64) + np.asarray(layer["ffn_bias"], dtype=np.float64)
    for h in layer["heads"]:
        c = c + np.asarray(h["O"]) @ (np.asarray(h["V"]) @ norm["beta"] + h["bv"])
    return c


def _matched_max_abs(left: list[np.ndarray], right: list[np.ndarray]) -> float:
    dist = np.asarray([[float(np.max(np.abs(x - y))) for y in right] for x in left], dtype=np.float64)
    rows, cols = linear_sum_assignment_fp64(dist)
    return float(np.max(dist[rows, cols]))


def verify_end_to_end(
    config: PythiaConfig,
    target_layers: list[dict],
    recovered_layers: list[dict],
    *,
    target_final_norm: dict | None = None,
    recovered_final_norm: dict | None = None,
    seed: int = 2871,
    extra_long_lengths: tuple[int, ...] = (),
) -> dict:
    """Exact Archive/Pythia 48-case held-out validation + optional long-sequence tests
    + layer-by-layer canonical effective parameter comparison (post-recovery audit ONLY).
    """
    rng = np.random.default_rng(seed)
    basis = helmert_basis_fp64(config.d)
    target_oracle = BlackBoxOracle(config, target_layers, target_final_norm)
    pred_oracle = BlackBoxOracle(config, recovered_layers, recovered_final_norm)

    cases = []
    for n in (1, 2, 5, 9):
        for scale in (0.03, 0.3, 1.0, 5.0):
            for variant in ("random", "mean_shift", "small_variance"):
                arr = rng.normal(size=(config.d, n)).astype(np.float64) * scale
                if variant == "mean_shift":
                    arr += rng.normal(size=(1, n)) * 2.0
                elif variant == "small_variance":
                    arr = arr * 1e-5 + rng.normal(size=(1, n))
                expected = target_oracle.forward(arr)
                actual = pred_oracle.forward(arr)
                err = float(np.max(np.abs(expected - actual)))
                allowed = 1e-8 + 1e-6 * float(np.max(np.abs(expected)))
                cases.append({
                    "tokens": n, "input_scale": scale, "variant": variant,
                    "max_abs_error": err, "tolerance": allowed,
                    "pass": bool(err <= allowed),
                })

    long_cases = []
    for n in extra_long_lengths:
        for scale in (0.3, 1.0):
            arr = rng.normal(size=(config.d, n)).astype(np.float64) * scale
            expected = target_oracle.forward(arr)
            actual = pred_oracle.forward(arr)
            err = float(np.max(np.abs(expected - actual)))
            allowed = 1e-8 + 1e-6 * float(np.max(np.abs(expected)))
            long_cases.append({
                "tokens": n, "input_scale": scale, "variant": "long_random",
                "max_abs_error": err, "tolerance": allowed,
                "pass": bool(err <= allowed),
            })

    # Layer-by-layer canonical effective parameter errors
    # Behind Final LN, the mean direction 1_d of every output is strictly unobservable (gauge-invariant)
    centered_out = bool(config.use_final_ln)
    per_layer = []
    t_biases = [_layer_combined_bias(ly) for ly in target_layers]
    r_biases = [_layer_combined_bias(ly) for ly in recovered_layers]
    for slot, (t_ly, r_ly) in enumerate(zip(target_layers, recovered_layers)):
        h_err = _matched_max_abs(
            [_head_effective_vec(h, t_ly["attention_norm"], basis, config.angles, centered_out) for h in t_ly["heads"]],
            [_head_effective_vec(h, r_ly["attention_norm"], basis, config.angles, centered_out) for h in r_ly["heads"]],
        )
        u_err = _matched_max_abs(
            [_unit_effective_vec(u, t_ly["ffn_norm"], basis, centered_out) for u in t_ly["units"]],
            [_unit_effective_vec(u, r_ly["ffn_norm"], basis, centered_out) for u in r_ly["units"]],
        )
        b_err = float(np.max(np.abs(basis.T @ (t_biases[slot] - r_biases[slot]))))
        per_layer.append({
            "layer": slot + 1,
            "head_max_abs_error": h_err,
            "ffn_max_abs_error": u_err,
            "centered_bias_max_abs_error": b_err,
        })

    if centered_out:
        total_bias_err = float(np.max(np.abs(basis.T @ (np.sum(t_biases, axis=0) - np.sum(r_biases, axis=0)))))
    else:
        total_bias_err = float(np.max(np.abs(np.sum(t_biases, axis=0) - np.sum(r_biases, axis=0))))

    final_norm_err = 0.0
    if config.use_final_ln:
        final_norm_err = float(max(
            np.max(np.abs(target_final_norm["gamma"] - recovered_final_norm["gamma"])),
            np.max(np.abs(target_final_norm["beta"] - recovered_final_norm["beta"])),
        ))

    param_err = max(
        total_bias_err,
        final_norm_err,
        *(max(row["head_max_abs_error"], row["ffn_max_abs_error"], row["centered_bias_max_abs_error"])
          for row in per_layer),
    )

    passed_48 = sum(1 for c in cases if c["pass"])
    passed_long = sum(1 for c in long_cases if c["pass"])
    all_pass = (passed_48 == len(cases)) and (passed_long == len(long_cases)) and (param_err <= 1e-6)
    return {
        "pass": bool(all_pass),
        "held_out_48_passed": passed_48,
        "held_out_48_total": len(cases),
        "max_abs_output_error_48": max(c["max_abs_error"] for c in cases),
        "long_seq_passed": passed_long,
        "long_seq_total": len(long_cases),
        "max_abs_output_error_long": max((c["max_abs_error"] for c in long_cases), default=0.0),
        "max_abs_effective_parameter_error": param_err,
        "effective_parameter_tolerance": 1e-6,
        "total_bias_max_abs_error": total_bias_err,
        "final_norm_max_abs_error": final_norm_err,
        "per_layer": per_layer,
        "cases": cases,
        "long_cases": long_cases,
    }
