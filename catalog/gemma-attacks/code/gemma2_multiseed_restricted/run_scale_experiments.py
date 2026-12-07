"""Scale validation of output-matrix recovery for random GeGLU Gemma 1 / Gemma 2.

The oracle alone can read model weights. Recovery routines receive only full outputs,
rounded top-k logprobs, or top-1 token IDs under attacker-chosen token biases. Model
weights are used exclusively for alignment and held-out evaluation.

Bias conventions for Gemma 2:
  pre:  score = cap * tanh((raw + bias) / cap)
  post: score = cap * tanh(raw / cap) + bias
Gemma 1 has no final cap, so pre and post are mathematically identical.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PACKAGE_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = PACKAGE_ROOT / "configs" / "model_configs.json"
CONFIGS = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
SCALE_CONFIG = CONFIGS["method_A_extension"]["scale_d128"]
SHARED = SCALE_CONFIG["shared"]
MODEL_CONFIGS = SCALE_CONFIG["models"]
import model_common as C  # noqa: E402
import reference_topk_top1 as small  # noqa: E402

K = SHARED["topk"]
DECIMALS = SHARED["logprob_decimals"]
CAP = MODEL_CONFIGS["gemma2"]["final_cap"]
N = SHARED["n_prompts"]
D = SHARED["d"]
V = SHARED["V"]
T = SHARED["T"]
BISECT_STEPS = SHARED["top1_bisection_steps"]
TOP1_BOUND = SHARED["top1_search_bound"]
REFINE_ITERS = SHARED["post_refinement_iterations"]
REFINE_STARTS = SHARED["post_refinement_starts"]


def center_rows(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=1, keepdims=True)


def logsoftmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def factor_metrics(y: np.ndarray, e_true: np.ndarray, d: int):
    """The vocabulary-centered observed matrix is n prompts by V tokens."""
    u, s, _ = np.linalg.svd(y.T, full_matrices=False)
    what = u[:, :d] * s[:d]
    metrics = C.align_metrics(what, e_true, project=True)
    ratios = s[:-1] / np.maximum(s[1:], 1e-300)
    limit = min(len(ratios), max(1, y.T.shape[0] // 2))
    d_hat = int(np.argmax(ratios[:limit]) + 1)
    return what, s, {
        **metrics,
        "estimated_d": d_hat,
        "singular_ratio_at_d": float(s[d - 1] / max(s[d], 1e-300)),
    }


def heldout_projection_error(what: np.ndarray, raw_heldout: np.ndarray) -> float:
    y = center_rows(raw_heldout)
    u, _, _ = np.linalg.svd(what, full_matrices=False)
    residual = y - (y @ u) @ u.T
    return float(np.linalg.norm(residual) / np.linalg.norm(y))


def result_record(metrics, what, raw_heldout, **extra):
    return {
        **metrics,
        "heldout_raw_centered_projection_rel": heldout_projection_error(what, raw_heldout),
        **extra,
    }


def raw_forward(model, prompts) -> np.ndarray:
    """Oracle-internal batch forward; these rows are never passed to recovery."""
    _, h, _ = model.forward(prompts, return_hidden=True)
    return np.asarray(h[:, -1, :] @ model.E.T, dtype=np.float64)


class BatchOracle:
    """Batched deterministic oracle, with logical rather than cached query counts."""

    def __init__(self, raw: np.ndarray, cap: float | None, decimals: int = DECIMALS):
        self.raw = np.asarray(raw, dtype=np.float64)
        self.cap = cap
        self.decimals = decimals
        self.topk_queries = 0
        self.top1_queries = 0

    @property
    def n(self):
        return self.raw.shape[0]

    @property
    def v(self):
        return self.raw.shape[1]

    def scores(self, bias: np.ndarray, order: str) -> np.ndarray:
        if self.cap is None or order == "identity":
            return self.raw + bias
        if order == "pre":
            return self.cap * np.tanh((self.raw + bias) / self.cap)
        if order == "post":
            return self.cap * np.tanh(self.raw / self.cap) + bias
        raise ValueError(order)

    def topk(self, bias: np.ndarray, order: str, k: int = K):
        self.topk_queries += self.n
        scores = self.scores(bias, order)
        # Random continuous logits make cross-method tie differences negligible. The
        # returned top-k values are rounded exactly as in the original scalar oracle.
        ids = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        selected = np.take_along_axis(scores, ids, axis=1)
        order_within = np.argsort(-selected, axis=1, kind="stable")
        ids = np.take_along_axis(ids, order_within, axis=1)
        lp = logsoftmax(scores)
        if self.decimals is not None:
            lp = np.round(lp, self.decimals)
        return ids, lp

    def top1_bisect(self, order: str, bound: float = TOP1_BOUND,
                    steps: int = BISECT_STEPS):
        """Vectorized exact simulation of the scalar top-1-ID bisection protocol.

        The unmodified original argmax r remains the strongest unboosted token. For
        target i != r, i wins precisely when S_i+b > S_r (with the same index tie rule
        as np.argmax). Thus all n*(V-1) bisections can run together without changing
        the logical number of attacker queries.
        """
        n, v = self.raw.shape
        zero = np.zeros_like(self.raw)
        capped_or_raw = self.scores(zero, order)
        refs = np.argmax(capped_or_raw, axis=1)
        # Pre-cap biasing preserves the ordering of raw+bias, not capped(raw)+bias.
        # Post-cap and identity biasing directly add b to the baseline scores.
        scores = self.raw if order == "pre" else capped_or_raw
        ref_scores = scores[np.arange(n), refs]
        token_ids = np.broadcast_to(np.arange(v)[None, :], (n, v))
        lo = np.zeros((n, v), dtype=np.float64)
        hi = np.full((n, v), float(bound), dtype=np.float64)
        ever_won = np.zeros((n, v), dtype=bool)
        rows = np.arange(n)[:, None]
        for _ in range(steps):
            mid = (lo + hi) / 2.0
            target_scores = scores + mid
            won = (target_scores > ref_scores[:, None]) | (
                (target_scores == ref_scores[:, None]) & (token_ids < refs[:, None])
            )
            won[rows[:, 0], refs] = False
            hi = np.where(won, mid, hi)
            lo = np.where(won, lo, mid)
            ever_won |= won
        relative = -(lo + hi) / 2.0
        relative[rows[:, 0], refs] = 0.0
        nonref = token_ids != refs[:, None]
        failures = np.argwhere(nonref & ~ever_won)
        self.top1_queries += n * (1 + (v - 1) * steps)
        return refs, relative, failures


def _targets_excluding(v: int, refs: np.ndarray, excluded_count: int = 1):
    """Targets in token order, excluding the first excluded_count reference tokens."""
    n = len(refs)
    ids = np.broadcast_to(np.arange(v)[None, :], (n, v))
    if excluded_count == 1:
        keep = ids != refs[:, None]
    else:
        raise ValueError("Only one excluded token is needed")
    return ids[keep].reshape(n, v - excluded_count)


def _group_matrix(targets: np.ndarray, group_size: int):
    n, count = targets.shape
    groups = math.ceil(count / group_size)
    padded = np.full((n, groups * group_size), -1, dtype=int)
    padded[:, :count] = targets
    return padded.reshape(n, groups, group_size), groups


def _set_group_bias(bias: np.ndarray, tokens: np.ndarray, value: float):
    n, width = tokens.shape
    for slot in range(width):
        token = tokens[:, slot]
        valid = token >= 0
        bias[np.arange(n)[valid], token[valid]] = value


def _presence(ids: np.ndarray, n: int, v: int):
    present = np.zeros((n, v), dtype=bool)
    np.put_along_axis(present, ids, True, axis=1)
    return present


def collect_topk_relative_batch(oracle: BatchOracle, order: str, promote_bias: float,
                                k: int = K):
    """One-bias top-k differences; supports identity and post-cap scoring."""
    n, v = oracle.n, oracle.v
    zero = np.zeros((n, v))
    ids, lp = oracle.topk(zero, order, k)
    refs = ids[:, 0].copy()
    targets = _targets_excluding(v, refs)
    grouped, groups = _group_matrix(targets, k - 1)
    deltas = np.full((n, v), np.nan)
    failures = []
    rows = np.arange(n)
    for group_index in range(groups):
        tokens = grouped[:, group_index]
        bias = np.zeros((n, v))
        _set_group_bias(bias, tokens, promote_bias)
        ids, lp = oracle.topk(bias, order, k)
        present = _presence(ids, n, v)
        for slot in range(k - 1):
            token = tokens[:, slot]
            valid = token >= 0
            ok = valid & present[rows, np.maximum(token, 0)] & present[rows, refs]
            for x in np.flatnonzero(valid & ~ok):
                failures.append({"prompt": int(x), "token": int(token[x]),
                                 "returned": ids[x].tolist()})
            use = np.flatnonzero(ok)
            if len(use):
                deltas[use, token[use]] = lp[use, token[use]] - lp[use, refs[use]]
    return refs, deltas, failures


def collect_topk_multibias_pre_batch(oracle: BatchOracle,
                                     bias_levels: tuple[float, ...], k: int = K):
    """Batched equivalent of the original three-level pre-cap response collection."""
    n, v = oracle.n, oracle.v
    zero = np.zeros((n, v))
    ids, _ = oracle.topk(zero, "pre", k)
    ref0, ref1 = ids[:, 0].copy(), ids[:, 1].copy()
    ordinary = _targets_excluding(v, ref0)
    grouped, groups = _group_matrix(ordinary, k - 1)
    deltas = np.full((len(bias_levels), n, v), np.nan)
    failures = []
    rows = np.arange(n)
    for level, value in enumerate(bias_levels):
        # Ordinary targets use the original top token as their unmodified reference.
        for group_index in range(groups):
            tokens = grouped[:, group_index]
            bias = np.zeros((n, v))
            _set_group_bias(bias, tokens, value)
            ids, lp = oracle.topk(bias, "pre", k)
            present = _presence(ids, n, v)
            for slot in range(k - 1):
                token = tokens[:, slot]
                valid = token >= 0
                safe_token = np.maximum(token, 0)
                ok = valid & present[rows, safe_token] & present[rows, ref0]
                for x in np.flatnonzero(valid & ~ok):
                    failures.append({"prompt": int(x), "level": value,
                                     "token": int(token[x]), "reference": int(ref0[x])})
                use = np.flatnonzero(ok)
                if len(use):
                    deltas[level, use, token[use]] = lp[use, token[use]] - lp[use, ref0[use]]
        # ref0 itself needs ref1 as an unmodified auxiliary reference.
        bias = np.zeros((n, v))
        bias[rows, ref0] = value
        ids, lp = oracle.topk(bias, "pre", k)
        present = _presence(ids, n, v)
        ok = present[rows, ref0] & present[rows, ref1]
        for x in np.flatnonzero(~ok):
            failures.append({"prompt": int(x), "level": value,
                             "token": int(ref0[x]), "reference": int(ref1[x])})
        use = np.flatnonzero(ok)
        deltas[level, use, ref0[use]] = lp[use, ref0[use]] - lp[use, ref1[use]]
    return (ref0, ref1), deltas, failures


def recover_raw_from_bias_response_batch(deltas: np.ndarray, cap: float,
                                         bias_levels: tuple[float, ...],
                                         raw_bound: float = 64.0,
                                         grid_points: int = 161):
    """Vectorized grid + golden-section fit; no ground-truth initialization."""
    levels, n, v = deltas.shape
    if levels < 3:
        raise ValueError("At least three bias levels are required")
    flat = deltas.reshape(levels, -1)
    valid = np.all(np.isfinite(flat), axis=0)
    m = int(valid.sum())
    raw_flat = np.full(flat.shape[1], np.nan)
    if m == 0:
        return raw_flat.reshape(n, v), [], 0
    observed = flat[:, valid].T
    target = observed[:, 1:] - observed[:, :1]
    b = np.asarray(bias_levels, dtype=float)
    grid = np.linspace(-raw_bound, raw_bound, grid_points)

    def objective(z, target_rows):
        responses = cap * np.tanh((z[..., None] + b) / cap)
        diff = responses[..., 1:] - responses[..., :1]
        residual = diff - target_rows
        return np.sum(residual * residual, axis=-1)

    best_value = np.full(m, np.inf)
    best_index = np.zeros(m, dtype=int)
    chunk = 4096
    for start in range(0, m, chunk):
        stop = min(m, start + chunk)
        z = np.broadcast_to(grid[None, :], (stop - start, grid_points))
        # Process grid points in a compact (rows, grid, levels) broadcast.
        responses = cap * np.tanh((z[..., None] + b) / cap)
        diff = responses[..., 1:] - responses[..., :1]
        residual = diff - target[start:stop, None, :]
        values = np.sum(residual * residual, axis=-1)
        idx = np.argmin(values, axis=1)
        best_index[start:stop] = idx
        best_value[start:stop] = values[np.arange(stop - start), idx]

    left = grid[np.maximum(best_index - 1, 0)]
    right = grid[np.minimum(best_index + 1, grid_points - 1)]
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    c = right - invphi * (right - left)
    d = left + invphi * (right - left)
    fc = objective(c, target)
    fd = objective(d, target)
    for _ in range(56):
        choose_left = fc < fd
        new_right = np.where(choose_left, d, right)
        new_d = np.where(choose_left, c, d)
        new_fd = np.where(choose_left, fc, fd)
        new_c = np.where(choose_left, c, d)
        new_fc = np.where(choose_left, fc, fd)
        new_left = np.where(choose_left, left, c)
        c_compute = new_right - invphi * (new_right - new_left)
        d_compute = new_left + invphi * (new_right - new_left)
        c = np.where(choose_left, c_compute, new_c)
        d = np.where(choose_left, new_d, d_compute)
        fc = np.where(choose_left, objective(c, target), new_fc)
        fd = np.where(choose_left, new_fd, objective(d, target))
        left, right = new_left, new_right
    raw_flat[valid] = (left + right) / 2.0
    boundary = np.argwhere(valid.reshape(n, v) & np.isin(
        np.arange(n * v).reshape(n, v), np.flatnonzero(valid)[
            (best_index == 0) | (best_index == grid_points - 1)]))
    return raw_flat.reshape(n, v), boundary.tolist(), m


def inverse_cap_matrix(relative: np.ndarray, refs: np.ndarray, cap: float,
                       order: str, promote_bias: float):
    """Initial raw-relative matrix at zero capped reference, projected to feasibility."""
    rows = []
    for x in range(len(relative)):
        ref = int(refs[x])
        observed = relative[x].copy()
        mask = np.isfinite(observed)
        mask[ref] = False
        t = observed.copy()
        if order == "post":
            t[mask] -= promote_bias
        lo = max(-cap, -cap - float(t[mask].min()))
        hi = min(cap, cap - float(t[mask].max()))
        a = float(np.clip(0.0, lo + 1e-8, hi - 1e-8))
        out = np.zeros(relative.shape[1])
        out[mask] = cap * np.arctanh(np.clip((a + t[mask]) / cap, -1 + 1e-13, 1 - 1e-13))
        out[mask] -= cap * np.arctanh(np.clip(a / cap, -1 + 1e-13, 1 - 1e-13))
        rows.append(out)
    return np.asarray(rows)


def naive_latent_initial_metrics(refs, observed, e_true, cap, order, promote_bias, d):
    initial = inverse_cap_matrix(observed, refs, cap, order, promote_bias)
    return factor_metrics(center_rows(initial), e_true, d)[2]


def full_output_scenarios(model_name: str, raw: np.ndarray, raw_heldout: np.ndarray,
                          e_true: np.ndarray, cap: float | None, d: int):
    scores = raw if cap is None else cap * np.tanh(raw / cap)
    lp = logsoftmax(scores)
    observed_logit = np.round(scores, DECIMALS)
    observed_lp = np.round(lp, DECIMALS)
    observed_prob = np.exp(lp)  # full FP64 probabilities, never decimal-rounded

    def invert(rows):
        if cap is None:
            return rows.copy()
        return cap * np.arctanh(np.clip(rows / cap, -1 + 1e-13, 1 - 1e-13))

    scenarios = {}
    for interface, observed in (("full_logit", observed_logit),
                                ("full_logprob", observed_lp),
                                ("full_probability_fp64", np.log(observed_prob))):
        # Only the full capped-logit interface can be inverted directly. A naive
        # logprob/probability control stays in its observed space; inversion there
        # requires the unknown per-prompt softmax constant handled below.
        z = invert(observed) if interface == "full_logit" else observed.copy()
        what, _, metrics = factor_metrics(center_rows(z), e_true, d)
        scenarios[interface + ("_inverse" if cap is not None and interface == "full_logit"
                               else "_naive")] = result_record(
            metrics, what, raw_heldout, oracle_queries=len(raw),
            queries_per_prompt=1,
            output_precision=("FP64 probabilities" if interface == "full_probability_fp64"
                              else f"{DECIMALS} decimal places"))
        if cap is not None and interface != "full_logit":
            print(f"  {model_name} {interface}: alternating unknown softmax constants", flush=True)
            corrected, history = alternating_softmax_constants(
                observed, d, cap, e_true, iterations=12, starts=13)
            final = history[-1]
            corrected_metrics = {key: final[key] for key in (
                "rel", "maxabs", "subspace_sin", "estimated_d", "singular_ratio_at_d")}
            scenarios[interface + "_alternating"] = result_record(
                corrected_metrics, corrected, raw_heldout,
                oracle_queries=len(raw), queries_per_prompt=1,
                iterations=12, starts=13, refinement_history=history)
    return scenarios


def alternating_softmax_constants(qlp: np.ndarray, d: int, cap: float,
                                  e_true: np.ndarray, iterations: int, starts: int,
                                  initial_basis: np.ndarray | None = None):
    """Alternating correction with an optional black-box initial subspace.

    Explicit multiplication by P=I-11^T/V is replaced by the algebraically
    equivalent row-mean subtraction. This reduces local diagnostic runtime without
    changing the residual geometry or the optimizer's starting grid.
    """
    if initial_basis is None:
        u0, _, _ = np.linalg.svd(center_rows(qlp).T, full_matrices=False)
        basis = u0[:, :d]
    else:
        basis = initial_basis.copy()
    history = []
    what = None
    for iteration in range(1, iterations + 1):
        z_rows = np.zeros_like(qlp)
        mean_residual = 0.0
        for i in range(qlp.shape[0]):
            lp = qlp[i]

            def residual(cx):
                z = cap * np.arctanh(np.clip((lp + cx) / cap, -1 + 1e-13, 1 - 1e-13))
                zp = z - z.mean()
                r = zp - basis @ (basis.T @ zp)
                return float(r @ r)

            best = (np.inf, 0.0)
            for x0 in np.linspace(-15, 15, starts):
                opt = minimize_scalar(residual, bounds=(x0 - 2.5, x0 + 2.5),
                                      method="bounded", options={"xatol": 1e-11})
                if opt.fun < best[0]:
                    best = (float(opt.fun), float(opt.x))
            mean_residual += best[0]
            z_rows[i] = cap * np.arctanh(np.clip(
                (lp + best[1]) / cap, -1 + 1e-13, 1 - 1e-13))
        y = center_rows(z_rows).T
        u, s, _ = np.linalg.svd(y, full_matrices=False)
        basis = u[:, :d]
        what = basis * s[:d]
        metrics = C.align_metrics(what, e_true, project=True)
        ratios = s[:-1] / np.maximum(s[1:], 1e-300)
        limit = min(len(ratios), max(1, y.shape[0] // 2))
        history.append({
            "iteration": iteration,
            **metrics,
            "estimated_d": int(np.argmax(ratios[:limit]) + 1),
            "singular_ratio_at_d": float(s[d - 1] / max(s[d], 1e-300)),
            "mean_projection_residual": float(mean_residual / qlp.shape[0]),
        })
        print(f"    full-output refine {iteration}: rel={metrics['rel']:.3e}", flush=True)
    return what, history


def save_json(path: Path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def clean_refinement(detail):
    return {"initial": detail["initial"], "history": detail["history"]}


def run_crosscheck():
    """Compare batched oracles and fits to the original scalar implementation."""
    print("Cross-checking batched implementation against original small-model code", flush=True)
    cfg = C.Cfg(d=32, V=128, L=4, H=4, KV=2, m=64, swa=4,
                local_global=(1, 1), dual_norm=True, attn_cap=50.0,
                final_cap=30.0, seed=13)
    model = C.Transformer(cfg)
    prompts = C.rand_prompts(4, 6, cfg.V, seed=11)
    raw = raw_forward(model, prompts)
    batch = BatchOracle(raw, cfg.final_cap)
    original = small.Gemma2Oracle(model, cfg.final_cap, decimals=8)

    comparison = {}
    for order in ("pre", "post"):
        refs0, outputs0, failures0 = small.top1_relative_logits(
            original, prompts, order, 64.0, [30])
        refs1, output1, failures1 = batch.top1_bisect(order, 64.0, 30)
        comparison[f"top1_{order}"] = {
            "reference_ids_equal": bool(np.array_equal(refs0, refs1)),
            "max_abs_difference": float(np.max(np.abs(outputs0[30] - output1))),
            "original_failures": len(failures0), "batch_failures": len(failures1),
        }

    levels = (16.0, 24.0, 32.0)
    delta0, failures0 = small.collect_topk_multibias_pre(
        original, prompts, 5, levels)
    _, delta1, failures1 = collect_topk_multibias_pre_batch(batch, levels)
    comparison["topk_pre"] = {
        "max_abs_difference": float(np.nanmax(np.abs(delta0 - delta1))),
        "nan_masks_equal": bool(np.array_equal(np.isnan(delta0), np.isnan(delta1))),
        "original_failures": len(failures0), "batch_failures": len(failures1),
    }
    raw0, boundary0 = small.recover_raw_from_bias_response(delta0, 30.0, levels)
    raw1, boundary1, _ = recover_raw_from_bias_response_batch(delta1, 30.0, levels)
    comparison["pre_response_fit"] = {
        "max_abs_raw_difference": float(np.max(np.abs(raw0 - raw1))),
        "original_boundary_count": len(boundary0), "batch_boundary_count": len(boundary1),
    }

    refs0, delta0, failures0 = small.collect_topk_relative(
        original, prompts, "post", 5, 20.0)
    refs1, delta1, failures1 = collect_topk_relative_batch(batch, "post", 20.0)
    comparison["topk_post"] = {
        "reference_ids_equal": bool(np.array_equal(refs0, refs1)),
        "max_abs_difference": float(np.nanmax(np.abs(delta0 - delta1))),
        "nan_masks_equal": bool(np.array_equal(np.isnan(delta0), np.isnan(delta1))),
        "original_failures": len(failures0), "batch_failures": len(failures1),
    }
    passed = all(item.get("max_abs_difference", 0.0) < 1e-9 for item in comparison.values())
    # The independent scalar and vectorized scalar minimizers may select points
    # differing by a few 1e-8 under 8-decimal logprob quantization.
    passed = passed and all(item.get("max_abs_raw_difference", 0.0) < 5e-8
                            for item in comparison.values())
    comparison["passed"] = bool(passed)
    return comparison


def model_config(name: str):
    if name not in MODEL_CONFIGS:
        raise ValueError(name)
    return C.Cfg(d=D, V=V, **MODEL_CONFIGS[name])


def run_model(name: str, output_path: Path, payload: dict):
    started = time.time()
    cfg = model_config(name)
    model = C.Transformer(cfg)
    prompts = C.rand_prompts(N, T, V, seed=11)
    heldout = C.rand_prompts(48, T, V, seed=2026)
    raw = raw_forward(model, prompts)
    raw_heldout = raw_forward(model, heldout)
    cap = cfg.final_cap
    capped = raw if cap is None else cap * np.tanh(raw / cap)
    record = {
        "config": {
            "d": D, "V": V, "n": N, "L": cfg.L, "T": T, "H": cfg.H,
            "KV": cfg.KV, "m": cfg.m, "swa": cfg.swa,
            "local_global": cfg.local_global, "dual_norm": cfg.dual_norm,
            "attention_cap": cfg.attn_cap, "final_cap": cap, "seed": cfg.seed,
            "activation": "GeGLU with tanh-approximated GELU",
            "dtype": "float64", "topk": K, "logprob_decimals": DECIMALS,
            "bias_order_note": ("pre=post because final_cap=None" if cap is None else
                                "pre and post evaluated separately"),
        },
        "raw_diagnostic": {
            "min": float(raw.min()), "max": float(raw.max()),
            "std": float(raw.std()),
            "abs_percentiles_50_90_99_100": np.percentile(
                np.abs(raw), [50, 90, 99, 100]).tolist(),
            "fraction_abs_raw_above_cap": (float(np.mean(np.abs(raw) > cap))
                                            if cap is not None else None),
            "centered_hidden_numeric_rank": D,
        },
        "scenarios": {},
    }
    payload["models"][name] = record
    save_json(output_path, payload)

    print(f"\n{name}: full-output experiments", flush=True)
    record["scenarios"].update(full_output_scenarios(
        name, raw, raw_heldout, model.E, cap, D))
    save_json(output_path, payload)

    oracle = BatchOracle(raw, cap)
    if cap is None:
        print(f"\n{name}: top-k identity scoring (one run; pre=post)", flush=True)
        before = oracle.topk_queries
        refs, observed, failures = collect_topk_relative_batch(
            oracle, "identity", promote_bias=60.0)
        relative = observed - 60.0
        relative[np.arange(N), refs] = 0.0
        if failures:
            result = {"status": "coverage_failed", "coverage_failures": len(failures),
                      "failure_examples": failures[:10],
                      "oracle_queries": oracle.topk_queries - before}
        else:
            what, _, metrics = factor_metrics(center_rows(relative), model.E, D)
            result = result_record(
                metrics, what, raw_heldout, status="completed",
                oracle_queries=oracle.topk_queries - before,
                queries_per_prompt=(oracle.topk_queries - before) / N,
                coverage_failures=0, promote_bias=60.0,
                bias_order_equivalence="The same recovered matrix applies to pre and post.")
        record["scenarios"]["topk_identity_pre_equals_post"] = result
        save_json(output_path, payload)

        print(f"\n{name}: top-1 identity bisection (one run; pre=post)", flush=True)
        before = oracle.top1_queries
        refs, relative, failures = oracle.top1_bisect("identity")
        if len(failures):
            result = {"status": "search_failed", "coverage_failures": len(failures),
                      "failure_examples": failures[:10].tolist(),
                      "oracle_queries": oracle.top1_queries - before}
        else:
            what, _, metrics = factor_metrics(center_rows(relative), model.E, D)
            result = result_record(
                metrics, what, raw_heldout, status="completed",
                oracle_queries=oracle.top1_queries - before,
                queries_per_prompt=(oracle.top1_queries - before) / N,
                bisection_steps=BISECT_STEPS, search_bound=TOP1_BOUND,
                coverage_failures=0,
                bias_order_equivalence="The same recovered matrix applies to pre and post.")
        record["scenarios"]["top1_identity_pre_equals_post"] = result
        save_json(output_path, payload)
    else:
        print(f"\n{name}: top-k pre-bias response curves", flush=True)
        attempts = []
        total_queries = 0
        selected = None
        for levels in ((32.0, 40.0, 48.0), (40.0, 48.0, 56.0), (48.0, 56.0, 64.0)):
            before = oracle.topk_queries
            _, observed, failures = collect_topk_multibias_pre_batch(oracle, levels)
            used = oracle.topk_queries - before
            total_queries += used
            attempts.append({"bias_levels": levels, "coverage_failures": len(failures),
                             "oracle_queries": used,
                             "failure_examples": failures[:5]})
            print(f"  bias levels {levels}: coverage failures={len(failures)}", flush=True)
            selected = (levels, observed, failures)
            if not failures:
                break
        levels, observed, failures = selected
        record["config"]["pre_topk_bias_levels"] = levels
        if failures:
            result = {"status": "coverage_failed", "coverage_failures": len(failures),
                      "attempts": attempts, "oracle_queries": total_queries}
        else:
            raw_est, boundary, valid_count = recover_raw_from_bias_response_batch(
                observed, cap, levels)
            what, _, metrics = factor_metrics(center_rows(raw_est), model.E, D)
            result = result_record(
                metrics, what, raw_heldout, status="completed",
                oracle_queries=total_queries, queries_per_prompt=total_queries / N,
                successful_pass_queries=attempts[-1]["oracle_queries"],
                coverage_failures=0, raw_fit_boundary_count=len(boundary),
                valid_response_fits=valid_count,
                raw_logit_rmse=float(np.sqrt(np.mean((raw_est - raw) ** 2))),
                raw_logit_max_abs_error=float(np.max(np.abs(raw_est - raw))),
                attempts=attempts)
        record["scenarios"]["topk_pre_multibias"] = result
        save_json(output_path, payload)

        print(f"\n{name}: top-k post-bias plus latent-reference refinement", flush=True)
        before = oracle.topk_queries
        refs, observed, failures = collect_topk_relative_batch(
            oracle, "post", promote_bias=60.0)
        used = oracle.topk_queries - before
        if failures:
            result = {"status": "coverage_failed", "coverage_failures": len(failures),
                      "failure_examples": failures[:10], "oracle_queries": used}
        else:
            what, _, detail = small.refine_latent_references(
                refs, observed, model.E, cap, D, "post", 60.0,
                REFINE_ITERS, REFINE_STARTS)
            final = detail["history"][-1]
            metrics = {key: final[key] for key in (
                "rel", "maxabs", "subspace_sin", "estimated_d", "singular_ratio_at_d")}
            result = result_record(
                metrics, what, raw_heldout, status="completed", oracle_queries=used,
                queries_per_prompt=used / N, coverage_failures=0, promote_bias=60.0,
                iterations=REFINE_ITERS, starts=REFINE_STARTS,
                refinement=clean_refinement(detail))
        record["scenarios"]["topk_post_refined"] = result
        save_json(output_path, payload)

        print(f"\n{name}: top-1 pre-bias bisection", flush=True)
        before = oracle.top1_queries
        refs_pre, relative_pre, failures_pre = oracle.top1_bisect("pre")
        used_pre = oracle.top1_queries - before
        if len(failures_pre):
            result = {"status": "search_failed", "coverage_failures": len(failures_pre),
                      "failure_examples": failures_pre[:10].tolist(),
                      "oracle_queries": used_pre}
        else:
            what, _, metrics = factor_metrics(center_rows(relative_pre), model.E, D)
            result = result_record(
                metrics, what, raw_heldout, status="completed", oracle_queries=used_pre,
                queries_per_prompt=used_pre / N, bisection_steps=BISECT_STEPS,
                search_bound=TOP1_BOUND, coverage_failures=0)
        record["scenarios"]["top1_pre_bisect_30"] = result
        save_json(output_path, payload)

        print(f"\n{name}: top-1 post-bias bisection plus refinement", flush=True)
        before = oracle.top1_queries
        refs_post, relative_post, failures_post = oracle.top1_bisect("post")
        used_post = oracle.top1_queries - before
        if len(failures_post):
            result = {"status": "search_failed", "coverage_failures": len(failures_post),
                      "failure_examples": failures_post[:10].tolist(),
                      "oracle_queries": used_post}
        else:
            naive_what, _, naive_metrics = factor_metrics(
                center_rows(relative_post), model.E, D)
            naive = result_record(naive_metrics, naive_what, raw_heldout)
            what, _, detail = small.refine_latent_references(
                refs_post, relative_post, model.E, cap, D, None, 0.0,
                REFINE_ITERS, REFINE_STARTS)
            final = detail["history"][-1]
            metrics = {key: final[key] for key in (
                "rel", "maxabs", "subspace_sin", "estimated_d", "singular_ratio_at_d")}
            result = result_record(
                metrics, what, raw_heldout, status="completed", oracle_queries=used_post,
                queries_per_prompt=used_post / N, bisection_steps=BISECT_STEPS,
                search_bound=TOP1_BOUND, coverage_failures=0,
                naive_capped_svd=naive, iterations=REFINE_ITERS, starts=REFINE_STARTS,
                refinement=clean_refinement(detail))
        record["scenarios"]["top1_post_bisect_30_refined"] = result
        save_json(output_path, payload)

    record["logical_oracle_queries"] = {
        "topk": oracle.topk_queries, "top1": oracle.top1_queries,
    }
    record["elapsed_seconds"] = time.time() - started
    save_json(output_path, payload)
    print(f"Finished {name} in {record['elapsed_seconds']:.1f}s", flush=True)


def real_2b_estimates():
    d, v = 2304, 256128
    rows = []
    for n in (2304, 4608, 9216):
        rows.append({
            "n": n,
            "observed_elements": n * v,
            "observation_fp64_decimal_GB": n * v * 8 / 1e9,
            "observation_fp64_GiB": n * v * 8 / 2**30,
            "V_times_n_squared_multiplies": v * n * n,
            "n_times_V_times_d_multiplies_per_low_rank_projection": n * v * d,
        })
    return {
        "status": "analytical estimate only; no real 2B attack was run",
        "config": {"d": d, "V": v, "L": 26,
                   "total_parameters": 2614636800,
                   "W_out_parameters": d * v},
        "W_out_fp32_decimal_GB": d * v * 4 / 1e9,
        "W_out_fp64_decimal_GB": d * v * 8 / 1e9,
        "rows": rows,
        "notes": [
            "n>V is not required; n somewhat above d provides an overdetermined factorization.",
            "Compact-SVD cost scales mainly as V*n^2 up to implementation constants.",
            "Each full-logprob/probability low-rank correction also costs about n*V*d multiplies per iteration.",
            "Real-model feasibility remains conditional on soft-cap saturation, output precision, effective rank, and anisotropy.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--gemma2-seed", type=int, default=13)
    parser.add_argument("--models", nargs="+", default=["gemma1", "gemma2"],
                        choices=["gemma1", "gemma2"])
    parser.add_argument("--output", type=Path, default=OUT_DIR / "scale_results.json")
    args = parser.parse_args()
    MODEL_CONFIGS["gemma2"]["seed"] = args.gemma2_seed
    started = time.time()
    comparison = run_crosscheck()
    print(json.dumps(comparison, indent=2), flush=True)
    if args.check_only:
        return
    if not comparison["passed"]:
        raise RuntimeError("Batched implementation did not match the scalar reference")
    payload = {
        "experiment": "larger random-model output-matrix recovery validation",
        "config": {
            "model_source": str(Path(C.__file__).resolve()),
            "model_config_file": str(CONFIG_PATH),
            "ground_truth_use": "alignment and held-out evaluation only",
            "top1_search_bound": TOP1_BOUND, "top1_bisection_steps": BISECT_STEPS,
            "post_refinement_iterations": REFINE_ITERS,
            "post_refinement_starts": REFINE_STARTS,
            "top1_batch_note": "Exact vectorized ID simulation; logical query count is unchanged.",
        },
        "crosscheck": comparison,
        "models": {},
        "real_gemma2_2b_estimate": real_2b_estimates(),
    }
    save_json(args.output, payload)
    for name in args.models:
        run_model(name, args.output, payload)
    payload["elapsed_seconds"] = time.time() - started
    save_json(args.output, payload)
    print(f"Wrote {args.output}; total elapsed={payload['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
