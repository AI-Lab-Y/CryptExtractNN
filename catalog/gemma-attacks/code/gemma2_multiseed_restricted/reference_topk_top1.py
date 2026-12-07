"""Explore Carlini-style top-k / top-1 output-subspace recovery on a small Gemma-2-like model.

The oracle alone may read model weights. Attackers receive only deterministic top-k logprobs
or the top-1 token ID, plus the effect of their chosen per-token logit bias. Repeated prompts
are cached inside the oracle to avoid recomputing an unchanged deterministic forward pass;
query counters still count every attacker call. Ground truth is used only for evaluation.

Two bias orders are explicit:
  pre:  scores = cap * tanh((raw_logits + bias) / cap)
  post: scores = cap * tanh(raw_logits / cap) + bias
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PACKAGE_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
import model_common as C  # noqa: E402


class Gemma2Oracle:
    """Deterministic restricted-output oracle; internal cache is invisible to attackers."""

    def __init__(self, model, cap: float, decimals: int = 8):
        self.model = model
        self.cap = float(cap)
        self.decimals = decimals
        self.cache: dict[tuple[int, ...], np.ndarray] = {}
        self.forward_calls = 0
        self.topk_queries = 0
        self.top1_queries = 0

    def _raw(self, prompt) -> np.ndarray:
        key = tuple(int(v) for v in np.asarray(prompt).tolist())
        if key not in self.cache:
            # Only the oracle may use h and E. The returned interfaces below never expose them.
            _, h, _ = self.model.forward(np.atleast_2d(key), return_hidden=True)
            self.cache[key] = np.asarray(h[0, -1] @ self.model.E.T, dtype=np.float64)
            self.forward_calls += 1
        return self.cache[key]

    def _scores(self, prompt, bias: np.ndarray, order: str) -> np.ndarray:
        z = self._raw(prompt)
        if order == "pre":
            return self.cap * np.tanh((z + bias) / self.cap)
        if order == "post":
            return self.cap * np.tanh(z / self.cap) + bias
        raise ValueError(order)

    def topk(self, prompt, bias: np.ndarray, order: str, k: int = 5):
        self.topk_queries += 1
        scores = self._scores(prompt, bias, order)
        ids = np.argsort(-scores, kind="stable")[:k]
        shifted = scores - scores.max()
        logprobs = shifted - np.log(np.exp(shifted).sum())
        if self.decimals is not None:
            logprobs = np.round(logprobs, self.decimals)
        return ids, logprobs[ids]

    def top1(self, prompt, bias: np.ndarray, order: str) -> int:
        self.top1_queries += 1
        return int(np.argmax(self._scores(prompt, bias, order)))


def center_rows(x: np.ndarray) -> np.ndarray:
    return x - x.mean(axis=1, keepdims=True)


def factor_metrics(y: np.ndarray, e_true: np.ndarray, d: int):
    """Y is n_prompts x V and already centered along vocabulary."""
    u, s, _ = np.linalg.svd(y.T, full_matrices=False)
    what = u[:, :d] * s[:d]
    metrics = C.align_metrics(what, e_true, project=True)
    ratios = s[:-1] / np.maximum(s[1:], 1e-300)
    d_hat = int(np.argmax(ratios[: min(len(ratios), y.T.shape[0] // 2)]) + 1)
    return what, s, {
        **metrics,
        "estimated_d": d_hat,
        "singular_ratio_at_d": float(s[d - 1] / max(s[d], 1e-300)),
    }


def top1_relative_logits(oracle: Gemma2Oracle, prompts, order: str, bound: float,
                         depths: list[int]):
    """Recover score_i - score_reference by bisecting the target token's winning bias.

    With pre-cap bias, score differences are raw-logit differences. With post-cap bias,
    they are capped-logit differences. Only returned token IDs are used by this routine.
    """
    n = len(prompts)
    v = oracle.model.cfg.V
    max_depth = max(depths)
    outputs = {q: np.full((n, v), np.nan) for q in depths}
    refs = np.zeros(n, dtype=int)
    failures = []
    zero = np.zeros(v)

    for x, prompt in enumerate(prompts):
        ref = oracle.top1(prompt, zero, order)
        refs[x] = ref
        for q in depths:
            outputs[q][x, ref] = 0.0
        for token in range(v):
            if token == ref:
                continue
            bias = np.zeros(v)
            lo, hi = 0.0, float(bound)
            ever_won = False
            for q in range(1, max_depth + 1):
                mid = (lo + hi) / 2.0
                bias[token] = mid
                winner = oracle.top1(prompt, bias, order)
                if winner == token:
                    hi = mid
                    ever_won = True
                else:
                    lo = mid
                if q in depths:
                    # threshold = score_ref - score_token
                    outputs[q][x, token] = -(lo + hi) / 2.0
            if not ever_won:
                failures.append([x, token])
        if (x + 1) % 10 == 0:
            print(f"  top1 {order}: {x + 1}/{n} prompts", flush=True)
    return refs, outputs, failures


def collect_topk_relative(oracle: Gemma2Oracle, prompts, order: str, k: int,
                          promote_bias: float):
    """Observe every token and a per-prompt reference together in top-k logprobs.

    For pre-cap bias:  delta_i = f(z_i + B) - f(z_ref).
    For post-cap bias: delta_i = f(z_i) + B - f(z_ref).
    """
    n = len(prompts)
    v = oracle.model.cfg.V
    deltas = np.full((n, v), np.nan)
    refs = np.zeros(n, dtype=int)
    failures = []
    zero = np.zeros(v)
    for x, prompt in enumerate(prompts):
        ids, _ = oracle.topk(prompt, zero, order, k)
        ref = int(ids[0])
        refs[x] = ref
        targets = [i for i in range(v) if i != ref]
        for start in range(0, len(targets), k - 1):
            group = targets[start:start + k - 1]
            bias = np.zeros(v)
            bias[group] = promote_bias
            ids, values = oracle.topk(prompt, bias, order, k)
            observed = {int(i): float(y) for i, y in zip(ids, values)}
            if ref not in observed or any(i not in observed for i in group):
                failures.append({"prompt": x, "group": group, "returned": ids.tolist()})
                continue
            for i in group:
                deltas[x, i] = observed[i] - observed[ref]
    return refs, deltas, failures


def inverse_cap(x, cap):
    return cap * np.arctanh(np.clip(x / cap, -1.0 + 1e-13, 1.0 - 1e-13))


def topk_raw_relative(delta: np.ndarray, ref: int, a: float, order: str,
                      promote_bias: float, cap: float):
    """Convert top-k differences to raw z_i-z_ref for a hypothesized capped reference a."""
    mask = np.isfinite(delta)
    mask[ref] = False
    t = delta.copy()
    if order == "post":
        t[mask] -= promote_bias
    out = np.zeros_like(delta)
    out[mask] = (inverse_cap(a + t[mask], cap) - inverse_cap(a, cap))
    if order == "pre":
        out[mask] -= promote_bias
    out[ref] = 0.0
    return out


def capped_raw_relative(relative: np.ndarray, ref: int, a: float, cap: float):
    """Invert capped differences for a hypothesized absolute capped reference a."""
    mask = np.isfinite(relative)
    mask[ref] = False
    out = np.zeros_like(relative)
    out[mask] = inverse_cap(a + relative[mask], cap) - inverse_cap(a, cap)
    out[ref] = 0.0
    return out


def feasible_reference(delta: np.ndarray, ref: int, cap: float):
    mask = np.isfinite(delta)
    mask[ref] = False
    t = delta[mask]
    lo = max(-cap, -cap - float(t.min()))
    hi = min(cap, cap - float(t.max()))
    margin = 1e-8
    return lo + margin, hi - margin


def refine_latent_references(refs, observed, e_true, cap: float, d: int,
                             order: str | None, promote_bias: float,
                             iterations: int, starts: int):
    """Alternate per-prompt capped reference values and a shared raw-logit subspace.

    order='pre'/'post' handles top-k observations. order=None handles capped relative
    logits already recovered by top-1 bisection under post-cap bias.
    """
    n, v = observed.shape
    prepared = []
    for x in range(n):
        ref = int(refs[x])
        if order == "post":
            domain_delta = observed[x].copy()
            mask = np.isfinite(domain_delta)
            mask[ref] = False
            domain_delta[mask] -= promote_bias
        else:
            domain_delta = observed[x]
        lo, hi = feasible_reference(domain_delta, ref, cap)
        prepared.append((ref, lo, hi))

    def raw_at(x, a):
        ref, _, _ = prepared[x]
        if order is None:
            return capped_raw_relative(observed[x], ref, a, cap)
        return topk_raw_relative(observed[x], ref, a, order, promote_bias, cap)

    # No ground-truth initialization: start with a=0 projected into each safe interval.
    initial = []
    for x in range(n):
        _, lo, hi = prepared[x]
        initial.append(raw_at(x, float(np.clip(0.0, lo, hi))))
    y = center_rows(np.asarray(initial))
    _, _, init_metrics = factor_metrics(y, e_true, d)
    history = []
    what = None
    for iteration in range(1, iterations + 1):
        u, s, _ = np.linalg.svd(y.T, full_matrices=False)
        basis = u[:, :d]
        rows = []
        chosen_a = []
        for x in range(n):
            ref, lo, hi = prepared[x]

            def residual(a):
                row = raw_at(x, float(a))
                row = row - row.mean()
                r = row - basis @ (basis.T @ row)
                return float(r @ r)

            grid = np.linspace(lo, hi, starts)
            best = (np.inf, float(grid[0]))
            for left, right in zip(grid[:-1], grid[1:]):
                opt = minimize_scalar(residual, bounds=(left, right), method="bounded",
                                      options={"xatol": 1e-10})
                if opt.fun < best[0]:
                    best = (float(opt.fun), float(opt.x))
            chosen_a.append(best[1])
            rows.append(raw_at(x, best[1]))
        y = center_rows(np.asarray(rows))
        what, s, metrics = factor_metrics(y, e_true, d)
        record = {"iteration": iteration, **metrics,
                  "mean_projection_residual": float(np.mean([
                      np.sum((row - (u[:, :d] @ (u[:, :d].T @ row))) ** 2)
                      for row in y]))}
        history.append(record)
        print(f"  refine {order or 'top1-post'} iter {iteration}: rel={metrics['rel']:.3e}",
              flush=True)
    return what, s, {"initial": init_metrics, "history": history,
                     "final_a": chosen_a}


def heldout_projection_error(what, model, prompts):
    """White-box held-out evaluation only; never used by recovery routines."""
    rows = []
    for prompt in prompts:
        _, h, _ = model.forward(np.atleast_2d(prompt), return_hidden=True)
        rows.append(h[0, -1] @ model.E.T)
    y = center_rows(np.asarray(rows))
    u, _, _ = np.linalg.svd(what, full_matrices=False)
    residual = y - (y @ u) @ u.T
    return float(np.linalg.norm(residual) / np.linalg.norm(y))


def result_record(metrics, what, model, test_prompts, **extra):
    return {**metrics,
            "heldout_raw_centered_projection_rel": heldout_projection_error(
                what, model, test_prompts),
            **extra}


def collect_topk_multibias_pre(oracle: Gemma2Oracle, prompts, k: int,
                               bias_levels: tuple[float, ...]):
    """Pre-cap top-k response curves, including the original top token as a target.

    For token i and baseline r, delta_i(B)=f(z_i+B)-f(z_r). Differences between
    bias levels eliminate f(z_r) and the softmax normalizer.
    """
    n = len(prompts)
    v = oracle.model.cfg.V
    levels = len(bias_levels)
    deltas = np.full((levels, n, v), np.nan)
    failures = []
    zero = np.zeros(v)
    for x, prompt in enumerate(prompts):
        ids, _ = oracle.topk(prompt, zero, "pre", k)
        ref0, ref1 = int(ids[0]), int(ids[1])
        ordinary = [i for i in range(v) if i != ref0]
        groups = [ordinary[start:start + k - 1]
                  for start in range(0, len(ordinary), k - 1)]
        # ref0 needs an unmodified auxiliary reference, so query it separately.
        groups.append([ref0])
        for level, bias_value in enumerate(bias_levels):
            for group in groups:
                bias = np.zeros(v)
                bias[group] = bias_value
                ids, values = oracle.topk(prompt, bias, "pre", k)
                observed = {int(i): float(y) for i, y in zip(ids, values)}
                for token in group:
                    ref = ref1 if token == ref0 else ref0
                    if token not in observed or ref not in observed:
                        failures.append({"prompt": x, "level": bias_value,
                                         "token": token, "reference": ref,
                                         "returned": ids.tolist()})
                        continue
                    deltas[level, x, token] = observed[token] - observed[ref]
    return deltas, failures


def recover_raw_from_bias_response(deltas: np.ndarray, cap: float,
                                   bias_levels: tuple[float, ...],
                                   raw_bound: float = 20.0, grid_points: int = 81):
    """Fit each raw logit from its nonlinear pre-cap bias-response curve.

    At least three bias levels are used to resolve the two-solution ambiguity that can
    occur with a single response difference because sech^2 is symmetric.
    """
    levels, n, v = deltas.shape
    if levels < 3:
        raise ValueError("Use at least three bias levels")
    raw = np.full((n, v), np.nan)
    boundary = []
    grid = np.linspace(-raw_bound, raw_bound, grid_points)
    b = np.asarray(bias_levels, dtype=float)

    def response(z):
        return cap * np.tanh((z + b) / cap)

    for x in range(n):
        for token in range(v):
            observed = deltas[:, x, token]
            target = observed[1:] - observed[0]

            def objective(z):
                model_diff = response(z)[1:] - response(z)[0]
                r = model_diff - target
                return float(r @ r)

            values = np.asarray([objective(float(z)) for z in grid])
            best = int(np.argmin(values))
            left = grid[max(0, best - 1)]
            right = grid[min(grid_points - 1, best + 1)]
            opt = minimize_scalar(objective, bounds=(left, right), method="bounded",
                                  options={"xatol": 1e-11})
            raw[x, token] = opt.x
            if best == 0 or best == grid_points - 1:
                boundary.append([x, token])
    return raw, boundary


def uncentered_factor_metrics(raw_rows: np.ndarray, e_true: np.ndarray, d: int):
    u, s, _ = np.linalg.svd(raw_rows.T, full_matrices=False)
    what = u[:, :d] * s[:d]
    return what, C.align_metrics(what, e_true, project=False)


def true_raw_rows(model, prompts):
    rows = []
    for prompt in prompts:
        _, h, _ = model.forward(np.atleast_2d(prompt), return_hidden=True)
        rows.append(h[0, -1] @ model.E.T)
    return np.asarray(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--d", type=int, default=32)
    parser.add_argument("--v", type=int, default=128)
    parser.add_argument("--model-seed", type=int, default=13)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--starts", type=int, default=9)
    parser.add_argument("--bisection", type=int, default=28)
    parser.add_argument("--output", type=Path,
                        default=RESULTS_DIR / "small_model_results.json")
    args = parser.parse_args()

    started = time.time()
    cfg = C.Cfg(d=args.d, V=args.v, L=4, H=4, KV=2, m=64, swa=4,
                local_global=(1, 1), dual_norm=True, attn_cap=50.0,
                final_cap=30.0, seed=args.model_seed)
    model = C.Transformer(cfg)
    prompts = C.rand_prompts(args.n, 6, cfg.V, seed=11)
    test_prompts = C.rand_prompts(24, 6, cfg.V, seed=2026)
    oracle = Gemma2Oracle(model, cfg.final_cap, decimals=8)
    cap = cfg.final_cap
    promote_bias = 20.0
    search_bound = 20.0
    results = {"config": {
        "n": args.n, "d": args.d, "V": args.v, "L": 4, "T": 6,
        "model_seed": args.model_seed, "prompt_seed": 11,
        "post_refinement_iterations": args.iterations,
        "post_refinement_starts": args.starts,
        "top1_bisection_steps": args.bisection,
        "activation": "GeGLU with tanh-approximated GELU", "final_cap": cap,
        "attn_cap": 50.0, "logprob_decimals": 8, "topk": 5,
        "promote_bias": promote_bias, "top1_search_bound": search_bound,
        "model_source": str(Path(C.__file__).resolve()),
        "ground_truth_use": "alignment and held-out evaluation only",
    }, "scenarios": {}}

    # Pre-cap top-k: exploit nonlinear response differences across several bias levels.
    print("TOP-K pre: multi-bias response", flush=True)
    bias_levels = (16.0, 24.0, 32.0)
    results["config"]["pre_topk_bias_levels"] = bias_levels
    before = oracle.topk_queries
    response_deltas, failures = collect_topk_multibias_pre(
        oracle, prompts, k=5, bias_levels=bias_levels)
    queries = oracle.topk_queries - before
    if failures:
        raise RuntimeError(f"top-k pre coverage failures: {failures[:3]}")
    raw_est, boundary = recover_raw_from_bias_response(
        response_deltas, cap, bias_levels)
    y = center_rows(raw_est)
    what, _, metrics = factor_metrics(y, model.E, args.d)
    raw_true = true_raw_rows(model, prompts)  # evaluation only
    response_fit = {
        "raw_logit_rmse": float(np.sqrt(np.mean((raw_est - raw_true) ** 2))),
        "raw_logit_max_abs_error": float(np.max(np.abs(raw_est - raw_true))),
        "raw_fit_boundary_count": len(boundary),
    }
    uncentered_what, uncentered_metrics = uncentered_factor_metrics(
        raw_est, model.E, args.d)
    response_fit["uncentered_output_projection"] = uncentered_metrics
    results["scenarios"]["topk_pre_multibias"] = result_record(
        metrics, what, model, test_prompts,
        oracle_queries=queries, queries_per_prompt=queries / args.n,
        coverage_failures=len(failures), response_fit=response_fit)

    # Post-cap top-k: recover capped differences, then identify latent reference levels.
    print("TOP-K post: capped differences plus low-rank refinement", flush=True)
    before = oracle.topk_queries
    refs, deltas, failures = collect_topk_relative(
        oracle, prompts, "post", k=5, promote_bias=promote_bias)
    queries = oracle.topk_queries - before
    if failures:
        raise RuntimeError(f"top-k post coverage failures: {failures[:3]}")
    what, _, detail = refine_latent_references(
        refs, deltas, model.E, cap, args.d, "post", promote_bias,
        args.iterations, args.starts)
    final = detail["history"][-1]
    results["scenarios"]["topk_post"] = result_record(
        {k: final[k] for k in ("rel", "maxabs", "subspace_sin", "estimated_d",
                                "singular_ratio_at_d")},
        what, model, test_prompts,
        oracle_queries=queries, queries_per_prompt=queries / args.n,
        coverage_failures=len(failures), refinement=detail)

    # Top-1 ID only. Collect once per bias order; snapshots share the same bisection calls.
    depths = sorted(set([min(16, args.bisection), min(20, args.bisection),
                         min(24, args.bisection), args.bisection]))
    top1_cache = {}
    for order in ("pre", "post"):
        print(f"TOP-1 {order}", flush=True)
        before = oracle.top1_queries
        refs, snapshots, failures = top1_relative_logits(
            oracle, prompts, order, search_bound, depths)
        queries = oracle.top1_queries - before
        top1_cache[order] = (refs, snapshots)
        if failures:
            raise RuntimeError(f"top-1 {order} search failures: {failures[:3]}")
        if order == "pre":
            for q in depths:
                y = center_rows(snapshots[q])
                what, _, metrics = factor_metrics(y, model.E, args.d)
                results["scenarios"][f"top1_pre_bisect_{q}"] = result_record(
                    metrics, what, model, test_prompts,
                    oracle_queries=args.n * (1 + (args.v - 1) * q),
                    queries_per_prompt=1 + (args.v - 1) * q,
                    bisection_steps=q, coverage_failures=0)
        else:
            q = args.bisection
            # Naive capped-space SVD is retained as a control.
            y = center_rows(snapshots[q])
            naive_what, _, naive_metrics = factor_metrics(y, model.E, args.d)
            naive = result_record(naive_metrics, naive_what, model, test_prompts)
            what, _, detail = refine_latent_references(
                refs, snapshots[q], model.E, cap, args.d, None, 0.0,
                args.iterations, args.starts)
            final = detail["history"][-1]
            results["scenarios"]["top1_post_bisect_refined"] = result_record(
                {k: final[k] for k in ("rel", "maxabs", "subspace_sin", "estimated_d",
                                        "singular_ratio_at_d")},
                what, model, test_prompts,
                oracle_queries=queries, queries_per_prompt=queries / args.n,
                bisection_steps=q, coverage_failures=0,
                naive_capped_svd=naive, refinement=detail)

    results["oracle_forward_calls_with_cache"] = oracle.forward_calls
    results["elapsed_seconds"] = time.time() - started
    args.output.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(f"Wrote {args.output}; elapsed={results['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
