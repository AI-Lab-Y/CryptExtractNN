"""Section 5 recovery, written using only sections_2_to_6.tex.

The recovery entry point sees only g0(X), public dimensions, the public
one-step RoPE rotation, and numerical options.  H is the pooled number of
heads over all layers.  No parameters or analytic derivatives are accepted.

The paper specifies exact limits and exact linear algebra.  Finite difference,
rank, sampling, matching, and noisy-intertwiner choices are reported explicitly
in the returned diagnostics; there is no nonlinear fitting fallback.
"""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment


class AttentionRecoveryError(RuntimeError):
    """An observed rank/nondegeneracy condition prevents paper recovery."""

    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = {} if diagnostics is None else diagnostics


def _svd_info(a, rtol):
    sv = np.linalg.svd(a, compute_uv=False)
    return _spectrum_info(a.shape, sv, rtol)


def _spectrum_info(shape, sv, rtol):
    rank = int(np.sum(sv > (sv[0] * rtol if sv.size else 0.0)))
    return {
        "shape": list(shape), "singular_values": sv.tolist(), "rank": rank,
        "condition": float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else float("inf"),
    }


@lru_cache(maxsize=16)
def _rotation_system(dhead, rotation_bytes, rank_rtol):
    """Cache only public-R algebra, never oracle outputs or recovered data."""
    R = np.frombuffer(rotation_bytes, dtype=np.float64).reshape(dhead, dhead)
    Rinv = np.linalg.inv(R)
    eye = np.eye(dhead)
    # Row-major vectorization: vec(A E - E B)=(A kron I-I kron B.T) vec(E).
    right = np.kron(eye, Rinv.T)
    exact = np.kron(Rinv, eye) - right
    info = _svd_info(exact, rank_rtol)
    return Rinv, right, dhead*dhead-info["rank"], info


def _relerr(observed, target):
    return float(np.linalg.norm(observed - target) / max(np.linalg.norm(target), 1e-300))


def attention_sum(X, heads, R):
    """Evaluate recovered attention components on common N0(X), without residuals."""
    X = np.asarray(X, dtype=float)
    d, n = X.shape
    norms = np.linalg.norm(X, axis=0)
    if np.any(norms == 0):
        raise ValueError("N0 requires nonzero input columns")
    z = X * (np.sqrt(d) / norms)[None, :]
    out = np.zeros_like(z)
    for head in heads:
        q, k = head["Q"] @ z, head["K"] @ z
        dh = q.shape[0]
        # Positions in Algorithm 1 start at 1.
        rt = np.eye(dh)
        for t in range(n):
            rt = rt @ R
            q[:, t] = rt @ q[:, t]
            k[:, t] = rt @ k[:, t]
        scores = q.T @ k / np.sqrt(dh)
        for t in range(n):
            logits = scores[t, :t+1]
            weights = np.exp(logits - np.max(logits))
            weights /= weights.sum()
            out[:, t] += head["O"] @ (head["V"] @ z[:, :t+1]) @ weights
    return out


def recover_attention(
    g0, d, H, dhead, R, seed=0, *, step=1e-3,
    derivative="central", rank_rtol=1e-10,
    pair_count=None, max_pair_attempts=None, probability_margin=1e-8,
    max_probability_condition=1e8, intertwiner_trials=128,
    g0_batch=None, oracle_batch_size=128, progress=None, jacobian_batch=None,
):
    """Return (list[{'Q','K','V','O'}], diagnostics) by Section 5.

    g0 accepts a d x n float64 array and returns a d x n array.  It may be the
    radial-extrapolation implementation; it must represent the component-sum
    G0, not the original full transformer.  Failures raise
    AttentionRecoveryError with diagnostics attached.

    Optional g0_batch takes and returns (B,d,n) arrays for a common n. It must
    implement exactly the same oracle as g0. Queries are split into chunks of
    oracle_batch_size; oracle_calls counts scalar G0 equivalents, regardless
    of batching. progress receives dictionaries with stage/status, elapsed
    time, query counts, and stage-specific progress. Neither callback receives
    hidden target parameters.

    `central` uses the displayed two-sided difference at step. `richardson`
    extrapolates that same difference at step and step/2, cancelling its leading
    O(step^2) error. The latter is a numerical completion absent from the paper.
    """
    d, H, dhead = int(d), int(H), int(dhead)
    R = np.asarray(R, dtype=float)
    if d < 3 or H < 1 or not (1 <= dhead <= d) or R.shape != (dhead, dhead):
        raise ValueError("Invalid dimensions or RoPE matrix shape")
    if H > d:
        raise ValueError("Section 5 two-token system cannot have column rank H when H > d")
    if not (0 < step < np.sqrt(d)) or derivative not in ("central", "richardson"):
        raise ValueError("Invalid difference step or derivative scheme")
    oracle_batch_size = int(oracle_batch_size)
    if oracle_batch_size < 1:
        raise ValueError("oracle_batch_size must be positive")
    rng = np.random.default_rng(seed)
    started = stage_started = perf_counter()
    diagnostic = {
        "status": "running", "stage": "OV", "oracle_calls": 0,
        "oracle_batch_calls": 0, "oracle_scalar_calls": 0,
        "stage_timings_seconds": {},
        "public_dimensions": {"d": d, "H_total": H, "dhead": dhead},
        "seed": int(seed),
        "choices": {
            "arithmetic": ("IEEE binary128 raw forward, radial extrapolation and sphere Jacobian; float64 probability/score and SVD/eig decoder"
                           if jacobian_batch is not None else "float64"),
            "binary128_jacobian_batch_enabled": jacobian_batch is not None,
            "derivative": derivative, "difference_step": float(step),
            "rank_relative_threshold": float(rank_rtol),
            "rank_policy": "SVD relative threshold; truncate noisy OV and M1 to public dhead",
            "vectorization": "column-major for OV pencil; row-major for score/intertwiner unknowns",
            "eigenvalue_order": "ascending real eigenvalue, independently per anchor",
            "eigenvalue_imaginary_tolerance": 1e-7,
            "anchor_pairing": "Hungarian minimum sum of relative Frobenius distances on shared first d-2 columns",
            "OV_completion": "retain first d-1 columns from first anchor and last column from matched second anchor",
            "OV_factorization": "rank-dhead balanced SVD; use projected OV maps for probability systems",
            "pairs": "independent Gaussian vectors normalized to radius sqrt(d)",
            "probability_policy": "reject rank deficient/ill-conditioned systems or p outside open margin; do not clip",
            "probability_margin": float(probability_margin),
            "max_probability_condition": float(max_probability_condition),
            "intertwiner": "smallest singular subspace of noisy homogeneous system, dimension from exact public R commutant; best condition over basis and seeded Gaussian combinations",
            "intertwiner_trials": int(intertwiner_trials),
            "batched_oracle": g0_batch is not None,
            "oracle_batch_size": oracle_batch_size,
            "oracle_count_policy": "scalar G0 equivalents; batch calls additionally counted",
            "batch_grouping": "equal token length; Gaussian pair order preserved",
        },
        "missing_in_body": [
            "No finite difference step, extrapolation order, or precision/error budget is given.",
            "No finite precision rank/eigenvalue gap threshold or eigenvector ordering is given.",
            "Shared-column matching is stated, but no numeric metric or assignment algorithm is given.",
            "No concrete two-token pair sampling scheme/count or probability error handling is given.",
            "No finite precision rule for replacing noisy matrices by rank-dhead factors is given.",
            "The exact intertwiner equation generally has no nonzero solution for a noisy T; no approximate-solution rule or invertible-solution selection is given.",
        ],
        "warnings": [],
    }

    def emit(status="running", **details):
        if progress is not None:
            progress({"stage": diagnostic["stage"], "status": status,
                      "elapsed_seconds": perf_counter()-started,
                      "oracle_calls": diagnostic["oracle_calls"],
                      "oracle_batch_calls": diagnostic["oracle_batch_calls"],
                      **details})

    def finish_stage():
        diagnostic["stage_timings_seconds"][diagnostic["stage"]] = perf_counter()-stage_started

    def next_stage(name):
        nonlocal stage_started
        finish_stage()
        emit("stage_completed")
        diagnostic["stage"] = name
        stage_started = perf_counter()
        emit("stage_started")

    def fail(message):
        finish_stage()
        diagnostic["elapsed_seconds"] = perf_counter()-started
        diagnostic["status"] = "failed"
        diagnostic["failure"] = message
        emit("failed", failure=message)
        raise AttentionRecoveryError(message, diagnostic)

    def call_many(X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3 or X.shape[1] != d:
            raise ValueError("Oracle batches must have shape (B,d,n)")
        answers = np.empty_like(X)
        for start in range(0, len(X), oracle_batch_size):
            batch = X[start:start+oracle_batch_size]
            if g0_batch is None:
                for j, item in enumerate(batch):
                    diagnostic["oracle_calls"] += 1
                    diagnostic["oracle_scalar_calls"] += 1
                    answer = np.asarray(g0(item), dtype=np.float64)
                    if answer.shape != item.shape or not np.all(np.isfinite(answer)):
                        fail("g0 returned invalid shape or nonfinite values")
                    answers[start+j] = answer
            else:
                diagnostic["oracle_calls"] += len(batch)
                diagnostic["oracle_batch_calls"] += 1
                answer = np.asarray(g0_batch(batch), dtype=np.float64)
                if answer.shape != batch.shape or not np.all(np.isfinite(answer)):
                    fail("g0_batch returned invalid shape or nonfinite values")
                answers[start:start+len(batch)] = answer
            emit("oracle_batch_completed", token_length=X.shape[2],
                 completed=min(start+oracle_batch_size, len(X)), total=len(X))
        return answers

    emit("stage_started")

    def anchor_recovery(anchor_coordinate):
        anchor_started = perf_counter()
        tangent = [i for i in range(d) if i != anchor_coordinate]
        anchor = np.zeros(d)
        anchor[anchor_coordinate] = np.sqrt(d)
        derivative_checks = []

        def jacobians(n, lags):
            """Evaluate finite differences grouped by common sequence length."""
            if jacobian_batch is not None:
                answers = []
                for lag in lags:
                    count = (d-1)*(4 if derivative == "richardson" else 2)
                    value, refinement = jacobian_batch(anchor_coordinate, n, [lag], step, derivative)
                    value = np.asarray(value, dtype=np.float64)
                    refinement = np.asarray(refinement, dtype=np.float64)
                    if value.shape != (1,d,d-1) or not np.all(np.isfinite(value)):
                        fail("jacobian_batch returned invalid shape or nonfinite derivative observations")
                    diagnostic["oracle_calls"] += count
                    diagnostic["oracle_batch_calls"] += 1
                    derivative_checks.extend(refinement.reshape(-1).tolist())
                    answers.append(value[0])
                    emit("oracle_jacobian_completed", token_length=n, lag=lag,
                         completed=len(answers), total=len(lags))
                return np.asarray(answers)
            base = np.repeat(anchor[:, None], n, axis=1)
            steps = (step, step/2) if derivative == "richardson" else (step,)
            # At the requested d=20,H=12 this holds fewer than 1,000 probes.
            # No matrix indexed by all possible model parameters is formed.
            probes = np.repeat(base[None, :, :], len(lags)*(d-1)*len(steps)*2, axis=0)
            index = 0
            for lag in lags:
                s = n-lag-1
                for r in tangent:
                    for h in steps:
                        probes[index:index+2, :, s] = np.sqrt(1-h*h/d)*anchor
                        probes[index, r, s] += h
                        probes[index+1, r, s] -= h
                        index += 2
            values = call_many(probes)[:, :, -1].reshape(len(lags), d-1, len(steps), 2, d)
            coarse = (values[:, :, 0, 0]-values[:, :, 0, 1])/(2*step)
            if derivative == "richardson":
                fine = (values[:, :, 1, 0]-values[:, :, 1, 1])/step
                derivative_checks.extend(np.linalg.norm(fine-coarse, axis=-1).reshape(-1).tolist())
                coarse = (4*fine-coarse)/3
            return coarse.transpose(0, 2, 1)

        n0, n1 = H+1, H+2
        j0 = jacobians(n0, list(range(1, H+1)))
        Y0 = np.column_stack([jac.reshape(-1, order="F") for jac in j0])
        info = {"anchor_coordinate_zero_based": anchor_coordinate, "tangent_coordinates": tangent,
                "Y0": _svd_info(Y0, rank_rtol)}
        diagnostic.setdefault("OV_anchors", []).append(info)
        if info["Y0"]["rank"] != H:
            info["elapsed_seconds"] = perf_counter()-anchor_started
            fail("OV pencil Y0 does not have required rank H")
        j1 = jacobians(n1, list(range(1, H+1))+[n0])
        Y1 = np.column_stack([jac.reshape(-1, order="F") for jac in j1[:-1]])
        B = np.linalg.lstsq(Y0, Y1, rcond=rank_rtol)[0]
        if jacobian_batch is not None:
            info['decoder_input_for_posthoc_precision_audit'] = {
                'Y0': Y0.tolist(), 'Y1': Y1.tolist(), 'B_float64': B.tolist(),
                'policy': 'saved observations only; posthoc audit never feeds recovery'}
        eigenvalues, eigenvectors = np.linalg.eig(B)
        info["length_operator_relative_residual"] = _relerr(Y0 @ B, Y1)
        info["eigenvalues_real"] = eigenvalues.real.tolist()
        info["eigenvalues_imag"] = eigenvalues.imag.tolist()
        if np.max(np.abs(eigenvalues.imag)) > 1e-7:
            fail("OV length operator has non-real eigenvalues at numerical tolerance 1e-7")
        eigenvalues, eigenvectors = eigenvalues.real, eigenvectors.real
        order = np.argsort(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        if np.any(eigenvalues <= 0) or np.any(eigenvalues >= 1):
            fail("OV eigenvalues are outside required interval (0,1)")
        gap = float(np.min(np.diff(eigenvalues))) if H > 1 else None
        info["ordered_eigenvalues"] = eigenvalues.tolist()
        info["minimum_eigenvalue_gap"] = gap
        if gap is not None and gap <= rank_rtol:
            fail("OV eigenvalues are not distinct at rank tolerance")
        basis = Y0 @ eigenvectors
        info["head_direction_basis"] = _svd_info(basis, rank_rtol)
        if info["head_direction_basis"]["rank"] != H:
            fail("OV eigendirections do not form rank H basis")
        mass = j1[-1].reshape(-1, order="F")
        coefficients = np.linalg.lstsq(basis, mass, rcond=rank_rtol)[0]
        restricted = basis * (coefficients / (1-eigenvalues))[None, :]
        info["scale_system_relative_residual"] = _relerr(basis @ coefficients, mass)
        info["scale_coefficients"] = coefficients.tolist()
        info["maximum_derivative_refinement_change"] = max(derivative_checks, default=None)
        info["elapsed_seconds"] = perf_counter()-anchor_started
        emit("anchor_completed", anchor_coordinate=anchor_coordinate,
             pencil_rank=info["Y0"]["rank"], pencil_condition=info["Y0"]["condition"])
        return [restricted[:, h].reshape(d, d-1, order="F") for h in range(H)], info

    ov_first, _ = anchor_recovery(d-1)
    ov_second, _ = anchor_recovery(d-2)
    cost = np.empty((H, H))
    for i in range(H):
        for j in range(H):
            a, b = ov_first[i][:, :d-2], ov_second[j][:, :d-2]
            cost[i, j] = np.linalg.norm(a-b) / max(np.linalg.norm(a), np.linalg.norm(b), 1e-300)
    rows, cols = linear_sum_assignment(cost)
    matches = dict(zip(rows.tolist(), cols.tolist()))
    diagnostic["OV_anchor_matching"] = {
        "cost_matrix": cost.tolist(), "second_anchor_index_for_first": [matches[i] for i in range(H)],
        "matched_relative_errors": [float(cost[i, matches[i]]) for i in range(H)],
    }
    heads, OV = [], []
    diagnostic["OV_factorization"] = []
    for h in range(H):
        raw = np.column_stack([ov_first[h], ov_second[matches[h]][:, -1]])
        u, sv, vt = np.linalg.svd(raw, full_matrices=False)
        root = np.sqrt(sv[:dhead])
        O = u[:, :dhead] * root[None, :]
        V = root[:, None] * vt[:dhead, :]
        ov = O @ V
        OV.append(ov)
        heads.append({"O": O, "V": V})
        diagnostic["OV_factorization"].append({
            "raw_singular_values": sv.tolist(), "rank_projection_relative_residual": _relerr(ov, raw)})

    next_stage("QK probabilities and scores")
    upper = [(i, j) for i in range(d) for j in range(i, d)]
    parameter_count = d*d + len(upper)
    pair_count = 3*parameter_count if pair_count is None else int(pair_count)
    max_pair_attempts = 20*pair_count if max_pair_attempts is None else int(max_pair_attempts)
    diagnostic["choices"]["pair_count"] = pair_count
    diagnostic["choices"]["max_pair_attempts"] = max_pair_attempts
    if pair_count < parameter_count:
        fail("Too few two-token pairs for the stated linear score system")
    design, logits = [], []
    pair_conditions, probability_residuals = [], []
    counts = {"attempted": 0, "accepted": 0, "rank_or_condition_rejected": 0,
              "probability_rejected": 0}
    diagnostic["two_token_sampling"] = counts
    observed_p_min, observed_p_max = float("inf"), float("-inf")
    probability_started = perf_counter()
    while counts["attempted"] < max_pair_attempts and len(design) < pair_count:
        # Never sample beyond the number still needed, so batching preserves
        # the scalar sampler's RNG sequence even if some pairs are rejected.
        number = min(oracle_batch_size, pair_count-len(design),
                     max_pair_attempts-counts["attempted"])
        candidates = []
        for _ in range(number):
            counts["attempted"] += 1
            x, y = rng.normal(size=(2, d))
            x *= np.sqrt(d)/np.linalg.norm(x)
            y *= np.sqrt(d)/np.linalg.norm(y)
            A = np.column_stack([ov @ (x-y) for ov in OV])
            info = _svd_info(A, rank_rtol)
            if info["rank"] != H or info["condition"] > max_probability_condition:
                counts["rank_or_condition_rejected"] += 1
                continue
            candidates.append((x, y, A, info["condition"]))
        if not candidates:
            continue
        xy = np.stack([np.column_stack([x, y]) for x, y, _, _ in candidates])
        ys = np.stack([y[:, None] for _, y, _, _ in candidates])
        deltas = call_many(xy)[:, :, -1]-call_many(ys)[:, :, 0]
        for (x, y, A, condition), delta in zip(candidates, deltas):
            probabilities = np.linalg.lstsq(A, delta, rcond=rank_rtol)[0]
            observed_p_min = min(observed_p_min, float(np.min(probabilities)))
            observed_p_max = max(observed_p_max, float(np.max(probabilities)))
            if np.any(probabilities <= probability_margin) or np.any(probabilities >= 1-probability_margin):
                counts["probability_rejected"] += 1
                continue
            design.append(np.concatenate([np.outer(y, x).reshape(-1),
                                          [-y[i]*y[j]*(1 if i == j else 2) for i, j in upper]]))
            logits.append(np.log(probabilities)-np.log1p(-probabilities))
            pair_conditions.append(condition)
            probability_residuals.append(_relerr(A @ probabilities, delta))
            counts["accepted"] += 1
        emit("probability_pairs_completed", completed=counts["accepted"], total=pair_count,
             attempted=counts["attempted"])
    counts["observed_probability_min"] = observed_p_min
    counts["observed_probability_max"] = observed_p_max
    if len(design) < pair_count:
        fail("Could not obtain requested number of admissible two-token pairs")
    counts["elapsed_seconds"] = perf_counter()-probability_started
    design, logits = np.asarray(design), np.asarray(logits)
    score_started = perf_counter()
    # Reuse the solve's singular spectrum instead of decomposing this largest
    # matrix twice. This is the same unregularized least-squares system.
    fitted, _, _, design_sv = np.linalg.lstsq(design, logits, rcond=rank_rtol)
    diagnostic["score_design"] = _spectrum_info(design.shape, design_sv, rank_rtol)
    diagnostic["two_token_systems"] = {
        "maximum_condition": float(max(pair_conditions)),
        "median_condition": float(np.median(pair_conditions)),
        "maximum_relative_residual": float(max(probability_residuals)),
        "median_relative_residual": float(np.median(probability_residuals)),
    }
    if diagnostic["score_design"]["rank"] != parameter_count:
        fail("Two-token logit design lacks full column rank")
    diagnostic["score_design"]["relative_fit_residual"] = _relerr(design @ fitted, logits)
    diagnostic["score_design"]["elapsed_seconds"] = perf_counter()-score_started
    emit("score_solve_completed", rank=diagnostic["score_design"]["rank"],
         parameter_count=parameter_count)

    next_stage("M0 completion and rotation intertwiner")
    Rinv, rotation_right, nullity, commutant_info = _rotation_system(
        dhead, np.ascontiguousarray(R, dtype=np.float64).tobytes(), float(rank_rtol))
    diagnostic["public_rotation_commutant_dimension"] = nullity
    diagnostic["public_rotation_commutator"] = commutant_info
    upper_i, upper_j = np.triu_indices(d)
    diagnostic["QK_heads"] = []
    for h in range(H):
        head_started = perf_counter()
        M1 = fitted[:d*d, h].reshape(d, d)
        S = np.zeros((d, d))
        for value, (i, j) in zip(fitted[d*d:, h], upper):
            S[i, j] = S[j, i] = value
        u, sv, vt = np.linalg.svd(M1, full_matrices=False)
        U, V = u[:, :dhead], vt[:dhead, :].T
        info = {"M1_singular_values": sv.tolist(), "M1": _spectrum_info(M1.shape, sv, rank_rtol)}
        diagnostic["QK_heads"].append(info)
        if sv[dhead-1] <= rank_rtol*sv[0]:
            fail("M1 does not have the required public rank dhead")
        Cdesign = (U[upper_i, :, None]*V[upper_j, None, :]
                   + U[upper_j, :, None]*V[upper_i, None, :]).reshape(len(upper), dhead*dhead)
        rhs = np.array([2*S[i, j] for i, j in upper])
        cflat, _, _, completion_sv = np.linalg.lstsq(Cdesign, rhs, rcond=rank_rtol)
        info["M0_completion_system"] = _spectrum_info(Cdesign.shape, completion_sv, rank_rtol)
        if info["M0_completion_system"]["rank"] != dhead*dhead:
            fail("Shared-space symmetric completion lacks rank dhead^2")
        C = cflat.reshape(dhead, dhead)
        M0 = U @ C @ V.T
        info["M0_symmetric_relative_residual"] = _relerr((M0+M0.T)/2, S)
        info["C"] = _svd_info(C, rank_rtol)
        if info["C"]["rank"] != dhead:
            fail("Completed M0 does not have rank dhead")
        LQ, LK = U, C @ V.T
        T = np.linalg.pinv(LQ, rcond=rank_rtol) @ M1 @ np.linalg.pinv(LK, rcond=rank_rtol)
        inter = np.kron(T, np.eye(dhead))-rotation_right
        _, inter_sv, inter_vt = np.linalg.svd(inter)
        subspace = inter_vt[-nullity:, :]
        candidates = np.concatenate([
            subspace, rng.normal(size=(intertwiner_trials, nullity)) @ subspace
        ]).reshape(-1, dhead, dhead)
        candidate_sv = np.linalg.svd(candidates, compute_uv=False)
        candidate_ratios = candidate_sv[:, -1]/np.maximum(candidate_sv[:, 0], 1e-300)
        best_index = int(np.argmax(candidate_ratios))
        best, best_ratio = candidates[best_index], candidate_ratios[best_index]
        if best_ratio <= rank_rtol:
            fail("No numerically invertible intertwiner in chosen smallest singular subspace")
        SR = best * (np.sqrt(dhead)/np.linalg.norm(best))
        Q = dhead**0.25 * (LQ @ SR).T
        K = dhead**0.25 * np.linalg.solve(SR, LK)
        heads[h].update({"Q": Q, "K": K})
        info["intertwiner_singular_values"] = inter_sv.tolist()
        info["intertwiner_exact_nullity_at_threshold"] = int(np.sum(inter_sv <= rank_rtol*max(inter_sv[0], 1e-300)))
        info["intertwiner_condition"] = float(1/best_ratio)
        info["intertwiner_relative_residual"] = _relerr(T @ SR, SR @ Rinv)
        info["M0_factor_relative_residual"] = _relerr(Q.T @ K/np.sqrt(dhead), M0)
        info["M1_factor_relative_residual"] = _relerr(Q.T @ Rinv @ K/np.sqrt(dhead), M1)
        info["M1_rank_projection_relative_residual"] = _relerr(U @ np.diag(sv[:dhead]) @ V.T, M1)
        info["elapsed_seconds"] = perf_counter()-head_started
        if info["intertwiner_exact_nullity_at_threshold"] < nullity:
            diagnostic["warnings"].append(
                f"Head {h}: noisy intertwiner is solved approximately; observed nullity "
                f"{info['intertwiner_exact_nullity_at_threshold']} < expected {nullity}.")
        emit("head_completed", completed=h+1, total=H,
             completion_rank=info["M0_completion_system"]["rank"],
             intertwiner_relative_residual=info["intertwiner_relative_residual"])
    finish_stage()
    diagnostic["elapsed_seconds"] = perf_counter()-started
    diagnostic["status"] = "completed"
    diagnostic["stage"] = "completed"
    emit("completed")
    return heads, diagnostic
