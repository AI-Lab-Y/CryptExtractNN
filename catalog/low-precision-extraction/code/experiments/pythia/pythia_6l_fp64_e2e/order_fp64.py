"""Pure IEEE-754 float64 Stage 3 (FFN Sign Disambiguation), Stage 4
(Finite-Scale High-Ratio T_x Parallel Layer Grouping, Ordering, and Biases),
and Stage 5 (Finite-Scale Single-Token n=1 Black-Box Bias Refinement).

Supports both standard residual-stream oracles (output dim d) and Final-LN
tangent-projected oracles (centered output dim p, projected by J_y = I_p - y y^T / d).

Strictly IEEE-754 float64 throughout. Zero Ground-Truth Leakage.
"""

from __future__ import annotations

from collections import defaultdict
import math

import numpy as np

from ffn_fp64 import _gelu_prime_fp64
from oracle_fp64 import gelu_fp64


class OrderRecoveryError(RuntimeError):
    """Raised when rank, Boolean rounding, grouping, or residual checks fail."""

    def __init__(self, message: str, info: dict | None = None):
        super().__init__(message)
        self.info = info or {}


def _scaled_lstsq(a: np.ndarray, b: np.ndarray, rtol: float = 1e-10) -> tuple[np.ndarray, int, np.ndarray]:
    if a.shape[1] == 0:
        return np.empty(0, dtype=np.float64), 0, np.empty(0, dtype=np.float64)
    scales = np.linalg.norm(a, axis=0)
    safe = np.where(scales > 0.0, scales, 1.0)
    sol, _, rank, sv = np.linalg.lstsq(a / safe[None, :], b, rcond=rtol)
    return sol / safe, int(rank), sv


def _relerr(residual: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(residual) / max(float(np.linalg.norm(reference)), 1e-30))


def recover_signs_fp64(
    radial_oracle,
    heads: list[dict],
    units: list[dict],
    d: int, p: int,
    *,
    seed: int = 0,
    probes: int | None = None,
    rtol: float = 1e-10,
    boolean_tol: float = 5e-3,
    residual_tol: float = 1e-4,
) -> tuple[list[dict], np.ndarray, dict]:
    """Restore simultaneous (w_j, b_j) signs and total combined bias C_total.

    - Standard mode (radial_oracle.is_tangent_projected == False):
      Fits singleton affine remainder R(x) = G0(x) - M_sum x - sum_j a_j gelu(w_j^T x + b_j)
      = L x + c, then solves vec(L) = -sum_j mu_j vec(a_j w_j^T) for Boolean mu_j in {0, 1}.
    - Final-LN tangent mode (radial_oracle.is_tangent_projected == True):
      Directly fits the projected remainder r_k = J_{x_k} (-sum_j mu_j a_j (w_j^T x_k) + c)
      for (mu_1..mu_m, c) in one linear system (eliminating the J_x(lambda I_p x) = 0 gauge).
    """
    if p != d - 1:
        raise ValueError("centered coordinates require p = d - 1")
    rng = np.random.default_rng(seed)
    m = len(units)
    radius = math.sqrt(d)
    tangent_mode = bool(getattr(radial_oracle, "is_tangent_projected", False))
    out_d = p if tangent_mode else d

    if probes is None:
        if tangent_mode:
            probes = max(48, int(math.ceil(3.0 * (m + p) / max(p - 1, 1))) + 12)
        else:
            probes = max(32, 3 * (p + 1))

    X = rng.normal(size=(probes, p)).astype(np.float64)
    X *= radius / np.linalg.norm(X, axis=1, keepdims=True)
    Y_obs = radial_oracle.g0_batch(X[:, None, :])[:, 0, :]  # (probes, out_d)

    M_sum = sum((np.asarray(h["M"], dtype=np.float64) for h in heads),
                np.zeros((out_d, p), dtype=np.float64))
    W_u = np.stack([np.asarray(u["w"], dtype=np.float64) for u in units], axis=0)  # (m, p)
    b_u = np.array([float(u["b"]) for u in units], dtype=np.float64)               # (m,)
    A_u = np.stack([np.asarray(u["a"], dtype=np.float64) for u in units], axis=0)  # (m, out_d)

    pred_raw = X @ M_sum.T + gelu_fp64(X @ W_u.T + b_u[None, :]) @ A_u  # (probes, out_d)
    if tangent_mode:
        # Project prediction by J_{x_k} = I_p - x_k x_k^T / d
        dots = np.sum(pred_raw * X, axis=1, keepdims=True) / float(d)
        pred_proj = pred_raw - dots * X
        rem = Y_obs - pred_proj  # (probes, p)

        # Build linear system: rem[k] = sum_j mu_j * (-J_{x_k} a_j (w_j^T x_k)) + J_{x_k} c
        # Shape (probes * p, m + p)
        wx = X @ W_u.T  # (probes, m)
        # J_{x_k} A_u[j] = A_u[j] - ((A_u[j] . x_k)/d) x_k -> shape (probes, m, p)
        a_dot_x = (X @ A_u.T) / float(d)  # (probes, m)
        J_a = A_u[None, :, :] - a_dot_x[:, :, None] * X[:, None, :]  # (probes, m, p)
        # Multiply by -wx -> (probes, m, p) -> transpose to (probes, p, m)
        mu_cols = np.transpose(-wx[:, :, None] * J_a, (0, 2, 1)).reshape(probes * p, m)
        # c_cols: J_{x_k} for each k -> (probes, p, p)
        I_p = np.eye(p, dtype=np.float64)
        c_cols = (I_p[None, :, :] - np.einsum("ki,kj->kij", X, X) / float(d)).reshape(probes * p, p)
        design_full = np.hstack([mu_cols, c_cols])
        rhs_full = rem.reshape(probes * p)

        sol, rank, sv = _scaled_lstsq(design_full, rhs_full, rtol)
        raw_bits = sol[:m]
        constant = sol[m:].copy()
        bits = np.rint(raw_bits).astype(np.int64)
        distance = float(np.max(np.abs(raw_bits - bits)))
        rounded_sol = np.concatenate([bits.astype(np.float64), constant])
        sign_res = _relerr(design_full @ rounded_sol - rhs_full, rhs_full)
        info = {
            "mode": "tangent_projected_direct_sign_solve",
            "probes": probes,
            "design_rank": rank,
            "required_rank": m + p,
            "design_cond": float(sv[0] / max(sv[-1], 1e-30)) if len(sv) else math.inf,
            "distance_to_boolean": distance,
            "sign_relative_residual": sign_res,
            "bits": bits.tolist(),
        }
        if rank != m + p:
            raise OrderRecoveryError(f"Final-LN FFN sign design rank deficient ({rank} < {m+p})", info)
        if distance > boolean_tol or np.any((bits != 0) & (bits != 1)):
            raise OrderRecoveryError(f"Final-LN FFN sign solution not Boolean (dist={distance:.3e})", info)
        if np.linalg.norm(design_full @ rounded_sol - rhs_full) > residual_tol * max(1.0, float(np.linalg.norm(rhs_full))):
            raise OrderRecoveryError(f"Rounded Final-LN FFN signs fail residual check ({sign_res:.3e})", info)
    else:
        rem = Y_obs - pred_raw  # (probes, d)
        feats = np.column_stack([X, np.ones(probes, dtype=np.float64)])  # (probes, p+1)
        coeff, _, aff_rank, aff_sv = np.linalg.lstsq(feats, rem, rcond=rtol)
        aff_err = _relerr(feats @ coeff - rem, rem)
        info = {
            "mode": "standard_singleton_affine_sign_solve",
            "probes": probes,
            "affine_rank": int(aff_rank),
            "affine_cond": float(aff_sv[0] / max(aff_sv[-1], 1e-30)),
            "affine_relative_residual": aff_err,
        }
        if aff_rank != p + 1:
            raise OrderRecoveryError("Singleton affine probe design is rank deficient", info)
        if np.linalg.norm(feats @ coeff - rem) > residual_tol * max(1.0, float(np.linalg.norm(rem))):
            raise OrderRecoveryError(f"Singleton remainder not affine within tol ({aff_err:.3e})", info)
        linear = coeff[:p].T  # (d, p)
        constant = coeff[p].copy()  # (d,)
        design = np.column_stack([
            np.outer(A_u[j], W_u[j]).reshape(-1) for j in range(m)
        ])  # (d*p, m)
        raw_bits, rank, sv = _scaled_lstsq(design, -linear.reshape(-1), rtol)
        bits = np.rint(raw_bits).astype(np.int64)
        distance = float(np.max(np.abs(raw_bits - bits)))
        sign_res = _relerr(design @ bits + linear.reshape(-1), linear.reshape(-1))
        info.update({
            "sign_design_rank": rank,
            "sign_design_columns": m,
            "sign_design_cond": float(sv[0] / max(sv[-1], 1e-30)) if len(sv) else math.inf,
            "distance_to_boolean": distance,
            "sign_relative_residual": sign_res,
            "bits": bits.tolist(),
        })
        if rank != m:
            raise OrderRecoveryError(f"FFN sign design rank deficient ({rank} < {m})", info)
        if distance > boolean_tol or np.any((bits != 0) & (bits != 1)):
            raise OrderRecoveryError(f"FFN sign solution not Boolean (dist={distance:.3e})", info)
        if np.linalg.norm(design @ bits + linear.reshape(-1)) > residual_tol * max(1.0, float(np.linalg.norm(linear))):
            raise OrderRecoveryError(f"Rounded FFN signs fail affine equation ({sign_res:.3e})", info)

    signed = []
    for j, (u, bit) in enumerate(zip(units, bits)):
        sgn = 1.0 - 2.0 * float(bit)
        signed.append({
            "w": (sgn * W_u[j]).copy(),
            "b": float(sgn * b_u[j]),
            "a": A_u[j].copy(),
        })
        if bit:
            constant = constant + A_u[j] * b_u[j]
    return signed, constant, info


def _inverse_rotation_fp64(r: int, angles) -> np.ndarray:
    res = np.eye(r, dtype=np.float64)
    for pair, theta in enumerate(angles):
        c, s = math.cos(float(theta)), math.sin(float(theta))
        i = 2 * pair
        res[i, i], res[i, i + 1] = c, s
        res[i + 1, i], res[i + 1, i + 1] = -s, c
    return res


def _groups_from_table(table: np.ndarray):
    """Unique parallel-layer partition from strict FFN-before-head Boolean table V_{hj}."""
    h, m = table.shape
    hg, fg = defaultdict(list), defaultdict(list)
    for i in range(h):
        hg[tuple(int(z) for z in table[i])].append(i)
    for j in range(m):
        fg[tuple(int(z) for z in table[:, j])].append(j)
    head_groups = [idx for _, idx in sorted(hg.items(), key=lambda kv: sum(kv[0]))]
    unit_groups = [idx for _, idx in sorted(fg.items(), key=lambda kv: -sum(kv[0]))]
    if len(head_groups) != len(unit_groups):
        raise OrderRecoveryError(
            f"Head group count ({len(head_groups)}) disagrees with FFN group count ({len(unit_groups)})")
    head_layer = np.empty(h, dtype=np.int64)
    unit_layer = np.empty(m, dtype=np.int64)
    for ell, grp in enumerate(head_groups):
        head_layer[grp] = ell
    for ell, grp in enumerate(unit_groups):
        unit_layer[grp] = ell
    expected = (unit_layer[None, :] < head_layer[:, None]).astype(np.int64)
    if not np.array_equal(table, expected):
        raise OrderRecoveryError("Recovered Boolean table is not a valid strict parallel-layer order")
    return head_groups, unit_groups, head_layer, unit_layer


def recover_order_fp64(
    radial_oracle,
    heads: list[dict],
    units: list[dict],
    total_const: np.ndarray,
    basis: np.ndarray,
    angles,
    *,
    seed: int = 0,
    probes: int | None = None,
    rtol: float = 1e-10,
    boolean_tol: float = 2e-2,
    residual_tol: float = 1e-4,
    max_rounds: int = 3,
) -> tuple[list[dict], dict]:
    """Recover parallel layers (heads, units, canonical bias c_ell) strictly in IEEE-754 float64
    using batched asymmetric finite-scale first-source T_x(x, y) observations.
    """
    U = np.asarray(basis, dtype=np.float64)
    d, p = U.shape
    H, m = len(heads), len(units)
    tangent_mode = bool(getattr(radial_oracle, "is_tangent_projected", False))
    out_d = p if tangent_mode else d
    eff_d = (p - 1) if tangent_mode else d
    r = int(np.asarray(heads[0]["Q"]).shape[0])
    inv_sr = 1.0 / math.sqrt(r)
    Rinv = _inverse_rotation_fp64(r, angles)

    # Pre-pack heads and units for fast vectorized operator construction
    Q_h = np.stack([np.asarray(h["Q"], dtype=np.float64) for h in heads], axis=0)   # (H, r, p)
    K_h = np.stack([np.asarray(h["K"], dtype=np.float64) for h in heads], axis=0)   # (H, r, p)
    bq_h = np.stack([np.asarray(h["bq"], dtype=np.float64) for h in heads], axis=0) # (H, r)
    bk_h = np.stack([np.asarray(h["bk"], dtype=np.float64) for h in heads], axis=0) # (H, r)
    M_h = np.stack([np.asarray(h["M"], dtype=np.float64) for h in heads], axis=0)   # (H, out_d, p)
    # Centered source-output matrix for each head: U^T (M_h - mean) if standard, else M_h itself
    if tangent_mode:
        M_src_h = M_h.copy()                                                        # (H, p, p)
    else:
        M_src_h = np.einsum("dp,hdq->hpq", U, M_h - M_h.mean(axis=1, keepdims=True))

    W_u = np.stack([np.asarray(u["w"], dtype=np.float64) for u in units], axis=0)   # (m, p)
    b_u = np.array([float(u["b"]) for u in units], dtype=np.float64)                # (m,)
    A_u = np.stack([np.asarray(u["a"], dtype=np.float64) for u in units], axis=0)   # (m, out_d)
    if tangent_mode:
        A_src_u = A_u.copy()                                                        # (m, p)
    else:
        A_src_u = (A_u - A_u.mean(axis=1, keepdims=True)) @ U                       # (m, p)

    RinvK = np.einsum("rs,hsp->hrp", Rinv, K_h)  # (H, r, p)

    hh_labels = [(t, s) for t in range(H) for s in range(H) if s != t]
    n_hh = len(hh_labels)
    target_cols = H * m
    nuisance_cols = n_hh + H * p
    base_probes = probes or max(32, int(math.ceil(2.5 * (target_cols + nuisance_cols) / eff_d)) + 16)

    rng = np.random.default_rng(seed)
    radius = math.sqrt(d)
    I_p = np.eye(p, dtype=np.float64)

    D_blocks, N_blocks, Y_blocks = [], [], []
    rounds_info = []
    n_collected = 0

    for rd in range(max_rounds):
        desired = base_probes * (2 ** rd)
        n_new = desired - n_collected
        X_new = rng.normal(size=(n_new, p)).astype(np.float64)
        X_new *= radius / np.linalg.norm(X_new, axis=1, keepdims=True)
        Y_new = rng.normal(size=(n_new, p)).astype(np.float64)
        Y_new *= radius / np.linalg.norm(Y_new, axis=1, keepdims=True)

        # Query T_x in one vectorized batch!
        tx_obs = radial_oracle.tx_batch(X_new, Y_new)  # (n_new, out_d)

        # Vectorized computation of head operators J_h(x_k, y_k) of shape (n_new, H, out_d, p)
        qy = np.einsum("hrp,kp->khr", Q_h, Y_new) + bq_h[None, :, :]          # (n_new, H, r)
        kx = np.einsum("hrp,kp->khr", K_h, X_new) + bk_h[None, :, :]
        ky = np.einsum("hrp,kp->khr", K_h, Y_new) + bk_h[None, :, :]
        rkx = np.einsum("rs,khs->khr", Rinv, kx)
        logits = np.einsum("khr,khr->kh", qy, rkx - ky) * inv_sr              # (n_new, H)
        # Numerically stable sigmoid
        pi = np.where(logits >= 0.0,
                      1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0))),
                      np.exp(np.clip(logits, -500.0, 500.0)) / (1.0 + np.exp(np.clip(logits, -500.0, 500.0))))
        alpha = pi * (1.0 - pi)                                               # (n_new, H)

        # J_x: (n_new, p, p)
        Jx = I_p[None, :, :] - np.einsum("ki,kj->kij", X_new, X_new) / float(d)
        # Score gradient g_h(y)^T = qy^T R^{-1} K_h / sqrt(r): (n_new, H, p)
        g_raw = np.einsum("khr,hrp->khp", qy, RinvK) * inv_sr
        # M_h (x - y): (n_new, H, out_d)
        M_diff = np.einsum("hdp,kp->khd", M_h, X_new - Y_new)
        # Op_unproj[k, h, d, p] = pi[k,h] * M_h[h,d,p] + alpha[k,h] * M_diff[k,h,d] * g_raw[k,h,p]
        Op_raw = (pi[:, :, None, None] * M_h[None, :, :, :]
                  + alpha[:, :, None, None] * np.einsum("khd,khp->khdp", M_diff, g_raw))
        # Apply J_x on the right: (n_new, H, out_d, p)
        Ops = np.einsum("khdq,kqp->khdp", Op_raw, Jx)
        if tangent_mode:
            # Left-project by J_{y_k} = I_p - y_k y_k^T / d
            Jy = I_p[None, :, :] - np.einsum("ki,kj->kij", Y_new, Y_new) / float(d)
            Ops = np.einsum("kij,khjp->khip", Jy, Ops)

        # Source fields in centered coords R^p:
        # FFN unit j at x_k: f_val[k, j, p] = gelu(w_j^T x_k + b_j) * A_src_u[j]
        act_x = gelu_fp64(X_new @ W_u.T + b_u[None, :])                       # (n_new, m)
        f_vals = act_x[:, :, None] * A_src_u[None, :, :]                      # (n_new, m, p)
        # Head g at x_k: a_val[k, g, p] = M_src_h[g] @ x_k
        a_vals = np.einsum("gpq,kq->kgp", M_src_h, X_new)                     # (n_new, H, p)

        # Design D_new: (n_new, out_d, H, m) -> (n_new * out_d, H * m)
        D_new = np.einsum("khdp,kjp->kdhj", Ops, f_vals).reshape(n_new * out_d, target_cols)
        # Nuisance hh: (n_new, out_d, n_hh)
        hh_all = np.einsum("khdp,kgp->kdhg", Ops, a_vals)                     # (n_new, out_d, H, H)
        hh_t = np.array([t for t, _ in hh_labels], dtype=np.int64)
        hh_s = np.array([s for _, s in hh_labels], dtype=np.int64)
        HH_new = hh_all[:, :, hh_t, hh_s].reshape(n_new * out_d, n_hh)
        # Nuisance per-head prefix constants: Ops transposed to (n_new, out_d, H, p) -> (n_new*out_d, H*p)
        C_new = np.transpose(Ops, (0, 2, 1, 3)).reshape(n_new * out_d, H * p)
        N_new = np.hstack([HH_new, C_new])

        D_blocks.append(D_new)
        N_blocks.append(N_new)
        Y_blocks.append(tx_obs.reshape(n_new * out_d))
        n_collected = desired

        design = np.vstack(D_blocks)
        nuisance = np.vstack(N_blocks)
        obs = np.concatenate(Y_blocks)

        # Project orthogonal to nuisance column space
        n_scale = np.linalg.norm(nuisance, axis=0)
        nn = nuisance / np.where(n_scale > 0.0, n_scale, 1.0)[None, :]
        nu_u, nu_sv, _ = np.linalg.svd(nn, full_matrices=False)
        nu_rank = int(np.sum(nu_sv > (nu_sv[0] * rtol if len(nu_sv) else 0.0)))
        nbasis = nu_u[:, :nu_rank]
        proj_D = design - nbasis @ (nbasis.T @ design)
        proj_y = obs - nbasis @ (nbasis.T @ obs)

        # Rank check in unprojected column units
        orig_scales = np.linalg.norm(design, axis=0)
        rel_proj = proj_D / np.where(orig_scales > 0.0, orig_scales, 1.0)[None, :]
        rel_sv = np.linalg.svd(rel_proj, compute_uv=False)
        proj_rank = int(np.sum(rel_sv > rtol * max(1.0, float(rel_sv[0]))))

        raw_v, scaled_rank, sv_p = _scaled_lstsq(proj_D, proj_y, rtol)
        nearest = np.rint(raw_v).astype(np.int64)
        dist_bool = float(np.max(np.abs(raw_v - nearest)))
        fit_err = _relerr(proj_D @ nearest - proj_y, proj_y)
        rounds_info.append({
            "round": rd + 1,
            "probes": n_collected,
            "projected_rank": proj_rank,
            "required_rank": target_cols,
            "nuisance_rank": nu_rank,
            "nuisance_columns": nuisance_cols,
            "projected_cond": float(sv_p[0] / max(sv_p[-1], 1e-30)) if len(sv_p) else math.inf,
            "distance_to_boolean": dist_bool,
            "projected_relative_residual": fit_err,
        })
        if (proj_rank == target_cols and dist_bool <= boolean_tol
                and np.all((nearest == 0) | (nearest == 1))
                and np.linalg.norm(proj_D @ nearest - proj_y) <= residual_tol * max(1.0, float(np.linalg.norm(proj_y)))):
            break
    else:
        raise OrderRecoveryError("First-source T_x order rank/Boolean checks failed", {"rounds": rounds_info})

    table = nearest.reshape(H, m)
    head_groups, unit_groups, head_layer, unit_layer = _groups_from_table(table)
    L_rec = len(head_groups)

    # Recover shared per-layer cumulative centered prefix biases b_ell^{pre} (ell = 2..L)
    hh_bits = np.array([int(head_layer[s] < head_layer[t]) for t, s in hh_labels], dtype=np.float64)
    hh_design = nuisance[:, :n_hh]
    c_design = nuisance[:, n_hh:]
    remaining = obs - design @ nearest.astype(np.float64) - hh_design @ hh_bits

    prefix_blocks = [
        sum((c_design[:, h_idx * p:(h_idx + 1) * p] for h_idx in head_groups[ell]),
            np.zeros((len(obs), p), dtype=np.float64))
        for ell in range(1, L_rec)
    ]
    prefix_design = np.column_stack(prefix_blocks) if prefix_blocks else np.empty((len(obs), 0), dtype=np.float64)
    prefix_vals, crank, csv = _scaled_lstsq(prefix_design, remaining, rtol)
    const_rel = _relerr(prefix_design @ prefix_vals - remaining, obs)

    info = {
        "method": "Finite-scale high-ratio T_x first-source signed projection",
        "tangent_mode": tangent_mode,
        "rounds": rounds_info,
        "probes": n_collected,
        "layers_recovered": L_rec,
        "head_groups": head_groups,
        "unit_groups": unit_groups,
        "prefix_constant_rank": crank,
        "prefix_constant_columns": (L_rec - 1) * p,
        "prefix_constant_cond": float(csv[0] / max(csv[-1], 1e-30)) if len(csv) else 1.0,
        "constant_relative_residual": const_rel,
    }
    if crank != (L_rec - 1) * p:
        raise OrderRecoveryError(f"Grouped prefix constants rank deficient ({crank} < {(L_rec-1)*p})", info)
    if np.linalg.norm(prefix_design @ prefix_vals - remaining) > residual_tol * max(1.0, float(np.linalg.norm(obs))):
        raise OrderRecoveryError(f"Grouped prefix constants fail residual check ({const_rel:.3e})", info)

    prefixes = np.zeros((L_rec, p), dtype=np.float64)
    if L_rec > 1:
        prefixes[1:] = prefix_vals.reshape(L_rec - 1, p)

    total_c = np.asarray(total_const, dtype=np.float64).reshape(out_d)
    layers_out = []
    for ell in range(L_rec):
        if tangent_mode:
            # Lift centered p-dim bias to zero-mean d-dim bias (mean direction is strictly gauge-invariant behind Final LN)
            c_p = (prefixes[ell + 1] - prefixes[ell]) if ell + 1 < L_rec else (total_c - prefixes[ell])
            c_full = U @ c_p
            ly_heads = []
            for hi in head_groups[ell]:
                hd = dict(heads[hi])
                hd["O"] = U @ np.asarray(hd["O"], dtype=np.float64)
                hd["M"] = U @ np.asarray(hd["M"], dtype=np.float64)
                ly_heads.append(hd)
            ly_units = []
            for ui in unit_groups[ell]:
                un = dict(units[ui])
                un["a"] = U @ np.asarray(un["a"], dtype=np.float64)
                ly_units.append(un)
            layers_out.append({"heads": ly_heads, "units": ly_units, "c": c_full})
        else:
            c_full = (U @ (prefixes[ell + 1] - prefixes[ell]) if ell + 1 < L_rec
                      else total_c - U @ prefixes[ell])
            layers_out.append({
                "heads": [dict(heads[hi]) for hi in head_groups[ell]],
                "units": [dict(units[ui]) for ui in unit_groups[ell]],
                "c": c_full,
            })

    return layers_out, info


def _single_token_forward_and_bias_jac(
    X_kd: np.ndarray,
    packed_layers: list[dict],
    basis: np.ndarray,
    theta: np.ndarray,
    eps: float,
    final_norm: dict | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact single-token (n=1) forward evaluation and analytic Jacobian w.r.t. identifiable
    per-layer biases theta.

    - If final_norm is None: theta has size (L-1)*p + d (centered c_1..c_{L-1}, full c_L).
    - If final_norm is not None: theta has size L*p (centered c_1..c_L; mean gauge invariant).

    Returns (Y_pred of shape (K, d), Jac of shape (K*d, n_params)).
    """
    K, d = X_kd.shape
    p = basis.shape[1]
    L = len(packed_layers)
    use_fln = final_norm is not None
    I_d = np.eye(d, dtype=np.float64)
    P_d = I_d - np.ones((d, d), dtype=np.float64) / float(d)

    # Unpack bias vectors c_ell from theta
    c_list = []
    off = 0
    for ell in range(L):
        if use_fln or ell < L - 1:
            c_list.append(basis @ theta[off:off + p])
            off += p
        else:
            c_list.append(theta[off:off + d].copy())
            off += d
    n_params = off

    # Forward pass, caching per-layer state Jacobians J_layer[ell] of shape (K, d, d)
    states = X_kd.copy()
    J_layers = []
    for ell, pl in enumerate(packed_layers):
        centered = states - states.mean(axis=1, keepdims=True)
        sigma = np.sqrt((centered * centered).mean(axis=1, keepdims=True) + eps)  # (K, 1)
        u = centered / sigma  # (K, d)
        z = u @ basis         # (K, p)

        # Layer update Phi_ell(z) = M_sum @ z + sum_j a_j gelu(w_j^T z + b_j)
        pre = z @ pl["W"].T + pl["b"][None, :]     # (K, m_l)
        act = gelu_fp64(pre)                        # (K, m_l)
        gp = _gelu_prime_fp64(pre)                  # (K, m_l)
        update = z @ pl["M_sum"].T + act @ pl["A"] + c_list[ell][None, :]
        states = states + update

        # Analytic derivative d(z)/d(s) = (1/sigma) * (U^T - (1/d) z u^T): (K, p, d)
        dz_ds = (basis.T[None, :, :] - np.einsum("kp,kd->kpd", z, u) / float(d)) / sigma[:, :, None]
        # Analytic derivative d(Phi_ell)/d(z) = M_sum + A^T diag(gp) W: (K, d, p)
        dphi_dz = pl["M_sum"][None, :, :] + np.einsum("md,km,mp->kdp", pl["A"], gp, pl["W"])
        # J_layer = I_d + dphi_dz @ dz_ds: (K, d, d)
        J_layers.append(I_d[None, :, :] + np.einsum("kdp,kpe->kde", dphi_dz, dz_ds))

    if use_fln:
        centered = states - states.mean(axis=1, keepdims=True)
        sigma_f = np.sqrt((centered * centered).mean(axis=1, keepdims=True) + eps)
        u_f = centered / sigma_f
        gamma_f = final_norm["gamma"]
        beta_f = final_norm["beta"]
        Y_pred = u_f * gamma_f[None, :] + beta_f[None, :]
        # B_curr = diag(gamma_f) @ (1/sigma_f) * (P_d - (1/d) u_f u_f^T)
        dC_f = (P_d[None, :, :] - np.einsum("ki,kj->kij", u_f, u_f) / float(d)) / sigma_f[:, :, None]
        B_curr = gamma_f[None, :, None] * dC_f
    else:
        Y_pred = states
        B_curr = np.broadcast_to(I_d[None, :, :], (K, d, d)).copy()

    # Backward accumulation of dY / d(theta_ell)
    Jac = np.empty((K, d, n_params), dtype=np.float64)
    col_end = n_params
    for ell in range(L - 1, -1, -1):
        if use_fln or ell < L - 1:
            col_start = col_end - p
            Jac[:, :, col_start:col_end] = np.einsum("kde,ep->kdp", B_curr, basis)
        else:
            col_start = col_end - d
            Jac[:, :, col_start:col_end] = B_curr
        col_end = col_start
        if ell > 0:
            B_curr = np.einsum("kij,kjl->kil", B_curr, J_layers[ell])

    return Y_pred, Jac.reshape(K * d, n_params)


def refine_layer_biases_n1_fp64(
    oracle,
    layers: list[dict],
    basis: np.ndarray,
    *,
    recovered_final_norm: dict | None = None,
    seed: int = 0,
    probes: int | None = None,
    max_iter: int = 10,
) -> tuple[list[dict], dict]:
    """Stage 5: Finite-scale single-token (n=1) black-box Gauss-Newton refinement of
    per-layer biases c_1..c_L (zero ground-truth leakage, zero Q/K dependence, zero
    eta-cancellation).

    Eliminates cross-stage error propagation from Stage 1 Q/K into Stage 4 T_x prefix
    biases using ~48-64 single-token black-box queries and exact analytic Jacobians.
    """
    U = np.asarray(basis, dtype=np.float64)
    d, p = U.shape
    L = len(layers)
    cfg = oracle.config
    use_fln = bool(cfg.use_final_ln)
    if use_fln and recovered_final_norm is None:
        raise ValueError("recovered_final_norm required when config.use_final_ln=True")
    n_params = L * p if use_fln else (L - 1) * p + d
    eff_out = (p - 1) if use_fln else d
    K = probes or max(48, int(math.ceil(4.0 * n_params / max(eff_out, 1))) + 9)
    # Round K to multiple of 3 for balanced 3-scale probing
    K = int(math.ceil(K / 3.0)) * 3

    rng = np.random.default_rng(seed)
    scales = (0.15, 0.6, 2.0)
    k_per = K // 3
    X_parts = [rng.normal(0.0, sc, size=(k_per, d)).astype(np.float64) for sc in scales]
    X = np.vstack(X_parts)  # (K, d)

    # Single vectorized batch of n=1 black-box oracle calls (K raw queries total!)
    Y_obs = oracle.forward_batch(X[:, None, :])[:, 0, :]  # (K, d)
    Y_flat = Y_obs.reshape(K * d)
    Y_norm = max(float(np.linalg.norm(Y_flat)), 1e-30)

    # Pre-pack fixed layer weights (Stage 1 OV + Stage 2/3 signed FFN)
    packed = []
    theta_parts = []
    for ell, ly in enumerate(layers):
        M_sum = sum((np.asarray(h["M"], dtype=np.float64) for h in ly["heads"]),
                    np.zeros((d, p), dtype=np.float64))
        W_u = np.stack([np.asarray(u["w"], dtype=np.float64) for u in ly["units"]], axis=0)
        b_u = np.array([float(u["b"]) for u in ly["units"]], dtype=np.float64)
        A_u = np.stack([np.asarray(u["a"], dtype=np.float64) for u in ly["units"]], axis=0)
        packed.append({"M_sum": M_sum, "W": W_u, "b": b_u, "A": A_u})
        c_init = np.asarray(ly["c"], dtype=np.float64)
        if use_fln or ell < L - 1:
            theta_parts.append(U.T @ c_init)
        else:
            theta_parts.append(c_init.copy())
    theta = np.concatenate(theta_parts).astype(np.float64)

    Y_pred, Jac = _single_token_forward_and_bias_jac(X, packed, U, theta, cfg.epsilon, recovered_final_norm)
    res = Y_pred.reshape(K * d) - Y_flat
    rel = float(np.linalg.norm(res) / Y_norm)
    init_rel = rel
    sv_j = np.linalg.svd(Jac, compute_uv=False)
    jac_cond = float(sv_j[0] / max(sv_j[-1], 1e-30))

    lam = 1e-10
    iters_done = 0
    for it in range(max_iter):
        iters_done = it + 1
        JTJ = Jac.T @ Jac
        g = Jac.T @ res
        diag_j = np.maximum(np.diag(JTJ), 1e-12)
        accepted = False
        for _ in range(8):
            H_d = JTJ.copy()
            H_d[np.arange(n_params), np.arange(n_params)] += lam * diag_j
            try:
                step = np.linalg.solve(H_d, -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            th_new = theta + step
            Y_new, Jac_new = _single_token_forward_and_bias_jac(
                X, packed, U, th_new, cfg.epsilon, recovered_final_norm
            )
            res_new = Y_new.reshape(K * d) - Y_flat
            rel_new = float(np.linalg.norm(res_new) / Y_norm)
            if rel_new < rel:
                step_rel = float(np.linalg.norm(step) / max(float(np.linalg.norm(theta)), 1.0))
                theta, Y_pred, Jac, res, rel = th_new, Y_new, Jac_new, res_new, rel_new
                lam = max(lam * 0.25, 1e-14)
                accepted = True
                if step_rel < 1e-12:
                    break
                break
            else:
                lam *= 10.0
        if not accepted or (accepted and step_rel < 1e-12):
            break

    # Write refined biases back into copied layers
    refined_layers = []
    off = 0
    max_delta_c = 0.0
    for ell, ly in enumerate(layers):
        ly_new = dict(ly)
        if use_fln or ell < L - 1:
            c_new = U @ theta[off:off + p]
            off += p
        else:
            c_new = theta[off:off + d].copy()
            off += d
        max_delta_c = max(max_delta_c, float(np.max(np.abs(c_new - np.asarray(ly["c"], dtype=np.float64)))))
        ly_new["c"] = c_new
        refined_layers.append(ly_new)

    diag = {
        "method": "Finite-scale single-token (n=1) black-box bias Gauss-Newton",
        "probes": K,
        "scales": list(scales),
        "n_bias_params": n_params,
        "jacobian_cond": jac_cond,
        "init_n1_rel_residual": init_rel,
        "final_n1_rel_residual": rel,
        "max_bias_shift": max_delta_c,
        "iterations": iters_done,
    }
    return refined_layers, diag
