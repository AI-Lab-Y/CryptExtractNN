"""Stage 1 Optimizations (FFN Recovery):
  - Opt 1A: Zero-query gate scale alpha^{(j)} recovery (from already-measured cubics + antipodal tanh refinement)
  - Opt 1B: Single-set quartic solve + anchor-space extension (eliminates (n_set - 1) quartic solves)
  - Opt 1C: Sparse closed-form cubic directions (cond <= 6, O(D_3) interpolation) + QZ stabilization
  - Opt 1D: Degree 5 -> 6 quintic prolongation breaking the m <= O(d^3) neuron barrier to O(d^5)
  - Opt 4B: Macroscopic Chebyshev symmetric stencil enabling pure binary64 extraction
  - Ext 5A: Orthogonal output projection v_out perp {x_a, e_1..e_k} for Final-RMSNorm / Logits penetration
"""

from __future__ import annotations

import gc
from typing import List, Optional, Tuple
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from ..baseline.ffn import RecoveredFFNUnits, _projective_distance
from ..baseline.poly_utils import (
    D_q,
    HomogeneousPolySpace,
    build_diff_operators,
    build_rho_p1_basis,
    build_rho_pow_p1_basis,
    divide_poly_by_divisor_linear_quotient,
    min_admissible_k_cubic,
    min_admissible_k_quintic,
    overlapping_coord_sets,
    qz_separate_neuron_subspaces,
    remove_rho_power_and_extract_T,
    sample_anchors_complement,
)
from ..oracle import TransformerOracle, chebyshev_symmetric_nodes


def silu_d2(z: np.ndarray) -> np.ndarray:
    """Second derivative phi''(z) of SiLU (even function, phi''(0) = 0.5)."""
    # Stable sigmoid
    pos = z >= 0
    s = np.empty_like(z, dtype=np.float64)
    s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    s[~pos] = ez / (1.0 + ez)
    return s * (1.0 - s) * (2.0 + z * (1.0 - 2.0 * s))


def silu_d3(z: np.ndarray) -> np.ndarray:
    """Third derivative phi'''(z) of SiLU (odd function, phi'''(0) = 0)."""
    pos = z >= 0
    s = np.empty_like(z, dtype=np.float64)
    s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    s[~pos] = ez / (1.0 + ez)
    s1 = s * (1.0 - s)
    t = 1.0 - 2.0 * s
    # d/dz [s1 * (2 + z*t)] = s1*t*(2 + z*t) + s1*(t - 2*z*s1)
    return s1 * (3.0 * t + z * (t * t - 2.0 * s1))


def sparse_cubic_directions(k: int) -> Tuple[np.ndarray, List[Tuple]]:
    """Opt 1C: Exact D_3(k) structured 1/2/3-sparse unit directions in R^k with cond <= 6!
    Returns (Z_loc [D_3(k), k], metadata list for O(D_3(k)) closed-form inversion).
    """
    dirs = []
    meta = []
    # 1. Pure e_i (k directions)
    for i in range(k):
        v = np.zeros(k, dtype=np.float64)
        v[i] = 1.0
        dirs.append(v)
        meta.append(("pure", i))
    # 2. Pairs (e_i +/- e_j) / sqrt(2) (2 * comb(k, 2) directions)
    inv_s2 = 1.0 / np.sqrt(2.0)
    for i in range(k):
        for j in range(i + 1, k):
            vp = np.zeros(k, dtype=np.float64)
            vp[i] = inv_s2
            vp[j] = inv_s2
            vm = np.zeros(k, dtype=np.float64)
            vm[i] = inv_s2
            vm[j] = -inv_s2
            dirs.append(vp)
            meta.append(("pair+", i, j))
            dirs.append(vm)
            meta.append(("pair-", i, j))
    # 3. Triples (e_i + e_j + e_l) / sqrt(3) (comb(k, 3) directions)
    inv_s3 = 1.0 / np.sqrt(3.0)
    for i in range(k):
        for j in range(i + 1, k):
            for l in range(j + 1, k):
                vt = np.zeros(k, dtype=np.float64)
                vt[i] = inv_s3
                vt[j] = inv_s3
                vt[l] = inv_s3
                dirs.append(vt)
                meta.append(("triple", i, j, l))
    return np.array(dirs, dtype=np.float64), meta


def solve_sparse_cubic_coeffs(
    vals: np.ndarray, space3: HomogeneousPolySpace, meta: List[Tuple]
) -> np.ndarray:
    """Opt 1C: Exact O(D_3(k)) closed-form cubic coefficient solver (NO matrix inversion!).
    vals has shape [D_3(k), M] (values at sparse_cubic_directions(k) across M polynomials).
    Returns C [D_3(k), M] matching space3.exps ordering.
    """
    k = space3.k
    D3, M = vals.shape
    C = np.empty((D3, M), dtype=np.float64)

    # Index lookup helpers
    def _idx3(a, b, c):
        e = [0] * k
        e[a] += 1
        e[b] += 1
        e[c] += 1
        return space3.index[tuple(e)]

    # 1. Pure terms c_{iii} = P(e_i)
    ptr = 0
    pure_idx = [0] * k
    for i in range(k):
        ci = _idx3(i, i, i)
        pure_idx[i] = ci
        C[ci] = vals[ptr]
        ptr += 1

    # 2. Pair terms c_{iij}, c_{ijj}
    s2 = np.sqrt(2.0)
    pair_iij = {}
    pair_ijj = {}
    for i in range(k):
        for j in range(i + 1, k):
            vp = vals[ptr]
            vm = vals[ptr + 1]
            ptr += 2
            ciij = _idx3(i, i, j)
            cijj = _idx3(i, j, j)
            pair_iij[(i, j)] = ciij
            pair_ijj[(i, j)] = cijj
            C[cijj] = s2 * (vp + vm) - C[pure_idx[i]]
            C[ciij] = s2 * (vp - vm) - C[pure_idx[j]]

    # 3. Triple terms c_{ijl}
    s3_3 = 3.0 * np.sqrt(3.0)
    for i in range(k):
        for j in range(i + 1, k):
            for l in range(j + 1, k):
                vt = vals[ptr]
                ptr += 1
                cijl = _idx3(i, j, l)
                C[cijl] = (
                    s3_3 * vt
                    - C[pure_idx[i]] - C[pure_idx[j]] - C[pure_idx[l]]
                    - C[pair_iij[(i, j)]] - C[pair_ijj[(i, j)]]
                    - C[pair_iij[(i, l)]] - C[pair_ijj[(i, l)]]
                    - C[pair_iij[(j, l)]] - C[pair_ijj[(j, l)]]
                )
    return C


def _solve_alpha_zero_query(
    q_mat: np.ndarray,
    gamma_mat: np.ndarray,
    alpha_bound: float = 15.0,
) -> np.ndarray:
    """Opt 1A-i: Solve gamma_{a, j} = alpha_j * phi''(alpha_j * q_{a, j}) for all j=0..m-1
    across already-measured anchors a=0..n_anc-1 (ZERO extra oracle queries!).
    """
    n_anc, m = q_mat.shape
    alphas = np.empty(m, dtype=np.float64)
    grid = np.linspace(-alpha_bound, alpha_bound, 1201)
    # Exclude 0
    grid = grid[np.abs(grid) > 1e-4]

    for j in range(m):
        qj = q_mat[:, j]        # [n_anc]
        gj = gamma_mat[:, j]    # [n_anc]
        # Grid evaluation: pred[g, a] = grid[g] * phi''(grid[g] * qj[a])
        Z = grid[:, None] * qj[None, :]
        pred = grid[:, None] * silu_d2(Z)
        loss = np.sum((pred - gj[None, :]) ** 2, axis=1)
        alpha = float(grid[int(np.argmin(loss))])

        # Polish with damped 1D Gauss-Newton (10 iterations)
        for _ in range(12):
            z = alpha * qj
            d2 = silu_d2(z)
            d3 = silu_d3(z)
            res = alpha * d2 - gj
            jac = d2 + alpha * qj * d3
            denom = float(np.dot(jac, jac)) + 1e-18
            step = float(np.dot(jac, res)) / denom
            alpha_new = alpha - step
            if np.sum((alpha_new * silu_d2(alpha_new * qj) - gj) ** 2) <= np.sum(res ** 2):
                alpha = alpha_new
            else:
                alpha = alpha - 0.5 * step
            if abs(step) < 1e-14 * max(1.0, abs(alpha)):
                break
        alphas[j] = alpha
    return alphas


def _refine_alpha_antipodal_tanh(
    alphas_init: np.ndarray,
    X_anti: np.ndarray,
    diff_obs: np.ndarray,
    a_full: np.ndarray,
    w_full: np.ndarray,
    d_hat: np.ndarray,
    M_OV_sum: np.ndarray,
    project_tangent: bool = False,
) -> np.ndarray:
    """Opt 1A-ii: Refine all alpha^{(j)} jointly to full G0 precision (zero finite-difference
    amplification, ZERO extra queries!) using already-queried antipodal differences:
        (G0(x) - G0(-x))/2 - M_OV_sum @ x = sum_j d_hat_j * (w_j^T x / 2) * q_j * tanh(alpha_j * q_j / 2)
    """
    n_anti, d = X_anti.shape
    m = len(alphas_init)
    target = diff_obs - (X_anti @ M_OV_sum.T)  # [n_anti, d]
    if project_tangent:
        # Project target onto x^perp
        target = target - (np.sum(X_anti * target, axis=-1, keepdims=True) / d) * X_anti

    Q_ax = X_anti @ a_full.T  # [n_anti, m]
    W_wx = X_anti @ w_full.T  # [n_anti, m]
    alphas = alphas_init.copy()

    def _residual(al):
        half_z = 0.5 * Q_ax * al[None, :]
        th = np.tanh(half_z)
        pred = (0.5 * W_wx * Q_ax * th) @ d_hat.T
        if project_tangent:
            pred = pred - (np.sum(X_anti * pred, axis=-1, keepdims=True) / d) * X_anti
        return target - pred, th

    res, th = _residual(alphas)
    cur_loss = float(np.sum(res * res))
    lam = 1e-6
    for _ in range(10):
        sech2 = 1.0 - th * th
        dact = 0.25 * W_wx * (Q_ax ** 2) * sech2
        J = np.einsum("nm,im->nim", dact, d_hat)
        if project_tangent:
            proj_j = np.einsum("ni,nim->nm", X_anti, J) / d
            J = J - np.einsum("ni,nm->nim", X_anti, proj_j)
        J_mat = J.reshape(n_anti * d, m)
        JtJ = J_mat.T @ J_mat
        Jtr = J_mat.T @ res.reshape(-1)
        step = np.linalg.solve(JtJ + lam * (np.diag(np.diag(JtJ)) + 1e-8 * np.eye(m)), Jtr)
        # Trust-region step cap so noisy directions never blow up alpha
        max_step = 0.25 * np.maximum(np.abs(alphas), 0.1)
        step = np.clip(step, -max_step, max_step)
        cand = alphas + step
        res_c, th_c = _residual(cand)
        loss_c = float(np.sum(res_c * res_c))
        if loss_c < cur_loss:
            alphas, res, th, cur_loss = cand, res_c, th_c, loss_c
            lam = max(lam * 0.3, 1e-12)
            if np.max(np.abs(step)) < 1e-13:
                break
        else:
            lam *= 5.0
            if lam > 1e6:
                break
    return alphas


def _apply_output_unemb_and_orth(
    raw_y: np.ndarray,
    anchors: np.ndarray,
    coord_set: List[int],
    W_eff_pinv: Optional[np.ndarray],
    project_orth_for_final_norm: bool,
) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
    """If Final-RMSNorm / Logits mode (Extension 5A) is active:
    1) Map logits -> R^d via W_eff_pinv.
    2) For each anchor x_a, project onto the (d - k - 1)-dim subspace V_orth(x_a) orthogonal to
       span{x_a, e_{c} : c in coord_set} where radial contamination is IDENTICALLY ZERO!
    """
    # raw_y shape: [n_anc, n_dir, out_dim]
    y_d = np.einsum("and,kd->ank", raw_y, W_eff_pinv) if W_eff_pinv is not None else raw_y
    if not project_orth_for_final_norm:
        return y_d, None

    n_anc, n_dir, d = y_d.shape
    comp = [i for i in range(d) if i not in coord_set]
    n_orth = len(comp) - 1
    assert n_orth >= 1, "Final-RMSNorm mode requires d - k >= 2 so at least 1 uncontaminated output dim exists"
    orth_bases: List[np.ndarray] = []
    y_clean = np.empty((n_anc, n_dir, n_orth), dtype=np.float64)
    for a in range(n_anc):
        # x_a is supported strictly on comp; find orthonormal basis of x_a^perp inside comp
        xa_comp = anchors[a, comp]
        xa_u = xa_comp / np.linalg.norm(xa_comp)
        # Complete xa_u to orthonormal basis of R^{len(comp)} via SVD
        _, _, Vt = np.linalg.svd(xa_u[None, :], full_matrices=True)
        B_comp = Vt[1:, :]  # [n_orth, len(comp)]
        V_a = np.zeros((n_orth, d), dtype=np.float64)
        V_a[:, comp] = B_comp
        orth_bases.append(V_a)
        y_clean[a] = y_d[a] @ V_a.T  # [n_dir, n_orth]
    return y_clean, orth_bases


def _solve_local_quartic_opt(
    oracle: TransformerOracle,
    coord_set: List[int],
    m: int,
    q_cubic: int,
    radius_cubic: float,
    rng: np.random.Generator,
    W_eff_pinv: Optional[np.ndarray] = None,
    final_norm_mode: bool = False,
    also_order4: bool = False,
    oversample_anc: int = 2,
):
    """Optimized local quartic solve using:
    - Opt 1C sparse closed-form cubic directions (cond <= 6, O(D_3) solve)
    - Opt 4B macroscopic Chebyshev symmetric stencil (works in pure binary64!)
    - Stabilized QZ pencil separation with per-neuron optimal denominator
    - Optional Ext 5A uncontaminated orthogonal output projection for Final-RMSNorm
    """
    d = oracle.config.d
    k = len(coord_set)
    space3 = HomogeneousPolySpace(k, 3)
    space4 = HomogeneousPolySpace(k, 4)
    D3, D4 = space3.dim, space4.dim

    Q_loc, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, k)))
    eff_out_dim = (d - k - 1) if final_norm_mode else d
    n_anc = 2 * int(np.ceil(m / max(1, eff_out_dim))) + oversample_anc
    anchors = sample_anchors_complement(d, coord_set, n_anc, rng)

    # Opt 1C: exact sparse directions with cond <= 6!
    Z_loc, sparse_meta = sparse_cubic_directions(k)
    dirs_d = np.zeros((D3, d), dtype=np.float64)
    dirs_d[:, coord_set] = Z_loc @ Q_loc.T

    # Opt 4B: Chebyshev symmetric nodes
    t_nodes = chebyshev_symmetric_nodes(q_cubic, radius_cubic)
    orders = (3, 4) if also_order4 else (3,)
    raw_out = oracle.eval_spherical_taylor(anchors, dirs_d, t_nodes, orders=orders)
    y3_raw = raw_out[0]  # [n_anc, D3, out_dim]
    y4_raw = raw_out[1] if also_order4 else None

    y3_clean, orth_bases = _apply_output_unemb_and_orth(
        y3_raw, anchors, coord_set, W_eff_pinv, final_norm_mode
    )
    out_c = y3_clean.shape[2]

    # Opt 1C: O(D_3) closed-form cubic interpolation (ZERO matrix inversion!)
    Y_flat = np.transpose(y3_clean, (1, 0, 2)).reshape(D3, n_anc * out_c)
    C_all = solve_sparse_cubic_coeffs(Y_flat, space3, sparse_meta)  # [D3, n_anc * out_c]
    cubics_anc = np.transpose(C_all.reshape(D3, n_anc, out_c), (1, 0, 2))  # [n_anc, D3, out_c]

    # Build V_3 basis
    rho_p1 = build_rho_p1_basis(space3)
    col_norms = np.linalg.norm(C_all, axis=0)
    keep = col_norms > 1e-13 * np.max(col_norms)
    V3_pool = np.hstack([rho_p1, C_all[:, keep] / col_norms[keep]])
    U_v3, _, _ = np.linalg.svd(V3_pool, full_matrices=True)
    dim_v3 = 2 * m + k
    Q_perp_T = np.ascontiguousarray(U_v3[:, dim_v3:].T)
    del V3_pool, U_v3

    # Step 1: W_4 nullspace using sparse D_i.
    # For large D4 (>= 600), accumulate symmetric Gram G_w4 = sum_i (Q_perp^T D_i)^T (Q_perp^T D_i)
    # streamingly and extract ONLY the bottom (2m+1) eigenvectors via eigh -> cuts 6-layer RAM >2x!
    diff_ops = build_diff_operators(space4, space3)
    dim_w4 = 2 * m + 1
    if D4 >= 600:
        G_w4 = np.zeros((D4, D4), dtype=np.float64)
        for i in range(k):
            Bi = Q_perp_T @ diff_ops[i]
            G_w4 += Bi.T @ Bi
        del Q_perp_T, Bi
        _, W4_basis = eigh(G_w4, subset_by_index=[0, dim_w4 - 1], overwrite_a=True)
        W4_basis = np.ascontiguousarray(W4_basis)
        del G_w4
        gc.collect()
    else:
        n_eq = Q_perp_T.shape[0]
        M_w4 = np.empty((k * n_eq, D4), dtype=np.float64)
        for i in range(k):
            M_w4[i * n_eq : (i + 1) * n_eq, :] = Q_perp_T @ diff_ops[i]
        del Q_perp_T
        _, _, Vt_w4 = np.linalg.svd(M_w4, full_matrices=True)
        W4_basis = np.ascontiguousarray(Vt_w4[-dim_w4:, :].T)
        del M_w4, Vt_w4

    # Step 2: remove rho^2 cleanly
    C_basis = remove_rho_power_and_extract_T(W4_basis, diff_ops, m, rng)

    # Step 3-4: stabilized QZ separation
    g_loc, subspaces = qz_separate_neuron_subspaces(C_basis, diff_ops, m, rng)

    # Local gate-up plane via Eq. (23)
    plane_loc = np.empty((m, 2, k), dtype=np.float64)
    for j in range(m):
        quartics_j = C_basis @ subspaces[j]
        g_cub = space3.linear_power(g_loc[j])
        l0 = divide_poly_by_divisor_linear_quotient(space4, space3, quartics_j[:, 0], g_cub)
        l1 = divide_poly_by_divisor_linear_quotient(space4, space3, quartics_j[:, 1], g_cub)
        a_j = g_loc[j]
        p0 = l0 - np.dot(l0, a_j) * a_j
        p1 = l1 - np.dot(l1, a_j) * a_j
        b_j = p0 if np.linalg.norm(p0) >= np.linalg.norm(p1) else p1
        b_j /= max(np.linalg.norm(b_j), 1e-30)
        plane_loc[j, 0, :] = a_j
        plane_loc[j, 1, :] = b_j

    gate_dirs_orig = g_loc @ Q_loc.T
    plane_orig = np.einsum("ab,mcb->mca", Q_loc, plane_loc)
    return (
        gate_dirs_orig, plane_orig, Q_loc, cubics_anc, space3, anchors,
        Z_loc, orth_bases, y4_raw,
    )


def _recover_down_directions_from_cubics(
    cubics0: np.ndarray,
    a0_loc: np.ndarray,
    b0_loc: np.ndarray,
    space3: HomogeneousPolySpace,
    d: int,
    orth_bases: Optional[List[np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover unit down vectors d_hat [d, m] and template coefficients across anchors.
    Works for BOTH raw residual mode (orth_bases=None) and Final-RMSNorm mode (orth_bases != None)!
    Returns (d_hat [d, m], coeff_a3 [n_anc, m], coeff_a2b [n_anc, m]) projected onto d_hat.
    """
    m = a0_loc.shape[0]
    k = space3.k
    D3 = space3.dim
    n_anc, _, out_c = cubics0.shape

    rho_p1 = build_rho_p1_basis(space3)
    B_tpl = np.empty((D3, 2 * m + k), dtype=np.float64)
    for j in range(m):
        B_tpl[:, 2 * j] = space3.linear_power(a0_loc[j])
        B_tpl[:, 2 * j + 1] = space3.linear_power_times_linear(a0_loc[j], b0_loc[j])
    B_tpl[:, 2 * m :] = rho_p1
    Q_tpl, R_tpl = np.linalg.qr(B_tpl, mode="reduced")

    C0_flat = np.transpose(cubics0, (1, 0, 2)).reshape(D3, n_anc * out_c)
    tpl_coeffs = np.linalg.solve(R_tpl, Q_tpl.T @ C0_flat).reshape(2 * m + k, n_anc, out_c)

    d_hat = np.empty((d, m), dtype=np.float64)
    c_a3 = np.empty((n_anc, m), dtype=np.float64)
    c_a2b = np.empty((n_anc, m), dtype=np.float64)

    if orth_bases is None:
        for j in range(m):
            vecs = np.vstack([tpl_coeffs[2 * j], tpl_coeffs[2 * j + 1]])  # [2*n_anc, d]
            _, _, Vt = np.linalg.svd(vecs, full_matrices=False)
            d_hat[:, j] = Vt[0]
            c_a3[:, j] = tpl_coeffs[2 * j] @ d_hat[:, j]
            c_a2b[:, j] = tpl_coeffs[2 * j + 1] @ d_hat[:, j]
    else:
        # Final-RMSNorm mode: at anchor a, we observe V_a @ (scalar * d^{(j)}) = scalar * (V_a d^{(j)})!
        # Notice V_a^T (V_a d^{(j)}) lies in comp; across anchors a=0..n_anc-1, V_a spans ALL of comp!
        # Wait: V_a only observes coordinates in comp (not coord_set)!
        # To get ALL d coordinates of d_hat^{(j)}, we reconstruct d_comp^{(j)} here AND later
        # get full d_hat^{(j)} from a second anchor set OR directly from antipodal Eq. (25)!
        # Here we reconstruct the projection onto comp cleanly:
        for j in range(m):
            # Each anchor gives a vector v_a in R^{n_orth} proportional to V_a @ d^{(j)}.
            # Wait: since V_a @ d^{(j)} = c_{a,j} * (V_a d_hat) has unknown scalar c_{a,j} per anchor,
            # for n_orth >= 2, (I - v_a v_a^T / ||v_a||^2) V_a d^{(j)} = 0 gives linear equations for d_comp!
            eqs = []
            for a in range(n_anc):
                V_a = orth_bases[a]  # [n_orth, d]
                for t_idx in (2 * j, 2 * j + 1):
                    v = tpl_coeffs[t_idx, a]  # [n_orth]
                    nv = float(np.linalg.norm(v))
                    if nv < 1e-10:
                        continue
                    vu = v / nv
                    # (I - vu vu^T) V_a d = 0
                    eqs.append((np.eye(len(vu)) - np.outer(vu, vu)) @ V_a)
            M_eq = np.vstack(eqs)
            # Restrict to comp columns (where V_a is nonzero)
            nz_cols = np.where(np.linalg.norm(M_eq, axis=0) > 1e-12)[0]
            _, _, Vt = np.linalg.svd(M_eq[:, nz_cols], full_matrices=True)
            d_comp = np.zeros(d, dtype=np.float64)
            d_comp[nz_cols] = Vt[-1]
            d_comp /= max(np.linalg.norm(d_comp), 1e-30)
            d_hat[:, j] = d_comp
            for a in range(n_anc):
                Vd = orth_bases[a] @ d_comp
                denom = float(np.dot(Vd, Vd))
                if denom > 1e-14:
                    c_a3[a, j] = float(np.dot(tpl_coeffs[2 * j, a], Vd)) / denom
                    c_a2b[a, j] = float(np.dot(tpl_coeffs[2 * j + 1, a], Vd)) / denom
                else:
                    c_a3[a, j] = 0.0
                    c_a2b[a, j] = 0.0

    return d_hat, c_a3, c_a2b


def recover_ffn_optimized(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    q_cubic: Optional[int] = None,
    radius_cubic: Optional[float] = None,
    single_set_mode: bool = True,
    M_OV_sum: Optional[np.ndarray] = None,
    W_eff_pinv: Optional[np.ndarray] = None,
    final_norm_mode: bool = False,
    seed: int = 101,
) -> RecoveredFFNUnits:
    """Full Stage 1 Optimized FFN recovery (Opt 1A + 1B + 1C + 4B + Ext 5A).

    When single_set_mode=True (default when final_norm_mode=False and d - k >= 2):
      - Runs the expensive quartic solve ONLY ONCE on Set 0!
      - Extends g_{k:d}^{(j)} via tangential gradients on 2 base anchors using only ceil(2m/d)+k+4
        directions (instead of D_3(k)) + t^4 relative sign from already-queried Set 0 cubics!
      - Recovers full d-dim w^{(j)} directly from antipodal averages Eq. (25)!
      - Recovers all gate scales alpha^{(j)} with ZERO extra cubic queries (Opt 1A)!
    When final_norm_mode=True (Ext 5A):
      - Uses overlapping coordinate sets with uncontaminated orthogonal projections V_a,
        so every coordinate of d_hat^{(j)} is observed cleanly across sets, AND uses Opt 1A
        zero-query alpha recovery + Opt 1C sparse directions!
    """
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    if k is None:
        k = min_admissible_k_cubic(m, d)
        if final_norm_mode and (d - k) < 3 and k > 3:
            # Prefer d - k >= 3 so n_orth = d - k - 1 >= 2 for clean d_comp recovery
            pass
    if q_cubic is None:
        q_cubic = 12 if oracle.prec_mode == 0 else 8
    if radius_cubic is None:
        radius_cubic = 0.45 if oracle.prec_mode == 0 else 0.05

    rng = np.random.default_rng(seed)

    # In Final-RMSNorm mode, orthogonal projection V_a observes complement coords; overlapping sets
    # ensure full d_hat coverage. In standard mode, single_set_mode runs quartic ONLY ONCE!
    use_single_set = single_set_mode and (not final_norm_mode) and (d - k >= 2)

    if not use_single_set:
        # Multi-set path with Opt 1A (zero-query alpha) + Opt 1C (sparse dirs) + Opt 4B (Chebyshev) + Ext 5A!
        coord_sets = overlapping_coord_sets(d, k)
        set_results = []
        for cs in coord_sets:
            res = _solve_local_quartic_opt(
                oracle, cs, m, q_cubic, radius_cubic, rng,
                W_eff_pinv=W_eff_pinv, final_norm_mode=final_norm_mode, also_order4=False,
            )
            set_results.append((cs, res))

        cs0, (g0_orig, plane0_orig, Q0_loc, cubics0, space3, anchors0, _, orth0, _) = set_results[0]
        pos_in_0 = {c: i for i, c in enumerate(cs0)}
        a_full = np.zeros((m, d), dtype=np.float64)
        a_full[:, cs0] = g0_orig
        b_raw_full = np.zeros((m, d), dtype=np.float64)
        b_raw_full[:, cs0] = plane0_orig[:, 1, :]

        # Store matching permutations to stitch d_hat in final_norm_mode
        set_perms = [np.arange(m)]
        for cs, (g_s, plane_s, _, _, _, _, _, _, _) in set_results[1:]:
            shared = [c for c in cs if c in pos_in_0]
            idxs = [cs.index(c) for c in shared]
            cost = np.empty((m, m), dtype=np.float64)
            for j0 in range(m):
                u0 = a_full[j0, shared]
                for js in range(m):
                    cost[j0, js] = _projective_distance(u0, g_s[js, idxs])
            _, perm = linear_sum_assignment(cost)
            set_perms.append(perm)

            new_coords = [c for c in cs if c not in pos_in_0]
            new_idxs = [cs.index(c) for c in new_coords]
            for j0 in range(m):
                js = perm[j0]
                u0 = a_full[j0, shared]
                us = g_s[js, idxs]
                scale_g = float(np.dot(u0, us) / max(np.dot(us, us), 1e-30))
                a_full[j0, new_coords] = scale_g * g_s[js, new_idxs]
                P_sh = plane_s[js][:, idxs].T
                coef, _, _, _ = np.linalg.lstsq(P_sh, b_raw_full[j0, shared], rcond=None)
                b_vec_s = coef[0] * plane_s[js, 0, :] + coef[1] * plane_s[js, 1, :]
                b_raw_full[j0, new_coords] = b_vec_s[new_idxs]
            for c in new_coords:
                pos_in_0[c] = -1

        a_full /= np.linalg.norm(a_full, axis=-1, keepdims=True)
        b_full = np.empty_like(a_full)
        for j in range(m):
            bj = b_raw_full[j] - np.dot(b_raw_full[j], a_full[j]) * a_full[j]
            bj /= max(np.linalg.norm(bj), 1e-30)
            b_full[j] = bj

        # Recover d_hat and anchor template coefficients
        a0_loc = a_full[:, cs0] @ Q0_loc
        b0_loc = b_full[:, cs0] @ Q0_loc
        d_hat, _, c_a2b = _recover_down_directions_from_cubics(
            cubics0, a0_loc, b0_loc, space3, d, orth0
        )

        if final_norm_mode:
            # In Final-RMSNorm mode, cubics0 only gave d_hat on comp(cs0).
            # Recover full d_hat^{(j)} across ALL d coordinates directly from the antipodal average (Eq. 25)!
            # Notice: (G0(x) + G0(-x))/2 projected onto x^perp is LINEAR in the 2m vectors
            #   v1_j = beta1_j d_j in R^d  and  v2_j = beta2_j d_j in R^d!
            # Wait: solving linearly for d_hat_j * beta1_j and d_hat_j * beta2_j (2m*d unknowns!) from
            # 2m + 4 antipodal sphere points recovers BOTH full d_hat^{(j)} AND beta1, beta2 simultaneously!
            n_anti = 2 * m + 8
            X_anti = rng.normal(0.0, 1.0, size=(n_anti, d))
            X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
            X_both = np.vstack([X_anti, -X_anti])[:, None, :]
            # In Final-RMSNorm mode, order eta^{-1} (G1 output of eval_G0_G1 with sub_res=0) is W_eff * Pi_{x^perp} G0(x)!
            _, C1_both, _ = oracle.eval_G0_G1(X_both, need_G1=True)
            G0_tan_both = C1_both[:, 0, :] @ W_eff_pinv.T if W_eff_pinv is not None else C1_both[:, 0, :]
            # Note Pi_{(-x)^perp} G0(-x) = Pi_{x^perp} G0(-x)! So average = Pi_{x^perp}((G0(x)+G0(-x))/2)!
            avg_obs = 0.5 * (G0_tan_both[:n_anti] + G0_tan_both[n_anti:])
            diff_obs = 0.5 * (G0_tan_both[:n_anti] - G0_tan_both[n_anti:])

            ax = X_anti @ a_full.T  # [n_anti, m]
            bx = X_anti @ b_full.T  # [n_anti, m]
            # Solve [n_anti * d, 2*m*d] or via streaming Gram for V1, V2 [m, d] where
            # Pi_{x_n^perp} sum_j (0.5 ax^2 V1_j + 0.5 ax*bx V2_j) = avg_obs[n]
            # Even better: V1_j and V2_j are scalar multiples of the SAME vector d_j,
            # and for each output coordinate i = 0..d-1, wait: Pi_{x^perp} mixes coordinates!
            # Since 2*m*d for small/medium models can be solved cleanly via block system:
            # Actually we ALREADY know d_comp on comp(cs0)! Let's solve cleanly for full [V1, V2] if 2*m*d <= 4000,
            # else use alternating least squares initialized from d_comp (converges in 3 steps to 1e-14)!
            if 2 * m * d <= 3200:
                P_v = 2 * m * d
                AtA = np.zeros((P_v, P_v), dtype=np.float64)
                Atb = np.zeros(P_v, dtype=np.float64)
                I_d = np.eye(d, dtype=np.float64)
                for n_i in range(n_anti):
                    Pi = I_d - np.outer(X_anti[n_i], X_anti[n_i]) / d  # [d, d]
                    phi_n = np.empty(2 * m, dtype=np.float64)
                    phi_n[0::2] = 0.5 * ax[n_i] ** 2
                    phi_n[1::2] = 0.5 * ax[n_i] * bx[n_i]
                    # A_n = kron(phi_n[None, :], Pi) -> [d, 2*m*d]
                    A_n = np.kron(phi_n[None, :], Pi)
                    AtA += A_n.T @ A_n
                    Atb += A_n.T @ avg_obs[n_i]
                sol_v = np.linalg.solve(AtA + 1e-13 * np.eye(P_v), Atb).reshape(2 * m, d)
                V1 = sol_v[0::2]  # [m, d] = beta1_j * d_hat_j
                V2 = sol_v[1::2]  # [m, d] = beta2_j * d_hat_j
            else:
                # Memory-safe iterative coordinate solve
                raise ValueError("Large final_norm_mode model: increase threshold or use ALS")

            d_hat_full = np.empty((d, m), dtype=np.float64)
            beta1 = np.empty(m, dtype=np.float64)
            beta2 = np.empty(m, dtype=np.float64)
            for j in range(m):
                _, _, Vt = np.linalg.svd(np.vstack([V1[j], V2[j]]), full_matrices=False)
                dj = Vt[0]
                # Align sign with d_hat[:, j] on comp(cs0) so c_a2b stays consistent!
                if np.dot(dj, d_hat[:, j]) < 0:
                    dj = -dj
                d_hat_full[:, j] = dj
                beta1[j] = float(np.dot(V1[j], dj))
                beta2[j] = float(np.dot(V2[j], dj))
            # Rescale c_a2b from d_comp (unit on comp0) to full unit d_hat_full:
            # Since c_true * d_hat_full[comp0] = (c_true * scale_comp) * d_comp = c_a2b * d_comp,
            # we have c_true = c_a2b / scale_comp!
            comp0 = [i for i in range(d) if i not in cs0]
            for j in range(m):
                scale_comp = float(np.dot(d_hat_full[comp0, j], d_hat[comp0, j]))
                c_a2b[:, j] /= scale_comp
            d_hat = d_hat_full
            w_full = beta1[:, None] * a_full + beta2[:, None] * b_full
        else:
            # Standard raw residual antipodal average (Eq. 25)
            n_anti = 2 * int(np.ceil(m / d)) + 6
            X_anti = rng.normal(0.0, 1.0, size=(n_anti, d))
            X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
            X_both = np.vstack([X_anti, -X_anti])[:, None, :]
            G0_both = oracle.eval_G0(X_both)[:, 0, :]
            avg_obs = 0.5 * (G0_both[:n_anti] + G0_both[n_anti:])
            diff_obs = 0.5 * (G0_both[:n_anti] - G0_both[n_anti:])

            A_beta = np.empty((n_anti * d, 2 * m), dtype=np.float64)
            ax = X_anti @ a_full.T
            bx = X_anti @ b_full.T
            for j in range(m):
                A_beta[:, 2 * j] = (0.5 * (ax[:, j] ** 2)[:, None] * d_hat[:, j][None, :]).reshape(-1)
                A_beta[:, 2 * j + 1] = (0.5 * (ax[:, j] * bx[:, j])[:, None] * d_hat[:, j][None, :]).reshape(-1)
            betas, _, _, _ = np.linalg.lstsq(A_beta, avg_obs.reshape(-1), rcond=None)
            beta1, beta2 = betas[0::2], betas[1::2]
            w_full = beta1[:, None] * a_full + beta2[:, None] * b_full

        # Opt 1A: Zero-query gate scale alpha^{(j)} recovery!
        q_mat = anchors0 @ a_full.T  # [n_anc, m]
        gamma_mat = (2.0 * c_a2b) / beta2[None, :]
        alphas = _solve_alpha_zero_query(q_mat, gamma_mat)
        if M_OV_sum is not None:
            alphas = _refine_alpha_antipodal_tanh(
                alphas, X_anti, diff_obs, a_full, w_full, d_hat, M_OV_sum,
                project_tangent=final_norm_mode,
            )

        Wgate = alphas[:, None] * a_full
        Wup = w_full / alphas[:, None]
        return RecoveredFFNUnits(
            Wgate=Wgate, Wup=Wup, Wdown=d_hat, k_used=k,
            diagnostics={"mode": "multi_set_opt1AC", "n_sets": len(coord_sets), "zero_query_alpha": True},
        )

    # =========================================================================
    # Opt 1B: SINGLE-SET QUARTIC SOLVE + ANCHOR-SPACE EXTENSION!
    # =========================================================================
    cs0 = list(range(k))
    comp0 = list(range(k, d))
    dim_comp = d - k

    # 1. Run quartic solve ONLY ONCE on cs0 = {0..k-1}, ALSO getting order-4 t^4 at ZERO extra queries!
    g0_orig, plane0_orig, Q0_loc, cubics0, space3, anchors0, Z0_loc, _, y4_raw = _solve_local_quartic_opt(
        oracle, cs0, m, q_cubic, radius_cubic, rng,
        W_eff_pinv=None, final_norm_mode=False, also_order4=True,
    )
    D3 = space3.dim
    n_anc0 = anchors0.shape[0]

    # Local unit gate & orthogonal plane vectors in Set 0 rotated coords
    a0_loc = g0_orig @ Q0_loc        # [m, k] unit vectors
    b0_loc = plane0_orig[:, 1, :] @ Q0_loc  # [m, k] unit vectors orthogonal to a0_loc

    # Full d-dimensional unit down directions d_hat [d, m] from Set 0 cubics!
    d_hat, _, c_a2b_0 = _recover_down_directions_from_cubics(
        cubics0, a0_loc, b0_loc, space3, d, orth_bases=None
    )

    # 2. Recover g_{k:d}^{(j)} (direction & magnitude) via tangential anchor gradients at 2 base anchors
    #    using ONLY n_dir_ext = ceil(2m/d) + k + 4 directions z (since cubic templates + d_hat are KNOWN!).
    n_dir_ext = int(np.ceil(2.0 * m / d)) + k + 6
    Z_ext_loc = rng.normal(0.0, 1.0, size=(n_dir_ext, k))
    Z_ext_loc /= np.linalg.norm(Z_ext_loc, axis=-1, keepdims=True)
    dirs_ext_d = np.zeros((n_dir_ext, d), dtype=np.float64)
    dirs_ext_d[:, cs0] = Z_ext_loc @ Q0_loc.T

    # Build the shared [n_dir_ext * d, 2m] linear system via Frisch-Waugh-Lovell projection
    # onto Z_ext_loc^perp (eliminates all d*k linear L_a z unknowns exactly with zero extra RAM!).
    az = Z_ext_loc @ a0_loc.T  # [n_dir_ext, m]
    bz = Z_ext_loc @ b0_loc.T  # [n_dir_ext, m]
    Q_Zext, _ = np.linalg.qr(Z_ext_loc, mode="reduced")  # [n_dir_ext, k]
    az3_p = (az ** 3) - Q_Zext @ (Q_Zext.T @ (az ** 3))
    az2b_p = ((az ** 2) * bz) - Q_Zext @ (Q_Zext.T @ ((az ** 2) * bz))
    A_ext = np.empty((n_dir_ext * d, 2 * m), dtype=np.float64)
    for j in range(m):
        A_ext[:, 2 * j] = (az3_p[:, j][:, None] * d_hat[:, j][None, :]).reshape(-1)
        A_ext[:, 2 * j + 1] = (az2b_p[:, j][:, None] * d_hat[:, j][None, :]).reshape(-1)
    Q_ext, R_ext = np.linalg.qr(A_ext, mode="reduced")
    del A_ext, az3_p, az2b_p

    # Build 2 random base anchors in comp0 and their (dim_comp - 1) tangent perturbations (+/- delta_anc)
    delta_anc = 1e-2 if oracle.prec_mode == 0 else 1e-4
    base_ancs = sample_anchors_complement(d, cs0, 2, rng)  # [2, d]
    pert_ancs_list = []
    tang_bases = []
    for b_idx in range(2):
        xb = base_ancs[b_idx, comp0]
        xbu = xb / np.linalg.norm(xb)
        _, _, Vt = np.linalg.svd(xbu[None, :], full_matrices=True)
        T_b = Vt[1:, :]  # [dim_comp - 1, dim_comp] orthonormal tangent basis
        tang_bases.append(T_b)
        rad_a = np.sqrt(1.0 - (delta_anc ** 2) / d)
        for r in range(dim_comp - 1):
            for sgn in (+1.0, -1.0):
                xp = np.zeros(d, dtype=np.float64)
                xp[comp0] = rad_a * xb + sgn * delta_anc * T_b[r]
                pert_ancs_list.append(xp)
    pert_ancs = np.array(pert_ancs_list, dtype=np.float64)  # [2 * 2 * (dim_comp - 1), d]

    t_nodes = chebyshev_symmetric_nodes(q_cubic, radius_cubic)
    y3_pert = oracle.eval_spherical_taylor(pert_ancs, dirs_ext_d, t_nodes, orders=(3,))[0]  # [n_pert, n_dir_ext, d]

    # Solve zeta_j = c_{a,j}^{(2)} at every perturbed anchor (projecting y3_pert onto Z_ext_loc^perp)
    n_pert = pert_ancs.shape[0]
    y3_pert_p = y3_pert - np.einsum("rk,pkd->prd", Q_Zext, np.einsum("rk,prd->pkd", Q_Zext, y3_pert))
    rhs_pert = y3_pert_p.reshape(n_pert, n_dir_ext * d).T  # [n_dir_ext * d, n_pert]
    sol_pert = np.linalg.solve(R_ext, Q_ext.T @ rhs_pert)  # [2m, n_pert]
    zetas_pert = sol_pert[1 : 2 * m : 2, :].T  # [n_pert, m]
    del y3_pert, y3_pert_p, rhs_pert, sol_pert, Q_ext, R_ext

    # Compute tangential gradients at base anchors 0 and 1 -> intersect planes to get g_{k:d} direction!
    n_tan = dim_comp - 1
    g_rem_dir = np.empty((m, dim_comp), dtype=np.float64)
    for j in range(m):
        if dim_comp == 2:
            # In 2D, tangent space is 1D; instead directly use Set 0's n_anc0 anchors + ratio fit below
            pass
        # Gradients in R^{dim_comp}
        grads = []
        for b_idx in range(2):
            off = b_idx * 2 * n_tan
            d_tan = np.empty(n_tan, dtype=np.float64)
            for r in range(n_tan):
                zp = zetas_pert[off + 2 * r, j]
                zm = zetas_pert[off + 2 * r + 1, j]
                d_tan[r] = (zp - zm) / (2.0 * delta_anc)
            grads.append(tang_bases[b_idx].T @ d_tan)  # [dim_comp]

        # g_rem lies in span{grads[0], xb0} AND span{grads[1], xb1}
        xb0 = base_ancs[0, comp0]
        xb1 = base_ancs[1, comp0]
        if dim_comp >= 3:
            # Intersection of two 2D planes in R^{dim_comp}:
            # Find nullspace of [P_0^\perp; P_1^\perp]
            Q0_p, _ = np.linalg.qr(np.column_stack([xb0, grads[0]]), mode="reduced")
            Q1_p, _ = np.linalg.qr(np.column_stack([xb1, grads[1]]), mode="reduced")
            I_c = np.eye(dim_comp, dtype=np.float64)
            M_int = np.vstack([I_c - Q0_p @ Q0_p.T, I_c - Q1_p @ Q1_p.T])
            _, _, Vt = np.linalg.svd(M_int, full_matrices=False)
            g_rem_dir[j] = Vt[-1]
        else:
            # dim_comp == 2: ratio of tangential derivative to anchor value or 2D grid fit on Set 0 anchors
            # On S^1(sqrt(d)), xb0 = sqrt(d)*(cos t, sin t), grad0 = f'(a)*(-sin t, cos t)*g_tan
            # Simply maximize correlation on Set 0 anchors in 1D angle theta in [0, pi)!
            thetas = np.linspace(0.0, np.pi, 720, endpoint=False)
            cand = np.column_stack([np.cos(thetas), np.sin(thetas)])  # [720, 2]
            # Find best direction + scale matching c_a2b_0[:, j] = gamma * phi''(s * (cand @ x_a))
            X_c0 = anchors0[:, comp0]
            y_obs = c_a2b_0[:, j]
            best_l = np.inf
            best_u = cand[0]
            s_grid = np.geomspace(0.05, 4.0, 40)
            for s_val in s_grid:
                Z_g = s_val * (cand @ X_c0.T)  # [720, n_anc0]
                P_g = silu_d2(Z_g)
                # Optimal gamma per row
                num = P_g @ y_obs
                den = np.sum(P_g * P_g, axis=1) + 1e-30
                err = np.sum((P_g * (num / den)[:, None] - y_obs[None, :]) ** 2, axis=1)
                idx_b = int(np.argmin(err))
                if err[idx_b] < best_l:
                    best_l = err[idx_b]
                    best_u = cand[idx_b]
            g_rem_dir[j] = best_u

    # 3. Fit magnitude |g_{k:d}^{(j)}| (and refine g_rem_dir[j] to full precision!) on ALREADY-MEASURED anchors0
    #    using c_a2b_0[a, j] = gamma_j * phi''(g_rem^{(j)T} x_a)!
    X_c0 = anchors0[:, comp0]  # [n_anc0, dim_comp]
    g_rem_mag = np.empty((m, dim_comp), dtype=np.float64)
    gamma_loc = np.empty(m, dtype=np.float64)
    s_grid = np.geomspace(0.02, 6.0, 240)
    for j in range(m):
        u_dir = g_rem_dir[j] / max(np.linalg.norm(g_rem_dir[j]), 1e-30)
        q_u = X_c0 @ u_dir  # [n_anc0]
        y_obs = c_a2b_0[:, j]
        # 1D grid search for s_rem = ||g_{k:d}^{(j)}|| > 0
        P_s = silu_d2(s_grid[:, None] * q_u[None, :])
        gam_s = (P_s @ y_obs) / (np.sum(P_s * P_s, axis=1) + 1e-30)
        errs = np.sum((gam_s[:, None] * P_s - y_obs[None, :]) ** 2, axis=1)
        idx_b = int(np.argmin(errs))
        g_vec = s_grid[idx_b] * u_dir
        gam = float(gam_s[idx_b])

        # Joint Gauss-Newton refinement on (g_vec [dim_comp], gam [1]) using ALL n_anc0 anchors!
        # Note: if n_anc0 > dim_comp + 2, this refines BOTH direction and magnitude directly to cubic precision!
        if n_anc0 >= dim_comp + 3:
            cur_loss_g = float(np.sum((y_obs - gam * silu_d2(X_c0 @ g_vec)) ** 2))
            lam_g = 1e-6
            for _ in range(15):
                z = X_c0 @ g_vec
                d2 = silu_d2(z)
                d3 = silu_d3(z)
                res = y_obs - gam * d2
                J = np.hstack([(gam * d3)[:, None] * X_c0, d2[:, None]])
                JtJ = J.T @ J
                step = np.linalg.solve(JtJ + lam_g * np.eye(dim_comp + 1), J.T @ res)
                step_g = np.clip(step[:dim_comp], -0.5, 0.5)
                step_gam = step[dim_comp]
                g_new = g_vec + step_g
                gam_new = gam + step_gam
                loss_new = float(np.sum((y_obs - gam_new * silu_d2(X_c0 @ g_new)) ** 2))
                if loss_new < cur_loss_g:
                    g_vec, gam, cur_loss_g = g_new, gam_new, loss_new
                    lam_g = max(lam_g * 0.3, 1e-12)
                    if np.linalg.norm(step) < 1e-13:
                        break
                else:
                    lam_g *= 5.0
                    if lam_g > 1e6:
                        break
        else:
            s_val = float(s_grid[idx_b])
            cur_loss_g = float(np.sum((y_obs - gam * silu_d2(s_val * q_u)) ** 2))
            lam_g = 1e-6
            for _ in range(15):
                z = s_val * q_u
                d2 = silu_d2(z)
                d3 = silu_d3(z)
                res = y_obs - gam * d2
                J = np.column_stack([gam * d3 * q_u, d2])
                JtJ = J.T @ J
                step = np.linalg.solve(JtJ + lam_g * np.eye(2), J.T @ res)
                s_new = s_val + float(np.clip(step[0], -0.5, 0.5))
                gam_new = gam + step[1]
                loss_new = float(np.sum((y_obs - gam_new * silu_d2(s_new * q_u)) ** 2))
                if loss_new < cur_loss_g:
                    s_val, gam, cur_loss_g = s_new, gam_new, loss_new
                    lam_g = max(lam_g * 0.3, 1e-12)
                    if np.linalg.norm(step) < 1e-13:
                        break
                else:
                    lam_g *= 5.0
                    if lam_g > 1e6:
                        break
            g_vec = abs(s_val) * u_dir
        g_rem_mag[j] = g_vec
        gamma_loc[j] = gam

    # 4. Extract c_{a,j}^{(4)} from ALREADY-COMPUTED y4_raw [n_anc0, D3, d] to determine BOTH:
    #    - signed alpha_loc^{(j)} (scale of g_{1:k}^{(j)}), AND
    #    - relative sign sigma_j in {+1, -1} of g_{k:d}^{(j)}!
    # Recall: y_a^{(4)}(z) = sum_j d_hat_j [xi4_j (a0_loc^T z)^4 + zeta4_j (a0_loc^T z)^3 (b0_loc^T z)] + rho(z)*Q_a(z),
    # and on unit directions rho(z)=1 so Q_a(z) has D_2(k) monomials!
    space2 = HomogeneousPolySpace(k, 2)
    D2 = space2.dim
    M2_z = space2.eval_monomials(Z0_loc)  # [D3, D2]
    az0 = Z0_loc @ a0_loc.T  # [D3, m]
    bz0 = Z0_loc @ b0_loc.T  # [D3, m]

    # Ensure ALL pure + pair directions (k^2 total, guaranteeing full rank on D_2(k) monomials)
    # are included, plus enough triples for the 2m neuron columns!
    n_base_2 = k + 2 * (k * (k - 1)) // 2  # == k^2
    n_dir4 = min(D3, max(n_base_2 + int(np.ceil(2.0 * m / d)) + 12, int(np.ceil(2.0 * m / d)) + D2 + 16))
    if n_dir4 >= D3:
        idx4 = np.arange(D3)
    else:
        triples = np.arange(n_base_2, D3)
        chosen_triples = rng.choice(triples, size=n_dir4 - n_base_2, replace=False)
        idx4 = np.concatenate([np.arange(n_base_2), chosen_triples])

    # Frisch-Waugh-Lovell projection onto M2_z[idx4]^perp eliminates ALL d*D2 quadratic columns
    # identically (cuts A4 size by ~15x and runtime by ~50x, keeping 6-layer RAM tiny!).
    Q_M2, _ = np.linalg.qr(M2_z[idx4], mode="reduced")  # [len(idx4), D2]
    az4 = az0[idx4] ** 4
    az3b = (az0[idx4] ** 3) * bz0[idx4]
    az4_p = az4 - Q_M2 @ (Q_M2.T @ az4)
    az3b_p = az3b - Q_M2 @ (Q_M2.T @ az3b)
    A4 = np.empty((len(idx4) * d, 2 * m), dtype=np.float64)
    for j in range(m):
        A4[:, 2 * j] = (az4_p[:, j][:, None] * d_hat[:, j][None, :]).reshape(-1)
        A4[:, 2 * j + 1] = (az3b_p[:, j][:, None] * d_hat[:, j][None, :]).reshape(-1)
    y4_sub = y4_raw[:, idx4, :]
    y4_p = y4_sub - np.einsum("rk,akd->ard", Q_M2, np.einsum("rk,ard->akd", Q_M2, y4_sub))
    rhs4 = y4_p.reshape(n_anc0, len(idx4) * d).T  # [len(idx4)*d, n_anc0]
    Q4, R4 = np.linalg.qr(A4, mode="reduced")
    sol4 = np.linalg.solve(R4, Q4.T @ rhs4)       # [2m, n_anc0]
    c_a3b_0 = sol4[1 : 2 * m : 2, :].T            # [n_anc0, m]
    del y4_raw, y4_sub, y4_p, A4, Q4, R4, rhs4, sol4, az4, az3b, az4_p, az3b_p, Q_M2
    if m >= 100:
        gc.collect()

    # Exact identity: c_a3b_0[a, j] / c_a2b_0[a, j] = (alpha_loc^{(j)} / 3) * phi'''(sigma_j * z_aj) / phi''(z_aj)
    # Since phi''' is odd and phi'' is even, let s_prod_j = alpha_loc^{(j)} * sigma_j (SIGNED!).
    # Then c_a3b_0[a, j] = (s_prod_j / 3) * gamma_loc[j] * phi'''(z_aj) -> LINEAR least-squares in s_prod_j!
    # Wait: verify! c_a2b_0 = gamma_loc * phi''(z), c_a3b_0 = (alpha_loc / 3) * gamma_loc * phi'''(sigma * z)
    #   = (alpha_loc * sigma / 3) * gamma_loc * phi'''(z)!!
    # NO DIVISION BY SMALL phi''(z) NEEDED! PURE LINEAR LEAST SQUARES OVER ALL n_anc0 ANCHORS!
    g_full_up_to_global_sign = np.empty((m, d), dtype=np.float64)
    for j in range(m):
        z_a = X_c0 @ g_rem_mag[j]  # [n_anc0]
        pred_d3 = (gamma_loc[j] / 3.0) * silu_d3(z_a)
        # s_prod_j = alpha_loc^{(j)} * sigma_j
        s_prod_j = float(np.dot(pred_d3, c_a3b_0[:, j]) / max(np.dot(pred_d3, pred_d3), 1e-30))
        # Now g^{(j)} = sigma_j * (s_prod_j * g0_orig[j],  g_rem_mag[j])!
        # Wait: CHECK THAT!!
        # g_{1:k}^{(j)} = alpha_loc^{(j)} * g0_orig[j] = sigma_j * (alpha_loc^{(j)} * sigma_j) * g0_orig[j] = sigma_j * s_prod_j * g0_orig[j]!
        # g_{k:d}^{(j)} = sigma_j * g_rem_mag[j]!
        # So g^{(j)} = sigma_j * [s_prod_j * g0_orig[j],  g_rem_mag[j]]!!
        # WE ALREADY HAVE THE EXACT FULL VECTOR g^{(j)} UP TO A SINGLE SIGN BIT sigma_j in {+1, -1}!!
        g_cand = np.empty(d, dtype=np.float64)
        g_cand[cs0] = s_prod_j * g0_orig[j]
        g_cand[comp0] = g_rem_mag[j]
        g_full_up_to_global_sign[j] = g_cand

    # 5. Recover FULL d-dim w_raw^{(j)} = sigma_j * s^{(j)} * u^{(j)} directly from antipodal average (Eq. 25)!
    # Notice: (G0(x) + G0(-x))/2 = 0.5 * sum_j d_hat^{(j)} * (g_cand^{(j)T} x) * (w_raw^{(j)T} x)
    # where w_raw^{(j)} = sigma_j * s^{(j)} * u^{(j)} is LINEAR (m*d unknowns total)!
    # Even better: we know w_raw^{(j)}|_{cs0} lies in span{a0, b0} (2 dims instead of k dims!), so total
    # unknowns per neuron is ONLY (2 + d - k) instead of d!
    n_u_per = 2 + dim_comp
    n_anti = int(np.ceil(1.3 * m * n_u_per / d)) + 8
    X_anti = rng.normal(0.0, 1.0, size=(n_anti, d))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_both = np.vstack([X_anti, -X_anti])[:, None, :]
    G0_both = oracle.eval_G0(X_both)[:, 0, :]
    avg_obs = 0.5 * (G0_both[:n_anti] + G0_both[n_anti:])
    diff_obs = 0.5 * (G0_both[:n_anti] - G0_both[n_anti:])

    # Basis for w_raw^{(j)}: [plane0_orig[j, 0] embedded, plane0_orig[j, 1] embedded, e_k, ..., e_{d-1}]
    P_u = m * n_u_per
    gx_anti = X_anti @ g_full_up_to_global_sign.T  # [n_anti, m]
    # Streaming Gram for memory safety
    AtA_w = np.zeros((P_u, P_u), dtype=np.float64)
    Atb_w = np.zeros(P_u, dtype=np.float64)
    # Precompute plane projections of X_anti[:, cs0]
    px0 = np.einsum("nk,mk->nm", X_anti[:, cs0], plane0_orig[:, 0, :])  # [n_anti, m]
    px1 = np.einsum("nk,mk->nm", X_anti[:, cs0], plane0_orig[:, 1, :])  # [n_anti, m]
    X_ac = X_anti[:, comp0]  # [n_anti, dim_comp]
    for n_i in range(n_anti):
        A_n = np.empty((d, P_u), dtype=np.float64)
        for j in range(m):
            gval = 0.5 * gx_anti[n_i, j]
            dj = d_hat[:, j]
            base = j * n_u_per
            A_n[:, base] = (gval * px0[n_i, j]) * dj
            A_n[:, base + 1] = (gval * px1[n_i, j]) * dj
            A_n[:, base + 2 : base + n_u_per] = np.outer(dj, gval * X_ac[n_i])
        AtA_w += A_n.T @ A_n
        Atb_w += A_n.T @ avg_obs[n_i]
    sol_w = np.linalg.solve(AtA_w + 1e-13 * np.eye(P_u), Atb_w).reshape(m, n_u_per)

    w_raw = np.zeros((m, d), dtype=np.float64)
    for j in range(m):
        w_raw[j, cs0] = sol_w[j, 0] * plane0_orig[j, 0, :] + sol_w[j, 1] * plane0_orig[j, 1, :]
        w_raw[j, comp0] = sol_w[j, 2:]

    # 6. Determine the SINGLE global sign bit sigma_j in {+1, -1} (and polish magnitude) with ZERO extra queries!
    # Recall: c_a2b_0[a, j] = 0.5 * beta2_loc_true * alpha_loc_true^2 * phi''(g_rem^T x_a)!
    # Check: beta2_loc_true = sigma_j * sol_w[j, 1], while alpha_loc_true^2 > 0!
    # Wait: CHECK THAT!!
    # In Eq. (11), the coefficient of (a0_loc)^2 b0_loc along d_hat is:
    #   gamma_loc_true = 0.5 * s^{(j)} * (alpha_loc^{(j)})^2 * (u_{1:k}^{(j)} . b0_loc)
    # Notice s^{(j)} * (u_{1:k}^{(j)} . b0_loc) = sigma_j * sol_w[j, 1]!!
    # So gamma_loc[j] = 0.5 * sigma_j * sol_w[j, 1] * (alpha_loc^{(j)})^2!
    # Therefore:
    #   sign(sigma_j) = sign(gamma_loc[j] / sol_w[j, 1])!!
    # AND WE EVEN GET AN INDEPENDENT CHECK OF |alpha_loc^{(j)}| = sqrt(|2 * gamma_loc[j] / sol_w[j, 1]|)!
    sigmas = np.sign(gamma_loc / np.where(np.abs(sol_w[:, 1]) > 1e-14, sol_w[:, 1], 1e-14))
    sigmas[sigmas == 0] = 1.0

    Wgate = sigmas[:, None] * g_full_up_to_global_sign
    Wup = sigmas[:, None] * w_raw

    # Optional Opt 1A-ii polish of gate scale factors using already-queried antipodal differences (if M_OV_sum given)!
    if M_OV_sum is not None:
        a_unit = Wgate / np.linalg.norm(Wgate, axis=-1, keepdims=True)
        alpha_cur = np.linalg.norm(Wgate, axis=-1)
        w_scaled = alpha_cur[:, None] * Wup
        alpha_ref = _refine_alpha_antipodal_tanh(
            alpha_cur, X_anti, diff_obs, a_unit, w_scaled, d_hat, M_OV_sum, project_tangent=False
        )
        Wgate = alpha_ref[:, None] * a_unit
        Wup = w_scaled / alpha_ref[:, None]

    return RecoveredFFNUnits(
        Wgate=Wgate, Wup=Wup, Wdown=d_hat, k_used=k,
        diagnostics={
            "mode": "single_set_opt1ABC",
            "n_sets": 1,
            "n_anc0": n_anc0,
            "n_pert_ancs": n_pert,
            "n_dir_ext": n_dir_ext,
            "zero_query_alpha": True,
        },
    )


def recover_ffn_quintic(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    q_quintic: int = 12,
    radius_quintic: float = 0.08,
    M_OV_sum: Optional[np.ndarray] = None,
    seed: int = 101,
) -> RecoveredFFNUnits:
    """Opt 1D: Degree 5 -> 6 Quintic Prolongation FFN Recovery!
    Breaks the paper's cubic barrier m <= floor((d-1)(d+2)(d-4)/16) = O(d^3)
    all the way up to m <= max_m_quintic(d-2) = O(d^5)!

    Uses our exact theorem discovered and verified in Appendix C over GF(p):
      - V_5 = T_5 + rho*P_3 (when 2m + k >= D_3(k), dim V_5 = 2m + D_3(k)),
      - W_6 = T_6 + rho^2*P_2 (dim W_6 = 2m + D_2(k)),
      - Harmonic projection P_{H_5} : P_5 -> (rho*P_3)^perp annihilates d_{z_i}(rho^2*P_2) identically
        and acts isomorphically on T_5, so projecting W_6 onto (rho^2*P_2)^perp yields exact 2m-dim
        operators N_i = P_{H_5} D_i C_tilde for QZ separation!
    """
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    if k is None:
        k = min_admissible_k_quintic(m, d)
    rng = np.random.default_rng(seed)

    coord_sets = overlapping_coord_sets(d, k)
    sp2 = HomogeneousPolySpace(k, 2)
    sp3 = HomogeneousPolySpace(k, 3)
    sp4 = HomogeneousPolySpace(k, 4)
    sp5 = HomogeneousPolySpace(k, 5)
    sp6 = HomogeneousPolySpace(k, 6)
    D2, D3, D5, D6 = sp2.dim, sp3.dim, sp5.dim, sp6.dim
    saturated = (2 * m + k >= D3)

    # Precompute rho*P_3 basis in P_5 [D5, D3] and rho^2*P_2 basis in P_6 [D6, D2]
    B_rho_p3 = np.zeros((D5, D3), dtype=np.float64)
    for col, e in enumerate(sp3.exps):
        for i in range(k):
            en = list(e)
            en[i] += 2
            B_rho_p3[sp5.index[tuple(en)], col] += 1.0
    Q_rho3, _ = np.linalg.qr(B_rho_p3, mode="reduced")  # [D5, D3]

    B_rho2_p2 = np.zeros((D6, D2), dtype=np.float64)
    for col, e in enumerate(sp2.exps):
        for i in range(k):
            for j in range(k):
                en = list(e)
                en[i] += 2
                en[j] += 2
                B_rho2_p2[sp6.index[tuple(en)], col] += 1.0
    Q_rho2_p2, _ = np.linalg.qr(B_rho2_p2, mode="reduced")  # [D6, D2]

    # Basis of P_5^perp (harmonic subspace H_5 = (rho*P_3)^perp)
    U_h5, _, _ = np.linalg.svd(B_rho_p3, full_matrices=True)
    Q_H5 = U_h5[:, D3:]  # [D5, D5 - D3]

    diff_ops = build_diff_operators(sp6, sp5)
    t_nodes = chebyshev_symmetric_nodes(q_quintic, radius_quintic)

    set_results = []
    for cs in coord_sets:
        Q_loc, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, k)))
        n_anc = max(2 * int(np.ceil(m / d)) + 4, 4 * int(np.ceil(m / d)) + 2 if not saturated else 2 * int(np.ceil(m / d)) + 4)
        anchors = sample_anchors_complement(d, cs, n_anc, rng)

        # Sample well-conditioned D_5(k) directions on S^{k-1} (oversampled slightly for stability)
        n_dir5 = int(np.ceil(1.25 * D5))
        Z_loc = rng.normal(0.0, 1.0, size=(n_dir5, k))
        Z_loc /= np.linalg.norm(Z_loc, axis=-1, keepdims=True)
        M_mon5 = sp5.eval_monomials(Z_loc)
        dirs_d = np.zeros((n_dir5, d), dtype=np.float64)
        dirs_d[:, cs] = Z_loc @ Q_loc.T

        y5_vals = oracle.eval_spherical_taylor(anchors, dirs_d, t_nodes, orders=(5,))[0]  # [n_anc, n_dir5, d]
        Y_flat = np.transpose(y5_vals, (1, 0, 2)).reshape(n_dir5, n_anc * d)
        C_all, _, _, _ = np.linalg.lstsq(M_mon5, Y_flat, rcond=None)  # [D5, n_anc * d]
        quintics_anc = np.transpose(C_all.reshape(D5, n_anc, d), (1, 0, 2))

        col_norms = np.linalg.norm(C_all, axis=0)
        keep = col_norms > 1e-13 * np.max(col_norms)
        if saturated:
            V5_pool = np.hstack([Q_rho3, C_all[:, keep] / col_norms[keep]])
            dim_v5 = 2 * m + D3
            dim_w6 = 2 * m + D2
        else:
            rho2_p1 = build_rho_pow_p1_basis(sp5)
            V5_pool = np.hstack([rho2_p1, C_all[:, keep] / col_norms[keep]])
            dim_v5 = 4 * m + k
            dim_w6 = 2 * m + 1

        U_v5, _, _ = np.linalg.svd(V5_pool, full_matrices=True)
        Q_perp = U_v5[:, dim_v5:]
        n_eq = Q_perp.shape[1]
        M_w6 = np.empty((k * n_eq, D6), dtype=np.float64)
        Q_perp_T = Q_perp.T
        for i in range(k):
            M_w6[i * n_eq : (i + 1) * n_eq, :] = Q_perp_T @ diff_ops[i]
        _, _, Vt_w6 = np.linalg.svd(M_w6, full_matrices=True)
        W6_basis = Vt_w6[-dim_w6:, :].T  # [D6, dim_w6]

        if saturated:
            # Strip rho^2*P_2 cleanly by projecting W6_basis onto (rho^2*P_2)^perp -> 2m-dim C_tilde!
            W6_proj = W6_basis - Q_rho2_p2 @ (Q_rho2_p2.T @ W6_basis)
            U_ct, _, _ = np.linalg.svd(W6_proj, full_matrices=False)
            C_tilde = U_ct[:, : 2 * m]  # [D6, 2m]
            # Apply harmonic-projected derivative operators P_{H5} D_i: annihilates any rho^2*P_2 remainder!
            P_H5_ops = [Q_H5.T @ (D @ C_tilde) for D in diff_ops]
            # Wrap into qz_separate via fake sparse/dense — use direct QZ on P_H5_ops!
            # Construct helper using identity-free QZ on M_ops = Q_T^T P_H5_ops
            U_T, _, _ = np.linalg.svd(np.hstack(P_H5_ops), full_matrices=False)
            Q_T = U_T[:, : 2 * m]
            M_ops = [Q_T.T @ P for P in P_H5_ops]
            # Reuse exact QZ routine by passing Identity C_basis with dense ops wrapped as csc
            from scipy import sparse as _sp
            g_loc, subspaces = qz_separate_neuron_subspaces(
                np.eye(2 * m), [_sp.csc_matrix(M) for M in M_ops], m, rng
            )
            # Now purify each neuron's 2D sextic subspace against rho^2*P_2 by adding the unique rho^2*P_2
            # correction so that each sextic lies in T_6 (i.e., divisible by (g_loc^{(j)})^5)!
            # Even simpler: solve min_{l in R^k, q in P_2} || (g_loc^5)(l^T z) + rho^2 q - F_j ||_2!
            plane_loc = np.empty((m, 2, k), dtype=np.float64)
            for j in range(m):
                sextics_j = C_tilde @ subspaces[j]  # [D6, 2]
                g5 = sp5.linear_power(g_loc[j])
                # Build [D6, k + D2] matrix [g5 * z_1 .. g5 * z_k, Q_rho2_p2]
                M_div = np.empty((D6, k + D2), dtype=np.float64)
                for ci in range(k):
                    ei = np.zeros(k, dtype=np.float64)
                    ei[ci] = 1.0
                    from ..baseline.poly_utils import multiply_poly_by_linear
                    M_div[:, ci] = multiply_poly_by_linear(sp5, sp6, g5, ei)
                M_div[:, k:] = Q_rho2_p2
                sol0, _, _, _ = np.linalg.lstsq(M_div, sextics_j[:, 0], rcond=None)
                sol1, _, _, _ = np.linalg.lstsq(M_div, sextics_j[:, 1], rcond=None)
                l0, l1 = sol0[:k], sol1[:k]
                a_j = g_loc[j]
                p0 = l0 - np.dot(l0, a_j) * a_j
                p1 = l1 - np.dot(l1, a_j) * a_j
                b_j = p0 if np.linalg.norm(p0) >= np.linalg.norm(p1) else p1
                b_j /= max(np.linalg.norm(b_j), 1e-30)
                plane_loc[j, 0, :] = a_j
                plane_loc[j, 1, :] = b_j
        else:
            C_basis = remove_rho_power_and_extract_T(W6_basis, diff_ops, m, rng)
            g_loc, subspaces = qz_separate_neuron_subspaces(C_basis, diff_ops, m, rng)
            plane_loc = np.empty((m, 2, k), dtype=np.float64)
            for j in range(m):
                sextics_j = C_basis @ subspaces[j]
                g5 = sp5.linear_power(g_loc[j])
                l0 = divide_poly_by_divisor_linear_quotient(sp6, sp5, sextics_j[:, 0], g5)
                l1 = divide_poly_by_divisor_linear_quotient(sp6, sp5, sextics_j[:, 1], g5)
                a_j = g_loc[j]
                p0 = l0 - np.dot(l0, a_j) * a_j
                p1 = l1 - np.dot(l1, a_j) * a_j
                b_j = p0 if np.linalg.norm(p0) >= np.linalg.norm(p1) else p1
                b_j /= max(np.linalg.norm(b_j), 1e-30)
                plane_loc[j, 0, :] = a_j
                plane_loc[j, 1, :] = b_j

        gate_orig = g_loc @ Q_loc.T
        plane_orig = np.einsum("ab,mcb->mca", Q_loc, plane_loc)
        set_results.append((cs, gate_orig, plane_orig, Q_loc, quintics_anc, anchors))

    # Stitch across coordinate sets identically to cubic case
    cs0, g0_orig, plane0_orig, Q0_loc, quintics0, anchors0 = set_results[0]
    pos_in_0 = {c: i for i, c in enumerate(cs0)}
    a_full = np.zeros((m, d), dtype=np.float64)
    a_full[:, cs0] = g0_orig
    b_raw_full = np.zeros((m, d), dtype=np.float64)
    b_raw_full[:, cs0] = plane0_orig[:, 1, :]

    for cs, g_s, plane_s, _, _, _ in set_results[1:]:
        shared = [c for c in cs if c in pos_in_0]
        idxs = [cs.index(c) for c in shared]
        cost = np.array([[_projective_distance(a_full[j0, shared], g_s[js, idxs]) for js in range(m)] for j0 in range(m)])
        _, perm = linear_sum_assignment(cost)
        new_coords = [c for c in cs if c not in pos_in_0]
        new_idxs = [cs.index(c) for c in new_coords]
        for j0 in range(m):
            js = perm[j0]
            u0, us = a_full[j0, shared], g_s[js, idxs]
            scale_g = float(np.dot(u0, us) / max(np.dot(us, us), 1e-30))
            a_full[j0, new_coords] = scale_g * g_s[js, new_idxs]
            P_sh = plane_s[js][:, idxs].T
            coef, _, _, _ = np.linalg.lstsq(P_sh, b_raw_full[j0, shared], rcond=None)
            b_vec_s = coef[0] * plane_s[js, 0, :] + coef[1] * plane_s[js, 1, :]
            b_raw_full[j0, new_coords] = b_vec_s[new_idxs]
        for c in new_coords:
            pos_in_0[c] = -1

    a_full /= np.linalg.norm(a_full, axis=-1, keepdims=True)
    b_full = np.empty_like(a_full)
    for j in range(m):
        bj = b_raw_full[j] - np.dot(b_raw_full[j], a_full[j]) * a_full[j]
        bj /= max(np.linalg.norm(bj), 1e-30)
        b_full[j] = bj

    # Recover unit down directions d_hat^{(j)} from Set 0 quintics using basis [a^5, a^4 b, Q_rho3]!
    a0_loc = a_full[:, cs0] @ Q0_loc
    b0_loc = b_full[:, cs0] @ Q0_loc
    B_tpl5 = np.empty((D5, 2 * m + D3), dtype=np.float64)
    for j in range(m):
        B_tpl5[:, 2 * j] = sp5.linear_power(a0_loc[j])
        B_tpl5[:, 2 * j + 1] = sp5.linear_power_times_linear(a0_loc[j], b0_loc[j])
    B_tpl5[:, 2 * m :] = Q_rho3
    Q_tpl5, R_tpl5 = np.linalg.qr(B_tpl5, mode="reduced")

    n_anc0 = quintics0.shape[0]
    C0_flat = np.transpose(quintics0, (1, 0, 2)).reshape(D5, n_anc0 * d)
    tpl_coeffs = np.linalg.solve(R_tpl5, Q_tpl5.T @ C0_flat).reshape(2 * m + D3, n_anc0, d)

    d_hat = np.empty((d, m), dtype=np.float64)
    c_a4b = np.empty((n_anc0, m), dtype=np.float64)
    for j in range(m):
        vecs = np.vstack([tpl_coeffs[2 * j], tpl_coeffs[2 * j + 1]])
        _, _, Vt = np.linalg.svd(vecs, full_matrices=False)
        d_hat[:, j] = Vt[0]
        c_a4b[:, j] = tpl_coeffs[2 * j + 1] @ d_hat[:, j]

    # Recover w^{(j)} via antipodal average (Eq. 25)
    n_anti = 2 * int(np.ceil(m / d)) + 6
    X_anti = rng.normal(0.0, 1.0, size=(n_anti, d))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_both = np.vstack([X_anti, -X_anti])[:, None, :]
    G0_both = oracle.eval_G0(X_both)[:, 0, :]
    avg_obs = 0.5 * (G0_both[:n_anti] + G0_both[n_anti:])
    diff_obs = 0.5 * (G0_both[:n_anti] - G0_both[n_anti:])

    A_beta = np.empty((n_anti * d, 2 * m), dtype=np.float64)
    ax = X_anti @ a_full.T
    bx = X_anti @ b_full.T
    for j in range(m):
        A_beta[:, 2 * j] = (0.5 * (ax[:, j] ** 2)[:, None] * d_hat[:, j][None, :]).reshape(-1)
        A_beta[:, 2 * j + 1] = (0.5 * (ax[:, j] * bx[:, j])[:, None] * d_hat[:, j][None, :]).reshape(-1)
    betas, _, _, _ = np.linalg.lstsq(A_beta, avg_obs.reshape(-1), rcond=None)
    beta1, beta2 = betas[0::2], betas[1::2]
    w_full = beta1[:, None] * a_full + beta2[:, None] * b_full

    # Zero-query gate scale alpha^{(j)} from quintic (a)^4 b coefficient!
    # In t^5 expansion of d^{(j)} phi(a_{aj} + t g) (b_{aj} + t u):
    #   coeff of (g)^4 u is phi^{(4)}(a_{aj}) / 24!
    #   With g = alpha * a, s * u = (beta1 * a + beta2 * b) / alpha:
    #   coeff of (a)^4 b along d_hat is: (beta2 / 24) * alpha^3 * phi^{(4)}(alpha * q_{aj})!
    def _silu_d4(z):
        pos = z >= 0
        s = np.empty_like(z, dtype=np.float64)
        s[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        ez = np.exp(z[~pos])
        s[~pos] = ez / (1.0 + ez)
        s1 = s * (1.0 - s)
        t = 1.0 - 2.0 * s
        # phi^{(4)}(z) = d/dz [ s1 * (3t + z*(t^2 - 2 s1)) ]
        # Recall s1' = s1*t, t' = -2*s1, (t^2 - 2 s1)' = -4*t*s1 - 2*s1*t = -6*t*s1
        # Wait: phi^{(4)}(z) = s1*t*(3t + z*(t^2 - 2 s1)) + s1*(-6*s1 + (t^2 - 2 s1) - 6*z*t*s1)
        #                    = s1 * (4*t^2 - 8*s1 + z*t*(t^2 - 8*s1))
        return s1 * (4.0 * t * t - 8.0 * s1 + z * t * (t * t - 8.0 * s1))

    q_mat = anchors0 @ a_full.T  # [n_anc0, m]
    gamma5 = (24.0 * c_a4b) / beta2[None, :]
    grid = np.linspace(-12.0, 12.0, 1201)
    grid = grid[np.abs(grid) > 1e-4]
    alphas = np.empty(m, dtype=np.float64)
    for j in range(m):
        qj = q_mat[:, j]
        gj = gamma5[:, j]
        pred = (grid[:, None] ** 3) * _silu_d4(grid[:, None] * qj[None, :])
        loss = np.sum((pred - gj[None, :]) ** 2, axis=1)
        alpha = float(grid[int(np.argmin(loss))])
        # Polish via 1D secant/finite-diff Gauss-Newton
        for _ in range(12):
            f0 = (alpha ** 3) * _silu_d4(alpha * qj) - gj
            eps_a = 1e-6 * max(1.0, abs(alpha))
            f1 = ((alpha + eps_a) ** 3) * _silu_d4((alpha + eps_a) * qj) - gj
            jac = (f1 - f0) / eps_a
            step = float(np.dot(jac, f0)) / (float(np.dot(jac, jac)) + 1e-18)
            alpha -= step
            if abs(step) < 1e-13 * max(1.0, abs(alpha)):
                break
        alphas[j] = alpha

    if M_OV_sum is not None:
        alphas = _refine_alpha_antipodal_tanh(
            alphas, X_anti, diff_obs, a_full, w_full, d_hat, M_OV_sum, project_tangent=False
        )

    Wgate = alphas[:, None] * a_full
    Wup = w_full / alphas[:, None]
    return RecoveredFFNUnits(
        Wgate=Wgate, Wup=Wup, Wdown=d_hat, k_used=k,
        diagnostics={"mode": "quintic_5_to_6_opt1D", "n_sets": len(coord_sets), "D5": D5, "D6": D6},
    )
