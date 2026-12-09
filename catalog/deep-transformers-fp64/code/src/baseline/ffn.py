"""Faithful baseline Section 4: FFN Component Recovery via Quartic Space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.optimize import linear_sum_assignment

from ..oracle import TransformerOracle, uniform_symmetric_nodes
from .poly_utils import (
    D_q,
    HomogeneousPolySpace,
    build_diff_operators,
    build_rho_p1_basis,
    divide_poly_by_divisor_linear_quotient,
    min_admissible_k_cubic,
    overlapping_coord_sets,
    qz_separate_neuron_subspaces,
    remove_rho_power_and_extract_T,
    sample_anchors_complement,
)


@dataclass
class RecoveredFFNUnits:
    Wgate: np.ndarray  # [m, d]
    Wup: np.ndarray    # [m, d]
    Wdown: np.ndarray  # [d, m]
    k_used: int
    diagnostics: dict


def _projective_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Distance between two directions up to nonzero scaling: min(||u/||u|| +- v/||v||||)."""
    un = u / max(np.linalg.norm(u), 1e-30)
    vn = v / max(np.linalg.norm(v), 1e-30)
    return float(min(np.linalg.norm(un - vn), np.linalg.norm(un + vn)))


def _solve_local_quartic_set(
    oracle: TransformerOracle,
    coord_set: List[int],
    m: int,
    q_cubic: int,
    tau_cubic: float,
    rng: np.random.Generator,
    oversample_anc: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, HomogeneousPolySpace, np.ndarray, np.ndarray]:
    """Run Section 4.1–4.3 on one k-coordinate subset (in rotated local orthonormal basis).

    Returns:
        gate_dirs_orig: [m, k] local gate directions in original coord_set coordinates
        plane_orig:     [m, 2, k] orthonormal local gate-up plane basis in coord_set coordinates
        Q_loc:          [k, k] local orthonormal rotation (z_orig_sub = Q_loc @ z_loc)
        cubics_anchor0: [n_anc, D_3(k), d] measured cubic polynomials in local coords
        space3:         HomogeneousPolySpace(k, 3)
        anchors:        [n_anc, d]
        Z_loc_dirs:     [D_3(k), k]
    """
    d = oracle.config.d
    k = len(coord_set)
    space3 = HomogeneousPolySpace(k, 3)
    space4 = HomogeneousPolySpace(k, 4)
    D3 = space3.dim
    D4 = space4.dim

    # Random orthogonal local rotation so coordinates are in general position (Section 4.2, p. 13)
    Q_loc, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, k)))

    # Sample n_anc = 2*ceil(m/d) + oversample anchors on complementary coordinates
    n_anc = 2 * int(np.ceil(m / d)) + oversample_anc
    anchors = sample_anchors_complement(d, coord_set, n_anc, rng)

    # Sample D_3(k) random unit directions in local coords and check monomial matrix invertibility
    for _ in range(10):
        Z_loc = rng.normal(0.0, 1.0, size=(D3, k))
        Z_loc /= np.linalg.norm(Z_loc, axis=-1, keepdims=True)
        M_mon = space3.eval_monomials(Z_loc)
        if np.linalg.cond(M_mon) < 1e9:
            break
    # Embed directions into R^d
    dirs_d = np.zeros((D3, d), dtype=np.float64)
    dirs_d[:, coord_set] = Z_loc @ Q_loc.T

    # Evaluate cubic Taylor coefficients y_a^{(3)}(z) via symmetric finite differences
    t_nodes = uniform_symmetric_nodes(q_cubic, tau_cubic)
    # Output shape: [1, n_anc, D3, d]
    y3_vals = oracle.eval_spherical_taylor(anchors, dirs_d, t_nodes, orders=(3,))[0]

    # Solve monomial coefficients for all anchors and output coordinates at once:
    # M_mon @ C_all = Y_flat, where Y_flat has shape [D3, n_anc * d]
    Y_flat = np.transpose(y3_vals, (1, 0, 2)).reshape(D3, n_anc * d)
    C_all = np.linalg.solve(M_mon, Y_flat)  # [D3, n_anc * d]
    cubics_anc = np.transpose(C_all.reshape(D3, n_anc, d), (1, 0, 2))  # [n_anc, D3, d]

    # Build basis of V_3 = span(cubics, rho*z_1..rho*z_k), dimension 2m + k (Eq. 12-13)
    rho_p1 = build_rho_p1_basis(space3)  # [D3, k]
    # Normalize columns slightly to stabilize SVD across mixed scales
    col_norms = np.linalg.norm(C_all, axis=0)
    keep = col_norms > 1e-14 * np.max(col_norms)
    V3_pool = np.hstack([rho_p1, C_all[:, keep] / col_norms[keep]])
    U_v3, s_v3, _ = np.linalg.svd(V3_pool, full_matrices=True)
    dim_v3 = 2 * m + k
    assert D3 >= dim_v3, f"D_3({k})={D3} < 2m+k={dim_v3}"
    Q_perp_T = np.ascontiguousarray(U_v3[:, dim_v3:].T)  # [D3 - (2m+k), D3]
    del V3_pool, U_v3

    # Step 1 (Eq. 16): W_4 = {F in P_4 : d_{z_i} F in V_3 for all i=1..k}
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
    else:
        n_eq_per_i = Q_perp_T.shape[0]
        M_w4 = np.empty((k * n_eq_per_i, D4), dtype=np.float64)
        for i in range(k):
            M_w4[i * n_eq_per_i : (i + 1) * n_eq_per_i, :] = (Q_perp_T @ diff_ops[i])
        del Q_perp_T
        _, s_w4, Vt_w4 = np.linalg.svd(M_w4, full_matrices=True)
        W4_basis = np.ascontiguousarray(Vt_w4[-dim_w4:, :].T)  # [D4, 2m+1]
        del M_w4, Vt_w4

    # Step 2 (Eq. 19): remove rho^2 cleanly via best-conditioned directional pair
    C_basis = remove_rho_power_and_extract_T(W4_basis, diff_ops, m, rng)

    # Step 3 & 4 (Eq. 20-22): QZ pencil separation with per-neuron optimal denominator
    g_loc, subspaces = qz_separate_neuron_subspaces(C_basis, diff_ops, m, rng)

    # Section 4.3 (Eq. 23): Recover local gate-up plane by dividing CE^{(j)} by (g_loc^{(j)})^3
    plane_loc = np.empty((m, 2, k), dtype=np.float64)
    for j in range(m):
        quartics_j = C_basis @ subspaces[j]  # [D4, 2]
        g_cub = space3.linear_power(g_loc[j])
        l0 = divide_poly_by_divisor_linear_quotient(space4, space3, quartics_j[:, 0], g_cub)
        l1 = divide_poly_by_divisor_linear_quotient(space4, space3, quartics_j[:, 1], g_cub)
        # Orthonormalize plane with first vector equal to g_loc[j]
        a_j = g_loc[j]
        p0 = l0 - np.dot(l0, a_j) * a_j
        p1 = l1 - np.dot(l1, a_j) * a_j
        b_j = p0 if np.linalg.norm(p0) >= np.linalg.norm(p1) else p1
        b_j /= max(np.linalg.norm(b_j), 1e-30)
        plane_loc[j, 0, :] = a_j
        plane_loc[j, 1, :] = b_j

    # Transform local directions and planes back to original coord_set coordinates: v_orig = Q_loc @ v_loc
    gate_dirs_orig = g_loc @ Q_loc.T  # [m, k]
    plane_orig = np.einsum("ab,mcb->mca", Q_loc, plane_loc)  # [m, 2, k]
    return gate_dirs_orig, plane_orig, Q_loc, cubics_anc, space3, anchors, Z_loc


def recover_ffn_baseline(
    oracle: TransformerOracle,
    k: Optional[int] = None,
    q_cubic: int = 8,
    tau_cubic: float = 1e-3,
    seed: int = 101,
) -> RecoveredFFNUnits:
    """Faithful baseline reproduction of Section 4 (FFN recovery)."""
    cfg = oracle.config
    d = cfg.d
    m = cfg.total_ffn
    if k is None:
        k = min_admissible_k_cubic(m, d)
    rng = np.random.default_rng(seed)
    coord_sets = overlapping_coord_sets(d, k)

    # 1. Run quartic recovery on each overlapping coordinate set
    set_results = []
    for cs in coord_sets:
        res = _solve_local_quartic_set(oracle, cs, m, q_cubic, tau_cubic, rng)
        set_results.append((cs, res))

    # 2. Stitch gate directions & gate-up planes across coordinate sets using shared coords {0, 1}
    cs0, (g0_orig, plane0_orig, Q0_loc, cubics0, space3, anchors0, Z0_loc) = set_results[0]
    pos_in_0 = {c: i for i, c in enumerate(cs0)}

    a_full = np.zeros((m, d), dtype=np.float64)
    a_full[:, cs0] = g0_orig
    # Store raw second plane vector b_raw_full (to be orthonormalized against a_full)
    b_raw_full = np.zeros((m, d), dtype=np.float64)
    b_raw_full[:, cs0] = plane0_orig[:, 1, :]

    for cs, (g_s, plane_s, _, _, _, _, _) in set_results[1:]:
        shared = [c for c in cs if c in pos_in_0]
        assert len(shared) >= 2
        idx0 = [pos_in_0[c] for c in shared]
        idxs = [cs.index(c) for c in shared]

        # Match neurons on shared coordinates via projective distance
        cost = np.empty((m, m), dtype=np.float64)
        for j0 in range(m):
            u0 = a_full[j0, shared]
            for js in range(m):
                cost[j0, js] = _projective_distance(u0, g_s[js, idxs])
        _, perm = linear_sum_assignment(cost)

        new_coords = [c for c in cs if c not in pos_in_0]
        new_idxs = [cs.index(c) for c in new_coords]
        for j0 in range(m):
            js = perm[j0]
            # Scale alignment for gate on shared coordinates
            u0 = a_full[j0, shared]
            us = g_s[js, idxs]
            scale_g = float(np.dot(u0, us) / max(np.dot(us, us), 1e-30))
            a_full[j0, new_coords] = scale_g * g_s[js, new_idxs]

            # Align plane basis on shared coordinates: find c1, c2 so c1*p0 + c2*p1 matches b_raw_full[j0, shared]
            P_shared = plane_s[js, :, idxs]  # [2, len(shared)] (note: numpy fancy indexing puts axis first -> check!)
            # Careful: plane_s[js] has shape [2, k], so plane_s[js][:, idxs] has shape [2, len(shared)]
            P_sh = plane_s[js][:, idxs].T  # [len(shared), 2]
            rhs = b_raw_full[j0, shared]
            coef, _, _, _ = np.linalg.lstsq(P_sh, rhs, rcond=None)
            b_vec_s = coef[0] * plane_s[js, 0, :] + coef[1] * plane_s[js, 1, :]
            b_raw_full[j0, new_coords] = b_vec_s[new_idxs]
        for c in new_coords:
            pos_in_0[c] = -1  # mark as filled

    # Normalize a_full and orthonormalize b_full against a_full
    a_full /= np.linalg.norm(a_full, axis=-1, keepdims=True)
    b_full = np.empty_like(a_full)
    for j in range(m):
        bj = b_raw_full[j] - np.dot(b_raw_full[j], a_full[j]) * a_full[j]
        bj /= max(np.linalg.norm(bj), 1e-30)
        b_full[j] = bj

    # 3. Recover unit down directions d_hat^{(j)} using basis (24) on Set 0 cubics
    # Convert a_full[:, cs0], b_full[:, cs0] into Set 0 local rotated coordinates
    a0_loc = a_full[:, cs0] @ Q0_loc  # [m, k]
    b0_loc = b_full[:, cs0] @ Q0_loc  # [m, k]
    rho_p1 = build_rho_p1_basis(space3)  # [D3, k]
    D3 = space3.dim
    B_tpl = np.empty((D3, 2 * m + k), dtype=np.float64)
    for j in range(m):
        B_tpl[:, 2 * j] = space3.linear_power(a0_loc[j])
        B_tpl[:, 2 * j + 1] = space3.linear_power_times_linear(a0_loc[j], b0_loc[j])
    B_tpl[:, 2 * m :] = rho_p1
    # QR factorize B_tpl once for reuse across all anchors
    Q_tpl, R_tpl = np.linalg.qr(B_tpl, mode="reduced")

    n_anc0 = cubics0.shape[0]
    # Expand all anchors' cubics [n_anc0, D3, d] -> coeffs [n_anc0, 2m+k, d]
    C0_flat = np.transpose(cubics0, (1, 0, 2)).reshape(D3, n_anc0 * d)
    tpl_coeffs = np.linalg.solve(R_tpl, Q_tpl.T @ C0_flat).reshape(2 * m + k, n_anc0, d)

    d_hat = np.empty((d, m), dtype=np.float64)
    for j in range(m):
        # Collect all vectors across anchors and both templates (2*n_anc0 vectors of length d)
        vecs = np.vstack([tpl_coeffs[2 * j], tpl_coeffs[2 * j + 1]])  # [2*n_anc0, d]
        _, _, Vt = np.linalg.svd(vecs, full_matrices=False)
        d_hat[:, j] = Vt[0]  # unit down representative

    # 4. Recover w^{(j)} = alpha^{(j)} s^{(j)} u^{(j)} via antipodal average (Eq. 25)
    n_anti = 2 * int(np.ceil(m / d)) + 4
    X_anti = rng.normal(0.0, 1.0, size=(n_anti, d))
    X_anti = X_anti / np.linalg.norm(X_anti, axis=-1, keepdims=True) * np.sqrt(d)
    X_both = np.vstack([X_anti, -X_anti])[:, None, :]  # [2*n_anti, 1, d]
    G0_both = oracle.eval_G0(X_both)[:, 0, :]          # [2*n_anti, d]
    avg_obs = 0.5 * (G0_both[:n_anti] + G0_both[n_anti:])  # [n_anti, d]

    # Build linear system [n_anti * d, 2m] for beta_1^{(j)}, beta_2^{(j)}
    A_beta = np.empty((n_anti * d, 2 * m), dtype=np.float64)
    ax = X_anti @ a_full.T  # [n_anti, m]
    bx = X_anti @ b_full.T  # [n_anti, m]
    for j in range(m):
        c1 = 0.5 * (ax[:, j] ** 2)[:, None] * d_hat[:, j][None, :]
        c2 = 0.5 * (ax[:, j] * bx[:, j])[:, None] * d_hat[:, j][None, :]
        A_beta[:, 2 * j] = c1.reshape(-1)
        A_beta[:, 2 * j + 1] = c2.reshape(-1)
    betas, _, _, _ = np.linalg.lstsq(A_beta, avg_obs.reshape(-1), rcond=None)
    beta1 = betas[0::2]
    beta2 = betas[1::2]
    w_full = beta1[:, None] * a_full + beta2[:, None] * b_full  # [m, d]

    # 5. Baseline Eq. (26): one gate-orthogonal anchor per neuron, full D_3(k)-direction cubic!
    comp0 = [i for i in range(d) if i not in cs0]
    orth_anchors = np.zeros((m, d), dtype=np.float64)
    for j in range(m):
        a_comp = a_full[j, comp0]
        # Find unit vector in comp0 orthogonal to a_comp
        v = rng.normal(0.0, 1.0, size=len(comp0))
        if np.linalg.norm(a_comp) > 1e-14:
            v = v - (np.dot(v, a_comp) / np.dot(a_comp, a_comp)) * a_comp
        v = v / np.linalg.norm(v) * np.sqrt(d)
        orth_anchors[j, comp0] = v

    dirs0_d = np.zeros((D3, d), dtype=np.float64)
    dirs0_d[:, cs0] = Z0_loc @ Q0_loc.T
    M_mon0 = space3.eval_monomials(Z0_loc)
    t_nodes = uniform_symmetric_nodes(q_cubic, tau_cubic)

    # Evaluate in chunks over neurons to keep memory tiny
    alphas = np.empty(m, dtype=np.float64)
    # Pre-LU M_mon0
    LU_mon = np.linalg.inv(M_mon0)
    chunk_m = max(1, min(m, 32))
    for s_m in range(0, m, chunk_m):
        e_m = min(m, s_m + chunk_m)
        y3_orth = oracle.eval_spherical_taylor(
            orth_anchors[s_m:e_m], dirs0_d, t_nodes, orders=(3,)
        )[0]  # [chunk, D3, d]
        for idx_loc, j in enumerate(range(s_m, e_m)):
            C_j = LU_mon @ y3_orth[idx_loc]  # [D3, d]
            coeffs_j = np.linalg.solve(R_tpl, Q_tpl.T @ C_j)  # [2m+k, d]
            vec_a2b = coeffs_j[2 * j + 1]  # alpha^{(j)} * beta2^{(j)} / 4 * d_hat^{(j)}
            proj = float(np.dot(d_hat[:, j], vec_a2b))
            alphas[j] = 4.0 * proj / beta2[j]

    Wgate = alphas[:, None] * a_full
    Wup = w_full / alphas[:, None]
    Wdown = d_hat
    return RecoveredFFNUnits(
        Wgate=Wgate,
        Wup=Wup,
        Wdown=Wdown,
        k_used=k,
        diagnostics={"n_sets": len(coord_sets), "n_anc_per_set": anchors0.shape[0], "D3": D3},
    )
