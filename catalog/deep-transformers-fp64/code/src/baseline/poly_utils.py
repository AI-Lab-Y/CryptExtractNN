"""Homogeneous polynomial utilities (monomial bases, sparse derivatives, division, patching)."""

from __future__ import annotations

from itertools import combinations_with_replacement
from math import comb
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.linalg import eigh, ordqz, qz


def D_q(k: int, q: int) -> int:
    """Dimension of homogeneous degree-q polynomials in k variables: comb(k + q - 1, q)."""
    return comb(k + q - 1, q)


def min_admissible_k_cubic(m: int, d: int) -> int:
    """Smallest integer 3 <= k <= d - 2 satisfying m <= floor((k+1)(k+4)(k-2)/16) (Table 2)."""
    for k in range(3, d - 1):
        cap = ((k + 1) * (k + 4) * (k - 2)) // 16
        if m <= cap:
            return k
    raise ValueError(
        f"No admissible k in [3, {d-2}] for m={m}: max cubic capacity is "
        f"{((d-1)*(d+2)*(d-4))//16}"
    )


def max_m_cubic(k: int) -> int:
    return ((k + 1) * (k + 4) * (k - 2)) // 16


def max_m_quintic(k: int) -> int:
    """Exact necessary capacity bound for degree 5 -> 6 prolongation (Opt 1D).
    For k >= 4 (where 2m + k >= D_3(k)), rho*T_3 + rho^2*P_1 saturates rho*P_3,
    so dim V_5 = 2m + D_3(k) and W_6 = T_6 + rho^2*P_2 has dim 2m + D_2(k).
    """
    D2, D3, D5, D6 = comb(k + 1, 2), comb(k + 2, 3), comb(k + 4, 5), comb(k + 5, 6)
    return (k * (D5 - D3) - D6 + D2) // (2 * (k - 1))


def min_admissible_k_quintic(m: int, d: int) -> int:
    for k in range(3, d - 1):
        if m <= max_m_quintic(k):
            return k
    raise ValueError(
        f"No admissible quintic k in [3, {d-2}] for m={m}: max quintic capacity is "
        f"{max_m_quintic(d - 2)}"
    )


def overlapping_coord_sets(d: int, k: int) -> List[List[int]]:
    """Cover {0, ..., d-1} with ceil((d-2)/(k-2)) subsets of size k, each sharing
    coordinates {0, 1} with the first set so all sets align directly to Set 0!
    """
    assert 3 <= k <= d - 2
    sets: List[List[int]] = [list(range(k))]
    nxt = k
    while nxt < d:
        rem = list(range(nxt, min(d, nxt + (k - 2))))
        # Always include {0, 1} as the 2 shared overlap coordinates; pad from earlier coords if last set is short
        cur = [0, 1] + rem
        pad_idx = k - 1
        while len(cur) < k:
            if pad_idx not in cur:
                cur.append(pad_idx)
            pad_idx -= 1
        cur = sorted(cur)
        sets.append(cur)
        nxt += k - 2
    return sets


class HomogeneousPolySpace:
    """Indexed monomial basis for P_q(z_1, ..., z_k) using exponent tuples."""

    def __init__(self, k: int, q: int):
        self.k = k
        self.q = q
        self.exps: List[Tuple[int, ...]] = []
        self.index: Dict[Tuple[int, ...], int] = {}
        for comb_idx in combinations_with_replacement(range(k), q):
            e = [0] * k
            for c in comb_idx:
                e[c] += 1
            et = tuple(e)
            self.index[et] = len(self.exps)
            self.exps.append(et)
        self.dim = len(self.exps)
        # Compact array of variable indices [dim, q] for fast evaluation
        self.var_idx = np.array(list(combinations_with_replacement(range(k), q)), dtype=np.int32)
        self.exp_arr = np.array(self.exps, dtype=np.int32)

    def eval_monomials(self, Z: np.ndarray) -> np.ndarray:
        """Evaluate all D_q(k) monomials at rows of Z [N, k]. Returns [N, dim]."""
        # Using var_idx [dim, q]: product of Z[:, var_idx] along last axis
        # Chunked if needed to keep memory tiny
        N = Z.shape[0]
        if self.q == 0:
            return np.ones((N, 1), dtype=np.float64)
        out = np.ones((N, self.dim), dtype=np.float64)
        for p in range(self.q):
            out *= Z[:, self.var_idx[:, p]]
        return out

    def linear_power(self, v: np.ndarray) -> np.ndarray:
        """Return monomial coefficient vector of (v^T z)^q in P_q."""
        # Multinomial coefficients: q! / prod(e_i!) * prod(v_i^{e_i})
        from math import factorial
        q_fact = factorial(self.q)
        coeffs = np.empty(self.dim, dtype=np.float64)
        for idx, e in enumerate(self.exps):
            denom = 1
            val = 1.0
            for i, ei in enumerate(e):
                if ei > 0:
                    denom *= factorial(ei)
                    val *= v[i] ** ei
            coeffs[idx] = (q_fact / denom) * val
        return coeffs

    def linear_power_times_linear(self, g: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Return monomial coefficient vector of (g^T z)^{q-1} (u^T z) in P_q."""
        assert self.q >= 1
        sub = HomogeneousPolySpace(self.k, self.q - 1)
        g_pow = sub.linear_power(g)
        return multiply_poly_by_linear(sub, self, g_pow, u)


def multiply_poly_by_linear(
    space_in: HomogeneousPolySpace,
    space_out: HomogeneousPolySpace,
    poly_coeffs: np.ndarray,
    lin_vec: np.ndarray,
) -> np.ndarray:
    """Multiply polynomial in P_{q-1} by (lin_vec^T z) to get coefficients in P_q."""
    assert space_in.k == space_out.k and space_out.q == space_in.q + 1
    out = np.zeros(space_out.dim, dtype=np.float64)
    k = space_in.k
    for idx_in, e in enumerate(space_in.exps):
        c = poly_coeffs[idx_in]
        if c == 0.0:
            continue
        for i in range(k):
            li = lin_vec[i]
            if li == 0.0:
                continue
            e_new = list(e)
            e_new[i] += 1
            out[space_out.index[tuple(e_new)]] += c * li
    return out


def build_diff_operators(
    space_hi: HomogeneousPolySpace,
    space_lo: HomogeneousPolySpace,
) -> List[sparse.csc_matrix]:
    """Build sparse partial differentiation matrices D_i: P_q -> P_{q-1} for i = 0..k-1."""
    assert space_hi.k == space_lo.k and space_hi.q == space_lo.q + 1
    k = space_hi.k
    ops: List[sparse.csc_matrix] = []
    for i in range(k):
        rows, cols, vals = [], [], []
        for col, e in enumerate(space_hi.exps):
            ei = e[i]
            if ei > 0:
                e_lo = list(e)
                e_lo[i] -= 1
                row = space_lo.index[tuple(e_lo)]
                rows.append(row)
                cols.append(col)
                vals.append(float(ei))
        D_i = sparse.csc_matrix((vals, (rows, cols)), shape=(space_lo.dim, space_hi.dim))
        ops.append(D_i)
    return ops


def build_rho_p1_basis(space_3: HomogeneousPolySpace) -> np.ndarray:
    """Return [D_3(k), k] matrix whose columns are rho(z)*z_1, ..., rho(z)*z_k."""
    assert space_3.q == 3
    k = space_3.k
    B = np.zeros((space_3.dim, k), dtype=np.float64)
    for j in range(k):
        for i in range(k):
            e = [0] * k
            e[i] += 2
            e[j] += 1
            B[space_3.index[tuple(e)], j] += 1.0
    return B


def build_rho_pow_p1_basis(space_p: HomogeneousPolySpace) -> np.ndarray:
    """Return [D_p(k), k] matrix whose columns are rho(z)^{(p-1)/2} * z_j for odd p."""
    assert space_p.q % 2 == 1
    k = space_p.k
    r = (space_p.q - 1) // 2
    # Start with [1] in P_0, multiply by rho(z) = sum z_i^2 repeatedly r times
    cur_space = HomogeneousPolySpace(k, 0)
    cur_poly = np.array([1.0], dtype=np.float64)
    for step in range(r):
        nxt_space = HomogeneousPolySpace(k, 2 * (step + 1))
        nxt_poly = np.zeros(nxt_space.dim, dtype=np.float64)
        for idx, e in enumerate(cur_space.exps):
            c = cur_poly[idx]
            for i in range(k):
                en = list(e)
                en[i] += 2
                nxt_poly[nxt_space.index[tuple(en)]] += c
        cur_space, cur_poly = nxt_space, nxt_poly
    B = np.zeros((space_p.dim, k), dtype=np.float64)
    for j in range(k):
        ej = np.zeros(k, dtype=np.float64)
        ej[j] = 1.0
        B[:, j] = multiply_poly_by_linear(cur_space, space_p, cur_poly, ej)
    return B


def divide_poly_by_divisor_linear_quotient(
    space_hi: HomogeneousPolySpace,
    space_div: HomogeneousPolySpace,
    dividend: np.ndarray,
    divisor: np.ndarray,
) -> np.ndarray:
    """Find linear form l in R^k minimizing || divisor * (l^T z) - dividend ||_2 (Eq. 23)."""
    assert space_hi.k == space_div.k and space_hi.q == space_div.q + 1
    k = space_hi.k
    M = np.zeros((space_hi.dim, k), dtype=np.float64)
    for i in range(k):
        ei = np.zeros(k, dtype=np.float64)
        ei[i] = 1.0
        M[:, i] = multiply_poly_by_linear(space_div, space_hi, divisor, ei)
    lin, _, _, _ = np.linalg.lstsq(M, dividend, rcond=None)
    return lin


def sample_anchors_complement(
    d: int, coord_set: Sequence[int], n_anc: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample n_anc anchors of norm sqrt(d) supported on the complement of coord_set."""
    comp = [i for i in range(d) if i not in coord_set]
    assert len(comp) >= 2
    A = np.zeros((n_anc, d), dtype=np.float64)
    raw = rng.normal(0.0, 1.0, size=(n_anc, len(comp)))
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True)
    A[:, comp] = raw * np.sqrt(d)
    return A


def remove_rho_power_and_extract_T(
    W_basis: np.ndarray,
    diff_ops: List[sparse.csc_matrix],
    m: int,
    rng: np.random.Generator,
    n_trials: int = 8,
) -> np.ndarray:
    """Step 2 (Eq. 19) stabilized: remove <rho^r> from W_{p+1} = T_{p+1} + <rho^r> by
    picking the best-conditioned random directional pair (u, v) for D_v F = D_u F_tilde.
    Returns C_basis [D_{p+1}(k), 2m] spanning T_{p+1}.
    """
    k = len(diff_ops)
    dim_w = W_basis.shape[1]
    assert dim_w == 2 * m + 1
    trials = min(n_trials, 4) if m >= 80 else n_trials
    DW_list = [D @ W_basis for D in diff_ops]
    best_gap = -1.0
    best_C = None
    for _ in range(trials):
        u = rng.normal(0.0, 1.0, size=k)
        u /= np.linalg.norm(u)
        v = rng.normal(0.0, 1.0, size=k)
        v = v - np.dot(v, u) * u
        v /= np.linalg.norm(v)
        DuW = sum(c * M for c, M in zip(u, DW_list))
        DvW = sum(c * M for c, M in zip(v, DW_list))
        M_match = np.hstack([DvW, -DuW])
        del DuW, DvW
        _, sm, Vtm = np.linalg.svd(M_match, full_matrices=True)
        del M_match
        # Rank is 2m + 2 -> check (2m+2)-th singular value sm[2*m + 1]
        gap = float(sm[2 * m + 1])
        if gap > best_gap:
            best_gap = gap
            best_C = W_basis @ Vtm[-(2 * m) :, :dim_w].T
        del Vtm
    del DW_list
    assert best_C is not None
    # Re-orthonormalize C_basis columns for cleanliness
    Q_c, _ = np.linalg.qr(best_C, mode="reduced")
    return Q_c


def _projective_real_angles(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Map near-real projective points (alpha, beta) in CP^1 to angles in [0, pi)."""
    ab = np.stack([alpha, beta], axis=1)
    ab /= np.maximum(np.linalg.norm(ab, axis=1, keepdims=True), 1e-30)
    # Remove arbitrary complex phase via z = alpha^2 + beta^2 -> e^{-i arg(z)/2}
    z = ab[:, 0] ** 2 + ab[:, 1] ** 2
    phase = np.where(np.abs(z) > 1e-14, np.exp(-0.5j * np.angle(z)), 1.0 + 0j)
    a_r = np.real(ab[:, 0] * phase)
    b_r = np.real(ab[:, 1] * phase)
    ang = np.mod(np.arctan2(a_r, b_r), np.pi)
    return ang


def _qz_recursive_deflate(
    M_ops: List[np.ndarray],
    Z_acc: np.ndarray,
    rng: np.random.Generator,
    n_trials_top: int = 3,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Recursively separate c neurons from k commuting 2c x 2c operators M_ops using
    multi-pencil QZ binary deflation along the two largest circular gaps on RP^1!

    100% immune to the 1D RP^1 birthday-paradox collision even for large m (e.g. m = 240+):
    any two neurons that happen to be close in one random pencil stay together in the same
    half-space and get cleanly separated by a fresh random pencil in the recursive subproblem!
    """
    dim = M_ops[0].shape[0]
    c = dim // 2
    k = len(M_ops)

    if c == 1:
        # Base case: exact isolated 2x2 blocks H_i = M_ops[i] -> pick best-conditioned denominator i*!
        best_i = max(range(k), key=lambda ii: float(np.linalg.svd(M_ops[ii], compute_uv=False)[-1]))
        H_inv = np.linalg.inv(M_ops[best_i])
        vec = np.array([0.5 * float(np.trace(H_inv @ M_ops[ii])) for ii in range(k)], dtype=np.float64)
        vec /= max(np.linalg.norm(vec), 1e-30)
        return [vec], [Z_acc]

    # Try a few random pencils and pick the one with largest balanced even-boundary circular gaps!
    best_min_gap = -1.0
    best_split = None
    trials = n_trials_top if c >= 4 else 2
    for _ in range(trials):
        wa = rng.normal(0.0, 1.0, size=k)
        wa /= np.linalg.norm(wa)
        wb = rng.normal(0.0, 1.0, size=k)
        wb = wb - np.dot(wb, wa) * wa
        wb /= np.linalg.norm(wb)
        M_a = sum(w * M for w, M in zip(wa, M_ops))
        M_b = sum(w * M for w, M in zip(wb, M_ops))
        AA, BB, Q0, Z0 = qz(M_b, M_a, output="complex")
        angles = _projective_real_angles(np.diag(AA), np.diag(BB))
        order = np.argsort(angles)
        ang_s = angles[order]

        # Circular gaps between consecutive sorted eigenvalues: gap[t] is between ang_s[t] and ang_s[(t+1) % dim]
        gaps = np.empty(dim, dtype=np.float64)
        gaps[:-1] = ang_s[1:] - ang_s[:-1]
        gaps[-1] = (ang_s[0] + np.pi) - ang_s[-1]

        # Find the global largest gap first -> cut circle there so pairs align to even indices (0,1), (2,3), ...
        g0 = int(np.argmax(gaps))
        # Shift sorted order so it starts right AFTER the largest gap g0!
        start = (g0 + 1) % dim
        ord_rot = np.roll(order, -start)
        gaps_rot = np.roll(gaps, -start)
        # Now pairs are (0,1), (2,3), ..., (2c-2, 2c-1), and inter-pair gaps are at ODD indices 1, 3, 5, ..., 2c-3
        # (with gaps_rot[2c-1] == gaps[g0] being the wrap-around cut!).
        inter_gaps = gaps_rot[1 : dim - 1 : 2]  # length c - 1
        # Pick the largest inter-pair gap (preferring well-balanced splits when gaps are similar)
        best_p = int(np.argmax(inter_gaps))
        cut_gap = float(min(gaps_rot[dim - 1], inter_gaps[best_p]))
        if cut_gap > best_min_gap:
            best_min_gap = cut_gap
            n_left = 2 * (best_p + 1)
            left_idx_set = set(int(x) for x in ord_rot[:n_left])
            # Store angular interval endpoints for ordqz selection on the rotated circle
            # Midpoints inside the two cut gaps define an exact half-circle / arc selector!
            ang_start = float(ang_s[start])
            ang_end = float(angles[ord_rot[n_left - 1]])
            ang_prev = float(angles[ord_rot[dim - 1]])
            ang_next = float(angles[ord_rot[n_left]])
            # Compute circular midpoints of the two cut gaps
            lo_mid = (ang_prev + 0.5 * ((ang_start - ang_prev) % np.pi)) % np.pi
            hi_mid = (ang_end + 0.5 * ((ang_next - ang_end) % np.pi)) % np.pi
            best_split = (AA, BB, Q0, Z0, n_left, lo_mid, hi_mid, left_idx_set)

    assert best_split is not None
    AA, BB, Q0, Z0, n_left, lo_mid, hi_mid, left_idx_set = best_split

    # Build arc selector on [0, pi) choosing the exact n_left eigenvalues in the arc [lo_mid -> hi_mid]
    def _arc_sel(al, be):
        ang = _projective_real_angles(al, be)
        if lo_mid < hi_mid:
            mask = (ang >= lo_mid) & (ang <= hi_mid)
        else:
            mask = (ang >= lo_mid) | (ang <= hi_mid)
        # Safety check: if rounding shifted count, fall back to exact distance to arc interior
        if int(np.sum(mask)) != n_left:
            # Compute signed circular distance from lo_mid going forward
            fwd = (ang - lo_mid) % np.pi
            idx_s = np.argsort(fwd)[:n_left]
            mask = np.zeros(len(al), dtype=bool)
            mask[idx_s] = True
        return mask

    def _arc_sel_comp(al, be):
        return ~_arc_sel(al, be)

    n_right = dim - n_left
    _, _, _, _, Q_sub_L, Z_sub_L = ordqz(AA, BB, sort=_arc_sel, output="complex")
    _, _, _, _, Q_sub_R, Z_sub_R = ordqz(AA, BB, sort=_arc_sel_comp, output="complex")

    # Extract real orthonormal bases for BOTH exact left (2*c_L) and exact right (2*c_R) deflating subspaces!
    # Crucially, ordering the complement to the top-left extracts the TRUE right invariant subspace
    # (not merely the orthogonal complement of Z_L, which would be polluted by the off-diagonal Schur block!).
    # Using the real part of the Hermitian projector Re(U_c U_c^H) via eigh is exact, fast, low-RAM,
    # and 100% immune to dgesdd repeated-singular-value non-convergence!
    def _real_basis(U_c: np.ndarray, rank_r: int) -> np.ndarray:
        Ur, Ui = np.real(U_c), np.imag(U_c)
        P_re = Ur @ Ur.T + Ui @ Ui.T
        n_dim = P_re.shape[0]
        _, V = eigh(P_re, subset_by_index=[n_dim - rank_r, n_dim - 1], overwrite_a=True)
        return np.ascontiguousarray(V)

    Q_L = _real_basis(Q0 @ Q_sub_L[:, :n_left], n_left)
    Z_L = _real_basis(Z0 @ Z_sub_L[:, :n_left], n_left)
    Q_R = _real_basis(Q0 @ Q_sub_R[:, :n_right], n_right)
    Z_R = _real_basis(Z0 @ Z_sub_R[:, :n_right], n_right)
    del AA, BB, Q0, Z0, Q_sub_L, Z_sub_L, Q_sub_R, Z_sub_R, best_split

    M_ops_L = [Q_L.T @ (M @ Z_L) for M in M_ops]
    M_ops_R = [Q_R.T @ (M @ Z_R) for M in M_ops]
    Z_acc_L = Z_acc @ Z_L
    Z_acc_R = Z_acc @ Z_R
    del Q_L, Z_L, Q_R, Z_R

    g_L, sub_L = _qz_recursive_deflate(M_ops_L, Z_acc_L, rng, n_trials_top=n_trials_top)
    del M_ops_L, Z_acc_L
    g_R, sub_R = _qz_recursive_deflate(M_ops_R, Z_acc_R, rng, n_trials_top=n_trials_top)
    return g_L + g_R, sub_L + sub_R


def qz_separate_neuron_subspaces(
    C_basis: np.ndarray,
    diff_ops: List[sparse.csc_matrix],
    m: int,
    rng: np.random.Generator,
    n_pencils: int = 3,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Stabilized Step 3-4: Recursive Multi-Pencil QZ Deflation!

    Separates all m 2D neuron subspaces from T_{p+1} without ever inverting a global D_1 C
    AND without suffering 1D RP^1 birthday-paradox collisions for large m (tested up to m=240+).

    Returns:
        g_loc:     [m, k] unit local gate directions
        subspaces: list of m matrices Z_j [2m, 2] orthonormal in C_basis coordinates
    """
    # Memory-safe Q_T via compact D_p x D_p Gram H_T = sum_i (D_i C)(D_i C)^T (avoids wide SVD!)
    D_lo = diff_ops[0].shape[0]
    H_T = np.zeros((D_lo, D_lo), dtype=np.float64)
    for D in diff_ops:
        DC = D @ C_basis
        H_T += DC @ DC.T
    _, U_ht = eigh(H_T, subset_by_index=[D_lo - 2 * m, D_lo - 1], overwrite_a=True)
    Q_T = np.ascontiguousarray(U_ht[:, ::-1])
    del H_T, U_ht
    M_ops = [Q_T.T @ (D @ C_basis) for D in diff_ops]
    del Q_T

    g_list, subspaces = _qz_recursive_deflate(M_ops, np.eye(2 * m, dtype=np.float64), rng, n_trials_top=n_pencils)
    return np.array(g_list, dtype=np.float64), subspaces


def extract_jordan_pairs_and_subspaces(
    A_list: List[np.ndarray],
    m: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Robustly extract the m gate-ratio vectors [m, len(A_list)] and 2D invariant
    subspaces E^{(j)} [2m, 2] from commuting comparison matrices A_2, ..., A_k whose
    eigenvalues form m 2x2 Jordan blocks.

    Using a random linear combination A_comb maximizes eigenvalue separation, and
    computing lambda_i^{(j)} = 0.5 * tr(E^{(j)T} A_i E^{(j)}) achieves full O(eps)
    accuracy instead of defective-eigenvector O(sqrt(eps)) accuracy!
    """
    n_ops = len(A_list)
    # Random well-scaled combination to separate all m Jordan blocks
    weights = rng.normal(0.0, 1.0, size=n_ops)
    weights /= np.linalg.norm(weights)
    A_comb = sum(w * A for w, A in zip(weights, A_list))

    evals = np.linalg.eigvals(A_comb)
    # Greedy optimal pairing of the 2m eigenvalues into m Jordan pairs
    used = np.zeros(2 * m, dtype=bool)
    # Build pairwise distance matrix (symmetric, inf on diagonal)
    dist = np.abs(evals[:, None] - evals[None, :])
    np.fill_diagonal(dist, np.inf)
    # Sort all unordered pairs by distance and match greedily (exact when blocks are separated)
    pairs = []
    flat_order = np.argsort(dist, axis=None)
    for idx in flat_order:
        i, j = divmod(int(idx), 2 * m)
        if i >= j or used[i] or used[j]:
            continue
        used[i] = True
        used[j] = True
        pairs.append((i, j))
        if len(pairs) == m:
            break
    assert len(pairs) == m, "Failed to pair 2m eigenvalues into m Jordan blocks"

    I_2m = np.eye(2 * m, dtype=np.float64)
    subspaces: List[np.ndarray] = []
    ratios = np.empty((m, n_ops), dtype=np.float64)
    for idx_j, (i1, i2) in enumerate(pairs):
        lam_c = 0.5 * float(np.real(evals[i1] + evals[i2]))
        M2 = (A_comb - lam_c * I_2m) @ (A_comb - lam_c * I_2m)
        _, _, Vt = np.linalg.svd(M2, full_matrices=False)
        E_j = Vt[-2:, :].T  # [2m, 2] orthonormal columns spanning ker((A_comb - lam I)^2)
        subspaces.append(E_j)
        for op_idx, Ai in enumerate(A_list):
            # Trace of 2x2 projected block equals 2 * lambda_i^{(j)} to full O(eps) accuracy!
            ratios[idx_j, op_idx] = 0.5 * float(np.trace(E_j.T @ (Ai @ E_j)))

    return ratios, subspaces
