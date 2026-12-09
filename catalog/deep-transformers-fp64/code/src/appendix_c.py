"""Appendix C: Exact finite-field FFN template rank tests (3 -> 4 baseline AND 5 -> 6 extension)."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .baseline.poly_utils import (
    HomogeneousPolySpace,
    build_diff_operators,
    build_rho_p1_basis,
    build_rho_pow_p1_basis,
    max_m_cubic,
    max_m_quintic,
)


def _mod_inv_table(p: int) -> np.ndarray:
    inv = np.zeros(p, dtype=np.int64)
    inv[1] = 1
    for i in range(2, p):
        inv[i] = (p - (p // i) * inv[p % i]) % p
    return inv


def _gf_rank_and_nullspace_dim(M: np.ndarray, p: int) -> Tuple[int, int]:
    """Exact rank and nullspace dimension over GF(p) via vectorized Gaussian elimination."""
    A = np.array(M % p, dtype=np.int64, copy=True)
    n_rows, n_cols = A.shape
    inv_tab = _mod_inv_table(p)
    row = 0
    for col in range(n_cols):
        if row >= n_rows:
            break
        nz = np.nonzero(A[row:, col])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        inv_p = int(inv_tab[int(A[row, col])])
        A[row, col:] = (A[row, col:] * inv_p) % p
        # Eliminate below (only rows below needed for rank!)
        factors = A[row + 1 :, col]
        elim_rows = np.nonzero(factors)[0]
        if len(elim_rows) > 0:
            r_idx = row + 1 + elim_rows
            A[r_idx, col:] = (A[r_idx, col:] - np.outer(factors[elim_rows], A[row, col:])) % p
        row += 1
    return row, n_cols - row


def _gf_left_nullspace(V: np.ndarray, p: int) -> np.ndarray:
    """Return basis matrix Q_perp [n_rows, n_rows - rank] over GF(p) with Q_perp^T V = 0 mod p."""
    # Compute right nullspace of V^T
    A = np.array(V.T % p, dtype=np.int64, copy=True)
    n_rows, n_cols = A.shape
    inv_tab = _mod_inv_table(p)
    piv_cols: List[int] = []
    row = 0
    for col in range(n_cols):
        if row >= n_rows:
            break
        nz = np.nonzero(A[row:, col])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        inv_p = int(inv_tab[int(A[row, col])])
        A[row, col:] = (A[row, col:] * inv_p) % p
        # Eliminate BOTH above and below for RREF
        for r in range(n_rows):
            if r != row and A[r, col] != 0:
                f = int(A[r, col])
                A[r, col:] = (A[r, col:] - f * A[row, col:]) % p
        piv_cols.append(col)
        row += 1
    piv_set = set(piv_cols)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    null = np.zeros((n_cols, len(free_cols)), dtype=np.int64)
    for k_idx, fc in enumerate(free_cols):
        null[fc, k_idx] = 1
        for r_idx, pc in enumerate(piv_cols):
            null[pc, k_idx] = (-A[r_idx, fc]) % p
    return null


def _linear_power_mod(space: HomogeneousPolySpace, v: np.ndarray, p: int) -> np.ndarray:
    from math import factorial
    q_fact = factorial(space.q) % p
    out = np.empty(space.dim, dtype=np.int64)
    for idx, e in enumerate(space.exps):
        denom = 1
        val = 1
        for i, ei in enumerate(e):
            if ei > 0:
                denom = (denom * factorial(ei)) % p
                val = (val * pow(int(v[i]), ei, p)) % p
        coeff = (q_fact * pow(denom, p - 2, p)) % p
        out[idx] = (coeff * val) % p
    return out


def _mul_linear_mod(
    sp_in: HomogeneousPolySpace, sp_out: HomogeneousPolySpace,
    poly: np.ndarray, lin: np.ndarray, p: int
) -> np.ndarray:
    out = np.zeros(sp_out.dim, dtype=np.int64)
    k = sp_in.k
    for idx, e in enumerate(sp_in.exps):
        c = int(poly[idx])
        if c == 0:
            continue
        for i in range(k):
            li = int(lin[i])
            if li == 0:
                continue
            en = list(e)
            en[i] += 1
            j = sp_out.index[tuple(en)]
            out[j] = (out[j] + c * li) % p
    return out


def _mul_rho_mod(sp_in: HomogeneousPolySpace, sp_out: HomogeneousPolySpace, poly: np.ndarray, p: int) -> np.ndarray:
    out = np.zeros(sp_out.dim, dtype=np.int64)
    k = sp_in.k
    for idx, e in enumerate(sp_in.exps):
        c = int(poly[idx])
        if c == 0:
            continue
        for i in range(k):
            en = list(e)
            en[i] += 2
            j = sp_out.index[tuple(en)]
            out[j] = (out[j] + c) % p
    return out


def test_cubic_boundary_rank(k: int, m: int, p: int, seed: int = 42) -> Tuple[int, int]:
    """Exact GF(p) test for degree 3 -> 4: returns (dim V_3, dim W_4)."""
    rng = np.random.default_rng(seed + 1000 * k + m)
    sp2 = HomogeneousPolySpace(k, 2)
    sp3 = HomogeneousPolySpace(k, 3)
    sp4 = HomogeneousPolySpace(k, 4)

    cols = []
    for _ in range(m):
        g = rng.integers(1, p, size=k, dtype=np.int64)
        u = rng.integers(1, p, size=k, dtype=np.int64)
        g2 = _linear_power_mod(sp2, g, p)
        cols.append(_mul_linear_mod(sp2, sp3, g2, g, p))
        cols.append(_mul_linear_mod(sp2, sp3, g2, u, p))
    rho_p1 = build_rho_p1_basis(sp3).astype(np.int64) % p
    V_mat = np.hstack([np.column_stack(cols), rho_p1]) % p
    Q_perp = _gf_left_nullspace(V_mat, p)
    dim_V3 = sp3.dim - Q_perp.shape[1]

    diff_ops = build_diff_operators(sp4, sp3)
    blocks = []
    Q_T = Q_perp.T % p
    for i in range(k):
        Di_dense = diff_ops[i].toarray().astype(np.int64) % p
        blocks.append((Q_T @ Di_dense) % p)
    M_w4 = np.vstack(blocks) % p
    _, dim_W4 = _gf_rank_and_nullspace_dim(M_w4, p)
    return dim_V3, dim_W4


def test_quintic_boundary_rank(k: int, m: int, p: int, seed: int = 42) -> Tuple[int, int]:
    """Exact GF(p) test for degree 5 -> 6 (Opt 1D): returns (dim V_5, dim W_6)."""
    rng = np.random.default_rng(seed + 5000 * k + m)
    sp2 = HomogeneousPolySpace(k, 2)
    sp3 = HomogeneousPolySpace(k, 3)
    sp4 = HomogeneousPolySpace(k, 4)
    sp5 = HomogeneousPolySpace(k, 5)
    sp6 = HomogeneousPolySpace(k, 6)

    cols = []
    for _ in range(m):
        g = rng.integers(1, p, size=k, dtype=np.int64)
        u = rng.integers(1, p, size=k, dtype=np.int64)
        g2 = _linear_power_mod(sp2, g, p)
        g3 = _mul_linear_mod(sp2, sp3, g2, g, p)
        g2u = _mul_linear_mod(sp2, sp3, g2, u, p)
        g4 = _mul_linear_mod(sp3, sp4, g3, g, p)
        cols.append(_mul_linear_mod(sp4, sp5, g4, g, p))
        cols.append(_mul_linear_mod(sp4, sp5, g4, u, p))
        cols.append(_mul_rho_mod(sp3, sp5, g3, p))
        cols.append(_mul_rho_mod(sp3, sp5, g2u, p))
    rho2_p1 = build_rho_pow_p1_basis(sp5).astype(np.int64) % p
    V_mat = np.hstack([np.column_stack(cols), rho2_p1]) % p
    Q_perp = _gf_left_nullspace(V_mat, p)
    dim_V5 = sp5.dim - Q_perp.shape[1]

    diff_ops = build_diff_operators(sp6, sp5)
    blocks = []
    Q_T = Q_perp.T % p
    for i in range(k):
        Di_dense = diff_ops[i].toarray().astype(np.int64) % p
        blocks.append((Q_T @ Di_dense) % p)
    M_w6 = np.vstack(blocks) % p
    _, dim_W6 = _gf_rank_and_nullspace_dim(M_w6, p)
    return dim_V5, dim_W6


def run_appendix_c_suite(k_cubic_max: int = 12, k_quintic_max: int = 7) -> Dict[str, list]:
    """Run exact finite-field boundary + control (+1) tests for 3->4 and 5->6."""
    cubic_res = []
    for k in range(3, k_cubic_max + 1):
        p = 1009 if k <= 12 else 65521
        m_max = max_m_cubic(k)
        v_b, w_b = test_cubic_boundary_rank(k, m_max, p)
        v_c, w_c = test_cubic_boundary_rank(k, m_max + 1, p)
        cubic_res.append({
            "k": k, "m_max": m_max, "p": p,
            "boundary_V3": v_b, "expected_V3": 2 * m_max + k,
            "boundary_W4": w_b, "expected_W4": 2 * m_max + 1,
            "boundary_ok": (v_b == 2 * m_max + k and w_b == 2 * m_max + 1),
            "control_W4": w_c, "control_gt": (w_c > 2 * (m_max + 1) + 1),
        })

    quintic_res = []
    from math import comb
    for k in range(3, k_quintic_max + 1):
        p = 65521
        m_max = max_m_quintic(k)
        D2, D3 = comb(k + 1, 2), comb(k + 2, 3)
        v_b, w_b = test_quintic_boundary_rank(k, m_max, p)
        v_c, w_c = test_quintic_boundary_rank(k, m_max + 1, p)
        sat_b = (2 * m_max + k >= D3)
        sat_c = (2 * (m_max + 1) + k >= D3)
        exp_v5 = (2 * m_max + D3) if sat_b else (4 * m_max + k)
        exp_w6 = (2 * m_max + D2) if sat_b else (2 * m_max + 1)
        exp_wc = (2 * (m_max + 1) + D2) if sat_c else (2 * (m_max + 1) + 1)
        quintic_res.append({
            "k": k, "m_max": m_max, "p": p,
            "boundary_V5": v_b, "expected_V5": exp_v5,
            "boundary_W6": w_b, "expected_W6": exp_w6,
            "boundary_ok": (v_b == exp_v5 and w_b == exp_w6),
            "control_W6": w_c, "control_gt": (w_c > exp_wc),
        })

    return {"cubic_3_to_4": cubic_res, "quintic_5_to_6": quintic_res}
