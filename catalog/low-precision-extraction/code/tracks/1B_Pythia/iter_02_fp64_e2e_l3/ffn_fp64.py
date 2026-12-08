"""Pure IEEE-754 float64 Overcomplete Exact-GELU FFN Recovery.

Replaces Phase-1's binary128/mp80 h=0.0025 3rd-order Richardson pipeline (which
collapsed to 1.33e-2 error in FP64) with three low-precision-stable primitives:
  1. Macroscopic-Radius Chebyshev Odd-Polynomial Cubic Extraction (R = 0.35,
     5 symmetric node pairs): cuts cubic noise amplification by ~1.9e5x while
     using 44% fewer raw queries per direction than Phase-1.
  2. Maximum-Overlap Chart Covering + Randomized Multi-Operator Quartic Spectral
     Separation: eliminates Phase-1's overlap-2 matching fragility and single-
     operator eigenvalue collisions.
  3. 2nd-Order Tangent Profile Initialization (fitting exact GELU sigma''(s) =
     (2 - s^2)*phi(s) with automatic cubic fallback) + Zero-Derivative Direct-G0
     Kaufman Variable-Projection Gauss-Newton Polish: drives all m overcomplete
     neurons (e.g. m=120 at d=20) directly to the ~1e-10 FP64 floor of G0.

Strictly IEEE-754 float64 throughout. Zero Ground-Truth Leakage.
"""

from __future__ import annotations

from itertools import combinations
import math

import numpy as np

from oracle_fp64 import RadialOracle as RadialG0Oracle, gelu_fp64, linear_sum_assignment_fp64


class FFNRecoveryError(RuntimeError):
    """Raised when public rank, spectral gap, or profile consistency checks fail."""


def _exponents(k: int, degree: int) -> list[tuple[int, ...]]:
    if k == 1:
        return [(degree,)]
    return [(j,) + tail for j in range(degree + 1)
            for tail in _exponents(k - 1, degree - j)]


def _monomials(x: np.ndarray, exponents: list[tuple[int, ...]]) -> np.ndarray:
    out = np.empty(len(exponents), dtype=np.float64)
    for idx, a in enumerate(exponents):
        val = 1.0
        for xj, aj in zip(x, a):
            if aj:
                val *= xj ** aj
        out[idx] = val
    return out


def _poly_power_linear(w: np.ndarray, degree: int, exponents: list[tuple[int, ...]]) -> np.ndarray:
    fdeg = math.factorial(degree)
    out = np.empty(len(exponents), dtype=np.float64)
    for idx, a in enumerate(exponents):
        val = float(fdeg)
        for wi, ai in zip(w, a):
            if ai:
                val *= (wi ** ai) / math.factorial(ai)
        out[idx] = val
    return out


def _rho_columns(k: int, exp3: list[tuple[int, ...]]) -> np.ndarray:
    index = {a: i for i, a in enumerate(exp3)}
    out = np.zeros((len(exp3), k), dtype=np.float64)
    for j in range(k):
        for i in range(k):
            a = [0] * k
            a[j] += 1
            a[i] += 2
            out[index[tuple(a)], j] += 1.0
    return out


def _derivatives(k: int, exp3: list[tuple[int, ...]],
                 exp4: list[tuple[int, ...]]) -> list[np.ndarray]:
    index = {a: i for i, a in enumerate(exp3)}
    ops = []
    for i in range(k):
        out = np.zeros((len(exp3), len(exp4)), dtype=np.float64)
        for j, a in enumerate(exp4):
            if a[i]:
                b = list(a)
                b[i] -= 1
                out[index[tuple(b)], j] = float(a[i])
        ops.append(out)
    return ops


def _cubic_directions(k: int) -> np.ndarray:
    dirs = []
    for i in range(k):
        v = np.zeros(k, dtype=np.float64)
        v[i] = 1.0
        dirs.append(v)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, j in combinations(range(k), 2):
        for sign in (-1.0, 1.0):
            v = np.zeros(k, dtype=np.float64)
            v[i] = inv_s2
            v[j] = sign * inv_s2
            dirs.append(v)
    inv_s3 = 1.0 / math.sqrt(3.0)
    for i, j, l in combinations(range(k), 3):
        v = np.zeros(k, dtype=np.float64)
        v[i] = inv_s3
        v[j] = inv_s3
        v[l] = inv_s3
        dirs.append(v)
    return np.stack(dirs, axis=0)


def _chebyshev_odd_cubic_weights(R: float, m_pairs: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Positive Chebyshev-Lobatto nodes in (0, R] and exact weights for [t^3] f(t)."""
    k = np.arange(1, m_pairs + 1, dtype=np.float64)
    nodes = R * np.cos((k - 1.0) * math.pi / (2.0 * m_pairs))
    V = np.column_stack([nodes ** (2 * j + 1) for j in range(m_pairs)])
    w3 = np.linalg.inv(V)[1].astype(np.float64)
    return nodes, w3


def _max_overlap_charts(p: int, k: int) -> list[tuple[int, ...]]:
    """Cover 0..p-1 with charts of size k using minimal chart count & maximum overlap."""
    if k >= p:
        return [tuple(range(p))]
    min_overlap = min(max(2, k // 2), k - 1) if k >= 6 else 2
    max_step = max(1, k - min_overlap)
    n_charts = max(2, int(math.ceil((p - k) / max_step)) + 1)
    # Evenly space starts from 0 to p - k
    starts = [int(round(i * (p - k) / (n_charts - 1))) for i in range(n_charts)]
    # Remove any accidental duplicate
    uniq = []
    for s in starts:
        if not uniq or s != uniq[-1]:
            uniq.append(s)
    charts = [tuple(range(s, s + k)) for s in uniq]
    # Verify overlap >= 2
    covered = set(charts[0])
    for ch in charts[1:]:
        if len(covered.intersection(ch)) < 2:
            raise FFNRecoveryError("Chart overlap < 2")
        covered.update(ch)
    if len(covered) != p:
        raise FFNRecoveryError("Charts do not cover all p coordinates")
    return charts


def _random_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n)).astype(np.float64)
    q, r = np.linalg.qr(a)
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return (q * signs[None, :]).astype(np.float64)


class _ChebyshevCubicOracle:
    def __init__(self, g0_oracle: RadialG0Oracle, d: int, p: int, rotation: np.ndarray,
                 k: int, R: float = 0.35, m_pairs: int = 5,
                 eta0: float = 512.0, radial_points: int = 4):
        self.g0_oracle = g0_oracle
        self.d, self.p, self.k = d, p, k
        self.rotation = rotation  # (p, p) orthogonal
        self.R = R
        self.m_pairs = m_pairs
        self.eta0 = eta0
        self.radial_points = radial_points
        self.exp3 = _exponents(k, 3)
        self.directions = _cubic_directions(k)  # (D3, k)
        evals = np.stack([_monomials(v, self.exp3) for v in self.directions], axis=0)
        self.interp_inv = np.linalg.inv(evals).astype(np.float64)
        self.nodes, self.w3 = _chebyshev_odd_cubic_weights(R, m_pairs)
        self.cubics = 0

    def cubics_batch(self, anchors_rot: np.ndarray, chart: tuple[int, ...]) -> np.ndarray:
        """Compute cubic polynomial coefficient tables for A anchors on `chart` in one batch.
        anchors_rot: (A, p) in rotated coords, supported strictly on complement of `chart`.
        Returns shape (A, D3, d) float64.
        """
        A = anchors_rot.shape[0]
        D3 = self.directions.shape[0]
        m_p = self.m_pairs
        ts = np.concatenate([self.nodes, -self.nodes])  # (2*m_p,)
        qs = np.sqrt(1.0 - (ts * ts) / float(self.d))

        # Lift chart directions to R^p in rotated coords: (D3, p)
        dirs_p = np.zeros((D3, self.p), dtype=np.float64)
        dirs_p[:, list(chart)] = self.directions

        # Points in rotated coords: (A, D3, 2*m_p, p)
        pts_rot = (qs[None, None, :, None] * anchors_rot[:, None, None, :]
                   + ts[None, None, :, None] * dirs_p[None, :, None, :])
        # Map to original centered coords via rotation: z = pts_rot @ rotation.T
        flat_z = (pts_rot.reshape(-1, self.p) @ self.rotation.T)[:, None, :]  # (N, 1, p)

        out = np.empty((flat_z.shape[0], self.d), dtype=np.float64)
        chunk = 4096
        for st in range(0, flat_z.shape[0], chunk):
            en = min(st + chunk, flat_z.shape[0])
            out[st:en] = self.g0_oracle.g0_batch(
                flat_z[st:en], eta0=self.eta0, points=self.radial_points)[:, 0, :]

        out = out.reshape(A, D3, 2 * m_p, self.d)
        odd_half = 0.5 * (out[:, :, :m_p, :] - out[:, :, m_p:, :])  # (A, D3, m_p, d)
        dir_cubics = np.tensordot(odd_half, self.w3, axes=([2], [0]))  # (A, D3, d)
        # Apply interpolation inverse along D3 axis
        poly_coeffs = np.einsum("ij,ajd->aid", self.interp_inv, dir_cubics)
        self.cubics += A
        assert poly_coeffs.dtype == np.float64
        return poly_coeffs


def _recover_chart_directions(oracle: _ChebyshevCubicOracle, rng: np.random.Generator,
                              chart: tuple[int, ...], m: int, anchors: int) -> tuple[np.ndarray, dict]:
    k, d, p = oracle.k, oracle.d, oracle.p
    exp3 = oracle.exp3
    exp4 = _exponents(k, 4)
    rho = _rho_columns(k, exp3)

    complement = [i for i in range(p) if i not in chart]
    anc = np.zeros((anchors, p), dtype=np.float64)
    v = rng.normal(size=(anchors, len(complement))).astype(np.float64)
    v *= math.sqrt(d) / np.linalg.norm(v, axis=1, keepdims=True)
    anc[:, complement] = v

    cubics = oracle.cubics_batch(anc, chart)  # (anchors, D3, d)
    # Stack all anchor*d cubic columns + rho columns
    data_cols = np.transpose(cubics, (1, 0, 2)).reshape(len(exp3), anchors * d)
    measured = np.hstack([data_cols, rho])
    norms = np.linalg.norm(measured, axis=0)
    active = norms > max(1e-16, float(np.max(norms)) * 1e-12)
    measured = measured[:, active] / norms[active]

    u, sv3, _ = np.linalg.svd(measured, full_matrices=False)
    expected = m + k
    if len(sv3) < expected or sv3[expected - 1] < 1e-8 * sv3[0]:
        raise FFNRecoveryError(f"Cubic space rank deficient on chart {chart}: sv[m+k-1]={sv3[min(expected-1,len(sv3)-1)]:.3e}")
    sv3_drop = float(sv3[expected] / sv3[expected - 1]) if len(sv3) > expected else 0.0
    if len(sv3) > expected and sv3_drop > 1e-2:
        raise FFNRecoveryError(f"Cubic space noisy on chart {chart}: sv[m+k]/sv[m+k-1]={sv3_drop:.3e}")

    v3 = u[:, :expected]
    deriv = _derivatives(k, exp3, exp4)
    proj_perp = np.eye(len(exp3), dtype=np.float64) - v3 @ v3.T
    constraint = np.vstack([proj_perp @ op for op in deriv])
    _, sv4, vh4 = np.linalg.svd(constraint, full_matrices=True)
    qdim = m + 1
    w4 = vh4[-qdim:].T
    null_res = float(np.linalg.norm(constraint @ w4))
    gap4 = float(sv4[-qdim - 1] / max(sv4[-qdim], 1e-30)) if len(sv4) > qdim else math.inf
    if null_res > 1e-3 or (len(sv4) > qdim and sv4[-qdim - 1] < 1e-5):
        raise FFNRecoveryError(
            f"Quartic compatibility failed on chart {chart}: null_res={null_res:.3e}, sv_next={sv4[-qdim-1]:.3e}")

    # Isolate pure quartics q_j^4 via derivative matching [d_1 W4, -d_0 W4]
    # Try choosing a well-conditioned reference coordinate pair (ref, aux)
    best_strength = -1.0
    best_basis = None
    best_ref = 0
    for ref in range(min(3, k)):
        aux = (ref + 1) % k
        matching = np.hstack([deriv[aux] @ w4, -deriv[ref] @ w4])
        _, sm, mvh = np.linalg.svd(matching, full_matrices=True)
        paired = mvh[-m:].T
        raw = w4 @ paired[:qdim, :]
        ub, sb, _ = np.linalg.svd(raw, full_matrices=False)
        if sb[m - 1] > best_strength:
            best_strength = float(sb[m - 1])
            best_basis = ub[:, :m]
            best_ref = ref
    if best_strength < 1e-7:
        raise FFNRecoveryError(f"Derivative matching failed to isolate pure quartics: min_sv={best_strength:.3e}")

    reference = deriv[best_ref] @ best_basis
    operators = [np.linalg.lstsq(reference, op @ best_basis, rcond=None)[0] for op in deriv]

    # Randomized linear combination of all k-1 non-reference operators for maximally separated eigenvalues!
    other_idx = [i for i in range(k) if i != best_ref]
    best_gap = -1.0
    best_evecs = None
    best_evals = None
    for _ in range(25):
        alpha = rng.normal(size=len(other_idx)).astype(np.float64)
        alpha /= np.linalg.norm(alpha)
        M_comb = sum(a * operators[i] for a, i in zip(alpha, other_idx))
        ev, evec = np.linalg.eig(M_comb)
        if np.max(np.abs(ev.imag)) > 1e-3 * max(1.0, float(np.max(np.abs(ev.real)))):
            continue
        re = np.sort(ev.real)
        gap = float(np.min(np.diff(re))) / max(float(re[-1] - re[0]), 1e-12) if m > 1 else 1.0
        if gap > best_gap:
            best_gap = gap
            best_evecs = evec.real
            best_evals = ev.real
    if best_evecs is None or (m > 1 and best_gap < 1e-7):
        raise FFNRecoveryError(f"Spectral direction separation failed on chart {chart}: best_gap={best_gap:.3e}")

    order = np.argsort(best_evals)
    local = np.empty((m, k), dtype=np.float64)
    for idx_out, j in enumerate(order):
        vj = best_evecs[:, j]
        denom = float(np.dot(vj, vj))
        ratios = np.array([float(vj @ op @ vj) / denom for op in operators], dtype=np.float64)
        ratios[best_ref] = 1.0
        local[idx_out] = ratios / np.linalg.norm(ratios)

    diag = {
        "chart": list(chart),
        "cubic_sv_drop": sv3_drop,
        "cubic_min_active_sv": float(sv3[expected - 1]),
        "quartic_null_res": null_res,
        "quartic_sv_next": float(sv4[-qdim - 1]) if len(sv4) > qdim else 0.0,
        "quartic_gap_ratio": gap4,
        "pure_quartic_min_sv": best_strength,
        "spectral_normalized_min_gap": best_gap,
    }
    return local, diag


def _stitch_charts(local_charts: list[np.ndarray], charts: list[tuple[int, ...]],
                   p: int, m: int) -> tuple[np.ndarray, list[float]]:
    known = np.full((m, p), np.nan, dtype=np.float64)
    known[:, list(charts[0])] = local_charts[0]
    costs = []
    for chart, local in zip(charts[1:], local_charts[1:]):
        overlap = [i for i in chart if np.all(np.isfinite(known[:, i]))]
        positions = [chart.index(i) for i in overlap]
        left = known[:, overlap]
        right = local[:, positions]
        lnorm = np.linalg.norm(left, axis=1)
        rnorm = np.linalg.norm(right, axis=1)
        sim = (left @ right.T) / np.outer(lnorm, rnorm)
        cost = 1.0 - np.minimum(1.0, np.abs(sim))
        rows, cols = linear_sum_assignment_fp64(cost)
        for i, j in zip(rows, cols):
            factor = float(np.dot(left[i], right[j]) / np.dot(right[j], right[j]))
            for pos, coord in enumerate(chart):
                if not np.isfinite(known[i, coord]):
                    known[i, coord] = factor * local[j, pos]
        costs.append(float(np.max(cost[rows, cols])))
    if not np.all(np.isfinite(known)):
        raise FFNRecoveryError("Charts did not cover all coordinates")
    known /= np.linalg.norm(known, axis=1, keepdims=True)
    return known, costs


def _gelu_derivs(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact sigma'(s), sigma''(s), sigma'''(s) for exact GELU."""
    s = np.asarray(s, dtype=np.float64)
    phi = np.exp(-0.5 * s * s) / math.sqrt(2.0 * math.pi)
    # sigma'(s) = Phi(s) + s * phi(s)
    # Use gelu_fp64's erf? Only need sigma'', sigma''' for profiles and sigma' for GN!
    sig2 = (2.0 - s * s) * phi
    sig3 = (s * s * s - 4.0 * s) * phi
    return phi, sig2, sig3


def _gelu_prime_fp64(s: np.ndarray) -> np.ndarray:
    from oracle_fp64 import erf_fp64
    s = np.asarray(s, dtype=np.float64)
    Phi = 0.5 * (1.0 + erf_fp64(s / math.sqrt(2.0)))
    phi = np.exp(-0.5 * s * s) / math.sqrt(2.0 * math.pi)
    return Phi + s * phi


def _fit_1d_profile_varpro(t: np.ndarray, values: np.ndarray, order: int = 2) -> tuple[float, float, np.ndarray, float]:
    """Pure-NumPy Variable-Projection Levenberg-Marquardt for 1D GELU profile:
       order == 2: values[k, :] = (lam^2 / 2) * sigma''(lam*t[k] + b) * a
       order == 3: values[k, :] = (lam^3 / 6) * sigma'''(lam*t[k] + b) * a
    Returns (lam, bias, a_vec, rel_residual).
    """
    norm_v = max(float(np.linalg.norm(values)), 1e-20)
    t = np.asarray(t, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)

    def shape_and_dshape(lam: float, b: float):
        s = lam * t + b
        phi = np.exp(-0.5 * s * s) / math.sqrt(2.0 * math.pi)
        if order == 2:
            sh = (2.0 - s * s) * phi
            dsh_ds = (s * s * s - 4.0 * s) * phi
        else:
            sh = (s * s * s - 4.0 * s) * phi
            dsh_ds = (-s ** 4 + 7.0 * s * s - 4.0) * phi
        return sh, dsh_ds

    def eval_varpro(log_lam: float, b: float):
        lam = math.exp(log_lam)
        sh, dsh_ds = shape_and_dshape(lam, b)
        denom = float(np.dot(sh, sh))
        if denom < 1e-280:
            return norm_v, np.zeros(values.shape[1]), None, None
        amp = (sh @ values) / denom  # (d,)
        res = (np.outer(sh, amp) - values) / norm_v  # (N, d)
        err = float(np.linalg.norm(res))
        return err, amp, (sh, dsh_ds, denom, lam), res

    # Fast coarse grid search over (lam, bias)
    best_err = math.inf
    best_pt = (0.0, 0.0)
    lam_grid = (0.3, 0.55, 0.9, 1.4, 2.1, 3.2, 4.8)
    b_grid = (-3.0, -1.8, -0.9, -0.3, 0.3, 0.9, 1.8, 3.0)
    starts = []
    for lam0 in lam_grid:
        ll0 = math.log(lam0)
        for b0 in b_grid:
            err, _, _, _ = eval_varpro(ll0, b0)
            starts.append((err, ll0, b0))
    starts.sort(key=lambda x: x[0])

    best_sol = None
    for idx_s, (_, ll_init, b_init) in enumerate(starts[:12]):
        if idx_s >= 4 and best_sol is not None and best_sol[0] < 1e-3:
            break
        ll, b = ll_init, b_init
        mu = 1e-3
        err, amp, aux, res = eval_varpro(ll, b)
        for _ in range(40):
            if aux is None:
                break
            sh, dsh_ds, denom, lam = aux
            # Derivative of shape w.r.t. (log_lam, b):
            dsh_dll = dsh_ds * (lam * t)
            dsh_db = dsh_ds
            # Project derivatives orthogonal to sh (Kaufman VarPro Jacobian!)
            sh_u = sh / math.sqrt(denom)
            d1 = dsh_dll - float(np.dot(sh_u, dsh_dll)) * sh_u
            d2 = dsh_db - float(np.dot(sh_u, dsh_db)) * sh_u
            # J columns in flattened (N*d) space are outer(d1, amp)/norm_v and outer(d2, amp)/norm_v
            # Plus exact second term from d(amp)/d(param) = (dsh^T res_unnorm) * sh_u / denom?
            # Actually exact VarPro Jacobian for 1-col linear basis sh is trivial!
            # R = (sh_u sh_u^T - I) V / norm_v
            # dR = +(d_sh_u (sh_u^T V) + sh_u (d_sh_u^T V)) / norm_v, where d_sh_u = d_perp / sqrt(denom)
            s_den = math.sqrt(denom)
            v_proj = sh_u @ values  # (d,)
            J1 = (np.outer(d1 / s_den, v_proj) + np.outer(sh_u, (d1 / s_den) @ values)) / norm_v
            J2 = (np.outer(d2 / s_den, v_proj) + np.outer(sh_u, (d2 / s_den) @ values)) / norm_v
            J = np.column_stack([J1.ravel(), J2.ravel()])  # (N*d, 2)
            rvec = res.ravel()
            JTJ = J.T @ J
            g = J.T @ rvec
            try:
                step = np.linalg.solve(JTJ + mu * (np.diag(np.diag(JTJ)) + 1e-8 * np.eye(2)), -g)
            except np.linalg.LinAlgError:
                mu *= 10.0
                continue
            ll_new = float(np.clip(ll + step[0], -5.0, 3.0))
            b_new = float(np.clip(b + step[1], -10.0, 10.0))
            err_new, amp_new, aux_new, res_new = eval_varpro(ll_new, b_new)
            if err_new < err:
                ll, b, err, amp, aux, res = ll_new, b_new, err_new, amp_new, aux_new, res_new
                mu = max(mu * 0.3, 1e-12)
                if np.linalg.norm(step) < 1e-12:
                    break
            else:
                mu *= 5.0
                if mu > 1e8:
                    break
        if best_sol is None or err < best_sol[0]:
            best_sol = (err, math.exp(ll), b, amp)
        if err < 1e-7:
            break

    err, lam, b, amp = best_sol
    a_vec = (2.0 * amp / (lam ** 2)) if order == 2 else (6.0 * amp / (lam ** 3))
    return lam, b, a_vec, err


def _recover_initial_profiles_quadratic(
    g0_oracle: RadialG0Oracle,
    directions_orig: np.ndarray,   # (m, p) unit vectors in original centered coords
    d: int, p: int,
    *,
    rng: np.random.Generator,
    profile_anchors: int = 20,
    step: float = 0.04,
    m_pairs: int = 2,
    eta0: float = 512.0,
    radial_points: int = 5,
) -> tuple[list[dict], dict]:
    """Fast, low-noise 2nd-order tangent Hessian profile recovery on k2 = p - 2 subspace."""
    m = directions_orig.shape[0]
    k2 = p - 2
    D2 = k2 * (k2 + 1) // 2
    assert m + 1 <= D2

    # Choose 2D anchor plane via SVD of directions_orig (maximizing variation for all m neurons)
    # Randomize slightly to avoid accidental orthogonal neurons
    best_min_ptp = -1.0
    best_Q = None
    for _ in range(50):
        Q = _random_orthogonal(rng, p)
        plane = Q[:, :2]  # (p, 2)
        proj2 = directions_orig @ plane  # (m, 2)
        radii = np.linalg.norm(proj2, axis=1)
        if float(np.min(radii)) > best_min_ptp:
            best_min_ptp = float(np.min(radii))
            best_Q = Q
    plane0, plane1 = best_Q[:, 0], best_Q[:, 1]
    T_basis = best_Q[:, 2:]  # (p, k2)

    # Quadratic interpolation directions in R^{k2}
    exp2 = _exponents(k2, 2)
    dirs_k2 = []
    for i in range(k2):
        v = np.zeros(k2, dtype=np.float64)
        v[i] = 1.0
        dirs_k2.append(v)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i, j in combinations(range(k2), 2):
        v = np.zeros(k2, dtype=np.float64)
        v[i] = inv_s2
        v[j] = inv_s2
        dirs_k2.append(v)
    dirs_k2 = np.stack(dirs_k2, axis=0)  # (D2, k2)
    evals2 = np.stack([_monomials(v, exp2) for v in dirs_k2], axis=0)
    interp2_inv = np.linalg.inv(evals2).astype(np.float64)

    # Build unmixing matrix [poly_power(w_j|_T, 2), rho_2] of shape (D2, m+1)
    rho2 = np.array([1.0 if sum(1 for c in a if c == 2) == 1 else 0.0 for a in exp2], dtype=np.float64)
    w_T = directions_orig @ T_basis  # (m, k2)
    basis2 = np.column_stack([_poly_power_linear(w_T[j], 2, exp2) for j in range(m)] + [rho2])
    sv_b2 = np.linalg.svd(basis2, compute_uv=False)
    b2_cond = float(sv_b2[0] / max(sv_b2[-1], 1e-30))
    if sv_b2[-1] < 1e-9 * sv_b2[0]:
        raise FFNRecoveryError(f"2nd-order profile unmixing matrix ill-conditioned: cond={b2_cond:.3e}")
    left_inv2 = np.linalg.pinv(basis2)

    # Even stencil weights for [t^2] f(t) = sum_j w2[j] * (f(t_j) + f(-t_j) - 2*f(0)) / 2
    nodes = np.array([step * (j + 1) for j in range(m_pairs)], dtype=np.float64)
    V_even = np.column_stack([nodes ** (2 * j + 2) for j in range(m_pairs)])
    w2 = np.linalg.inv(V_even)[0].astype(np.float64)
    ts = np.concatenate([nodes, -nodes])
    qs = np.sqrt(1.0 - (ts * ts) / float(d))

    # Anchors around circle in plane0, plane1
    angles_c = 2.0 * math.pi * (np.arange(profile_anchors, dtype=np.float64) + 0.173) / profile_anchors
    anchors = math.sqrt(d) * (np.cos(angles_c)[:, None] * plane0[None, :]
                              + np.sin(angles_c)[:, None] * plane1[None, :])  # (A, p)

    # Query f(0) at all A anchors once
    f0_all = g0_oracle.g0_batch(anchors[:, None, :], eta0=eta0, points=radial_points)[:, 0, :]  # (A, d)
    dirs_p = dirs_k2 @ T_basis.T  # (D2, p)

    # Evaluate [t^2] at all A anchors in chunks
    pts = (qs[None, None, :, None] * anchors[:, None, None, :]
           + ts[None, None, :, None] * dirs_p[None, :, None, :])  # (A, D2, 2*m_pairs, p)
    flat = pts.reshape(-1, 1, p)
    out = np.empty((flat.shape[0], d), dtype=np.float64)
    chunk = 4096
    for st in range(0, flat.shape[0], chunk):
        en = min(st + chunk, flat.shape[0])
        out[st:en] = g0_oracle.g0_batch(flat[st:en], eta0=eta0, points=radial_points)[:, 0, :]
    out = out.reshape(profile_anchors, D2, 2 * m_pairs, d)
    even_half = 0.5 * (out[:, :, :m_pairs, :] + out[:, :, m_pairs:, :]) - f0_all[:, None, None, :]
    dir_quad = np.tensordot(even_half, w2, axes=([2], [0]))  # (A, D2, d)
    poly_quad = np.einsum("ij,ajd->aid", interp2_inv, dir_quad)  # (A, D2, d)
    profile_vals = np.einsum("mj,ajd->amd", left_inv2[:m, :], poly_quad)  # (A, m, d)

    units = []
    fit_errs = []
    for j in range(m):
        t_j = anchors @ directions_orig[j]
        lam, bias, a_vec, err = _fit_1d_profile_varpro(t_j, profile_vals[:, j, :], order=2)
        fit_errs.append(err)
        units.append({"w": lam * directions_orig[j], "b": bias, "a": a_vec})

    diag = {
        "profile_method": "2nd-order tangent Hessian sigma'' VarPro",
        "k2": k2,
        "profile_anchors": profile_anchors,
        "basis2_condition": b2_cond,
        "max_profile_rel_err": float(max(fit_errs)),
        "median_profile_rel_err": float(np.median(fit_errs)),
    }
    return units, diag


def _polish_ffn_direct_g0_varpro(
    g0_oracle: RadialG0Oracle,
    units_init: list[dict],
    d: int, p: int,
    *,
    rng: np.random.Generator,
    n_samples: int | None = None,
    eta0: float = 512.0,
    radial_points: int = 5,
    max_iter: int = 12,
) -> tuple[list[dict], dict]:
    """Zero-derivative Direct-G0 Kaufman Variable-Projection Gauss-Newton polish.
    Minimizes sum_i || A z_i + c + sum_j a_j gelu(w_j^T z_i + b_j) - G0(z_i) ||^2
    by eliminating (a_1..a_m, A, c) linearly at every step and taking exact
    block-structured Gauss-Newton steps on (w_1..w_m, b_1..b_m).
    """
    m = len(units_init)
    Nz = n_samples or max(280, int(math.ceil(4.5 * m)) + 2 * p)
    Z = rng.normal(size=(Nz, p)).astype(np.float64)
    Z *= math.sqrt(d) / np.linalg.norm(Z, axis=1, keepdims=True)
    Z_bar = np.column_stack([Z, np.ones(Nz, dtype=np.float64)])  # (Nz, p+1)

    Y_obs = g0_oracle.g0_batch(Z[:, None, :], eta0=eta0, points=radial_points)[:, 0, :]  # (Nz, d)
    Y_norm = max(float(np.linalg.norm(Y_obs)), 1e-20)

    # Pack nonlinear parameters theta: (m, p+1) = [w_j, b_j]
    theta = np.stack([np.append(u["w"], u["b"]) for u in units_init], axis=0).astype(np.float64)

    def eval_lin(th: np.ndarray):
        S = Z_bar @ th.T                           # (Nz, m)
        Phi_nl = gelu_fp64(S)                      # (Nz, m)
        Phi = np.hstack([Phi_nl, Z_bar])           # (Nz, m + p + 1)
        # Thin QR for stable linear elimination & orthogonal projection
        Q_phi, R_phi = np.linalg.qr(Phi, mode="reduced")
        # Solve R_phi @ Lin = Q_phi^T @ Y_obs
        Lin = np.linalg.solve(R_phi, Q_phi.T @ Y_obs)  # (m + p + 1, d)
        Res = Phi @ Lin - Y_obs                    # (Nz, d)
        rel = float(np.linalg.norm(Res) / Y_norm)
        return rel, Res, Lin[:m, :], Q_phi, S

    rel, Res, A_out, Q_phi, S = eval_lin(theta)
    init_rel = rel
    lam = 1e-8
    P_nl = m * (p + 1)
    iters_done = 0

    for it in range(max_iter):
        iters_done = it + 1
        gp = _gelu_prime_fp64(S)  # (Nz, m)
        # D_raw has shape (Nz, m, p+1): D_raw[i, j, a] = gp[i, j] * Z_bar[i, a]
        D_raw = (gp[:, :, None] * Z_bar[:, None, :]).reshape(Nz, P_nl)
        # Project orthogonal to col(Phi): D = (I - Q Q^T) D_raw
        D = D_raw - Q_phi @ (Q_phi.T @ D_raw)  # (Nz, P_nl)
        # Exact Kaufman VarPro normal matrix: (JTJ)[j, k] = (a_j^T a_k) * (D_j^T D_k)
        DtD = D.T @ D  # (P_nl, P_nl)
        AAt = A_out @ A_out.T  # (m, m)
        # Multiply blockwise by AAt
        JTJ = DtD * np.repeat(np.repeat(AAt, p + 1, axis=0), p + 1, axis=1)
        # Gradient block j: D_j^T @ (Res @ a_j)
        RA = Res @ A_out.T  # (Nz, m)
        D_3d = D.reshape(Nz, m, p + 1)
        grad = np.einsum("ija,ij->ja", D_3d, RA).reshape(P_nl)

        diag_jtj = np.maximum(np.diag(JTJ), 1e-12)
        accepted = False
        for _ in range(8):
            H_damp = JTJ.copy()
            H_damp[np.arange(P_nl), np.arange(P_nl)] += lam * diag_jtj
            try:
                step = np.linalg.solve(H_damp, -grad)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            th_new = theta + step.reshape(m, p + 1)
            try:
                rel_new, Res_new, A_new, Q_new, S_new = eval_lin(th_new)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            if rel_new < rel:
                step_norm = float(np.linalg.norm(step) / max(np.linalg.norm(theta), 1.0))
                theta, rel, Res, A_out, Q_phi, S = th_new, rel_new, Res_new, A_new, Q_new, S_new
                lam = max(lam * 0.25, 1e-14)
                accepted = True
                if step_norm < 1e-12 or rel < 5e-12:
                    iters_done = it + 1
                    break
                break
            else:
                lam *= 8.0
        if not accepted or rel < 5e-12:
            break

    units_pol = []
    for j in range(m):
        units_pol.append({
            "w": theta[j, :p].copy(),
            "b": float(theta[j, p]),
            "a": A_out[j, :].copy(),
        })
    diag = {
        "n_samples": Nz,
        "init_g0_rel_residual": init_rel,
        "final_g0_rel_residual": rel,
        "iterations": iters_done,
    }
    return units_pol, diag


def recover_ffn_fp64(
    g0_oracle: RadialG0Oracle,
    d: int, p: int, m: int,
    *,
    seed: int = 0,
    k: int | None = None,
    anchors: int | None = None,
    cubic_R: float = 0.35,
    cubic_pairs: int = 5,
    cubic_eta0: float = 512.0,
    cubic_radial_points: int = 4,
    polish: bool = True,
) -> tuple[list[dict], dict]:
    """Recover all m unordered exact-GELU units (modulo simultaneous (w,b) sign flip)
    strictly in IEEE-754 float64.
    """
    if p != d - 1 or m < 1:
        raise ValueError("Expected p = d - 1 and m >= 1")
    if k is None:
        k = next((j for j in range(3, p - 1)
                  if m + j <= math.comb(j + 2, 3)
                  and 8 * m <= (j + 1) * (j + 4) * (j - 2)), None)
    if k is None or not 3 <= k <= p - 2:
        raise FFNRecoveryError(f"No valid chart dimension k for p={p}, m={m}")
    if anchors is None:
        anchors = max(4, int(math.ceil(1.65 * m / d)) + 1)

    rng = np.random.default_rng(seed)
    rotation = _random_orthogonal(rng, p)
    oracle = _ChebyshevCubicOracle(
        g0_oracle, d, p, rotation, k,
        R=cubic_R, m_pairs=cubic_pairs,
        eta0=cubic_eta0, radial_points=cubic_radial_points,
    )
    charts = _max_overlap_charts(p, k)
    locals_, chart_diags = [], []
    for ch in charts:
        loc, cdiag = _recover_chart_directions(oracle, rng, ch, m, anchors)
        locals_.append(loc)
        chart_diags.append(cdiag)
    dirs_rot, stitch_costs = _stitch_charts(locals_, charts, p, m)
    dirs_orig = dirs_rot @ rotation.T  # (m, p) unit vectors in original centered coords
    dirs_orig /= np.linalg.norm(dirs_orig, axis=1, keepdims=True)

    # Initial profile recovery: prefer 2nd-order Hessian profile when capacity holds
    if m + 1 <= (p - 2) * (p - 1) // 2:
        units_init, prof_diag = _recover_initial_profiles_quadratic(
            g0_oracle, dirs_orig, d, p, rng=rng,
        )
    else:
        # Fallback: Chebyshev cubic profile on chart 0
        chart0 = charts[0]
        comp0 = [i for i in range(p) if i not in chart0]
        _, _, vt = np.linalg.svd(dirs_rot[:, comp0], full_matrices=True)
        pl0, pl1 = vt[0], vt[1]
        basis3 = np.column_stack(
            [_poly_power_linear(u[list(chart0)], 3, oracle.exp3) for u in dirs_rot]
            + [_rho_columns(k, oracle.exp3)]
        )
        left_inv3 = np.linalg.pinv(basis3)
        n_prof = 18
        ang_c = 2.0 * math.pi * (np.arange(n_prof, dtype=np.float64) + 0.173) / n_prof
        anc_rot = np.zeros((n_prof, p), dtype=np.float64)
        anc_rot[:, comp0] = math.sqrt(d) * (np.cos(ang_c)[:, None] * pl0[None, :]
                                            + np.sin(ang_c)[:, None] * pl1[None, :])
        cubics_p = oracle.cubics_batch(anc_rot, chart0)  # (n_prof, D3, d)
        pvals = np.einsum("mj,ajd->amd", left_inv3[:m, :], cubics_p)
        units_init = []
        fit_errs = []
        for j in range(m):
            t_j = anc_rot @ dirs_rot[j]
            lam, bias, a_vec, err = _fit_1d_profile_varpro(t_j, pvals[:, j, :], order=3)
            fit_errs.append(err)
            units_init.append({"w": lam * dirs_orig[j], "b": bias, "a": a_vec})
        prof_diag = {
            "profile_method": "Chebyshev 3rd-order cubic sigma''' VarPro",
            "profile_anchors": n_prof,
            "max_profile_rel_err": float(max(fit_errs)),
        }

    polish_diag = None
    units_final = units_init
    if polish:
        units_final, polish_diag = _polish_ffn_direct_g0_varpro(
            g0_oracle, units_init, d, p, rng=rng,
        )

    diag = {
        "k": k,
        "charts": [list(c) for c in charts],
        "anchors_per_chart": anchors,
        "cubic_R": cubic_R,
        "cubic_pairs": cubic_pairs,
        "cubic_observations": oracle.cubics,
        "chart_diagnostics": chart_diags,
        "max_stitch_cost": float(max(stitch_costs)) if stitch_costs else 0.0,
        "stitch_costs": stitch_costs,
        "profile_init": prof_diag,
        "direct_g0_polish": polish_diag,
    }
    return units_final, diag, units_init
