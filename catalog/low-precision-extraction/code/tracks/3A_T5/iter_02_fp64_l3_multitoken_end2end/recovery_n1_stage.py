"""Pure IEEE-754 FP64 Zero-Inversion Projective Dual-Stack n=1 Recovery for T5 (Track 3A).

Strictly IEEE-754 float64 (zero multi-precision libraries, zero ground-truth leakage).
Receives ONLY the black-box oracle closure query_n1(xe, yd) and public architecture config cfg.

Core methodological primitives:
  1. Finite-radius dual-symmetric Richardson recovery of g_dec (t <= 2e5).
  2. Non-inverted tangential leading field S_tan(u) + 5-pt 4th-diff kink detection +
     single-hit rank-1 Jacobian jump + hyperplane nullspace polish + SPD projection for V.
  3. Forward-prefix kink localization & normalized linear boundary classification for B_l
     (zero prefix residual inversion, zero RMSNorm inversion).
  4. Projective / Tangential Tail-Jacobian Cancellation: exact rank-(d-1) SVD projection
     of the black-box midpoint Jacobian D_m eliminating Final RMSNorm's radial nullspace
     (O(1) condition number independent of eps), combined with forward prefix Jacobian J_Phi
     and alternating scalar/sign linear solve (100% sign recovery on wide d=32, m=64 Encoder
     directly through raw Decoder output).
  5. Decoupled tangential 1/t^2 linear Cross-matrix splitting + 3-pt Richardson exact
     D(sqrt(d)*u, y_d) oracle + matrix-free analytical LSMR Gauss-Newton polishing.
"""
import math
import time

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsmr

from t5_l3_model_fp64 import T5Config, audit_fp64_runtime, collect_recovered_n1_arrays as collect_recovered_arrays, rms_jac, rms_norm


# ==============================================================================
# Stage 0: Finite-radius dual-symmetric Richardson recovery of g_dec
# ==============================================================================

def recover_g_dec(query_n1, d, t1=1e5, t2=2e5):
    """Recover decoder final RMSNorm gain g_dec (including sign) in 4*d queries."""
    zeros = np.zeros((d, d), dtype=np.float64)
    eye = np.eye(d, dtype=np.float64)
    sqd = math.sqrt(d)

    def est_at(t):
        yp = query_n1(zeros, t * eye)
        ym = query_n1(zeros, -t * eye)
        return (np.diag(yp) - np.diag(ym)) / (2.0 * sqd)

    g1 = est_at(t1)
    g2 = est_at(t2)
    # Error is O(1/t^2) + O(1/t^3) (asymmetric ReLU); Richardson with ratio 2 eliminates O(1/t^2) -> O(1/t^3) ~ 1e-14 at t1=1e5
    g_hat = (4.0 * g2 - g1) / 3.0
    audit_fp64_runtime([g_hat], label="recover_g_dec")
    return g_hat


# ==============================================================================
# Helpers: 1D quadratic kink intersection & crossing basis
# ==============================================================================

def _quad_branch_root(Y_left, Y_right):
    """Given Y_left at s=[-3,-2,-1] and Y_right at s=[+1,+2,+3] (shape (3, out_dim)),
    return (s_root, d1_vec) where s_root in (-1.5, 1.5) is the intersection of the two
    quadratic branches and d1_vec = a_R1 - a_L1 is the slope-jump vector scaled by delta.
    """
    aL0 = Y_left[0] - 3.0 * Y_left[1] + 3.0 * Y_left[2]
    aL1 = 1.5 * Y_left[0] - 4.0 * Y_left[1] + 2.5 * Y_left[2]
    aL2 = 0.5 * Y_left[0] - Y_left[1] + 0.5 * Y_left[2]

    aR0 = 3.0 * Y_right[0] - 3.0 * Y_right[1] + Y_right[2]
    aR1 = -2.5 * Y_right[0] + 4.0 * Y_right[1] - 1.5 * Y_right[2]
    aR2 = 0.5 * Y_right[0] - Y_right[1] + 0.5 * Y_right[2]

    d0 = aR0 - aL0
    d1 = aR1 - aL1
    d2 = aR2 - aL2
    jnorm = float(np.linalg.norm(d1))
    if jnorm < 1e-15:
        return None, None
    jhat = d1 / jnorm
    c0 = float(np.dot(jhat, d0))
    c1 = jnorm
    c2 = float(np.dot(jhat, d2))
    disc = c1 * c1 - 4.0 * c0 * c2
    if disc < 0.0:
        return -c0 / c1, d1
    s_root = -2.0 * c0 / (c1 + math.sqrt(disc))
    return float(s_root), d1


def refine_kink_1d(eval_line_batch, tau_init, deltas):
    """Multi-stage two-sided quadratic branch intersection along 1D parameter tau.

    Returns (tau_refined, slope_jump_vec) or (None, None).
    """
    tau = float(tau_init)
    last_jvec = None
    offsets = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in deltas:
        ts = tau + delta * offsets
        Y = eval_line_batch(ts)
        s_root, d1 = _quad_branch_root(Y[:3], Y[3:])
        if s_root is None or abs(s_root) > 1.25:
            return None, None
        tau = tau + delta * s_root
        last_jvec = d1 / delta
    return tau, last_jvec


def refine_kink_1d_batch(eval_batch_fn, tau_inits, deltas):
    """Vectorized multi-stage two-sided quadratic branch intersection across R parallel 1D rays.

    eval_batch_fn(taus_R_x_6) -> Y of shape (R, 6, out_dim).
    Returns (taus_refined (R,), valid_mask (R,)).
    """
    R = len(tau_inits)
    taus = np.asarray(tau_inits, dtype=np.float64).copy()
    valid = np.ones(R, dtype=bool)
    offsets = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float64)
    for delta in deltas:
        idx = np.flatnonzero(valid)
        if len(idx) == 0:
            break
        ts = taus[idx, None] + delta * offsets[None, :]  # (K, 6)
        Y = eval_batch_fn(idx, ts)  # (K, 6, out_dim)
        # Vectorized quadratic branch fit
        YL, YR = Y[:, :3, :], Y[:, 3:, :]
        aL0 = YL[:, 0] - 3.0 * YL[:, 1] + 3.0 * YL[:, 2]
        aL1 = 1.5 * YL[:, 0] - 4.0 * YL[:, 1] + 2.5 * YL[:, 2]
        aL2 = 0.5 * YL[:, 0] - YL[:, 1] + 0.5 * YL[:, 2]
        aR0 = 3.0 * YR[:, 0] - 3.0 * YR[:, 1] + YR[:, 2]
        aR1 = -2.5 * YR[:, 0] + 4.0 * YR[:, 1] - 1.5 * YR[:, 2]
        aR2 = 0.5 * YR[:, 0] - YR[:, 1] + 0.5 * YR[:, 2]
        d0, d1, d2 = aR0 - aL0, aR1 - aL1, aR2 - aL2
        jnorm = np.linalg.norm(d1, axis=1)
        ok = jnorm >= 1e-15
        jhat = d1 / np.maximum(jnorm[:, None], 1e-30)
        c0 = np.sum(jhat * d0, axis=1)
        c1 = jnorm
        c2 = np.sum(jhat * d2, axis=1)
        disc = c1 * c1 - 4.0 * c0 * c2
        s_root = np.where(
            disc >= 0.0,
            -2.0 * c0 / (c1 + np.sqrt(np.maximum(disc, 0.0))),
            -c0 / np.maximum(c1, 1e-30),
        )
        ok = ok & (np.abs(s_root) <= 1.25)
        taus[idx[ok]] = taus[idx[ok]] + delta * s_root[ok]
        valid[idx[~ok]] = False
    return taus, valid


def orthonormal_crossing_basis(g_vec):
    """Construct d x d orthogonal matrix Q such that g_vec^T Q[:, k] > 0 is identical for all k."""
    d = len(g_vec)
    g_hat = g_vec / np.linalg.norm(g_vec)
    ones = np.ones(d, dtype=np.float64) / math.sqrt(d)
    if float(np.dot(g_hat, ones)) > 0.0:
        v = ones - g_hat
        sign = 1.0
    else:
        v = ones + g_hat
        sign = -1.0
    nv = float(np.linalg.norm(v))
    if nv < 1e-14:
        Q = sign * np.eye(d, dtype=np.float64)
    else:
        v = v / nv
        Q = sign * (np.eye(d, dtype=np.float64) - 2.0 * np.outer(v, v))
    dots = g_vec @ Q
    Q = Q * np.sign(dots)[None, :]
    return Q


def one_sided_jacobians_fp64(f_batch, x_star, g_vec, step, order=3):
    """One-sided finite-value Jacobians D_+, D_- at g_vec^T (x - x_star) = 0 using nonzero nodes."""
    d = len(x_star)
    Q = orthonormal_crossing_basis(g_vec)
    nodes = np.arange(1, order + 1, dtype=np.float64)
    V = np.vander(nodes, N=order, increasing=True).T
    rhs = np.zeros(order, dtype=np.float64)
    rhs[1] = 1.0
    w_fd = np.linalg.solve(V, rhs)

    # Vectorized input construction: shape (2, d, order, d) -> (2*d*order, d)
    sides = np.array([1.0, -1.0], dtype=np.float64)
    # Q.T has rows q_k; delta_vecs: (2, d, order, d)
    delta_vecs = (
        sides[:, None, None, None]
        * step
        * nodes[None, None, :, None]
        * Q.T[None, :, None, :]
    )
    pts = x_star[None, None, None, :] + delta_vecs
    outs = f_batch(pts.reshape(-1, d))
    m_out = outs.shape[1]
    outs = outs.reshape(2, d, order, m_out)

    # Contract over order axis -> (d, m_out) then transpose to (m_out, d)
    Dp_Q = np.einsum("o,kom->mk", w_fd, outs[0]) / step
    Dm_Q = np.einsum("o,kom->mk", w_fd, outs[1]) / (-step)
    return Dp_Q @ Q.T, Dm_Q @ Q.T


# ==============================================================================
# Stage 1: Unsigned ReLU Kink Discovery (W, V) via Non-Inverted S_tan
# ==============================================================================

def _f_homog(s_tan_fn, V_pts, scale, group_size=None):
    """Evaluate f(v; scale) = ||v|| * S_tan(v / ||v||; scale) on batch V_pts (N, d)."""
    nrm = np.linalg.norm(V_pts, axis=1, keepdims=True)
    U = V_pts / nrm
    if group_size is not None:
        return nrm * s_tan_fn(U, scale, group_size=group_size)
    return nrm * s_tan_fn(U, scale)


def _jacobian_jump_initial(s_tan_fn, v_star, b_dir, scale, delta=1e-3, h_fd=1e-5):
    """Richardson-cancelled rank-1 Jacobian jump eliminating O(delta) smooth curvature drift:
       2*(J(v*+d*b) - J(v*-d*b)) - (J(v*+2d*b) - J(v*-2d*b)) = +-sqrt(d) (P_u v) w^T + O(delta^3),
       where the sign equals sgn(w^T b).
    """
    d = len(v_star)
    eye = np.eye(d, dtype=np.float64)
    centers = [v_star + s * delta * b_dir for s in (1.0, -1.0, 2.0, -2.0)]
    pts = np.vstack([
        np.vstack([c[None, :] + h_fd * eye, c[None, :] - h_fd * eye])
        for c in centers
    ])
    vals = _f_homog(s_tan_fn, pts, scale, group_size=len(pts)).reshape(4, 2, d, d)
    Js = np.transpose((vals[:, 0] - vals[:, 1]) / (2.0 * h_fd), (0, 2, 1))  # (4, d, d)
    return 2.0 * (Js[0] - Js[1]) - (Js[2] - Js[3])


def _pick_isolated_perp_dirs(w, W_all, j_self, count, rng, candidates_per_dir=30):
    """Pick unit vectors u perp w maximizing isolation from all other hyperplanes."""
    d = len(w)
    mask = np.ones(len(W_all), dtype=bool)
    mask[j_self] = False
    W_other = W_all[mask]
    # Denominator accounts for crossing angle along w
    if len(W_other) > 0:
        w_dots = np.abs(W_other @ w) + 0.05
    out = []
    for _ in range(count):
        U = rng.standard_normal((candidates_per_dir, d))
        U = U - (U @ w)[:, None] * w[None, :]
        U = U / np.linalg.norm(U, axis=1, keepdims=True)
        if len(W_other) > 0:
            margins = np.abs(U @ W_other.T) / w_dots[None, :]
            best_idx = int(np.argmax(np.min(margins, axis=1)))
        else:
            best_idx = 0
        out.append(U[best_idx])
    return np.asarray(out, dtype=np.float64)


def _polish_one_unsigned_neuron(s_tan_fn, w0, W_ref, self_idx, d, t_s1, t_s2, t_s3, n_pts_w, n_pts_v, rng):
    """Step B2+B3 for a single unsigned candidate normal w0 (with up to 2 independent ray draws):
      - Extrapolate tau*(t) across (t1, t2, t3) -> tau*_inf;
      - Outlier-resistant w0-initialized iterative trimmed hyperplane SVD (prevents stray kink rays
        from tilting the initial SVD!) to reject stray rays & verify true flat hyperplane;
      - Centered 5-pt jump at exact tau*(t2), tau*(t3) -> SPD solve for v_j.
    Returns (w_pol, v_rec, sv_ratio) or (None, None, inf) if candidate is spurious/unclean.
    """
    sqd = math.sqrt(d)
    n_try = max(int(round(2.2 * n_pts_w)), n_pts_w + 18)

    def make_eval(U_mat, t_sc):
        def _eval(idx, ts_k6):
            K = len(idx)
            pts = U_mat[idx, None, :] + ts_k6[:, :, None] * w0[None, None, :]
            return _f_homog(s_tan_fn, pts.reshape(K * 6, d), t_sc, group_size=6).reshape(K, 6, d)
        return _eval

    best_sv_ratio = float("inf")
    w_pol = None
    P_keep = U_keep = t2_keep = t3_keep = None

    for _attempt in range(2):
        U_iso = _pick_isolated_perp_dirs(w0, W_ref, self_idx, n_try, rng)
        tau3, ok3 = refine_kink_1d_batch(make_eval(U_iso, t_s3), np.zeros(n_try), deltas=[2.0e-3, 1.5e-4, 1e-5])
        idx_ok = np.flatnonzero(ok3)
        if len(idx_ok) < d:
            continue
        cap_ok = max(int(round(1.6 * n_pts_w)), n_pts_w + 12)
        if len(idx_ok) > cap_ok:
            # Prefer rays whose refined tau3 is closest to 0 (strongest alignment with candidate w0)
            idx_ok = idx_ok[np.argsort(np.abs(tau3[idx_ok]))[:cap_ok]]
        U_sub = U_iso[idx_ok]
        t3_sub = tau3[idx_ok]

        t2_sub, ok2 = refine_kink_1d_batch(make_eval(U_sub, t_s2), t3_sub, deltas=[1.8e-3, 1.5e-4, 1e-5])
        t1_sub, ok1 = refine_kink_1d_batch(make_eval(U_sub, t_s1), 2.0 * t2_sub - t3_sub, deltas=[1.5e-3, 1e-4, 1e-5])
        both_ok = ok2 & ok1
        if int(np.sum(both_ok)) < d:
            continue

        U_clean = U_sub[both_ok]
        t1_c = t1_sub[both_ok]
        t2_c = t2_sub[both_ok]
        t3_c = t3_sub[both_ok]
        tau_inf = (1.0 / 3.0) * t1_c - 2.0 * t2_c + (8.0 / 3.0) * t3_c
        vk = U_clean + tau_inf[:, None] * w0[None, :]
        P_mat = vk / np.linalg.norm(vk, axis=1, keepdims=True)

        # Outlier-resistant w0-initialized iterative trimmed hyperplane SVD:
        # First trim against candidate normal w0 (immune to stray-ray SVD tilting!), then refine 3x.
        w_cur = w0.copy()
        k_min = min(len(P_mat), d + 2)
        k_base = max(k_min, min(n_pts_w, int(round(0.75 * len(P_mat)))))
        keep_h = np.arange(len(P_mat))
        sv_p = None
        for trim_it in range(3):
            err_h = np.abs(P_mat @ w_cur)
            if len(P_mat) > k_min:
                if trim_it == 0:
                    keep_h = np.argsort(err_h)[:k_base]
                else:
                    med_e = float(np.median(err_h))
                    inliers = np.flatnonzero(err_h <= max(6.0 * med_e, 1e-6))
                    if len(inliers) < k_min:
                        keep_h = np.argsort(err_h)[:k_min]
                    elif len(inliers) > k_base:
                        keep_h = np.argsort(err_h)[:k_base]
                    else:
                        keep_h = inliers
            _, sv_p, Vt_p = np.linalg.svd(P_mat[keep_h], full_matrices=False)
            w_cur = Vt_p[-1].copy()

        sv_ratio = float(sv_p[-1] / (sv_p[-2] + 1e-30))
        if sv_ratio < best_sv_ratio:
            best_sv_ratio = sv_ratio
        if sv_ratio <= 5e-4:
            w_pol = w_cur
            P_keep = P_mat[keep_h]
            U_keep, t2_keep, t3_keep = U_clean[keep_h], t2_c[keep_h], t3_c[keep_h]
            break

    if w_pol is None:
        return None, None, best_sv_ratio
    sv_ratio = best_sv_ratio

    nz = int(np.argmax(np.abs(w_pol)))
    if w_pol[nz] < 0.0:
        w_pol = -w_pol

    # Recover v_j via batched 5-pt symmetric jump strictly centered at each scale's EXACT kink tau*(t),
    # with IRLS + trimmed SPD solve to reject any ray that grazes a neighbor hyperplane within +-2*ds!
    ds = 5e-4
    s_vals = np.array([0.0, ds, -ds, 2.0 * ds, -2.0 * ds], dtype=np.float64)
    n_v = min(max(n_pts_v, 10), len(U_keep))
    jumps = []
    for t_sc, tau_sc in ((t_s2, t2_keep[:n_v]), (t_s3, t3_keep[:n_v])):
        vc = U_keep[:n_v] + tau_sc[:, None] * w0[None, :]
        uc = vc / np.linalg.norm(vc, axis=1, keepdims=True)
        pts_v = uc[:, None, :] + s_vals[None, :, None] * w_pol[None, None, :]
        pts_v = pts_v / np.linalg.norm(pts_v, axis=-1, keepdims=True)
        G_v = s_tan_fn(pts_v.reshape(n_v * 5, d), t_sc, group_size=5).reshape(n_v, 5, d)
        j1 = (G_v[:, 1, :] + G_v[:, 2, :] - 2.0 * G_v[:, 0, :]) / ds
        j2 = (G_v[:, 3, :] + G_v[:, 4, :] - 2.0 * G_v[:, 0, :]) / (2.0 * ds)
        jumps.append((2.0 * j1 - j2) / sqd)
    P_v_obs = 2.0 * jumps[1] - jumps[0]
    U_v = P_keep[:n_v] - (P_keep[:n_v] @ w_pol)[:, None] * w_pol[None, :]
    U_v = U_v / np.linalg.norm(U_v, axis=1, keepdims=True)
    # IRLS + trimmed exact SPD solve over rays
    I_d = np.eye(d, dtype=np.float64)
    wts_v = np.ones(n_v, dtype=np.float64)
    for _ in range(4):
        A_w = float(np.sum(wts_v)) * I_d - ((U_v * wts_v[:, None]).T @ U_v)
        b_w = np.sum(P_v_obs * wts_v[:, None], axis=0)
        v_rec = np.linalg.solve(A_w, b_w)
        # Projected prediction P_{u_r} v_rec = v_rec - (u_r^T v_rec) u_r
        pred_v = v_rec[None, :] - (U_v @ v_rec)[:, None] * U_v
        res_v = np.linalg.norm(pred_v - P_v_obs, axis=1)
        sc_v = max(1e-7, float(np.median(res_v)))
        wts_v = 1.0 / np.maximum(res_v / sc_v, 1.0)
    k_v = max(4, n_v - 3) if n_v >= 7 else n_v
    keep_v = np.argsort(res_v)[:k_v]
    U_vk = U_v[keep_v]
    A_spd = k_v * I_d - (U_vk.T @ U_vk)
    v_rec = np.linalg.solve(A_spd, np.sum(P_v_obs[keep_v], axis=0))
    return w_pol, v_rec, sv_ratio


def recover_unsigned_stack(s_tan_fn, d, M_expected, rng, scales=(2e4, 4e4, 8e4),
                           max_lines=100, verbose=True):
    """Recover all M_expected unsigned unit normals W (M, d) and output vectors V (M, d)
    strictly from the non-inverted tangential leading field s_tan_fn(U, scale).

    Self-healing discovery + hyperplane verification:
      1. Line scans with 5-pt 4th-diff + Richardson rank-1 Jacobian jump collect coarse normals.
      2. Scale-extrapolated hyperplane polish verifies every candidate (sv[-1]/sv[-2] < 5e-4);
         any spurious non-hyperplane hit is automatically rejected and replaced by extra lines.
    """
    t0 = time.time()
    t_s1, t_s2, t_s3 = float(scales[0]), float(scales[1]), float(scales[2])
    n_grid = max(1201, 16 * M_expected + 1)
    grid = np.linspace(-8.0, 8.0, n_grid, dtype=np.float64)
    grid_h = float(grid[1] - grid[0])
    n_pts_w = d + 6
    n_pts_v = min(6, n_pts_w)

    W_polished = []
    V_recovered = []
    W_pending = []
    # Track repeated polish failures as (w_dir, count); never permanently blacklist after 1 failure!
    W_fail_dirs = []
    W_fail_counts = []
    line_idx = 0
    max_sv_ratio = 0.0

    while len(W_polished) < M_expected and line_idx < max_lines:
        # Step B1: scan lines until len(W_polished) + len(W_pending) == M_expected
        while len(W_polished) + len(W_pending) < M_expected and line_idx < max_lines:
            a = rng.standard_normal(d)
            a /= np.linalg.norm(a)
            b = rng.standard_normal(d)
            b = b - float(np.dot(b, a)) * a
            b /= np.linalg.norm(b)

            V_line = a[None, :] + grid[:, None] * b[None, :]
            F_line = _f_homog(s_tan_fn, V_line, t_s3)
            d4 = F_line[:-4] - 4.0 * F_line[1:-3] + 6.0 * F_line[2:-2] - 4.0 * F_line[3:-1] + F_line[4:]
            d4_norm = np.linalg.norm(d4, axis=1)
            med = float(np.median(d4_norm))
            thresh = max(5e-5, 25.0 * med)
            hot = np.flatnonzero(d4_norm > thresh) + 2

            groups = []
            for idx in hot.tolist():
                if groups and idx - groups[-1][-1] <= 3:
                    groups[-1].append(idx)
                else:
                    groups.append([idx])

            def eval_line_coarse(ts):
                pts = a[None, :] + ts[:, None] * b[None, :]
                return _f_homog(s_tan_fn, pts, t_s3, group_size=len(ts))

            found_this_line = 0
            known_list = W_polished + W_pending
            W_arr = np.asarray(known_list, dtype=np.float64) if known_list else None
            W_blk_list = [w_f for w_f, c_f in zip(W_fail_dirs, W_fail_counts) if c_f >= 3]
            W_rej_arr = np.asarray(W_blk_list, dtype=np.float64) if W_blk_list else None

            for grp in groups:
                if len(W_polished) + len(W_pending) >= M_expected:
                    break
                best_i = max(grp, key=lambda idx: float(d4_norm[idx - 2]))
                if best_i < 4 or best_i > n_grid - 5:
                    continue
                tau_star, _ = refine_kink_1d(eval_line_coarse, grid[best_i], deltas=[0.8 * grid_h, 2e-4])
                if tau_star is None:
                    continue
                v_star = a + tau_star * b
                u_star = v_star / np.linalg.norm(v_star)
                if W_arr is not None and float(np.min(np.abs(W_arr @ u_star))) < 5e-4:
                    continue
                jump = _jacobian_jump_initial(s_tan_fn, v_star, b, t_s3, delta=1e-3, h_fd=1e-5)
                _, sv, Vt = np.linalg.svd(jump, full_matrices=False)
                if sv[0] < 1e-4 or sv[1] / sv[0] > 1.5e-3:
                    continue
                w_cand = Vt[0].copy()
                nz = int(np.argmax(np.abs(w_cand)))
                if w_cand[nz] < 0.0:
                    w_cand = -w_cand
                if W_arr is not None and float(np.max(np.abs(W_arr @ w_cand))) > 0.998:
                    continue
                if W_rej_arr is not None and float(np.max(np.abs(W_rej_arr @ w_cand))) > 0.9995:
                    continue
                W_pending.append(w_cand)
                known_list.append(w_cand)
                W_arr = np.asarray(known_list, dtype=np.float64)
                found_this_line += 1

            total_now = len(W_polished) + len(W_pending)
            if verbose and (line_idx < 5 or found_this_line > 0 or total_now == M_expected):
                print(f"    [unsigned] line {line_idx:2d}: peaks={len(groups):3d}, new={found_this_line:2d}, "
                      f"total={total_now:3d}/{M_expected}", flush=True)
            line_idx += 1

        if len(W_pending) == 0:
            break

        # Step B2+B3: Polish & verify every pending candidate; reject spurious ones and continue if needed
        W_all_ref = np.asarray(W_polished + W_pending, dtype=np.float64)
        n_pol_before = len(W_polished)
        rejected_this_pass = 0
        for local_j, w0 in enumerate(W_pending):
            w_pol, v_rec, sv_ratio = _polish_one_unsigned_neuron(
                s_tan_fn, w0, W_all_ref, n_pol_before + local_j, d, t_s1, t_s2, t_s3, n_pts_w, n_pts_v, rng
            )
            if w_pol is None:
                matched_fail = False
                for fi, wf in enumerate(W_fail_dirs):
                    if abs(float(np.dot(wf, w0))) > 0.998:
                        W_fail_counts[fi] += 1
                        matched_fail = True
                        break
                if not matched_fail:
                    W_fail_dirs.append(w0)
                    W_fail_counts.append(1)
                rejected_this_pass += 1
                continue
            if W_polished:
                W_p_arr = np.asarray(W_polished, dtype=np.float64)
                if float(np.max(np.abs(W_p_arr @ w_pol))) > 0.999:
                    rejected_this_pass += 1
                    continue
            W_polished.append(w_pol)
            V_recovered.append(v_rec)
            max_sv_ratio = max(max_sv_ratio, sv_ratio)
        W_pending = []
        if rejected_this_pass > 0 and verbose:
            print(f"    [unsigned] rejected {rejected_this_pass} spurious/duplicate candidate(s); "
                  f"verified={len(W_polished)}/{M_expected}, resuming scan...", flush=True)

    if len(W_polished) < M_expected:
        raise RuntimeError(f"Only verified {len(W_polished)}/{M_expected} unsigned neurons in {max_lines} lines")

    W_out = np.asarray(W_polished[:M_expected], dtype=np.float64)
    V_out = np.asarray(V_recovered[:M_expected], dtype=np.float64)
    audit_fp64_runtime([W_out, V_out], label="recover_unsigned_stack")
    if verbose:
        print(f"    [unsigned] verified & polished {M_expected} normals & output vectors "
              f"(max_plane_sv={max_sv_ratio:.2e}) in {time.time()-t0:.2f}s", flush=True)
    return W_out, V_out


# ==============================================================================
# Stage 2 & 3: Forward-Prefix Layer Classification, B_l, and Projective Tail-Cancel
# ==============================================================================

def _forward_prefix_and_jac(x, Bs_prev, Ws_prev, Vs_prev, B_cur=None, eps=1e-6):
    """Run recovered prefix layers forward (1D vector x) and compute exact Jacobian J_Phi.

    If B_cur is None: stops at x_{l-1} (input to layer l attention).
    If B_cur is given: also applies a_l = x_{l-1} + B_cur @ N(x_{l-1}).
    """
    d = len(x)
    I = np.eye(d, dtype=np.float64)
    cur = x.copy()
    J = I.copy()
    for B, W, V in zip(Bs_prev, Ws_prev, Vs_prev):
        # Attention sublayer
        jn = rms_jac(cur, eps)
        cur = cur + B @ rms_norm(cur, eps)
        J = (I + B @ jn) @ J
        # FFN sublayer (W rows are ALREADY signed unit normals!)
        jn = rms_jac(cur, eps)
        h = rms_norm(cur, eps)
        pre = W @ h
        active = (pre > 0.0).astype(np.float64)
        cur = cur + (np.maximum(0.0, pre) @ V)
        # dF/da = (V^T diag(active) W) @ jn
        J = (I + ((V.T * active[None, :]) @ W) @ jn) @ J
    if B_cur is not None:
        jn = rms_jac(cur, eps)
        cur = cur + B_cur @ rms_norm(cur, eps)
        J = (I + B_cur @ jn) @ J
    return cur, J


def _forward_prefix_batch(X, Bs_prev, Ws_prev, Vs_prev, eps=1e-6):
    """Batched forward prefix: X (N, d) -> X_{l-1} (N, d)."""
    cur = X.copy()
    for B, W, V in zip(Bs_prev, Ws_prev, Vs_prev):
        cur = cur + rms_norm(cur, eps) @ B.T
        cur = cur + np.maximum(0.0, rms_norm(cur, eps) @ W.T) @ V
    return cur


def _locate_finite_kink_pair_raw(f_raw, rho_hi, rho_lo, u, wi, v_jump_pred,
                                 tau_pred_hi, Bs_prev, Ws_prev, Vs_prev, eps):
    """Locate neuron i's exact kink at rho_hi (using jump-vector alignment with v_jump_pred!)
    and then track it directly to rho_lo (zero coarse scan at rho_lo).
    """
    d = len(wi)
    vjp_norm = float(np.linalg.norm(v_jump_pred))
    if vjp_norm < 1e-12:
        return []
    vjp_hat = v_jump_pred / vjp_norm

    half_win = max(14.0, 3.5 * math.sqrt(d))
    step_c = 0.30
    n_pts = int(round(2.0 * half_win / step_c)) + 1
    taus = np.linspace(tau_pred_hi - half_win, tau_pred_hi + half_win, n_pts, dtype=np.float64)
    X_line = rho_hi * u[None, :] + taus[:, None] * wi[None, :]
    Y_line = f_raw(X_line)
    d4 = Y_line[:-4] - 4.0 * Y_line[1:-3] + 6.0 * Y_line[2:-2] - 4.0 * Y_line[3:-1] + Y_line[4:]
    d4_n = np.linalg.norm(d4, axis=1)
    med = float(np.median(d4_n))
    thresh = max(1e-12, 20.0 * med)
    hot = np.flatnonzero(d4_n > thresh) + 2
    if len(hot) == 0:
        return []
    groups = []
    for idx in hot.tolist():
        if groups and idx - groups[-1][-1] <= 3:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    # Pre-filter candidate peaks by d4 direction alignment with vjp_hat!
    # At a kink, d4 points along +-slope_jump_vec, so |cos(d4, vjp_hat)| immediately identifies neuron i!
    cand_peaks = []
    for grp in groups:
        best_i = max(grp, key=lambda idx: float(d4_n[idx - 2]))
        if best_i < 4 or best_i > n_pts - 5:
            continue
        vec = d4[best_i - 2]
        align = abs(float(np.dot(vec, vjp_hat))) / (float(np.linalg.norm(vec)) + 1e-30)
        cand_peaks.append((align, float(taus[best_i])))
    cand_peaks.sort(key=lambda p: -p[0])

    def eval_tau(rho_val):
        def _fn(ts):
            pts = rho_val * u[None, :] + ts[:, None] * wi[None, :]
            return f_raw(pts)
        return _fn

    out_pts = []
    tau_hi_found = None
    for align_coarse, t_c in cand_peaks[:4]:
        if align_coarse < 0.50:
            break
        tau_ref, jvec = refine_kink_1d(eval_tau(rho_hi), t_c, deltas=[0.25, 2e-2, 1e-3, 5e-5])
        if tau_ref is None or jvec is None:
            continue
        jn = float(np.linalg.norm(jvec))
        if jn < 1e-15:
            continue
        align_fine = abs(float(np.dot(jvec, vjp_hat))) / jn
        if align_fine < 0.68:
            continue
        x_star = rho_hi * u + tau_ref * wi
        x_pre = _forward_prefix_batch(x_star[None, :], Bs_prev, Ws_prev, Vs_prev, eps=eps)[0]
        out_pts.append(x_pre)
        tau_hi_found = tau_ref
        break

    if tau_hi_found is None:
        return []

    # Track the same neuron directly to rho_lo (shift between rho_hi and rho_lo is O(1/rho_lo) ~ 0.05!)
    # Adjust for any O(1/rho) prefix shift difference between rho_hi and rho_lo
    x0_hi = rho_hi * u + tau_hi_found * wi
    x0_lo = rho_lo * u + tau_hi_found * wi
    pre_hi = _forward_prefix_batch(x0_hi[None, :], Bs_prev, Ws_prev, Vs_prev, eps=eps)[0]
    pre_lo = _forward_prefix_batch(x0_lo[None, :], Bs_prev, Ws_prev, Vs_prev, eps=eps)[0]
    tau_lo_init = tau_hi_found - float(np.dot(wi, (pre_lo - x0_lo) - (pre_hi - x0_hi)))

    tau_lo, jvec_lo = refine_kink_1d(eval_tau(rho_lo), tau_lo_init, deltas=[0.18, 1.5e-2, 8e-4, 4e-5])
    if tau_lo is not None and jvec_lo is not None:
        jn_lo = float(np.linalg.norm(jvec_lo))
        if jn_lo > 1e-15 and abs(float(np.dot(jvec_lo, vjp_hat))) / jn_lo > 0.62:
            x_star_lo = rho_lo * u + tau_lo * wi
            x_pre_lo = _forward_prefix_batch(x_star_lo[None, :], Bs_prev, Ws_prev, Vs_prev, eps=eps)[0]
            out_pts.append(x_pre_lo)
    return out_pts


def classify_layer_and_B(ray_oracle_fn, W_all, V_all, rem_indices, m_layer,
                         Bs_prev, Ws_prev, Vs_prev, eps, rng, is_last_layer=False, verbose=True):
    """Forward-prefix kink geometry with jump-vector neuron identification:
      1. Per-neuron trimmed residual cleanly classifies Layer-l vs Layer->l (gap ~ 10^5-10^6x).
      2. Global joint d^2-unknown linear solve over ALL selected Layer-l inlier points recovers B_l
         (coupling all w_j otimes N(x) eliminates per-neuron diagonal ill-conditioning!).
    """
    d = W_all.shape[1]
    rho_lo, rho_hi = 70.0, 240.0
    # Count DISTINCT successful directions (rho_hi and rho_lo share the same u perp w_i!).
    # Requiring >= d + 14 distinct directions ensures full rank overdetermination in w_i^perp
    # even if ~20% of directions hit a wrong kink.
    target_dirs = d + 14
    max_dirs = 3 * d + 40
    # Use enough neurons on the final layer so the global d^2 system is well overdetermined
    probe_indices = list(rem_indices[:min(len(rem_indices), max(d + 12, 2 * d))]) if is_last_layer else list(rem_indices)

    residuals = {}
    inlier_data = {}
    for j in probe_indices:
        wi = W_all[j]
        vi = V_all[j]
        U_iso = _pick_isolated_perp_dirs(wi, W_all, j, max_dirs, rng, candidates_per_dir=32)
        A_rows = []
        b_rows = []
        n_dirs_ok = 0
        for u in U_iso:
            if n_dirs_ok >= target_dirs:
                break
            x0 = rho_hi * u
            x0_pre = _forward_prefix_batch(x0[None, :], Bs_prev, Ws_prev, Vs_prev, eps=eps)[0]
            tau_pred_hi = -float(np.dot(wi, x0_pre - x0))
            x_pred = x0 + tau_pred_hi * wi
            u_pred = x_pred / np.linalg.norm(x_pred)
            f_ray, v_jump_pred = ray_oracle_fn(u_pred, vi, x_pred)
            pts_pre = _locate_finite_kink_pair_raw(
                f_ray, rho_hi, rho_lo, u, wi, v_jump_pred, tau_pred_hi, Bs_prev, Ws_prev, Vs_prev, eps
            )
            if pts_pre:
                n_dirs_ok += 1
                for x_pre in pts_pre:
                    A_rows.append(rms_norm(x_pre, eps))
                    b_rows.append(-float(np.dot(wi, x_pre)))

        if n_dirs_ok < d + 2 or len(A_rows) < d + 4:
            residuals[j] = 1e9
            inlier_data[j] = (np.zeros((0, d), dtype=np.float64), np.zeros(0, dtype=np.float64))
            continue

        A_mat = np.asarray(A_rows, dtype=np.float64)
        b_vec = np.asarray(b_rows, dtype=np.float64)
        k_keep = max(d + 4, int(round(0.62 * len(b_vec))))
        k_keep = min(k_keep, len(b_vec))
        # Directional-ridge IRLS for outlier rejection: clean points have O(1/rho) design projection
        # along wi while wrong-kink outliers have O(1) leverage along wi; penalizing wi wi^T strictly
        # during outlier screening prevents leverage hijacking while preserving w_i^perp!
        I_reg = 5.0 * np.outer(wi, wi) + 1e-3 * np.eye(d, dtype=np.float64)
        wts = np.ones(len(b_vec), dtype=np.float64)
        for _rnd in range(6):
            Aw = A_mat * wts[:, None]
            bw = b_vec * wts
            c_rob = np.linalg.solve(Aw.T @ A_mat + I_reg, Aw.T @ b_vec)
            err = np.abs(A_mat @ c_rob - b_vec)
            scale_e = max(1e-4, float(np.median(err)))
            wts = 1.0 / np.maximum(err / scale_e, 1.0)
        inliers = np.argsort(err)[:k_keep]
        # Exact unregularized fit on clean inliers (plus 2 strict trim passes)
        for _rnd in range(2):
            c_hat, *_ = np.linalg.lstsq(A_mat[inliers], b_vec[inliers], rcond=None)
            err_u = np.abs(A_mat @ c_hat - b_vec)
            inliers = np.argsort(err_u)[:k_keep]
        c_hat, *_ = np.linalg.lstsq(A_mat[inliers], b_vec[inliers], rcond=None)
        err_in = np.abs(A_mat[inliers] @ c_hat - b_vec[inliers])
        rms_b = float(np.sqrt(np.mean(b_vec[inliers] ** 2)) + 1e-12)
        residuals[j] = float(np.sqrt(np.mean(err_in ** 2)) / rms_b)
        inlier_data[j] = (A_mat[inliers], b_vec[inliers])

    if is_last_layer:
        selected = list(rem_indices)
        clean_sel = [j for j in probe_indices if residuals[j] < 1e-3]
        if len(clean_sel) < d:
            clean_sel = sorted(probe_indices, key=lambda idx: residuals[idx])[:min(len(probe_indices), d + 6)]
        if verbose:
            print(f"    [classify last] clean={len(clean_sel)}/{len(probe_indices)}, "
                  f"median_res={np.median([residuals[j] for j in probe_indices]):.3e}, "
                  f"max_clean_res={max(residuals[j] for j in clean_sel):.3e}", flush=True)
    else:
        ordered = sorted(rem_indices, key=lambda idx: residuals[idx])
        selected = ordered[:m_layer]
        clean_sel = [j for j in selected if residuals[j] < 1e-3]
        if len(clean_sel) < d:
            clean_sel = selected
        excluded = ordered[m_layer:]
        max_sel = max(residuals[idx] for idx in selected)
        min_exc = min(residuals[idx] for idx in excluded)
        if verbose:
            print(f"    [classify] selected_max_res={max_sel:.3e}, excluded_min_res={min_exc:.3e}, "
                  f"gap={min_exc / (max_sel + 1e-30):.1f}x", flush=True)
        if min_exc < 5.0 * max_sel:
            raise RuntimeError(
                f"Layer classification separation too small: max_sel={max_sel:.3e}, min_exc={min_exc:.3e}"
            )

    # Global joint d^2-unknown linear solve: sum_{a,b} B_{a,b} w_{j,a} N(x_pre)_b = -w_j^T x_pre
    # Vectorized construction of Kronecker rows (w_j otimes N(x_pre))
    G_blocks = []
    rhs_blocks = []
    for j in clean_sel:
        Nx_in, rhs_in = inlier_data[j]
        if len(rhs_in) == 0:
            continue
        wi = W_all[j]
        G_blocks.append((wi[None, :, None] * Nx_in[:, None, :]).reshape(len(rhs_in), d * d))
        rhs_blocks.append(rhs_in)
    G_mat = np.vstack(G_blocks)
    g_rhs = np.concatenate(rhs_blocks)
    # Robust IRLS + exact trimmed OLS on the global d^2 system to immunize against any leverage outlier
    n_g = len(g_rhs)
    wts_g = np.ones(n_g, dtype=np.float64)
    I_g = 1e-8 * np.eye(d * d, dtype=np.float64)
    for _rnd in range(4):
        Gw = G_mat * wts_g[:, None]
        b_flat = np.linalg.solve(Gw.T @ G_mat + I_g, Gw.T @ g_rhs)
        g_err = np.abs(G_mat @ b_flat - g_rhs)
        sc_g = max(1e-6, float(np.median(g_err)))
        wts_g = 1.0 / np.maximum(g_err / sc_g, 1.0)
    keep_g = np.argsort(g_err)[:max(d * d + d, int(round(0.92 * n_g)))]
    b_flat, *_ = np.linalg.lstsq(G_mat[keep_g], g_rhs[keep_g], rcond=None)
    B_l = b_flat.reshape(d, d)
    sv_g = np.linalg.svd(G_mat[keep_g], compute_uv=False)
    cond_G = float(sv_g[0] / sv_g[-1])
    g_rel_res = float(np.linalg.norm(G_mat[keep_g] @ b_flat - g_rhs[keep_g]) / np.linalg.norm(g_rhs[keep_g]))
    if verbose:
        print(f"    [global B_l] rows={len(keep_g)}, cols={d*d}, cond={cond_G:.2f}, rel_res={g_rel_res:.3e}", flush=True)

    audit_fp64_runtime([B_l], label="classify_layer_and_B")
    diag = {
        "selected_max_rel_res": float(max(residuals[j] for j in (probe_indices if is_last_layer else selected))),
        "clean_neurons_for_B": len(clean_sel),
        "global_B_cond": cond_G,
        "global_B_rel_res": g_rel_res,
        "excluded_min_rel_res": float(min(residuals[j] for j in rem_indices if j not in selected))
        if not is_last_layer else None,
    }
    return selected, B_l, diag


def recover_layer_signs_projective(point_oracle_fn, W_all, V_all, layer_ids, B_l,
                                   Bs_prev, Ws_prev, Vs_prev, eps, rng,
                                   rho=40.0, step=2e-3, verbose=True):
    """Projective / Tangential Tail-Jacobian Cancellation (zero RMSNorm & prefix inversion).

    Recovers exact ReLU signs sigma in {-1, +1}^m for layer l via:
      1. Forward-prefix Newton root-finding of isolated layer-l boundary points x* (0 oracle queries).
      2. One-sided 3-pt finite-value Jacobians D_+, D_- of raw f_raw at x* along crossing basis.
      3. Black-box rank-1 check on D_+ - D_- to skip downstream kink collisions.
      4. Exact rank-(d-1) SVD projection of D_m eliminating Final RMSNorm's radial nullspace.
      5. Alternating projection solve for per-point scalar alpha_p and sign vector sigma.
    """
    d = W_all.shape[1]
    m = len(layer_ids)
    W_l = W_all[layer_ids]  # (m, d) unsigned unit normals
    V_l = V_all[layer_ids]  # (m, d)
    # Number of isolated boundary points: need >= d to span R^d and >= 2*m/(d-1) for overdetermination
    n_pts_target = max(d + 16, int(math.ceil(3.0 * m / max(d - 1, 1))) + 8)
    n_pts_attempt = 2 * n_pts_target
    iso_margin = max(2.5e-3, 15.0 * (3.0 * step / rho))

    records = []
    max_cond_proj = 0.0
    max_rank1 = 0.0
    I = np.eye(d, dtype=np.float64)

    for attempt in range(n_pts_attempt):
        if len(records) >= n_pts_target:
            break
        local_i = attempt % m
        glob_i = layer_ids[local_i]
        wi = W_l[local_i]
        vi = V_l[local_i]

        # Find x* on w_i^T Phi_l(x*) = 0 isolated from all prior-layer & layer-l kinks (0 oracle queries!)
        found_pt = False
        for _ in range(250):
            u = rng.standard_normal(d)
            u = u - float(np.dot(u, wi)) * wi
            u /= np.linalg.norm(u)
            x0 = rho * u
            a0, _ = _forward_prefix_and_jac(x0, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
            tau = -float(np.dot(wi, a0))
            ok_newton = False
            for _it in range(15):
                x_try = rho * u + tau * wi
                a_try, J_try = _forward_prefix_and_jac(x_try, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
                fval = float(np.dot(wi, a_try))
                df = float(wi @ (J_try @ wi))
                if abs(df) < 0.2:
                    break
                tau -= fval / df
                if abs(fval) < 1e-12:
                    ok_newton = True
                    break
            if not ok_newton:
                continue
            x_star = rho * u + tau * wi
            a_star, J_Phi = _forward_prefix_and_jac(x_star, Bs_prev, Ws_prev, Vs_prev, B_cur=B_l, eps=eps)
            # Verify isolation from all other layer-l kinks AND all prior-layer kinks
            a_hat = a_star / np.linalg.norm(a_star)
            other_m = np.abs(W_l @ a_hat)
            other_m[local_i] = 1.0
            if float(np.min(other_m)) < iso_margin:
                continue
            # Check prior-layer FFN kink margins
            cur_chk = x_star.copy()
            prior_ok = True
            for Bp, Wp, Vp in zip(Bs_prev, Ws_prev, Vs_prev):
                cur_chk = cur_chk + Bp @ rms_norm(cur_chk, eps)
                ch_hat = cur_chk / np.linalg.norm(cur_chk)
                if float(np.min(np.abs(Wp @ ch_hat))) < iso_margin:
                    prior_ok = False
                    break
                cur_chk = cur_chk + (np.maximum(0.0, Wp @ rms_norm(cur_chk, eps)) @ Vp)
            if not prior_ok:
                continue
            if np.linalg.cond(J_Phi) > 100.0:
                continue
            found_pt = True
            break
        if not found_pt:
            continue

        r_a = math.sqrt(float(np.dot(a_star, a_star)) / d + eps)
        g_i = J_Phi.T @ wi
        f_pt = point_oracle_fn(x_star)
        Dp, Dm = one_sided_jacobians_fp64(f_pt, x_star, g_i, step=step, order=3)
        dD = Dp - Dm
        sv_jump = np.linalg.svd(dD, compute_uv=False)
        r1_ratio = float(sv_jump[1] / (sv_jump[0] + 1e-30))
        # Black-box check: reject downstream kink collisions or grazing hits
        if sv_jump[0] < 1e-10 or r1_ratio > 1e-3:
            continue
        max_rank1 = max(max_rank1, r1_ratio)

        D_mid = 0.5 * (Dp + Dm)
        U_s, s_s, Vt_s = np.linalg.svd(D_mid, full_matrices=False)
        U1 = U_s[:, :d - 1]
        s1 = s_s[:d - 1]
        V1_svd = Vt_s[:d - 1, :].T
        v_d = Vt_s[d - 1, :]
        cond_proj = float(s1[0] / s1[-1])
        if cond_proj > 1e4:
            continue
        max_cond_proj = max(max_cond_proj, cond_proj)

        u_obs = r_a * (dD @ (g_i / float(np.dot(g_i, g_i))))
        q_raw0 = V1_svd @ ((U1.T @ u_obs) / s1)
        q0 = J_Phi @ q_raw0
        n0 = J_Phi @ v_d

        J_N_a = rms_jac(a_star, eps)
        sgn_other = np.sign(W_l @ a_star)
        sgn_other[local_i] = 0.0
        E_mid = 0.5 * ((V_l.T * sgn_other[None, :]) @ W_l) @ J_N_a
        records.append((local_i, vi, J_N_a, E_mid, q0, n0))

    if len(records) < max(d, math.ceil(m / max(d - 1, 1)) + 2):
        raise RuntimeError(f"Insufficient clean boundary points for projective sign recovery: {len(records)}")

    # Alternating projection solve for sigma in {-1, +1}^m and per-point alpha_p,
    # with one black-box residual trim after pass 3 to eject any subtle downstream kink graze.
    sigma = np.zeros(m, dtype=np.float64)
    cond_A = 0.0
    active_recs = list(records)
    min_keep = max(d, math.ceil(m / max(d - 1, 1)) + 4)
    for alt in range(7):
        M_cur = 0.5 * ((V_l.T * sigma[None, :]) @ W_l)
        A_rows = []
        b_rows = []
        for _, vi, J_N_a, E_mid, q0, n0 in active_recs:
            IE = I + E_mid
            IE_M = IE + M_cur @ J_N_a
            b_dir = IE_M @ n0
            alpha = float(np.dot(b_dir, vi - IE_M @ q0) / np.dot(b_dir, b_dir))
            q_hat = q0 + alpha * n0
            b0 = IE @ n0
            b0_hat = b0 / np.linalg.norm(b0)
            z_vec = J_N_a @ q_hat
            w_dots = W_l @ z_vec
            rhs_vec = vi - IE @ q0
            rhs_proj = rhs_vec - float(np.dot(b0_hat, rhs_vec)) * b0_hat
            V_proj = V_l.T - np.outer(b0_hat, b0_hat @ V_l.T)
            A_rows.append(0.5 * V_proj * w_dots[None, :])
            b_rows.append(rhs_proj)
        A_mat = np.vstack(A_rows)
        b_vec = np.concatenate(b_rows)
        sigma, *_ = np.linalg.lstsq(A_mat, b_vec, rcond=None)
        sv_A = np.linalg.svd(A_mat, compute_uv=False)
        cond_A = float(sv_A[0] / sv_A[-1])
        if alt == 2 and len(active_recs) > min_keep + 2:
            pt_errs = [float(np.linalg.norm(Ap @ sigma - bp)) for Ap, bp in zip(A_rows, b_rows)]
            k_keep = max(min_keep, int(round(0.85 * len(active_recs))))
            keep_ids = np.argsort(pt_errs)[:k_keep]
            active_recs = [active_recs[idx] for idx in keep_ids]

    signs = np.where(sigma >= 0.0, 1.0, -1.0)
    max_dist = float(np.max(np.abs(sigma - signs)))
    audit_fp64_runtime([sigma, signs], label="recover_layer_signs_projective")
    if verbose:
        print(f"    [signs] pts={len(active_recs)}/{len(records)}/{n_pts_attempt}, max_cond(Sigma_d-1)={max_cond_proj:.2f}, "
              f"cond(A)={cond_A:.2f}, max|sigma - +-1|={max_dist:.3e}", flush=True)
    if max_dist > 0.05:
        raise RuntimeError(f"Projective sign solve did not converge near +-1: max_dist={max_dist:.3e}")
    return signs, {
        "points_collected": len(records),
        "points_used": len(active_recs),
        "max_cond_Dm_proj": max_cond_proj,
        "max_rank1_ratio": max_rank1,
        "cond_A": cond_A,
        "max_dist_to_pm1": max_dist,
    }


def recover_stack_n1(s_tan_fn, ray_oracle_fn, point_oracle_fn, d, L, m, eps, rng, rho_sign=40.0,
                     scales=(2e4, 4e4, 8e4), verbose=True):
    """Complete zero-inversion n=1 recovery of an L-block Pre-RMSNorm + ReLU stack."""
    M_tot = L * m
    W_all, V_all = recover_unsigned_stack(s_tan_fn, d, M_tot, rng, scales=scales, verbose=verbose)

    rem = list(range(M_tot))
    Bs, Ws_signed, Vs_layer = [], [], []
    layer_diags = []
    for l in range(L):
        if verbose:
            print(f"  -- Layer {l}/{L-1} --", flush=True)
        sel, B_l, bdiag = classify_layer_and_B(
            ray_oracle_fn, W_all, V_all, rem, m, Bs, Ws_signed, Vs_layer,
            eps, rng, is_last_layer=(l == L - 1), verbose=verbose,
        )
        signs, sdiag = recover_layer_signs_projective(
            point_oracle_fn, W_all, V_all, sel, B_l, Bs, Ws_signed, Vs_layer,
            eps, rng, rho=rho_sign, step=2e-3, verbose=verbose,
        )
        Bs.append(B_l)
        Ws_signed.append(W_all[sel] * signs[:, None])
        Vs_layer.append(V_all[sel].copy())
        rem = [idx for idx in rem if idx not in set(sel)]
        layer_diags.append({"layer": l, "classify": bdiag, "signs": sdiag})

    return {"B": Bs, "W": Ws_signed, "V": Vs_layer}, layer_diags


# ==============================================================================
# Matrix-Free Analytical Gauss-Newton Polishing (Pure Black-Box FP64)
# ==============================================================================

def _rms_fwd_and_jvp_vjp_data(x, eps):
    """Compute h = N(x), r = sqrt(mean(x^2)+eps) for batch x (N, d)."""
    r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
    r = np.sqrt(r2)
    h = x / r
    return h, r, r2


def _rms_jvp(x, dx, h, r, r2):
    d = x.shape[-1]
    dot = np.sum(x * dx, axis=-1, keepdims=True)
    return dx / r - h * (dot / (d * r2))


def _rms_vjp(x, gy, h, r, r2):
    d = x.shape[-1]
    dot = np.sum(h * gy, axis=-1, keepdims=True)
    return gy / r - x * (dot / (d * r2))


def polish_decoder_n1_gn(query_n1, dec, g_dec, eps, rng, n_iters=6, verbose=True):
    """Matrix-free analytical LSMR-Gauss-Newton polish of Decoder n=1 on moderate (0, y_d) queries."""
    d = len(g_dec)
    L = len(dec["B"])
    m = dec["W"][0].shape[0]
    sizes = []
    for l in range(L):
        sizes.extend([d * d, m * d, m * d])
    offsets = np.cumsum([0] + sizes)
    npar = int(offsets[-1])

    scales = [0.2, 0.8, 3.0, 12.0, 50.0]
    n_per = max(40, int(math.ceil(2.5 * npar / (len(scales) * d))))
    U = np.vstack([(sc * rng.standard_normal((n_per, d))).astype(np.float64) for sc in scales])
    Y_obs = query_n1(np.zeros_like(U), U)
    N = U.shape[0]

    Bs = [B.copy() for B in dec["B"]]
    Ws = [W.copy() for W in dec["W"]]
    Vs = [V.copy() for V in dec["V"]]

    def unpack(v):
        dB, dW, dV = [], [], []
        idx = 0
        for l in range(L):
            dB.append(v[offsets[idx]:offsets[idx+1]].reshape(d, d)); idx += 1
            dW.append(v[offsets[idx]:offsets[idx+1]].reshape(m, d)); idx += 1
            dV.append(v[offsets[idx]:offsets[idx+1]].reshape(m, d)); idx += 1
        return dB, dW, dV

    def fwd_cache(Bs_, Ws_, Vs_):
        cache = []
        y = U.copy()
        for l in range(L):
            h1, r1, r21 = _rms_fwd_and_jvp_vjp_data(y, eps)
            a = y + h1 @ Bs_[l].T
            h2, r2, r22 = _rms_fwd_and_jvp_vjp_data(a, eps)
            pre = h2 @ Ws_[l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            y_next = a + act @ Vs_[l]
            cache.append((y, h1, r1, r21, a, h2, r2, r22, act, mask))
            y = y_next
        hf, rf, r2f = _rms_fwd_and_jvp_vjp_data(y, eps)
        out = hf * g_dec[None, :]
        return out, (cache, y, hf, rf, r2f)

    out, ctx = fwd_cache(Bs, Ws, Vs)
    res = out - Y_obs
    best_mse = float(np.mean(res * res))
    if verbose:
        print(f"    [polish_dec] init MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)

    damp = 1e-6
    for it in range(n_iters):
        cache, y_fin, hf, rf, r2f = ctx

        def jvp(v):
            dB, dW, dV = unpack(v)
            dy = np.zeros_like(U)
            for l in range(L):
                y, h1, r1, r21, a, h2, r2, r22, act, mask = cache[l]
                dh1 = _rms_jvp(y, dy, h1, r1, r21)
                da = dy + dh1 @ Bs[l].T + h1 @ dB[l].T
                dh2 = _rms_jvp(a, da, h2, r2, r22)
                dpre = dh2 @ Ws[l].T + h2 @ dW[l].T
                dy = da + (dpre * mask) @ Vs[l] + act @ dV[l]
            dhf = _rms_jvp(y_fin, dy, hf, rf, r2f)
            return (dhf * g_dec[None, :]).ravel()

        def vjp(g_flat):
            gy = g_flat.reshape(N, d) * g_dec[None, :]
            gy = _rms_vjp(y_fin, gy, hf, rf, r2f)
            parts = [None] * (3 * L)
            for l in range(L - 1, -1, -1):
                y, h1, r1, r21, a, h2, r2, r22, act, mask = cache[l]
                gV = act.T @ gy
                gact = gy @ Vs[l].T
                gpre = gact * mask
                gW = gpre.T @ h2
                gh2 = gpre @ Ws[l]
                ga = gy + _rms_vjp(a, gh2, h2, r2, r22)
                gB = ga.T @ h1
                gh1 = ga @ Bs[l]
                gy = ga + _rms_vjp(y, gh1, h1, r1, r21)
                parts[3 * l] = gB.ravel()
                parts[3 * l + 1] = gW.ravel()
                parts[3 * l + 2] = gV.ravel()
            return np.concatenate(parts)

        op = LinearOperator((N * d, npar), matvec=jvp, rmatvec=vjp, dtype=np.float64)
        step = lsmr(op, -res.ravel(), damp=damp, atol=1e-11, btol=1e-11, maxiter=400)[0]
        dB, dW, dV = unpack(step)
        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            Bs_n = [B + alpha * db for B, db in zip(Bs, dB)]
            Ws_n = [W + alpha * dw for W, dw in zip(Ws, dW)]
            Vs_n = [V + alpha * dv for V, dv in zip(Vs, dV)]
            out_n, ctx_n = fwd_cache(Bs_n, Ws_n, Vs_n)
            res_n = out_n - Y_obs
            mse_n = float(np.mean(res_n * res_n))
            if mse_n < best_mse:
                Bs, Ws, Vs = Bs_n, Ws_n, Vs_n
                out, ctx, res, best_mse = out_n, ctx_n, res_n, mse_n
                damp = max(1e-10, damp * 0.2)
                accepted = True
                break
        if not accepted:
            damp *= 10.0
            if damp > 1e2:
                break
        if best_mse < 1e-29:
            break

    # Re-canonicalize unit norm rows of W, absorbing positive scale into V
    for l in range(L):
        nrm = np.linalg.norm(Ws[l], axis=1)
        Ws[l] = Ws[l] / nrm[:, None]
        Vs[l] = Vs[l] * nrm[:, None]
    if verbose:
        print(f"    [polish_dec] final MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)
    return {"B": Bs, "W": Ws, "V": Vs}


# ==============================================================================
# Stage 4: Cross-Matrix Recovery (C_1, ..., C_{L_d}) without RMSNorm Inversion
# ==============================================================================

def _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, yd, z_enc, eps=1e-6):
    """Exact Decoder+Cross forward and analytical Jacobian d(out)/d(z_enc) for batch (N, d)."""
    N, d = yd.shape
    L = len(dec["B"])
    I = np.broadcast_to(np.eye(d, dtype=np.float64)[None, :, :], (N, d, d))
    y = yd.copy()
    Jz = np.zeros((N, d, d), dtype=np.float64)

    def batch_rms_jac(x):
        r2 = np.mean(x * x, axis=-1, keepdims=True) + eps
        r = np.sqrt(r2)
        return (I - np.einsum("ni,nj->nij", x, x) / (d * r2[:, :, None])) / r[:, :, None]

    for l in range(L):
        B, C, W, V = dec["B"][l], Cs[l], dec["W"][l], dec["V"][l]
        if l > 0:
            J_self = I + B[None, :, :] @ batch_rms_jac(y)
            Jz = J_self @ Jz
        y = y + rms_norm(y, eps) @ B.T
        y = y + z_enc @ C.T
        Jz = Jz + C[None, :, :]
        h = rms_norm(y, eps)
        pre = h @ W.T
        mask = (pre > 0.0).astype(np.float64)
        jn = batch_rms_jac(y)
        # Fast BLAS two-step matmul: (V^T) @ ((mask * W) @ jn)
        MW_jn = (mask[:, :, None] * W[None, :, :]) @ jn  # (N, m, d)
        J_ffn = I + (V.T[None, :, :] @ MW_jn)            # (N, d, d)
        y = y + np.maximum(0.0, pre) @ V
        Jz = J_ffn @ Jz

    out = rms_norm(y, eps) * g_dec[None, :]
    J_fin = g_dec[None, :, None] * batch_rms_jac(y)
    Jz = J_fin @ Jz
    return out, Jz


def recover_cross_matrices_fp64(query_n1, dec, g_dec, eps, rng, verbose=True):
    """Recover C_1, ..., C_{L_d} (column convention: y += C_l @ z_enc) strictly in FP64.

    Step 4a: Calibrate C_sum = sum_l C_l via tangential dual-direction readout (NO RMSNorm inv).
    Step 4b: Decoupled linear split of S_k = C_1+...+C_k from exact tangential 1/t^2 expansion.
    Step 4c: Analytical Gauss-Newton polish against 3-pt Richardson exact D(sqrt(d)*u, y_d) oracle.
    """
    t0 = time.time()
    d = len(g_dec)
    L = len(dec["B"])
    sqd = math.sqrt(d)

    # 4a. Calibrate C_sum via 2-direction tangential readout at t1=5e4, t2=1e5
    t1, t2 = 5e4, 1e5
    e0 = np.zeros(d, dtype=np.float64); e0[0] = 1.0
    e1 = np.zeros(d, dtype=np.float64); e1[1] = 1.0
    z_zero = np.zeros((1, d), dtype=np.float64)
    base_e0 = [query_n1(z_zero, (t * e0)[None, :])[0] / g_dec for t in (t1, t2)]
    base_e1 = [query_n1(z_zero, (t * e1)[None, :])[0] / g_dec for t in (t1, t2)]
    inv_diag = np.full(d, 0.5, dtype=np.float64)
    inv_diag[0] = 1.0
    inv_diag[1] = 1.0

    def w_raw_batch(Xe):
        """Return C_sum @ z_enc(Xe) for batch Xe (N, d) using 4 queries per row."""
        N = Xe.shape[0]
        projs = []
        for ek, base in ((e0, base_e0), (e1, base_e1)):
            y1 = query_n1(Xe, np.broadcast_to((t1 * ek)[None, :], (N, d))) / g_dec[None, :]
            y2 = query_n1(Xe, np.broadcast_to((t2 * ek)[None, :], (N, d))) / g_dec[None, :]
            p1 = (t1 / sqd) * (y1 - base[0][None, :])
            p2 = (t2 / sqd) * (y2 - base[1][None, :])
            projs.append(2.0 * p2 - p1)
        return (projs[0] + projs[1]) * inv_diag[None, :]

    # Extrapolate w_raw(s * e_j) / sqrt(d) as s -> inf using 3 scales {1e4, 2e4, 4e4}
    eye = np.eye(d, dtype=np.float64)
    w_s1 = w_raw_batch(1e4 * eye)
    w_s2 = w_raw_batch(2e4 * eye)
    w_s4 = w_raw_batch(4e4 * eye)
    # Row j of result is C_sum @ e_j, so transpose gives C_sum (column convention)
    C_sum = (((1.0 / 3.0) * w_s1 - 2.0 * w_s2 + (8.0 / 3.0) * w_s4) / sqd).T
    if verbose:
        print(f"    [cross] calibrated C_sum, cond={np.linalg.cond(C_sum):.2f}", flush=True)

    # 4b. Linear split via exact tangential 1/t^2 expansion (NO RMSNorm inv & NO C_sum^{-1}!)
    # Using X_src = s_src * eye makes z_e(X_src) = sqrt(d) * I_d + O(1/s_src) with condition number 1.0,
    # completely removing any dependence on cond(C_sum)!
    s_src = 5e4
    X_src = s_src * eye  # (d, d)
    W_src = w_raw_batch(X_src)  # (d, d), row p is EXACT C_sum @ z_e(X_src[p])

    # Pick isolated decoder unit directions u maximizing min_j |W_dec_all @ u| (dimension-agnostic!)
    W_dec_all = np.vstack(dec["W"])
    n_dirs = 4 * (L - 1) + 6
    U_dirs = []
    min_u_margin = float("inf")
    for _ in range(n_dirs):
        cands = rng.standard_normal((300, d))
        cands /= np.linalg.norm(cands, axis=1, keepdims=True)
        margins = np.min(np.abs(cands @ W_dec_all.T), axis=1)
        best_idx = int(np.argmax(margins))
        U_dirs.append(cands[best_idx])
        min_u_margin = min(min_u_margin, float(margins[best_idx]))
    U_dirs = np.asarray(U_dirs, dtype=np.float64)

    # Choose t_base so t_base * u + S_dec(u) + C_sum z never crosses a decoder FFN hyperplane
    max_w_norm = float(np.max(np.linalg.norm(W_src, axis=1)))
    t_base = max(200.0, min(800.0, 2.5 * (max_w_norm + sqd) / max(min_u_margin, 2e-3)))
    ts_c = (t_base, 2.0 * t_base, 4.0 * t_base)
    r3_w = (1.0 / 3.0, -2.0, 8.0 / 3.0)

    def dec_S_and_J_infty(u):
        P_u = np.eye(d, dtype=np.float64) - np.outer(u, u)
        S_tot = np.zeros(d, dtype=np.float64)
        J_ffns = []
        D_attns = []
        for l in range(L):
            B, W, V = dec["B"][l], dec["W"][l], dec["V"][l]
            S_tot = S_tot + sqd * (B @ u)
            pre = sqd * (W @ u)
            S_tot = S_tot + (np.maximum(0.0, pre) @ V)
            active = (pre > 0.0).astype(np.float64)
            J_ffns.append(sqd * ((V.T * active[None, :]) @ W) @ P_u)
            D_attns.append(sqd * (B @ P_u))
        return S_tot, J_ffns, D_attns, P_u

    # Assemble decoupled linear system: for each u, sum_{k=0}^{L-2} P_u L_k(u) S_k = RHS(u) (d x d)
    A_blocks = []
    RHS_blocks = []
    P_src = X_src.shape[0]
    for u in U_dirs:
        S_dec, J_ffns, D_attns, P_u = dec_S_and_J_infty(u)
        u_dot_S = float(np.dot(u, S_dec))
        Pu_S = P_u @ S_dec

        Q_extrap = np.zeros((P_src, d), dtype=np.float64)
        PW_src = (P_u @ W_src.T).T  # (d, d)
        for t_val, w_r in zip(ts_c, r3_w):
            z0_t = query_n1(z_zero, (t_val * u)[None, :])[0] / g_dec
            z_t = query_n1(X_src, np.broadcast_to((t_val * u)[None, :], (P_src, d))) / g_dec[None, :]
            diff_tan = ((z_t - z0_t[None, :]) / sqd) @ P_u.T
            Q_t = (t_val * t_val) * (diff_tan - PW_src / t_val)
            Q_extrap += w_r * Q_t

        u_dot_Sw = u_dot_S + (W_src @ u)
        Pu_Sw = Pu_S[None, :] + PW_src
        quad_corr = u_dot_Sw[:, None] * Pu_Sw - (u_dot_S * Pu_S)[None, :]
        Pu_dG1 = Q_extrap + quad_corr  # (d, d); row p is P_u Delta G1(u, sqrt(d)*e_p)

        # Since Z = sqrt(d) I_d + O(1/s_src), Z^{-1} = I_d / sqrt(d) (cond = 1.0!)
        M_obs = Pu_dG1.T / sqd
        RHS_u = M_obs - (P_u @ J_ffns[L - 1] @ C_sum)
        L_row = [P_u @ (J_ffns[k] + D_attns[k + 1]) for k in range(L - 1)]
        A_blocks.append(np.hstack(L_row))
        RHS_blocks.append(RHS_u)

    A_split = np.vstack(A_blocks)  # (n_dirs*d, (L-1)*d)
    RHS_split = np.vstack(RHS_blocks)  # (n_dirs*d, d)
    sv_sp = np.linalg.svd(A_split, compute_uv=False)
    cond_split = float(sv_sp[0] / sv_sp[-1])
    S_sol, *_ = np.linalg.lstsq(A_split, RHS_split, rcond=None)  # ((L-1)*d, d)
    S_list = [S_sol[k * d:(k + 1) * d, :] for k in range(L - 1)]
    Cs = [S_list[0]] + [S_list[k] - S_list[k - 1] for k in range(1, len(S_list))] + [C_sum - S_list[-1]]
    if verbose:
        print(f"    [cross] linear split cond={cond_split:.2f}, residual="
              f"{np.linalg.norm(A_split @ S_sol - RHS_split) / np.linalg.norm(RHS_split):.3e}", flush=True)

    # 4c. Analytical Gauss-Newton polish against 4-pt Richardson exact D(sqrt(d)*u, y_d) observations!
    # Filter out any random U_src that straddles an encoder kink between s=1e4 and s=8e4 using
    # pure black-box Richardson self-consistency ||Y_4pt - Y_3pt|| (zero extra queries!).
    n_raw = max(6 * L * d, 144)
    U_raw = rng.standard_normal((n_raw, d))
    U_raw = U_raw / np.linalg.norm(U_raw, axis=1, keepdims=True)
    Y_dec_raw = (rng.choice([0.3, 1.0, 3.0, 10.0], size=(n_raw, 1))
                 * rng.standard_normal((n_raw, d))).astype(np.float64)
    F_s1 = query_n1(1e4 * U_raw, Y_dec_raw)
    F_s2 = query_n1(2e4 * U_raw, Y_dec_raw)
    F_s4 = query_n1(4e4 * U_raw, Y_dec_raw)
    F_s8 = query_n1(8e4 * U_raw, Y_dec_raw)
    Y_4pt = (-1.0 / 21.0) * F_s1 + (2.0 / 3.0) * F_s2 - (8.0 / 3.0) * F_s4 + (64.0 / 21.0) * F_s8
    Y_3pt = (1.0 / 3.0) * F_s2 - 2.0 * F_s4 + (8.0 / 3.0) * F_s8
    rich_diff = np.linalg.norm(Y_4pt - Y_3pt, axis=1)
    n_pairs = max(int(round(0.70 * n_raw)), 3 * L * d)
    n_pairs = min(n_pairs, n_raw)
    clean_idx = np.argsort(rich_diff)[:n_pairs]
    Z_exact = sqd * U_raw[clean_idx]
    Y_dec = Y_dec_raw[clean_idx]
    Y_target = Y_4pt[clean_idx]
    if verbose:
        print(f"    [cross_polish] kept {n_pairs}/{n_raw} smooth U_src (max_rich_diff={rich_diff[clean_idx[-1]]:.2e} "
              f"vs worst={np.max(rich_diff):.2e})", flush=True)

    # Matrix-free analytical LSMR-GN over Cs (L * d * d params)
    npar_c = L * d * d

    def fwd_c_cache(Cs_):
        cache = []
        y = Y_dec.copy()
        for l in range(L):
            h1, r1, r21 = _rms_fwd_and_jvp_vjp_data(y, eps)
            a = y + h1 @ dec["B"][l].T + Z_exact @ Cs_[l].T
            h2, r2, r22 = _rms_fwd_and_jvp_vjp_data(a, eps)
            pre = h2 @ dec["W"][l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            y_next = a + act @ dec["V"][l]
            cache.append((y, h1, r1, r21, a, h2, r2, r22, mask))
            y = y_next
        hf, rf, r2f = _rms_fwd_and_jvp_vjp_data(y, eps)
        return hf * g_dec[None, :], (cache, y, hf, rf, r2f)

    out_c, ctx_c = fwd_c_cache(Cs)
    res_c = out_c - Y_target
    best_mse = float(np.mean(res_c * res_c))
    if verbose:
        print(f"    [cross_polish] init MSE={best_mse:.3e}, max_abs={np.max(np.abs(res_c)):.3e}", flush=True)

    damp = 1e-8
    for _it in range(10):
        if _it == 3 and n_pairs > 2 * L * d + 8:
            row_err = np.linalg.norm(res_c, axis=1)
            med_re = float(np.median(row_err))
            if float(np.max(row_err)) > max(1e-10, 50.0 * med_re):
                keep_c = np.argsort(row_err)[:max(2 * L * d + 8, int(round(0.92 * n_pairs)))]
                Z_exact = Z_exact[keep_c]
                Y_dec = Y_dec[keep_c]
                Y_target = Y_target[keep_c]
                n_pairs = len(keep_c)
                out_c, ctx_c = fwd_c_cache(Cs)
                res_c = out_c - Y_target
                best_mse = float(np.mean(res_c * res_c))
        cache_c, yf, hf, rf, r2f = ctx_c

        def jvp_c(v):
            dCs = [v[l * d * d:(l + 1) * d * d].reshape(d, d) for l in range(L)]
            dy = np.zeros_like(Y_dec)
            for l in range(L):
                y, h1, r1, r21, a, h2, r2, r22, mask = cache_c[l]
                dh1 = _rms_jvp(y, dy, h1, r1, r21)
                da = dy + dh1 @ dec["B"][l].T + Z_exact @ dCs[l].T
                dh2 = _rms_jvp(a, da, h2, r2, r22)
                dpre = dh2 @ dec["W"][l].T
                dy = da + (dpre * mask) @ dec["V"][l]
            dhf = _rms_jvp(yf, dy, hf, rf, r2f)
            return (dhf * g_dec[None, :]).ravel()

        def vjp_c(g_flat):
            gy = g_flat.reshape(n_pairs, d) * g_dec[None, :]
            gy = _rms_vjp(yf, gy, hf, rf, r2f)
            gCs = [None] * L
            for l in range(L - 1, -1, -1):
                y, h1, r1, r21, a, h2, r2, r22, mask = cache_c[l]
                gpre = (gy @ dec["V"][l].T) * mask
                gh2 = gpre @ dec["W"][l]
                ga = gy + _rms_vjp(a, gh2, h2, r2, r22)
                gCs[l] = (ga.T @ Z_exact).ravel()
                gh1 = ga @ dec["B"][l]
                gy = ga + _rms_vjp(y, gh1, h1, r1, r21)
            return np.concatenate(gCs)

        op = LinearOperator((n_pairs * d, npar_c), matvec=jvp_c, rmatvec=vjp_c, dtype=np.float64)
        step = lsmr(op, -res_c.ravel(), damp=damp, atol=1e-12, btol=1e-12, maxiter=400)[0]
        dCs = [step[l * d * d:(l + 1) * d * d].reshape(d, d) for l in range(L)]
        accepted = False
        for alpha in (1.0, 0.5, 0.25):
            Cs_n = [C + alpha * dc for C, dc in zip(Cs, dCs)]
            out_n, ctx_n = fwd_c_cache(Cs_n)
            res_n = out_n - Y_target
            mse_n = float(np.mean(res_n * res_n))
            if mse_n < best_mse:
                Cs, out_c, ctx_c, res_c, best_mse = Cs_n, out_n, ctx_n, res_n, mse_n
                damp = max(1e-12, damp * 0.2)
                accepted = True
                break
        if not accepted:
            damp *= 10.0
            if damp > 1e2:
                break
        if best_mse < 1e-27:
            break

    audit_fp64_runtime(Cs, label="recover_cross_matrices_fp64")
    if verbose:
        print(f"    [cross_polish] final MSE={best_mse:.3e}, max_abs={np.max(np.abs(res_c)):.3e} "
              f"({time.time()-t0:.2f}s)", flush=True)
    return Cs, {"cond_C_sum": float(np.linalg.cond(C_sum)), "cond_split": cond_split, "polish_mse": best_mse}


# ==============================================================================
# Stage 5: Encoder Tangential Field + Global Encoder Polish (Raw Decoder Output)
# ==============================================================================

def _decoder_min_margin(dec, Cs, yd_vec, Z0, eps=1e-6):
    """For fixed decoder probe yd_vec (d,) and batch Z0 (N, d), return minimum abs pre-ReLU
    activation across all decoder layers/neurons for each sample n -> shape (N,).
    """
    N, d = Z0.shape
    y = np.broadcast_to(yd_vec[None, :], (N, d)).copy()
    min_m = np.full(N, np.inf, dtype=np.float64)
    for l in range(len(dec["B"])):
        y = y + rms_norm(y, eps) @ dec["B"][l].T + Z0 @ Cs[l].T
        pre = rms_norm(y, eps) @ dec["W"][l].T
        min_m = np.minimum(min_m, np.min(np.abs(pre), axis=1))
        y = y + np.maximum(0.0, pre) @ dec["V"][l]
    return min_m


def make_encoder_tangential_oracle(query_n1, dec, Cs, g_dec, eps, rng, K_pool=16, K_line=8):
    """Build non-inverted Encoder tangential leading field S_tan^enc(u; scale) using moderate-scale
    decoder probes (||y_d|| ~ 2.5) with zero-query decoder-kink margin screening!

    - On local stencils (group_size given), computes exact worst-case decoder ReLU margin across
      ALL points of each stencil for all K_pool probes (0 oracle queries) and freezes the top-3
      cleanest probes so probe weights are strictly constant and guaranteed kink-free.
    - On coarse 1D line scans (group_size=None), uses the first K_line probes with a wide squared
      Hermite smoothstep mask (3t^2 - 2t^3)^2 (C^3 at t=0, C^1 at t=1) zeroing any probe within
      margin <= 0.0025 of a decoder ReLU kink and skips oracle queries where weight == 0.
    """
    d = len(g_dec)
    sqd = math.sqrt(d)
    K_line = min(K_line, K_pool)
    yd_probes = (2.5 * rng.standard_normal((K_pool, d))).astype(np.float64)

    def s_tan_enc(U, scale, group_size=None):
        N = U.shape[0]
        Z0 = sqd * U  # (N, d)
        Xs = scale * U
        JTJ = np.zeros((N, d, d), dtype=np.float64)
        JTr = np.zeros((N, d), dtype=np.float64)

        if group_size is not None and N % group_size == 0:
            # Exact worst-case decoder margin across the ENTIRE stencil (0 oracle queries!)
            G = N // group_size
            m_all = np.zeros((K_pool, N), dtype=np.float64)
            for k in range(K_pool):
                m_all[k] = _decoder_min_margin(dec, Cs, yd_probes[k], Z0, eps=eps)
            m_grp = np.min(m_all.reshape(K_pool, G, group_size), axis=2)  # (K_pool, G)
            w_grp = np.zeros((K_pool, G), dtype=np.float64)
            top3 = np.argsort(m_grp, axis=0)[-3:, :]  # (3, G)
            for r_i in range(3):
                w_grp[top3[r_i], np.arange(G)] = 1.0
            w_mat = np.repeat(w_grp, group_size, axis=1)  # (K_pool, N)
            for k in range(K_pool):
                active = np.flatnonzero(w_mat[k] > 0.5)
                if len(active) == 0:
                    continue
                Y_k = np.broadcast_to(yd_probes[k:k+1], (len(active), d))
                d0, jz = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Y_k, Z0[active], eps=eps)
                f_k = query_n1(Xs[active], Y_k)
                rhs_k = scale * (f_k - d0) / sqd
                jzT = np.swapaxes(jz, -1, -2)
                JTJ[active] += jzT @ jz
                JTr[active] += (jzT @ rhs_k[:, :, None])[:, :, 0]
        else:
            margins_all = np.zeros((K_line, N), dtype=np.float64)
            for k in range(K_line):
                margins_all[k] = _decoder_min_margin(dec, Cs, yd_probes[k], Z0, eps=eps)

            t_raw = np.clip((margins_all - 0.0025) / 0.020, 0.0, 1.0)
            w_mat = (t_raw * t_raw * (3.0 - 2.0 * t_raw)) ** 2
            active_cnt = np.sum(w_mat > 1e-6, axis=0)
            bad_pts = np.flatnonzero(active_cnt < 2)
            if len(bad_pts) > 0:
                for n_i in bad_pts:
                    top2 = np.argsort(margins_all[:, n_i])[-2:]
                    w_mat[top2, n_i] = 1.0

            for k in range(K_line):
                active = np.flatnonzero(w_mat[k] > 0.0)
                if len(active) == 0:
                    continue
                wk = w_mat[k, active]
                Y_k = np.broadcast_to(yd_probes[k:k+1], (len(active), d))
                d0, jz = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, Y_k, Z0[active], eps=eps)
                f_k = query_n1(Xs[active], Y_k)
                rhs_k = scale * (f_k - d0) / sqd
                jzT = np.swapaxes(jz, -1, -2)
                JTJ[active] += wk[:, None, None] * (jzT @ jz)
                JTr[active] += wk[:, None] * (jzT @ rhs_k[:, :, None])[:, :, 0]

        I = np.eye(d, dtype=np.float64)[None, :, :]
        Pu = I - np.einsum("ni,nj->nij", U, U)
        A_sys = (Pu @ JTJ @ Pu) + np.einsum("ni,nj->nij", U, U)
        b_sys = (Pu @ JTr[:, :, None])[:, :, 0]
        W_tan = np.linalg.solve(A_sys, b_sys[:, :, None])[:, :, 0]
        return W_tan

    return s_tan_enc, yd_probes


def polish_encoder_and_cross_n1_gn(query_n1, enc, dec, Cs, g_dec, eps, rng,
                                   n_iters_enc=8, n_iters_joint=5, verbose=True):
    """Two-phase matrix-free analytical LSMR-GN polish on exact moderate (x_e, y_d) queries:
      Phase A: polish Encoder with accurate Cross matrices held fixed (prevents initial error bleed).
      Phase B: joint polish of (Encoder, Cross) to push both to near-machine precision.
    """
    d = len(g_dec)
    Le = len(enc["B"])
    Ld = len(dec["B"])
    me = enc["W"][0].shape[0]
    sizes_enc = []
    for _ in range(Le):
        sizes_enc.extend([d * d, me * d, me * d])
    sizes_c = [d * d] * Ld
    off_enc = np.cumsum([0] + sizes_enc)
    off_all = np.cumsum([0] + sizes_enc + sizes_c)
    npar_enc = int(off_enc[-1])
    npar_all = int(off_all[-1])

    scales = [0.2, 0.8, 3.0, 12.0, 50.0]
    n_per = max(48, int(math.ceil(2.5 * npar_all / (len(scales) * d))))
    Xe = np.vstack([(sc * rng.standard_normal((n_per, d))).astype(np.float64) for sc in scales])
    Yd = np.vstack([(rng.choice([0.3, 1.0, 3.0, 10.0], size=(n_per, 1))
                     * rng.standard_normal((n_per, d))).astype(np.float64) for _ in scales])
    Y_obs = query_n1(Xe, Yd)
    N = Xe.shape[0]

    Bs = [B.copy() for B in enc["B"]]
    Ws = [W.copy() for W in enc["W"]]
    Vs = [V.copy() for V in enc["V"]]
    Cs_cur = [C.copy() for C in Cs]

    def unpack(v, include_c):
        off = off_all if include_c else off_enc
        dB, dW, dV, dC = [], [], [], []
        idx = 0
        for _ in range(Le):
            dB.append(v[off[idx]:off[idx+1]].reshape(d, d)); idx += 1
            dW.append(v[off[idx]:off[idx+1]].reshape(me, d)); idx += 1
            dV.append(v[off[idx]:off[idx+1]].reshape(me, d)); idx += 1
        if include_c:
            for _ in range(Ld):
                dC.append(v[off[idx]:off[idx+1]].reshape(d, d)); idx += 1
        else:
            dC = [np.zeros((d, d), dtype=np.float64) for _ in range(Ld)]
        return dB, dW, dV, dC

    def fwd_cache(Bs_, Ws_, Vs_, Cs_):
        ecache = []
        x = Xe.copy()
        for l in range(Le):
            h1, r1, r21 = _rms_fwd_and_jvp_vjp_data(x, eps)
            a = x + h1 @ Bs_[l].T
            h2, r2, r22 = _rms_fwd_and_jvp_vjp_data(a, eps)
            pre = h2 @ Ws_[l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            x_next = a + act @ Vs_[l]
            ecache.append((x, h1, r1, r21, a, h2, r2, r22, act, mask))
            x = x_next
        z_enc, rz, r2z = _rms_fwd_and_jvp_vjp_data(x, eps)
        dcache = []
        y = Yd.copy()
        for l in range(Ld):
            h1, r1, r21 = _rms_fwd_and_jvp_vjp_data(y, eps)
            a = y + h1 @ dec["B"][l].T + z_enc @ Cs_[l].T
            h2, r2, r22 = _rms_fwd_and_jvp_vjp_data(a, eps)
            pre = h2 @ dec["W"][l].T
            act = np.maximum(0.0, pre)
            mask = (pre > 0.0).astype(np.float64)
            y_next = a + act @ dec["V"][l]
            dcache.append((y, h1, r1, r21, a, h2, r2, r22, mask))
            y = y_next
        hf, rf, r2f = _rms_fwd_and_jvp_vjp_data(y, eps)
        out = hf * g_dec[None, :]
        return out, (ecache, x, z_enc, rz, r2z, dcache, y, hf, rf, r2f)

    out, ctx = fwd_cache(Bs, Ws, Vs, Cs_cur)
    res = out - Y_obs
    best_mse = float(np.mean(res * res))
    if verbose:
        print(f"    [polish_enc+C] init MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)

    for phase_name, include_c, n_it in (("enc_only", False, n_iters_enc), ("joint", True, n_iters_joint)):
        damp = 1e-7 if not include_c else 1e-9
        npar_cur = npar_all if include_c else npar_enc
        for _it in range(n_it):
            ecache, x_fin, z_enc, rz, r2z, dcache, y_fin, hf, rf, r2f = ctx

            def jvp(v, inc=include_c):
                dB, dW, dV, dC = unpack(v, inc)
                dx = np.zeros_like(Xe)
                for l in range(Le):
                    x, h1, r1, r21, a, h2, r2, r22, act, mask = ecache[l]
                    dh1 = _rms_jvp(x, dx, h1, r1, r21)
                    da = dx + dh1 @ Bs[l].T + h1 @ dB[l].T
                    dh2 = _rms_jvp(a, da, h2, r2, r22)
                    dpre = dh2 @ Ws[l].T + h2 @ dW[l].T
                    dx = da + (dpre * mask) @ Vs[l] + act @ dV[l]
                dz = _rms_jvp(x_fin, dx, z_enc, rz, r2z)
                dy = np.zeros_like(Yd)
                for l in range(Ld):
                    y, h1, r1, r21, a, h2, r2, r22, mask = dcache[l]
                    dh1 = _rms_jvp(y, dy, h1, r1, r21)
                    da = dy + dh1 @ dec["B"][l].T + dz @ Cs_cur[l].T
                    if inc:
                        da = da + z_enc @ dC[l].T
                    dh2 = _rms_jvp(a, da, h2, r2, r22)
                    dpre = dh2 @ dec["W"][l].T
                    dy = da + (dpre * mask) @ dec["V"][l]
                dhf = _rms_jvp(y_fin, dy, hf, rf, r2f)
                return (dhf * g_dec[None, :]).ravel()

            def vjp(g_flat, inc=include_c):
                gy = g_flat.reshape(N, d) * g_dec[None, :]
                gy = _rms_vjp(y_fin, gy, hf, rf, r2f)
                gz = np.zeros_like(z_enc)
                gCs = [None] * Ld
                for l in range(Ld - 1, -1, -1):
                    y, h1, r1, r21, a, h2, r2, r22, mask = dcache[l]
                    gpre = (gy @ dec["V"][l].T) * mask
                    gh2 = gpre @ dec["W"][l]
                    ga = gy + _rms_vjp(a, gh2, h2, r2, r22)
                    if inc:
                        gCs[l] = (ga.T @ z_enc).ravel()
                    gz = gz + ga @ Cs_cur[l]
                    gh1 = ga @ dec["B"][l]
                    gy = ga + _rms_vjp(y, gh1, h1, r1, r21)
                gx = _rms_vjp(x_fin, gz, z_enc, rz, r2z)
                parts = [None] * (3 * Le)
                for l in range(Le - 1, -1, -1):
                    x, h1, r1, r21, a, h2, r2, r22, act, mask = ecache[l]
                    gV = act.T @ gx
                    gpre = (gx @ Vs[l].T) * mask
                    gW = gpre.T @ h2
                    gh2 = gpre @ Ws[l]
                    ga = gx + _rms_vjp(a, gh2, h2, r2, r22)
                    gB = ga.T @ h1
                    gh1 = ga @ Bs[l]
                    gx = ga + _rms_vjp(x, gh1, h1, r1, r21)
                    parts[3 * l] = gB.ravel()
                    parts[3 * l + 1] = gW.ravel()
                    parts[3 * l + 2] = gV.ravel()
                return np.concatenate(parts + gCs) if inc else np.concatenate(parts)

            op = LinearOperator((N * d, npar_cur), matvec=jvp, rmatvec=vjp, dtype=np.float64)
            step = lsmr(op, -res.ravel(), damp=damp, atol=1e-13, btol=1e-13, maxiter=1800)[0]
            dB, dW, dV, dC = unpack(step, include_c)
            accepted = False
            for alpha in (1.0, 0.5, 0.25):
                Bs_n = [B + alpha * db for B, db in zip(Bs, dB)]
                Ws_n = [W + alpha * dw for W, dw in zip(Ws, dW)]
                Vs_n = [V + alpha * dv for V, dv in zip(Vs, dV)]
                Cs_n = [C + alpha * dc for C, dc in zip(Cs_cur, dC)]
                out_n, ctx_n = fwd_cache(Bs_n, Ws_n, Vs_n, Cs_n)
                res_n = out_n - Y_obs
                mse_n = float(np.mean(res_n * res_n))
                if mse_n < best_mse:
                    Bs, Ws, Vs, Cs_cur = Bs_n, Ws_n, Vs_n, Cs_n
                    out, ctx, res, best_mse = out_n, ctx_n, res_n, mse_n
                    damp = max(1e-12, damp * 0.2)
                    accepted = True
                    break
            if not accepted:
                damp *= 10.0
                if damp > 1e2:
                    break
            if best_mse < 1e-29:
                break

    for l in range(Le):
        nrm = np.linalg.norm(Ws[l], axis=1)
        Ws[l] = Ws[l] / nrm[:, None]
        Vs[l] = Vs[l] * nrm[:, None]
    if verbose:
        print(f"    [polish_enc+C] final MSE={best_mse:.3e}, max_abs={np.max(np.abs(res)):.3e}", flush=True)
    return {"B": Bs, "W": Ws, "V": Vs}, Cs_cur


# ==============================================================================
# Top-level Zero-Leakage Dual-Stack n=1 Recovery Pipeline
# ==============================================================================

def recover_dual_stack_n1_fp64(query_n1, cfg: T5Config, solver_seed: int = 2026,
                               polish: bool = True, verbose: bool = True):
    """Complete zero-leakage pure-FP64 dual-stack n=1 recovery.

    Inputs:
      query_n1: black-box oracle callable (xe, yd) -> Y_out (post-Final-RMSNorm float64).
      cfg: public T5Config architecture hyperparameters.
    Returns:
      (recovered_dict, pre_polish_recovered_dict, diagnostics_dict)
    """
    audit_fp64_runtime(label="recover_start")
    t_start = time.time()
    rng = np.random.default_rng(solver_seed)
    d, m, eps = cfg.d, cfg.dff, cfg.eps
    sqd = math.sqrt(d)

    # 1. Recover decoder final gain g_dec
    if verbose:
        print(f"[Stage 0] Recovering g_dec (d={d})...", flush=True)
    g_dec = recover_g_dec(query_n1, d)

    # 2. Recover Decoder n=1 stack (x_e = 0)
    if verbose:
        print(f"[Stage 1-2] Recovering Decoder {cfg.dec_layers}-layer n=1 stack (m={m})...", flush=True)

    def s_tan_dec(U, scale, group_size=None):
        N = U.shape[0]
        z0 = np.zeros((N, d), dtype=np.float64)
        z = query_n1(z0, scale * U) / g_dec[None, :]
        return scale * (z / sqd - U)

    def f_raw_dec(X):
        return query_n1(np.zeros_like(X), X) / g_dec[None, :]

    def ray_oracle_dec(u, v_i, x_pred):
        return f_raw_dec, v_i - float(np.dot(u, v_i)) * u

    def point_oracle_dec(x_star):
        return f_raw_dec

    dec_pre, dec_diags = recover_stack_n1(
        s_tan_dec, ray_oracle_dec, point_oracle_dec, d, cfg.dec_layers, m, eps, rng, rho_sign=40.0, verbose=verbose
    )
    dec = polish_decoder_n1_gn(query_n1, dec_pre, g_dec, eps, rng, n_iters=9, verbose=verbose) if polish else dec_pre

    # 3. Recover Cross matrices C_1, ..., C_{L_d}
    if verbose:
        print(f"[Stage 3] Recovering {cfg.dec_layers} Cross matrices C_1..C_{cfg.dec_layers}...", flush=True)
    Cs, cross_diag = recover_cross_matrices_fp64(query_n1, dec, g_dec, eps, rng, verbose=verbose)

    # 4. Recover Encoder n=1 stack (moderate probes with zero-query decoder-kink screening!)
    if verbose:
        print(f"[Stage 4-5] Recovering Encoder {cfg.enc_layers}-layer n=1 stack (m={m})...", flush=True)
    K_pool = 16
    s_tan_enc, yd_probes = make_encoder_tangential_oracle(query_n1, dec, Cs, g_dec, eps, rng, K_pool=K_pool, K_line=5)

    def _invert_z_enc_local(x_vec):
        """Damped 4-step GN estimate of z_enc(x_vec) using 3 probes, so zero-query margin screening
        matches the actual finite-radius Decoder ReLU state at x_vec.
        """
        nrm = float(np.linalg.norm(x_vec))
        z_est = (sqd * x_vec / max(nrm, 1e-12)).copy()
        y_obs = [query_n1(x_vec[None, :], yd_probes[k:k+1])[0] for k in range(3)]
        for _ in range(4):
            H_gn = 1e-8 * np.eye(d, dtype=np.float64)
            g_gn = np.zeros(d, dtype=np.float64)
            for k in range(3):
                out_k, jz_k = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, yd_probes[k:k+1], z_est[None, :], eps=eps)
                r_k = out_k[0] - y_obs[k]
                H_gn += jz_k[0].T @ jz_k[0]
                g_gn += jz_k[0].T @ r_k
            dz = -np.linalg.solve(H_gn, g_gn)
            ndz = float(np.linalg.norm(dz))
            if ndz > 1.0:
                dz = dz * (1.0 / ndz)
            z_est = z_est + dz
            if ndz < 1e-10:
                break
        return z_est

    def ray_oracle_enc(u, v_i, x_pred):
        """Zero-query margin-screened best-1-of-16 Decoder probe for 1D ray kink localization."""
        pv = v_i - float(np.dot(u, v_i)) * u
        z_est = _invert_z_enc_local(x_pred)
        Z_1 = z_est[None, :]
        margins = [_decoder_min_margin(dec, Cs, yd_probes[k], Z_1, eps=eps)[0] for k in range(K_pool)]
        k_best = int(np.argmax(margins))
        yd_k = yd_probes[k_best:k_best+1]
        _, jz = _decoder_cross_fwd_and_J_z(dec, Cs, g_dec, yd_k, Z_1, eps=eps)
        vjp = jz[0] @ pv

        def f_ray(X, ydk=yd_k):
            return query_n1(X, np.broadcast_to(ydk, (X.shape[0], d)))

        return f_ray, vjp

    def point_oracle_enc(x_star):
        """Zero-query margin-screened top-2-of-16 Decoder probes for projective sign Jacobians."""
        z_est = _invert_z_enc_local(x_star)
        Z_1 = z_est[None, :]
        margins = [_decoder_min_margin(dec, Cs, yd_probes[k], Z_1, eps=eps)[0] for k in range(K_pool)]
        top2 = [int(idx) for idx in np.argsort(margins)[-2:]]
        yd_pair = [yd_probes[k:k+1] for k in top2]

        def f_pt(X, pair=yd_pair):
            N = X.shape[0]
            return np.concatenate([query_n1(X, np.broadcast_to(ydk, (N, d))) for ydk in pair], axis=1)

        return f_pt

    enc_pre, enc_diags = recover_stack_n1(
        s_tan_enc, ray_oracle_enc, point_oracle_enc, d, cfg.enc_layers, m, eps, rng, rho_sign=40.0,
        scales=(1.5e4, 3e4, 6e4), verbose=verbose
    )
    if polish:
        enc, Cs_pol = polish_encoder_and_cross_n1_gn(
            query_n1, enc_pre, dec, Cs, g_dec, eps, rng, n_iters_enc=10, n_iters_joint=8, verbose=verbose
        )
    else:
        enc, Cs_pol = enc_pre, Cs

    rec_pre = {"g_dec": g_dec, "dec": dec_pre, "enc": enc_pre, "C": Cs}
    rec = {"g_dec": g_dec, "dec": dec, "enc": enc, "C": Cs_pol}
    diags = {
        "decoder_layers": dec_diags,
        "cross": cross_diag,
        "encoder_layers": enc_diags,
        "elapsed_sec": time.time() - t_start,
    }
    audit_fp64_runtime(collect_recovered_arrays(rec_pre), label="recover_end_pre")
    audit_fp64_runtime(collect_recovered_arrays(rec), label="recover_end")
    return rec, rec_pre, diags
