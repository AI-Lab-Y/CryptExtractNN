"""Global attention recovery v2: midpoint-validated scans + consensus group matching."""
import multiprocessing as mp
import numpy as np
from scipy.optimize import linear_sum_assignment
from bert_core import scan_data, build_M_fast, lin_fit_fast, varpro_polish_fast, scan_fit_beam


def fit_scan(th, D, H, seed=0, target=1e-18, restarts=40, init_ab=None):
    rng = np.random.default_rng(seed)
    ab, Ah, Bh, cost = scan_fit_beam(th, D, H, seed=seed, target=target)
    # At a fixed base point y, a_h = w_h^T y is invariant across tangent
    # scans.  Reusing the last accepted (a_h,b_h) avoids rediscovering all
    # heads from scratch on every scan.
    if init_ab is not None:
        abp, c = varpro_polish_fast(th, D, init_ab, max_nfev=200)
        if c < cost:
            ab, cost = abp, c
    n = 0
    while cost > target and n < restarts:
        n += 1
        if n % 3 == 0:
            cand = 2.0 * rng.standard_normal((H, 2))
        else:
            cand = ab + (0.4 if n % 3 == 1 else 1.2) * rng.standard_normal((H, 2))
        abp, c = varpro_polish_fast(th, D, cand, max_nfev=200)
        if c < cost:
            ab, cost = abp, c
    M = build_M_fast(ab, np.cos(th) - 1, np.sin(th))
    Coef = lin_fit_fast(M, D)
    return ab, Coef[:H].T, Coef[H:].T, cost


def fit_group(G02_last, G01, y, H, db, R, n_z, seed=0, qtheta=48, verbose=False,
              validate=True):
    rng = np.random.default_rng(seed)
    y = y * R / np.linalg.norm(y)
    spec = {'G01': G01, 'G02_last': G02_last, 'R': R}
    if hasattr(G02_last, '__self__') and hasattr(G02_last.__self__, 'G02_batch'):
        spec['G02_batch'] = G02_last.__self__.G02_batch

    candidates = []
    best = None
    attempts = 0

    def update_consensus():
        # A low-cost one-dimensional fit can still be an alias with huge,
        # cancelling B_h coefficients.  At fixed y, genuine scans agree on
        # both A_h = MO_h y and a_h = w_h^T y.  Use a majority reference rather
        # than trusting the first accepted scan.
        nonlocal best
        for i, (abi, Ai, _, _) in enumerate(candidates):
            aligned = []
            for j, (abj, Aj, Bj, Zj) in enumerate(candidates):
                C = np.linalg.norm(Ai[:, :, None] - Aj[:, None, :], axis=0)
                r, order = linear_sum_assignment(C)
                if C[r, order].max() > 2e-5:
                    continue
                if np.abs(abj[order, 0] - abi[:, 0]).max() > 1e-4:
                    continue
                aligned.append((j, order))
            if best is None or len(aligned) > len(best):
                best = aligned

    while attempts < 5 * n_z:
        attempts += 1
        z = rng.standard_normal(db)
        z = z - (z @ y) / R**2 * y
        z = z / np.linalg.norm(z)
        th, D = scan_data(spec, y, z, qtheta)
        ab, Ah, Bh, cost = fit_scan(th, D, H, seed=seed * 1000 + attempts)
        if cost > 1e-16:
            if verbose:
                print(f"  scan {attempts}: rejected cost {cost:.2e}", flush=True)
            continue
        if validate:
            thv = th + np.pi / qtheta
            _, Dv = scan_data(spec, y, z, th=thv)
            Mv = build_M_fast(ab, np.cos(thv) - 1, np.sin(thv))
            Pv = Mv @ np.concatenate([Ah.T, Bh.T], axis=0)
            verr = np.linalg.norm(Pv - Dv) / max(np.linalg.norm(Dv), 1e-12)
            if verr > 1e-7:
                if verbose:
                    print(f"  scan {attempts}: validation failed {verr:.2e}", flush=True)
                continue
        candidates.append((ab, Ah, Bh, R * z))
        if len(candidates) >= n_z:
            update_consensus()
            if len(best) >= n_z:
                break
    if len(candidates) >= db - 1:
        update_consensus()
    if best is None or len(best) < db - 1:
        return None
    if verbose:
        print(f"  group consensus {len(best)}/{len(candidates)} scans", flush=True)

    abs_list, As, Bs, Zs = [], [], [], []
    for j, order in best:
        ab, Ah, Bh, Z = candidates[j]
        abs_list.append(ab[order])
        As.append(Ah[:, order])
        Bs.append(Bh[:, order])
        Zs.append(Z)

    Ws, MOs = [], []
    Ymat = np.stack([y] + Zs, axis=1)
    for h in range(H):
        rhs = np.array([abs_list[k][h, 0] for k in range(len(abs_list))] +
                       [abs_list[k][h, 1] for k in range(len(abs_list))])
        Design = np.concatenate([np.tile(y[:, None], (1, len(abs_list))),
                                 np.stack(Zs, axis=1)], axis=1).T
        w = np.linalg.lstsq(Design, rhs, rcond=None)[0]
        Ws.append(w)
        rhsM = np.stack([As[0][:, h]] + [Bs[k][:, h] for k in range(len(Bs))], axis=1)
        MOs.append(rhsM @ np.linalg.pinv(Ymat))
    return np.array(Ws), np.stack(MOs, axis=0), len(abs_list)


def _fit_group_task(task):
    g, G02_last, G01, y, H, db, R, n_z, seed = task
    res = fit_group(G02_last, G01, y, H, db, R, n_z=n_z,
                    seed=seed, verbose=False)
    return g, res


def match_MO(ref, MOs, tol=5e-5):
    C = np.linalg.norm(ref[:, None] - MOs[None, :], axis=(2, 3))
    r, c = linear_sum_assignment(C)
    if C[r, c].max() > tol:
        return None, C[r, c].max()
    return c, C[r, c].max()


def recover_attention(G02_last, G01, d, db, H, R, seed=0, n_want=None,
                      max_groups=40, verbose=True, n_jobs=1):
    rng = np.random.default_rng(seed)
    if n_want is None:
        n_want = db + 4
    ys = []
    for g in range(max_groups):
        y = rng.standard_normal(db)
        ys.append(y * R / np.linalg.norm(y))
    raw = []

    def collect(g, res):
        if res is None:
            if verbose:
                print(f"group {g}: failed", flush=True)
            return False
        Ws, MOs, ns = res
        raw.append((ys[g], Ws, MOs))
        if verbose:
            print(f"group {g}: collected ({ns} scans), total {len(raw)}", flush=True)
        return len(raw) >= n_want

    if n_jobs <= 1:
        for g in range(max_groups):
            res = fit_group(G02_last, G01, ys[g], H, db, R, n_z=db + 2,
                            seed=seed * 100 + g, verbose=verbose)
            if collect(g, res):
                break
    else:
        ctx = mp.get_context('fork')
        with ctx.Pool(processes=n_jobs) as pool:
            for g0 in range(0, max_groups, n_jobs):
                tasks = [(g, G02_last, G01, ys[g], H, db, R, db + 2,
                          seed * 100 + g)
                         for g in range(g0, min(g0 + n_jobs, max_groups))]
                results = pool.map(_fit_group_task, tasks)
                done = False
                for g, res in results:
                    if collect(g, res):
                        done = True
                        break
                if done:
                    break

    if not raw:
        raise RuntimeError('Attention recovery produced no valid reference groups.')
    # Consensus across base points: pick the reference with most close matches.
    best = None
    for i in range(len(raw)):
        aligned = []
        for j in range(len(raw)):
            if i == j:
                aligned.append((j, np.arange(H)))
                continue
            c, err = match_MO(raw[i][2], raw[j][2])
            if c is not None:
                aligned.append((j, c))
        if best is None or len(aligned) > len(best):
            best = aligned
    if verbose:
        print(f"consensus: {len(best)}/{len(raw)} groups", flush=True)
    groups = [(raw[j][0], raw[j][1][c], raw[j][2][c]) for j, c in best]
    Ms, Us, err = solve_Mu(groups, db)
    MOs = np.mean(np.stack([g[2] for g in groups], axis=0), axis=0)
    if verbose:
        print(f"solve Mu residual {err:.2e}", flush=True)
    return dict(MOs=MOs, Mh=Ms, uh=Us, n_groups=len(groups), mu_err=err)


def solve_Mu(groups, db):
    H = groups[0][1].shape[0]
    Ms, Us = [], []
    maxres = 0.0
    for h in range(H):
        Arows, brows = [], []
        for y, Ws, MOs in groups:
            Arows.append(np.concatenate([np.kron(np.eye(db), y[None, :]), np.eye(db)], axis=1))
            brows.append(Ws[h])
        A = np.concatenate(Arows, axis=0)
        b = np.concatenate(brows, axis=0)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        res = np.linalg.norm(A @ sol - b) / np.linalg.norm(b)
        maxres = max(maxres, res)
        Ms.append(sol[:db * db].reshape(db, db).T)
        Us.append(sol[db * db:])
    return Ms, Us, maxres
