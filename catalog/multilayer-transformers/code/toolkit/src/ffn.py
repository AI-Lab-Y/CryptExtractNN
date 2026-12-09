"""Paper-only reconstruction of Section 4 (no appendix or reference code).

Public entry point: recover_ffn(g0, d, m, seed=0, *, k=3, config=None).
g0 accepts an array of shape (d,n) and returns the same shape. Every query
here is single-token: n=1. The optional config['g0_mp'] has the same
interface, accepts mpmath numbers, and must expose raw G0 values only.
config['g0_batch'] may batch independent raw G0 queries as (batch,d,1);
it must preserve the same raw-oracle/radial route as g0.
The optional cubic_estimator='chebyshev' is a documented float64 numerical
control on the same sphere chart; four_point remains the default. Combining
the Chebyshev control with g0_mp is rejected explicitly.

The implementation is deliberately diagnostic: failed V3/W4, derivative-
matching, and global-plane dimension checks stop recovery. Expected
dimensions never silently replace measured ranks.
All numerical specifications absent from the supplied main text are listed
in diagnostics['choices'] and diagnostics['missing'].
"""
from __future__ import annotations

import itertools
import math
import time
from contextlib import contextmanager
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix


class FFNRecoveryError(RuntimeError):
    pass


class FFNRecoveryCancelled(FFNRecoveryError):
    """A configured public resource limit stopped a recovery stage."""


class _DiagnosticComplete(FFNRecoveryError):
    """An explicitly requested local diagnostic ended after its measured check."""


def _exponents(k, degree):
    """Weak compositions, in the original ascending lexicographic order.

    Work and storage scale with binom(k+degree-1, degree), not (degree+1)**k.
    """
    if k < 1 or degree < 0:
        raise ValueError('exponents require k >= 1 and degree >= 0')
    def compositions(width, remaining, prefix):
        if width == 1:
            yield prefix + (remaining,)
        else:
            for value in range(remaining + 1):
                yield from compositions(width - 1, remaining - value,
                                        prefix + (value,))
    return list(compositions(k, degree, ()))


def _monomials(x, exponents):
    """Evaluate one or many directions without a direction/monomial Python loop."""
    x = np.asarray(x)
    scalar = x.ndim == 1
    points = x[None, :] if scalar else x
    powers = np.asarray(exponents, dtype=np.int64)
    out = np.ones((len(points), len(powers)), dtype=np.result_type(x, float))
    for i in range(points.shape[1]):
        out *= points[:, i, None] ** powers[None, :, i]
    return out[0] if scalar else out


def _linear_product(vectors, exponents):
    k = len(vectors[0])
    terms = {(0,) * k: 1.0}
    for vector in vectors:
        new = {}
        for a, c in terms.items():
            for i in range(k):
                b = list(a)
                b[i] += 1
                b = tuple(b)
                new[b] = new.get(b, 0.0) + c * vector[i]
        terms = new
    return np.array([terms.get(a, 0.0) for a in exponents])


def _cube_times_coordinates(vector, e3, e4):
    """Coefficients of (vector.z)^3*z_i, using the multinomial identity."""
    lookup = {a: j for j, a in enumerate(e4)}
    cubic = _monomials(vector, e3) * np.asarray([
        6 / math.prod(math.factorial(power) for power in a) for a in e3])
    out = np.zeros((len(e4), len(vector)))
    for i in range(len(vector)):
        for j, a in enumerate(e3):
            shifted = list(a)
            shifted[i] += 1
            out[lookup[tuple(shifted)], i] = cubic[j]
    return out


def _rho_basis(k, exponents):
    lookup = {a: i for i, a in enumerate(exponents)}
    out = np.zeros((len(exponents), k))
    for i in range(k):
        for j in range(k):
            a = [0] * k
            a[i] += 1
            a[j] += 2
            out[lookup[tuple(a)], i] += 1
    return out


def _derivatives(k, e3, e4):
    lookup = {a: i for i, a in enumerate(e3)}
    out = []
    for i in range(k):
        rows, columns, values = [], [], []
        for j, a in enumerate(e4):
            if a[i]:
                b = list(a)
                b[i] -= 1
                rows.append(lookup[tuple(b)])
                columns.append(j)
                values.append(a[i])
        out.append(csr_matrix((values, (rows, columns)),
                              shape=(len(e3), len(e4)), dtype=float))
    return out


class _LeastSquaresFactor:
    """One SVD reused for all right-hand sides of an unchanged design."""
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix)
        self.U, self.s, self.Vh = np.linalg.svd(self.matrix, full_matrices=False)
        cutoff = np.finfo(self.s.dtype).eps * max(self.matrix.shape)
        self.rank = int(np.sum(self.s > cutoff * (self.s[0] if len(self.s) else 0)))
        self.condition = float(self.s[0] / self.s[-1]) if len(self.s) and self.s[-1] else float('inf')

    def solve(self, values):
        r = self.rank
        return self.Vh[:r].T @ ((self.U[:, :r].T @ values) / self.s[:r, None])


class _Monitor:
    def __init__(self, cfg, diag):
        self.cfg, self.diag = cfg, diag
        self.started = time.monotonic()
        self.current_stage = 'initialization'
        diag['timings'] = []

    def check(self):
        if (self.cfg['max_runtime_seconds'] is not None and
                time.monotonic() - self.started >= self.cfg['max_runtime_seconds']):
            raise FFNRecoveryCancelled('configured max_runtime_seconds reached')
        if self.cfg['cancel_check'] is not None and self.cfg['cancel_check']():
            raise FFNRecoveryCancelled('configured cancel_check requested cancellation')

    @contextmanager
    def stage(self, name, **details):
        self.current_stage = name
        self.check()
        started = time.monotonic()
        record = {'stage': name, **details, 'start_elapsed_seconds': started-self.started}
        callback = self.cfg['progress_callback']
        if callback is not None:
            callback({**record, 'event': 'start'})
        try:
            yield record
        except BaseException:
            record['status'] = 'interrupted'
            raise
        else:
            record['status'] = 'complete'
        finally:
            record['seconds'] = time.monotonic() - started
            self.diag['timings'].append(record)
            if callback is not None:
                callback({**record, 'event': 'end', 'diagnostics': self.diag})
        self.check()


def _svd_rank(matrix, rtol, atol=0.0, full=False):
    U, s, Vh = np.linalg.svd(matrix, full_matrices=full)
    threshold = max(atol, rtol * (s[0] if len(s) else 0.0))
    rank = int(np.sum(s > threshold))
    return U, s, Vh, rank, threshold


def _rank_record(s, rank, threshold):
    return {'singular_values': s.tolist(), 'rank': rank,
            'threshold': float(threshold)}


def _relative_residual(left, right):
    return float(np.linalg.norm(left - right) /
                 max(np.linalg.norm(left), np.linalg.norm(right), 1e-300))


def _pairs(values):
    """Minimum total squared-distance perfect matching for <=10 roots."""
    n = len(values)
    if n > 10:
        remaining = list(range(n))
        pairs = []
        while remaining:
            a, b = min(itertools.combinations(remaining, 2),
                       key=lambda p: abs(values[p[0]] - values[p[1]]))
            pairs.append((a, b))
            remaining.remove(a)
            remaining.remove(b)
        return pairs
    def recurse(indices):
        if not indices:
            return 0.0, []
        i = indices[0]
        best = (float('inf'), [])
        for j in indices[1:]:
            score, rest = recurse([q for q in indices[1:] if q != j])
            score += abs(values[i] - values[j]) ** 2
            if score < best[0]:
                best = score, [(i, j)] + rest
        return best
    return recurse(list(range(n)))[1]


class _Probes:
    def __init__(self, g0, d, tau, g0_mp=None, mp_dps=70, *, g0_batch=None,
                 query_batch_size=256, monitor=None, max_g0_queries=None,
                 cubic_stencil=None, cubic_batch=None, cubic_points=4):
        self.g0, self.g0_mp, self.d = g0, g0_mp, d
        self.tau, self.mp_dps = tau, mp_dps
        self.g0_batch, self.query_batch_size = g0_batch, query_batch_size
        self.monitor, self.max_g0_queries = monitor, max_g0_queries
        self.cubic_stencil = cubic_stencil
        self.cubic_batch = cubic_batch
        self.cubic_points = cubic_points
        self.calls = 0
        self.mp_calls = 0
        self.quad_calls = 0
        self.quad_batch_calls = 0
        self.batch_calls = 0
        self.max_sphere_error = 0.0

    def _check(self, count=1):
        if self.monitor is not None:
            self.monitor.check()
        if (self.max_g0_queries is not None and
                self.calls + self.mp_calls + self.quad_calls + count > self.max_g0_queries):
            raise FFNRecoveryCancelled('configured max_g0_queries would be exceeded')

    def value(self, x):
        self._check()
        if self.cubic_batch is None:
            self.calls += 1
        else:
            self.quad_calls += 1
        x = np.asarray(x, dtype=float)
        self.max_sphere_error = max(self.max_sphere_error,
                                   abs(np.dot(x, x) - self.d))
        y = np.asarray(self.g0(x.reshape(self.d, 1)), dtype=float)
        if y.shape != (self.d, 1) or not np.all(np.isfinite(y)):
            raise FFNRecoveryError('g0 must return finite (d,1) single-token values')
        return y[:, 0]

    def values(self, points):
        """Query independent single-token points, optionally via a batch oracle."""
        points = np.asarray(points, dtype=float)
        if self.g0_batch is None:
            return np.asarray([self.value(x) for x in points])
        outputs = []
        for start in range(0, len(points), self.query_batch_size):
            chunk = points[start:start+self.query_batch_size]
            self._check(len(chunk))
            if self.cubic_batch is None:
                self.calls += len(chunk)
                self.batch_calls += 1
            else:
                self.quad_calls += len(chunk)
                self.quad_batch_calls += 1
            self.max_sphere_error = max(self.max_sphere_error,
                                       float(np.max(np.abs(np.sum(chunk*chunk, axis=1)-self.d))))
            values = np.asarray(self.g0_batch(chunk[:, :, None]), dtype=float)
            if values.shape != (len(chunk), self.d, 1) or not np.all(np.isfinite(values)):
                raise FFNRecoveryError('g0_batch must return finite (batch,d,1) raw G0 values')
            outputs.append(values[:, :, 0])
        return np.concatenate(outputs, axis=0)

    def cubics(self, anchor, directions):
        if self.cubic_batch is not None:
            # The capability builds the sphere, queries the raw network at all
            # radial nodes, and forms the cubic difference in binary128.
            # Only the final derivative observations cross to float64 here.
            directions = np.asarray(directions, dtype=np.float64)
            result = []
            block_size = max(1, self.query_batch_size//self.cubic_points)
            for start in range(0, len(directions), block_size):
                block = directions[start:start+block_size]
                self._check(self.cubic_points*len(block))
                values = np.asarray(self.cubic_batch(anchor, block, self.tau), dtype=np.float64)
                if values.shape != (len(block), self.d) or not np.all(np.isfinite(values)):
                    raise FFNRecoveryError('cubic_batch must return finite (directions,d) derivative observations')
                self.quad_calls += self.cubic_points*len(block)
                self.quad_batch_calls += 1
                result.append(values)
            return np.concatenate(result, axis=0)
        if self.cubic_stencil is not None:
            if self.g0_mp is not None:
                raise FFNRecoveryError('Chebyshev cubic extraction currently supports float64 raw queries only')
            from ffn_cubic_estimators import estimate_sphere_cubics
            return estimate_sphere_cubics(self.values, anchor, directions, self.d, self.cubic_stencil)
        if self.g0_mp is not None:
            return np.asarray([self.cubic(anchor, direction) for direction in directions])
        multipliers = np.array([-2., -1., 1., 2.])
        t = multipliers * self.tau
        factors = np.sqrt(1 - t*t/self.d)
        points = factors[None, :, None] * anchor[None, None, :] + t[None, :, None] * directions[:, None, :]
        values = self.values(points.reshape(-1, self.d)).reshape(len(directions), 4, self.d)
        return (-values[:, 0] + 2*values[:, 1] - 2*values[:, 2] + values[:, 3]) / (12*self.tau**3)

    def cubic(self, anchor, direction):
        if self.cubic_batch is not None:
            return self.cubics(anchor, np.asarray(direction)[None, :])[0]
        if self.cubic_stencil is not None:
            return self.cubics(anchor, np.asarray(direction)[None, :])[0]
        if self.g0_mp is None:
            values = []
            for multiplier in (-2, -1, 1, 2):
                self._check()
                t = multiplier * self.tau
                x = math.sqrt(1 - t*t/self.d) * anchor + t * direction
                values.append(self.value(x))
            return (-values[0] + 2*values[1] - 2*values[2] + values[3]) / (12*self.tau**3)
        import mpmath as mp
        with mp.workdps(self.mp_dps):
            a = [mp.mpf(float(v)) for v in anchor]
            z = [mp.mpf(float(v)) for v in direction]
            # Input floats encode a direction, not exact unit-length numbers.
            # Normalize in mp before applying the sphere chart.
            an = mp.sqrt(mp.fsum(v*v for v in a))
            zn = mp.sqrt(mp.fsum(v*v for v in z))
            a = [v * mp.sqrt(self.d)/an for v in a]
            z = [v/zn for v in z]
            # Match the binary128 backend: the public Python float is lifted
            # exactly, rather than reinterpreting its shortest decimal text.
            tau = mp.mpf(float(self.tau))
            values = []
            multipliers = (-4, -3, -2, -1, 1, 2, 3, 4) if self.cubic_points == 8 else (-2, -1, 1, 2)
            for multiplier in multipliers:
                self._check()
                t = multiplier * tau
                f = mp.sqrt(1-t*t/self.d)
                x = np.array([[f*a[i]+t*z[i]] for i in range(self.d)], dtype=object)
                y = np.asarray(self.g0_mp(x), dtype=object)
                self.mp_calls += 1
                if y.shape != (self.d, 1):
                    raise FFNRecoveryError('g0_mp must return (d,1) raw G0 values')
                values.append([mp.mpf(y[i,0]) for i in range(self.d)])
            if self.cubic_points == 8:
                # Integer weights keep the lower moments exactly cancelled
                # in mp arithmetic. Convert only the completed observation.
                weights = (-488, 338, -72, 7)
                return np.array([float(mp.fsum(
                    weights[j]*(values[4+j][i]-values[3-j][i]) for j in range(4)
                )/(1440*tau**3)) for i in range(self.d)])
            return np.array([float((-values[0][i] + 2*values[1][i] -
                                    2*values[2][i] + values[3][i])/(12*tau**3))
                             for i in range(self.d)])


def _measure(probes, anchor, axes, directions, design):
    factor = design if isinstance(design, _LeastSquaresFactor) else _LeastSquaresFactor(design)
    if factor.rank != factor.matrix.shape[1]:
        raise FFNRecoveryError('degree-three interpolation design lacks full column rank')
    full = np.zeros((len(directions), probes.d))
    full[:, axes] = directions
    values = probes.cubics(anchor, full)
    coeff = factor.solve(values)
    return coeff, _relative_residual(values, factor.matrix @ coeff)


def _recover_local(probes, d, m, axes, rng, cfg, record):
    k = len(axes)
    monitor = probes.monitor
    with monitor.stage('cubic interpolation design', axes=list(axes)):
        e3 = _exponents(k, 3)
        R = _rho_basis(k, e3)
        directions = rng.normal(size=(cfg['num_directions'], k))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        design = _monomials(directions, e3)
        interpolation = _LeastSquaresFactor(design)
        record['direction_design_condition'] = interpolation.condition
        record['direction_design_rank'] = interpolation.rank
        if interpolation.rank != len(e3):
            raise FFNRecoveryError('degree-three interpolation design lacks full column rank')
    complement = [i for i in range(d) if i not in axes]
    anchors, cubics, fitting_residuals = [], [], []
    if cfg['anchor_sampling'] == 'circle':
        phase = rng.uniform(0, 2*np.pi)
        Q, _ = np.linalg.qr(rng.normal(size=(len(complement), 2)))
        angles = phase + np.arange(cfg['num_anchors']) * 2*np.pi/cfg['num_anchors']
        complement_anchors = np.asarray([np.sqrt(d)*(np.cos(theta)*Q[:,0] +
                                                     np.sin(theta)*Q[:,1]) for theta in angles])
        effective = cfg['num_anchors']//2 if cfg['num_anchors'] % 2 == 0 else cfg['num_anchors']
        record['anchor_sampling_limitation'] = (
            'An even full-circle grid has antipodal pairs with equal cubic coefficients modulo rho*P1; '
            'its ideal V3 rank is bounded by d*(num_anchors/2)+k. '
            'Roundoff can obscure this bound; observed rank checks still apply.')
    else:
        complement_anchors = rng.normal(size=(cfg['num_anchors'], len(complement)))
        complement_anchors *= np.sqrt(d)/np.linalg.norm(complement_anchors, axis=1, keepdims=True)
        effective = cfg['num_anchors']
    record['anchor_sampling'] = cfg['anchor_sampling']
    record['anchor_observation_rank_upper_bound'] = min(len(e3), d*effective+k)
    for complement_anchor in complement_anchors:
        anchor = np.zeros(d)
        anchor[complement] = complement_anchor
        anchors.append(anchor)
    # Cache observations only. Directions and anchors are regenerated first so
    # the RNG state and every later query are identical on a resumed run.
    cache_file = None
    cache_identity = None
    if cfg['checkpoint_directory'] is not None:
        import hashlib, json
        from pathlib import Path
        if not cfg['observation_protocol_sha256']:
            raise ValueError('observation cache requires an explicit target/oracle protocol SHA256')
        cache_directory=Path(cfg['checkpoint_directory'])
        cache_directory.mkdir(parents=True,exist_ok=True)
        cache_file=cache_directory/('observations_'+('_'.join(map(str,axes)))+'.npz')
        identity={'version':1,'d':d,'m':m,'axes':list(axes),'tau':cfg['tau'],
                  'oracle_protocol':cfg['observation_protocol_sha256'],
                  'estimator':cfg['cubic_estimator'],
                  'fit_radius':cfg['cubic_fit_radius'],'fit_degree':cfg['cubic_fit_degree'],
                  'fit_nodes':cfg['cubic_fit_nodes']}
        cache_identity=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    reused=False
    reused_anchors=0
    partial_file=cache_file.with_suffix('.partial.npz') if cache_file is not None else None

    def save_observations(path, complete):
        import os
        temporary=path.with_name(path.name+f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(temporary,identity=cache_identity,directions=directions,
                            anchors=np.asarray(anchors),cubics=np.asarray(cubics),
                            fitting_residuals=fitting_residuals,complete=bool(complete))
        os.replace(temporary,path)

    with monitor.stage('cubic sphere queries and interpolation', axes=list(axes)):
        saved_path = (cache_file if cache_file is not None and cache_file.exists() else
                      partial_file if partial_file is not None and partial_file.exists() else None)
        if saved_path is not None:
            with np.load(saved_path,allow_pickle=False) as saved:
                if (str(saved['identity'])!=cache_identity or
                    not np.array_equal(saved['directions'],directions) or
                    not np.array_equal(saved['anchors'],np.asarray(anchors))):
                    raise FFNRecoveryError('observation checkpoint target/protocol or deterministic query coordinates differ')
                cubics=list(saved['cubics'])
                fitting_residuals=saved['fitting_residuals'].tolist()
            if (len(cubics) != len(fitting_residuals) or len(cubics)>len(anchors) or
                (saved_path==cache_file and len(cubics)!=len(anchors)) or
                any(np.asarray(v).shape!=(len(e3),d) or not np.all(np.isfinite(v)) for v in cubics) or
                not np.all(np.isfinite(fitting_residuals))):
                raise FFNRecoveryError('observation checkpoint has an invalid completed anchor prefix')
            reused_anchors=len(cubics)
            reused=bool(reused_anchors)
        if len(cubics)<len(anchors):
            for anchor_index in range(len(cubics),len(anchors)):
                anchor=anchors[anchor_index]
                coeff, residual = _measure(probes, anchor, axes, directions, interpolation)
                cubics.append(coeff)
                fitting_residuals.append(residual)
                # Commit before progress callbacks: Ctrl+C or a crash after
                # the event must not discard the completed expensive anchor.
                if partial_file is not None:
                    save_observations(partial_file,False)
                if cfg['progress_callback'] is not None:
                    cfg['progress_callback']({'event': 'anchor_complete', 'stage': monitor.current_stage,
                                              'axes': list(axes), 'anchor': anchor_index+1,
                                              'num_anchors': len(anchors),
                                              'cached_anchors_reused':reused_anchors,
                                              'elapsed_seconds': time.monotonic()-monitor.started})
        if cache_file is not None and saved_path!=cache_file:
            save_observations(cache_file,True)
            if partial_file.exists():
                partial_file.unlink()
    record['observation_checkpoint']={'reused':reused,'file':str(cache_file) if cache_file else None,
                                      'reused_anchors':reused_anchors,'new_anchors':len(anchors)-reused_anchors,
                                      'identity':cache_identity,'contents':'cubic coefficients and interpolation residuals only; all recovery recomputed; atomic per-anchor prefix commits'}
    with monitor.stage('V3 measured rank', axes=list(axes)):
        observed = np.concatenate(cubics + [R], axis=1)
        U,s,_,rank,threshold = _svd_rank(observed, cfg['rank_rtol'], full=True)
        record['V3'] = _rank_record(s, rank, threshold)
        record['V3']['expected_rank'] = 2*m+k
        record['cubic_interpolation_max_relative_residual'] = max(fitting_residuals)
    if rank != 2*m+k:
        raise FFNRecoveryError(f'V3 dimension check failed: observed {rank}, expected {2*m+k}')
    if cfg['diagnostic_stop_after'] == 'V3':
        raise _DiagnosticComplete('first local V3 measured dimension passed; requested diagnostic stop')
    V = U[:,:rank]
    # Orthogonal complement eliminates the unknown derivative coordinates.
    P = U[:,rank:].T
    with monitor.stage('W4 sparse derivative constraints and measured kernel', axes=list(axes)):
        e4 = _exponents(k, 4)
        D = _derivatives(k, e3, e4)
        record['derivative_storage'] = {'format': 'csr', 'nonzero_entries': sum(Di.nnz for Di in D),
                                        'allocated_after_V3_pass': True}
        constraints = np.concatenate([P @ Di for Di in D], axis=0)
        _,s,Vh,rank,threshold = _svd_rank(constraints, cfg['decoder_rtol'], full=True)
        W = Vh[rank:].T
        record['W4'] = _rank_record(s, rank, threshold)
        record['W4']['nullity'] = W.shape[1]
        record['W4']['expected_nullity'] = 2*m+1
    if W.shape[1] != 2*m+1:
        raise FFNRecoveryError(f'W4 dimension check failed: observed {W.shape[1]}, expected {2*m+1}')
    if cfg['diagnostic_stop_after'] == 'W4':
        raise _DiagnosticComplete('first local W4 measured nullity passed; requested diagnostic stop')
    with monitor.stage('derivative matching measured kernel', axes=list(axes)):
        match = np.concatenate([D[1] @ W, -D[0] @ W], axis=1)
        _,s,Vh,rank,threshold = _svd_rank(match, cfg['decoder_rtol'], full=True)
        solutions = Vh[rank:].T
        record['derivative_matching'] = _rank_record(s, rank, threshold)
        record['derivative_matching']['nullity'] = solutions.shape[1]
    if solutions.shape[1] != 2*m:
        raise FFNRecoveryError(f'derivative matching nullity {solutions.shape[1]}, expected {2*m}')
    C_original = W @ solutions[:W.shape[1]]
    # Rebase the same measured W4^0 space before derivative comparisons.
    # An orthonormal coefficient basis removes arbitrary conditioning of the
    # graph-kernel basis. No measured rank or target dimension is overwritten.
    C, R_C = np.linalg.qr(C_original,mode='reduced')
    record['quartic_basis_original_condition'] = float(np.linalg.cond(R_C))
    comparison_factor = _LeastSquaresFactor(D[0]@C)
    if comparison_factor.rank != 2*m:
        raise FFNRecoveryError('first derivative on measured quartic space lacks full column rank')
    record['comparison_design_condition'] = comparison_factor.condition
    comparisons = [np.eye(2*m)]
    for i in range(1,k):
        monitor.check()
        comparisons.append(comparison_factor.solve(D[i]@C))
    A2 = comparisons[1]
    record['comparison_residuals'] = [_relative_residual(D[i]@C, D[0]@C@Ai)
                                     for i,Ai in enumerate(comparisons)]
    if cfg['spectral_dump_dir'] is not None:
        from pathlib import Path
        dumpdir=Path(cfg['spectral_dump_dir']); dumpdir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dumpdir/('local_'+('_'.join(map(str,axes)))+'.npz'),
                            C=C,A2=A2,comparisons=np.array(comparisons),e3=e3,e4=e4,axes=axes)
    eigenvalues = np.linalg.eigvals(A2)
    pairs = _pairs(eigenvalues)
    centers = [np.mean(eigenvalues[list(pair)]) for pair in pairs]
    record['eigenvalues_A2'] = [[float(v.real),float(v.imag)] for v in eigenvalues]
    record['eigenvalue_pairs'] = [list(pair) for pair in pairs]
    record['eigenvalue_pair_splits'] = [float(abs(eigenvalues[a]-eigenvalues[b])) for a,b in pairs]
    if max(abs(v.imag) for v in centers) > cfg['imag_tolerance']:
        raise FFNRecoveryError('paired eigenvalues have non-negligible imaginary centers')
    locals_ = []
    record['neurons'] = []
    for j, center in enumerate(centers):
        monitor.current_stage = 'stable local generalized eigenspace via quartic intersection'
        monitor.check()
        lam = float(center.real)
        shifted = A2 - lam*np.eye(2*m)
        _,singular,Vh = np.linalg.svd(shifted)
        c = Vh[-1]
        raw_ratios = np.array([1.,lam]+[float(c@Ai@c/(c@c)) for Ai in comparisons[2:]])
        ratios = raw_ratios / np.linalg.norm(raw_ratios)
        # Exact identity: E_j = C-space intersect (g_j.z)^3 P_1.
        # QR normalizes the multiplication map; an SVD of a D4-by-k
        # projection residual obtains its two-dimensional kernel without
        # forming the ill-conditioned squared comparison matrix.
        divide = _cube_times_coordinates(ratios, e3, e4)
        Qdiv,Rdiv = np.linalg.qr(divide,mode='reduced')
        residual_map = Qdiv-C@(C.T@Qdiv)
        _,intersection_s,Vh,intersection_rank,intersection_threshold = _svd_rank(
            residual_map,cfg['decoder_rtol'],full=False)
        intersection_nullity = k-intersection_rank
        neuron_record = {
            'lambda':lam, 'ratios':ratios.tolist(),
            'eigenvector_residual':float(np.linalg.norm(shifted@c)),
            'common_eigenvector_residuals':[float(np.linalg.norm(Ai@c-raw_ratios[i]*c))
                                          for i,Ai in enumerate(comparisons)],
            'generalized_eigenspace_method':'normalized polynomial intersection W4^0 intersect g^3 P1; no squared matrix',
            'intersection_singular_values':intersection_s.tolist(),
            'intersection_rank':intersection_rank,
            'intersection_threshold':float(intersection_threshold),
            'intersection_nullity':intersection_nullity,
            'intersection_expected_nullity':2,
        }
        record['neurons'].append(neuron_record)
        if intersection_nullity != 2:
            raise FFNRecoveryError(f'local quartic intersection nullity {intersection_nullity}, expected 2')
        plane_coeff = np.linalg.solve(Rdiv,Vh[intersection_rank:].T)
        Up,sp,_ = np.linalg.svd(plane_coeff,full_matrices=False)
        if sp[-1] < cfg['plane_rtol']*sp[0]:
            raise FFNRecoveryError('local gate-up plane numerically has rank below two')
        plane = Up[:,:2]
        polynomial_plane = divide@plane
        projection = C@(C.T@polynomial_plane)
        Qj,_ = np.linalg.qr(C.T@polynomial_plane,mode='reduced')
        neuron_record.update({
            'quartic_division_residual':_relative_residual(polynomial_plane,projection),
            'generalized_block_invariance_residual':float(np.linalg.norm(shifted@Qj-Qj@(Qj.T@shifted@Qj))),
            'plane_singular_values':sp.tolist(),
            'gate_plane_residual':float(np.linalg.norm(ratios-plane@(plane.T@ratios))),
        })
        locals_.append({'ratios':ratios,'plane':plane})
    return {'axes':list(axes),'neurons':locals_,'anchors':anchors,'cubics':cubics,
            'directions':directions,'design':design,'interpolation_factor':interpolation,
            'e3':e3,'R':R,'V':V}


def _stitch(locals_, d, m, cfg, diag):
    first = locals_[0]
    full = np.zeros((m,d))
    counts = np.zeros((m,d))
    for j in range(m):
        full[j,first['axes']] = first['neurons'][j]['ratios']
        counts[j,first['axes']] = 1
    mappings = [list(range(m))]
    stitch_records = []
    for local in locals_[1:]:
        axes = local['axes']
        overlap = [i for i in axes if counts[0,i]>0]
        if len(overlap)<2:
            raise FFNRecoveryError('fewer than two shared coordinates for neuron matching')
        indices = [axes.index(i) for i in overlap]
        target = full[:,overlap]/counts[:,overlap]
        cost = np.zeros((m,m))
        for j in range(m):
            for h in range(m):
                source = local['neurons'][h]['ratios'][indices]
                cost[j,h] = 1 - abs(float(target[j]@source))/(np.linalg.norm(target[j])*np.linalg.norm(source))
        rows, cols = linear_sum_assignment(cost)
        mapping = cols[np.argsort(rows)].tolist()
        mappings.append(mapping)
        record = {'axes':axes,'overlap':overlap,'assignment':mapping,'cost_matrix':cost.tolist()}
        for j,h in enumerate(mapping):
            source = local['neurons'][h]['ratios']
            overlap_source = source[indices]
            scale = float(target[j]@overlap_source/(overlap_source@overlap_source))
            full[j,axes] += scale*source
            counts[j,axes] += 1
        stitch_records.append(record)
    full /= counts
    full /= np.linalg.norm(full,axis=1,keepdims=True)
    planes, plane_records = [], []
    diag['coordinate_stitching'] = stitch_records
    diag['plane_stitching'] = plane_records
    for j in range(m):
        constraints = []
        for local,mapping in zip(locals_,mappings):
            axes = local['axes']
            plane = local['neurons'][mapping[j]]['plane']
            U,_,_ = np.linalg.svd(plane,full_matrices=True)
            block = np.zeros((len(axes)-2,d))
            block[:,axes] = U[:,2:].T
            constraints.append(block)
        constraints = np.concatenate(constraints,axis=0)
        _,s,Vh,rank,threshold = _svd_rank(constraints,cfg['decoder_rtol'],full=True)
        # Main text specifies repeated restricted-plane recovery but no glue.
        # The global plane consists of vectors satisfying every restriction.
        plane_record = {'singular_values':s.tolist(),'rank':rank,
                        'threshold':float(threshold),'nullity':d-rank,
                        'expected_nullity':2,
                        'rank_check_enforced':True}
        plane_records.append(plane_record)
        if d-rank != 2:
            plane_record['failure_matrix_for_posthoc_precision_audit'] = constraints.tolist()
            raise FFNRecoveryError(
                f'global gate-up plane constraint nullity {d-rank}, expected 2')
        plane = Vh[rank:].T
        a = full[j]
        candidates = plane - np.outer(a,a@plane)
        b = candidates[:,np.argmax(np.linalg.norm(candidates,axis=0))]
        if np.linalg.norm(b)<cfg['plane_rtol']:
            raise FFNRecoveryError('cannot choose independent gate-up plane basis vector')
        b /= np.linalg.norm(b)
        planes.append((a,b))
        plane_record.update({'selected_dimension':2,
                             'gate_constraint_residual':float(np.linalg.norm(constraints@a)),
                             'plane_constraint_residual':float(np.linalg.norm(constraints@plane))})
    return planes,mappings


def _complete(probes, locals_, planes, d, m, rng, cfg, diag):
    base = locals_[0]
    axes,e3 = base['axes'],base['e3']
    templates = []
    for a,b in planes:
        templates.extend([_linear_product([a[axes]]*3,e3),
                          _linear_product([a[axes]]*2+[b[axes]],e3)])
    T = np.column_stack(templates + [base['R'][:,i] for i in range(len(axes))])
    template_factor = _LeastSquaresFactor(T)
    diag['down_basis_condition'] = template_factor.condition
    coefficients = [template_factor.solve(Y) for Y in base['cubics']]
    downs = []
    down_records = []
    for j in range(m):
        candidates = np.array([C[q] for C in coefficients for q in (2*j,2*j+1)])
        chosen = int(np.argmax(np.linalg.norm(candidates,axis=1)))
        vector = candidates[chosen]
        norm = np.linalg.norm(vector)
        if norm < cfg['min_nonzero']:
            raise FFNRecoveryError('no nonzero observed down coefficient')
        down = vector/norm
        downs.append(down)
        down_records.append({'chosen_coefficient_index':chosen,'norm':float(norm),
                             'collinearity_residual':float(np.linalg.norm(candidates-
                                                      np.outer(candidates@down,down))/
                                                      max(np.linalg.norm(candidates),1e-300))})
    diag['down_recovery'] = down_records
    design, values = [], []
    for _ in range(cfg['num_even_points']):
        x = rng.normal(size=d)
        x *= np.sqrt(d)/np.linalg.norm(x)
        values.extend((probes.value(x)+probes.value(-x))/2)
        block=[]
        for j,(a,b) in enumerate(planes):
            block.extend([.5*downs[j]*(a@x)**2,
                          .5*downs[j]*(a@x)*(b@x)])
        design.append(np.column_stack(block))
    design = np.concatenate(design,axis=0)
    values = np.asarray(values)
    beta,_,rank,s = np.linalg.lstsq(design,values,rcond=None)
    diag['even_solve'] = {'rank':int(rank),'singular_values':s.tolist(),
                          'relative_residual':_relative_residual(values,design@beta),
                          'beta':beta.tolist()}
    if rank != 2*m:
        raise FFNRecoveryError('even response linear solve lacks full column rank')
    units,scale_records = [],[]
    known_down_factor = None
    if cfg['gate_scale_measurement']=='known_down_joint':
        from known_down_cubics import KnownDownCubicFactor, completion_direction_count
        direction_count=min(len(base['directions']),completion_direction_count(m,d,len(axes)))
        selected_directions=base['directions'][:direction_count]
        try:
            known_down_factor=KnownDownCubicFactor(planes,downs,axes,selected_directions,rank_rtol=1e-10)
        except ValueError as exc:
            raise FFNRecoveryError(str(exc)) from exc
        full_directions=np.zeros((direction_count,d))
        full_directions[:,axes]=selected_directions
        diag['gate_scale_joint_design']=known_down_factor.diagnostics
    diag['gate_scale_measurement']=cfg['gate_scale_measurement']
    complement = [i for i in range(d) if i not in axes]
    for j,(a,b) in enumerate(planes):
        probes._check(0)
        # Choose a vector in the anchor complement perpendicular to a.
        ac = a[complement]
        if np.linalg.norm(ac) > cfg['min_nonzero']:
            _,_,Vh = np.linalg.svd(ac.reshape(1,-1),full_matrices=True)
            v = Vh[-1]
        else:
            v = np.eye(len(complement))[0]
        anchor = np.zeros(d)
        anchor[complement] = np.sqrt(d)*v/np.linalg.norm(v)
        if known_down_factor is None:
            Y,res = _measure(probes,anchor,axes,base['directions'],base['interpolation_factor'])
            C = template_factor.solve(Y)
            cubic_coefficient=float(C[2*j+1]@downs[j])
            measurement_record={'method':'full_interpolation',
                                'directions':len(base['directions']),
                                'cubic_interpolation_residual':res,
                                'coefficient_expansion_residual':_relative_residual(Y,T@C)}
        else:
            cubic_values=probes.cubics(anchor,full_directions)
            scalar_coefficients,solve_residuals=known_down_factor.solve(cubic_values)
            cubic_coefficient=float(scalar_coefficients[2*j+1])
            measurement_record={'method':'known_down_joint','directions':direction_count,
                                **solve_residuals}
        if abs(beta[2*j+1])<cfg['min_nonzero']:
            raise FFNRecoveryError('beta_j2 too small for the main-text gate-scale formula')
        alpha = float(4*cubic_coefficient/beta[2*j+1])
        if abs(alpha)<cfg['min_nonzero'] or not np.isfinite(alpha):
            raise FFNRecoveryError('recovered gate scale is zero or nonfinite')
        w = beta[2*j]*a + beta[2*j+1]*b
        units.append({'g':alpha*a,'u':w/alpha,'down':downs[j]})
        scale_records.append({'alpha':alpha,'gate_anchor_dot':float(a@anchor),
                              **measurement_record})
    diag['gate_scale_recovery'] = scale_records
    return units


def recover_ffn(g0, d, m, seed=0, *, k=3, config=None):
    """Recover pooled FFN units from single-token raw G0 queries only.

    Returns ``(units, diagnostics)``; units is empty on a failed decoder
    condition. Diagnostics includes every measured spectrum, selected
    numerical convention, and the failure stage. No ground truth argument
    or analytic intermediate is accepted.
    """
    config = dict(config or {})
    cfg = {
        'tau':0.003, 'rank_rtol':1e-5, 'decoder_rtol':1e-4,
        'plane_rtol':1e-9,'imag_tolerance':1e-4,'min_nonzero':1e-12,
        'num_anchors':max(24,math.ceil(2*m/d)), 'num_directions':max(40,4*math.comb(k+2,3)),
        'num_even_points':max(24,4*m),'mp_dps':70,
        'g0_mp':None, 'g0_batch':None, 'cubic_batch':None, 'query_batch_size':256,
        'anchor_sampling':'sphere', 'progress_callback':None,
        'max_runtime_seconds':None, 'max_g0_queries':None, 'cancel_check':None,
        'cubic_estimator':'four_point', 'cubic_fit_radius':0.2,
        'cubic_fit_degree':11, 'cubic_fit_nodes':24,
        'diagnostic_stop_after':None, 'spectral_dump_dir':None,
        'checkpoint_directory':None, 'observation_protocol_sha256':None,
        'coordinate_cover':'single_coordinate_replacements',
        'gate_scale_measurement':'full_interpolation',
    }
    unknown = set(config)-set(cfg)
    if unknown:
        raise ValueError(f'Unknown FFN configuration keys: {sorted(unknown)}')
    cfg.update(config)
    if cfg['coordinate_cover'] not in ('single_coordinate_replacements','overlapping_blocks'):
        raise ValueError('unknown coordinate_cover')
    if cfg['coordinate_cover']=='overlapping_blocks' and k<4:
        raise ValueError('overlapping_blocks requires k>=4 for at least three shared coordinates')
    if cfg['gate_scale_measurement'] not in ('full_interpolation','known_down_joint'):
        raise ValueError('unknown gate_scale_measurement')
    if cfg['cubic_batch'] is not None and (cfg['g0_mp'] is not None or cfg['cubic_estimator'] not in ('four_point','eight_point')):
        raise ValueError('binary128 cubic_batch supports four_point/eight_point and cannot combine with g0_mp')
    cubic_stencil = None
    if cfg['cubic_estimator'] not in ('four_point','eight_point','chebyshev'):
        raise ValueError('cubic_estimator must be four_point, eight_point or chebyshev')
    if cfg['cubic_estimator']=='eight_point' and cfg['cubic_batch'] is None and cfg['g0_mp'] is None:
        raise ValueError('eight_point requires binary128 cubic_batch or high-precision g0_mp; float64 eight-point differencing is unsupported')
    if cfg['cubic_estimator'] == 'chebyshev':
        if cfg['g0_mp'] is not None:
            raise ValueError('Chebyshev cubic extraction currently supports float64 raw queries only; g0_mp is unsupported')
        from ffn_cubic_estimators import chebyshev_fit
        cubic_stencil = chebyshev_fit(cfg['cubic_fit_radius'], cfg['cubic_fit_degree'], cfg['cubic_fit_nodes'])
        if np.max(cubic_stencil.nodes**2) >= d:
            raise ValueError('Chebyshev cubic nodes must satisfy abs(t) < sqrt(d)')
    if cfg['diagnostic_stop_after'] not in (None,'V3','W4'):
        raise ValueError('diagnostic_stop_after must be None, V3, or W4')
    diag = {'status':'running','source':'sections_2_to_6.tex, Section 4 only',
            'seed':int(seed),'d':d,'m':m,'k':k,
            'choices':{
                **{key:value for key,value in cfg.items()
                   if key not in ('g0_mp','g0_batch','cubic_batch','progress_callback','cancel_check')},
                'g0_batch_enabled':cfg['g0_batch'] is not None,
                'binary128_cubic_batch_enabled':cfg['cubic_batch'] is not None,
                'progress_callback_enabled':cfg['progress_callback'] is not None,
                'cancel_check_enabled':cfg['cancel_check'] is not None,
                'precision':('IEEE binary128 raw forward, radial extrapolation, sphere chart and cubic difference; float64 interpolation/SVD/eig decoder'
                             if cfg['cubic_batch'] is not None else
                             'mp raw G0 finite difference then float64 linear algebra' if cfg['g0_mp'] else 'float64 throughout'),
                'monomial_order':'lexicographically ascending exponent tuples',
                'coordinate_sets':('length-k overlapping coordinate blocks, stride k-3 plus final block, at least three shared coordinates'
                                   if cfg['coordinate_cover']=='overlapping_blocks' else
                                   'first k axes, then axes 0..k-2 plus each remaining axis'),
                'anchors':('independent normalized Gaussian vectors on the entire coordinate complement sphere'
                           if cfg['anchor_sampling']=='sphere' else
                           'equally spaced full-circle angles with random phase in a random orthonormal complement plane; even counts contain antipodal duplicate cubic classes modulo rho*P1'),
                'directions':'normalized independent standard Gaussian vectors',
                'interpolation':'one float64 SVD per direction design, reused for all anchors; full column rank checked',
                'derivatives':'sparse CSR matrices allocated only after the measured V3 dimension passes',
                'budget_behavior':'limits checked between queries and numerical stages; a running BLAS/SVD call cannot be interrupted internally',
                'cubic_extraction':('eight symmetric points ±h,±2h,±3h,±4h; positive-minus-negative weights -488,338,-72,7 divided by 1440h^3'
                                    if cfg['cubic_estimator']=='eight_point' else
                                    'four points -2tau,-tau,+tau,+2tau; weights -1,+2,-2,+1 divided by 12tau^3'
                                    if cubic_stencil is None else cubic_stencil.describe()),
                'rank_decision':'relative singular-value threshold; failures stop, dimensions are not forced',
                'eigenvalue_pairing':'minimum total squared pair distance for up to 10 roots; greedy closest pairing thereafter',
                'eigenvector':'smallest right singular vector of A2 minus pair-mean eigenvalue',
                'ratio_matching':'orthonormal quartic coefficient basis; same approximate eigenvector and Rayleigh quotient for every Ai; unit-norm gate representative',
                'generalized_eigenspace':'QR-normalized polynomial intersection W4^0 intersect g^3 P1; measured nullity two; no squared comparison matrix',
                'overlap_matching':'Hungarian assignment by sign-invariant normalized overlap dot product',
                'direction_stitching':'least-squares overlap scale, average aligned coordinate observations, normalize',
                'plane_stitching':'stack annihilators of restricted planes, require measured nullity two at decoder_rtol, take its right singular-vector kernel',
                'down_selection':'largest observed coefficient norm across all base anchors and both templates',
                'even_points':'independent normalized standard Gaussian sphere points',
                'gate_scale_anchor':'SVD null vector of recovered gate restriction to anchor complement',
            },
            'missing':[
                'Main text specifies no finite tau, floating precision, derivative error target, or noise control.',
                'Main text specifies no finite anchor count, finite direction set, or sphere point selection.',
                'Main text specifies no rank/nullspace/eigenvalue tolerances or noisy rank decision.',
                'Main text does not specify how to pair split eigenvalues of numerically perturbed defective double blocks.',
                'Main text requests proportional overlap matching but supplies no noisy assignment or scale averaging rule.',
                'Main text says repeat restricted-plane recovery but supplies no explicit global plane gluing algorithm; stacked annihilator constraints implement that instruction.',
                'Main text does not specify a numerical representative for its exact two-dimensional generalized eigenspace.',
                'Main text gives no finite-precision success tolerance or guaranteed conditioning for a supplied random seed.',
            ],'locals':[]}
    cubic_dimension = math.comb(k+2,3)
    quartic_dimension = math.comb(k+3,4)
    target_v3 = 2*m+k
    lower_bound_w4 = max(0, quartic_dimension-k*(cubic_dimension-target_v3))
    diag['dimension_feasibility'] = {
        'D3':cubic_dimension,'D4':quartic_dimension,
        'target_V3':target_v3,'target_W4':2*m+1,
        'W4_nullity_lower_bound_if_V3_target_reached':lower_bound_w4,
        'W4_target_is_dimensionally_possible':lower_bound_w4<=2*m+1,
        'derivation':'each of k derivatives imposes at most D3-dim(V3) independent linear constraints on D4 quartic coefficients',
    }
    if not (3<=k<=d-2) or m<1:
        diag.update(status='failed',failure='requires 3 <= k <= d-2 and m >= 1')
        return [],diag
    if 2*m+k > math.comb(k+2,3):
        diag.update(status='failed',failure='required V3 dimension exceeds ambient cubic dimension')
        return [],diag
    outer_multiplier=4 if cfg['cubic_estimator']=='eight_point' else 2
    if not 0<outer_multiplier*cfg['tau']<np.sqrt(d):
        raise ValueError(f'tau must satisfy 0 < {outer_multiplier}*tau < sqrt(d)')
    for key in ('num_anchors','num_directions','num_even_points','query_batch_size'):
        if not isinstance(cfg[key], (int, np.integer)) or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if cfg['num_anchors'] < math.ceil(2*m/d):
        raise ValueError('num_anchors must be at least ceil(2*m/d)')
    if cfg['anchor_sampling'] not in ('sphere','circle'):
        raise ValueError('anchor_sampling must be sphere or circle')
    for key in ('max_runtime_seconds','max_g0_queries'):
        if cfg[key] is not None and cfg[key] < 0:
            raise ValueError(f'{key} must be nonnegative or None')
    monitor = _Monitor(cfg, diag)
    rng=np.random.default_rng(seed)
    probes=_Probes(g0,d,cfg['tau'],cfg['g0_mp'],cfg['mp_dps'],
                   g0_batch=cfg['g0_batch'],query_batch_size=cfg['query_batch_size'],
                   monitor=monitor,max_g0_queries=cfg['max_g0_queries'],
                   cubic_stencil=cubic_stencil,cubic_batch=cfg['cubic_batch'],
                   cubic_points=8 if cfg['cubic_estimator']=='eight_point' else 4)
    if cfg['coordinate_cover']=='overlapping_blocks':
        starts=sorted(set(list(range(0,d-k+1,k-3))+[d-k]))
        sets=[list(range(start,start+k)) for start in starts]
    else:
        sets=[list(range(k))]+[list(range(k-1))+[i] for i in range(k,d)]
    diag['coordinate_sets']=sets
    stage='local cubic decoder'
    try:
        locals_=[]
        for axes in sets:
            record={'axes':axes}
            diag['locals'].append(record)
            with monitor.stage('local cubic decoder', axes=axes):
                locals_.append(_recover_local(probes,d,m,axes,rng,cfg,record))
        stage='coordinate and plane stitching'
        with monitor.stage(stage):
            planes,mappings=_stitch(locals_,d,m,cfg,diag)
        stage='down/up/gate scale completion'
        with monitor.stage(stage):
            units=_complete(probes,locals_,planes,d,m,rng,cfg,diag)
        diag['status']='ok'
    except _DiagnosticComplete as exc:
        units=[]
        diag.update(status='diagnostic_complete',diagnostic_stage=cfg['diagnostic_stop_after'],
                    diagnostic_note=str(exc),recovery_complete=False)
    except (FFNRecoveryError,np.linalg.LinAlgError,FloatingPointError) as exc:
        units=[]
        diag.update(status='cancelled' if isinstance(exc, FFNRecoveryCancelled) else 'failed',
                    failure_stage=monitor.current_stage,failure=str(exc))
        if isinstance(exc, FFNRecoveryCancelled):
            diag['failure_classification']='configured resource budget or cancellation; no recovery conclusion'
        elif lower_bound_w4>2*m+1:
            diag['failure_classification']='structural applicability obstruction: W4 target violates a dimension lower bound'
        else:
            diag['failure_classification']='observed decoder or numerical condition failed; not enough evidence to distinguish nongeneric parameters from numerical error'
    diag['g0_float64_query_count']=probes.calls
    diag['g0_mp_query_count']=probes.mp_calls
    diag['g0_binary128_query_count']=probes.quad_calls
    diag['g0_binary128_batch_call_count']=probes.quad_batch_calls
    diag['g0_float64_batch_call_count']=probes.batch_calls
    diag['maximum_float64_sphere_norm_squared_error']=probes.max_sphere_error
    diag['elapsed_seconds']=time.monotonic()-monitor.started
    return units,diag


def predict_ffn(units, X):
    """Evaluate recovered FFN components; this utility is not recovery input."""
    X=np.asarray(X,dtype=float)
    Y=np.zeros_like(X)
    for unit in units:
        q=np.asarray(unit['g'])@X
        # Stable sigmoid without overflow.
        sigmoid=np.empty_like(q)
        positive=q>=0
        sigmoid[positive]=1/(1+np.exp(-q[positive]))
        ex=np.exp(q[~positive])
        sigmoid[~positive]=ex/(1+ex)
        Y+=np.asarray(unit['down'])[:,None]*(q*sigmoid*(np.asarray(unit['u'])@X))[None,:]
    return Y
