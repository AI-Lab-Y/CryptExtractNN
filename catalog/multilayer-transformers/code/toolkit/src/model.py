"""Section 2, Algorithm 1: float64 targets with raw state-map access only.

A RawOracle owns independent copies of its hidden coefficients. Recovery code
receives only query methods. Inputs use (d,n), or (batch,d,n) for batch methods.
mp queries lift the *same binary float64 coefficients*, never regenerate them.
"""
import numpy as np
import mpmath as mp
from scipy.special import expit


def normalize(X, eps=0.0):
    X = np.asarray(X)
    den = np.sqrt(np.mean(X * X, axis=-2, keepdims=True) + eps)
    if np.any(den == 0):
        raise ValueError("Zero column at RMSNorm")
    return X / den


def rotation(angles):
    """Public block rotation for any positive even head dimension."""
    angles = np.asarray(angles, dtype=np.float64)
    if angles.ndim != 1 or len(angles) == 0 or not np.all(np.isfinite(angles)):
        raise ValueError('angles must be a nonempty finite one-dimensional array')
    R = np.zeros((2 * len(angles), 2 * len(angles)), dtype=np.float64)
    for i, theta in enumerate(angles):
        R[2*i:2*i+2, 2*i:2*i+2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    return R


def head_update(X, head, R, eps=0.0):
    Z = normalize(X, eps)
    q, k = head['Q'] @ Z, head['K'] @ Z
    q, k = q.copy(), k.copy()
    n = X.shape[1]
    Rt = np.eye(R.shape[0])
    for t in range(n):
        Rt = Rt @ R
        q[:, t], k[:, t] = Rt @ q[:, t], Rt @ k[:, t]
    scores = q.T @ k / np.sqrt(R.shape[0])
    scores[np.triu_indices(n, 1)] = -np.inf
    scores -= np.max(scores, axis=1, keepdims=True)
    P = np.exp(scores)
    P /= np.sum(P, axis=1, keepdims=True)
    return head['O'] @ head['V'] @ Z @ P.T


def unit_update(X, unit, eps=0.0):
    Z = normalize(X, eps)
    a = unit['g'] @ Z
    return unit['down'][:, None] * ((a * expit(a)) * (unit['u'] @ Z))[None, :]


def _copy64(A):
    result = np.array(A, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError('target coefficients must be finite float64 numbers')
    result.setflags(write=False)
    return result


def _pack(layers, dhead):
    """Target-side packing; never supplied to a recovery routine."""
    result = []
    for layer in layers:
        heads = tuple({k:_copy64(h[k]) for k in ('Q','K','V','O')}
                      for h in layer['heads'])
        units = tuple({k:_copy64(u[k]) for k in ('g','u','down')}
                      for u in layer['units'])
        if heads:
            d = heads[0]['Q'].shape[1]
        elif units:
            d = len(units[0]['g'])
        else:
            result.append(None)
            continue
        for h in heads:
            if any(h[k].shape != (dhead,d) for k in ('Q','K','V')) or h['O'].shape != (d,dhead):
                raise ValueError('inconsistent attention coefficient shape')
        if any(u[k].shape != (d,) for u in units for k in ('g','u','down')):
            raise ValueError('inconsistent FFN coefficient shape')
        OV = np.stack([h['O'] @ h['V'] for h in heads]) if heads else np.empty((0,d,d))
        result.append({'heads':heads, 'units':units,
                       'Q':np.stack([h['Q'] for h in heads]) if heads else np.empty((0,dhead,d)),
                       'K':np.stack([h['K'] for h in heads]) if heads else np.empty((0,dhead,d)),
                       'OV':OV, 'OVsum':OV.sum(axis=0),
                       'G':np.stack([u['g'] for u in units]) if units else np.empty((0,d)),
                       'U':np.stack([u['u'] for u in units]) if units else np.empty((0,d)),
                       'D':np.stack([u['down'] for u in units],axis=1) if units else np.empty((d,0))})
    return tuple(result)


def _forward_batch(X, packed, R, eps, rotation_powers=None):
    Y = np.array(X, dtype=np.float64, copy=True)
    if Y.ndim != 3:
        raise ValueError('batch input must have shape (batch,d,n)')
    _, d, n = Y.shape
    if n < 1:
        raise ValueError('sequence length must be positive')
    if n > 1 and rotation_powers is None:
        Rt = np.eye(R.shape[0])
        powers = []
        for _ in range(n):
            Rt = Rt @ R
            powers.append(Rt)
        rotation_powers = np.stack(powers)
    for layer in packed:
        if layer is None:
            continue
        if layer['G'].shape[1] != d:
            raise ValueError('input embedding dimension disagrees with target')
        if len(layer['heads']):
            Z = normalize(Y, eps)
            if n == 1:
                # The causal singleton softmax is exactly 1, for every head.
                Y += layer['OVsum'] @ Z
            else:
                # b=batch, h=head, a=head coordinate, i=model coordinate,
                # t=query position, s=key position.
                q = np.einsum('hai,bit->bhat', layer['Q'], Z)
                k = np.einsum('hai,bit->bhat', layer['K'], Z)
                q = np.einsum('tac,bhct->bhat', rotation_powers, q)
                k = np.einsum('tac,bhct->bhat', rotation_powers, k)
                scores = np.einsum('bhat,bhas->bhts', q, k) / np.sqrt(R.shape[0])
                scores[:,:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]] = -np.inf
                scores -= scores.max(axis=-1,keepdims=True)
                P = np.exp(scores)
                P /= P.sum(axis=-1,keepdims=True)
                values = np.einsum('hij,bjs->bhis',layer['OV'],Z)
                Y += np.einsum('bhis,bhts->bit',values,P)
        if len(layer['units']):
            Z = normalize(Y, eps)
            gate = layer['G'] @ Z
            Y += layer['D'] @ ((gate * expit(gate)) * (layer['U'] @ Z))
    return Y


def forward(X, layers, R, eps):
    """Existing scalar API; FFNs are evaluated as dense matrix products."""
    X = np.asarray(X,dtype=np.float64)
    if X.ndim != 2:
        raise ValueError('input must have shape (d,n)')
    return _forward_batch(X[None],_pack(layers,R.shape[0]),R,eps)[0]


def random_target(seed, d=5, dhead=2, layers=1, heads_per_layer=1, units_per_layer=1, scale=.3):
    if dhead < 2 or dhead % 2:
        raise ValueError('dhead must be positive and even')
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(layers):
        heads = []
        for _ in range(heads_per_layer):
            heads.append({k: rng.normal(0, scale, size=shape) for k, shape in
                          [('Q',(dhead,d)), ('K',(dhead,d)), ('V',(dhead,d)), ('O',(d,dhead))]})
        gate = rng.normal(0, scale, (units_per_layer, d))
        up = rng.normal(0, scale, (units_per_layer, d))
        down = rng.normal(0, scale, (d, units_per_layer))
        units = [{'g':gate[j], 'u':up[j], 'down':down[:,j]} for j in range(units_per_layer)]
        result.append({'heads':heads, 'units':units})
    return result


def _mp_number(value):
    # mp.mpf(str(float)) is only a decimal round trip, not an exact binary lift.
    if isinstance(value,(float,np.floating)):
        return mp.mpf(float(value))
    if isinstance(value,np.integer):
        return mp.mpf(int(value))
    return mp.mpf(value)


def mp_matrix(A):
    A = np.asarray(A)
    if A.ndim != 2:
        raise ValueError('mp_matrix input must be two-dimensional')
    return mp.matrix([[_mp_number(A[i,j]) for j in range(A.shape[1])] for i in range(A.shape[0])])


def mp_normalize(X, eps):
    d, n = X.rows, X.cols
    Y = mp.matrix(d, n)
    for t in range(n):
        den = mp.sqrt(sum(X[a,t]**2 for a in range(d))/d + eps)
        if not den:
            raise ValueError('Zero column at RMSNorm')
        for a in range(d):
            Y[a,t] = X[a,t]/den
    return Y


class RawOracle:
    """Raw F, independently owning float64 coefficients.

    ``query_batch`` and ``query_mp_batch`` accept (batch,d,n). ``calls`` and
    ``mp_calls`` count scalar-equivalent queries (one sequence each), including
    batches. ``batch_calls``/``mp_batch_calls`` count batch API invocations.
    No weights or component evaluations are returned to recovery code.
    """
    def __init__(self, layers, R, eps=.001, *, rope_angles=None):
        self.__R = _copy64(R)
        if self.__R.ndim != 2 or self.__R.shape[0] == 0 or self.__R.shape[0] != self.__R.shape[1] or self.__R.shape[0] % 2:
            raise ValueError('R must be square with positive even dimension')
        self.__rope_angles = None if rope_angles is None else _copy64(rope_angles)
        if self.__rope_angles is not None:
            if self.__rope_angles.shape != (self.__R.shape[0]//2,):
                raise ValueError('rope_angles must contain one public angle per 2x2 block')
            if not np.allclose(self.__R,rotation(self.__rope_angles),rtol=1e-14,atol=1e-14):
                raise ValueError('R must be the public rotation represented by rope_angles')
        self.__packed = _pack(layers,self.__R.shape[0])
        self.__eps = np.float64(eps)
        self.__mp_cache = {}
        self.__rotation_cache = {}
        self.calls = self.mp_calls = 0
        self.scalar_calls = self.mp_scalar_calls = 0
        self.batch_calls = self.mp_batch_calls = 0

    @property
    def counters(self):
        return {'float64_scalar_equivalent':self.calls,
                'mp_scalar_equivalent':self.mp_calls,
                'scalar_equivalent_total':self.calls+self.mp_calls,
                'float64_scalar_calls':self.scalar_calls,
                'mp_scalar_calls':self.mp_scalar_calls,
                'float64_batch_calls':self.batch_calls,
                'mp_batch_calls':self.mp_batch_calls}

    def _float_batch(self,X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        n = X.shape[2]
        if n > 1 and n not in self.__rotation_cache:
            Rt = np.eye(self.__R.shape[0])
            powers = []
            for _ in range(n):
                Rt = Rt @ self.__R
                powers.append(Rt)
            self.__rotation_cache[n] = np.stack(powers)
        return _forward_batch(X,self.__packed,self.__R,self.__eps,
                              self.__rotation_cache.get(n))

    def __call__(self, X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 2:
            raise ValueError('input must have shape (d,n)')
        self.calls += 1
        self.scalar_calls += 1
        return self._float_batch(X[None])[0]

    def query_batch(self,X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        self.calls += len(X)
        self.batch_calls += 1
        return self._float_batch(X)

    def _mp_parameters(self):
        precision = mp.mp.prec
        if precision not in self.__mp_cache:
            # Hidden weights are lifted exactly. Public RoPE is instead defined
            # by exact binary64 angles: evaluate sin/cos at working precision so
            # the paper's rotation identities are preserved. Explicit angles
            # avoid inferring a different angle through arctan2 of rounded R.
            if self.__rope_angles is None:
                # Compatibility for arbitrary matrix callers. Main experiments
                # supply rope_angles and do not use this approximate-R mode.
                R = mp_matrix(self.__R)
            else:
                R = mp.matrix(self.__R.shape[0],self.__R.shape[1])
                for b,theta in enumerate(self.__rope_angles):
                    angle = _mp_number(theta)
                    cosine,sine = mp.cos(angle),mp.sin(angle)
                    R[2*b,2*b],R[2*b,2*b+1] = cosine,-sine
                    R[2*b+1,2*b],R[2*b+1,2*b+1] = sine,cosine
            packed = []
            for layer in self.__packed:
                if layer is None:
                    packed.append(None)
                    continue
                heads = [{k:mp_matrix(h[k]) for k in ('Q','K','V','O')} for h in layer['heads']]
                d = layer['G'].shape[1]
                OVsum = mp.matrix(d,d)
                for h in heads:
                    h['OV'] = h['O']*h['V']
                    OVsum += h['OV']
                units = layer['units']
                G = mp_matrix(layer['G']) if units else None
                U = mp_matrix(layer['U']) if units else None
                D = mp_matrix(layer['D']) if units else None
                packed.append({'heads':heads,'OVsum':OVsum,'G':G,'U':U,'D':D})
            self.__mp_cache[precision] = (tuple(packed),R,_mp_number(self.__eps),{})
        return self.__mp_cache[precision]

    def _mp_forward(self,Y,independent_columns=False):
        packed,R,eps,powers_cache = self._mp_parameters()
        d,n = Y.rows,Y.cols
        if not independent_columns and n not in powers_cache:
            Rt = mp.eye(R.rows)
            powers = []
            for _ in range(n):
                Rt = Rt*R
                powers.append(Rt)
            powers_cache[n] = powers
        for layer in packed:
            if layer is None:
                continue
            if layer['heads']:
                Z = mp_normalize(Y,eps)
                if independent_columns or n == 1:
                    Y += layer['OVsum']*Z
                else:
                    out = mp.matrix(d,n)
                    for h in layer['heads']:
                        q,k = h['Q']*Z,h['K']*Z
                        for t,Rt in enumerate(powers_cache[n]):
                            qt,kt = Rt*q[:,t],Rt*k[:,t]
                            for a in range(R.rows):
                                q[a,t],k[a,t] = qt[a],kt[a]
                        values = h['OV']*Z
                        for t in range(n):
                            scores = [sum(q[a,t]*k[a,s] for a in range(R.rows))/mp.sqrt(R.rows) for s in range(t+1)]
                            mx = max(scores)
                            weights = [mp.exp(x-mx) for x in scores]
                            den = sum(weights)
                            for a in range(d):
                                out[a,t] += sum(weights[s]*values[a,s] for s in range(t+1))/den
                    Y += out
            if layer['G'] is not None:
                Z = mp_normalize(Y,eps)
                gates,ups = layer['G']*Z,layer['U']*Z
                for j in range(gates.rows):
                    for t in range(n):
                        gate = gates[j,t]
                        gates[j,t] = gate/(1+mp.exp(-gate))*ups[j,t]
                Y += layer['D']*gates
        return Y

    def query_mp(self, X):
        X = np.asarray(X,dtype=object)
        if X.ndim != 2:
            raise ValueError('input must have shape (d,n)')
        self.mp_calls += 1
        self.mp_scalar_calls += 1
        Y = self._mp_forward(mp_matrix(X))
        return np.array(Y.tolist(),dtype=object)

    def query_mp_batch(self,X):
        X = np.asarray(X,dtype=object)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        self.mp_calls += len(X)
        self.mp_batch_calls += 1
        if not len(X):
            return np.empty_like(X)
        if X.shape[2] == 1:
            Y = self._mp_forward(mp_matrix(X[:,:,0].T),independent_columns=True)
            return np.asarray(Y.tolist(),dtype=object).T[:,:,None]
        return np.stack([np.array(self._mp_forward(mp_matrix(x)).tolist(),dtype=object) for x in X])


def evaluation_components(layers, R):
    """EVALUATION ONLY: never passed to recover_* or RadialOracle."""
    result = []
    sublayers = []
    for ell, layer in enumerate(layers):
        for h in layer['heads']:
            result.append(lambda X, h=h: head_update(X,h,R))
            sublayers.append(2*ell)
        for u in layer['units']:
            result.append(lambda X, u=u: unit_update(X,u))
            sublayers.append(2*ell+1)
    return result, sublayers
