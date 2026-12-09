"""Sections 3 and 6: extract G0/G1 from raw F(eta X)-eta X only.

Finite extrapolation is an IMPLEMENTATION CHOICE absent from sections 2--6.
Every radial node is a true raw F query, including in batch mode. Only public
query capabilities are accepted; this module does not inspect target weights.
"""
from functools import lru_cache
import numpy as np
import mpmath as mp


@lru_cache(maxsize=32)
def _float_weights(nodes):
    eta = np.asarray(nodes,dtype=np.float64)
    base = float(np.min(eta))
    V = np.vander(base/eta,N=len(eta),increasing=True)
    weights = np.linalg.inv(V)
    V.setflags(write=False)
    weights.setflags(write=False)
    return base,V,weights


def _mp_number(value):
    if isinstance(value,(float,np.floating)):
        return mp.mpf(float(value))
    if isinstance(value,np.integer):
        return mp.mpf(int(value))
    return mp.mpf(value)


@lru_cache(maxsize=32)
def _mp_weights(nodes,precision):
    # Precision is part of the key; cached low-precision coefficients are never
    # reused when the caller requests a higher precision.
    with mp.workprec(precision):
        etas = tuple(_mp_number(e) for e in nodes)
        base = min(etas)
        W = mp.matrix([[(base/e)**p for p in range(len(etas))] for e in etas])**-1
        return etas,base,tuple(W[0,i] for i in range(len(etas))),tuple(W[1,i]*base for i in range(len(etas)))


def _batch_capability(query,name):
    capability = getattr(query,name,None)
    if capability is None:
        capability = getattr(getattr(query,'__self__',None),name,None)
    return capability


class RadialOracle:
    """Raw radial extrapolation, with scalar and (batch,d,n) batch APIs.

    Existing positional arguments are unchanged. ``query_batch`` and
    ``query_mp_batch`` are optional public raw-query capabilities; a RawOracle
    passed as ``query`` is detected automatically. ``batch_size`` bounds the
    number of raw sequences per batch call (each input requires all six default
    nodes). ``g0_calls``/``g0_mp_calls`` include scalar-equivalent batch inputs.
    """
    def __init__(self, query, query_mp=None, eta=(64,128,256,512,1024,2048), dps=80,
                 *, query_batch=None, query_mp_batch=None, batch_size=8192):
        self.query,self.query_mp = query,query_mp
        self.query_batch = query_batch if query_batch is not None else _batch_capability(query,'query_batch')
        self.query_mp_batch = query_mp_batch if query_mp_batch is not None else _batch_capability(query_mp,'query_mp_batch')
        self.eta = np.asarray(eta,dtype=np.float64)
        if self.eta.ndim != 1 or len(self.eta)<2 or np.any(~np.isfinite(self.eta)) or np.any(self.eta<=0) or len(np.unique(self.eta))!=len(self.eta):
            raise ValueError('eta needs at least two distinct positive finite nodes')
        self._nodes = tuple(float(e) for e in self.eta)
        self.base,self.V,self.weights = _float_weights(self._nodes)
        self.dps = dps
        self.batch_size = int(batch_size)
        if self.batch_size < len(self.eta):
            raise ValueError('batch_size must be at least the number of radial nodes')
        self.g0_calls = self.g1_calls = self.g0_mp_calls = 0
        self.g0_batch_calls = self.g0_mp_batch_calls = 0
        self.cache = {}

    @property
    def counters(self):
        return {'g0_float64_scalar_equivalent':self.g0_calls,
                'g1_float64_scalar_equivalent':self.g1_calls,
                'g0_mp_scalar_equivalent':self.g0_mp_calls,
                'g0_float64_batch_calls':self.g0_batch_calls,
                'g0_mp_batch_calls':self.g0_mp_batch_calls}

    def coefficients_batch(self,X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        out0,out1 = np.empty_like(X),np.empty_like(X)
        step = max(1,self.batch_size//len(self.eta))
        for start in range(0,len(X),step):
            block = X[start:start+step]
            points = self.eta[:,None,None,None]*block[None]
            flat = points.reshape((-1,)+X.shape[1:])
            if self.query_batch is None:
                values = np.stack([self.query(x) for x in flat])
            else:
                values = np.asarray(self.query_batch(flat),dtype=np.float64)
            if values.shape != flat.shape:
                raise ValueError('raw batch oracle returned incorrect shape')
            residuals = (values-flat).reshape(points.shape)
            out0[start:start+step] = np.tensordot(self.weights[0],residuals,axes=(0,0))
            out1[start:start+step] = self.base*np.tensordot(self.weights[1],residuals,axes=(0,0))
        return out0,out1

    def coefficients(self, X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 2:
            raise ValueError('input must have shape (d,n)')
        c0,c1 = self.coefficients_batch(X[None])
        return c0[0],c1[0]

    def g0(self, X):
        self.g0_calls += 1
        return self.coefficients(X)[0]

    def g0_batch(self,X):
        X = np.asarray(X,dtype=np.float64)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        self.g0_calls += len(X)
        self.g0_batch_calls += 1
        return self.coefficients_batch(X)[0]

    def g1(self, X):
        self.g1_calls += 1
        return self.coefficients(X)[1]

    def coefficients_mp_batch(self,X):
        if self.query_mp is None and self.query_mp_batch is None:
            raise ValueError('No raw high precision oracle supplied')
        X = np.asarray(X,dtype=object)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        with mp.workdps(self.dps):
            Xm = np.empty(X.shape,dtype=object)
            for index in np.ndindex(X.shape):
                Xm[index] = _mp_number(X[index])
            nodes,base,w0,w1 = _mp_weights(self._nodes,mp.mp.prec)
            out0,out1 = np.empty_like(Xm),np.empty_like(Xm)
            step = max(1,self.batch_size//len(nodes))
            for start in range(0,len(X),step):
                block = Xm[start:start+step]
                points = np.stack([e*block for e in nodes])
                flat = points.reshape((-1,)+X.shape[1:])
                if self.query_mp_batch is None:
                    values = np.stack([self.query_mp(x) for x in flat])
                else:
                    values = np.asarray(self.query_mp_batch(flat),dtype=object)
                if values.shape != flat.shape:
                    raise ValueError('raw mp batch oracle returned incorrect shape')
                residuals = (values-flat).reshape(points.shape)
                z0,z1 = np.zeros(block.shape,dtype=object),np.zeros(block.shape,dtype=object)
                for i in range(len(nodes)):
                    z0 += w0[i]*residuals[i]
                    z1 += w1[i]*residuals[i]
                out0[start:start+step],out1[start:start+step] = z0,z1
            return out0,out1

    def coefficients_mp(self, X):
        X = np.asarray(X,dtype=object)
        if X.ndim != 2:
            raise ValueError('input must have shape (d,n)')
        c0,c1 = self.coefficients_mp_batch(X[None])
        return [c0[0],c1[0]]

    def g0_mp(self, X):
        self.g0_mp_calls += 1
        return self.coefficients_mp(X)[0]

    def g0_mp_batch(self,X):
        X = np.asarray(X,dtype=object)
        if X.ndim != 3:
            raise ValueError('batch input must have shape (batch,d,n)')
        self.g0_mp_calls += len(X)
        self.g0_mp_batch_calls += 1
        return self.coefficients_mp_batch(X)[0]

    def g1_high_precision(self, X):
        return np.array(self.coefficients_mp(X)[1],dtype=float)
