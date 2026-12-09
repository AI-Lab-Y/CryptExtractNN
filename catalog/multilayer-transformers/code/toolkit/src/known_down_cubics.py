"""Optional Section 4 completion factor using known down directions.

The optional known_down_joint completion protocol solves an exact sampled
representation of the main paper's cubic down-basis equation.
Input planes, down directions, cubic values and perturbation axes are already
recovered quantities; no target parameter access is accepted here.
"""
import math
import numpy as np
from scipy.linalg import svd


class KnownDownCubicFactor:
    """Fit two scalar cubic coefficients per neuron across all output channels.

    y(z) = sum_j down_j * (c_j0*a_j(z)^3+c_j1*a_j(z)^2*b_j(z))
           + ||z||^2 * L z.
    Project sample rows off ||z||^2*z to eliminate unknown L. The retained
    matrix has (N-k)*d rows and 2*m columns. Numerical rank must be measured.
    """
    def __init__(self, planes, downs, axes, directions, rank_rtol=1e-10):
        self.axes=np.asarray(axes,dtype=int)
        self.directions=np.asarray(directions,dtype=float)
        self.downs=np.asarray(downs,dtype=float)
        self.m,self.d=self.downs.shape
        self.n,self.k=self.directions.shape
        if len(planes)!=self.m or self.k!=len(self.axes):
            raise ValueError('inconsistent known-down cubic dimensions')
        if self.n<=self.k:
            raise ValueError('need more directions than nuisance coordinates')
        av=np.stack([np.asarray(a)[self.axes] for a,b in planes])
        bv=np.stack([np.asarray(b)[self.axes] for a,b in planes])
        adot=self.directions@av.T; bdot=self.directions@bv.T
        self.templates=np.empty((self.n,2*self.m))
        self.templates[:,0::2]=adot**3
        self.templates[:,1::2]=adot**2*bdot
        self.nuisance=np.sum(self.directions**2,axis=1)[:,None]*self.directions
        Q,R=np.linalg.qr(self.nuisance,mode='complete')
        nuisance_s=np.linalg.svd(R[:self.k],compute_uv=False)
        nuisance_rank=int(np.sum(nuisance_s>rank_rtol*nuisance_s[0]))
        if nuisance_rank!=self.k:
            raise ValueError('rho-times-linear sampled nuisance lacks full column rank')
        self.projector=Q[:,self.k:].T
        scalar=self.projector@self.templates
        down_columns=np.repeat(self.downs,2,axis=0)
        A=np.einsum('nc,cd->ndc',scalar,down_columns).reshape((self.n-self.k)*self.d,2*self.m)
        self.norms=np.linalg.norm(A,axis=0)
        if np.any(self.norms==0):
            raise ValueError('known-down cubic design has a zero column')
        A/=self.norms[None]
        self.U,self.s,self.Vh=svd(A,full_matrices=False,check_finite=False)
        self.rank=int(np.sum(self.s>rank_rtol*self.s[0]))
        self.threshold=float(rank_rtol*self.s[0])
        self.design=A
        self.diagnostics={'method':'known_down_vector_cubic_fit','directions':self.n,
            'matrix_shape':list(A.shape),'rank':self.rank,'expected_rank':2*self.m,
            'threshold':self.threshold,'singular_values':self.s.tolist(),
            'equilibrated_condition':float(self.s[0]/self.s[-1]),
            'nuisance_rank':nuisance_rank,'nuisance_columns_per_output':self.k,
            'column_norms':self.norms.tolist(),
            'scope':'sampled cubic down-basis equation; known recovered down directions; no hidden coefficients'}
        if self.rank!=2*self.m:
            raise ValueError(f'known-down cubic design rank {self.rank}, expected {2*self.m}')

    def solve(self, values):
        values=np.asarray(values,dtype=float)
        if values.shape!=(self.n,self.d) or not np.all(np.isfinite(values)):
            raise ValueError('cubic values require finite shape (directions, d)')
        y=(self.projector@values).ravel()
        gamma=self.Vh.T@((self.U.T@y)/self.s)
        coefficients=gamma/self.norms
        predicted=self.design@gamma
        residual=float(np.linalg.norm(predicted-y)/max(np.linalg.norm(y),1e-300))
        # Distinguish the projected residual from the full cubic residual.
        scalar=self.templates*coefficients[None]
        full=scalar@np.repeat(self.downs,2,axis=0)
        nuisance_coeff=np.linalg.lstsq(self.nuisance,values-full,rcond=None)[0]
        fitted=full+self.nuisance@nuisance_coeff
        full_residual=float(np.linalg.norm(fitted-values)/max(np.linalg.norm(values),1e-300))
        return coefficients,{'projected_relative_residual':residual,
                             'full_relative_residual':full_residual}


def completion_direction_count(m,d,k):
    """Fourfold row oversampling, plus the k nuisance sample dimensions."""
    return max(64,k+math.ceil(8*m/d))
