"""Public-query finite realizations of the paper's cubic Taylor coefficient.

These stencils only choose points and linear combinations of raw values on
the same sphere chart as the four-point implementation. They do not use
target parameters, analytic target intermediates, or expected decoder ranks.
They are optional numerical conventions; no stencil is an exact finite-query
replacement for the limiting derivative on arbitrary analytic functions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.polynomial import chebyshev


@dataclass(frozen=True)
class CubicStencil:
    name: str
    nodes: np.ndarray
    weights: np.ndarray
    exact_polynomial_degree: int
    construction: str

    def describe(self):
        return {
            'name': self.name, 'nodes': self.nodes.tolist(),
            'weights': self.weights.tolist(),
            'number_of_raw_points_per_direction': len(self.nodes),
            'radius': float(np.max(np.abs(self.nodes))),
            'exact_polynomial_degree': self.exact_polynomial_degree,
            'absolute_noise_l1_amplification': float(np.sum(np.abs(self.weights))),
            'iid_noise_l2_amplification': float(np.linalg.norm(self.weights)),
            'construction': self.construction,
        }


def four_point(tau=0.003):
    if tau <= 0:
        raise ValueError('tau must be positive')
    return CubicStencil(
        f'four_point_h{tau:g}', tau*np.array([-2., -1., 1., 2.]),
        np.array([-1., 2., -2., 1.])/(12*tau**3), 4,
        'Original symmetric four-point cubic coefficient; O(tau^2) truncation.')


def richardson(tau=0.1, levels=3):
    """Cancel the first levels-1 even-power errors of the four-point rule."""
    if tau <= 0 or levels < 1:
        raise ValueError('tau and levels must be positive')
    scales = 2.0**(-np.arange(levels))
    moment_matrix = scales[None, :]**(2*np.arange(levels)[:, None])
    target = np.zeros(levels)
    target[0] = 1
    coefficients = np.linalg.solve(moment_matrix, target)
    # Integer powers of two give exactly matching repeated float nodes.
    merged = {}
    for scale, coefficient in zip(scales, coefficients):
        stencil = four_point(tau*scale)
        for node, weight in zip(stencil.nodes, stencil.weights):
            merged[node] = merged.get(node, 0.0) + coefficient*weight
    nodes = np.array(sorted(merged))
    weights = np.array([merged[node] for node in nodes])
    return CubicStencil(
        f'richardson_L{levels}_h{tau:g}', nodes, weights, 2*levels+2,
        f'{levels} four-point scales tau/2^j; cancel powers tau^2 through tau^{2*(levels-1)}.')


def chebyshev_fit(radius=0.5, degree=11, number_of_nodes=24):
    """Fit only odd Chebyshev terms and extract their ordinary z^3 coefficient.

    Symmetric first-kind Chebyshev roots avoid querying zero and give a
    well-conditioned design. The evaluation weights are antisymmetrized
    explicitly so every even function cancels algebraically. All nodes remain
    strictly inside the requested chart radius.
    """
    if radius <= 0 or degree < 3 or degree % 2 != 1:
        raise ValueError('radius must be positive and degree must be odd >=3')
    if number_of_nodes <= degree or number_of_nodes % 2:
        raise ValueError('number_of_nodes must be even and greater than degree')
    positive = np.cos((np.arange(number_of_nodes//2)+.5)*np.pi/number_of_nodes)[::-1]
    normalized_nodes = np.concatenate([-positive[::-1], positive])
    odd = np.arange(1, degree+1, 2)
    design = chebyshev.chebvander(normalized_nodes, degree)[:, odd]
    extraction = np.array([
        chebyshev.cheb2poly(np.eye(degree+1)[j])[3] if j >= 3 else 0.0
        for j in odd])
    weights = np.linalg.lstsq(design.T, extraction, rcond=None)[0]
    weights = (weights-weights[::-1])/2/radius**3
    return CubicStencil(
        f'chebyshev_p{degree}_n{number_of_nodes}_R{radius:g}',
        radius*normalized_nodes, weights, degree+1,
        f'Least-squares fit of odd Chebyshev degrees 1..{degree} at {number_of_nodes} symmetric roots; extract t^3 coefficient.')


def estimate_curve(values, stencil):
    """Extract a cubic from values with the node axis first."""
    values = np.asarray(values)
    if values.shape[0] != len(stencil.nodes):
        raise ValueError('first values axis must match the stencil node count')
    # Pair positive and negative samples before summation, suppressing the
    # contribution from constant and even terms without subtracting fitted
    # polynomial coefficients from one another.
    n = len(stencil.nodes)//2
    odd_values = values[n:] - values[:n][::-1]
    return np.tensordot(stencil.weights[n:], odd_values, axes=(0, 0))


def estimate_sphere_cubics(values_fn, anchor, directions, d, stencil):
    """Query a raw-values callback on sphere points and extract each cubic.

    ``values_fn`` receives independent points of shape (batch,d), and must
    return raw response vectors of shape (batch,d). It may itself chunk the
    calls through the raw-transformer/radial-oracle route.
    """
    anchor, directions = np.asarray(anchor), np.asarray(directions)
    if np.any(stencil.nodes**2 >= d):
        raise ValueError('all stencil nodes must satisfy abs(t) < sqrt(d)')
    factors = np.sqrt(1-stencil.nodes**2/d)
    points = factors[None, :, None]*anchor[None, None, :] + stencil.nodes[None, :, None]*directions[:, None, :]
    values = np.asarray(values_fn(points.reshape(-1, d)))
    if values.shape != (len(directions)*len(stencil.nodes), d):
        raise ValueError('raw-values callback must return shape (batch,d)')
    values = values.reshape(len(directions), len(stencil.nodes), d)
    return estimate_curve(np.moveaxis(values, 1, 0), stencil)
