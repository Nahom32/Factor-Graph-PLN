"""Independent deterministic and stochastic outer integration of conditional solves."""
from dataclasses import dataclass
from itertools import product
from math import fsum, isfinite, prod, sqrt
from random import Random

from .targets import Moments, summarize, weighted, weighted_moments


def _axis(law, order):
    if law.shapes is None:
        return [(law.point, 1.)]
    from scipy.special import roots_jacobi
    a, b = law.shapes
    # x = 2p-1 gives Jacobi weight (1-x)^(b-1) (1+x)^(a-1).
    nodes, weights = roots_jacobi(order, b-1, a-1)
    total = fsum(weights)
    if not isfinite(total) or total <= 0:
        raise ArithmeticError('unusable Jacobi weights')
    return [(float((x+1)/2), float(w/total)) for x, w in zip(nodes, weights)]


def integrate(network, query, evidence, *, policy, order=16, max_points=65536):
    """Tensor Gauss-Jacobi quadrature, one axis per distinct uncertain parameter."""
    laws = network.parameters
    dimensions = sum(law.shapes is not None for law in laws.values())
    if type(order) is not int or order < 1 or order**dimensions > max_points:
        raise ValueError('invalid order or quadrature budget exceeded')
    solve = network.evaluator(query, evidence)
    axes = [_axis(law, order) for law in laws.values()]

    def rows():
        for point in product(*axes):
            draw = {key: x for key, (x, _) in zip(laws, point)}
            yield prod(w for _, w in point), *solve(draw)

    return summarize(rows(), policy=policy)


@dataclass(frozen=True)
class Estimate:
    moments: Moments
    mean_se: float
    variance_se: float
    effective_draws: float
    draws: int
    seed: int


def sample(network, query, evidence, *, policy, draws, seed):
    """Self-normalized importance sampling and first-order Monte Carlo errors."""
    if type(draws) is not int or draws < 2 or type(seed) is not int:
        raise ValueError('need an integer seed and at least two draws')
    solve = network.evaluator(query, evidence)
    rng = Random(seed)

    def rows():
        for _ in range(draws):
            draw = {key: rng.betavariate(*law.shapes) if law.shapes else law.point
                    for key, law in sorted(network.parameters.items())}
            yield 1., *solve(draw)

    points = list(weighted(rows(), policy))
    if len(points) < 2:
        raise ValueError('insufficient supported draws for Monte Carlo uncertainty')
    moments = weighted_moments(points)
    total = fsum(w for w, _ in points)
    centered = [(w/total, q-moments.mean) for w, q in points]
    ess = 1/fsum(w*w for w, _ in centered)

    def se(influence):
        return sqrt(draws/(draws-1)*fsum((w*influence(d))**2 for w, d in centered))

    return Estimate(moments, se(lambda d: d), se(lambda d: d*d-moments.variance),
                    ess, draws, seed)
