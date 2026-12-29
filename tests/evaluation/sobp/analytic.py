"""Exact predictive moments by integrating one and two copies of the same network."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod

from .targets import Moments


def predictive(network, query):
    """Unobserved query only. The two replicas share parameters, not outcomes."""
    if len(network.nodes) > 8:
        raise ValueError('analytic reference limited to eight binary variables')
    worlds = [terms for state, terms in network.worlds(query, {}) if state]

    def integral(terms):
        weight = Fraction(1)
        powers = Counter()
        for p, bit in terms:
            if isinstance(p, str):
                law = network.parameters[p]
                if law.shapes:
                    powers[p, bit] += 1
                    continue
                p = law.point
            value = Fraction(str(p))
            weight *= value if bit else 1-value
        for name, law in network.parameters.items():
            if law.shapes:
                a, b = (Fraction(str(x)) for x in law.shapes)
                i, j = powers[name, 1], powers[name, 0]
                # B(a+i,b+j) / B(a,b), also for repeated and complemented rows.
                weight *= prod(a+k for k in range(i)) * prod(b+k for k in range(j))
                weight /= prod(a+b+k for k in range(i+j))
        return weight

    mean = sum(map(integral, worlds))
    second = sum(integral(x+y) for x, y in product(worlds, repeat=2))
    return Moments(float(mean), float(second - mean**2))
