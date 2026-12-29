"""Finite scenario reference for uncertain potentials, independent of the BN solver."""
from fractions import Fraction
from math import isfinite, prod

from reference import assignments, lookup
from .targets import summarize


def potential(scope, values):
    if not scope:
        if not isinstance(values, (float, int)) or not isfinite(values) or values < 0:
            raise ValueError('expected a nonnegative finite potential')
        return Fraction(str(values))
    if not isinstance(values, (list, tuple)) or len(values) != scope[0][1]:
        raise ValueError('potential shape mismatch')
    return tuple(potential(scope[1:], row) for row in values)


def conditional(factors, query, state, evidence):
    domains, tables = {}, []
    for tag, axes, values in factors:
        scope = [x for x, _ in axes]
        if tag != 'Factor' or len(set(scope)) != len(scope):
            raise ValueError('invalid factor')
        for x, n in axes:
            if n < 1 or int(n) != n or domains.setdefault(x, int(n)) != n:
                raise ValueError('invalid or inconsistent domain')
        tables.append((scope, potential(axes, values)))
    for x, bit in [(query, state), *evidence.items()]:
        if x not in domains or bit not in range(domains[x]):
            raise ValueError('invalid query or evidence')
    if prod(domains.values()) > 100000:
        raise ValueError('small-model enumeration budget exceeded')
    z = observed = event = Fraction(0)
    for assignment in assignments(domains):
        mass = prod(lookup(t, s, assignment) for s, t in tables)
        z += mass
        if all(assignment[x] == bit for x, bit in evidence.items()):
            observed += mass
            if assignment[query] == state:
                event += mass
    if not z:
        raise ValueError('undefined draw with zero partition function')
    return domains, observed/z, event/observed if observed else None


def reference(draws, query, state, evidence, policy):
    """Calculate Z, evidence mass and query mass separately within each draw."""
    expected = None
    rows = []
    for weight, factors in draws:
        if not isfinite(weight) or weight <= 0:
            raise ValueError('expected a positive scenario weight')
        domains, likelihood, q = conditional(factors, query, state, evidence)
        if expected is not None and domains != expected:
            raise ValueError('incompatible draw domains')
        expected = domains
        rows.append((weight, likelihood, q))
    return summarize(rows, policy=policy)
