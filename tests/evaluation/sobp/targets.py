"""Integrate conditional probabilities under an explicitly chosen parameter law."""
from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class Moments:
    mean: float
    variance: float

    @property
    def outcome_variance(self):
        return self.mean * (1 - self.mean)

    @property
    def conditional_noise(self):
        return self.outcome_variance - self.variance


def weighted(rows, policy):
    """Convert (mass, likelihood, conditional query probability) to weighted values."""
    if policy not in ('fixed', 'update'):
        raise ValueError('specify fixed or update')
    for mass, likelihood, q in rows:
        if not isfinite(mass) or mass < 0 or not 0 <= likelihood <= 1:
            raise ValueError('invalid mass or likelihood')
        if mass == 0:
            continue
        if likelihood == 0:
            if policy == 'fixed':
                raise ValueError('undefined conditional on positive parameter mass')
            continue
        if q is None or not 0 <= q <= 1:
            raise ValueError('invalid query probability')
        yield (mass if policy == 'fixed' else mass * likelihood), q


def summarize(rows, *, policy):
    return weighted_moments(list(weighted(rows, policy)))


def weighted_moments(samples):
    total = fsum(w for w, _ in samples)
    if not total:
        raise ValueError('no supported parameter mass')
    mean = fsum(w*q for w, q in samples) / total
    return Moments(mean, fsum(w*(q-mean)**2 for w, q in samples) / total)
