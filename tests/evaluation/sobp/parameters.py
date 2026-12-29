"""Jeffreys parameter laws for the independent reference calculations."""
from dataclasses import dataclass
from math import isfinite
from typing import Optional, Tuple

from .targets import Moments


@dataclass(frozen=True)
class Parameter:
    source: str
    shapes: Optional[Tuple[float, float]] = None
    point: Optional[float] = None

    def __post_init__(self):
        if self.shapes is None:
            if self.point is None or not 0 <= self.point <= 1:
                raise ValueError('invalid point mass')
        else:
            a, b = self.shapes
            if self.point is not None or not isfinite(a+b) or min(a, b) <= 0:
                raise ValueError('invalid Beta law')

    @property
    def moments(self):
        if self.shapes is None:
            return Moments(self.point, 0.)
        a, b = self.shapes
        p = a / (a+b)
        return Moments(p, p*(1-p)/(a+b+1))


def from_stv(strength, confidence):
    if not 0 <= strength <= 1 or not 0 <= confidence <= 1:
        raise ValueError('invalid STV')
    if confidence == 1:
        return Parameter('stv', point=strength)
    n = confidence / (1-confidence)
    return Parameter('stv', (.5 + strength*n, .5 + (1-strength)*n))


def from_counts(successes, trials):
    if type(successes) is not int or type(trials) is not int or not 0 <= successes <= trials:
        raise ValueError('expected integer counts with 0 <= successes <= trials')
    return Parameter('counts', (.5 + successes, .5 + (trials-successes)))
