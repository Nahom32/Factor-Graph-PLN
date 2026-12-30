"""Normalized binary messages and posteriors, distinct from native sentences."""
from dataclasses import dataclass
from typing import Optional, Tuple

from .targets import Moments


def _ids(values, kind):
    if not isinstance(values, tuple) or any(type(v) is not kind for v in values):
        raise ValueError('invalid identifiers')
    if len(set(values)) != len(values):
        raise ValueError('duplicate identifiers')


class _Binary:
    def __post_init__(self):
        if not isinstance(self.target, str) or not self.target:
            raise ValueError('missing target')
        _ids(self.parameter_ids, str)
        _ids(self.evidence_ids, int)
        if '' in self.parameter_ids:
            raise ValueError('empty parameter ID')
        if self.status not in ('ok', 'limit', 'unsupported', 'impossible', 'numerical_failure'):
            raise ValueError('unknown solver status')
        if self.status != 'ok':
            if self.moments is not None:
                raise ValueError('failed result cannot supply moments')
            return
        if not isinstance(self.moments, Moments):
            raise ValueError('expected probability moments')
        m = self.moments
        if not 0 <= m.mean <= 1 or not 0 <= m.variance <= m.outcome_variance + 1e-15:
            raise ValueError('infeasible probability moments')

    @property
    def covariance(self):
        if self.moments is None:
            return None
        v = self.moments.variance
        return ((v, -v), (-v, v))


@dataclass(frozen=True)
class Message(_Binary):
    source: str
    target: str
    parameter_ids: Tuple[str, ...]
    evidence_ids: Tuple[int, ...]
    status: str
    moments: Optional[Moments]

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.source, str) or not self.source or self.source == self.target:
            raise ValueError('invalid directed edge')


@dataclass(frozen=True)
class Posterior(_Binary):
    target: str
    parameter_ids: Tuple[str, ...]
    evidence_ids: Tuple[int, ...]
    status: str
    moments: Optional[Moments]
