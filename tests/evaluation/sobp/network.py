"""Binary conditional tables for independent control calculations."""
from dataclasses import dataclass
from itertools import product
from math import exp, fsum, prod
from typing import Tuple, Union

from .parameters import Parameter


@dataclass(frozen=True)
class Node:
    name: str
    parents: Tuple[str, ...]
    # P(node=1) in lexicographic parent-state order. Strings refer to parameter IDs.
    rows: Tuple[Union[float, str], ...]


class Network:
    def __init__(self, nodes, parameters):
        self.nodes = tuple(nodes)
        self.parameters = dict(parameters)
        names, used = set(), set()
        for node in self.nodes:
            if not isinstance(node.name, str) or not node.name or node.name in names:
                raise ValueError('invalid node name')
            parents = set(node.parents)
            if not parents <= names or len(parents) != len(node.parents):
                raise ValueError('expected distinct parents in topological order')
            if len(node.rows) != 2**len(parents):
                raise ValueError('missing conditional rows')
            for p in node.rows:
                if isinstance(p, str) and p:
                    used.add(p)
                elif not isinstance(p, (int, float)) or not 0 <= p <= 1:
                    raise ValueError('invalid probability')
            names.add(node.name)
        if used != self.parameters.keys() or not all(
                isinstance(v, Parameter) for v in self.parameters.values()):
            raise ValueError('parameter declarations must exactly match the table IDs')
        self.names = names

    def worlds(self, query, evidence):
        """Enumerate small controls, selecting table entries before parameter draws."""
        self._validate(query, evidence)
        free = [n.name for n in self.nodes if n.name not in evidence]
        for bits in product((0, 1), repeat=len(free)):
            states = {**evidence, **dict(zip(free, bits))}
            terms = []
            for node in self.nodes:
                index = 0
                for parent in node.parents:
                    index = 2*index + states[parent]
                terms.append((node.rows[index], states[node.name]))
            yield states[query], terms

    def _validate(self, query, evidence):
        if query not in self.names or not evidence.keys() <= self.names:
            raise ValueError('unknown query or evidence')
        if any(v not in (0, 1) for v in evidence.values()):
            raise ValueError('nonbinary observation')

    def evaluator(self, query, evidence):
        self._validate(query, evidence)
        if len(self.nodes) - len(evidence) > 10:
            return self._elimination(query, evidence)
        worlds = list(self.worlds(query, evidence))

        def evaluate(draw):
            masses = [[], []]
            for state, terms in worlds:
                probabilities = [(draw.get(p, p), bit) for p, bit in terms]
                weights = [v if bit else 1-v for v, bit in probabilities]
                mass = prod(weights)
                if not mass and all(weights):
                    raise ArithmeticError('underflow in world probability')
                masses[state].append(mass)
            a, b = map(fsum, masses)
            z = a + b
            return min(1., z), b/z if z else None

        return evaluate

    def _elimination(self, query, evidence):
        from fgscale.importers import Factor, Model, Variable
        from ..uai_tuning import solve
        variables = [Variable(n.name, ('0', '1')) for n in self.nodes]

        def evaluate(draw):
            factors = []
            for n in self.nodes:
                values = []
                for p in n.rows:
                    v = draw.get(p, p)
                    values.extend((1-v, v))
                factors.append(Factor(n.name, n.parents + (n.name,), values))
            model = Model('sobp', variables, factors, evidence.items())
            log_z, rows, _ = solve(model)
            if rows is None:
                return 0., None
            z = exp(log_z)
            if not z:
                raise ArithmeticError('underflow in evidence mass')
            return min(1., z), evidence[query] if query in evidence else rows[query][1]

        return evaluate
