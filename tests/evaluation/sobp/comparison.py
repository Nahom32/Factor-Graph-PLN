"""Small reproducible SOBP controls. No held-out inputs or tuned tolerances."""
import csv
from pathlib import Path

from test_elimination import evaluate
from .analytic import predictive
from .integration import integrate
from .network import Network, Node
from .parameters import from_counts
from .targets import Moments


def controls(numerical):
    for n in (0, 2, 10, 100):
        law = from_counts(n//2, n)
        model = Network([Node('A', (), ('p',)), Node('B', ('A',), (.5, 1))], {'p': law})
        yield 'predictive', n, model, 'B', {}, 'analytic'
        if numerical:
            yield 'diagnostic', n, model, 'A', {'B': 1}, 'quadrature'

    # Each incoming parent is reused across multiple assignments in this table.
    model = Network([Node('A', (), ('p',)), Node('B', (), ('q',)),
                     Node('C', ('A', 'B'), (.1, 'r', .8, .9))],
                    {'p': from_counts(1, 3), 'q': from_counts(3, 4), 'r': from_counts(2, 5)})
    yield 'uncertain-collider', None, model, 'C', {}, 'analytic'

    a = Node('A', (), (.3,))
    b = Node('B', ('A',), (.1, .85))
    for name, nodes, queries in [
        ('chain', [a, b], [('B', {}), ('A', {'B': 1})]),
        ('fork', [a, b, Node('C', ('A',), (.2, .7))],
         [('C', {'B': 0}), ('A', {'B': 1, 'C': 0})]),
        ('collider', [a, Node('B', (), (.6,)), Node('C', ('A', 'B'), (.1, .4, .7, .9))],
         [('C', {}), ('A', {'C': 1, 'B': 0})]),
    ]:
        for target, evidence in queries:
            yield name, None, Network(nodes, {}), target, evidence, 'BP.run'


def sobp(model, target, evidence, options=None):
    def row(p):
        if isinstance(p, str):
            law = model.parameters[p]
            if law.shapes is None:
                return f'(Row {p} () (Point {law.point}))'
            a, b = law.shapes
            return f'(Row {p} () (Beta {a} {b}))'
        return f'(Point {p})'

    tables = [f'(CPT {node.name} ({" ".join(node.parents)}) ({" ".join(map(row, node.rows))}))'
              for node in model.nodes]
    observations = ' '.join(f'({x} {v} {i})' for i, (x, v) in enumerate(evidence.items()))
    inputs = f'({" ".join(tables)}) {target} ({observations})'
    if options is not None:
        return f'(SOLBP.run {inputs} {options})'
    return f'(SOBP.run {inputs})'


def scalar(model, evidence):
    def table(rows):
        if len(rows) == 1:
            return f'({1-rows[0]} {rows[0]})'
        mid = len(rows)//2
        return f'({table(rows[:mid])} {table(rows[mid:])})'

    factors = []
    for node in model.nodes:
        scope = ' '.join(f'({x} 2)' for x in node.parents + (node.name,))
        factors.append(f'(Factor ({scope}) {table(node.rows)})')
    for x, bit in evidence.items():
        factors.append(f'(Factor (({x} 2)) ({1-bit} {bit}))')
    return f'(BP.run ({" ".join(factors)}) 30 1e-13 1)'


def compare(execute, numerical=True):
    plan = list(controls(numerical))
    expressions = [sobp(net, x, e) for _, _, net, x, e, _ in plan]
    expressions.extend(scalar(net, e) for _, _, net, _, e, ref in plan if ref == 'BP.run')
    results = iter(evaluate(execute, *expressions))
    posteriors = [next(results) for _ in plan]
    rows = []
    for (name, n, net, x, e, ref), result in zip(plan, posteriors):
        if result[:2] != ['Posterior', x] or result[4] != 'Ok':
            raise ValueError((name, result))
        _, m, v = result[5]
        if ref == 'BP.run':
            _, state, _, _, beliefs = next(results)
            if state != 'Converged':
                raise ValueError('scalar reference did not converge')
            truth = Moments(next(p[1] for _, y, p in beliefs if y == x), 0.)
        elif ref == 'analytic':
            truth = predictive(net, x)
        else:
            truth = integrate(net, x, e, policy='fixed', order=32)
            check = integrate(net, x, e, policy='fixed', order=16)
            if max(abs(check.mean-truth.mean), abs(check.variance-truth.variance)) > 1e-12:
                raise ValueError('unstable quadrature')
        rows.append(dict(case=name, trials=n, target=x, evidence=str(e), reference=ref,
                         mean=m, variance=v, reference_mean=truth.mean,
                         reference_variance=truth.variance, mean_error=abs(m-truth.mean),
                         variance_error=abs(v-truth.variance)))
    return rows


def collect(execute, output: Path):
    rows = compare(execute)
    output.mkdir(exist_ok=True, parents=True)
    path = output/'sobp-comparison.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} controls written to {path}')
