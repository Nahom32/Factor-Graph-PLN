"""SOLBP controls with fixed parameter laws, exact conditional solves and quadrature."""
import csv

from test_elimination import evaluate
from .comparison import sobp
from .integration import integrate
from .network import Network, Node
from .parameters import Parameter

OPTIONS = '150 1e-9 1e-10 0.8'


def controls():
    uniform = Parameter('prior', (1, 1))
    a = Node('A', (), ('p',))
    chain = Network([a, Node('B', ('A',), (.5, 1))], {'p': uniform})
    yield 'predictive', 'tree', chain, 'B', {}
    yield 'diagnostic', 'tree', chain, 'A', {'B': 1}
    product = Network([a, Node('B', ('A',), (0, 'q'))], {'p': uniform, 'q': uniform})
    yield 'product', 'tree', product, 'B', {}

    xor = Network([a, Node('B', ('A',), (0, 1)), Node('C', ('A',), (0, 1)),
                   Node('D', ('B', 'C'), (0, 1, 1, 0))], {'p': Parameter('prior', (2, 2))})
    yield 'xor', 'loop', xor, 'D', {}

    # Two paths from A to D. Keep CPT means identical across prior strengths.
    for label, prior in [('fixed', Parameter('fixed', point=.5)),
                         ('wide', uniform), ('narrow', Parameter('prior', (20, 20)))]:
        diamond = Network([a, Node('B', ('A',), (.1, .9)), Node('C', ('A',), (.2, .8)),
                           Node('D', ('B', 'C'), (.15, .35, .45, .95))], {'p': prior})
        yield 'diamond-'+label, 'loop', diamond, 'A', {'D': 1}

    # Two latent parents with two observed children create a four-cycle.
    parallel = Network([a, Node('B', (), ('q',)),
                        Node('C', ('A', 'B'), (.3, .45, .5, .8)),
                        Node('D', ('A', 'B'), (.25, .5, .55, .7))],
                       {'p': Parameter('prior', (3, 2)), 'q': Parameter('prior', (2, 3))})
    for bit in (0, 1):
        yield f'parallel-{bit}', 'loop', parallel, 'A', {'C': 1, 'D': bit}


def compare(execute):
    plan = list(controls())
    trees, expressions = {}, []
    for name, topology, model, target, evidence in plan:
        expressions.append(sobp(model, target, evidence, OPTIONS))
        if topology == 'tree':
            trees[name] = sobp(model, target, evidence)
    results = evaluate(execute, *expressions, *trees.values())
    baseline = dict(zip(trees, results[len(plan):]))
    rows = []
    for (name, topology, model, target, evidence), result in zip(plan, results):
        reference = integrate(model, target, evidence, order=24, policy='fixed')
        check = integrate(model, target, evidence, order=16, policy='fixed')
        if max(abs(reference.mean-check.mean), abs(reference.variance-check.variance)) > 1e-12:
            raise ValueError('quadrature disagreement on '+name)
        tag, status, sweeps, dm, dv, support, covariance, posterior = result
        if tag != 'SOLBP' or bool(posterior) != (status == 'Converged'):
            raise ValueError('unexpected result on '+name)
        row = dict(case=name, topology=topology, target=target, evidence=str(evidence),
                   status=status, sweeps=int(sweeps), mean_residual=dm, covariance_residual=dv,
                   support=support, covariance=covariance, reference_mean=reference.mean,
                   reference_variance=reference.variance, mean=None, variance=None,
                   mean_error=None, variance_error=None, sobp_mean=None, sobp_variance=None)
        for method, output in [('solbp', posterior), ('sobp', baseline.get(name))]:
            if not output:
                continue
            if output[:2] != ['Posterior', target] or output[4] != 'Ok':
                raise ValueError('invalid posterior on '+name)
            _, m, v = output[5]
            if method == 'solbp':
                row.update(mean=m, variance=v, mean_error=abs(m-reference.mean),
                           variance_error=abs(v-reference.variance))
            else:
                row.update(sobp_mean=m, sobp_variance=v)
        rows.append(row)
    return rows


def collect(execute, output):
    rows = compare(execute)
    output.mkdir(parents=True, exist_ok=True)
    path = output/'solbp-comparison.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} controls written to {path}')
