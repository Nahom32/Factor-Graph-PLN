"""Matched dependence controls with independent analytic and quadrature references."""
import csv
from math import fsum, sqrt

from test_elimination import evaluate
from .comparison import sobp
from .loopy import controls, OPTIONS

DESIGNS = ('independent', 'shared', 'correlated', 'opposite')


def coupling(name):
    # Three-point Gauss-Legendre rule on [0,1]. Both marginals stay uniform.
    axis = [(.5 - sqrt(.15), 5/18), (.5, 4/9), (.5 + sqrt(.15), 5/18)]
    if name == 'opposite':
        points = [(w, p, 1-p) for p, w in axis]
    else:
        points = [(w/2, p, p) for p, w in axis]
        points.extend((w*v/2, p, q) for p, w in axis for q, v in axis)
    return '(' + ' '.join(f'(Case {w} ((p {x}) (q {y})))' for w, x, y in points) + ')'


def reference(name, diagnostic):
    if not diagnostic:
        m, second = {'independent': (.25, 1/9), 'shared': (1/3, 1/5),
                     'correlated': (7/24, 7/45), 'opposite': (1/6, 1/30)}[name]
        return m, second - m*m

    from scipy.integrate import quad

    def moment(k):
        # P(B | C=1, p,q) = 2pq/(1+pq). Integrate under the original law.
        def f(t):
            return (2*t/(1+t))**k

        def integral(g):
            value, err = quad(g, 0, 1, epsabs=1e-12, epsrel=1e-12)
            if err > 1e-11:
                raise ArithmeticError('reference integration uncertainty')
            return value

        if name == 'opposite':
            return integral(lambda p: f(p*(1-p)))
        shared = integral(lambda p: f(p*p))
        if name == 'shared':
            return shared
        free = integral(lambda p: integral(lambda q: f(p*q)))
        return free if name == 'independent' else fsum([free, shared])/2

    mean = moment(1)
    return mean, moment(2) - mean**2


def jobs():
    for diagnostic in (False, True):
        obs = '((C 1 99))' if diagnostic else '()'
        extra = ' (CPT C (B) ((Point 0.5) (Point 1)))' if diagnostic else ''
        def network(row):
            return ('((CPT A () ((Row p (7) (Beta 1 1)))) '
                    f'(CPT B (A) ((Point 0) (Row {row} (Beta 1 1)))){extra})')
        independent = network('q (8)')
        baseline = f'(SOLBP.run {independent} B {obs} {OPTIONS})'
        for name in DESIGNS:
            if name in ('independent', 'shared'):
                net = independent if name == 'independent' else network('p (7)')
                joint = f'(Dep.run {net} B {obs})'
            else:
                joint = f'(Dep.joint {network("q (7 8)")} B {obs} {coupling(name)})'
            label = name + ('-diagnostic' if diagnostic else '')
            yield label, baseline, joint, reference(name, diagnostic)
    _, _, model, target, evidence = next(r for r in controls() if r[0] == 'xor')
    yield ('xor', sobp(model, target, evidence, OPTIONS),
           sobp(model, target, evidence).replace('SOBP.run', 'Dep.run'), (0., 0.))


def compare(execute):
    plan = list(jobs())
    # Identical baseline requests are evaluated once.
    expressions = list(dict.fromkeys(expr for _, a, b, _ in plan for expr in (a, b)))
    outputs = dict(zip(expressions, evaluate(execute, *expressions)))
    rows = []
    for name, baseline, joint, (mu, var) in plan:
        result = outputs[baseline]
        if result[1] != 'Converged':
            raise ValueError((name, result))
        row = dict(case=name, reference_mean=mu, reference_variance=var)
        for label, answer in [('baseline', result[-1]), ('joint', outputs[joint])]:
            if answer[0] != 'Posterior' or answer[4] != 'Ok':
                raise ValueError((name, answer))
            _, m, v = answer[-1]
            row.update({label+'_mean': m, label+'_variance': v,
                        label+'_mean_bias': m-mu, label+'_variance_bias': v-var})
        rows.append(row)
    return rows


def collect(execute, output):
    rows = compare(execute)
    output.mkdir(exist_ok=True, parents=True)
    path = output/'dependence.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} matched controls written to {path}')
