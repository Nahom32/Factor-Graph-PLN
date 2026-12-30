"""Matched two-row predictions on the native STV false-antecedent branch."""
from fractions import Fraction
from math import isfinite

from ..dependence import counts
from ..second_order import moment
from .protocol import PLAN


def reference(case):
    a, b = counts(case['batches'])
    pooled = tuple(map(sum, zip(a, b)))
    def raw(i, j):
        if case['design'] == 'shared':
            return moment(*pooled, i+j)
        return moment(*a, i)*moment(*b, j)

    c = Fraction(str(PLAN['fallback']))
    mean = c*(1-raw(1, 0)) + raw(1, 1)
    second = (c*c*(1-2*raw(1, 0)+raw(2, 0)) +
              2*c*(raw(1, 1)-raw(2, 1)) + raw(2, 2))
    return float(mean), float(second-mean**2)


def expression(case, method):
    a, b = counts(case['batches'])
    tied = case['design'] == 'shared'
    if tied:
        a = b = tuple(map(sum, zip(a, b)))

    def sentence(term, stats, stamp):
        k, n = stats
        return f'(Sentence ({term} (stv {k/n} {n/(n+1)})) ({"1 2" if tied else stamp}))'

    kb = f'({sentence("A", a, 1)} {sentence("(Implication A B)", b, 2)})'
    if method in ('Plugin', 'Jeffreys'):
        return f'(BP.run (STV.compile {kb} {method}) {PLAN["bp"]})'
    if method == 'Delta':
        return f'(STV.belief (STV.params {kb} Jeffreys) B)'

    # Untied projections cannot accept overlapping stamps. Keep their provenance
    # in the input record and pass anonymous marginal laws, never invented IDs.
    def row(key, stats, stamp):
        k, n = stats
        if tied:
            key, stamp = ('p', '1 2') if method == 'Joint' else (key, '')
        return f'(Row {key} ({stamp}) (Beta {k+.5} {n-k+.5}))'

    net = (f'((CPT A () ({row("p", a, 1)})) '
           f'(CPT B (A) ((Point {PLAN["fallback"]}) {row("q", b, 2)})))')
    if method == 'SOLBP':
        return f'(SOLBP.run {net} B () {PLAN["solbp"]})'
    solver = {'SOBP': 'SOBP.run', 'Joint': 'Dep.run'}[method]
    return f'({solver} {net} B ())'


def decode(method, answer):
    steps = None
    if method in ('Plugin', 'Jeffreys', 'SOLBP'):
        if answer[1] != 'Converged':
            raise ValueError(str(answer[1]))
        steps = int(answer[2])
    if method in ('Plugin', 'Jeffreys'):
        mu, var = next(b[2][1] for b in answer[4] if b[1] == 'B'), None
    elif method == 'Delta':
        _, mu, confidence = answer[2]
        var = mu*(1-mu)*(1-confidence)
    else:
        post = answer[-1] if method == 'SOLBP' else answer
        if post[:2] != ['Posterior', 'B'] or post[4] != 'Ok':
            raise ValueError(str(post))
        _, mu, var = post[5]
    if not 0 <= mu <= 1 or (var is not None and
                             (not isfinite(var) or not 0 <= var <= mu*(1-mu)+1e-12)):
        raise ValueError('invalid posterior')
    return mu, var, steps


def collect(home, source, output):
    import json
    import platform
    from hashlib import sha256
    from subprocess import TimeoutExpired
    from .cost import batch
    from .protocol import fixtures

    rows = fixtures()
    methods, size = PLAN['methods'], PLAN['batch_size']
    data = []
    for i in range(0, len(rows), size):
        block = rows[i:i+size]
        if len(block) != size or [r['fixed'] for r in block] != [True]+[False]*(size-1):
            raise ValueError('unexpected warm-up order')
        j = (i//size) % len(methods)
        for method in methods[j:]+methods[:j]:
            inputs = [expression(row, method) for row in block]
            try:
                results, peak = batch(home, source, inputs, PLAN['batch_timeout_s'])
                failure = None
            except (TimeoutExpired, ValueError) as exc:
                results, peak = [(None, None)]*size, None
                failure = type(exc).__name__ + str(exc)[-160:]
            for case, (ms, answer) in zip(block, results):
                mu, var = reference(case)
                item = dict(id=case['id'], method=method, reference=mu, reference_var=var,
                            ms=ms, peak_kib=peak, status=failure or 'ok')
                if not failure:
                    try:
                        m, v, steps = decode(method, answer)
                        item.update(mean=m, variance=v, sweeps=steps)
                        if method == 'Joint' and max(abs(mu-m), abs(var-v)) > PLAN['tolerance']:
                            item['status'] = 'reference mismatch'
                    except (IndexError, TypeError, ValueError, StopIteration) as exc:
                        item['status'] = 'invalid output '+str(exc)
                data.append(item)
            print(block[0]['id'], method, data[-1]['status'], flush=True)
    output.mkdir(exist_ok=True, parents=True)
    report = dict(host=platform.platform(), source_sha256=sha256(source.encode()).hexdigest(),
                  rows=data)
    (output/'raw.json').write_text(json.dumps(report, allow_nan=False, indent=1)+'\n')
