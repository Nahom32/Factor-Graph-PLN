"""Pair successful IDs, separating latent coverage from binary prediction."""
import csv
import json
from math import log, log1p
from statistics import mean, median

from test_elimination import evaluate
from ..trials import stream
from .protocol import PLAN, ROOT, fixtures


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def target(row):
    truth = row['truth']
    p, q = truth['theta']
    a, b = truth['future']
    c = PLAN['fallback']
    if not a:
        b = int(stream(row['id'], row['replicate'], 'false-antecedent').random() < c)
    return p*q + c*(1-p), b


def losses(p, label):
    clip = PLAN['clip']
    safe = max(clip, min(1-clip, p))
    return (p-label)**2, -log(safe) if label else -log1p(-safe)


def collect(execute, folder):
    cases = {r['id']: r for r in fixtures()}
    methods = PLAN['methods']
    records = json.loads((folder/'raw.json').read_text())['rows']
    index = {(r['id'], r['method']): r for r in records}
    if len(index) != len(records) or set(index) != {(i, m) for i in cases for m in methods}:
        raise ValueError('incomplete or duplicate pairs')
    scored, intervals, requests = [], [], []
    for name, case in cases.items():
        if case['fixed'] or any(index[name, m]['status'] != 'ok' for m in methods):
            continue
        latent, outcome = target(case)
        for method in methods:
            row = index[name, method]
            p, v = row['mean'], row['variance']
            brier, nll = losses(p, outcome)
            item = dict(id=name, design=case['design'], n=case['n'], method=method,
                        latent=latent, outcome=outcome, mean_error=abs(p-row['reference']),
                        variance_error=None, covered=None, width=None, brier=brier, nll=nll,
                        ms=row['ms'], peak_kib=row['peak_kib'])
            scored.append(item)
            if v is not None:
                item['variance_error'] = abs(v-row['reference_var'])
                intervals.append(item)
                requests.append(f'(Cal.interval {p:.30f} {v:.30f} {PLAN["z"]} {latent:.30f})')

    module = (ROOT/'src/sobp-calibration.metta').read_text()
    def probe(name, program, extended):
        return execute(name, module+'\n'+program, extended)
    for item, response in zip(intervals, evaluate(probe, *requests)):
        tag, covered, width = response
        if tag != 'Covered' or covered not in ('true', 'false'):
            raise ValueError(response)
        item.update(covered=int(covered == 'true'), width=width)
    write(folder/'paired.csv', scored)
    summary = []
    for design in ['all', *PLAN['designs']]:
        for method in methods:
            rows = [r for r in scored if r['method'] == method and design in ('all', r['design'])]
            eligible = [index[i, method] for i, c in cases.items()
                        if not c['fixed'] and design in ('all', c['design'])]
            stats = dict(design=design, method=method, paired=len(rows),
                         failures=sum(r['status'] != 'ok' for r in eligible),
                         converged=sum(r.get('sweeps') is not None for r in eligible) if
                         method in ('Plugin','Jeffreys','SOLBP') else None)
            for key in ('mean_error','variance_error','covered','width','brier','nll','ms','peak_kib'):
                values = [r[key] for r in rows if r[key] is not None]
                reduce = median if key in ('ms','peak_kib') else mean
                stats[key] = reduce(values) if values else None
            summary.append(stats)
    write(folder/'summary.csv', summary)
