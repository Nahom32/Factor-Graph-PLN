"""Sensitivity of cap-128 BP ranks to independent link perturbations."""
from collections import defaultdict
from hashlib import sha256
from itertools import groupby, permutations
import json
from statistics import stdev
from zipfile import ZipFile

from ..conceptnet import read, split, index, retrieve
from ..ranking import GOLD, cases
from ..trials import stream
from ..workloads import timed
from .protocol import PLAN, ROOT, fixtures
from .scores import write

HYPERLEX = '27ef061e2f711d8e8a53b9fe204eaf06c596ef53d95bbed81ae52c6eebe5713b'


def independent(facts, path):
    if sha256(path.read_bytes()).hexdigest() != HYPERLEX:
        raise ValueError('unexpected HyperLex archive')
    with ZipFile(path) as archive:
        lines = archive.read('nouns-verbs/hyperlex-nouns.txt').decode().splitlines()
    pairs = [line.split()[:5] for line in lines[1:]]
    held, _ = split(facts)
    graph = index(facts, held | {(x, y) for x, y, *_ in pairs})
    for i, (x, y, _, _, score) in enumerate(pairs, 1):
        edges = retrieve(graph, x, 128)
        if any(e[3] == y for e in edges):
            yield dict(x=x, y=y, row=i, grade=float(score)), edges
        else:
            yield None, None


def requests(edges, x):
    names = {x: 'X0'}
    rng = stream(x, PLAN['seed'], 'concept-confidence')
    for draw in range(PLAN['concept_draws']+1):
        facts = ['(Sentence (X0 (stv 1 1)) (0))']
        for i, _, a, b, c in edges:
            names.setdefault(b, 'X'+str(len(names)))
            p = 1 if not draw or c == 1 else rng.beta(.5+c/(1-c), .5)
            facts.append(f'(Sentence ((Implication {names[a]} {names[b]}) (stv {p:.30f} {c})) ({i}))')
        mode = 'Plugin' if draw else 'Jeffreys'
        yield f'(BP.run (STV.compile ({" ".join(facts)}) {mode}) {PLAN["bp"]})', names


def estimate(execute, jobs):
    # All targets from a source see exactly the same sampled link tables.
    for start in range(0, len(jobs), 8):
        batch = jobs[start:start+8]
        queries, targets = [], []
        for rows, edges in batch:
            for query, names in requests(edges, rows[0]['x']):
                queries.append(query)
            targets.append(names)
        answers = iter(timed(execute, queries, True))
        for (rows, _), names in zip(batch, targets):
            samples = defaultdict(list)
            for _ in range(PLAN['concept_draws']+1):
                _, result = next(answers)
                if result[1] != 'Converged':
                    raise ValueError((rows[0]['x'], result[1]))
                beliefs = {name:p[1] for _, name, p in result[4]}
                for r in rows:
                    samples[r['y']].append(beliefs[names[r['y']]])
            for r in rows:
                m, *draws = samples[r['y']]
                sd = stdev(draws)
                r.update(mean=m, sd=sd, lower=m-PLAN['penalty']*sd, draws=draws)
        print('sources', start+len(batch), 'of', len(jobs), flush=True)


def jobs(pairs):
    groups = {}
    for row, edges in pairs:
        if edges:
            rows, previous = groups.setdefault(row['x'], ([], edges))
            if edges != previous:
                raise ValueError('target-dependent retrieval')
            rows.append(row)
    return list(groups.values())


def collect(execute, folder, dataset):
    fixtures()
    facts = list(read(dataset))
    archived = json.loads((ROOT/'results/budgets/ranking.json').read_text())['rows']
    original = {(r['x'],r['y']):r for r in archived}
    challenge = []
    for r, job in cases(facts, GOLD):
        if r['label'] is None:
            continue
        if original[r['x'],r['y']]['edges'] != r['edges']:
            raise ValueError('retrieval changed')
        challenge.append((dict(x=r['x'], y=r['y'], label=r['label']), job[2] if job else None))
    estimate(execute, jobs(challenge))
    for r, edges in challenge:
        if edges and abs(original[r['x'],r['y']]['bp']-r['mean']) > PLAN['tolerance']:
            raise ValueError('archived BP disagreement')
    extra = list(independent(facts, dataset.with_name('hyperlex-data.zip')))
    estimate(execute, jobs(extra))
    data = dict(challenge=[r for r, _ in challenge], nouns=len(extra),
                reachable=[dict(row=r['row'], mean=r['mean'], sd=r['sd'],
                                lower=r['lower'], draws=r['draws']) for r, _ in extra if r])
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'ranking.json').write_text(json.dumps(data, allow_nan=False, indent=1)+'\n')
    report(folder, data, {r['row']:r['grade'] for r, _ in extra if r})


def totals(rows, key, budget):
    ordered = sorted(rows, key=lambda r:r['x'])
    counts = defaultdict(float)
    for _, group in groupby(ordered, key=lambda r:r['x']):
        items = list(group)
        if sum(r['label'] for r in items) != 1:
            raise ValueError('requires one positive per group')
        valid = [r for r in items if key in r]
        def score(r):
            return round(r[key], PLAN['tie_decimals'])
        orders = [p for p in permutations(valid) if list(map(score, p)) ==
                  sorted(map(score, p), reverse=True)]
        for order in orders:
            answers = order[:budget]
            w = 1/len(orders)
            counts['answered'] += w*len(answers)
            for i, r in enumerate(answers, 1):
                positive = r[key] >= PLAN['threshold']
                counts['tp'] += w*(positive and r['label'])
                counts['pred'] += w*positive
                counts['correct'] += w*(positive == r['label'])
                counts['rr'] += w*r['label']/i
    groups = len({r['x'] for r in rows})
    n = counts['answered']
    return dict(score=key, budget=budget, answered=n, coverage=n/len(rows),
                precision=counts['tp']/counts['pred'] if counts['pred'] else None,
                recall=counts['tp']/groups, mrr=counts['rr']/groups,
                accuracy=counts['correct']/n if n else None)


def report(folder, data, grades):
    from scipy.stats import spearmanr
    rows = [totals(data['challenge'], key, k)
            for k in PLAN['answers_per_group'] for key in ('mean','lower')]
    write(folder/'ranking.csv', rows)
    sample = data['reachable']
    results = []
    for key in ('mean','lower'):
        rho = spearmanr([grades[r['row']] for r in sample], [r[key] for r in sample]).statistic
        results.append(dict(score=key, eligible=data['nouns'], retrieved=len(sample), spearman=rho))
    write(folder/'hyperlex.csv', results)
