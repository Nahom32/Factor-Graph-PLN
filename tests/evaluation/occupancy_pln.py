"""A training-only sensor context model with native PLN revision and MP."""
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import isclose
import csv
import gzip
import json

from .occupancy_pilot import evaluate
from .occupancy_scores import summarize
from .sensor_stream import observe, origins
from .workloads import BELIEFS, STEPS, TASKS, timed


@dataclass
class Rule:
    hits: int = 0
    stamps: list = field(default_factory=list)


def context(values,cuts):
    if len(values)!=len(cuts):
        raise ValueError('wrong sensor count')
    return tuple((i,bisect_left(c,x)) for i,(x,c) in enumerate(zip(values,cuts))
                 if x is not None)


def subsets(key):
    for size in range(len(key),-1,-1):
        yield from combinations(key,size)


def train_rules(rows,values,cuts,horizon):
    if len(rows)!=len(values):
        raise ValueError('misaligned sensor stream')
    rules = defaultdict(Rule)
    for i,j in origins(rows,horizon):
        # Use the same primitive ID wherever the same training label occurs.
        # Stamps 1 and 2 are the prior and the observation in this query.
        for key in subsets(context(values[i],cuts)):
            rule = rules[key]
            rule.hits += rows[j].label
            rule.stamps.append(j+3)
    if not rules:
        raise ValueError('no training pairs at this horizon')
    return dict(rules)


def select(rules,key):
    # Only one context can contribute. Subsets share training observations.
    # For equal specificity and support, combinations preserves sensor order.
    return max((k for k in subsets(key) if k in rules),
               key=lambda k:(len(k),len(rules[k].stamps)))


def query(key,rule,horizon):
    """Ask for a revised implication first, then fire it with a certain fact."""
    fact = 'Frame'+''.join(f'S{i}B{b}' for i,b in key)
    goal = f'OccupiedH{horizon}'
    n = len(rule.stamps)
    stamps = ' '.join(map(str,rule.stamps))
    budget = f'{STEPS} {TASKS} {BELIEFS}'
    return f"""(let* (($link (Implication {fact} {goal}))
             (($tv $ids) (PLN.Query
               ((Sentence ($link (stv 0.5 (Truth_w2c 2))) (1))
                (Sentence ($link (stv (/ {rule.hits} {n}) (Truth_w2c {n}))) ({stamps})))
               $link {budget})))
            (PLN.Query ((Sentence ({fact} (stv 1 1)) (2))
                        (Sentence ($link $tv) $ids)) {goal} {budget}))"""


def infer(execute,rules,keys,horizon):
    """Reuse proofs only for identical queries within one fitted model."""
    proofs = {}
    keys = list(dict.fromkeys(keys))
    for start in range(0,len(keys),64):
        batch = keys[start:start+64]
        expressions = [query(k,rules[k],horizon) for k in batch]
        for k,(_,answer) in zip(batch,timed(execute,expressions,False)):
            # Verify native output independently. Score only returned strengths.
            if answer:
                (tag,s,c),ids = answer
                rule = rules[k]
                n = len(rule.stamps)
                if (tag!='stv' or ids!=[1,2,*rule.stamps] or
                        not isclose(s,(rule.hits+1)/(n+2),abs_tol=1e-12) or
                        not isclose(c,(rule.hits+1)/(n+3),abs_tol=1e-12)):
                    raise ValueError(f'unexpected native Occupancy proof for {k}')
            proofs[k] = answer
    return proofs


def forecast(execute,train,cuts,horizon,condition,observations,pairs):
    """Validation values arrive from the pilot without labels or future frames."""
    training = observe(train,condition,None,0)
    rules = train_rules(train,training,cuts,horizon)
    contexts = [context(observations[i],cuts) for i,_ in pairs]
    keys = [select(rules,k) for k in contexts]
    answers = infer(execute,rules,keys,horizon)
    index = {k:i for i,k in enumerate(answers)}
    vector = [None]*len(observations)
    trace = dict(proofs=[dict(context=k,hits=rules[k].hits,answer=a) for k,a in answers.items()],
                 origins=[],backoffs=sum(k!=x for k,x in zip(keys,contexts)))
    for (i,j),k in zip(pairs,keys):
        trace['origins'].append([i,j,index[k]])
        if answers[k]:
            vector[i] = answers[k][0][1]
    return vector,trace


def save(output,forecasts,traces,pin):
    scores = summarize(forecasts)
    output.mkdir(parents=True,exist_ok=True)
    data = dict(pln_sha256=pin,budgets=[STEPS,TASKS,BELIEFS],scores=scores,traces=traces)
    raw = json.dumps(data,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
    (output/'occupancy-pln.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    with (output/'occupancy-pln.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        methods = sorted(next(iter(scores.values()))['total']['methods'])
        metrics = [(m,k) for k in ('brier','nll','ece') for m in methods]
        writer.writerow(['case','day','eligible','common','positives','pln_missing_rate',
                         *[f'{m}_{k}' for m,k in metrics]])
        for case,summary in scores.items():
            for day,row in [('total',summary['total']),*summary['days'].items()]:
                values = row['methods']
                writer.writerow([case,day,row['eligible'],row['common'],row['positives'],
                                 values['pln']['missing_rate'],*[values[m][k] for m,k in metrics]])


def collect(execute,output,cache,pin):
    traces = {}
    def native(case,train,cuts,horizon,condition,observations,pairs):
        vector,traces[case] = forecast(execute,train,cuts,horizon,condition,observations,pairs)
        print(case,len(pairs),'origins,',len(traces[case]['proofs']),'native queries',flush=True)
        return vector
    forecasts,_ = evaluate(cache,native)
    save(output,forecasts,traces,pin)
