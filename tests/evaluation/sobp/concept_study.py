"""Matched full-index ConceptNet, sense and human-grade benchmark."""
from collections import Counter
from math import sqrt
from statistics import mean, median
import gzip
import json
import platform

from ..budgets import requests
from ..conceptnet import SHA, read
from ..ranking import GOLD, cases
from .concept import clamped, rejection_trace, solve
from .concept_reference import POWER, SCRAMBLES, SEED, reference
from .loopy import OPTIONS
from .protocol import ROOT
from .rank_calibration import HYPERLEX, independent, totals
from .scores import write

METHODS = ('PLN','BP','SOBP','SOLBP','Clamped')
CAP = 128


def inputs(dataset):
    facts = list(read(dataset))
    with gzip.open(ROOT/'results/budgets/128.json.gz') as f:
        old = {(r['x'],r['y']):r for r in json.load(f)}
    jobs,grades = [],{}
    for item,job in requests(facts,[CAP]):
        pair = item['x'],item['y']
        if not job or old[pair]['edges']!=item['edges']:
            raise ValueError('unmatched ConceptNet neighborhood')
        jobs.append((dict(task='holdout',x=pair[0],y=pair[1]),job))
    for item,job in cases(facts,GOLD):
        if item['label'] is not None:
            jobs.append((dict(task='sense',x=item['x'],y=item['y'],label=item['label']),job))
    for i,(item,edges) in enumerate(independent(facts,dataset.with_name('hyperlex-data.zip')),1):
        job = None
        if item:
            grades[i] = item['grade']
            job = (item['x'],item['y'],edges)
        jobs.append((dict(task='hyperlex',row=i),job))
    counts = Counter(r['task'] for r,j in jobs if j)
    if len(jobs)!=3399 or counts!=dict(holdout=1200,sense=24,hyperlex=221):
        raise ValueError('unexpected evaluation population')
    return jobs,grades


def paired(rows,methods):
    return [r for r in rows if all('mean' in r.get(m,{}) for m in methods)]


def summary(rows,method):
    counts = Counter(r[method]['status'] for r in rows)
    ok = [r for r in rows if r[method]['status'] in ('Ok','Converged')]
    times = sorted(r[method]['ms'] for r in ok)
    def error(key):
        errors = [abs(r[method][key]-r['reference'][key]) for r in ok if key in r[method]]
        return mean(errors) if errors else None
    return dict(method=method,queries=len(rows),answers=len(ok),
                unsupported=counts['Unsupported'],invalid_covariance=counts['InvalidCovariance'],
                other_failures=len(rows)-len(ok)-counts['Unsupported']-counts['InvalidCovariance'],
                median_ms=median(times) if times else None,
                p95_ms=times[(95*len(times)-1)//100] if times else None,
                mean_mae=error('mean'),variance_mae=error('variance'))


def ranking(rows,grades):
    from scipy.stats import spearmanr
    reports = []
    for methods in [('BP','SOLBP'),('BP','SOBP','SOLBP'),('BP','Clamped')]:
        sample = paired([r for r in rows if r['task']=='hyperlex'],methods)
        scores = [grades[r['row']] for r in sample]
        for method in methods:
            for penalty in ([0] if method=='BP' else [0,1]):
                def value(row):
                    ans = row[method]
                    return round(ans['mean']-penalty*sqrt(ans.get('variance',0)),8)
                values = [value(r) for r in sample]
                rho = spearmanr(scores,values).statistic if len(set(values))>1 else None
                challenge = []
                for row in rows:
                    if row['task']=='sense':
                        r = dict(x=row['x'],label=row['label'])
                        if paired([row],methods):
                            r['score'] = value(row)
                        challenge.append(r)
                result = totals(challenge,'score',1)
                reports.append(dict(paired_with='+'.join(methods),method=method,sd_penalty=penalty,
                                    hyperlex_pairs=len(sample),spearman=rho,
                                    sense_answers=result['answered'],mrr=result['mrr']))
    return reports


def collect(execute,folder,dataset,extension):
    jobs,grades = inputs(dataset)
    retrieved = [(r,j) for r,j in jobs if j]
    folder.mkdir(exist_ok=True,parents=True)
    for start in range(0,len(retrieved),32):
        batch = retrieved[start:start+32]
        results = solve(execute,[j for r,j in batch])
        if len(results)!=len(batch):
            raise ValueError('missing ConceptNet results')
        for (r,job),answer in zip(batch,results):
            r.update(answer,edges=[e[0] for e in job[2]],reference=reference(*job))
        print(start+len(batch),'of',len(retrieved),'neighborhoods',flush=True)
    observe_sources(execute,retrieved)
    report(folder,[r for r,j in jobs],grades)
    replay_failures(execute,folder,extension,jobs)


def replay_failures(execute,folder,extension,jobs):
    failed = [(i,r,j) for i,(r,j) in enumerate(jobs)
              if j and r['SOLBP']['status']=='InvalidCovariance']
    rows = []
    for start in range(0,len(failed),16):
        batch = failed[start:start+16]
        traces = rejection_trace(execute,extension,[j for i,r,j in batch])
        for (i,r,j),trace in zip(batch,traces):
            if trace['sweeps']!=r['SOLBP']['sweeps']:
                raise ValueError('replay sweep count changed')
            rows.append(dict(record=i,task=r['task'],**trace))
    if rows:
        write(folder/'rejections.csv',rows)


def observe_sources(execute,retrieved):
    for start in range(0,len(retrieved),32):
        batch = retrieved[start:start+32]
        results = clamped(execute,[j for r,j in batch])
        if len(results)!=len(batch):
            raise ValueError('missing clamped results')
        for (r,job),answer in zip(batch,results):
            r['Clamped'] = answer
        print(start+len(batch),'of',len(retrieved),'clamped neighborhoods',flush=True)


def report(folder,rows,grades):
    data = dict(conceptnet_sha256=SHA,hyperlex_sha256=HYPERLEX,cap=CAP,solbp=OPTIONS,
                scrambles=SCRAMBLES,points=2**POWER,seed=SEED,host=platform.platform(),rows=rows)
    raw = json.dumps(data,allow_nan=False,separators=(',',':')).encode()
    (folder/'raw.json.gz').write_bytes(gzip.compress(raw,mtime=0))
    stats = []
    for task in ('holdout','sense','hyperlex'):
        subset = [r for r in rows if r['task']==task and 'edges' in r]
        for shape in ('all','tree','loop'):
            group = [r for r in subset if shape=='all' or bool(r['cycles'])==(shape=='loop')]
            for method in METHODS:
                stats.append(dict(task=task,shape=shape,**summary(group,method)))
    write(folder/'summary.csv',stats)
    write(folder/'ranking.csv',ranking(rows,grades))
