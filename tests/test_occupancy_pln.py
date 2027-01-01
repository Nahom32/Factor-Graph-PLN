"""Native PLN eligibility, evidence and probability checks on small sensor streams."""
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import csv
import gzip
import json

from evaluation.occupancy import Frame


def run(execute):
    from evaluation.occupancy_pln import context, train_rules, select, infer
    check = TestCase()
    t = datetime(2015,2,2)
    low, high = (0.,0.), (2.,2.)
    cuts = [[1.],[1.]]
    # Exactly three 5-minute pairs with target labels 0, 1, 1. The next
    # segment is too short, even though a timestamp five minutes ahead exists.
    rows = [Frame(t+timedelta(minutes=i),low if i<2 else high,int(i>=6))
            for i in (0,1,2,3,4,5,6,7,9,10)]
    values = [r.sensors for r in rows]
    rules = train_rules(rows,values,cuts,5)
    a,b = context(low,cuts),context(high,cuts)
    assert context((1.,None),cuts)==((0,0),)
    assert rules[a].hits==1 and rules[a].stamps==[8,9]
    assert rules[b].hits==1 and rules[b].stamps==[10]
    assert rules[()].stamps==[8,9,10]
    assert select(rules,context((None,None),cuts))==()
    assert select(rules,context((0.,2.),cuts))==((0,0),)
    assert select(rules,context((None,2.),cuts))==((1,1),)
    with check.assertRaises(ValueError):
        train_rules(rows,values[:-1],cuts,5)
    with check.assertRaises(ValueError):
        train_rules(rows,values,cuts,15)
    print('PASS Occupancy PLN training pairs, support, missing sensors and gaps')

    # The empirical and uniform rules have disjoint stamps. A certain fact
    # preserves revised strength while MP multiplies confidence by strength.
    proofs = infer(execute,rules,[a,b,()],5)
    for key,p,c,ids in [(a,1/2,2/5,[1,2,8,9]),(b,2/3,1/2,[1,2,10]),
                        ((),3/5,1/2,[1,2,8,9,10])]:
        tv,stamp = proofs[key]
        assert tv[0]=='stv' and stamp==ids
        check.assertAlmostEqual(tv[1],p,places=12)
        check.assertAlmostEqual(tv[2],c,places=12)
    # No positives. Pseudocounts keep native MP confidence above zero.
    zero = train_rules(rows,values,cuts,0)
    tv,stamp = infer(execute,zero,[a],0)[a]
    assert stamp==[1,2,3,4]
    check.assertAlmostEqual(tv[1],1/4)
    check.assertAlmostEqual(tv[2],1/5)
    print('PASS native PLN revision and modus ponens, zero hits, STVs and complete stamps')
    check_forecasts(execute,rows,cuts,check)


def check_forecasts(execute,rows,cuts,check):
    from evaluation.occupancy_pln import forecast, save
    from evaluation.sensor_stream import observe, origins
    rows = [Frame(r.time,r.sensors+(0.,)*3,r.label) for r in rows]
    cuts = cuts+[[],[],[]]
    pairs = list(origins(rows,5))
    stream = observe(rows,'delay',None,0)
    pred,trace = forecast(execute,rows,cuts,5,'delay',stream,pairs)
    # The first two origins see no data and use all three eligible targets.
    # Only the third has received a frame, with one matching training pair.
    for p,q in zip(pred[:3],[3/5,3/5,2/3]):
        check.assertAlmostEqual(p,q)
    assert pred[3:]==[None]*7 and len(trace['proofs'])==2
    assert trace['origins']==[[0,5,0],[1,6,0],[2,7,1]]
    assert trace['proofs'][1]['answer'][1]==[1,2,10]
    # Force one abstention to check common-origin scoring and retained coverage.
    pred[1] = None
    cases = {'sample':(rows,pairs,dict(pln=pred,logistic=[.5]*len(rows)))}
    with TemporaryDirectory() as d:
        output = Path(d)
        save(output,cases,{'sample':trace},'test-pin')
        with (output/'occupancy-pln.csv').open() as f:
            total,day = list(csv.DictReader(f))
        assert total['day']=='total' and day['day']=='2015-02-02'
        assert total['eligible']=='3' and total['common']=='2'
        check.assertAlmostEqual(float(total['pln_brier']),(.6**2+1/9)/2)
        check.assertAlmostEqual(float(total['logistic_brier']),.25)
        with gzip.open(output/'occupancy-pln.json.gz','rt') as f:
            data = json.load(f)
        assert data['pln_sha256']=='test-pin'
        assert data['traces']['sample']['origins']==trace['origins']
        stats = data['scores']['sample']['total']
        check.assertAlmostEqual(stats['methods']['pln']['missing_rate'],1/3)
    print('PASS native Occupancy delayed training and forecasts, paired losses and proof archive')
