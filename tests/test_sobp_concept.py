"""Second-order inference on the pinned ConceptNet retrieval format."""
from math import isclose
from unittest import TestCase


def edge(i,a,b,c=.5):
    return (i,'IsA',a,b,c)


CHAIN = [edge(12,'a','b'),edge(24,'b','d')]
DIAMOND = [CHAIN[0],edge(13,'a','c'),CHAIN[1],edge(25,'c','d')]


def run(execute):
    from evaluation.sobp.concept import solve, expressions
    check = TestCase()
    tree,loop = solve(execute,[('a','d',CHAIN),('a','d',DIAMOND)])
    # Beta(1.5, .5) on each link. For q = .02*(1-p)+p*r,
    # the exact predictive variance includes Var(p)*Var(r).
    q = .02*.25+.75**2
    delta = (.73**2+.75**2)/16
    assert tree['cycles']==0 and loop['cycles']==1
    for method in ('SOBP','SOLBP','BP'):
        answer = tree[method]
        assert isclose(answer['mean'],q,abs_tol=1e-8)
        assert answer['ms']>=0
    check.assertAlmostEqual(tree['SOBP']['variance'],delta+1/256,places=12)
    check.assertAlmostEqual(tree['SOLBP']['variance'],delta,places=8)
    assert tree['SOBP']['ids']==tree['SOLBP']['ids']==[0,12,24]
    assert loop['SOBP']['status']=='Unsupported' and 'mean' not in loop['SOBP']
    # Two independent routes agree only if both succeed or both fail.
    for method in ('BP','SOLBP'):
        check.assertAlmostEqual(loop[method]['mean'],q*q/(q*q+(1-q)**2),places=8)
    assert loop['SOLBP']['ids']==[0,12,13,24,25,-25]
    for bad in (CHAIN+[edge(12,'a','c')],CHAIN+[edge(14,'a','d')],
                [edge(1,'b','d')],CHAIN+[edge(14,'b','a')]):
        with check.assertRaises(ValueError):
            expressions('a','d',bad)
    print('PASS ConceptNet chain moments, equality observations, stamps and loop eligibility')
    reference_checks(check)
    score_checks(tree,loop,check)
    source_checks(execute,check)


def source_checks(execute,check):
    from evaluation.sobp.concept import solve, clamped
    edges = [edge(i,a,b,.9091) for i,_,a,b,_ in DIAMOND]
    jobs = [('a','d',edges)]
    base, = solve(execute,jobs)
    assert base['SOLBP']['status']=='InvalidCovariance' and 'mean' not in base['SOLBP']
    loop,tree = clamped(execute,jobs+[('a','d',CHAIN)])
    p = .95455**2+.04545*.02
    check.assertAlmostEqual(loop['mean'],p**2/(p**2+(1-p)**2),places=8)
    assert loop['ids']==[12,13,24,25,0,-25]
    check.assertAlmostEqual(tree['mean'],.5675,places=8)
    assert tree['ids']==[12,24,0]
    print('PASS certain source versus hard observation, covariance failure and clamped provenance')
    from evaluation.sobp.concept import rejection_trace
    from run import EXT
    failure, = rejection_trace(execute,EXT,jobs)
    assert failure['sweeps']==base['SOLBP']['sweeps']
    assert failure['mean']==1 and 0<failure['variance']<1e-25
    with check.assertRaises(ValueError):
        rejection_trace(execute,EXT,[('a','d',CHAIN)])
    print('PASS diagnostic replay records the rejected bound without changing the solver result')


def score_checks(tree,loop,check):
    from evaluation.sobp.concept_study import summary, paired, ranking
    rows = [dict(tree,reference=dict(mean=.55,variance=.05)),
            dict(loop,reference=dict(mean=.65,variance=.07))]
    stats = summary(rows,'SOBP')
    assert stats['answers']==1 and stats['unsupported']==1 and stats['queries']==2
    check.assertAlmostEqual(stats['mean_mae'],.0175)
    check.assertAlmostEqual(stats['median_ms'],tree['SOBP']['ms'])
    assert len(paired(rows,('SOBP','SOLBP')))==1
    failed = [dict(rows[1],SOLBP=dict(status='InvalidCovariance',ms=10))]
    stats = summary(failed,'SOLBP')
    assert stats['answers']==0 and stats['invalid_covariance']==1
    assert stats['mean_mae'] is None and stats['median_ms'] is None
    assert not paired(failed,('BP','SOLBP'))
    assert len(paired(rows,('BP','SOLBP')))==2
    print('PASS paired ConceptNet coverage, solver failures and successful-query timing')
    try:
        import scipy
    except ImportError:
        return
    def case(m,v,**metadata):
        pred = dict(mean=m,variance=v)
        return dict(BP=dict(mean=m),SOBP=pred,SOLBP=pred,Clamped=pred,**metadata)
    examples = [case(.8,.09,task='hyperlex',row=1),case(.7,0,task='hyperlex',row=2),
                dict(task='hyperlex',row=3),
                case(.8,.09,task='sense',x='x',label=1),case(.7,0,task='sense',x='x',label=0),
                dict(task='sense',x='x',label=0)]
    for r in ranking(examples,{1:3.,2:2.}):
        assert r['hyperlex_pairs']==2 and r['sense_answers']==1
        check.assertAlmostEqual(r['spearman'],1-2*r['sd_penalty'])
        assert r['mrr']==1-r['sd_penalty']
    print('PASS matched ConceptNet rank, SD penalty, human grades and retrieval misses')


def reference_checks(check):
    from evaluation.sobp.concept_reference import component, reference
    # An unrelated component and a normalized leaf both sum away.
    extra = [edge(5,'a','z'),edge(4,'z','w'),edge(17,'b','v')]
    assert component('a','d',CHAIN+extra)==CHAIN
    result = reference('a','d',CHAIN+extra)
    # E[p^2] = 5/8, E[p(1-p)] = 1/8, E[(1-p)^2] = 1/8.
    m = .75**2 + .02*.25
    second = (5/8)**2 + 2*.02*(1/8)*.75 + .02**2/8
    check.assertAlmostEqual(result['mean'],m)
    check.assertAlmostEqual(result['variance'],second-m*m)
    try:
        import scipy
    except ImportError:
        return
    from evaluation.sobp.concept_reference import conditional
    from evaluation.conceptnet import exact
    import numpy as np
    # A duplicated non-target child also sends diagnostic information.
    graph = DIAMOND+[edge(26,'b','v',.9),edge(27,'c','v',.3)]
    assert component('a','d',graph)==graph
    p = np.array([[(1+r[4])/2 for r in graph]])
    check.assertAlmostEqual(conditional('a','d',graph,p)[0],exact('a','d',graph),places=12)
    # All four strengths are fixed at one.
    fixed = [edge(i,a,b,1.) for i,_,a,b,_ in DIAMOND]
    truth = reference('a','d',fixed)
    assert truth['mean']==1 and truth['variance']==0
    # With two certain first hops and two independent Beta(.5,.5) second
    # hops the normalized ratio is symmetric about .5.
    symmetric = fixed[:2]+[edge(24,'b','d',0.),edge(25,'c','d',0.)]
    estimate = reference('a','d',symmetric)
    check.assertAlmostEqual(estimate['mean'],.5,delta=.002)
    odds = np.tan((np.arange(512)+.5)*np.pi/1024)**2
    joint = np.outer(odds,odds)
    check.assertAlmostEqual(estimate['variance'],np.var(joint/(1+joint)),delta=.002)
    print('PASS ConceptNet analytic moments, diagnostic branches and numerical integration')
