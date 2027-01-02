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
