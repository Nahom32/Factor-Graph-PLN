from math import isclose

from test_elimination import evaluate
from evaluation.sobp.protocol import fixtures, PLAN


def run(execute):
    decision_checks(execute)
    rank_checks()
    from evaluation.sobp.scores import losses
    assert losses(0, 0)[0] == 0 and isclose(losses(.5, 1)[1], .6931471805599453)
    assert isclose(losses(0, 1)[1], 27.631021115928547)
    from evaluation.sobp.calibration import expression, decode, reference
    rows = fixtures()
    assert len(rows) == 186 and len({r['id'] for r in rows}) == len(rows)
    for row in (rows[0], rows[93]):
        expected = .26 if row['design'] == 'independent' else .26 + 1/24
        mu, var = reference(row)
        assert isclose(mu, expected) and 0 < var < mu*(1-mu)
        methods = PLAN['methods']
        results = evaluate(execute, *(expression(row, m) for m in methods))
        for method, answer in zip(methods, results):
            m, v, _ = decode(method, answer)
            assert isclose(m, expected if method == 'Joint' else .26, abs_tol=1e-8)
            if method == 'Joint':
                assert isclose(v, var, abs_tol=1e-10)
            if method == 'Delta' and row['design'] == 'independent':
                assert isclose(v, (.48**2+.5**2)/16, abs_tol=1e-10)
    print('PASS six paired PeTTa estimators on independent and pooled trials')


def decision_checks(execute):
    from evaluation.sobp.protocol import ROOT
    path = ROOT/'src/sobp-calibration.metta'
    def probe(name, program, extended):
        return execute(name, path.read_text()+'\n'+program, extended)
    results = evaluate(probe, '(Cal.interval 0.5 0.0625 2 0.5)',
                       '(Cal.interval 1 0 2 1)', '(Cal.interval 0 0 2 1)',
                       '(Cal.interval 0.5 0.3 2 0.5)',
                       '(Cal.decisions ((0.5 1) (0.7 0) (0.1 1) (0 0) (Skip 1) (Skip 0)) 0.5)',
                       '(Cal.decisions () 0.5)', '(Cal.decisions ((1.1 1)) 0.5)')
    assert results[0][0] == 'Covered' and results[0][1] == 'true'
    assert isclose(results[0][2], .7615941559557649)
    assert results[1:] == [['Covered', 'true', 0], ['Covered', 'false', 0], 'Invalid',
                           ['Counts', 1, 1, 1, 1, 1, 1], ['Counts', 0, 0, 0, 0, 0, 0], 'Invalid']
    print('PASS logit limits, inclusive boundaries, invalid moments and abstentions')


def rank_checks():
    from evaluation.sobp.rank_calibration import totals
    rows = [dict(x='a', label=1, mean=.5), dict(x='a', label=0, mean=.5),
            dict(x='a', label=0)]
    both = totals(rows, 'mean', 2)
    assert both['mrr'] == .75 and both['coverage'] == 2/3
    one = totals(rows, 'mean', 1)
    assert one['mrr'] == one['precision'] == one['accuracy'] == one['recall'] == .5
    rows[0].pop('mean')
    missed = totals(rows, 'mean', 1)
    assert missed['recall'] == missed['mrr'] == 0
    from unittest import TestCase
    with TestCase().assertRaises(ValueError):
        totals([dict(x=x, label=y) for x, y in [('a',1),('a',1),('b',0)]], 'mean', 1)
