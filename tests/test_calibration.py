from math import isclose

from test_elimination import evaluate
from evaluation.sobp.protocol import fixtures, PLAN


def run(execute):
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
