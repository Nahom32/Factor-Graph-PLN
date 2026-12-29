"""Exercise the binary Jacobian and loopy schedule on the actual PeTTa runtime."""
from test_sobp_tree import cases


def run(execute):
    # P(B)=a(1-p)+bp. Local derivatives are (1-p,p,b-a).
    table = '(CPT B (A) ((M 0.2 0.01) (M 0.8 0.04)))'
    cases(execute, [
        (f'(SOLBP.factor {table} B ((A (M 0.25 0.02))))',
         ['M', .35, .75**2*.01 + .25**2*.04 + .6**2*.02]),
        # A neutral child cancels all uncertainty in the two conditional rows.
        (f'(SOLBP.factor {table} A ((B (M 0.5 0))))', ['M', .5, 0]),
        (f'(SOLBP.factor {table} A ((B (M 1 0))))',
         ['M', .8, .8**2*.01 + .2**2*.04]),
        ('(SOLBP.fuse (M 0.5 0.1) (M 0.75 0.02))', ['M', .75, .75**2*.1+.02]),
        ('(SOLBP.fuse (M 0 0) (M 1 0))', 'Impossible'),
        ('(SOLBP.covariance (M 0.3 0.1))', [[.1,-.1],[-.1,.1]]),
        ('(SOLBP.checked 0.4 -0.01)', 'InvalidCovariance'),
        ('(SOLBP.checked 0.9 0.1)', 'InvalidCovariance'),
    ])
    print('PASS SOLBP factor and variable Jacobians and binary covariance')
    support_checks(execute)
    schedule_checks(execute)
    comparison_checks(execute)


# C copies A and B copies A. D tests whether B and C differ.
DIAMOND = ('((CPT A () ((Row prior (1) (Beta 2 2)))) '
           '(CPT B (A) ((Point 0) (Point 1))) '
           '(CPT C (A) ((Point 0) (Point 1))) '
           '(CPT D (B C) ((Point 0) (Point 1) (Point 1) (Point 0))))')
CYCLE = '((CPT X (Y) ((Point 0) (Point 1))) (CPT Y (X) ((Point 1) (Point 0))))'
ROOT = '((CPT A () ((Row p (1) (Beta 1 1)))))'


def support_checks(execute):
    cases(execute, [
        (f'(SOLBP.support {DIAMOND} D ())', 'Supported'),
        (f'(SOLBP.support {DIAMOND} A ((D 0 2)))', 'Supported'),
        (f'(SOLBP.support {DIAMOND} A ((D 1 2)))', 'Impossible'),
        (f'(SOLBP.support {DIAMOND} A ((D 0 1)))', 'Unsupported'),
        (f'(SOLBP.support {CYCLE} X ())', 'Unsupported'),
        (f'(SOLBP.support {ROOT} X ())', 'Invalid'),
        (f'(SOLBP.support {ROOT} A ((A 0 3)))', 'Supported'),
        ('(SOLBP.support ((CPT B (A) ((Point 1) (Point 0))) (CPT A () ((Point 1)))) B ((B 1 2)))',
         'Impossible'),
    ])
    print('PASS SOLBP directed cycles, global support and provenance')


def schedule_checks(execute):
    from test_elimination import evaluate
    # Root mean is already stationary. The covariance alone needs another sweep.
    def root(opts):
        return f'(SOLBP.run {ROOT} A () {opts})'
    cases(execute, [
        (root('1 0 0 1'), ['SOLBP', 'Limit', 1, 0, 1/12, 'Supported', 'Valid', []]),
        (root('2 0 0 0.5'), ['SOLBP', 'Limit', 2, 0, 1/24, 'Supported', 'Valid', []]),
        (root('2 0 0 1'), ['SOLBP','Converged',2,0,0,'Supported','Valid',
                           ['Posterior','A',['p'],[1],'Ok',['M',.5,1/12]]]),
        (root('0 0 0 1'), 'Invalid'), (root('2 0 0 0'), 'Invalid'),
        (root('2 -1 0 1'), 'Invalid'), (root('2 0 -1 1'), 'Invalid'),
        (f'(SOLBP.run {DIAMOND} D ((D 1 2)) 20 0 0 1)',
         ['SOLBP','Impossible',0,'NA','NA','Impossible','Unchecked',[]]),
        (f'(SOLBP.run {CYCLE} X () 5 0 0 1)', 'Unsupported'),
    ])
    result, = evaluate(execute, f'(SOLBP.run {DIAMOND} D () 50 1e-9 1e-10 0.8)')
    assert result[1]=='Converged' and result[3]<=1e-9 and result[4]<=1e-10
    # Independence around the loop predicts 0.5 even though B and C agree.
    assert abs(result[-1][-1][1]-.5) < 1e-10
    print('PASS SOLBP independent residuals, damping, budgets and support')
    # A diffuse conditional with tiny mean makes normalization ill-conditioned.
    unstable = ('((CPT A () ((Point 0.5))) '
                '(CPT B (A) ((Row p () (Beta 0.01 0.99)) (Point 0.01))))')
    cases(execute, [
        (f'(SOLBP.run {unstable} A ((B 1 3)) 10 1e-9 1e-9 1)',
         ['SOLBP','InvalidCovariance',1,'NA','NA','Supported','Invalid',[]]),
        ('(SOLBP.run ((CPT X () ((Point 0.8)))) X () 1 0.1 0 0.01)',
         ['SOLBP','Limit',1,.3,0,'Supported','Valid',[]]),
    ])
    trace = execute('solbp_trace', f'!(println! (SOLBP.trace {ROOT} A () 2 0 0 1))', True)
    assert trace.count('(Residual ') == 2 and '(SOLBP Converged 2' in trace
    print('PASS SOLBP covariance rejection and undamped residual trace')


def comparison_checks(execute):
    from importlib.util import find_spec
    if find_spec('scipy') is None:
        print('SKIP SOLBP quadrature without SciPy')
        return
    from evaluation.sobp.loopy import compare
    rows = compare(execute)
    assert len(rows) == 9 and all(r['status'] == 'Converged' for r in rows)
    for row in rows:
        assert row['mean_residual'] <= 1e-9 and row['covariance_residual'] <= 1e-10
        assert row['mean_error'] >= 0 and row['variance_error'] >= 0
        if row['topology'] == 'tree':
            assert abs(row['mean'] - row['sobp_mean']) < 1e-8
        else:
            assert row['sobp_mean'] is None
    by_case = {r['case']: r for r in rows}
    assert by_case['predictive']['variance_error'] < 1e-9
    assert by_case['diagnostic']['mean_error'] > .01
    assert by_case['product']['sobp_variance'] > by_case['product']['variance']
    assert abs(by_case['product']['variance'] - 1/24) < 1e-9
    assert by_case['xor']['mean_error'] == .5
    assert by_case['xor']['reference_variance'] == 0
    assert by_case['diamond-fixed']['variance'] == 0
    print('PASS SOLBP tree comparisons and loopy integration controls')
