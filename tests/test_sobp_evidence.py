"""Matched draws, evidence identity and conditional message regression tests."""
from test_sobp_tree import cases


def run(execute):
    cases(execute, [
        ('(Cov.product (Cov.grid ((p (Beta 1 1)) (q (Beta 1 1)))) p q)',
         ['M', .25, 7/144]),
        ('(Cov.product (Cov.grid ((p (Beta 1 1)))) p p)', ['M', 1/3, 4/45]),
        ('(Cov.product (Cov.grid ((p (Beta 2 1)))) p p)', ['M', 1/2, 1/3-1/4]),
        ('(Cov.product (Cov.grid ((p (Point 0.5)))) p p)', ['M', .25, 0]),
        ('(Cov.cross (0.5 0.5) (0 1) (1 0))', -.25),
        ('(Cov.cross (1 1) (0 1) (0 1))', .25),
        ('(Cov.cross (1 1 1 1) (0 0 1 1) (0 1 0 1))', 0),
        ('(Cov.cross (0 0) (0 1) (0 1))', 'Invalid'),
        ('(Cov.cross (1 1) (0) (1 0))', 'Invalid'),
    ])
    print('PASS paired covariance, independent uniforms and shared powers')
    evidence_checks(execute)
    potential_checks(execute)


def chain(second='p', stamps='(7)', law='(Beta 1 1)'):
    return ('((CPT A () ((Row p (7) (Beta 1 1)))) '
            f'(CPT B (A) ((Point 0) (Row {second} {stamps} {law}))))')


def evidence_checks(execute):
    from test_solbp import DIAMOND
    tied = chain()
    free = chain('q', '(8)')
    shared = ['Posterior','B',['p'],[7],'Ok',['M',1/3,4/45]]
    observed = ['Posterior','B',['p'],[7,9],'Ok',['M',.5,1/12]]
    cases(execute, [
        (f'(Dep.run {tied} B ())', shared),
        (f'(Dep.run {free} B ())', ['Posterior','B',['p','q'],[7,8],'Ok',['M',.25,7/144]]),
        (f'(Dep.run {chain("q", "(7 8)")} B ())', 'Overlap'),
        (f'(Dep.run {chain("p", "(8)")} B ())', 'Conflict'),
        (f'(Dep.run {chain(law="(Beta 1 2)")} B ())', 'Conflict'),
        (f'(Dep.run {tied} B ((A 1 7)))', 'Overlap'),
        (f'(Dep.run {tied} B ((A 1 9) (A 1 9)))', observed),
        (f'(Dep.run {tied} B ((A 1 9) (A 0 9)))', 'Conflict'),
        (f'(Dep.run {tied} B ((A 1 9) (B 0 9)))', 'Conflict'),
        (f'(Dep.run {tied} B (Dep.retract ((A 1 9)) 9))', shared),
        (f'(Dep.run {DIAMOND} D ())', ['Posterior','D',['prior'],[1],'Ok',['M',0,0]]),
        (f'(Dep.run {DIAMOND} A ((D 1 4)))', 'Impossible'),
        (f'(Dep.run {tied} B ((A 0 9) (B 1 10)))', 'Impossible'),
        (f'(Dep.run {tied} Z ())', 'Invalid'),
        (f'(Dep.joint {free} B () ((Case 1 ((p 0.5) (q 0.5)))))', 'Invalid'),
        (f'(Dep.joint {free} B () ((Case 1 ((p 0.5)))))', 'Invalid'),
    ])
    print('PASS conditional elimination, tied IDs, overlap, conflicts and retraction')
    # Branches B and C share the same reliability, given a certain A.
    fork = ('((CPT A () ((Point 1))) '
            '(CPT B (A) ((Point 0) (Row p (7) (Beta 1 1)))) '
            '(CPT C (A) ((Point 0) (Row p (7) (Beta 1 1)))) '
            '(CPT D (B C) ((Point 0) (Point 0) (Point 0) (Point 1))))')
    cases(execute, [
        (f'(Dep.run {fork} D ())', ['Posterior','D',['p'],[7],'Ok',['M',1/3,4/45]]),
        (f'(Dep.run {tied} B ((A 1 9)))', observed),
        (f'(Dep.run {chain(stamps="(7 7)")} B ())', shared),
        (f'(Dep.run {chain(law="(stv 0.5 0.5)")} B ())', shared),
    ])
    from evaluation.sobp.cost import peak_kib
    assert peak_kib('  2097152  maximum resident set size', 'darwin') == 2048
    assert peak_kib('peak_kib=2048', 'linux') == 2048
    comparison_checks(execute)


def comparison_checks(execute):
    from importlib.util import find_spec
    if find_spec('scipy') is None:
        print('SKIP dependency controls without SciPy')
        return
    from evaluation.sobp.dependence import compare
    rows = compare(execute)
    assert len(rows) == 9
    details = {r['case']: r for r in rows}
    for name, mean, second in [('independent', .25, 1/9), ('shared', 1/3, 1/5),
                               ('correlated', 7/24, 7/45), ('opposite', 1/6, 1/30)]:
        row = details[name]
        assert abs(row['joint_mean'] - mean) < 1e-12
        assert abs(row['joint_variance'] - (second - mean**2)) < 1e-12
        assert abs(row['baseline_mean'] - .25) < 1e-9
        diagnostic = details[name+'-diagnostic']
        assert 0 < abs(diagnostic['joint_mean_bias']) < .005
        assert abs(diagnostic['joint_variance_bias']) < .005
    assert details['xor']['joint_mean'] == 0 and details['xor']['baseline_mean'] == .5
    print('PASS tied, independent, correlated and complementary moments and diagnostic errors')


def potential_checks(execute):
    from unittest import TestCase
    from evaluation.sobp.potentials import reference
    from test_elimination import evaluate
    from reference import parse
    check = TestCase()
    fixed = ('(Factor ((X 2) (Y 2)) ((1 0) (0 1))) '
             '(Factor ((Y 2) (Z 2)) ((3 1) (1 3)))')
    def model(a, b):
        return parse(f'((Factor ((X 2)) ({a} {b})) {fixed})')
    for scale in (1, 100):
        draws = [(1, model(scale, 3*scale)), (1, model(3, 1))]
        net = f'((Param p ((X 2))) {fixed})'
        grid = f'((Case 1 ((p ({scale} {3*scale})))) (Case 1 ((p (3 1)))))'
        for policy, mode, mean, variance in [('fixed','Posterior',.7,.04),
                                              ('update','Prior',.75,.0375)]:
            result = reference(draws, 'X', 1, {'Z': 1}, policy)
            check.assertAlmostEqual(result.mean, mean)
            check.assertAlmostEqual(result.variance, variance)
            out, = evaluate(execute, f'(Infer.run {net} X 1 ((Z 1)) {mode} {grid})')
            check.assertAlmostEqual(out[1], mean)
            check.assertAlmostEqual(out[2], variance)
    for bad in [model(0, 0), model(-1, 1)]:
        with check.assertRaises(ValueError):
            reference([(1, bad)], 'X', 1, {}, 'fixed')
    draws = [(1, model(0, 1)), (1, model(1, 1))]
    with check.assertRaises(ValueError):
        reference(draws, 'Z', 1, {'Y': 0}, 'fixed')
    check.assertAlmostEqual(reference(draws, 'Z', 1, {'Y': 0}, 'update').mean, .25)
    with check.assertRaises(ValueError):
        reference(draws, 'Z', 1, {'X': 1, 'Y': 0}, 'update')
    # A loop of equality constraints over a three-state variable.
    edge = '((1 0 0) (0 1 0) (0 0 1))'
    cycle = parse(f'((Factor ((A 3) (B 3)) {edge}) (Factor ((B 3) (C 3)) {edge}) '
                  f'(Factor ((C 3) (A 3)) {edge}) (Factor ((A 3)) (2 3 5)))')
    check.assertAlmostEqual(reference([(1, cycle)], 'C', 2, {}, 'fixed').mean, .5)
    print('PASS uncertain factor scale invariance, constrained cycles and support policies')
