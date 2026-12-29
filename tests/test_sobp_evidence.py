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
