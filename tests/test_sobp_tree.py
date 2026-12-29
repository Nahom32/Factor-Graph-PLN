"""PeTTa regression cases for the binary two-moment tree solver."""
from test_elimination import evaluate
from test_stv import close


def cases(execute, pairs):
    for (expr, expected), actual in zip(pairs, evaluate(execute, *(e for e, _ in pairs))):
        close(actual, expected, expr)


def run(execute):
    cases(execute, [
        ('(SOBP.fromSTV (stv 0.9 0))', ['Beta', .5, .5]),
        ('(SOBP.fromSTV (stv 0.75 0.5))', ['Beta', 1.25, .75]),
        ('(SOBP.fromSTV (stv 0.4 1))', ['Point', .4]),
        ('(SOBP.fromSTV (stv -1 0.2))', 'Invalid'),
        ('(SOBP.fromSTV (stv 0.2 1.1))', 'Invalid'),
        ('(SOBP.fromSTV (stv Bad 0.3))', 'Invalid'),
        ('(SOBP.law (Beta 0 1))', 'Invalid'),
        ('(SOBP.law (Point 2))', 'Invalid'),
        ('(SOBP.law (Beta 1 2))', ['M', 1/3, 1/18]),
        ('(SOBP.law (Point 1))', ['M', 1, 0]),
    ])
    print('PASS SOBP Jeffreys shapes and deterministic limits')
    cases(execute, [
        ('(SOBP.not (M 0.25 0.04))', ['M', .75, .04]),
        ('(SOBP.times (M 0.5 0.125) (M 0.5 0.125))', ['M', .25, 5/64]),
        ('(SOBP.fit (M 0.5 0.125))', ['Beta', .5, .5]),
        ('(SOBP.fit (M 0.6 0))', ['Point', .6]),
        ('(SOBP.fit (M 0.5 0.25))', 'NumericalFailure'),
        ('(SOBP.fit (M 0.1 -0.1))', 'NumericalFailure'),
        ('(SOBP.norm (M 0 0) (M 0 0) 0)', 'Impossible'),
        ('(SOBP.norm (M 0.5 0.1) (M 0.5 0.1) -0.1)', ['M', .5, .1]),
        ('(SOBP.fuse (M 0.5 0.1) (M 0.5 0))', ['M', .5, .1]),
    ])
    print('PASS SOBP products, complements, covariance and Beta projection')
    graph_checks(execute)
    tree_checks(execute)
    adapter_checks(execute)
    comparison_checks(execute)


ROOT = '(CPT A () ((Row t (7) (Beta 1 1))))'
EDGE = '(CPT B (A) ((Point 0) (Row u (8) (stv 0.8 1))))'
CHAIN = f'({ROOT} {EDGE})'
FORK = f'({ROOT} {EDGE} (CPT C (A) ((Point 0) (Point 1))))'
COLLIDER = ('((CPT A () ((Point 0.25))) (CPT B () ((Point 0.75))) '
            '(CPT C (A B) ((Point 0) (Point 0) (Point 1) (Point 0))))')


def graph_checks(execute):
    cases(execute, [("(SOBP.all ())", "true"), ("(SOBP.all (True True True))", "true"),
                    ("(SOBP.all (True False True))", "false"), ("(SOBP.all (True Bad))", "false")])
    cases(execute, [(f'(SOBP.validate {net} {query} {obs})', status)
                    for net, query, obs, status in [
        (CHAIN, 'B', '((A 1 9))', 'Ok'), (COLLIDER, 'C', '()', 'Ok'),
        (CHAIN, 'X', '()', 'Invalid'), (CHAIN, 'A', '((X 0 5))', 'Invalid'),
        (CHAIN, 'A', '((A 2 6))', 'Invalid'), (CHAIN, 'A', '((A 0 3) (A 1 4))', 'Invalid'),
        (CHAIN, 'A', '((A 1 7))', 'Unsupported'),
        (CHAIN.replace('Row u', 'Row t'), 'A', '()', 'Unsupported'),
        (CHAIN.replace('(8)', '(7)'), 'A', '()', 'Unsupported'),
        (CHAIN.replace('(A)', '(D)'), 'A', '()', 'Invalid'),
        (CHAIN.replace('(8)', '(bad)'), 'A', '()', 'Invalid'),
        (CHAIN.replace('(Point 0)', ''), 'A', '()', 'Invalid'),
        (CHAIN.replace('Beta 1 1', 'Beta 0 1'), 'A', '()', 'Invalid'),
        (f'({ROOT} {ROOT})', 'A', '()', 'Invalid'),
        (f'({ROOT} (CPT D () ((Point 1))))', 'A', '()', 'Unsupported'),
        (f'({EDGE} (CPT A (B) ((Point 0) (Point 1))))', 'A', '()', 'Unsupported'),
        (FORK[:-1]+' (CPT D (B C) ((Point 0) (Point 1) (Point 1) (Point 1))))',
         'D', '()', 'Unsupported'),
    ]])
    print('PASS SOBP tree, CPT and provenance validation')


def tree_checks(execute):
    # B=.8*A with A uniform. Reverse evidence B=1 makes A certain.
    def expected(x, ids, stamps, m, v):
        return ['Posterior', x, ids, stamps, 'Ok', ['M', m, v]]
    pairs = [
        (f'(SOBP.run {CHAIN} B ())', expected('B', ['t','u'], [7,8], .4, .64/12)),
        (f'(SOBP.run {CHAIN} A ((B 1 9)))', expected('A', ['t','u'], [7,8,9], 1, 0)),
        (f'(SOBP.run {FORK} C ((B 1 9)))', expected('C', ['t','u'], [7,8,9], 1, 0)),
        (f'(SOBP.run {COLLIDER} C ())', expected('C', [], [], 1/16, 0)),
        (f'(SOBP.run {COLLIDER} A ((C 1 1)))', expected('A', [], [1], 1, 0)),
        (f'(SOBP.run {COLLIDER} B ((C 1 1)))', expected('B', [], [1], 0, 0)),
        (f'(SOBP.run {CHAIN} A ((A 0 1) (B 1 2)))', 'Impossible'),
        (f'(SOBP.run {CHAIN} A ((A 1 7)))', 'Unsupported'),
        (f'(SOBP.run {CHAIN} X ())', 'Invalid'),
        (f'(SOBP.run ({ROOT}) A ())', expected('A', ['t'], [7], .5, 1/12)),
    ]
    cases(execute, pairs)
    print('PASS SOBP chain, fork, collider, hard evidence and failures')


def adapter_checks(execute):
    fact = '(Sentence (A (stv 0.5 1)) (7))'
    rule = '(Sentence ((Implication A B) (stv 0.8 1)) (8))'
    uncertain = '(Sentence ((Implication A B) (stv 1 0.5)) (8))'
    cases(execute, [
        (f'(SOBP.query ({fact} {rule}) B ())',
         ['Posterior', 'B', ['A','B'], [7,8], 'Ok', ['M', .41, 0]]),
        (f'(SOBP.query ({fact} {uncertain}) B ((A 1 9)))',
         ['Posterior', 'B', ['A','B'], [7,8,9], 'Ok', ['M', .75, 1/16]]),
        (f'(SOBP.query ({fact} {rule} {uncertain}) B ())', 'Unsupported'),
        (f'(SOBP.query ({fact} {rule.replace("Implication", "Similarity")}) B ())',
         'Unsupported'),
        (f'(SOBP.query ({fact} {rule.replace("(8)", "(7)")}) B ())', 'Unsupported'),
    ])
    print('PASS SOBP native STV adapter and explicit exclusions')


def comparison_checks(execute):
    from evaluation.sobp.comparison import compare
    from importlib.util import find_spec
    numerical = find_spec('scipy') is not None
    rows = compare(execute, numerical=numerical)
    fixed = [r for r in rows if r['reference'] == 'BP.run']
    assert len(fixed) == 6
    for r in fixed:
        assert r['mean_error'] < 1e-12 and r['variance'] == 0
    predictive = [r for r in rows if r['reference'] == 'analytic']
    assert len(predictive) == 5
    for r in predictive:
        assert max(r['mean_error'], r['variance_error']) < 1e-12
    if numerical:
        diagnostic = [r for r in rows if r['reference'] == 'quadrature']
        assert len(diagnostic) == 4
        for r in diagnostic:
            # At mean p=.5, conditioning on B gives 2p/(1+p) with slope 8/9.
            close(r['mean'], 2/3, 'diagnostic mean')
            close(r['variance'], (8/9)**2/(4*(r['trials']+2)), 'diagnostic variance')
        assert 0 < diagnostic[-1]['mean_error'] < diagnostic[0]['mean_error']
        assert 0 < diagnostic[-1]['variance_error'] < diagnostic[0]['variance_error']
    else:
        print('SKIP SOBP diagnostic integration without SciPy')
    print(f'PASS {len(rows)} SOBP predictive, diagnostic and scalar BP controls')
