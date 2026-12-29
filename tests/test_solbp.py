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
