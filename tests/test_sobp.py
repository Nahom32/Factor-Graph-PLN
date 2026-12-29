"""Independent checks for the second-order BP specification."""
import unittest


class Targets(unittest.TestCase):
    def test_observation_policy(self):
        from evaluation.sobp.targets import summarize
        # Two equally likely parameter settings with opposite evidence likelihoods.
        rows = [(0.5, 0.25, 0.), (0.5, 0.75, 1.)]
        fixed = summarize(rows, policy='fixed')
        updated = summarize(rows, policy='update')
        self.assertEqual((fixed.mean, fixed.variance), (.5, .25))
        self.assertEqual((updated.mean, updated.variance), (.75, .1875))
        self.assertEqual(updated.outcome_variance, .1875)
        self.assertEqual(updated.conditional_noise, 0)
        known = summarize([(1, 1, .5)], policy='fixed')
        self.assertEqual((known.variance, known.conditional_noise), (0, .25))

    def test_zero_likelihood(self):
        from evaluation.sobp.targets import summarize
        rows = [(.5, 0, None), (.5, 1, .4)]
        self.assertEqual(summarize(rows, policy='update').mean, .4)
        for data, policy in [(rows, 'fixed'), (rows[:1], 'update'), (rows, 'guess'),
                             ([(1, 1, float('nan'))], 'fixed'), ([], 'fixed')]:
            with self.assertRaises(ValueError):
                summarize(data, policy=policy)


def run(execute):
    check_petta(execute)
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    print(f'PASS {result.testsRun} second-order reference checks')


class Mapping(unittest.TestCase):
    def test_jeffreys(self):
        from evaluation.sobp.parameters import from_counts, from_stv
        self.assertEqual(from_stv(.8, 0).shapes, (.5, .5))
        self.assertEqual(from_stv(.75, .5).shapes, (1.25, .75))
        self.assertIsNone(from_stv(.4, 1).shapes)
        self.assertEqual(from_stv(.4, 1).moments.variance, 0)
        authored = from_counts(1, 2)
        inferred = from_stv(.5, 2/3)
        self.assertAlmostEqual(inferred.moments.variance, 1/16)
        self.assertEqual(authored.shapes, (1.5, 1.5))
        self.assertNotEqual(inferred.source, authored.source)
        for s, c in [(-1, 0), (2, .5), (0, float('nan')), (.5, 1.1)]:
            with self.assertRaises(ValueError):
                from_stv(s, c)
        for k, n in [(-1, 3), (4, 3), (1.5, 2), (True, 1)]:
            with self.assertRaises(ValueError):
                from_counts(k, n)


def check_petta(execute):
    from evaluation.sobp.parameters import from_stv
    from test_elimination import evaluate
    cases = [(0., 0.), (.75, .5), (1., .8), (.375, 1.)]
    rows = evaluate(execute, *(f'(STV.param Jeffreys (Sentence (X (stv {s} {c})) (17)))'
                               for s, c in cases))
    check = unittest.TestCase()
    for (s, c), row in zip(cases, rows):
        expected = from_stv(s, c).moments
        check.assertEqual(row[:2], ['Param', 'X'])
        check.assertAlmostEqual(row[2], expected.mean, places=12)
        check.assertAlmostEqual(row[3], expected.variance, places=12)
    print('PASS Jeffreys reference moments against PeTTa STV.param')


class Records(unittest.TestCase):
    def test_binary_message_and_posterior(self):
        from evaluation.sobp.records import Message, Posterior
        from evaluation.sobp.targets import Moments
        msg = Message('rule', 'Y', ('theta',), (17, 8), 'ok', Moments(.5, .125))
        self.assertEqual(msg.covariance, ((.125, -.125), (-.125, .125)))
        result = Posterior('Y', msg.parameter_ids, msg.evidence_ids, 'ok', msg.moments)
        self.assertEqual(result.evidence_ids, (17, 8))
        self.assertFalse(hasattr(result, 'confidence'))
        self.assertFalse(hasattr(result, 'stamp'))
        failed = Posterior('Y', (), (), 'impossible', None)
        self.assertIsNone(failed.covariance)

    def test_invalid_records(self):
        from evaluation.sobp.records import Message, Posterior
        from evaluation.sobp.targets import Moments
        p = Moments(.5, .1)
        for ids, stamps, status, value in [
                (('p', 'p'), (), 'ok', p), ((), (3, 3), 'ok', p),
                ((), (), 'ok', None), ((), (), 'unknown', None),
                ((), (), 'limit', p), ((), (), 'ok', Moments(.1, .11)),
                ((), (), 'ok', Moments(float('nan'), 0))]:
            with self.assertRaises(ValueError):
                Posterior('Y', ids, stamps, status, value)
        with self.assertRaises(ValueError):
            Message('X', 'X', (), (), 'ok', p)
