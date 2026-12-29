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
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    print(f'PASS {result.testsRun} second-order reference checks')
