"""Independent checks for the second-order BP specification."""
from importlib.util import find_spec
import sys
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
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    for case, reason in result.skipped:
        print('SKIP', case, reason)
    print(f'PASS {result.testsRun-len(result.skipped)} second-order reference checks')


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


class References(unittest.TestCase):
    def setUp(self):
        from evaluation.sobp.parameters import Parameter
        from evaluation.sobp.network import Network, Node
        uniform = Parameter('prior', (1, 1))
        self.shared = Network([Node('A', (), ('p',)), Node('B', ('A',), (0, 'p'))],
                              {'p': uniform})
        self.separate = Network([Node('A', (), ('p',)), Node('B', ('A',), (0, 'q'))],
                                {'p': uniform, 'q': uniform})
        self.diagnostic = Network([Node('A', (), ('p',)), Node('B', ('A',), (.5, 1))],
                                  {'p': uniform})

    def test_analytic(self):
        from evaluation.sobp.analytic import predictive
        for graph, mu, v in [(self.shared, 1/3, 4/45), (self.separate, .25, 7/144),
                             (self.diagnostic, .75, 1/48)]:
            result = predictive(graph, 'B')
            self.assertAlmostEqual(result.mean, mu)
            self.assertAlmostEqual(result.variance, v)

    def test_integration(self):
        try:
            import scipy
        except ImportError:
            self.skipTest('install benchmarks/requirements-uncertainty.txt')
        from math import log
        from evaluation.sobp.integration import integrate
        from evaluation.sobp.network import Network, Node
        from evaluation.sobp.parameters import from_counts, from_stv
        for graph, mu, v in [(self.shared, 1/3, 4/45), (self.separate, .25, 7/144)]:
            result = integrate(graph, 'B', {}, policy='fixed')
            self.assertAlmostEqual(result.mean, mu)
            self.assertAlmostEqual(result.variance, v)
        # P(A|B,p) = 2p/(1+p). Updating reweights by (1+p)/2.
        for policy, mu in [('fixed', 2-2*log(2)), ('update', 2/3)]:
            result = integrate(self.diagnostic, 'A', {'B': 1}, policy=policy)
            self.assertAlmostEqual(result.mean, mu, places=11)
        for law, mu in [(from_counts(0, 2), 1/6), (from_stv(.3, 1), .3),
                        (from_counts(0, 0), .5)]:
            g = Network([Node('X', (), ('p',))], {'p': law})
            result = integrate(g, 'X', {}, policy='fixed')
            self.assertAlmostEqual(result.mean, mu)
            self.assertAlmostEqual(result.variance, law.moments.variance)
        with self.assertRaises(ValueError):
            integrate(self.separate, 'B', {}, policy='fixed', max_points=1)

    def test_sampling(self):
        from evaluation.sobp.integration import sample
        for graph, mu, v in [(self.shared, 1/3, 4/45), (self.separate, .25, 7/144)]:
            result = sample(graph, 'B', {}, policy='fixed', draws=4096, seed=17)
            self.assertEqual(result, sample(graph, 'B', {}, policy='fixed', draws=4096, seed=17))
            for estimate, truth, se in [(result.moments.mean, mu, result.mean_se),
                                        (result.moments.variance, v, result.variance_se)]:
                self.assertGreater(se, 0)
                self.assertLess(abs(estimate-truth), 5*se)
        updated = sample(self.diagnostic, 'A', {'B': 1}, policy='update', draws=2048, seed=5)
        self.assertLess(abs(updated.moments.mean-2/3), 5*updated.mean_se)
        self.assertLess(updated.effective_draws, 2048)

    def test_boundaries(self):
        from evaluation.sobp.network import Network, Node
        from evaluation.sobp.integration import sample
        for node in [Node('X', ('X',), (0, 1)), Node('X', (), (1.1,)),
                     Node('X', (), ('missing',)), Node('X', (), ())]:
            with self.assertRaises(ValueError):
                Network([node], {})
        graph = Network([Node('X', (), (1,))], {})
        for query, evidence in [('X', {'X': 0}), ('Z', {}), ('X', {'Z': 1})]:
            with self.assertRaises(ValueError):
                sample(graph, query, evidence, draws=10, seed=1, policy='update')

    @unittest.skipUnless(find_spec('numpy'), 'VE requires NumPy')
    def test_larger_chain_and_collider(self):
        from evaluation.sobp.integration import sample
        from evaluation.sobp.network import Network, Node
        graph = Network([Node('0', (), (.4,))] +
                        [Node(str(i), (str(i-1),), (0, 1)) for i in range(1, 24)], {})
        result = sample(graph, '23', {}, draws=8, seed=1, policy='fixed')
        self.assertAlmostEqual(result.moments.mean, .4)
        self.assertEqual(result.mean_se, 0)
        graph = Network([Node('A', (), (.25,)), Node('B', (), (.75,)),
                         Node('C', ('A', 'B'), (0, 0, 1, 0))], {})
        self.assertEqual(sample(graph, 'B', {'C': 1}, draws=8, seed=1,
                                policy='update').moments.mean, 0)

    @unittest.skipUnless(find_spec('numpy'), 'VE requires NumPy')
    def test_repeated_parameter_and_complement(self):
        from evaluation.sobp.analytic import predictive
        from evaluation.sobp.integration import sample
        from evaluation.sobp.network import Network, Node
        from evaluation.sobp.parameters import Parameter
        # B occurs if A is false and a second trial succeeds, so Q=p(1-p).
        graph = Network([Node('A', (), ('p',)), Node('B', ('A',), ('p', 0))],
                        {'p': Parameter('prior', (1, 1))})
        result = predictive(graph, 'B')
        self.assertAlmostEqual(result.mean, 1/6)
        self.assertAlmostEqual(result.variance, 1/180)
        # Eleven copies of p on a chain give Q=p^11. Exercise log-space VE.
        chain = Network([Node('0', (), ('p',))] +
                        [Node(str(i), (str(i-1),), (0, 'p')) for i in range(1, 11)],
                        graph.parameters)
        estimate = sample(chain, '10', {}, policy='fixed', seed=1977, draws=512)
        self.assertLess(abs(estimate.moments.mean-1/12), 5*estimate.mean_se)
        self.assertLess(abs(estimate.moments.variance-(1/23-1/144)), 5*estimate.variance_se)
