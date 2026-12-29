# Second-order Factor Graph PLN controls

## What the experiments estimate

For parameter draw θ, let L(θ) = P(e | θ) and Q(θ) = P(Y = 1 | e, θ). The input law describes uncertainty after any training observations. Each experiment must choose how new evidence e affects that law.

| Experiment | Parameter law | Quantity |
|---|---|---|
| Predictive chain, fork or repeated trials | Fixed, no new evidence | Distribution of Q over input parameters |
| Diagnostic evidence or collider | Fixed | Condition the network separately for each draw and retain the original draw weights |
| Learning from new observations | Update | Reweight each draw by L and normalize before taking moments |
| Known parameters | Point masses | Ordinary conditional probability with zero parameter variance |

The fixed and update experiments answer different questions. For a fixed law the mean is E[Q]. For an update it is E[LQ]/E[L]. Never reuse training observations as new evidence. A zero likelihood makes Q undefined. The fixed experiment fails if that occurs on positive parameter mass. Updating assigns those draws zero weight and fails if no supported mass remains.

Report the mean μ and **parameter variance** V = Var(Q) under the selected law. A future binary outcome has variance μ(1−μ), comprising V and the expected conditional noise E[Q(1−Q)]. A certain parameter of 0.5 gives V = 0 and noise 0.25. An equal mixture of certain failure and certain success gives V = 0.25 and zero noise.

The [reference implementation](../tests/evaluation/sobp/targets.py) accepts weighted conditional probabilities. Run the development checks from the repository root with `PYTHONPATH=tests python3 -m unittest test_sobp`.

## Input laws

Use [from_stv](../tests/evaluation/sobp/parameters.py) for a native strength s and confidence c in [0,1]. For c < 1 set n = c/(1−c) and use Beta(½ + sn, ½ + (1−s)n). Its mean is cs + (1−c)/2 and variance is μ(1−μ)/(n+2). At c = 0 the prior is Beta(½,½) regardless of s. At c = 1 use a point mass at s, including s = 0 or 1. Confidence one fixes the parameter. The next event can still be random.

For authored k successes in N Bernoulli trials use `from_counts(k, N)` and Beta(½+k, ½+N−k). Keep the original counts and primitive IDs with the input. The reference labels these laws `counts` and the STV interpretation `stv`. Effective n may be fractional and supplies no trial identities. For example, (s = 0.5, c = 2/3) gives the same law as one success in two trials, without establishing that those trials occurred.

The standard suite checks the independent shape calculation against the existing PeTTa `STV.param Jeffreys` mean and variance. These controls leave native proof arithmetic untouched.

## Message and posterior contract

The [typed records](../tests/evaluation/sobp/records.py) specify normalized binary results for the future MeTTa implementation. A message names the directed edge from source to target. A posterior names the query variable. Both carry the following fields.

| Field | Meaning |
|---|---|
| parameter_ids | Unique parameter names in first-seen order. Repeated uses of one name share one draw. Equal means or equal distributions alone confer no identity. |
| evidence_ids | Unique primitive integer IDs in first-seen order. Preserve the original native stamps separately. Overlap indicates possible dependence and never authorizes a second independent observation. |
| status | One of ok, limit, unsupported, impossible or numerical_failure. Only ok supplies moments. Keep last iterates in separate diagnostics. |
| moments | Mean μ and variance V of the probability of state 1. Require 0 ≤ V ≤ μ(1−μ), allowing 10⁻¹⁵ roundoff at the upper bound. |

In state order (0, 1) the normalized mean vector is (1−μ, μ). The covariance diagonal is V and both off-diagonals are −V. This describes dependence between complementary states of one message. It cannot recover cross-message covariance. Parameter and evidence IDs describe provenance, without estimating the strength of a dependency.

For example, `Message("rule", "Y", ("theta",), (17, 8), "ok", Moments(.5, .125))` carries uncertainty about Y. A posterior has no native proof confidence or new stamp. Never assert a marginal as a fresh independent PLN premise. Native proof replay still compares original STVs and stamps.

## Independent reference calculations

Declare a binary Bayesian network in topological order. A node has one probability of state 1 per parent assignment, last parent varying fastest. For example, the rows (0, p) mean that B is false when A is false and otherwise succeeds with probability p. Declare a complete conditional table for multiple parents. Two separate implication potentials for one child need not form a normalized conditional table.

- [Analytic moments](../tests/evaluation/sobp/analytic.py) enumerate worlds for a predictive query without evidence, up to eight nodes. For each parameter count i true and j false uses, then integrate with B(a+i,b+j)/B(a,b). For the second moment use pairs of worlds with shared parameters and separate outcomes. Calculations use rational decimal inputs until the final conversion to floats.
- [Numerical integration](../tests/evaluation/sobp/integration.py) uses a product of normalized Gauss–Jacobi rules, default order 16 and maximum 65,536 points. Increase order and compare estimates for diagnostic ratios. The order alone gives no error guarantee.
- [Monte Carlo](../tests/evaluation/sobp/integration.py) draws once per distinct ID per replicate, reusing that value in every matching row. Distinct IDs have independent laws. Arbitrary correlations between different IDs remain outside these controls. The update policy uses self-normalized likelihood weights. Report seed, draw count, effective draws 1/Σw² and approximate standard errors for both moments. For normalized weights w, N draws and centered quantity h, the standard error is √[N/(N−1) Σ(w h)²]. Use h = Q−μ for the mean and h = (Q−μ)²−V for the variance. Low effective counts call for more draws. These errors describe sampling variability only.
- For each integration point or draw the [conditional solver](../tests/evaluation/sobp/network.py) enumerates up to ten unobserved variables. Larger controls use the existing NumPy log-space variable elimination routine with its table budget. Neither path calls the BP solver under test.

### Reproduce the tied-parameter control

Use the environment from [the uncertainty controls](UNCERTAINTY.md) with NumPy and SciPy installed. Run from the repository root.

```sh
PYTHONPATH=tests .venv/import-check/bin/python -B - <<'PY'
from evaluation.sobp.network import Network, Node
from evaluation.sobp.parameters import Parameter
from evaluation.sobp.analytic import predictive
from evaluation.sobp.integration import integrate, sample

uniform = Parameter('prior', (1, 1))
for key in ('p', 'q'):
    graph = Network([Node('A', (), ('p',)), Node('B', ('A',), (0, key))],
                    {'p': uniform, key: uniform})
    print(predictive(graph, 'B'))
    print(integrate(graph, 'B', {}, policy='fixed'))
    print(sample(graph, 'B', {}, policy='fixed', draws=4096, seed=17))
PY
```

| Uniform inputs | Analytic mean | Analytic variance | Sample mean ± SE | Sample variance ± SE |
|---|---:|---:|---:|---:|
| Shared p, Q = p² | 1/3 | 4/45 | 0.33118 ± 0.00465 | 0.08842 ± 0.00149 |
| Independent p and q, Q = pq | 1/4 | 7/144 | 0.24713 ± 0.00342 | 0.04791 ± 0.00112 |

Quadrature agreed with both analytic moments within 10⁻¹². For a separate diagnostic test set P(A) = p uniform, P(B | A) = 1 and P(B | ¬A) = ½. Observing B gives Q = 2p/(1+p). Its fixed-law mean is 2−2 log 2, while updating the law gives 2/3. These results establish expected answers for testing SOBP in Section 12.2.
