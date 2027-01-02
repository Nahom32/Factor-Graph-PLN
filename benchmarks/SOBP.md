# Second-order Factor Graph PLN controls

See the [ConceptNet benchmark](concept-sobp/README.md) for the full-index comparison of SOBP, SOLBP, scalar BP and vanilla PLN, including the effect of representing a known source as an observation.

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

## 12.2. Binary polytree updates

We adapt the two-moment Beta representation of [Kaplan and Ivanovska (2018)](https://doi.org/10.1016/j.ijar.2017.10.031) to a factor tree. The target is the **fixed** law above. Hard observations condition network variables. They do not revise the input Beta shapes. This is a moment implementation with a local delta approximation for normalization, following the [message Jacobian approach](https://arxiv.org/abs/2208.07368). It estimates two moments of the distribution.

### Incoming distributions

For a normalized binary message with state-1 mean m and variance v the state means are (1−m,m). The two diagonal covariances are v and the off-diagonals are −v. A hard observation has zero variance. An empty variable cavity sends (½,½) with zero variance, which is a neutral likelihood. A zero-confidence STV instead describes an uncertain parameter with variance ⅛.

Use one independent Beta law per uncertain CPT row. Assume distinct incoming subtrees have independent parameters. Repeated use of the same row **within** a sum must preserve its covariance, including the negative covariance of complementary states. A tied parameter across rows or overlapping evidence IDs violates the assumed independence. Reject it until explicit dependence tracking is available.

### Collect toward a single query

The bipartite tree has one factor per child and its parents. Direct edges toward the requested variable. Each sender first collects all neighbors except its recipient. A variable multiplies their messages componentwise, including local hard evidence. For factor f and recipient i, form two unnormalized components

    U(b) = Σ over assignments x with x_i=b of f(x) ∏_{j≠i} M_j(x_j).

For the predictive direction, i is the child. For one parent with probability P and conditional rows T₀ and T₁ the state-1 result is (1−P)T₀ + PT₁. Its variance is E[(1−P)²]Var(T₀) + E[P²]Var(T₁) + Var(P)(E[T₁]−E[T₀])². For the diagnostic direction, i is a parent. Sum over the child and other parents. If the child sends state-1 likelihood R, the single-parent result for b is (1−R)(1−T_b) + RT_b. Both branches share R. This direction also permits explaining away at a collider.

Compute each mean by summing products of means. For each pair of terms compute their covariance by pairing corresponding inputs. For independent blocks (A,C) and (B,D),

    Cov(AB,CD) = Cov(A,C)(E[B]E[D] + Cov(B,D)) + E[A]E[C]Cov(B,D).

Summing over term pairs gives V₀, V₁ and C = Cov(U₀,U₁). This centered calculation avoids subtracting nearly equal raw second moments. It is quadratic in the number of local table entries. The tree schedule avoids joint enumeration across the whole graph.

### Normalization and approximation

With z = E[U₀]+E[U₁], p = E[U₁]/z, use the first-order variance of U₁/(U₀+U₁)

    v ≈ (p² V₀ + (1−p)² V₁ − 2p(1−p) C) / z².

If the sum is constant, this transformation is exact. Otherwise the ratio of means approximates the mean of the ratio. Uncertain diagnostic likelihoods can bias both moments even on a tree. A zero normalizer signals impossible evidence. Do not assign it a uniform posterior.

Represent feasible moments by Beta(pk,(1−p)k) with k = p(1−p)/v − 1, or a point mass when v = 0. Retaining just these moments loses higher-order shape. A nonpositive concentration for positive variance has no proper Beta match and must surface as numerical failure. Check the deterministic limit against ordinary sum-product and quantify diagnostic error against integration before interpreting confidence.

### Running on PeTTa

Use `python3 run.py run PATH` with either of these expressions in a MeTTa program.

```metta
!(println! (SOBP.query
    ((Sentence (A (stv 0.5 1)) (7))
     (Sentence ((Implication A B) (stv 1 0.5)) (8)))
    B ((A 1 9))))

!(println! (SOBP.run
    ((CPT A () ((Point 0.5)))
     (CPT B (A) ((Point 0.02) (Row theta (8) (Beta 1.5 0.5)))))
    B ((A 1 9))))
```

Both yield state-1 moments `(M 0.75 0.0625)`. The first answer is `(Posterior B (A B) (7 8 9) Ok (M 0.75 0.0625))`. The second uses an anonymous fixed root, so its parameter list is `(theta)` and its evidence list is `(8 9)`. A posterior summarizes the entire submitted tree, including neutral branches. Its IDs record inputs and do not certify a proof.

- `SOBP.query` takes already revised sentences, an atomic target and hard observations (variable, integer state, primitive integer ID). Supply all root priors explicitly. Each sentence's child names its parameter. An implication uses the 0.02 false branch of the current STV mapping. Multiple definitions of a child and unsupported link types require an explicit modeling decision.
- `SOBP.run` takes a connected list of `(CPT child (parents...) (rows...))` with 2^k rows for k parents. Use `(Point p)` for a constant or `(Row name (ids...) law)` with a Beta, Point or stv law. Use unique symbolic names for parameters and distinct integer IDs for evidence. Rows follow binary parent order with the last parent changing fastest.
- Internal messages use `(M mean variance)`. The recursive call supplies edge endpoints and the validated network supplies provenance. `SOBP.fit` converts a valid message to a Beta or point law on demand. Variable cavities combine messages in table order. Each combination uses the normalized product approximation above.
- Failures return a bare status without moments. `Invalid` indicates malformed tables or observations, `Unsupported` an incompatible topology, translation or reused provenance, `Impossible` a zero normalizer and `NumericalFailure` an infeasible moment projection. The implementation uses floating-point arithmetic. Extremely small masses may underflow.

### Development comparison

Run `.venv/import-check/bin/python run.py sobp` with the pinned [NumPy and SciPy requirements](requirements-uncertainty.txt). An optional output directory follows `sobp`. The [15 control results](sobp-comparison.csv) were byte-identical on default and October PeTTa. These are small correctness checks on constructed networks.

In the chain, P(A) has a Jeffreys posterior after n/2 successes in n trials. P(B | A) = 1 and P(B | ¬A) = ½. The forward prediction for B always has mean 0.75. Its variance shrinks from 0.03125 to 0.000613 as n grows. SOBP agreed with analytic means and variances to within 10⁻¹² on all four predictions and a three-parameter collider.

For the reverse query, observe B and estimate the moments of P(A | B, θ) under the fixed parameter law. Gauss–Jacobi orders 16 and 32 agreed within 10⁻¹². The ratio approximation consistently overestimated the mean and underestimated the variance in these four cases.

| Training trials | SOBP mean | Integrated mean | Absolute mean error | SOBP variance | Integrated variance |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.666667 | 0.585786 | 0.080880 | 0.098765 | 0.121320 |
| 2 | 0.666667 | 0.627417 | 0.039250 | 0.049383 | 0.057141 |
| 10 | 0.666667 | 0.654016 | 0.012650 | 0.016461 | 0.017549 |
| 100 | 0.666667 | 0.665210 | 0.001457 | 0.001937 | 0.001953 |

With all parameters fixed, six chain, fork and collider queries agreed with converged `BP.run` within 10⁻¹² and returned zero parameter variance. The tests cover both evidence directions and impossible observations. They do not establish calibration on unseen data or support for loops.

## 12.3. Second-order loopy BP

This is a binary factor-graph adaptation of the local delta method in [Hougen et al., equations 17–19](https://arxiv.org/pdf/2208.07368). As in Section 12.2, the target uses the fixed parameter law. Apply the local function to input means, then sum Jᵢ Σᵢ Jᵢᵀ for independent input blocks. For binary normalized messages each block reduces to one state-1 variance. `SOLBP.covariance` restores the full matrix with negative off-diagonals.

For unnormalized factor sums a and b in states 0 and 1, p = b/(a+b). Each state-1 parameter or incoming message x has derivative

    ∂p/∂x = ((1−p) ∂b/∂x − p ∂a/∂x) / (a+b).

Differentiate products without division by x. Sum contributions of x and its complement across assignments before squaring. Distinct CPT rows and incoming messages are treated as independent. Variable fusion uses xy/z with z = xy + (1−x)(1−y) and derivatives y(1−y)/z² and x(1−x)/z². This first-order calculation drops products of variances that tree SOBP retains. Loops can also make incoming messages dependent even with distinct primitive IDs. The resulting covariance is an approximation and supplies no native proof confidence.

### Running SOLBP

Use the same explicit CPTs and stamped observations as `SOBP.run`. The four final arguments are maximum sweeps, mean tolerance, covariance tolerance and update rate. For example, the following query uses a shared ancestor and two paths to D.

```metta
!(println! (SOLBP.run
  ((CPT A () ((Row prior (1) (Beta 2 2))))
   (CPT B (A) ((Point 0) (Point 1)))
   (CPT C (A) ((Point 0) (Point 1)))
   (CPT D (B C) ((Point 0) (Point 1) (Point 1) (Point 0))))
  D () 50 1e-9 1e-10 0.8))
```

The input must form a connected directed acyclic network, in any table order. Undirected cycles are allowed. Missing children or malformed inputs return Invalid. Directed cycles, disconnected graphs and repeated evidence or parameter IDs return Unsupported. Before iteration, `SOLBP.support` checks whether any joint assignment can satisfy the observations. If each observed table has strictly positive entries, support follows immediately. Otherwise the implementation searches in topological order, pruning impossible branches. This exact structural check can be exponential and is outside the sweep budget.

Initialize each factor-to-variable message to mean 0.5 and variance zero. Each sweep recomputes variable cavities from the current messages, excluding the recipient factor. Both moments move toward the proposals by the update rate in (0,1]. Damping relaxes fixed-point coordinates. It does not mix distributions. Stop only when both maximum absolute differences from the **undamped** proposals satisfy their tolerances. The returned belief uses the checked iterate. `SOLBP.trace` additionally prints both residuals per complete sweep.

The result form is `(SOLBP status sweeps meanResidual covarianceResidual support covariance posterior)`. In binary normalization the largest absolute covariance entry change equals the variance change. Only Converged supplies a posterior. Limit withholds the answer. Impossible means the support check failed. ZeroNormalizer indicates a local failure despite global support. InvalidCovariance flags a probability variance outside [0,p(1−p)]. NA means no complete residual measurement was available for that sweep.

In the example, B and C are identical and D is their exclusive OR. Exact P(D) is zero. The two branches appear independent to SOLBP and it converges to 0.5. Observing D = 1 instead causes the support check to return Impossible before iteration. Convergence alone certifies neither correctness nor support.

### SOLBP development results

Run `.venv/import-check/bin/python run.py solbp` from the repository root. Use an optional output directory and `--petta vendor/PeTTa-October` to compare runtimes. Both produced identical [control records](solbp-comparison.csv). The [comparison script](../tests/evaluation/sobp/loopy.py) uses exact conditional enumeration at each integration point under the fixed parameter law. Gauss–Jacobi orders 16 and 24 agreed to 10⁻¹². With a 150-sweep budget, update rate 0.8 and tolerances of 10⁻⁹ for mean and 10⁻¹⁰ for covariance, all nine runs converged in 15–20 sweeps.

| Control | SOLBP mean | Reference mean | Absolute mean error | SOLBP variance | Reference variance | Absolute variance error |
|---|---:|---:|---:|---:|---:|---:|
| Tree prediction | .75000 | .75000 | <10⁻⁹ | .02083 | .02083 | <10⁻⁹ |
| Tree diagnosis | .66667 | .61371 | .05296 | .06584 | .07819 | .01234 |
| Tree product | .25000 | .25000 | <10⁻⁹ | .04167 | .04861 | .00694 |
| Diamond XOR | .50000 | 0 | .50000 | 0 | 0 | 0 |
| Diamond, point prior | .77510 | .77886 | .00377 | 0 | 0 | 0 |
| Diamond, Beta(1,1) | .77510 | .69935 | .07575 | .04052 | .06769 | .02717 |
| Diamond, Beta(20,20) | .77510 | .77407 | .00102 | .00296 | .00307 | .00011 |
| Two observed children, (1,0) | .60630 | .60523 | .00107 | .03958 | .03970 | .00012 |
| Two observed children, (1,1) | .81146 | .78824 | .02322 | .01644 | .02225 | .00581 |

On the three common trees SOLBP and SOBP agreed on the means to within 10⁻⁸. Both approximate diagnostic normalization. For the product of two independent uniform probabilities, tree SOBP recovered the integrated variance 7/144. SOLBP gave 1/24, dropping the product of the two input variances, 1/144.

The noisy diamonds share the same prior mean and conditional tables. SOLBP produces the same mean for all three because variance does not feed back into its mean updates. The integrated diagnostic means differ. The XOR case isolates another source of error, correlation between paths. Even a zero variance estimate and a small residual can accompany a wrong decision. These examples diagnose failure modes and do not estimate their frequency on real networks.

See [shared parameters and evidence](DEPENDENCE.md) for cross-message covariance and conditional integration.
