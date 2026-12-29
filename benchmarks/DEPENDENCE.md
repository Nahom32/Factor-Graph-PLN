# 12.4. Dependence in second-order Factor Graph PLN

## What needs to be shared?

The [tree implementation](SOBP.md) retains two moments within a binary message. Our [SOLBP baseline](SOBP.md#123-second-order-loopy-bp) linearizes each local update under incoming independence. Three different dependencies matter.

| Source of dependence | Required information | Example |
|---|---|---|
| Same uncertain parameter | One parameter ID and one law, reused at every occurrence | Two trials governed by the same reliability |
| Different parameters learned from some of the same observations | Primitive IDs identify overlap. A joint law or an explicit generative model specifies its effect. | Two rules estimated from partially overlapping trials |
| Same random state reaching a query along multiple paths | Preserve the state until the branches recombine | Two copies of A feeding XOR |

A stamp alone determines neither the sign nor the magnitude of a covariance. Equal marginal laws do not imply identity. Even perfect parameter covariance tracking cannot repair an approximation that lost dependence between two copies of a state.

## Prior work and derivation

[Kaplan and Ivanovska (2018)](https://doi.org/10.1016/j.ijar.2017.10.031) use Beta moment matching for binary polytrees. [Hougen et al. (2022), equations 17–19](https://arxiv.org/pdf/2208.07368) linearize message updates for uncertain Bayesian networks. [Cerutti et al. (2021)](https://arxiv.org/abs/2102.10865) track dependencies in probabilistic circuits with uncertain Beta leaves. The implementation below uses standard conditional sum-product and numerical integration as a small-network control. We make no novelty claim.

For a vector message Y = f(X₁,…,Xₙ), write Jᵢ for its partial Jacobian at the input means. Centering and multiplying the linearized update by its transpose gives

    Cov(Y) ≈ Σᵢ Jᵢ Σᵢᵢ Jᵢᵀ + Σᵢ<ⱼ (Jᵢ Σᵢⱼ Jⱼᵀ + Jⱼ Σⱼᵢ Jᵢᵀ).

If the messages depend on a common vector θ, the first-order cross block is Dᵢ Cov(θ) Dⱼᵀ with Dᵢ = ∂Xᵢ/∂θ. The independent update discards the second sum. Opposite signs can cancel, as in X and 1−X. For products even the mean requires a correction.

    E[XY] = E[X] E[Y] + Cov(X,Y)
    Var(XY) = E[X²Y²] − E[XY]²

For independent uniforms, the product has mean 1/4 and variance 7/144. Reusing one uniform gives E[θ²] = 1/4 + 1/12 = 1/3 and variance 1/5 − 1/9 = 4/45. Pairwise covariance alone cannot supply every fourth moment.

## Choice of reference implementation

Use aligned weighted draws of the entire parameter vector. A factor or separator message carries the same draw index through every multiplication and elimination. Within draw k, retain shared state axes until all incident factors have been collected. Across draws compute the covariance of scalar messages X and Y as Σₖ wₖ(Xₖ−μₓ)(Yₖ−μᵧ) with normalized weights. Thus products use the full joint law represented on the grid. No linearization or pairwise independence assumption is needed within an explicitly supplied joint grid.

The target is the [fixed parameter law](SOBP.md#what-the-experiments-estimate). Condition and normalize within each draw, then average. Never count the same training stamp as an additional observation. This design trades extra conditional solves and separator storage for dependence preservation. Cost grows with induced width and the number of joint draws. It is a control for small models, separate from the scalable loopy schedule.

## PeTTa interface

Use the [SOBP conditional-table format](SOBP.md#running-on-petta). Supply an explicit prior for every root, one table per child and one ID per parameter. The following two trials use a single reliability.

```metta
!(println! (Dep.run
  ((CPT A () ((Row p (7) (Beta 1 1))))
   (CPT B (A) ((Point 0) (Row p (7) (Beta 1 1)))))
  B ()))
```

This yields `(Posterior B (p) (7) Ok (M 0.333333… 0.088888…))`. Change the second row to `(Row q (8) (Beta 1 1))` for independent trials. Repeated IDs must agree on both law and canonical stamp set. Repeated identical stamps or observations supply no new weight. Distinct declarations for one parameter, inconsistent primitive observations or multiple assignments to one observed variable return Conflict. Supply one canonical observation record per variable. Use `(Dep.retract ((A 1 9)) 9)` to remove an observation by ID and rerun with the resulting list. This is fresh inference. It does not undo training data inside a Beta prior.

[Dep.run](../src/sobp-evidence.metta) rejects overlapping training stamps across different IDs with Overlap. An observation reusing a training stamp also returns Overlap. For a known coupling use `(Dep.joint network target observations cases)`. Each case has the form `(Case weight ((p value) (q value)))`. Weights must be positive. Each case binds every declared parameter exactly once. Marginal means and variances must match the declared laws to 10⁻¹⁰. The caller supplies the higher moments and dependence structure. An explicit coupling permits overlap between distinct training IDs but never authorizes observation reuse.

[Cov.grid](../src/covariance.metta) generates a tensor product of three-point Gauss–Jacobi quadrature rules. Each distinct Beta ID adds one axis. Point masses add one binding with weight one. Eigenvalues of the three-by-three Jacobi matrix give interior nodes. The normalized squares of the first eigenvector coordinates give weights. A three-point rule integrates polynomials through degree five in each parameter. Reusing a parameter twice in a predictive product gives degree four for its second moment. More reuses or ratios under diagnostic evidence can incur integration error. For more than six independent Beta axes the automatic path returns Budget. Supply explicit cases when appropriate.

At each joint point the MeTTa implementation compiles conditional rows to binary factors. It eliminates nonquery variables in reverse input order, joining the participating parameter and evidence IDs in each separator message. Before returning the normalized result it checks the final provenance against the submitted IDs. No new native STV or proof stamp is created. Zero evidence mass on every grid point returns Impossible. Zero mass on a subset returns UndefinedConditional because dropping those points would change the fixed law. Very small masses can underflow. These checks describe the represented grid.

## Development cost

Run `python3 run.py dependence-cost` with SWI-Prolog and /usr/bin/time on macOS or GNU time on Linux. The [40 process measurements](dependence-cost.csv) use the default PeTTa host on macOS, SWI-Prolog 9.2.9. Four pairs per case alternated method order. Each process warmed up once, then timed five calls inside PeTTa. Entries below are medians across processes of within-process median milliseconds and peak resident MiB, including the runtime. Peak differences are noisy and do not isolate allocations.

| Model | Joint points | SOLBP ms | Joint ms | SOLBP MiB | Joint MiB |
|---|---:|---:|---:|---:|---:|
| Independent product | 9 | 3.424 | 1.742 | 34.254 | 34.264 |
| Shared product | 3 | 3.325 | 0.710 | 34.279 | 34.250 |
| Diamond, wide prior | 3 | 17.764 | 1.523 | 35.924 | 34.229 |
| Two observed children | 9 | 18.047 | 3.978 | 34.324 | 34.258 |
| Four independent parameters | 81 | 10.112 | 30.453 | 34.256 | 35.877 |

The shared-product SOLBP comparator deliberately unties the occurrences, retaining identical marginal laws. SOLBP otherwise rejects repeated IDs. Both methods include preparation and solving. Their algorithms and stopping rules differ, so the differences measure the whole strategy. On small graphs the few conditional solves cost less than damped iteration. At 81 points the joint solver used about 20.34 ms more and its median peak rose by 1.62 MiB. This illustrates the grid cost without establishing a general crossover threshold.

## Matched controls

Reproduce [nine results](dependence.csv) with `.venv/import-check/bin/python run.py dependence` using [these dependencies](requirements-uncertainty.txt). Default and October PeTTa produced identical CSVs. The [control generator](../tests/evaluation/sobp/dependence.py) fixes both marginal laws to uniform. The SOLBP baseline represents the independence assumption by removing ties and overlapping stamps while retaining every conditional mean and marginal variance. It reuses identical requests. The joint method receives the stipulated dependence, so this measures the effect of supplying and retaining that information.

For prediction Q = pq. For diagnosis add a child C with P(C=1 | B=1) = 1 and P(C=1 | B=0) = ½, observe C=1 and ask for B. The fixed-law target is 2pq/(1+pq). Analytic predictive moments and independent adaptive integration of the diagnostic ratio supply the references. The positively correlated law is an equal mixture of identical and independent draws. For the negative case q = 1−p. Both coupled cases use the same overlapping training IDs. Their opposite effects show why stamps alone cannot determine a correction.

| Design | Predictive mean | Predictive variance | SOLBP diagnostic mean bias | Joint diagnostic mean bias | Joint diagnostic variance bias |
|---|---:|---:|---:|---:|---:|
| Independent | .250000 | .048611 | +.044934 | +.000020 | −.000139 |
| Shared | .333333 | .088889 | −.029204 | +.000262 | −.000954 |
| Correlation +0.5 | .291667 | .070486 | +.007865 | +.000141 | −.000537 |
| Correlation −1 | .166667 | .005556 | +.121636 | +.000424 | −.001525 |

Bias here means estimate minus reference on each fixed problem. Joint prediction matched both moments to 10⁻¹². SOLBP gave the same predictive mean .25 and variance .041667 across all four designs. The diagnostic ratio is nonpolynomial. Three-point quadrature underestimated its variance in all four cases. These are constructed examples, with no population-level accuracy claim.

The independent [XOR control](SOBP.md#running-solbp) uses no tied parameter across rows. Conditioning both branches on the same binary state during elimination recovered the exact zero probability and zero parameter variance. SOLBP returned 0.5 with zero variance. That correction comes from keeping the common state through elimination, separate from integrating parameter uncertainty.

## Unnormalized potentials and hard constraints

For a finite factor graph, specify a joint law over nonnegative finite tables
φₐ(xₐ, θ) on fixed variable domains. Reuse the same draw θ wherever a parameter
occurs. A potential entry alone gives no Beta distribution. One option is to
model log ratios to a positive reference entry on each factor's support.
Keep structural zeros in a fixed constraint mask. If a draw can remove other
assignments from the support, include that randomness in the joint law.

For each draw form W(x) = ∏ₐ φₐ(xₐ, θ). Sum W over all assignments to obtain Z,
over assignments satisfying the evidence to obtain Zₑ, and over assignments
satisfying both the evidence and the query event to obtain T. Reject a draw
with Z = 0 because it defines no probability distribution. Otherwise the
evidence likelihood is Zₑ/Z and the conditional query probability is Q = T/Zₑ
when Zₑ is positive.

* **Fixed law** uses the supplied weights for the moments of Q. A positive-weight
  draw with Zₑ = 0 leaves those moments undefined.
* **Updated law** weights each draw by its original weight times Zₑ/Z, then
  normalizes across draws. Zero-likelihood draws drop out. If none remain,
  the evidence is impossible.

Multiplying any whole factor by a positive draw-specific constant cancels in
both ratios. Weighting by raw Zₑ or averaging raw tables before normalization
can make the answer depend on that arbitrary constant.

### Finite controls

Take equally likely unary tables (1, 3) and (3, 1) on X, require X = Y, and
use the table ((3, 1), (1, 3)) on (Y, Z). Observe Z = 1 and query X = 1.
The two partition functions are both 16. Evidence masses are 10 and 6,
giving conditional probabilities 0.9 and 0.5. The fixed mean and variance
are 0.70 and 0.04. Updating the weights to 10/16 and 6/16 gives 0.75 and
0.0375. Multiplying the first unary table by 100 preserved all four moments
in the [enumerator](../tests/evaluation/sobp/potentials.py) and PeTTa
[Infer.run](../src/scenarios.metta) in Posterior and Prior modes respectively.

Infer.run skips unsupported draws in both modes. Its Posterior comparison
therefore assumes positive evidence likelihood on every draw. The stricter
fixed-law reference rejects a mixture containing an unsupported draw.
[Tests](../tests/test_sobp_evidence.py) also cover negative entries, zero
partition functions, impossible evidence and a three-state equality cycle
where unary weights (2, 3, 5) imply probability 0.5 for state 2 throughout.

The reference uses rational masses and caps enumeration at 100,000 assignments
per draw. This investigation leaves Dep.run scoped to binary conditional
probability tables. A general solver would need to preserve both partition
functions across elimination and enforce the selected support policy.
