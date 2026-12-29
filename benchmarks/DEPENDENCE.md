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
