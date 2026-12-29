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
