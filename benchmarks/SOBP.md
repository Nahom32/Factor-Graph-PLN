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
