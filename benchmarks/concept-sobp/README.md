# Second-order belief propagation on ConceptNet

**Tree SOBP recovered the reference mean and parameter variance on all 1,096 eligible holdouts.** Loopy SOLBP initially failed on every cyclic neighborhood. Supplying the known source as hard evidence restored all 104 answers without changing the probability model. At full coverage, the extra variance estimate made little difference to ranking against human judgments.

## Results on the 1,200 masked links

Each row reports successful queries only for timing and errors. MAE denotes mean absolute error against the [model references](#numerical-references). Vanilla PLN returns proofs, scalar BP returns probabilities, and the two second-order methods return probability means and parameter variances.

| Method | Trees answered | Loops answered | Median ms | P95 ms | Mean MAE | Variance MAE |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla PLN | 1,080 | 89 | 1.16 | 3.08 | — | — |
| Jeffreys BP | 1,096 | 104 | 5.13 | 29.38 | .0000607 | — |
| SOBP | 1,096 | 0 | 1.76 | 8.16 | <10⁻¹⁵ | <10⁻¹⁵ |
| SOLBP, fixed root | 1,096 | 0 | 36.82 | 223.08 | <10⁻⁹ | .0000123 |
| SOLBP, observed root | 1,096 | 104 | 58.38 | 447.03 | .0000607 | .0000186 |

On the same 1,096 trees, median query time was 1.76 ms for SOBP, 4.73 ms for scalar BP and 36.82 ms for fixed-root SOLBP. The single-pass SOBP solver retained the product of the two link variances. The first-order SOLBP approximation omitted it and underestimated variance on every tree. Its mean absolute variance error was about 0.20% of the average reference variance.

**Why the loop counts differ.** Tree SOBP correctly returned `Unsupported`. SOLBP returned `InvalidCovariance` on all 104 loops. A separate replay printed the first rejected message and reproduced each failure at its original sweep. The mean had reached 1 in floating-point arithmetic, so the Bernoulli variance bound was zero. Variances between 8.65 × 10⁻³⁶ and 5.46 × 10⁻³³ exceeded it. The [replay log](rejections.csv) also includes 6 sense candidates and 35 HyperLex pairs with the same failure.

The observed-root run, labeled `Clamped` in the data, was a follow-up prompted by those failures. It reran **every** neighborhood. The 104 loopy holdouts converged in 23–33 sweeps, with mean MAE .000700 and variance MAE .0000843. Across all 1,200 holdouts the largest difference from scalar BP's mean was below 10⁻⁹. Agreement between those two methods can still hide error. For *man → person*, both gave .99739 versus an integrated .99391. SOLBP estimated variance .000023 versus .000154.

## Human judgments

We used the [existing sense and HyperLex retrieval protocol](../calibration/README.md#independent-graded-judgments) with direct target links hidden. Only 221 of 2,163 HyperLex noun pairs had a retrieved path. The 12-source sense challenge had 24 reachable labeled candidates out of 36. An absent link did not become a negative example.

| Matched candidates | HyperLex pairs | Spearman ρ | Sources answered | Top-one MRR |
|---|---:|---:|---:|---:|
| Scalar BP, SOBP and fixed-root SOLBP means | 186 | .1227 | 9/12 | .4583 |
| SOBP or fixed-root SOLBP mean − SD | 186 | .1227 | 9/12 | .4583 |
| Scalar BP and observed-root SOLBP means | 221 | .0740 | 12/12 | .7083 |
| Observed-root SOLBP mean − SD | 221 | .0747 | 12/12 | .7083 |

Compare scores within a coverage group. Each group uses the intersection of answered candidates. Scores are rounded to eight decimals before ranking, including for Spearman ties. Top-one MRR gives expected reciprocal rank with one answer per source, uniform tie breaking and zero credit for a missed positive. Unlike the [earlier sampling experiment](../calibration/README.md#conceptnet-sense-ranking), these standard deviations come directly from PeTTa second-order messages. The small change in correlation offers little evidence that penalizing uncertainty improves semantic ranking.

## Cost by neighborhood size

The table groups holdouts by the number of retrieved links before adding equality constraints. Median times in milliseconds include only answered queries. SOBP timings cover the tree subset in each row.

| Links | Queries | Trees | SOBP ms | Scalar BP ms | Observed-root SOLBP ms |
|---|---:|---:|---:|---:|---:|
| 2–4 | 436 | 435 | .84 | 2.33 | 20.22 |
| 5–8 | 262 | 251 | 1.76 | 4.85 | 54.69 |
| 9–16 | 275 | 247 | 3.22 | 8.90 | 116.36 |
| 17–32 | 166 | 133 | 6.04 | 16.24 | 246.76 |
| 33–64 | 54 | 30 | 12.17 | 38.02 | 691.64 |
| 65–128 | 7 | 0 | — | 109.52 | 1,671.54 |

Times describe a single run on macOS with SWI-Prolog 9.2.9 and default PeTTa. The in-process clock excludes retrieval, Python preparation, startup, printing and reference calculations. It includes STV compilation for scalar BP. Only the second-order solvers receive the prebuilt CPT structure. Some timings overlapped verification jobs. These measurements carry no deadline cutoff or speed guarantee.

## What the benchmark measures

We used the [pinned PLN-RAG export and IsA split](../../CONCEPTNET_EVALUATION.md#holdout-and-retrieval). The index starts with 101,295 statements, including 78,263 IsA links. We hid 1,415 direct IsA links simultaneously. Of those, 1,200 still have two-hop support. We reproduced the exact retrieved link IDs for every query in the [cap-128 archive](../../results/budgets/128.json.gz).

Each solver sees the entire neighborhood retrieved from the source, including branches off the path to the target. The neighborhoods contain 2 to 95 links, with a median of 7. This measures local inference against a large index. All 1,200 targets are reachable positives, so recovery alone cannot establish semantic accuracy. All native answers, including their truth values and stamps, and all scalar probabilities matched the cap-128 archive.

## Encoding the same link evidence

Each IsA assertion becomes an implication with its original strength of 1, confidence c and input line ID. Its false-antecedent probability is .02. The true-antecedent parameter follows the [Jeffreys interpretation](../SOBP.md#input-laws) independently for each link. The export has no trial counts to validate that assumption.

The existing scalar BP benchmark multiplies one factor per link, including competing links into one child. The [second-order adapter](../../tests/evaluation/sobp/concept.py) gives the first link its own child table. Each extra incoming link predicts a fresh copy of the child, then a deterministic equality node requires that copy to agree with the child. Summing over the copy leaves exactly the original link factor, for every parameter draw. Negative line IDs identify these structural constraints. The solver retains each positive evidence ID once.

The original source is a certain root with stamp 0. The follow-up uses a fixed .5 prior and explicitly observes the source as true with stamp 0. Conditioning cancels that constant .5 in every normalized probability. This supplies the observation to the variable from the first sweep, whereas a root message reaches certainty through damped updates. Both use 150 sweeps at most, update rate .8, mean tolerance 10⁻⁹ and covariance tolerance 10⁻¹⁰. No solver code or native truth function changed.

## Numerical references

The [independent reference](../../tests/evaluation/sobp/concept_reference.py) works on the original factors. It fixes the source, sums out normalized off-path leaves and cancels disconnected components. Only the reference performs these reductions. For 1,135 holdouts a single path remains. With independent parameters p and q, the conditional probability is .02(1−p)+pq. Its first two moments follow from the first two moments of each Beta law.

For the other 65 holdouts we enumerate the remaining binary assignments at each of 16,384 parameter draws. We normalize within each draw and keep the original parameter weights. Eight independently scrambled Sobol sequences of 2,048 points use seeds 1977 through 1984. Across the 65 queries the largest estimated standard errors over scrambles were 2.33 × 10⁻⁵ for the mean and 1.42 × 10⁻⁵ for variance. These estimates describe numerical integration error. A reference variance measures uncertainty in the model probability and carries no native proof confidence.

## Reproduction

Follow the [input download instructions](../calibration/README.md#reproduction) for `conceptnet_background.metta` and `hyperlex-data.zip`. Put both in `.datasets/`. The runner checks their SHA-256 digests. With [PeTTa prerequisites](../../README.md#run-locally), run from the repository root.

```sh
python3.11 -m venv .venv/import-check
PY=.venv/import-check/bin/python
"$PY" -m pip install -r benchmarks/requirements-uncertainty.txt
"$PY" -B run.py concept-sobp --dataset .datasets/conceptnet_background.metta
python3 run.py check
```

Pass an output directory after `concept-sobp` to keep a separate run. The [raw records](raw.json.gz) retain retrieval misses, query IDs, input line IDs, fixed-law references, native proofs, timings and solver outcomes. HyperLex examples use one-based noun data rows excluding the header. The [summary](summary.csv) groups retrieved queries by dataset and topology. The [ranking results](ranking.csv) use intersections of answered candidates. The [diagnostic replay](rejections.csv) identifies records by zero-based position in the raw array.
