# When does second-order propagation help?

**Shared parameters changed the answer.** On 90 independent cases Jeffreys BP
already recovered the target mean within numerical tolerance. SOBP also
recovered the exact variance. On 90 tied cases the independent projection
missed 0.01024 probability on average. Binding the parameter once in Joint
removed this error. The largest change was 0.04167.

## Simulated parameter calibration

![Errors, speed, interval coverage and width by binding](simulation.png)

Each method answered the same 180 questions. Lower is better for both errors
and both predictive losses. Coverage is the fraction of simulated latent
probabilities inside nominal 95% intervals. Dashes denote unavailable outputs.

| Method | Mean MAE | Variance MAE | Coverage | Width | Brier | Log loss | Median ms | Peak MiB¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Plugin BP | .03813 | — | — | — | .13361 | .88690 | .588 | 34.34 |
| Jeffreys BP | .00512 | — | — | — | .13138 | .40830 | .598 | 34.28 |
| Delta | .00512 | .00310 | 86.1% | .282 | .13138 | .40830 | .357 | 34.32 |
| SOBP | .00512 | .00266 | 87.8% | .293 | .13138 | .40830 | .249 | 34.32 |
| SOLBP | .00512 | .00310 | 86.1% | .282 | .13138 | .40830 | 3.340 | 34.24 |
| Joint | < 10⁻¹⁵ | < 10⁻¹⁵ | 92.2% | .345 | .13022 | .40419 | 1.239 | 34.28 |

¹ Median of six fresh process peaks per method including runtime and warm-up.
Small RSS differences are within the scale of host variation. Each block
ran one balanced warm-up followed by 30 timed queries. PeTTa timing includes
STV compilation where used. Host setup, Python input construction and scoring
are excluded. All 540 iterative calls converged, all 540 direct calls succeeded,
and no scored pair was dropped. These two-node trees favor direct methods.
See the [separate loopy controls](../SOBP.md#solbp-development-results) and
[grid scaling results](../DEPENDENCE.md) before extrapolating to larger graphs.

### Why the scores differ

The [protocol](PLAN.md) reuses the simulated observations from the
[trial manifest](../uncertainty-trials.jsonl). For each model, A succeeds
with probability p. B succeeds with probability q given A and 0.02 otherwise.
A separate seeded draw supplies the fallback outcome. For tied trials both
batches update one Jeffreys prior. Independent projections receive two copies
of its marginal. The SOBP and SOLBP projections use anonymous rows because
overlapping evidence is outside their contract. Joint reuses the parameter
ID and both evidence stamps. These controls assume the binding is known.

The [rational reference](../../tests/evaluation/sobp/calibration.py) expands
the first two moments of Q = 0.02(1−p)+pq using Beta moments through degree
four. Replacing the two occurrences of a shared p by independent copies loses
Var(p) in the mean. On independent rows, first-order propagation drops the
product of the two parameter variances. SOBP retained that term. The same
logit interval approximation is used for all four moment estimators. Even
exact moments yielded only 166/180 coverage. On tied trials Joint widened
the average interval from .227 for SOBP to .330 and covered 84/90 versus
76/90. Coverage alone cannot establish interval quality.

Brier and log loss use one simulated future binary observation per case.
Both depend only on the reported mean. Joint's modest predictive gain came
from improved tied means at identical coverage. Scalar Jeffreys BP suffices
for independent mean-only predictions, especially when a scalar graph is
already available. SOBP was faster here. For a general uncertain potential
graph the binary CPT assumptions need separate justification.

[Raw runs](raw.json) include the six warm-ups per method, iteration counts
and process peaks. [Paired scores](paired.csv) retain the case IDs, latent
targets and labels. [Summaries](summary.csv) separate both binding designs.

## ConceptNet sense ranking

![Matched answer counts on twelve sources](ranking.png)

The [paired challenge](ranking.csv) has one intended target, one reachable
competing sense and one unreachable negative per source. Unknown candidates
are excluded. We reproduced the archived Jeffreys scores within 10⁻⁸ on the
same retrieved links. The second score subtracts one sample standard deviation
from each BP mean. It uses 32 separate BP solves on link probabilities drawn
independently from the STV-implied Jeffreys laws, with a fixed certain source.
All targets from a source share the same draws. This is a sensitivity analysis
on the original factors. The STVs lack observed trial counts, so the penalty
has no established calibration. These graphs can have multiple factors per
child, outside the binary CPT solvers' contract.

| Score | Answered | Precision | Recall | MRR | Accuracy |
|---|---:|---:|---:|---:|---:|
| Mean | 24/36 | .500 | 1 | .854 | .500 |
| Mean − SD | 24/36 | .500 | 1 | .833 | .500 |
| Mean | 12/36 | .708 | .708 | .708 | .708 |
| Mean − SD | 12/36 | .667 | .667 | .667 | .667 |

All retrieved candidates cleared 0.5. Retaining only the highest score per
source increased precision by answering fewer queries. At equal coverage,
the penalty never improved precision. MRR averages reciprocal ranks with
zero for an omitted positive. Ties at eight decimals receive uniform expected
credit. Five mean ties make individual rank changes particularly sensitive
to finite sampling. None of the twelve exploratory groups was used to tune
the penalty.

On this same cap-128 challenge the [archived comparison](../../conceptnet-review/headline.csv)
reported precision .500 for vanilla PLN, PeTTaChainer (Roman) and Plugin BP,
with MRR .708, .750 and .750 respectively. These are original unfiltered
summary scores. The archive lacks per-candidate Roman results for the new
one-answer policy. No native proof confidence was substituted for a parameter
variance. [Original conditions and attribution](../../CONCEPTNET_CONTROLS.md)
include the pinned PLN-RAG export derived from ConceptNet.

### Independent graded judgments

As an exploratory follow-up outside the frozen challenge, we checked the
[HyperLex noun judgments](https://aclanthology.org/J17-4004/) from the
[authors' dataset](https://github.com/cambridgeltl/hyperlex). We hid every
direct noun pair alongside the usual IsA holdouts before retrieving up to
128 links per source. Exact token matching and two-hop retrieval reached
only 221 of 2,163 pairs (10.2%, 217 distinct sources). On these pairs
[Spearman correlation](hyperlex.csv) with human grades rose from .039 to
.132 under the same penalty. Both associations are weak and conditional
on retrieval. Graded judgments measure a different task from binary sense
selection. Neither result supports a general accuracy claim. [Raw scores
and draws](ranking.json) identify external examples by one-based data row,
excluding the header. No model fitting used the human grades.

## Reproduction

The recorded run used the vendored default PeTTa, SWI-Prolog 9.2.9 on
macOS and the existing Python 3.11 scientific environment. Collection uses
macOS or GNU time with peak RSS access. Run from the repository root.
The optional dataset downloads can be skipped for simulation and plotting.
The ConceptNet reader checks the pinned digest. The HyperLex reader requires
SHA-256 27ef061e2f711d8e8a53b9fe204eaf06c596ef53d95bbed81ae52c6eebe5713b
for the authors' ZIP. Keep the two input files together.

```sh
python3.11 -m venv .venv/import-check
PY=.venv/import-check/bin/python
"$PY" -m pip install -r benchmarks/requirements-uncertainty.txt matplotlib==3.11.2
python3 -B run.py calibration
"$PY" -B run.py calibration-scores

mkdir -p .datasets
RAG=https://raw.githubusercontent.com/singnet/PLN-RAG/ea3eb5e4036fdd2d99381fc5e40624314923d3f9
curl -fL "$RAG/data/conceptnet/conceptnet_background.metta" -o .datasets/conceptnet_background.metta
curl -fL https://raw.githubusercontent.com/cambridgeltl/hyperlex/HEAD/hyperlex-data.zip -o .datasets/hyperlex-data.zip
"$PY" -B run.py calibration-rank --dataset .datasets/conceptnet_background.metta
"$PY" -B tests/evaluation/sobp/figures.py
python3 run.py check
```

The [frozen settings](plan.json) specify sweep limits, tolerances and seeds.
The scoring module loads only for evaluation. Native STVs, stamps and
production solvers are unchanged. Expect host timing and memory to vary.
