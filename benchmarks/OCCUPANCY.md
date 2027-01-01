# Occupancy forecast development pilot

The pilot uses [Luis Candanedo’s UCI Occupancy Detection dataset](https://doi.org/10.24432/C5X01N), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The transformations below apply to the pinned archive in [sources.json](sources.json). All reported scores come from development or validation blocks. No official test score or final chronological score was computed.

## Timestamp audit

The raw data alternate between 59-, 60- and 61-second steps within files. Under the [protocol](../docs/EXPERIMENTAL_SETUP.md), any step over one minute resets the filter. Requiring an exact target timestamp without crossing a break leaves **zero eligible 5- and 15-minute forecasts** on the raw clock. No later-horizon scores are available under this rule.

We retained the raw analysis and added a separate sensitivity analysis. The aligned clock advances timestamps ending in :59 by one second. All other timestamps remain unchanged. The reader rejects collisions. No readings or labels were interpolated. The two remaining gaps run from February 4 at 10:43 to 17:51 and February 10 at 09:33 to February 11 at 14:48. Neither alignment nor forecasting crosses a split. Freeze the clock convention before final scoring.

- **Official.** Keep 8,143 training rows and the two test files of 2,665 and 9,752 rows separate. This is contemporaneous classification. Select regularization on February 9–10 within the training file, then refit on that entire file. The test files stay outside fitting and selection.
- **Chronological.** Pool by timestamp, collapse exact duplicates and quarantine conflicting readings. The pinned data have neither duplicates nor conflicting timestamps. Split 17 calendar days into February 2–11 for training (11,360 rows), February 12–14 for validation (4,320), and February 15–18 for final evaluation (4,880). Each protocol fits its own models. The official file designations do not define the chronological partitions.

See [timestamps, gaps and class counts](occupancy-splits.json) and [eligible origin counts and seeds](occupancy-origins.json).

## Clean validation results

**Logistic regression had lower Brier loss than [native PLN](#native-pln) in all 15 pilot conditions.** At five minutes with clean sensors, the losses were .0152 and .1351. The gap was smaller on the official training subset. Every method covered every eligible origin. Lower Brier loss means better probability forecasts.

| Clock and validation block | Minutes | Origins | Native PLN | Logistic | Independent frame | HMM filter | Prevalence |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw official training subset | 0 | 2,014 | .0241 | .0231 | .0269 | **.0228** | .2179 |
| Aligned official training subset | 0 | 2,014 | .0241 | .0231 | .0269 | **.0219** | .2179 |
| Raw chronological | 0 | 4,320 | .1277 | **.0100** | .0444 | .0724 | .1490 |
| Aligned chronological | 0 | 4,320 | .1277 | **.0100** | .0444 | .0986 | .1490 |
| Aligned chronological | 5 | 4,315 | .1351 | **.0152** | .0459 | .0918 | .1491 |
| Aligned chronological | 15 | 4,305 | .1572 | **.0372** | .0561 | .0867 | .1493 |

The 15 conditions reuse minutes from one site. Validation labels selected logistic regularization. The PLN model uses a fixed rule selection policy and quartile bins, while logistic regression uses continuous sensors. The comparison measures these specific models on development data.

### Native PLN

The [adapter](../tests/evaluation/occupancy_pln.py) runs the pinned vanilla PLN library on PeTTa with extensions disabled. Each horizon predicts directly from the available frame. The HMM is the only model here that carries a filtered state across frames.

1. Use the training quartiles from the histogram model. For each eligible training pair, count the target label under every subset of observed sensor bins at the origin. Train the delayed model on delayed frames. Use clean training for the noise and missingness experiments.
2. Choose the most specific observed combination with training support. Break ties by the largest sample count, then sensor order. With no matching sensor, use all eligible training pairs. Only one rule enters the proof because subsets share observations. At five minutes, 1,961 of 4,315 clean origins needed a smaller subset.
3. For a context with **h** occupied targets in **n** pairs, supply the implication to occupancy at that horizon with strength h/n and confidence n/(n+1). A first `PLN.Query` revises it with a separate uniform prior of strength ½ and confidence ⅔, equivalent to one hit and one miss. This keeps a zero-hit rule from leading to zero-confidence abstention.
4. A second `PLN.Query` applies modus ponens to the revised implication and an observed context with `(stv 1 1)`. Both calls use 12 steps, a task queue of 10 and a belief buffer of 100. Score the returned strength and retain the native confidence separately. The independent arithmetic check expects strength (h+1)/(n+2) and confidence (h+1)/(n+3). This rule encoding therefore makes the same probability predictions as a Laplace-smoothed frequency table.

**Where the five-minute error came from.** On February 14 the room was empty all day. Two rules with 58/58 and 26/26 positive training targets predicted 98.3% and 96.4% occupancy at 293 and 181 origins respectively. The day accounted for 82.5% of PLN's total squared error. Logistic regression also beat PLN on each of the other two days.

| Clean five-minute forecast | Origins | Occupied targets | Native PLN Brier | Logistic Brier |
|---|---:|---:|---:|---:|
| February 12 | 1,440 | 244 | .0341 | .0257 |
| February 13 | 1,440 | 494 | .0369 | .0185 |
| February 14 | 1,435 | 0 | .3352 | .0014 |

The [paired scores](occupancy-pln.csv) cover all five methods by condition and day. The [compressed JSON](occupancy-pln.json.gz) includes reliability bins and 1,554 proofs serving 60,108 forecasts. Each case maps zero-based validation origin and target indices to a proof index. Identical contexts reuse a proof within that case. In each proof, stamp 1 identifies the prior, 2 the observation and j+3 the training target at zero-based row j in that split. Context pairs are zero-based sensor and bin indices in the [reader's order](../tests/evaluation/occupancy.py). An empty answer counts as missing and excludes the origin from every method's paired score.

### Filter calibration

The HMM was overconfident on the aligned validation days. At horizon zero, the 1,131 forecasts in its highest bin averaged 99.69% while occupancy occurred 63.93% of the time. February 12 contributed the largest daily HMM Brier loss (.2149). February 14 had no occupied minutes. Only three validation days are available, so these results cannot establish a general ranking.

![Reliability by forecast horizon](occupancy-reliability.png)

Points show mean forecast and observed frequency in each nonempty bin. Larger markers indicate more observations. The diagonal represents perfect reliability. [Per-day and overall scores](occupancy-scores.json) include exact bin counts, class counts on common origins, Brier loss, log loss, expected calibration error and predictive variance. Days are grouped by forecast origin. Only the logarithm clips forecasts to [10⁻¹², 1−10⁻¹²]. Calibration error weights absolute gaps in ten equal-width bins by count. Predictive variance averages p(1−p) for the binary outcome. The data do not reveal posterior parameter variance.

## Baselines and sensor controls

The [fitted parameters](occupancy-models.json) include training means and standard deviations, quartile boundaries, likelihoods, transitions, coefficients and validation losses. Logistic models use L2 regularization per horizon and choose C from 0.1, 1 and 10 by minimum validation Brier loss with ties favoring smaller C. All transformations are fit on training observations. Missing logistic features take their training means.

For each sensor, the histogram model uses empirical inverse-CDF quartiles, merges ties and removes an upper edge at the maximum. Each class gets one pseudocount per bin. The two-state transition counts receive one pseudocount per cell and exclude gaps. Filtering starts at training prevalence and resets at each sequence boundary. Independent frames restore that prior for every observation. Both multiply likelihoods for available sensors only and advance the same transition matrix to the target without future observations. Python computes the four baseline forecasts. Regression tests verify the filter against PeTTa on hand-calculated steps and a real validation prefix at all three horizons.

All methods see the same sensor matrix for a given condition. The aligned chronological pilot uses these developer-selected stress levels and replicate 0 of 30 seeded streams.

- **Delay.** Deliver all five sensors two minutes late. Do not carry a reading across a gap. Before delivery the filter advances prevalence without observations. After delivery it propagates for the delay plus the forecast horizon. Logistic training and tuning use the same delay.
- **Noise.** Add independent zero-mean Gaussian perturbations with standard deviation 10% of each training sensor standard deviation.
- **Missing.** Independently mask each reading with probability 20%. For this draw the independent-frame model had the lowest Brier loss at all horizons (.0607, .0614 and .0689). A single draw cannot characterize robustness.

Noise and missingness perturb validation inputs while retaining the clean fitted models. Future labels enter only training, validation selection and scoring. The final held-out runs and sensor ablations remain separate work.

| Aligned chronological Brier loss | PLN now | Logistic now | PLN at 5 min | Logistic at 5 min | PLN at 15 min | Logistic at 15 min |
|---|---:|---:|---:|---:|---:|---:|
| Delay | .1319 | .0104 | .1369 | .0192 | .1629 | .0404 |
| Noise | .3141 | .0116 | .3230 | .0170 | .3443 | .0387 |
| Missing | .1280 | .0924 | .1308 | .1079 | .1446 | .1212 |

The ranking depends on the metric. With missing readings at five minutes, PLN had lower log loss (.4700 versus .4955) despite higher Brier loss.

## Reproduction

After fetching the pinned archive, run the following commands from the repository root using the Python 3.11 benchmark environment.

```sh
.venv/import-check/bin/python -m pip install -r benchmarks/requirements-occupancy.txt
python3 datasets.py occupancy
.venv/import-check/bin/python datasets.py occupancy-pilot
```

Both dataset commands accept `--cache PATH` and `--output PATH`. The pilot rejects a held-out split request.

To rerun the five-method comparison, install the [PeTTa prerequisites](../README.md#run-locally) and run the following from the repository root. The command uses the same pilot splits, inputs and scorer. It writes separate CSV and compressed JSON files and leaves the original pilot artifacts intact.

```sh
.venv/import-check/bin/python run.py occupancy-pln
```

An optional positional argument sets the output directory. Use `--dataset PATH` to point at a cache directory other than `.datasets`. Two runs with the pinned environment and SWI-Prolog 9.2.9 produced byte-identical reports.
