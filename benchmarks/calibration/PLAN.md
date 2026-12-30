# Paired development protocol

Freeze [these settings](plan.json) before collection. All fixtures are previously
seen development data. No tuning or confirmatory claim. Reuse only inputs and
the 36-candidate native ranking summaries under the original cap-128 protocol.
Exclude previous timings and all product-only estimates.

* Use all 30 random replicates at each of 2, 10 and 100 observations per batch
  for independent and tied parameters. Six balanced controls warm up the hosts
  and stay out of scores. A latent mixture requires extra model averaging
  outside these six methods and remains in the [separate study](../UNCERTAINTY.md).
* Forecast B with P(B|A)=q and P(B|¬A)=0.02. Use independent Jeffreys priors
  or one pooled prior. Compare with rational Beta moments of 0.02(1−p)+pq.
  For tied rows give the five independence baselines independent copies of
  the pooled marginal, preserving both trial IDs. Joint binds one parameter.
  Native proof engines have no comparable posterior moment contract here.
* Score absolute moment errors, inclusive logit-normal 95% interval coverage
  of latent probabilities and width where variance exists. Simulate the
  fallback outcome from a separate seeded stream when A fails. Score Brier
  and clipped natural log loss against the binary outcome separately.
  Report success counts, failed IDs, warm PeTTa query times and fresh host
  peak RSS per method and block. Rotate method order by block. Include
  compilation inside each query. Pair successes by ID. Flag joint moment
  discrepancies above tolerance.
* For ConceptNet retain original directed retrieval, line IDs and misses.
  Use BP at Jeffreys means and subtract one sample SD from independent
  Beta perturbations of the same links for the uncertainty score. Compare
  both scores at two and one returned candidates per source using uniform
  tie expectations. Exclude unknowns. Precision uses predicted positives,
  recall and MRR keep all judged positives, accuracy uses answered items.
  Use the fixed cutoff and no tuning on these twelve groups. Compare native
  engines only on matching published-in-repository summary fields.
