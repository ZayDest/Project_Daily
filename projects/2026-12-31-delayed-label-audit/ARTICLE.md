# The dashboard says 96.88% coverage. The full cohort says 85.01%.

## Why delayed ground truth matters

A prediction interval can be evaluated only after its outcome is known. When difficult cases take longer to resolve, reporting coverage over the labels that happened to arrive can hide serious reliability problems. Even after imposing a reasonable maturity lag, late labels can remain selectively absent. A fixed early warning threshold is useful, but the count behind the metric matters at least as much as the displayed percentage.

Maha Moussa's [December 2026 paper on conformal auditing under distribution shift](https://doi.org/10.1007/s41060-026-01363-8) distinguishes observable input overlap from target performance and discusses target-label sampling and nonresponse. The preprint [Adaptive Conformal Inference Under Delayed Feedback](https://arxiv.org/abs/2609.07251) examines how delays interact with online conformal adaptation and temporal dependence. The experiment here is deliberately narrower: an original finite-cohort audit, not an implementation or validation of either paper's algorithms or statistical guarantees.

## An honest as-of denominator

Freeze the eligible set by target date before looking at labels. Let N be the number of eligible forecasts, M the number with observed outcomes as of the audit cutoff, and K the number of observed outcomes inside their interval.

- Complete-case estimate: K/M (undefined if M = 0).
- Label completeness: M/N.
- Worst-case full-cohort coverage: K/N.
- Best-case full-cohort coverage: (K + N − M)/N.

Without an assumption about the missing outcomes, every pending hit can be zero or one. These bounds are sharp for those binary outcomes given the counts; they are **not confidence intervals**, population coverage guarantees, or a method to improve a forecasting model. If N is zero, report no data. Given illustrative review threshold T = 0.85, classify the finite cohort as below only if the upper bound is strictly below T, at/above if the lower bound is at least T, or pending otherwise. This trades false certainty for sometimes lengthy abstention. A "pending" state should trigger investigation or label collection, not automatically trigger recalibration.

A toy fixture makes this tangible. Of four mature predictions, three have labels and two are hits. The dashboard reads 66.7% with 75% label completeness, while full coverage is somewhere between 50% and 75%. Even if the fourth outcome arrives late and is a hit, no time-zero count changes.

## Reproducible simulation

Generate synthetic events for segments A and B whose true hit probabilities are 95% and 75%. Shift B's share from 20% to 50%, without changing either segment's hit probability. For each of 100 preselected seeds per condition, generate 400 mature targets and 100 younger targets. Delay publication at random or make misses arrive disproportionately late; separate random streams ensure the same events are compared between delay regimes. At day zero, hold the 14-day mature cohort fixed and compute metrics with only cutoff-available labels. At day 60, reveal all labels on that same fixed cohort for the oracle.

The nominal target is 90%; the separate 85% illustrative finite-cohort threshold is not a hypothesis test. See the README and code for exact lag distributions and evaluation.

| Condition | Full cohort | Observed mature | Observed all due | Mean bound | Below-threshold oracle cohorts | False-safe complete-case |
|---|---:|---:|---:|---:|---:|---:|
| Stable, random | 90.99% | 90.98% | 91.00% | 71.58–92.91% | 0 | 0 |
| Stable, selective | 90.99% | 98.31% | 98.51% | 88.45–98.48% | 0 | 0 |
| Degraded, random | 85.01% | 85.10% | 85.13% | 66.96–88.28% | 43 | 3 |
| Degraded, selective | 85.01% | 96.88% | 97.20% | 78.68–97.46% | 43 | 43 |

These are averages of cohort-level ratios, not pooled bounds. The all-due column contains younger targets and is included only as a separate naive dashboard diagnostic; oracle comparisons use identical mature cohorts. Selective labels hide every one of 43 true below-threshold cohorts in the degraded mixture, despite the mature subset's 81.22% average label completeness. The complete-case threshold also issues 11 false alarms in the degraded/random case. The bound rule makes no wrong definitive decisions, but classifies 99 out of 100 degraded/selective cohorts as pending (one genuinely at/above threshold). In degraded/random, one is definitively below and 99 pending. In stable/random, all 100 are pending; in stable/selective, 98 at/above and two pending. This is a visible cost, not an unconditional win.

## Deployment lessons

1. Freeze metric cohorts by target date and horizon, then enforce the label publication cutoff. Retain prediction IDs, versions and timestamps so a rerun cannot silently read later data.
2. Report eligible, labeled, interval-hit and pending counts by meaningful segment; compare both current and fixed workload mixes once appropriate labels mature.
3. Surface explicit incomplete-evidence states. Ask why labels are late, investigate selective missingness and plan targeted representative audits; monitor interval width and abstention separately.
4. Do not use unlabeled input drift as proof of failed or valid coverage. Evaluate any recalibration on a later independent labeled cohort under a considered dependence/sampling design.

## Limitations

The simulator generates independent binary hit events, not series residuals or fitted prediction intervals. Delay patterns are deliberately illustrative, not measured; the workload mix shift is not a change in conditional hit probabilities. Seeds and regimes are not independent draws across the entire table because paired outcomes are held fixed. Real labels may be revised, permanently absent, correlated or partially observable. The audit assumes an enumerable fixed set of eligible predictions, a single reliable final hit/miss outcome per prediction, and correct as-of timestamps. It has no online learning, population confidence intervals, interval-width modeling or causal interpretation. Under weak information, the mathematically valid answer may remain pending for a long time.

**AI-assisted synthetic research; no real-world performance claim.** Exact measurements and executable tests are included in this project.
