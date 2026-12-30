# Why 90% coverage is not enough: conformal prediction and distribution shift

*30 December 2026 | Daily AI & Data Science Lab | Independent synthetic experiment, AI-assisted.*

A prediction interval is useful only if its width reflects uncertainty. A model can be well calibrated on average yet fail on a meaningful subgroup. Another model can pass every offline coverage check and fail after the distribution changes. This experiment separates those problems rather than tracking one aggregate accuracy number.

## How the comparison works

The simulation uses a nonlinear mean response and a noise scale that increases with an observed feature. Three histogram gradient-boosting models train on the same 1,400 samples per seed; 800 independent examples calibrate the prediction intervals. All three approaches are evaluated on the same 2,500 test samples per scenario across five seeds.

1. **Constant-width split conformal:** fit a mean model and take the corrected 90th percentile of absolute held-out residuals. The model predicts a point plus or minus that threshold.
2. **Raw quantile regression:** predict the lower and upper 5% and 95% conditional quantiles independently; sort crossings. This gives input-dependent width but no conformal calibration guarantee.
3. **Conformalized quantile regression:** on a disjoint calibration split, score each sample by max(lower − actual, actual − upper). Use the order statistic at ceil((n + 1)(1 − alpha)) with alpha = 0.10. At inference expand each bound by the resulting signed threshold (negative means shrink). Conditional predicted bounds are sorted before computing scores.

Under exchangeable calibration and test examples, both conformal approaches provide marginal coverage of at least 1 − alpha over the random calibration/test draw. This is not a promise of 90% empirical coverage on every fixed test set, nor a guarantee of 90% coverage conditional on x.

## Findings

On IID data, standard split conformal reached **89.7% mean coverage**, but the low-noise subgroup reached 99.8% while the high-noise subgroup reached only 79.4%. Its constant interval width was 2.893.

Raw quantile regression was narrower (2.017), but covered only 81.2%. Calibration raised coverage to **89.9%** with a mean width of 2.322, approximately **19.8% narrower** than constant-width conformal. Low- and high-noise coverage moved to 92.1% and 87.6%, respectively. That is a better balance, not exact conditional validity.

Changing the covariate distribution to emphasize high-noise inputs reduced fixed-width coverage to 78.3%; CQR reached 87.2%, with a wider mean interval than the fixed-width baseline (3.544 vs 2.893). Multiplying the conditional noise standard deviation by 1.6 dropped CQR to 72.4%, fixed-width conformal to 79.7%, and raw quantiles to 62.6%. CQR remains useful but does not win on every metric or scenario: its narrower intervals under noise shift trade off coverage.

The [README](README.md) reports the complete comparison, including across-seed standard deviations, and [results.json](results.json) holds all 45 method-scenario-seed evaluations. Eight automated unit and integration tests passed.

## Practical implications

Treat uncertainty monitoring as a separate evaluation layer. Report coverage and interval width together, split coverage by predefined high-risk groups, and monitor performance on labeled recent data. Recalibration with representative target examples is a natural next experiment; this benchmark deliberately does not recalibrate on the test sets. A narrower interval is only useful if the actual miss rate is tolerable. Failures in noisy regions should not disappear in averages.

Research on robustness under changing distributions is active: a 2026 preprint on finite-sample optimal conformal prediction under known covariate-density ratios investigates weighted calibration alternatives. That is related work, not a method implemented here. Exact weighted guarantees require additional assumptions, and a change in the conditional noise law is not ordinary covariate shift.

## Limitations

The data and shifts are synthetic with known mechanisms; five seeds do not establish general superiority, and subgroup differences are descriptive rather than statistical significance tests. The model and fixed hyperparameters were chosen before the run; no comparison against oracle quantiles, density-ratio weighting, or online conformal updates is included. One conditional noise multiplier cannot represent arbitrary shifts.

## Primary research

- Romano, Patterson & Candès (2019), [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222), NeurIPS.
- Lei et al. (2018), [Distribution-Free Predictive Inference for Regression](https://arxiv.org/abs/1604.04173), JASA.
- Angelopoulos & Bates (2023), [A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification](https://arxiv.org/abs/2107.07511).
- Li (2026), [Finite-Sample Optimal Conformal Prediction Sets under Covariate Shift](https://arxiv.org/abs/2610.37866), preprint dated 27 October 2026.

AI assistance is disclosed; all measured outcomes come from the included runnable benchmark. No company, customer, proprietary material or paid API was used.
