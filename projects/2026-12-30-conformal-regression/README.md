# Conformal Regression Under Distribution Shift

**Daily experiment: 2026-12-30 | Applied ML / uncertainty quantification**

When a regression model claims 90% uncertainty coverage, does that hold in noisy regions, and after the data distribution changes? This controlled simulation compares fixed-width split conformal prediction, uncalibrated quantile regression, and conformalized quantile regression (CQR).

## Run

Python 3.12; CPU only, no downloads or API credentials. From this folder:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest -v
python benchmark.py --output results.json
```

Eight tests passed in the recorded run. Re-running regenerates the complete per-seed metrics. Exact dependency/Python versions for the recorded execution are in `results.json`.

## Data and design

All observations are newly generated synthetic data. With x uniform on [0,1], z uniform on [-1,1], and independent standard normal noise e, the outcome is

```
y = 2 sin(2πx) + 0.8z + (0.15 + 1.6x²)e
```

Three held-out test distributions: IID; covariate shift (x ~ Beta(3,1), unchanged conditional response); and noise shift (same covariates, conditional noise scale multiplied by 1.6). Group boundaries x < 0.5 and x ≥ 0.5 are fixed before evaluation. No proprietary or external data.

For each of five independent RNG seeds, 1,400 training samples fit three histogram gradient boosting regressors (point prediction and 5th/95th quantiles); 800 fresh calibration samples set order-statistic thresholds; 2,500 separate test samples per distribution evaluate all three methods on shared rows. No hyperparameter or threshold selection uses test labels. Interval crossings are sorted before calibration; signed CQR scores can shrink intervals, and empty intervals are counted as uncovered with width zero. The corrected calibration rank is ceil((n+1)(1-alpha)), with infinity if the rank exceeds the sample size.

Pipeline: synthetic observations → train models → independent calibration → frozen intervals → IID and shift tests → coverage, interval width and subgroup metrics.

## Observed results

Coverage is empirical fraction of outcomes inside the interval; width is in synthetic outcome units. Values are unweighted averages across five seeds; ± is sample standard deviation, not a confidence interval.

| Test distribution | Method | Coverage | Mean width | Low-noise coverage | High-noise coverage |
|---|---|---:|---:|---:|---:|
| iid | constant_split | 0.897 ± 0.007 | 2.893 | 0.998 | 0.794 |
| iid | raw_quantile | 0.812 ± 0.013 | 2.017 | 0.794 | 0.831 |
| iid | calibrated_quantile | 0.899 ± 0.009 | 2.322 | 0.921 | 0.876 |
| covariate | constant_split | 0.783 ± 0.013 | 2.893 | 0.996 | 0.752 |
| covariate | raw_quantile | 0.826 ± 0.012 | 3.240 | 0.802 | 0.830 |
| covariate | calibrated_quantile | 0.872 ± 0.010 | 3.544 | 0.899 | 0.867 |
| noise | constant_split | 0.797 ± 0.006 | 2.893 | 0.984 | 0.607 |
| noise | raw_quantile | 0.626 ± 0.015 | 2.014 | 0.626 | 0.626 |
| noise | calibrated_quantile | 0.724 ± 0.017 | 2.319 | 0.774 | 0.673 |

CQR produces narrower intervals than fixed-width split conformal on IID data while improving the high-noise subgroup coverage. Under changed noise, both conformal methods miss the target, as exchangeability no longer holds. Even under IID sampling, marginal coverage does not guarantee conditional coverage.

See [ARTICLE.md](ARTICLE.md) for interpretation and primary references, and [results.json](results.json) for all 45 evaluations. This is a didactic simulation, not a production result. AI-assisted implementation and writing; claims verified through execution, not represented as personally authored research or employer experience.
