# Delayed-label coverage audit

**Independent AI-assisted synthetic research, 2026-12-31.** A small, reproducible MLOps experiment on how late and selectively missing outcomes distort interval-coverage dashboards. It is an evaluation/monitoring experiment, not a trained conformal model, customer deployment, or proof of improvement in a real system.

## Run

Python 3.12.16 was used; no third-party packages, data downloads, paid APIs or credentials are required. From this folder:

```sh
python3 -m unittest -v
python3 audit.py
```

The latter rewrites `results.json` deterministically. Ten tests passed, including as-of leakage, freezing the target cohort, missing/duplicate timestamps, no labels, exact threshold equality, segment counts, oracle containment, fixed outcomes across delay regimes, and integration. Repeated execution produced byte-identical JSON.

## Protocol

- Seeded, invented interval-hit events, 100 seeds per scenario; 400 eligible (target age 14–30 days) plus 100 more recent (0–13 days), across two segments. One unique prediction ID per event.
- Nominal interval target 90%; predeclared illustrative review threshold 85%. Segment hit probabilities remain 95% and 75%. The "stable" workload has expected 20% B, "degraded" has 50% B. These are probabilities, not exact realized rates.
- Random label lag: uniform integer 0–28 days. Selective lag: misses 20–42 days, hits 0–12 days in A or 0–26 days in B. Separate random streams keep targets and outcomes identical across lag regimes for a given seed/mix.
- Snapshot on day 0, frozen cohort target day ≤ −14. A label is usable only when published by day 0. Day 60 yields the same cohort's fully observed oracle; future outcomes are used only for evaluation, not live decisions.
- Compare mature-cohort complete-case coverage, all-due complete-case diagnostics (different cohort; not a fair head-to-head), and interval bounds with explicit pending decisions. See `ARTICLE.md` for formulas and limitations.

## Observed results

All values below are means across 100 cohorts per condition; counts use the same fixed eligible cohorts.

| Mix / lag | Oracle coverage | Complete-case | Label completeness | Unsafe "at/above" calls | Bound pending |
|---|---:|---:|---:|---:|---:|
| Stable / random | 90.99% | 90.98% | 78.67% | 0 | 100 |
| Stable / selective | 90.99% | 98.31% | 89.98% | 0 | 2 |
| Degraded / random | 85.01% | 85.10% | 78.67% | 3 | 99 |
| Degraded / selective | 85.01% | 96.88% | 81.22% | 43 | 99 |

The bound-based decision had zero erroneous definitive threshold classifications across all 400 scenario/cohort combinations, but often abstained: 300 of 400 were pending (100 + 2 + 99 + 99). This follows from the finite-cohort construction, not a fitted estimator's empirical guarantee. All 400 retrospective oracle values fell inside their corresponding bounds.

## Files and provenance

- `audit.py`: pure Python generator, as-of audit, experiment, exact JSON output.
- `test_audit.py`: ten unit/integration tests.
- `results.json`: measured output, full seed list and counts.
- `ARTICLE.md`: technical explanation and primary sources.

All data are generated anew by the program, no dataset/license download needed. No employer or client data/code. AI-assisted material curated for an independent portfolio; no claim that the portfolio owner manually ran these experiments. No third-party code copied.
