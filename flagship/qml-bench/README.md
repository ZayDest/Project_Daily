# QML Bench — Independent Quantum Kernel Benchmark

**Version 0.2.0 | CPU simulation | reproducible research**

A small open-source benchmarking toolkit for testing whether quantum-style feature encodings bring useful inductive biases compared with classical machine learning. It intentionally makes no quantum advantage claim.

## Why this exists

Quantum ML results depend on the data, encoding, preprocessing and comparison baseline. QML Bench makes these experimental choices visible. The initial benchmark compares linear and RBF support vector classifiers with two exact fidelity kernels: a separable phase map and a nearest-neighbor pairwise-phase map.

## Run locally

Python 3.12 was used for the published measurements. No cloud API, GPU, quantum hardware, credentials or network access is required once dependencies are installed.

```sh
python -m venv .venv
# On macOS/Linux:
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest -v
python benchmark.py --output results.json
```

A quick smoke run:

```sh
python benchmark.py --samples 80 --seeds 11 --datasets xor --output smoke.json
```

## Version 0.1.0 protocol (preserved)

- Four reproducible 2D synthetic classification tasks: linear, XOR, radial and shuffled-label control; 10% label noise.
- 240 observations per task and seed, stratified 75% train / 25% holdout; seeds 11, 29 and 53.
- Standardization is learned inside training CV folds; 3-fold stratified inner CV chooses hyperparameters using balanced accuracy.
- SVC regularization C in {0.1, 1, 10}; RBF gamma in {0.1, 1, 10}; phase scale in {0.25, 0.5, 1.0}. Linear has 3 candidates and nonlinear methods 9 each.
- Report test accuracy, balanced accuracy and F1; holdout scores never select hyperparameters.
- Exact CPU state-vector representation: 2^d amplitudes and dense kernel computation, with a 10-feature guard. This is not an efficient quantum simulation for large dimensions.

## Version 0.1.0 observed results (preserved)

Mean holdout balanced accuracy ± sample standard deviation across 3 independent seeds. Full per-seed metrics, parameters, timings and environment are saved in [results.json](results.json).

| Task | Linear | RBF | Product phase | Pairwise phase |
|---|---:|---:|---:|---:|
| Linear | 0.873 ± 0.068 | 0.850 ± 0.077 | 0.862 ± 0.068 | 0.873 ± 0.059 |
| Radial | 0.505 ± 0.013 | 0.839 ± 0.009 | 0.851 ± 0.026 | 0.833 ± 0.048 |
| Shuffled | 0.455 ± 0.077 | 0.477 ± 0.052 | 0.437 ± 0.069 | 0.535 ± 0.037 |
| XOR | 0.599 ± 0.086 | 0.821 ± 0.042 | 0.861 ± 0.060 | 0.867 ± 0.001 |

**Interpretation:** nonlinear models help on designed nonlinear tasks. Pairwise phase outscored the particular tuned RBF baseline on XOR, but not on radial, and the product map performed similarly. Three seeds and tiny synthetic data are not enough to establish a statistically reliable superiority or practical quantum advantage. The shuffled control is approximately chance-level across runs.

## Version 0.2.0: stronger classical baseline and paired uncertainty

Release date: January 2, 2027. The original CLI, 0.1.0 results and article remain intact. Run the expanded benchmark separately:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python expanded_benchmark.py --output-dir .
```

30 fresh synthetic seeds (1000–1029), each with 240 observations per task, 75/25 stratified split and 3 inner stratified folds. Models share data splits and fold-local scaling; the new degree-2 polynomial SVC uses coef0=1, C and gamma in {0.1, 1, 10}. Nine candidates, like the other nonlinear methods. Five models × four tasks × 30 seeds = 600 held-out model scores (not 600 independent samples). The original seeds 11/29/53 were development evidence and are excluded.

Mean held-out balanced accuracy:

| Task | Linear | RBF | Quadratic | Product phase | Pairwise phase |
|---|---:|---:|---:|---:|---:|
| linear | 87.67% | 86.77% | 87.15% | 87.41% | 87.19% |
| xor | 52.90% | 84.90% | 82.16% | 83.97% | 85.01% |
| radial | 51.00% | 84.10% | 85.80% | 84.46% | 83.86% |
| shuffled | 51.93% | 50.65% | 49.81% | 51.04% | 49.94% |

The earlier three-seed XOR pairwise-phase advantage over RBF did not persist at the same size: in the fresh experiment it was +0.11 percentage points, with a paired 95% bootstrap interval from −1.08 to +1.26 points. Quadratic SVC performed best on radial among these models; pairwise phase outscored quadratic on XOR but was essentially tied with RBF in mean. The results are CPU-simulated, synthetic, and not a quantum advantage claim.

See [expanded research note](ARTICLE_v0.2.md), [all 600 scores](results_v0.2.csv) and [summary with paired intervals](summary_v0.2.json). 15 automated tests passed. Intervals resample seed-matched differences within each task and describe Monte Carlo uncertainty of this generator, not external replication or a multiplicity-adjusted hypothesis test. Do not pool tasks.

## Files

- `benchmark.py` — data synthesis, exact phase-state kernels, inner-CV benchmark and JSON reporting
- `test_benchmark.py` — 9 tests including kernel PSD, analytic product overlap, normalization, negative control and end-to-end evaluations
- `requirements.txt` — pinned directly used dependencies
- `results.json` — 48 actual evaluated model runs
- [Technical article](ARTICLE.md) — why honest baseline comparisons matter (0.1)
- `expanded_benchmark.py` — 0.2 runner, preserved default registry and new comparator
- `test_expanded_benchmark.py` — six additional tests
- `results_v0.2.csv`, `summary_v0.2.json` — separate fresh results and paired uncertainty
- [Version 0.2 research note](ARTICLE_v0.2.md)

## Roadmap

1. Completed in 0.2: additional prespecified seeds, paired uncertainty and a quadratic comparator.
2. Later: tuned classical random features; avoid reusing the 0.2 seeds to test post-hoc hypotheses.
3. Add independent scientific datasets with verified public licenses; document preprocessing parity.
4. Simulate finite-shot estimates and noise, including kernel PSD diagnostics.
5. Add experiment configuration files and continuous validation.

## References

- Havlíček et al. (2019), [Supervised learning with quantum-enhanced feature spaces](https://doi.org/10.1038/s41586-019-0980-2).
- Bowles, Ahmed and Schuld (2024), [Better than classical? The subtle art of benchmarking quantum machine learning models](https://arxiv.org/abs/2403.07059).
- Schuld and Killoran (2022), [Is quantum advantage the right goal for quantum machine learning?](https://arxiv.org/abs/2203.01340).

Original, AI-assisted implementation and analysis for independent noncommercial scientific learning. All data is synthetic. No client, employer, production or third-party proprietary code or data is represented. Code is available under the [MIT License](LICENSE).
