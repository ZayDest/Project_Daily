# QML Bench — Independent Quantum Kernel Benchmark

**Version 0.1.0 | CPU simulation | reproducible research**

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

## Protocol

- Four reproducible 2D synthetic classification tasks: linear, XOR, radial and shuffled-label control; 10% label noise.
- 240 observations per task and seed, stratified 75% train / 25% holdout; seeds 11, 29 and 53.
- Standardization is learned inside training CV folds; 3-fold stratified inner CV chooses hyperparameters using balanced accuracy.
- SVC regularization C in {0.1, 1, 10}; RBF gamma in {0.1, 1, 10}; phase scale in {0.25, 0.5, 1.0}. Linear has 3 candidates and nonlinear methods 9 each.
- Report test accuracy, balanced accuracy and F1; holdout scores never select hyperparameters.
- Exact CPU state-vector representation: 2^d amplitudes and dense kernel computation, with a 10-feature guard. This is not an efficient quantum simulation for large dimensions.

## Observed results

Mean holdout balanced accuracy ± sample standard deviation across 3 independent seeds. Full per-seed metrics, parameters, timings and environment are saved in [results.json](results.json).

| Task | Linear | RBF | Product phase | Pairwise phase |
|---|---:|---:|---:|---:|
| Linear | 0.873 ± 0.068 | 0.850 ± 0.077 | 0.862 ± 0.068 | 0.873 ± 0.059 |
| Radial | 0.505 ± 0.013 | 0.839 ± 0.009 | 0.851 ± 0.026 | 0.833 ± 0.048 |
| Shuffled | 0.455 ± 0.077 | 0.477 ± 0.052 | 0.437 ± 0.069 | 0.535 ± 0.037 |
| XOR | 0.599 ± 0.086 | 0.821 ± 0.042 | 0.861 ± 0.060 | 0.867 ± 0.001 |

**Interpretation:** nonlinear models help on designed nonlinear tasks. Pairwise phase outscored the particular tuned RBF baseline on XOR, but not on radial, and the product map performed similarly. Three seeds and tiny synthetic data are not enough to establish a statistically reliable superiority or practical quantum advantage. The shuffled control is approximately chance-level across runs.

## Files

- `benchmark.py` — data synthesis, exact phase-state kernels, inner-CV benchmark and JSON reporting
- `test_benchmark.py` — 9 tests including kernel PSD, analytic product overlap, normalization, negative control and end-to-end evaluations
- `requirements.txt` — pinned directly used dependencies
- `results.json` — 48 actual evaluated model runs
- [Technical article](ARTICLE.md) — why honest baseline comparisons matter

## Roadmap

1. Add uncertainty estimates and more seeds with explicit test-set isolation.
2. Compare with polynomial kernels and tuned classical random features.
3. Add independent scientific datasets with verified public licenses; document preprocessing parity.
4. Simulate finite-shot estimates and noise, including kernel PSD diagnostics.
5. Add experiment configuration files and continuous validation.

## References

- Havlíček et al. (2019), [Supervised learning with quantum-enhanced feature spaces](https://doi.org/10.1038/s41586-019-0980-2).
- Bowles, Ahmed and Schuld (2024), [Better than classical? The subtle art of benchmarking quantum machine learning models](https://arxiv.org/abs/2403.07059).
- Schuld and Killoran (2022), [Is quantum advantage the right goal for quantum machine learning?](https://arxiv.org/abs/2203.01340).

Original, AI-assisted implementation and analysis for independent noncommercial scientific learning. All data is synthetic. No client, employer, production or third-party proprietary code or data is represented. Code is available under the [MIT License](LICENSE).
