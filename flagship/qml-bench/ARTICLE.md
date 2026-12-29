# Quantum machine learning needs better benchmarks, not bigger claims

*QML Bench research note 01 — 29 December 2026. AI-assisted independent technical experiment.*

## The question

When we encode classical observations into a quantum state space, does the resulting similarity function actually help a classifier generalize better than well-tuned conventional methods?

The question matters because a model can appear impressive simply because a weak baseline, an easy task, or an unequal tuning budget makes the comparison favorable. Fidelity kernels are an established quantum ML idea (Havlíček et al., 2019), and recent systematic studies emphasize that choices around datasets, baselines and entanglement can have a large effect on results (Bowles, Ahmed and Schuld, 2024).

This experiment is deliberately modest: exact classical simulation of two data-dependent phase encodings, tested against ordinary SVCs. No quantum processor is used.

## The feature map

For a d-feature vector x, start from a uniform superposition across computational basis states. Use s_j = (-1)^b_j for the j-th bit of basis state b. Assign each state amplitude

    ψ_b(x) = exp(i α [Σ_j s_j x_j + Σ_j s_j s_(j+1) x_j x_(j+1)]) / sqrt(2^d)

The second sum is omitted for the product phase map. With this normalized state representation, fidelity defines a valid positive semidefinite kernel:

    K(x,z) = |⟨ψ(x)|ψ(z)⟩|²

The implementation computes the amplitudes exactly on a CPU. The product-only map also has a separable analytic form, the product of cosine-squared terms. A test checks that direct simulation and this formula agree; additional tests check normalization, symmetry, diagonal values and PSD.

## Experimental design

We generated four sets of synthetic two-dimensional observations: linear, XOR, radial and shuffled labels. A fixed 10% independent flip probability makes classification imperfect. The shuffled variant preserves the radial input and class counts but breaks input-label association. Three seeds, 240 observations per seed, and a stratified holdout provide 48 fitted model evaluations across the four model variants.

Standardization sits inside the cross-validation pipeline, not before the train/test split. The inner grid search uses balanced accuracy and 3 stratified folds. The held-out 25% is scored only after model selection. All nonlinear variants use 9 hyperparameter combinations, with 3 for the linear SVC.

## What the actual run showed

| Dataset | Linear | RBF | Product phase | Pairwise phase |
|---|---:|---:|---:|---:|
| Linear | .873 | .850 | .862 | .873 |
| Radial | .505 | .839 | .851 | .833 |
| Shuffled | .455 | .477 | .437 | .535 |
| XOR | .599 | .821 | .861 | .867 |

Values are mean test balanced accuracy; uncertainty across three seeds and all individual measurements are available in [results.json](results.json).

The phase maps captured the XOR boundary better than this particular RBF hyperparameter grid, but the simpler product map was nearly as effective as the pairwise map. On radial data, the product map actually had the highest mean of the four; the difference versus RBF was only about 1.2 percentage points. On shuffled labels, performance varied around chance. The takeaway is not that a quantum model wins: it is that the feature representation, baseline and experimental design matter.

## What this cannot establish

- No hardware experiment, finite-shot noise, or speedup measurement. State-vector simulation grows exponentially with feature count; the product map is even classically tractable in closed form.
- No external scientific or enterprise data, just tiny deliberately constructed examples.
- Three seeds give weak uncertainty estimates; these comparisons do not establish statistical significance.
- The limited hyperparameter grids do not exhaust classical methods, and observed test performance should not be repeatedly used to steer future comparisons.

A meaningful follow-up should predefine held-out seeds, add classical feature-map baselines, expand datasets, and test shot-noise sensitivity. The honest goal is to determine *when a representation is useful*, not to force the conclusion that quantum ML is better.

[Reproduce the experiment](README.md). The source is AI-assisted, independently generated and tested; no employer or client work is included.

### References
- Havlíček et al. (2019), [Supervised learning with quantum-enhanced feature spaces](https://doi.org/10.1038/s41586-019-0980-2).
- Bowles, Ahmed and Schuld (2024), [Better than classical? The subtle art of benchmarking quantum machine learning models](https://arxiv.org/abs/2403.07059).
- Schuld and Killoran (2022), [Is quantum advantage the right goal for quantum machine learning?](https://arxiv.org/abs/2203.01340).
