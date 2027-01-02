# The baseline matters more than the headline

*QML Bench v0.2.0 | January 2, 2027 | AI-assisted independent technical experiment*

The original QML Bench experiment looked encouraging for pairwise phase features on XOR over three seeds. But a quadratic boundary directly represents interactions like x₁ × x₂, and the original study did not include a polynomial kernel. With three seeds, variation is also substantial. The useful question is not whether quantum-inspired features can win a small benchmark, but whether the effect survives stronger comparison and fresh data.

[Bowles, Ahmed and Schuld (2024)](https://arxiv.org/abs/2403.07059) illustrate why small synthetic QML benchmarks need strong classical comparisons and ablations of the quantum structure. They found that ordinary classifiers can be competitive or superior across their tasks and that removing entanglement may preserve performance. Our follow-up is much smaller and is not a reproduction of their study.

## Frozen comparison

Before evaluating the new seed set, the protocol fixed seeds 1000–1029, four generators (linear, XOR, radial, shuffled), 240 observations each with 10% label-flip probability, a stratified 75/25 holdout and stratified three-fold inner CV. Standardization is fitted within the pipeline; outer test sets never tune models. Linear SVC uses three candidates. RBF, separable product phase, pairwise phase, and the new polynomial SVC each use nine candidates. The quadratic kernel is (γ xᵀz + 1)² with C and γ selected from {0.1, 1, 10}. It includes a coordinate interaction directly. The finite grid does not guarantee the best possible quadratic or classical model. See [scikit-learn 1.8 SVM documentation](https://scikit-learn.org/1.8/modules/svm.html).

The old 11/29/53 seeds are historical/development evidence only. All five models share the exact dataset and split for each task and seed. We recorded 600 model-task-seed scores and all selected hyperparameters, timing and held-out metrics. These are paired scores, not 600 independent observations. The shuffled control preserves radial features and class counts but permutes labels; it is not an independent external dataset.

## Measured outcomes

| Task | Linear | RBF | Quadratic | Product phase | Pairwise phase |
|---|---:|---:|---:|---:|---:|
| linear | 87.67% | 86.77% | 87.15% | 87.41% | 87.19% |
| xor | 52.90% | 84.90% | 82.16% | 83.97% | 85.01% |
| radial | 51.00% | 84.10% | 85.80% | 84.46% | 83.86% |
| shuffled | 51.93% | 50.65% | 49.81% | 51.04% | 49.94% |

Mean test balanced accuracy across 30 fresh seeds; the full per-seed scores and timings are in [results_v0.2.csv](results_v0.2.csv). The relative XOR mean advantage of pairwise phase over RBF was only 0.11 percentage points, compared with a descriptive 4.55 points in the historical three-seed experiment. Pairwise phase did outperform the tuned degree-2 SVC on this XOR generator by 2.85 points, but not RBF by a meaningful margin; on radial, quadratic SVC outscored pairwise phase by 1.94 points. All shuffled-label means were close to the expected 50% chance level.

## Paired uncertainty

| Task | Pairwise minus RBF (pp) | Pairwise minus quadratic (pp) | Pairwise minus product (pp) |
|---|---:|---:|---:|
| linear | 0.42 [-0.55, 1.46] | 0.04 [-0.97, 1.10] | -0.22 [-1.17, 0.82] |
| xor | 0.11 [-1.08, 1.26] | 2.85 [1.42, 4.36] | 1.04 [-0.14, 2.19] |
| radial | -0.24 [-1.50, 0.96] | -1.94 [-3.46, -0.57] | -0.60 [-1.84, 0.53] |
| shuffled | -0.72 [-3.12, 1.72] | 0.13 [-1.76, 2.01] | -1.10 [-2.97, 0.89] |

Each cell is the mean difference (percentage points) and marginal 95% percentile interval from 10,000 bootstrap resamples of the 30 paired seed differences **within each task**. This describes Monte Carlo variation for these generators, not generalization to real data or a family-wise corrected significance analysis. The full planned fourth comparison (quadratic minus RBF), and wins/ties/losses, are in [summary_v0.2.json](summary_v0.2.json). The estimates are not pooled across tasks or used to select a post hoc winner.

The XOR result is particularly informative: the pairwise map beat RBF in 15 seeds, tied in four, and lost in 11; the mean interval crosses zero. It outscored the product map in mean by approximately 1.04 points, but that paired interval also includes zero. Changes in the whole phase representation prevent assigning any difference specifically to entanglement. The product map is classically tractable analytically, and all fidelity values here were computed exactly on a classical CPU.

## What next?

A real-world dataset with documented provenance, a pre-specified classical comparison, new held-out seeds and controlled feature ordering would be a stronger next milestone. Finite-shot and noise experiments would investigate additional modeling assumptions, but should not be conflated with hardware performance. This release does not demonstrate speedup, hardware accuracy, or a quantum advantage. It shows the importance of testing a historical observation again against a reasonable alternative.

15 automated checks passed; all 600 unique rows, 20 summary means, and 16 paired summaries were validated. [Reproduction instructions](README.md). Original results remain in [results.json](results.json). No employer/client information or third-party datasets were used.
