# Color Shortcut Audit

A reproducible synthetic computer-vision experiment: can a classifier tell horizontal from vertical bars when background color stops predicting the label?

## Run

Python 3.12; dependencies pinned to the tested NumPy and scikit-learn versions.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmark.py --output results.json
```

The generator is included. No data download, API keys, employer/client data, or GPU required. Original synthetic data are generated on demand; the repository license covers this code.

## Design

A 16 × 16 RGB image contains a randomly translated, jittered horizontal or vertical light bar. Its background has one of two equal-mean red/blue colors; independent channel noise and clipping are applied. Labels are balanced; the background agrees with the label in approximately 95% of training cases. Each seed has independently generated evaluation sets at approximate 95%, 50%, and 5% agreement. For a counterfactual pair, swap the red and blue channels of the exact held-out image; label and shape remain fixed.

```text
Synthetic generator → independent train/test splits → four LR classifiers
                                      ↓
                        matched, balanced, reversed test sets
                                      ↓
                   exact red/blue swap → prediction flip audit
```

All classifiers use fixed L2 logistic regression, C=0.1, with no test-based model or hyperparameter selection. RGB baseline uses flattened pixels, gray uses the mean of RGB per pixel, paired augments RGB with channel-swapped examples at half weight per copy (equal total weight), color-only diagnostic uses mean red-minus-blue. Paired and baseline use the same RGB features. Gray intentionally discards color and uses fewer features. Same per-seed held-out images for all methods. Labels and background groups never enter feature vectors (except the diagnostic color features extracted from image).

Five seeds; 1,600 train images per seed, 600 held-out images per domain per seed (9,000 unique held-out generated images plus exact swapped versions), 20 fitted models and 60 model-domain-seed evaluations. Each held-out group has nonzero support; because the groups are uneven, worst-group accuracy is noisier for small subgroups. Results include group counts, group accuracy, flip rate, counterfactual accuracy, and seed-level scores. Seed means are descriptive, not independent real-world replication.

## Measured results

| Model | Matched accuracy | Balanced accuracy | Reversed accuracy | Reversed worst group | Reversed flip rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| rgb | 95.80% | 60.27% | 24.77% | 19.09% | 78.90% |
| gray | 92.10% | 92.73% | 92.27% | 88.56% | 0.00% |
| paired | 93.23% | 94.27% | 93.23% | 91.09% | 0.00% |
| color_only | 95.00% | 50.00% | 5.00% | 0.00% | 100.00% |

Mean of per-seed metrics. Eight unit/integration checks passed with Python 3.12.16, NumPy 2.3.5, scikit-learn 1.8.0. Full `results.json` contains per-run metrics and config. Pair augmentation improved reversed-domain accuracy by 68.47 percentage points versus RGB baseline, at a 2.57-point matched-domain accuracy cost. The exact swap caused no label changes for the paired model on these samples, not a universal robustness guarantee.

## Limitations

The artificial shift and known label-preserving intervention deliberately favor invariance to color. Real images might have label-relevant color, texture, or illumination changes; channel swapping can invalidate labels. Linear models, synthetic 16×16 images, fixed training size, and five seeds do not establish effectiveness for deep networks or real deployments. Model invariance is not correctness; combine flip-rate diagnostics with verified labels and worst-group outcomes. Evaluate naturally shifted held-out data before deployment.

AI-assisted independent educational research. See [technical article](ARTICLE.md) for sources and implications.
