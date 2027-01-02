# The classifier recognizes the color. Does it recognize the object?

**January 2, 2027 | AI-assisted independent research note**

A model can look convincing on a conventional validation set and still rely on a feature that will disappear in deployment. When a label is correlated with background color, a classifier need not learn the geometry of an object to score well. The problem isn't whether the feature is predictive today, but whether that relationship survives the next environment.

[Geirhos et al. (2020)](https://arxiv.org/abs/2004.07780) describe shortcut learning as rules that succeed on conventional benchmarks but fail under changed conditions. [WILDS (Koh et al., 2021)](https://arxiv.org/abs/2012.07421) studies naturally occurring distribution shifts across datasets. As a recent research direction, [Roder and Schweighofer (June 2026)](https://arxiv.org/abs/2606.32018) investigate automated background swapping, using foreground/background separation and inpainting to augment training. This project is a small controlled diagnostic inspired by that question, not a reproduction or validation of that paper.

## An intervention with a known correct answer

Generate horizontal and vertical bars on colored backgrounds. The label is orientation; color is irrelevant by construction. Train on 95% color-label agreement, then test on fresh images where agreement is maintained, balanced, or reversed. For each test image, also exchange its red and blue channels. Geometry, the correct label and the spatial noise pattern are unchanged, although the channel values move. If the classifier changes its prediction after this intervention, that is a direct indicator of sensitivity to a label-preserving transformation in this toy domain.

Compare a regularized RGB logistic classifier, a color-only diagnostic, a gray-image classifier, and a paired RGB classifier trained on both original and swapped images. To keep the sum of observation weights equal to ordinary training, give each paired example weight 0.5. Every method is fitted before inspecting the held-out sets, with fixed C=0.1 and shared inputs within each seed. This isolates the training intervention for the RGB comparison; the grayscale alternative also changes dimensionality and is not an isolated augmentation comparison.

## Observed outcome

| Model | Matched accuracy | Balanced accuracy | Reversed accuracy | Reversed worst group | Reversed flip rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| rgb | 95.80% | 60.27% | 24.77% | 19.09% | 78.90% |
| gray | 92.10% | 92.73% | 92.27% | 88.56% | 0.00% |
| paired | 93.23% | 94.27% | 93.23% | 91.09% | 0.00% |
| color_only | 95.00% | 50.00% | 5.00% | 0.00% | 100.00% |

Five deterministic seeds, 20 fitted models, 60 model-domain-seed evaluations. Paired augmentation changes the matched accuracy from 95.80% to 93.23%, but reversed-domain accuracy rises from 24.77% to 93.23%. In the reversed test, the RGB baseline flips its prediction for 78.90% of images after swapping channels. Both the paired and gray model show zero observed flips, though both still misclassify some images. The color-only classifier's behavior (95%, 50%, 5% accuracy across the three domains) is a sanity check on the intended nuisance correlation.

The matched RGB model's worst-group accuracy is only 9.33% on average despite high overall accuracy. That is more actionable than a leaderboard alone. It suggests evaluating small disagreement groups separately with explicit support. A zero flip rate is insufficient by itself: a constant predictor also has zero flips. Always measure accuracy against ground truth and group performance alongside stability.

## How to turn this into a testing habit

Before promoting a classifier, identify possible nuisance signals, define interventions that domain experts agree preserve labels, and construct held-out groups from real data when possible. Keep intervention results paired so that the only intended input change is traceable. Track both ordinary validation and worst-group results, with group counts and uncertainty. Choose thresholds before release and review cases where a changed prediction could reflect a changed true label. Retrain or redesign only after measuring the failure and compare against a simpler feature-control baseline.

This synthetic experiment intentionally supplies known invariance and a strong training correlation. It measures behavior on an invented generator, not accuracy on real cameras, and does not establish an ROI or customer result. The next step is a separately licensed natural-image dataset with verified label-preserving edits and more realistic domain variation.

Implementation uses [scikit-learn's logistic regression](https://scikit-learn.org/1.8/modules/linear_model.html), NumPy, and standard unittest. [Reproducibility instructions](README.md) and [raw metrics](results.json) accompany the code.
