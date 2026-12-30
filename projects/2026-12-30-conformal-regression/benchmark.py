"""Synthetic regression: marginal conformal vs raw and calibrated quantile intervals."""
import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ALPHA = .10
SEEDS = [11, 22, 33, 44, 55]


def threshold(scores, alpha):
    """Finite sample conformal order statistic, not interpolated quantile."""
    a = np.asarray(scores, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all() or not 0 < alpha < 1:
        raise ValueError("Require finite nonempty 1-D scores and 0 < alpha < 1")
    k = math.ceil((a.size + 1) * (1 - alpha))
    return float(np.partition(a, k - 1)[k - 1]) if k <= a.size else float("inf")


def generate(rng, n, scenario="iid"):
    """Independent artificial samples; no external data."""
    if scenario not in {"iid", "covariate", "noise"}:
        raise ValueError("Unknown scenario")
    x = rng.beta(3, 1, n) if scenario == "covariate" else rng.uniform(0, 1, n)
    z = rng.uniform(-1, 1, n)
    sigma = .15 + 1.6 * x**2
    if scenario == "noise":
        sigma *= 1.6
    y = 2 * np.sin(2 * np.pi * x) + .8 * z + rng.normal(0, sigma)
    return np.column_stack([x, z]), y


def sorted_bounds(low, high):
    return np.minimum(low, high), np.maximum(low, high)


def cqr_scores(low, high, y):
    return np.maximum(np.asarray(low) - y, y - np.asarray(high))


def metrics(y, low, high):
    covered = (low <= y) & (y <= high)
    return {"coverage": float(covered.mean()),
            "width": float(np.maximum(high - low, 0).mean()),
            "empty_rate": float((high < low).mean())}


@threadpool_limits.wrap(limits=1)
def evaluate(seed, n_train=1400, n_cal=800, n_test=2500):
    rng = np.random.default_rng(seed)
    xtr, ytr = generate(rng, n_train)
    xc, yc = generate(rng, n_cal)
    config = dict(max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
                  learning_rate=.08, l2_regularization=.1,
                  early_stopping=False, random_state=seed)
    mean = HistGradientBoostingRegressor(loss="squared_error", **config).fit(xtr, ytr)
    lower = HistGradientBoostingRegressor(loss="quantile", quantile=ALPHA/2,
                                         **config).fit(xtr, ytr)
    upper = HistGradientBoostingRegressor(loss="quantile", quantile=1-ALPHA/2,
                                         **config).fit(xtr, ytr)
    q_abs = threshold(np.abs(yc - mean.predict(xc)), ALPHA)
    lc, uc = sorted_bounds(lower.predict(xc), upper.predict(xc))
    q_cqr = threshold(cqr_scores(lc, uc, yc), ALPHA)
    rows = []
    for scenario in ("iid", "covariate", "noise"):
        xt, yt = generate(rng, n_test, scenario)
        point = mean.predict(xt)
        lt, ut = sorted_bounds(lower.predict(xt), upper.predict(xt))
        high_noise = xt[:, 0] >= .5
        intervals = {"constant_split": (point - q_abs, point + q_abs),
                     "raw_quantile": (lt, ut),
                     "calibrated_quantile": (lt - q_cqr, ut + q_cqr)}
        for method, (lo, hi) in intervals.items():
            row = dict(seed=seed, scenario=scenario, method=method,
                       calibration_q_abs=q_abs, calibration_q_cqr=q_cqr,
                       n_test=n_test, **metrics(yt, lo, hi))
            for group, mask in (("low_noise", ~high_noise), ("high_noise", high_noise)):
                row[group + "_n"] = int(mask.sum())
                for key, value in metrics(yt[mask], lo[mask], hi[mask]).items():
                    row[group + "_" + key] = value
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    rows = [row for seed in SEEDS for row in evaluate(seed)]
    fields = ["coverage", "width", "empty_rate", "low_noise_coverage",
              "high_noise_coverage", "low_noise_width", "high_noise_width"]
    summary = []
    for scenario in ("iid", "covariate", "noise"):
        for method in ("constant_split", "raw_quantile", "calibrated_quantile"):
            selected = [r for r in rows if r["scenario"] == scenario and r["method"] == method]
            s = dict(scenario=scenario, method=method)
            for f in fields:
                vals = [r[f] for r in selected]
                s[f] = float(np.mean(vals))
                s[f+"_seed_sd"] = float(np.std(vals, ddof=1))
            summary.append(s)
    payload = dict(alpha=ALPHA, seeds=SEEDS, n_train=1400, n_cal=800,
                   n_test_per_scenario=2500, python=platform.python_version(),
                   numpy=np.__version__, sklearn=sklearn.__version__,
                   rows=rows, summary=summary)
    Path(args.output).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    for s in summary:
        print(f"{s['scenario']:10} {s['method']:20} coverage={s['coverage']:.3f} "
              f"width={s['width']:.3f} low={s['low_noise_coverage']:.3f} high={s['high_noise_coverage']:.3f}")

if __name__ == "__main__":
    main()
