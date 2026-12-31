"""As-of interval coverage audit with explicit pending outcomes (stdlib only)."""
from dataclasses import dataclass
from collections import Counter
from statistics import mean
from random import Random
import json
from pathlib import Path

THRESHOLD = 0.85
SCENARIOS = ("stable_random", "degraded_random", "degraded_selective", "stable_selective")


@dataclass(frozen=True)
class Row:
    prediction_id: str
    segment: str
    target_day: int
    label_day: int | None
    covered: bool | None


def summarize(rows, as_of, threshold):
    n = len(rows)
    visible = [r for r in rows if r.label_day is not None and r.label_day <= as_of]
    m = len(visible)
    k = sum(r.covered is True for r in visible)
    lower, upper = ((k/n, (k+n-m)/n) if n else (None, None))
    decision = ("no_data" if not n else "below" if upper < threshold else
                "at_or_above" if lower >= threshold else "pending")
    return dict(eligible=n, labeled=m, covered=k, pending=n-m,
                label_fraction=m/n if n else None, observed=k/m if m else None,
                lower=lower, upper=upper, decision=decision)


def audit(rows, as_of, cohort_cutoff, threshold=THRESHOLD):
    """Freeze cohort by target day; ignore labels published after as_of.
    Threshold decisions describe a finite cohort, not a statistical test.
    """
    if cohort_cutoff > as_of or not 0 <= threshold <= 1:
        raise ValueError("invalid cohort cutoff or threshold")
    rows = list(rows)
    ids = set()
    for r in rows:
        if not r.prediction_id or r.prediction_id in ids or not r.segment:
            raise ValueError("missing or duplicate prediction identity")
        ids.add(r.prediction_id)
        if (r.label_day is not None and
            (r.label_day < r.target_day or not isinstance(r.covered, bool))):
            raise ValueError("invalid label publication or outcome")
    cohort = [r for r in rows if r.target_day <= cohort_cutoff]
    overall = summarize(cohort, as_of, threshold)
    overall["segments"] = {
        s: summarize([r for r in cohort if r.segment == s], as_of, threshold)
        for s in sorted({r.segment for r in cohort})
    }
    return overall


def simulate(seed, scenario):
    """Invented interval-hit events and publication dates; no real dataset.
    Day zero is the first audit, 400 eligible outcomes plus 100 recent.
    """
    if scenario not in SCENARIOS:
        raise ValueError("unknown scenario")
    rng = Random(seed)
    lag_rng = Random(seed + 10_000)
    degraded = scenario.startswith("degraded")
    selective = scenario.endswith("selective")
    # Stable regime: mixture 80% A/20% B; degraded regime: 50%/50%.
    # Underlying coverage probabilities are the same in both regimes.
    # Changing the mix lowers expected coverage from .91 to .85.
    rows = []
    p_b = .5 if degraded else .2
    for i in range(500):
        target = -rng.randint(14,30) if i < 400 else -rng.randint(0,13)
        segment = "B" if rng.random() < p_b else "A"
        hit = rng.random() < (.95 if segment == "A" else .75)
        if selective:
            # Misses disproportionately delayed, plus slower B hits.
            lag = lag_rng.randint(20,42) if not hit else lag_rng.randint(0,12 if segment=="A" else 26)
        else:
            lag = lag_rng.randint(0,28)
        rows.append(Row(str(i),segment,target,target+lag,hit))
    return rows


def experiment(seeds=range(100)):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("at least one seed required")
    output = dict(seeds=seeds, threshold=THRESHOLD, nominal_target=.9,
                  as_of_day=0, frozen_cohort_cutoff=-14, oracle_as_of_day=60,
                  scenarios={})
    for scenario in SCENARIOS:
        observed, truth, fractions, widths, naive_all, lower, upper = [], [], [], [], [], [], []
        bound_decisions, point_decisions = Counter(), Counter()
        point_false_safe=point_false_alarm=bound_false_safe=bound_false_alarm=violations=0
        true_below = 0
        for seed in seeds:
            rows = simulate(seed, scenario)
            early = audit(rows,0,-14)
            oracle = audit(rows,60,-14)
            naive = audit(rows,0,0)
            assert oracle["labeled"] == oracle["eligible"]
            value = oracle["observed"]
            obs = early["observed"]
            if obs is None or naive["observed"] is None:
                raise ValueError("simulation unexpectedly has no labels")
            observed.append(obs); truth.append(value); fractions.append(early["label_fraction"])
            naive_all.append(naive["observed"])
            lo, hi = early["lower"], early["upper"]
            lower.append(lo);upper.append(hi);widths.append(hi-lo)
            below = value < THRESHOLD
            true_below += below
            point = "below" if obs < THRESHOLD else "at_or_above"
            bound = early["decision"]
            point_decisions[point]+=1; bound_decisions[bound]+=1
            point_false_safe+=int(below and point=="at_or_above")
            point_false_alarm+=int(not below and point=="below")
            bound_false_safe+=int(below and bound=="at_or_above")
            bound_false_alarm+=int(not below and bound=="below")
            violations+=int(not lo <= value <= hi)
        output["scenarios"][scenario] = dict(
            cohorts=len(seeds), eligible_per_cohort=400,
            mean_oracle=mean(truth),mean_observed_mature=mean(observed),
            mean_observed_all_due=mean(naive_all),
            mean_signed_error=mean(o-t for o,t in zip(observed,truth)),
            mean_absolute_error=mean(abs(o-t) for o,t in zip(observed,truth)),
            mean_label_fraction=mean(fractions),mean_lower=mean(lower),
            mean_upper=mean(upper),mean_bound_width=mean(widths),
            true_below_count=true_below,point_decisions=dict(sorted(point_decisions.items())),
            bound_decisions=dict(sorted(bound_decisions.items())),
            point_false_safe=point_false_safe,point_false_alarm=point_false_alarm,
            bound_false_safe=bound_false_safe,bound_false_alarm=bound_false_alarm,
            bounds_violation_count=violations)
    return output


if __name__ == "__main__":
    text=json.dumps(experiment(),indent=2,sort_keys=True)+"\n"
    Path("results.json").write_text(text)
    print(text,end="")
