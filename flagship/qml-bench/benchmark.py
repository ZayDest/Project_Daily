"""A deliberately small, CPU-only quantum fidelity-kernel benchmark.

Independent, synthetic research; no quantum hardware or claim of advantage.
"""
from __future__ import annotations
import argparse
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASETS = ("linear", "xor", "radial", "shuffled")

def phase_states(X, scale=1.0, entangle=True):
    """Prepare H^d|0> then diagonal, data-dependent Z and ZZ phases.

    Amplitude for bit string b: exp(i * scale * (s·x + sum_j x_j*x_(j+1)*s_j*s_(j+1)))/sqrt(2^d)
    where s_j = (-1)^b_j. Pairwise term is omitted in the product map.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not 1 <= X.shape[1] <= 10 or not np.isfinite(X).all():
        raise ValueError("X must be finite and have 1–10 features")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite")
    d = X.shape[1]
    signs = 1 - 2 * ((np.arange(2**d)[:, None] >> np.arange(d)) & 1)
    phase = X @ signs.T
    if entangle and d > 1:
        phase += (X[:, :-1] * X[:, 1:]) @ (signs[:, :-1] * signs[:, 1:]).T
    return np.exp(1j * scale * phase) / np.sqrt(2**d)

@dataclass(frozen=True)
class FidelityKernel:
    scale: float = 1.0
    entangle: bool = True

    def __call__(self, X, Y):
        a, b = phase_states(X, self.scale, self.entangle), phase_states(Y, self.scale, self.entangle)
        return np.clip(np.abs(a.conj() @ b.T)**2, 0.0, 1.0)

def make_dataset(name, n, seed):
    """Generate two-dimensional synthetic data with 10% label noise.
    No external datasets; shuffled is a negative control of radial.
    """
    if name not in DATASETS or n < 40:
        raise ValueError("unknown dataset or sample count below 40")
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(n, 2))
    if name == "linear":
        y = x[:, 0] + 0.8*x[:, 1] > 0
    elif name == "xor":
        y = x[:, 0]*x[:, 1] > 0
    else:
        y = np.sum(x*x, axis=1) > 0.64
    y = np.logical_xor(y, rng.random(n) < 0.10).astype(int)
    if name == "shuffled":
        y = rng.permutation(y)
    return x, y

def model_specs():
    """Each nonlinear model has 9 candidates. Linear has 3."""
    c = [0.1, 1, 10]
    scales = [0.25, 0.5, 1.0]
    return {
        "linear_svc": {"svc__kernel": ["linear"], "svc__C": c},
        "rbf_svc": {"svc__kernel": ["rbf"], "svc__C": c, "svc__gamma": [0.1, 1, 10]},
        "product_phase": {"svc__kernel": [FidelityKernel(s,False) for s in scales], "svc__C": c},
        "pairwise_phase": {"svc__kernel": [FidelityKernel(s,True) for s in scales], "svc__C": c},
    }

def evaluate(dataset, n, seed, specs=None):
    X, y = make_dataset(dataset, n, seed)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    rows = []
    for model, grid in (model_specs() if specs is None else specs).items():
        # Fitting inside each CV fold is essential: never scale on held-out data.
        pipeline = Pipeline([("scale", StandardScaler()), ("svc", SVC())])
        search = GridSearchCV(pipeline, grid, scoring="balanced_accuracy", cv=cv, refit=True, n_jobs=1)
        start = time.perf_counter()
        search.fit(Xtr, ytr)
        pred = search.predict(Xte)
        elapsed = time.perf_counter() - start
        best = {k: (repr(v) if isinstance(v, FidelityKernel) else v) for k,v in search.best_params_.items()}
        rows.append({"dataset":dataset,"model":model,"seed":seed,"n_train":int(ytr.size),"n_test":int(yte.size),
                     "accuracy":float(accuracy_score(yte,pred)),
                     "balanced_accuracy":float(balanced_accuracy_score(yte,pred)),
                     "f1":float(f1_score(yte,pred,zero_division=0)),
                     "best_cv_balanced_accuracy":float(search.best_score_),
                     "best_params":best,"elapsed_seconds":round(elapsed,6)})
    return rows

def summarize(rows, specs=None):
    result = []
    for dataset in sorted({r["dataset"] for r in rows}):
        for model in (model_specs() if specs is None else specs):
            subset = [r for r in rows if r["dataset"]==dataset and r["model"]==model]
            if not subset:
                continue
            summary={"dataset":dataset,"model":model,"runs":len(subset)}
            for key in ("accuracy","balanced_accuracy","f1","elapsed_seconds"):
                a=np.array([r[key] for r in subset])
                summary[key+"_mean"]=float(a.mean())
                summary[key+"_std"]=float(a.std(ddof=1)) if len(a)>1 else 0.0
            result.append(summary)
    return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples",type=int,default=240)
    parser.add_argument("--seeds",type=int,nargs="+",default=[11,29,53])
    parser.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    parser.add_argument("--output",type=Path,default=Path("results.json"))
    args=parser.parse_args()
    rows=[r for d in args.datasets for s in args.seeds for r in evaluate(d,args.samples,s)]
    summary=summarize(rows)
    out={"config":{"samples":args.samples,"seeds":args.seeds,"datasets":args.datasets,
                   "test_fraction":0.25,"cv_folds":3,"scoring":"balanced_accuracy","label_noise":0.1},
         "environment":{"python":platform.python_version(),"numpy":np.__version__,"scikit_learn":sklearn.__version__,
                        "platform":platform.platform(),"execution":"classical CPU state-vector simulation"},
         "rows":rows,"summary":summary}
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    for r in summary:
        print(f"{r['dataset']:9} {r['model']:17} balanced acc = {r['balanced_accuracy_mean']:.3f} +/- {r['balanced_accuracy_std']:.3f}")
    print(f"Wrote {len(rows)} runs to {args.output}")

if __name__=="__main__":
    main()
