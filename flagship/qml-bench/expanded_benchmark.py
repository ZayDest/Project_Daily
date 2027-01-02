"""QML Bench 0.2: preregistered fresh synthetic seeds and quadratic control.
Original 0.1 defaults and artifacts are unchanged.
"""
import argparse
import csv
import json
from pathlib import Path
import platform
import numpy as np
import sklearn
from benchmark import DATASETS, evaluate, model_specs, summarize

SEEDS=tuple(range(1000,1030))
PAIRS=(("pairwise_phase","poly2_svc"),("pairwise_phase","rbf_svc"),
       ("pairwise_phase","product_phase"),("poly2_svc","rbf_svc"))

def expanded_specs():
    specs=model_specs()
    specs["poly2_svc"]={"svc__kernel":["poly"],"svc__degree":[2],"svc__coef0":[1.],
                        "svc__C":[0.1,1,10],"svc__gamma":[0.1,1,10]}
    return specs

def paired_deltas(rows, pairs=PAIRS, bootstrap=10000, random_seed=20270102):
    """Descriptive paired seed bootstrap, resampling within each task.
    Intervals quantify Monte Carlo variation for this simulated generator.
    """
    if bootstrap < 1: raise ValueError("positive bootstrap count required")
    lookup={}
    for r in rows:
        key=(r["dataset"],r["seed"],r["model"])
        if key in lookup: raise ValueError(f"duplicate score {key}")
        lookup[key]=r["balanced_accuracy"]
    rng=np.random.default_rng(random_seed)
    out=[]
    for task in sorted({r["dataset"] for r in rows}):
        seeds=sorted({r["seed"] for r in rows if r["dataset"]==task})
        for a,b in pairs:
            try:
                d=np.array([lookup[(task,s,a)]-lookup[(task,s,b)] for s in seeds])
            except KeyError as e:
                raise ValueError(f"missing matched score {e}") from e
            boot=d[rng.integers(0,len(d),size=(bootstrap,len(d)))].mean(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            out.append(dict(dataset=task,model_a=a,model_b=b,n_seeds=len(d),
                            mean_delta=float(d.mean()),lo_95=float(lo),hi_95=float(hi),
                            wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),
                            losses=int((d<-1e-12).sum())))
    return out

def run(output_dir=Path("."), seeds=SEEDS, samples=240, datasets=DATASETS):
    specs=expanded_specs()
    rows=[]
    for task in datasets:
        for seed in seeds:
            rows.extend(evaluate(task,samples,seed,specs=specs))
        print(f"Completed {task}: {len(seeds)} paired seeds",flush=True)
    expected=len(datasets)*len(seeds)*len(specs)
    if len(rows)!=expected: raise RuntimeError("incomplete benchmark")
    output_dir.mkdir(parents=True,exist_ok=True)
    with (output_dir/"results_v0.2.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(r,best_params=json.dumps(r["best_params"],sort_keys=True)))
    res={"config":{"samples":samples,"seeds":list(seeds),"datasets":list(datasets),
                   "cv_folds":3,"test_fraction":.25,"label_noise":.1,
                   "scoring":"balanced_accuracy","bootstrap_reps":10000,
                   "bootstrap_seed":20270102,"comparisons":PAIRS},
         "environment":{"python":platform.python_version(),"numpy":np.__version__,
                        "scikit_learn":sklearn.__version__,"platform":platform.platform(),
                        "execution":"classical CPU state-vector simulation"},
         "n_runs":len(rows),"summary":summarize(rows,specs=specs),
         "paired":paired_deltas(rows)}
    (output_dir/"summary_v0.2.json").write_text(json.dumps(res,indent=2)+"\n")
    for r in res["summary"]:
        print(r["dataset"],r["model"],round(r["balanced_accuracy_mean"],5))
    return res

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,default=Path("."))
    p.add_argument("--samples",type=int,default=240)
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--datasets",nargs="+",choices=DATASETS,default=list(DATASETS))
    args=p.parse_args()
    run(args.output_dir,args.seeds,args.samples,args.datasets)
