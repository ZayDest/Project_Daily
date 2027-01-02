"""Synthetic counterfactual audit of color shortcuts; no external data."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

METHODS = ("rgb", "gray", "paired", "color_only")
DOMAINS = {"matched": .95, "balanced": .50, "reversed": .05}
SEEDS = (19, 31, 47, 67, 89)

def generate(n, match, seed):
    """Return independent images, balanced shape labels, background labels.
    Each class has approximately match fraction of backgrounds agreeing.
    """
    if n < 4 or n % 2 or not 0 <= match <= 1:
        raise ValueError("even n >= 4 and match in [0,1] required")
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n//2)
    c = y.copy()
    for label in (0,1):
        idx = np.flatnonzero(y == label)
        c[rng.choice(idx, size=round(len(idx)*(1-match)), replace=False)] ^= 1
    perm = rng.permutation(n)
    y,c = y[perm],c[perm]
    yy,xx = np.mgrid[:16,:16]
    images = np.empty((n,16,16,3))
    for i,(label,color) in enumerate(zip(y,c)):
        cy,cx = rng.uniform(5.0,10.0,2)
        length = rng.uniform(3.1,5.2)
        width = rng.uniform(1.0,2.2)
        # 0 = horizontal, 1 = vertical; nuisance jitter independent of class.
        dy,dx = yy-cy,xx-cx
        h,w = (width,length) if label == 0 else (length,width)
        mask = (np.abs(dy)<=h)&(np.abs(dx)<=w)
        bg = [0.66,0.23,0.16] if color == 0 else [0.16,0.23,0.66]
        image = np.broadcast_to(bg,(16,16,3)).copy()
        image[mask] = rng.uniform(.53,.85)
        image += rng.normal(0,.10,image.shape)
        images[i] = np.clip(image,0,1)
    return images,y,c

def swap(x):
    """Exact paired intervention: exchange red and blue, leave shape fixed."""
    return x[...,::-1].copy()

def features(x, method):
    if method == "gray":
        return x.mean(axis=-1).reshape(len(x),-1)
    if method == "color_only":
        return (x[...,0]-x[...,2]).mean(axis=(1,2))[:,None]
    if method in ("rgb","paired"):
        return x.reshape(len(x),-1)
    raise ValueError("unknown method")

def train(x,y,method):
    if method == "paired":
        x = np.concatenate((x,swap(x)))
        y = np.tile(y,2)
        weights = np.full(len(y),.5)
    else:
        weights = None
    model = LogisticRegression(C=.1,solver="lbfgs",max_iter=500,tol=1e-7)
    return model.fit(features(x,method),y,sample_weight=weights)

def metrics(y,c,pred,cf_pred):
    group={}
    for label in (0,1):
        for color in (0,1):
            sel = (y==label)&(c==color)
            group[f"{label}_{color}"] = {
                "n":int(sel.sum()),
                "accuracy":float(np.mean(pred[sel]==y[sel])) if sel.any() else None
            }
    nonempty = [g["accuracy"] for g in group.values() if g["n"]]
    return {"n":len(y), "accuracy":float(np.mean(pred==y)),
            "worst_group_accuracy":min(nonempty),
            "counterfactual_flip_rate":float(np.mean(pred!=cf_pred)),
            "counterfactual_accuracy":float(np.mean(cf_pred==y)),
            "groups":group}

def evaluate(model,x,y,c,method):
    pred = model.predict(features(x,method))
    cf = model.predict(features(swap(x),method))
    return metrics(y,c,pred,cf)

def run(seeds=SEEDS, train_n=1600, test_n=600):
    rows=[]
    for seed in seeds:
        # Different RNG streams per train and test; identical held-out inputs per method.
        x,y,_=generate(train_n,.95,seed*100)
        models={m:train(x,y,m) for m in METHODS}
        for k,(domain,match) in enumerate(DOMAINS.items(),1):
            tx,ty,tc=generate(test_n,match,seed*100+k)
            for method,model in models.items():
                rows.append(dict(seed=seed,method=method,domain=domain,
                                 **evaluate(model,tx,ty,tc,method)))
    summary={}
    for method in METHODS:
        summary[method]={}
        for domain in DOMAINS:
            rs=[r for r in rows if r["method"]==method and r["domain"]==domain]
            summary[method][domain]={k:float(np.mean([r[k] for r in rs])) for k in
                ("accuracy","worst_group_accuracy","counterfactual_flip_rate","counterfactual_accuracy")}
            summary[method][domain]["accuracy_sd"]=float(np.std([r["accuracy"] for r in rs],ddof=0))
    return {"versions":{"python":platform.python_version(),"numpy":np.__version__,
                        "scikit_learn":sklearn.__version__},
            "config":{"seeds":list(seeds),"train_n":train_n,"test_n":test_n,
                      "train_match":.95,"domains":DOMAINS,"C":.1},
            "summary":summary,"rows":rows}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("results.json"))
    args=parser.parse_args()
    result=run()
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    for method,ds in result["summary"].items():
        for domain,m in ds.items():
            print(method,domain,*(f"{m[k]:.4f}" for k in
                  ("accuracy","worst_group_accuracy","counterfactual_flip_rate")))
