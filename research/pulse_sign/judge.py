"""Fit one history-only sign predictor per frozen correction. No gate is deployed."""
import argparse
import json
import numpy as np
import pandas as pd
from research.dy_residual.data import digest,read_json,save_json
from .collect import CFG,HERE,OUT,PRIOR
from .features import STATE,MOTION,PROPOSAL

MODELS={"prevalence":[],"H-state":STATE,"H-motion":STATE+MOTION,
        "mispaired-motion":STATE+["mis_"+v for v in MOTION],"H-plus-proposal":STATE+MOTION+PROPOSAL}


def target(frame,task):
    net=frame.next_before-frame.next_after
    if task=="cumulative":
        net=net+frame.first_before-frame.first_after
    return (net>0).to_numpy(dtype=float)


def sigmoid(x):
    return np.exp(-np.logaddexp(0,-x))


def fit_one(frame,columns,task):
    features=frame[columns].to_numpy()
    y=target(frame,task)
    weights=1/frame.groupby("file").file.transform("size").to_numpy()
    weights/=weights.sum()
    mu=weights@features
    sd=np.sqrt(weights@(features-mu)**2)
    sd=np.where(sd>1e-12,sd,1.)
    design=np.column_stack([np.ones(len(y)),(features-mu)/sd])
    params=np.zeros(design.shape[1])
    regularizer=np.diag([0]+[0.1]*len(columns))
    for _ in range(60):
        p=sigmoid(design@params)
        grad=design.T@(weights*(p-y))+regularizer@params
        hessian=design.T@((weights*p*(1-p))[:,None]*design)+regularizer
        if np.linalg.norm(grad,np.inf)<1e-11:
            break
        params-=np.linalg.solve(hessian,grad)
    assert np.linalg.norm(grad,np.inf)<1e-8
    return dict(columns=columns,mean=mu.tolist(),scale=sd.tolist(),coef=params.tolist())


def predict(model,table):
    x=(table[model["columns"]].to_numpy()-model["mean"])/np.asarray(model["scale"])
    coef=np.asarray(model["coef"])
    return sigmoid(coef[0]+x@coef[1:])


def spec():
    return dict(source={f:digest(HERE/f) for f in ("protocol.json","features.py","collect.py","judge.py","evaluate.py")},
                inputs={f:digest(OUT/f) for f in ("fit.csv.gz","selection.csv.gz","judges.json")},
                frozen_correctors=digest(PRIOR/"long-freeze.json"),panels=digest(PRIOR/"panels.json"))


def check_lock():
    assert read_json(OUT/"lock.json")==spec()


def train():
    df=pd.read_csv(OUT/"fit.csv.gz")
    fits={}
    for (arm,seed),g in df.groupby(["arm","seed"]):
        for task in ("next","cumulative"):
            for name,cols in MODELS.items():
                fits[f"{arm}/{seed}/{task}/{name}"]=fit_one(g,cols,task)
    save_json(OUT/"judges.json",fits)
    save_json(OUT/"lock.json",spec())
    print("frozen",len(fits),"readouts using fit records only",flush=True)


def score(role):
    check_lock()
    table=pd.read_csv(OUT/(role+".csv.gz"))
    fits=read_json(OUT/"judges.json")
    rows=[]
    for (arm,seed),group in table.groupby(["arm","seed"]):
        g=group.sort_values(["file","start"]).reset_index(drop=True)
        for task in ("next","cumulative"):
            out=g[["role","file","group","start","arm","seed","first_before","first_after","next_before","next_after"]].copy()
            out["task"]=task
            out["benefit"]=target(g,task).astype(int)
            for name in MODELS:
                m=fits[f"{arm}/{seed}/{task}/{name}"]
                out[name]=predict(m,g)
            # Preserve file-specific conditions, exchange the issue histories of different origins.
            out["swap-window"]=out.groupby("file")["H-motion"].transform(lambda a:np.roll(a,1))
            rows.append(out)
    return pd.concat(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["train","score"])
    args=p.parse_args()
    if args.action=="train":
        train()
    else:
        pd.concat([score(role) for role in ("fit","selection",*CFG["evaluation"])]).to_csv(
            OUT/"scores.csv.gz",index=False,float_format="%.15g")
