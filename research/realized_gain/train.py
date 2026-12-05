"""Fit a two-logit linear convex stacker directly to physical combination risk."""
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from .common import CFG,OUT,unpack,loss,write_json
from .controller import History,MODES,Control

def build(d,unit):
    features={k:[] for k in MODES}
    for _,g in d.groupby("file",sort=False):
        h=History(unit);_,a,q=unpack(g)
        for v,aa,qq in zip(g[[f"h{i}" for i in range(12)]].values,a,q):
            issued=h.issue(v,qq)
            for k in features:features[k].append(issued[k])
            h.reveal(aa)
    return {k:np.array(v) for k,v in features.items()}

def train(x,weights,a,q,lam):
    mu=weights@x;sd=np.sqrt(weights@(x-mu)**2).clip(1e-6)
    xx=np.column_stack([np.ones(len(x)),np.tanh((x-mu)/sd)])
    d=xx.shape[1];pen=np.eye(d)*lam;pen[0,0]=lam*.01
    def obj(flat):
        coef=flat.reshape(d,2)
        p=softmax(np.column_stack([np.zeros(len(x)),xx@coef]),axis=1)[:,1:]
        grad=2*np.einsum("nij,nj->ni",q,p)-a
        v=weights@loss(0.,a,q,p)+.5*np.sum(coef*(pen@coef))
        z=p*(grad-np.sum(p*grad,axis=1)[:,None])
        return v,(xx.T@(z*weights[:,None])+pen@coef).ravel()
    fit=minimize(obj,np.zeros(2*d),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=500,ftol=1e-14,gtol=1e-8))
    if not fit.success:raise RuntimeError(fit.message)
    target=a-q.diagonal(axis1=1,axis2=2)
    probe=np.linalg.solve(xx.T@(weights[:,None]*xx)+pen,xx.T@(weights[:,None]*target))
    return dict(mu=mu.tolist(),sd=sd.tolist(),coef=fit.x.reshape(d,2).tolist(),
                probe=probe.tolist(),iterations=int(fit.nit),train_risk=float(fit.fun))

def equal(d):
    return 1/(d.groupby("file").file.transform("size").values*d.file.nunique())

def simulate(d,lock):
    out=[]
    for file,g in d.groupby("file",sort=False):
        ctl=Control(lock);b,a,q=unpack(g)
        ctx=g[[f"h{i}" for i in range(12)]].values
        for j,(v,base,aa,qq) in enumerate(zip(ctx,b,a,q)):
            weights=ctl.issue(v,qq)
            for arm,w in weights.items():
                rec=dict(file=file,window=j+1,arm=arm,mse=loss(base,aa,qq,w),w1=w[0],w2=w[1])
                if arm in ctl.pred:
                    for i in range(2):rec[f"pred_gain{i+1}"]=ctl.pred[arm][i]*lock["unit"]
                out.append(rec)
            ctl.reveal(aa)
    return pd.DataFrame(out)

def main():
    start=time.perf_counter()
    gate=json.loads((OUT/"gate.json").read_text())
    if not gate["advance"]:raise RuntimeError("Source convex-hull stop condition")
    tr,val=[pd.read_csv(OUT/f"source-{r}.csv.gz").sort_values(["file","window"]) for r in ["fit","val"]]
    _,a,q=unpack(tr);wt=equal(tr)
    unit=float(wt@(q[:,0,0]+q[:,1,1])/2);x=build(tr,unit)
    basic=dict(unit=unit,fixed=gate["fixed"],scale=gate["scale"],eta=0.,discount=1.,stack_ridge=1.,models={})
    path=[];candidates={}
    for reg in CFG["supervised_ridge"]:
        models={k:train(x[k],wt,a/unit,q/unit,reg) for k in MODES}
        z=simulate(val,dict(basic,models=models))
        for k in MODES:
            score=float(z[z.arm==k].groupby("file").mse.mean().mean())
            candidates[k,reg]=models[k];path.append(dict(arm=k,reg=reg,mse=score))
    for eta in CFG["boa_eta"]:
        for disc in CFG["boa_discount"]:
            z=simulate(val,dict(basic,eta=eta,discount=disc))
            path.append(dict(arm="boa",eta=eta,discount=disc,mse=z[z.arm=="boa"].groupby("file").mse.mean().mean()))
    for reg in [.1,1.,10.]:
        z=simulate(val,dict(basic,stack_ridge=reg))
        path.append(dict(arm="stack",reg=reg,mse=z[z.arm=="stack"].groupby("file").mse.mean().mean()))
    d=pd.DataFrame(path);d.to_csv(OUT/"selection.csv",index=False)
    z=d.loc[d.groupby("arm").mse.idxmin()].set_index("arm")
    lock=dict(basic,eta=z.loc["boa","eta"],discount=z.loc["boa","discount"],stack_ridge=z.loc["stack","reg"],
        models={k:candidates[k,z.loc[k,"reg"]] for k in MODES},training_seconds=time.perf_counter()-start)
    write_json(OUT/"lock.json",lock)
    for tag,cohort in [("fit",tr),("val",val)]:
        panel=simulate(cohort,lock)
        panel.to_csv(OUT/f"forward-{tag}.csv.gz",index=False)
        print(tag,"locked scores x1e6", (panel.groupby(["file","arm"]).mse.mean().groupby("arm").mean()*1e6).round(3).to_dict())
    print("BOA eta,discount / prefix ridge / seconds",lock["eta"],lock["discount"],lock["stack_ridge"],lock["training_seconds"])

if __name__=="__main__":main()
