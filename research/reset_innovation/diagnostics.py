"""Coverage curves, Gram replays, inference cost and transfer-mode comparisons."""
import time
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from .common import PRIMARY,WEIGHTS,PRIOR,OUT,Bank,configure,collect,previous,loadjson
from .matched import stats,mapping,fits,readout
from .innovation import predict
from .evaluate import load_models
from .gate_test import correction
from research.cross_backbone_residual.linear import LinearHead
from research.cross_backbone_residual.train import restore

def coverage(back):
    groups,val=stats(back);s=previous(back)["scale"];out=[]
    for kind in ("none","mean","dynamic","full","earlier_observation"):
        t,*_=mapping(kind);vm=t.T@val@t
        for k in range(1,6):
            m=t.T@sum(groups[:k])@t;d=len(m)-40
            selection=[]
            for lam,w,_ in fits(m,d,slice(d,None)):
                def mse(g):
                    return float((g[d:,d:].diagonal()-2*(w*g[:d,d:]).sum(0)+(w*(g[:d,:d]@w)).sum(0)).mean()/g[0,0])*s*s
                selection.append((mse(vm),lam,mse(m)))
            v,lam,a=min(selection)
            out.append(dict(back=back,method=kind,fit_folds=k,fit_windows=int(m[0,0]/2048),ridge=lam,train_mse=a,val_mse=v))
    return out

@torch.inference_mode()
def timing(back):
    bank=Bank("val",back);models=load_models(back);out=[]
    for name,kind in [("base_none","spatial_none"),("base_full","spatial_r")]:
        models[name]=LinearHead(previous(back,kind)).cuda().eval()
    for kind in ("joint","warm","attention"):
        models["old_"+kind]=restore(PRIOR/"weights"/f"{back}-{kind}-42-confirm.pt")
    if loadjson(OUT/f"gate-{back}.json")["promote"]:
        models["gated"]=torch.load(OUT/f"gate-{back}.pt",map_location="cuda")
    gen=np.random.default_rng(12478)
    for rep in range(14):
        j=bank.warm[rep*3];h,b,m,mask=bank.inputs([j],1)
        oldb=bank.b[bank.ix[[j],0]];oldh=bank.h[bank.ix[[j],0]]
        for name in gen.permutation(list(models)):
            w=models[name]
            torch.cuda.synchronize();t=time.perf_counter()
            if not isinstance(w,dict):d=w(h,b,m,mask)
            elif name=="gated":d=correction(w,h,b,m[:,0])
            elif "aux" in w:d=predict(w,h,b,m[:,0])
            else:d=readout(w,h,b,residual=m[:,0],previous_prediction=oldb,earlier_observation=oldh)
            p=b+d;torch.cuda.synchronize();ms=1000*(time.perf_counter()-t)
            if rep<2:continue
            if isinstance(w,dict):
                stored=sum(x.numel() for k,x in w.items() if k!="mu" and isinstance(x,torch.Tensor))
                params=721*80+3*(40+360+40-1) if name=="gated" else w["parameters"]
                if name=="g0":params=721*40
            elif isinstance(w,LinearHead):params=stored=w.coefs.numel()
            else:params=stored=sum(x.numel() for x in w.parameters())
            out.append(dict(back=back,method=name,rep=rep,corrector_ms=ms,statistical_parameters=params,
                       stored_coefficients=stored))
    return out

def main():
    configure();training=[];times=[];curves=[];modes=[]
    for b in PRIMARY:
        for role in ("fit","val"):training.extend(collect(b,role,benchmark=True))
        curves.extend(coverage(b));times.extend(timing(b))
        w=torch.load(WEIGHTS/f"{b}-innovation1.pt");v=w["right"][0].reshape(2,20).numpy()
        v*=np.sign(v.reshape(-1)[np.argmax(abs(v))])
        for i in range(2):
            for j in range(20):modes.append(dict(back=b,channel="uv"[i],lead=j+1,loading=v[i,j]))
    pd.DataFrame(training).to_csv(OUT/"gram-cost.csv",index=False)
    pd.DataFrame(times).to_csv(OUT/"timing.csv",index=False)
    pd.DataFrame(modes).to_csv(OUT/"rank-one-directions.csv",index=False)
    q=pd.DataFrame(curves);q.to_csv(OUT/"coverage.csv",index=False)
    fig,axes=plt.subplots(2,3,figsize=(12,6.8),constrained_layout=True)
    for j,b in enumerate(PRIMARY):
        for kind,g in q[q.back==b].groupby("method"):
            for i,m in enumerate(("train_mse","val_mse")):
                axes[i,j].plot(g.fit_windows,g[m]*1e6,marker=".",label=kind)
        axes[0,j].set_title(b);axes[1,j].set_xlabel("Training windows in complete trajectory folds")
    axes[0,0].set_ylabel("Fit MSE × 1e6");axes[1,0].set_ylabel("Source validation MSE × 1e6")
    axes[0,0].legend(fontsize=7);fig.savefig(OUT/"coverage.png",dpi=150);plt.close(fig)
if __name__=="__main__":main()
