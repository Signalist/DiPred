"""Training diagnostics, the full noise sweep, parameter counts and paired throughput."""
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .data import ARMS,OUT,PRIMARY,Bank,configure,loadjson,predictor
from .models import ResidualTS
from .linear import FOLDER,LinearHead
from .train import WEIGHTS,TRACES,restore,random_pair,deployment,stratified

def parameter_count(model):
    count=sum(v.numel() for v in model.parameters())
    if isinstance(model,LinearHead):count+=model.coefs.numel()
    if isinstance(model,ResidualTS) and isinstance(model.prior,LinearHead):count+=model.prior.coefs.numel()
    return count

@torch.no_grad()
def main():
    configure()
    selection=loadjson(OUT/"screen-selection.json")
    budget=[];sweep=[];timing=[]
    torch.manual_seed(4413)
    for p in sorted(WEIGHTS.glob("*.pt")):
        ck=torch.load(p,map_location="cpu")
        trace=pd.read_csv(TRACES/(p.stem+"-curve.csv"))
        step=pd.read_csv(TRACES/(p.stem+"-loss.csv.gz"))
        model=restore(p)
        fit_windows=int(trace.query("role=='selected_fit_full'").n.iloc[0])
        budget.append(dict(model=p.stem,step=ck["step"],updates=step.step.max(),parameters=parameter_count(model),
             fitted_parameters=sum(v.numel() for v in (model.net.parameters() if isinstance(model,ResidualTS) else model.parameters())),
             source_seconds=trace.seconds.max(),fit_windows=fit_windows,window_exposures=len(step)*min(12,fit_windows),
             final_train_loss=step.loss.tail(25).mean(),median_gradient=step.grad_norm.median()))
    for b in ARMS:
        fit,val=Bank("fit",b),Bank("val",b)
        for p in sorted(WEIGHTS.glob(b+"-*_ts-*-confirm.pt")):
            model=restore(p);seed=int(p.stem.split("-")[2])
            for role,bank in [("fit",fit),("val",val)]:
                ix=stratified(bank,bank.warm,96)
                for s in np.linspace(0,1,11):
                    vals=[]
                    for group in np.array_split(ix,8):
                        args=bank.inputs(group,model.depth);h=args[0]
                        g=torch.Generator(device="cuda").manual_seed(56200+int(group[0])+seed)
                        loss=model.losses(*args,bank.y[group],h.new_full((len(h),),float(s)),*random_pair(h.shape,g))
                        vals.append([float(x) for x in loss])
                    a=np.mean(vals,0)
                    sweep.append(dict(back=b,kind=model.kind,seed=seed,role=role,level=s,history=a[0],future=a[1]))
        net=predictor(b)
        names=["warm","joint",selection.get(b,"joint"),"conv3","joint_ts","clean_ts"]
        # Each timed arm uses its real deployment checkpoint and the same observed window.
        models={}
        for k in sorted(set(names)):
            tag="adam" if k=="conv3" else "confirm"
            checkpoint=WEIGHTS/f"{b}-{k}-42-{tag}.pt"
            if checkpoint.exists():models[k]=restore(checkpoint)
        for k in ("linear_r","spatial_none","spatial_r","spatial_state"):
            models[k]=LinearHead(torch.load(FOLDER/f"{b}-{k}-0-ridge.pt")).cuda().eval()
        for rep,j in enumerate(range(9,18)):
            order=np.random.default_rng(164+rep).permutation(["raw"]+sorted(models))
            for k in order:
                h=val.h[j:j+1]
                torch.cuda.synchronize();mem=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter();raw=net(h);torch.cuda.synchronize();base_ms=(time.perf_counter()-t)*1000
                t=time.perf_counter()
                if k!="raw":
                    model=models[k]
                    _,_,past,mask=val.inputs([j],model.depth)
                    d,_=deployment(model,(h,raw,past,mask),[val.meta[j]],42);pred=raw+d
                torch.cuda.synchronize()
                timing.append(dict(back=b,model=k,rep=rep,native_ms=base_ms,corrector_ms=(time.perf_counter()-t)*1000,
                   extra_bytes=torch.cuda.max_memory_allocated()-mem,
                   corrector_params=parameter_count(models[k]) if k!="raw" else 0,backbone_params=sum(v.numel() for v in net.parameters())))
    pd.DataFrame(budget).to_csv(OUT/"budget.csv",index=False)
    pd.DataFrame(sweep).to_csv(OUT/"noise-levels.csv",index=False)
    pd.DataFrame(timing).to_csv(OUT/"timing.csv",index=False)
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for j,b in enumerate(PRIMARY):
        k=selection[b]
        for a in dict.fromkeys(["scratch","warm",k,"joint_ts","clean_ts"]):
            p=TRACES/f"{b}-{a}-42-confirm-loss.csv.gz"
            if not p.exists():continue
            df=pd.read_csv(p)
            axes[0,j].plot(df.step,df.loss.rolling(40,min_periods=1).mean(),label=a)
            if a.endswith("ts"):
                for col in ("history","future"):axes[1,j].plot(df.step,df[col].rolling(40,min_periods=1).mean(),label=a+" "+col)
        axes[0,j].set_title(b);axes[0,j].set_yscale("log");axes[1,j].set_xlabel("Optimizer update")
    axes[0,0].set_ylabel("Training objective (40-step mean)");axes[1,0].set_ylabel("Diffusion loss components")
    axes[0,0].legend(fontsize=7);axes[1,0].legend(fontsize=7)
    fig.savefig(OUT/"losses.png",dpi=145);plt.close(fig)
if __name__=="__main__":main()
