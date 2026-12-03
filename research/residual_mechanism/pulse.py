"""Post-hoc causal diagnostic: apply the learned first update once, then only DiPred."""
import argparse
import numpy as np
import pandas as pd
import torch
from .train import CFG,DEVICE,OUT,model,setup
from .frame import FrameCorrector,raw_block
from .long_data import load
from .long_score import measured
from .score import Writer
from research.structured_residual.core import Native


@torch.no_grad()
def run():
    native=Native(device=DEVICE)
    for role in ("selection","assessment"):
        (h,b,y),cases=load(role)
        one=raw_block(role)
        writer=Writer(OUT/("pulse-"+role+".csv.gz"))
        for seed in CFG["seeds"]:
            for kind,stride in (("SimpleRes",20),("Tangent",20),("FrameDirect",1)):
                if stride==20:
                    net=model(kind)
                    weights=OUT/"long"/str(seed)/("closed_"+kind+"-physical.pt")
                else:
                    net=FrameCorrector(kind,native.mean,native.std).to(DEVICE)
                    weights=OUT/"frame"/str(seed)/(kind+".pt")
                net.load_state_dict(torch.load(weights,map_location=DEVICE))
                for i in range(0,len(h),12):
                    s=slice(i,i+12)
                    ctx=h[s].to(DEVICE)
                    first=b[s,:,:20].to(DEVICE)
                    ref=(b if stride==20 else one)[s].to(DEVICE)
                    outputs=[]
                    for j in range(200//stride):
                        raw=first if j==0 else native(ctx)
                        if stride==20:
                            state=raw+net(ctx,raw) if j==0 else raw
                            ctx=state
                        else:
                            state=raw[:,:,:1]
                            if j==0:
                                state=state+net(state[:,:,0]).unsqueeze(2)
                            ctx=torch.cat((ctx[:,:,1:],state),2)
                        outputs.append(state)
                    issued=torch.cat(outputs,2).double()
                    error=y[s].to(DEVICE).double()-ref.double()
                    writer.add(kind,seed,cases[s],measured(error,issued-ref.double()))
        writer.close()
        a=pd.read_csv(OUT/("pulse-"+role+".csv.gz"))
        a["net"]=a.before-a.mse
        a.groupby(["arm","lead"])[["before","mse","direction","energy","net"]].mean().to_csv(
                OUT/("pulse-"+role+"-leads.csv"))
        print("first-update-only",role,len(a),"channel/lead scores",flush=True)


def intervals():
    rows=[]
    for role in ("selection","assessment"):
        raw=pd.read_csv(OUT/("pulse-"+role+".csv.gz"))
        for arm,g in raw.groupby("arm"):
            files=g.groupby("file")[["before","mse"]].mean().to_numpy()
            idx=np.random.default_rng(CFG["bootstrap"]["seed"]).integers(len(files),size=(5000,len(files)))
            boot=files[idx].mean(1)
            rates=100*(1-boot[:,1]/boot[:,0])
            before,after=files.mean(0)
            rows.append(dict(role=role,arm=arm,files=len(files),wins=(files[:,1]<files[:,0]).sum(),
                             mse=after,gain=100*(1-after/before),lo=np.quantile(rates,.025),hi=np.quantile(rates,.975)))
    pd.DataFrame(rows).to_csv(OUT/"pulse-paired.csv",index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--summarize",action="store_true")
    args=p.parse_args()
    setup()
    if not args.summarize:
        run()
    intervals()
