"""Replay matched seed 42 with the original implementation, scoring interval and 2x budget."""
import json
import pandas as pd
import torch
from research.solver_features import train as prior
from research.solver_features.core import OUT as OLD,gram,solve,configure
from pathlib import Path
OUT=Path(__file__).resolve().parent/"results"/"extension"
OUT.mkdir(exist_ok=True,parents=True)
cfg=json.loads((OUT.parent.parent/"config.json").read_text())

def run():
    validate=prior.validate
    diag=[]
    @torch.no_grad()
    def measure(net,pool,unit):
        loss=validate(net,pool,unit)
        vals=[]
        for file,x,y in pool:
            phi=net(x).double();w=net.w0.double()
            g,c=gram(phi,y.double()/unit)
            spec=torch.linalg.eigvalsh(g)
            heads=[w]
            for j in range(1,len(x)):
                a=slice(max(0,j-4),j)
                heads.append(solve(g[a].mean(0),c[a].mean(0),w,.1))
            delta=(phi@(torch.stack(heads)-w))*unit
            e=y-phi@w*unit
            vals.append(dict(file=file,norm=float(phi.square().sum(-1).mean().sqrt()),
                ev_min=float(spec[:,0].mean()),ev_max=float(spec[:,-1].mean()),
                ridge_over_avg_ev=float(.1/spec.mean()),effective_dim=float((spec/(spec+.1)).sum(1).mean()),
                A=float((2*e*delta).mean()),Q=float(delta.square().mean()),mse=float((e-delta).square().mean()),
                eigenspectrum=" ".join(map(str,spec.mean(0).tolist()))))
        diag.extend(vals)
        return loss
    prior.OUT=OUT;prior.CFG=dict(prior.CFG,seeds=[42],steps=1600);prior.validate=measure
    prior.run("dipred")
    d=pd.DataFrame(diag);stamps=[1]+list(range(100,1601,100))
    d["kind"]=[s for s in ["B","C"] for _ in range(len(stamps)*10)]
    d["step"]=[k for _ in range(2) for k in stamps for _ in range(10)]
    d.to_csv(OUT/"spectrum.csv",index=False)
    verify()

def verify():
    for k in ["B","C"]:
        name=f"train-dipred-{k}-42.csv"
        a=pd.read_csv(OUT/name);b=pd.read_csv(OLD/name)
        err=(a.val.iloc[:800]-b.val).abs().max()
        print(k,"max physical MSE replay difference",err)
        assert err<1e-9
    print("original validation checkpoints through step 800 verified")

if __name__=="__main__":
    import sys
    configure()
    verify() if "--verify" in sys.argv else run()
