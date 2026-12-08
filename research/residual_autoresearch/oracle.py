"""OFFLINE ONLY. Real residual states can enter this evaluator, never deployment."""
import argparse
import pandas as pd
import torch
from research.temporal_residual.data import simple
from .record import OUT,MODELS,SEEDS,experiment
from .state_train import dataset
from .state import State,KINDS

@torch.inference_mode()
def diagnose(role,seed,steps,kinds):
    data=dataset(role,simple(SEEDS[seed]));u,e,meta=data
    for kind in kinds:
        path=MODELS/f"{kind}-{seed}-{steps}.pt"
        net=State(kind).cuda();net.load_state_dict(torch.load(path)["model"]);net.eval()
        dest=OUT/"oracle"/f"OFFLINE-{role}-{kind}-{seed}-{steps}.csv.gz"
        if dest.exists():continue
        with experiment(f"OR-{role}-{kind}-{seed}-{steps}",path.stem,"Separate initialization, transitions, perturbation and repeated measurement",dict(seed=seed,role=role,refresh=[0,20,4,1],start_weights=path.name)) as stat:
            rows=[]
            for i in range(0,len(u),6):
                x,t=u[i:i+6],e[i:i+6];ctx,ini=net.prepare(x)
                gen=torch.Generator(device="cuda").manual_seed(30000+i)
                eps=torch.randn(t[:,:,0].shape,generator=gen,device="cuda")
                eps=eps/eps.square().mean((1,2,3),keepdim=True).sqrt()*.001
                for period in (0,20,4,1):
                    p=ini[:,0] if period==0 else t[:,:,0]
                    delta=p+eps
                    for j in range(20):
                        if j:
                            if period and (j-1)%period==0: p=t[:,:,j-1]
                            last=ini[:,j-1] if net.mode=="direct" else p
                            p=net.advance(ctx[:,j],last)
                            # Free finite-time Jacobian around the original legal initialization.
                            if period==0:
                                delta=net.advance(ctx[:,j],ini[:,j-1] if net.mode=="direct" else delta)
                        err=(p-t[:,:,j]).square().mean((1,2,3))*.02**2
                        ref=t[:,:,j].square().mean((1,2,3))*.02**2
                        amp=(p-delta).square().mean((1,2,3)).sqrt()/.001 if period==0 else torch.zeros_like(err)
                        for m,loss,base,g in zip(meta[i:i+6],err.tolist(),ref.tolist(),amp.tolist()):
                            rows.append((m["file"],m["start"],j+1,period,loss,base,g if period==0 else None))
            pd.DataFrame(rows,columns="file start lead refresh mse simple_mse perturbation_gain".split()).to_csv(dest,index=False)
            stat["result"]=str(dest.relative_to(OUT))

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("role");ap.add_argument("--steps",type=int,default=400);ap.add_argument("--seed",type=int,default=271);ap.add_argument("--kinds",nargs="+",default=list(KINDS));a=ap.parse_args()
    if a.role not in ("validation","calibration"):
        from .lock import verify
        lock=verify()
        if a.role not in lock["config"]["historical_confirmation"] or a.steps!=1000 or a.seed not in SEEDS:
            raise ValueError("Unregistered oracle panel or weights")
        for kind in a.kinds:
            if kind not in KINDS:raise ValueError(kind)
    diagnose(a.role,a.seed,a.steps,a.kinds)
