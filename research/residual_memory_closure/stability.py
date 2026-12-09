"""Paired finite-time responses of the entire physical/latent rollout, on held-out source files."""
import argparse
import pandas as pd
import torch
import torch.nn.functional as F
from research.temporal_residual.evaluation import origins,load_block
from .common import OUT,job,SEEDS,ck_name
from .deploy import Predictor

def rms(x):
    return x.square().flatten(1).mean(1).sqrt()

def perturb(h,kind):
    g=torch.Generator(device=h.device).manual_seed(12371)
    noise=torch.randn(h.shape,generator=g,device=h.device)
    if kind=="smooth":
        noise=F.avg_pool2d(noise.flatten(1,2),7,stride=1,padding=3).reshape_as(noise)
    if kind=="temporal":noise=torch.cat([h[:,:,1:2]-h[:,:,:1],h[:,:,1:]-h[:,:,:-1]],2)
    return noise/rms(noise).clamp_min(1e-12).view(-1,1,1,1,1)

@torch.inference_mode()
def run(name,seed,role):
    if role=="fit":
        first={m["file"]:m for m in reversed(origins(role))}
        ids=[first[k] for k in sorted(first)[::9]][:5]
    else:ids=origins(role)[::2]
    h=load_block(ids,0);rows=[]
    with job(f"G-{role}-{name}-{seed}",name,"stability",dict(seed=seed,role=role,eps=[2e-5,2e-4],directions=["white","smooth","temporal","latent"]),90) as stat:
        base=Predictor("unobserved",name,seed);base.trace=True
        if base.head is not None:base.head.record_fields=True
        base.reset(h);nom=[];states=[];diagnostics=[];conditionals=[]
        for j in range(9):
            nom.append(base.issue());states.append(base.z)
            diagnostics.append({k:v.cpu().tolist() for k,v in base.diag.items()});conditionals.append(base.conditional)
        ys=[load_block(ids,j+1) for j in range(9)]
        
        for d in ["white","smooth","temporal"]+(["latent"] if base.head is not None and base.head.persistent else []):
            for eps in (2e-5,2e-4):
                base.reset(h if d=="latent" else h+eps*perturb(h,d))
                for j,original in enumerate(nom):
                    p=base.issue()
                    if d=="latent" and j==0:
                        z=base.z;g=torch.Generator(device=z.device).manual_seed(177)
                        v=torch.randn(z.shape,device=z.device,generator=g)
                        base.z=z+eps*v/rms(v).view(-1,1,1,1)
                    gain=rms(p-original)/eps
                    state_gain=rms(base.z-states[j])/eps if states[j] is not None else torch.zeros_like(gain)
                    e=original-ys[j];dyn=e-e.mean(2,keepdim=True)
                    ratio=rms(original-original.mean(2,keepdim=True)).square()/rms(ys[j]-ys[j].mean(2,keepdim=True)).square().clamp_min(1e-16)
                    for k,m in enumerate(ids):
                        rows.append(dict(file=m["file"],start=m["start"],block=j+1,direction=d,eps=eps,physical_gain=float(gain[k]),latent_gain=float(state_gain[k]),
                            mse=float(e[k].square().mean()),dynamic=float(dyn[k].square().mean()),power_ratio=float(ratio[k]),conditional_mse=float((conditionals[j][k]-ys[j][k]).square().mean()),
                            **{key:values[k] for key,values in diagnostics[j].items()}))
        dest=OUT/f"response-{role}-{name}-{seed}.csv"
        pd.DataFrame(rows).to_csv(dest,index=False);stat.update(result=dest.name,calls=base.native.calls)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--role",default="validation",choices=["fit","validation","calibration"]);ap.add_argument("--kinds",nargs="+",default=["REF","RESET","CARRY","OPEN","DAMP"]);ap.add_argument("--seeds",nargs="+",type=int,default=[337]);a=ap.parse_args()
    for seed in a.seeds:
        for k in a.kinds:run(k if k=="REF" else ck_name("unobserved",k,seed,32),seed,a.role)

