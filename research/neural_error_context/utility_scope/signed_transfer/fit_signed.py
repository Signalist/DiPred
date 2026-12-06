"""Matched 20-frame point-MSE training on the audited source trajectories."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from direction_data import HERE,CAD,device,load,FIT,VALID,tiles,physical,file_hash
from fit_cadence import Sampler,IDS,aggregate
from probe_signed import parity
from signed_net import ARMS,BASE_ARMS,Innovation,channel_count

TENSORS=("mag","odd","u","unit","y","h","risk")
REGIMES=["role","domain","rate"]
DIRECTION={"history":1,"history_free":1}

def join(packs,roles):
    rows=[a for r in roles for a in packs[r]["meta"]]
    p={k:torch.cat([packs[r][k][:,:2] if k in ("mag","odd","u") else packs[r][k] for r in roles]).cuda()
       for k in TENSORS}
    return p,pd.DataFrame(rows)

def norms(train,rows):
    h=train["risk"].mean((1,2,3)).cpu().numpy()
    scale=rows.assign(H=h).groupby(["domain","rate","file"]).H.mean().groupby(level=[0,1]).mean()
    u=np.array([scale.loc[a,b] for a,b in zip(rows.domain,rows.rate)])
    assert (u>0).all()
    return torch.tensor(u,device="cuda",dtype=torch.float32)

def model_inputs(data,ix,arm):
    d=DIRECTION.get(arm,0)
    x=[data[k][ix,d].float() for k in ("mag","odd","u")]
    return (*x,data["unit"][ix])

@torch.inference_mode()
def validate(net,data,table,base,arm):
    net.eval()
    ms=[]
    for i in range(0,len(table),16):
        sl=slice(i,i+16)
        d=net(*model_inputs(data,sl,arm))
        e=data["h"][sl]+d-data["y"][sl]
        loss=e.square().mean((1,2,3,4))
        ms.append(loss.cpu())
    result=torch.cat(ms).numpy()
    return aggregate(table,result,base),result

def run(out,arms,seed,steps):
    out.mkdir(exist_ok=True,parents=True)
    device()
    torch.backends.cudnn.allow_tf32=True
    packs={r:load(r) for r in FIT+VALID}
    tr,tm=join(packs,FIT)
    va,vm=join(packs,VALID)
    del packs
    assert not set(zip(tm.domain,tm.file))&set(zip(vm.domain,vm.file))
    print("training",len(tm),"validation",len(vm),flush=True)
    w=norms(tr,tm)
    signs=torch.tensor(parity(tm.to_dict("records")),device="cuda")
    h0=va["risk"].mean((1,2,3)).cpu().numpy()
    width=channel_count(tr)
    for a in arms:
        torch.manual_seed(seed)
        gen=Sampler(tm,seed)
        model=Innovation(width,a).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        log=[]
        name=f"{a}_{seed}_{steps}"
        best=float("inf")
        t0=time.monotonic()
        for k in range(steps+1):
            info=dict(update=k)
            if k%150==0 or k==steps:
                value,loss=validate(model,va,vm,h0,a)
                if k==0:
                    max_delta=float(np.max(np.abs(loss-h0)))
                    assert np.allclose(loss,h0,rtol=2e-6,atol=1.e-10),max_delta
                    info["zero_step_rounding"]=max_delta
                info["validation"]=value
                print(name,k,value,round(time.monotonic()-t0,1),flush=True)
                if value<best:
                    best=value
                    torch.save(dict(weight=model.state_dict(),training_role=a,seed=seed,budget=steps,step=k,
                        width=width,score=best,params=sum(p.numel() for p in model.parameters())),out/f"{name}.pt")
                    vm[IDS].assign(mse=loss,H=h0).to_csv(out/f"{name}_windows.csv.gz",index=False)
                    selected=k
            if k<steps:
                model.train()
                ix=gen.draw()
                par=signs[ix,None,None,None,None] if a in ("mispaired","mispaired_free") else None
                delta,lat=model(*model_inputs(tr,ix,a),sign=par,details=True)
                error=(tr["h"][ix]+delta-tr["y"][ix]).square()
                mse=error.mean((1,2,3,4))
                value=(mse/w[ix]).mean()
                opt.zero_grad(set_to_none=True)
                value.backward()
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),3)
                assert torch.isfinite(grad),(a,k,grad.item())
                opt.param_groups[0]["lr"]=.002 if k<2*steps/3 else .0005
                opt.step()
                v=[value,mse.mean(),error[:,:1].mean(),error[:,:5].mean(),error[:,-5:].mean(),
                   delta.square().mean(),lat.square().mean()-lat.mean().square(),grad,
                   model.features[0].weight.grad.norm()]
                info.update(zip(("loss","physical","first","early5","late5","energy","state_variance",
                                 "gradient","body_gradient"),torch.stack(v).tolist()))
            log.append(info)
        rec=pd.DataFrame(log)
        assert rec.loc[1:8,"body_gradient"].max()>0
        rec.to_csv(out/f"{name}_training.csv",index=False)
        (out/f"{name}_identity.json").write_text(json.dumps(dict(code=file_hash(Path(__file__)),
            model_code=file_hash(HERE/"signed_net.py"),fit=len(tm),validation=len(vm),trained=steps,seed=seed,
            selected=selected,head=a,source={r:file_hash(HERE/f"{r}_identity.json") for r in FIT+VALID},
            checkpoint_sha=file_hash(out/f"{name}.pt")),indent=2)+"\n")
    pd.concat([tm,vm]).groupby(["role","domain","rate","file"]).size().rename("windows").to_csv(out/"source_scope.csv")
    
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=BASE_ARMS)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--out",type=Path,default=HERE/"neural")
    a=p.parse_args()
    run(a.out,a.arms,a.seed,a.steps)
