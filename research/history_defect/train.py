"""Paired training with the previous direct baselines' exact sampling streams."""
import argparse
import hashlib
import time
import numpy as np
import torch
from research.dy_residual.data import normalization,digest,read_json,save_json
from research.dy_state.common import dataset
from research.residual_mechanism.train import CFG as BASE,DEVICE,setup,sync
from .screen import OUT,HERE
from .model import Response
from .observer import defects

CFG=read_json(HERE/"protocol.json")
PRIOR=HERE.parent/"residual_mechanism/results"


@torch.no_grad()
def prepare(h,b,mode):
    return torch.cat([defects(a.double(),c.double(),mode).to(c) for a,c in zip(h.split(4),b.split(4))])


@torch.no_grad()
def errors(net,data,d):
    h,b,y=data
    sq=[]
    for a,c,t,v in zip(h.split(4),b.split(4),y.split(4),d.split(4)):
        direct,reply=net.components(a,c,v)
        sq.append((t.double()-c.double()-direct-reply).square().mean((2,3,4)))
    return torch.cat(sq).mean(0).tolist()


def run(proto,seed):
    folder=OUT/proto/str(seed)
    folder.mkdir(exist_ok=True,parents=True)
    data=[]; cases=[]
    for role in ("fit","selection"):
        block,rows=dataset(proto,role)
        data.append([v.to(DEVICE) for v in block]);cases.append(rows)
    h,b,y=data[0]
    _,sd=normalization(h.cpu(),y.cpu())
    scale=sd.to(DEVICE)
    idx=np.random.default_rng(seed).integers(len(h),size=(BASE["steps"],BASE["batch"]))
    stream=hashlib.sha256(idx.tobytes()).hexdigest()
    prior=read_json(PRIOR/proto/str(seed)/"training.json")
    assert stream==prior["stream_sha256"]
    np.testing.assert_allclose(scale.flatten().cpu(),prior["train_scale"])
    inputs={}
    tic=time.perf_counter()
    for mode in ("matched","mispaired"):
        inputs[mode]=[prepare(k[0],k[1],mode) for k in data]
    sync()
    receipt=dict(seed=seed,protocol=proto,stream_sha256=stream,features_seconds=time.perf_counter()-tic,
                 fit_scale=sd.flatten().tolist(),v_to_u=float((sd[:,0]/sd[:,1]).square().item()),methods={})
    for arm,(mode,loss,direct) in CFG["arms"].items():
        torch.manual_seed(seed)
        net=Response(mode,direct).to(DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=BASE["lr"],weight_decay=BASE["weight_decay"])
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,BASE["steps"],eta_min=BASE["end_lr"])
        fit,val=inputs[mode]
        history=[]
        def record(j):
            train=errors(net,data[0],fit);valid=errors(net,data[1],val)
            history.append(dict(step=j,fit=train,selection=valid))
            return np.mean(valid)
        record(0)
        best=float("inf");seconds=0.
        for j,ids in enumerate(torch.as_tensor(idx,device=DEVICE),1):
            if j==1 or j-1 in BASE["checkpoints"]:
                sync();tic=time.perf_counter()
            pred,resp=net.components(h[ids],b[ids],fit[ids])
            err=pred+resp-(y[ids]-b[ids])
            if loss=="standard":
                err=err*(scale.min()/scale)
            opt.zero_grad(set_to_none=True)
            (err/BASE["unit"]).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),BASE["grad_clip"])
            opt.step();sched.step()
            if j in BASE["checkpoints"]:
                sync();seconds+=time.perf_counter()-tic
                mse=record(j)
                if mse<best:
                    step,best=j,mse
                    torch.save(net.state_dict(),folder/(arm+".pt"))
        torch.save(net.state_dict(),folder/(arm+"-final.pt"))
        receipt["methods"][arm]=dict(selected=step,mse=best,history=history,seconds=seconds,
            windows=idx.size,steps=len(idx),parameters=sum(p.numel() for p in net.parameters()),
            sha256=digest(folder/(arm+".pt")),final_sha256=digest(folder/(arm+"-final.pt")))
        save_json(folder/"training.json",receipt)
        print(proto,seed,arm,step,best,round(seconds,2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("proto",choices=["cross","same"]);p.add_argument("seed",type=int,choices=CFG["seeds"])
    a=p.parse_args()
    setup()
    run(a.proto,a.seed)
