import sys,time,hashlib
import torch
import numpy as np
from .data import CFG,OUT,DEVICE,rows,load,digest,save_json,setup,sync
from .model import ARMS,Corrector,condition


def examples(role):
    parts=[]
    for r in rows(role):
        x,b=load(r)
        zero=torch.zeros_like(b[:1])
        mask=torch.ones(len(b));mask[0]=0
        prev=lambda v:torch.cat([zero,v[:-1]])
        parts.append((*condition(x[:-1],b,prev(x[:-1]),prev(b),prev(x[1:]-b),mask),x[1:]-b))
    return tuple(torch.cat(vals).to(DEVICE) for vals in zip(*parts))


@torch.no_grad()
def loss(net,data):
    inputs=list(zip(*(v.split(12) for v in data)))
    errors=[(net(*x[:-1])-x[-1]).double().square().mean((1,2,3,4)) for x in inputs]
    return torch.cat(errors).mean().item()


def train(seed,arms):
    trainset,valid=[examples(r) for r in ("fit","selection")]
    ids=np.random.default_rng(seed).integers(len(trainset[0]),size=(CFG["offline_steps"],CFG["batch"]))
    folder=OUT/str(seed);folder.mkdir(exist_ok=True)
    for arm in arms:
        torch.manual_seed(seed)
        net=Corrector(arm).to(DEVICE)
        opt=torch.optim.AdamW(net.parameters(),lr=CFG["offline_lr"],weight_decay=.0001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,len(ids),eta_min=CFG["end_lr"])
        trace=[];best=float("inf");elapsed=0.
        for i,batch in enumerate(ids,1):
            if i==1 or i-1 in CFG["checkpoints"]:
                sync();tic=time.perf_counter()
            *args,r=[v[batch] for v in trainset]
            error=(net(*args)-r)/CFG["unit"]
            opt.zero_grad(set_to_none=True);error.square().mean().backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2)
            opt.step();sched.step()
            if i in CFG["checkpoints"]:
                sync();elapsed+=time.perf_counter()-tic
                score=loss(net,valid)
                trace.append(dict(step=i,selection=score,fit_probe=loss(net,[v[::15] for v in trainset])))
                if score<best:
                    best,selected=score,i
                    torch.save(net.state_dict(),folder/(arm+".pt"))
        receipt=dict(seed=seed,arm=arm,history=trace,selected=selected,seconds=elapsed,
                     parameters=sum(p.numel() for p in net.parameters()),backwards=len(ids),exposures=ids.size,
                     cold_exposures=int((trainset[-2][ids.flatten()]==0).sum()),sha256=digest(folder/(arm+".pt")),
                     index_sha256=hashlib.sha256(ids.tobytes()).hexdigest())
        assert receipt["cold_exposures"]>0
        save_json(folder/(arm+".json"),receipt)
        print(seed,arm,selected,best,elapsed,flush=True)


if __name__=="__main__":
    setup();train(int(sys.argv[1]),sys.argv[2:] or ARMS)
