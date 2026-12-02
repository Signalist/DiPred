"""Can delayed downstream measurements identify signed future inflow errors of the frozen Corrector?"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .latent_error_observer import ridge
from .calibrated_modes import SignedGain,file as gain_file
from .single_diffusion import sample_seed
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure

AGES=(4,10,16,24,36,52,76,104)
ARMS=("boundary","aligned","strip","relabel")
WIDTH=4


def boundary_blocks(v):
    blocks=v[:,:,:,:,:WIDTH].reshape(len(v),2,4,5,32,WIDTH).mean((3,5))
    return (blocks-blocks.mean(2,keepdim=True)).permute(0,3,1,2).flatten(2)


def lifted(x,rows):
    n=len(x)
    recent=x.reshape(n,2,4,5,32,64)
    delta=(recent[:,:,:,3:].mean(3)-recent[:,:,:,:2].mean(3))/3
    flow=x.mean((2,4))*(.02/.003421664)
    grid_y=torch.arange(32,device=x.device)[None,:,None]
    age=x.new_tensor(AGES)[None,None,:]
    fields=[]
    static=[]
    valid=[]
    for j in range(4):
        lag=age-(19-(5*j+2))
        px=1.5+flow[:,0,:,None]*lag
        py=grid_y-flow[:,1,:,None]*lag
        def sample(xx,yy):
            points=torch.stack((2*xx/63-1,2*yy/31-1),-1)
            return F.grid_sample(delta[:,:,j],points,align_corners=True)
        signal=sample(px,py)
        mask=((lag>=0)&(px>=0)&(px<=63)&(py>=0)&(py<=31)).unsqueeze(1)
        fields.append(signal*mask)
        valid.append(mask)
        xpos=torch.linspace(1.5,61.5,len(AGES),device=x.device)[None,None].expand_as(px)
        static.append(sample(xpos,grid_y.expand_as(px)))
    norm=torch.stack(valid).sum(0).clamp_min(1)
    aligned=torch.stack(fields).sum(0)/norm
    strips=torch.stack(static).mean(0)
    broken=[]
    for i,r in enumerate(rows):
        g=torch.Generator().manual_seed(sample_seed(652,r["file"],r["start"],0))
        perm=torch.randperm(len(AGES),generator=g).cuda()
        broken.append(aligned[i].index_select(-1,perm))
    return {k:v.permute(0,2,1,3).flatten(-2) for k,v in
            (("aligned",aligned),("relabel",torch.stack(broken)),("strip",strips))}


class Observer:
    def __init__(self):
        self.gain=SignedGain()
        self.gain.path.native=IssuedDraw(self.gain.path.native.native)
        self.w=torch.load(gain_file("ordered","speed_lead",42),map_location="cuda")["w"]


@torch.inference_mode()
def collect(role,seed):
    data=Episodes("dipred",role)
    if role=="fit":
        rows=[]
        for r in data.rows:
            rng=np.random.default_rng(sample_seed(seed,r["file"],0,0))
            offset=int(rng.integers(80))
            rows.extend(dict(r,start=s) for s in range(offset,r["frames"]-219,80))
    else:rows=data.cases(200,"dev")
    model=Observer()
    out=[]
    for batch in groups(rows,5):
        s=data.load(batch,200)
        x=s[:,:,:20].contiguous()
        safe=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).sqrt().clamp_min(.003)
        lift=lifted(x,batch)
        boundary=boundary_blocks(x)
        speed=x.square().sum(1).mean((1,2,3)).sqrt()
        model.gain.begin(x,200,"ordered",[r["group"] for r in batch] if role=="fit" else None)
        for t in range(0,200,20):
            h=model.gain.path.strong.h
            p,f=model.gain.predict(t,None,"full")
            p=model.gain.release(t,p,f,"speed_lead",model.w,"full")
            if not t:continue
            b=model.gain.path.native.field
            y=s[:,:,20+t:40+t]
            main=torch.cat((boundary,boundary_blocks(h),boundary_blocks(p),boundary_blocks(b-p)),-1)/safe[:,None,None]
            # Age in spatial transit times depends only on measured initial speed.
            age=(t*speed*.02/.215565)[:,None,None]
            decay=1/(1+age)
            meta=torch.cat((torch.ones_like(age),decay,(speed/.2).log()[:,None,None]),-1).expand(-1,32,-1)
            target_blocks=boundary_blocks(y-p)/safe[:,None,None]
            row_mse=(y-p)[:,:,:,:,:WIDTH].square().mean((1,2,4))
            measured_inflow=x[:,0,:,:,:WIDTH].mean((1,3))>0
            for i,r in enumerate(batch):
                out.append(dict(row=r,t=t,main=main[i].cpu(),meta=meta[i].cpu(),decay=decay[i].cpu(),
                                add={k:(v[i]/safe[i]).cpu() for k,v in lift.items()},scale=float(safe[i]),
                                y=target_blocks[i].cpu(),inward=measured_inflow[i].cpu(),row_mse=row_mse[i].cpu(),base=float(row_mse[i].mean())))
    return out


def design(raw,arm):
    m=torch.stack([r["main"] for r in raw]).cuda()
    time=torch.stack([r["meta"] for r in raw]).cuda()
    pieces=[m,time]
    if arm!="boundary":
        add=torch.stack([r["add"][arm] for r in raw]).cuda()
        # Neighboring rows share a learned readout. No global field can be decoded.
        # Replicate the physical edge row when forming the two local differences.
        pad=F.pad(add.transpose(1,2),(2,2),mode="replicate").transpose(1,2)
        grad=.5*(pad[:,4:]-pad[:,:-4])
        age=torch.stack([r["decay"] for r in raw]).cuda()
        pieces.extend((add*age,grad*age))
    return torch.cat(pieces,-1)


def infer(features,coef):
    z=(features@coef).reshape(len(features),32,2,4)
    return (z-z.mean(-1,keepdim=True)).flatten(-2)


def physical_weights(raw):
    counts=pd.Series([r["row"]["re"] for r in raw]).value_counts()
    return torch.tensor([r["scale"]**2/counts[r["row"]["re"]] for r in raw],device="cuda",dtype=torch.float32)


def experiment(seed):
    tic=time.perf_counter()
    src=collect("fit",seed)
    regimes=sorted({s["row"]["re"] for s in src})
    held=set(regimes[1::3])
    train=[s for s in src if s["row"]["re"] not in held]
    cal=[s for s in src if s["row"]["re"] in held]
    dev=collect("dev",seed)
    truth=lambda raw:torch.stack([s["y"] for s in raw]).cuda()
    y,q,z=truth(train),truth(cal),truth(dev)
    w=physical_weights(train)
    wc=physical_weights(cal)[:,None,None]
    sd=torch.tensor([s["scale"] for s in dev],device="cuda")
    out=[]
    weights={}
    for arm in ARMS:
        f=design(train,arm)
        coef=ridge(f.flatten(0,1),y.flatten(0,1),w[:,None].expand(-1,32).reshape(-1),.45)
        check=infer(design(cal,arm),coef)
        # Is there observable signed work outside the training conditions?
        alpha=((check*q*wc).sum()/(check.square()*wc).sum().clamp_min(1e-15)).clamp(0,1)
        weights[arm]=dict(coef=coef.cpu(),held_source_gain=float(alpha))
        pred=infer(design(dev,arm),coef)*alpha
        inward=torch.stack([s["inward"] for s in dev]).cuda()
        row_delta=(2*(pred*z).mean(-1)-pred.square().mean(-1))*sd[:,None].square()
        effort=pred.square().mean((1,2))*sd.square()
        work=(pred*z).mean((1,2))*sd.square()
        for j,r in enumerate(dev):
            row=r["row"]
            out.append(dict(arm=arm,t=r["t"],file=row["file"],condition=row["re"],origin=row["start"],
                            base_edge_mse=r["base"],gain=float(alpha),signed_work=float(work[j]),increment_energy=float(effort[j]),
                            edge_mse=r["base"]+float(effort[j]-2*work[j]),
                            measured_inflow_fraction=float(inward[j].float().mean()),
                            inward_direct_gain=float(row_delta[j,inward[j]].mean()) if inward[j].any() else float("nan"),
                            inward_base_mse=float(r["row_mse"][r["inward"]].mean()) if inward[j].any() else float("nan")))
    f=pd.DataFrame(out)
    f.to_csv(ROOT/"results/matched"/f"inflow_observability_dev_s{seed}.csv.gz",index=False)
    torch.save(dict(weights=weights,ages=AGES,width=WIDTH,source_files=sorted({r["row"]["file"] for r in train}),
                    calibration_files=sorted({r["row"]["file"] for r in cal}),source_regimes=regimes,calibration_regimes=sorted(held),
                    seconds=time.perf_counter()-tic),ROOT/"weights"/f"inflow_observability_s{seed}.pt")
    for lo,hi in [(20,40),(40,80),(20,200),(160,200)]:
        g=f[(f.t>=lo)&(f.t<hi)].groupby(["arm","condition","file"])[["base_edge_mse","edge_mse","gain"]].mean().groupby(["arm","condition"]).mean().groupby("arm").mean()
        print(lo+1,hi,(100*(1-g.edge_mse/g.base_edge_mse)).to_dict(),"source gains",g.gain.to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    configure("cuda")
    experiment(args.seed)
