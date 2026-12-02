"""Inject estimated inflow residuals each window and carry them into the measured interior."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .aperture_transport import Aperture
from .data import Episodes, ROOT, groups
from .inflow_observability import WIDTH, boundary_blocks, infer
from .metrics import record
from .probability_transport import wave
from .refinement_response import seeds_for
from wake_audit.evaluate import configure

MODES=("transport","edge_only","reset","permute","once")


def filename(mode,seed):
    return ROOT/"weights"/f"boundary_messages_{mode}_s{seed}.pt"


class BoundaryMessages(Aperture):
    def __init__(self,mode,seed):
        super().__init__(mode)
        model=torch.load(ROOT/"weights"/f"inflow_observability_s{seed}.pt",map_location="cuda")
        self.rule=model["weights"]["boundary"]
        self.reserved=set(model["calibration_regimes"])

    def begin(self,x,horizon,excluded=None):
        self.path.begin(x,horizon,"ordered",excluded)
        self.x=x
        self.reference_flow=x.mean(2)
        self.safe=wave(x).square().mean((1,2,3,4)).sqrt().clamp_min(.003)
        self.speed=x.square().sum(1).mean((1,2,3)).sqrt()
        self.boundary=boundary_blocks(x)
        self.state=torch.zeros_like(x[:,:,0])
        self.known=torch.zeros_like(x[:,:1,0])
        # An incoming boundary condition is physically applicable only where
        # the observed edge velocity points into this measurement rectangle.
        incoming=x[:,0,:,:,:WIDTH].mean((1,3))>0
        self.edge=F.pad(incoming[:,None,:,None].expand(-1,-1,-1,WIDTH),(0,64-WIDTH)).to(x.dtype)

    def emission(self,h,b,p,t):
        main=torch.cat((self.boundary,boundary_blocks(h),boundary_blocks(p),boundary_blocks(b-p)),-1)/self.safe[:,None,None]
        age=(t*self.speed*.02/.215565)[:,None,None]
        meta=torch.cat((torch.ones_like(age),1/(1+age),(self.speed/.2).log()[:,None,None]),-1).expand(-1,32,-1)
        f=torch.cat((main,meta),-1)
        values=infer(f,self.rule["coef"]).reshape(len(h),32,2,4).permute(0,2,3,1)
        if self.mode=="permute":values=values[:,:,[2,0,3,1]]
        values=values*self.safe[:,None,None,None]*self.rule["held_source_gain"]
        return values.repeat_interleave(5,2)

    def step(self,t,w,seeds=None):
        old=self.path.path.strong
        h=old.h
        base,fields=self.path.predict(t,seeds,"full")
        p=self.path.release(t,base,fields,"speed_lead",self.weights,"full")
        if not t:return p,p,None
        b=self.path.path.native.field
        emission=self.emission(h,b,p,t)
        before=.5*(self.reference_flow+h.mean(2))
        grid,inside=self.trace(before,1)
        coords=grid[:,0]
        valid=inside[:,:,0]
        if self.mode=="reset":self.state=self.state*0;self.known=self.known*0
        edge=self.edge if self.mode!="once" or t==20 else self.edge*0
        states=[]
        support=[]
        for j in range(20):
            if self.mode=="edge_only":
                new=torch.zeros_like(self.state)
                count=torch.zeros_like(self.known)
            else:
                moved=F.grid_sample(torch.cat((self.state,self.known),1),coords,align_corners=True)
                new=moved[:,:2]*valid
                count=moved[:,2:]*valid
            self.state=(1-edge)*new+edge*emission[:,:,j,:,None]
            self.known=(1-edge)*count+edge
            states.append(self.state)
            support.append(self.known)
        seq=torch.stack(states,2)
        mask=torch.stack(support,2)
        dc=(seq*mask).sum(2,keepdim=True)/mask.sum(2,keepdim=True).clamp_min(1.e-14)
        signed=(seq-dc)*mask
        # Split injected boundary and interior transfer explicitly. A better
        # boundary estimate alone cannot establish a propagation benefit.
        border=self.edge[:,:,None]
        f=torch.stack((signed*border,signed*(1-border)),-1)
        delta=torch.zeros_like(p) if w is None else torch.einsum("bctyxk,ck->bctyx",f,w)
        v=(p+delta).contiguous()
        old.h=v
        return v,p,f


@torch.inference_mode()
def run(task,mode,seed,horizon,noise):
    fitting=task=="fit"
    data=Episodes("dipred","fit" if fitting else "dev")
    observations=BoundaryMessages(mode,seed)
    if fitting:
        rows=[dict(r,start=s) for r in data.rows if r["re"] in observations.reserved
              for s in range(0,r["frames"]-horizon-19,40)]
    else:rows=data.cases(horizon,"dev")
    counts=pd.Series([r["re"] for r in rows]).value_counts().to_dict()
    w=None if fitting else torch.load(filename(mode,seed),map_location="cuda")["w"]
    start=time.perf_counter()
    for ep in range(2 if fitting else 1):
        xx=torch.zeros(2,2,device="cuda",dtype=torch.float64)
        xy=torch.zeros_like(xx)
        out=[]
        for batch in groups(rows,5):
            s=data.load(batch,horizon)
            x=s[:,:,:20].contiguous()
            observations.begin(x,horizon,[r["group"] for r in batch] if fitting else None)
            weight=x.new_tensor([1/counts[r["re"]] for r in batch])
            for t in range(0,horizon,20):
                v,p,f=observations.step(t,w,seeds_for(batch,noise,t))
                y=s[:,:,20+t:40+t]
                if fitting and t:
                    xx+=torch.einsum("bck,b->ck",f.square().mean((2,3,4)),weight)
                    xy+=torch.einsum("bck,b->ck",(f*(y-p).unsqueeze(-1)).mean((2,3,4)),weight)
                if not fitting:
                    record(out,"single_diffusion",seed,"dev",mode,batch,t,v,y)
                    for i,row in enumerate(out[-len(batch):]):
                        d=v[i]-p[i]
                        direct=2*d*(y[i]-p[i])-d.square()
                        row.update(signed_work=float((d*(y[i]-p[i])).mean()),increment_energy=float(d.square().mean()),
                                   edge_direct=float(direct[:,:,:,:WIDTH].mean()),interior_direct=float(direct[:,:,:,WIDTH:].mean()))
        if fitting:
            w=(xy/(1.18*xx+.003*xx.mean()+1.e-16)).float().clamp(-1.5,1.5)
            torch.save(dict(w=w.cpu(),mode=mode,seed=seed,epochs=ep+1,calibration_files=sorted({r["file"] for r in rows}),
                            seconds=time.perf_counter()-start),filename(mode,seed))
        else:
            f=pd.DataFrame(out)
            noise_id="zero" if noise is None else str(noise)
            dest=ROOT/"results/matched"/f"boundary_messages_dev_{horizon}_{mode}_s{seed}_{noise_id}.csv.gz"
            f.to_csv(dest,index=False)
            f["direct"]=2*f.signed_work-f.increment_energy
            a=f[(f.t>=20)&(f.t<200)].groupby(["condition","file"])[["mse","direct","edge_direct","interior_direct"]].mean().groupby("condition").mean().mean()
            print("boundary transfer",mode,seed,a.to_dict(),"gains",w.tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("fit","score"))
    p.add_argument("--mode",choices=MODES,default="transport")
    p.add_argument("--horizon",type=int,default=200)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--noise-seed",type=int)
    args=p.parse_args()
    configure("cuda")
    run(args.task,args.mode,args.seed,args.horizon,args.noise_seed)
