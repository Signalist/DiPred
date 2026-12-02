"""Predict signed regional waves from short spatial views and, offline, from longer true prehistories."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from flow import sha
from .data import Episodes, ROOT
from .full_residual_spatial_response import cosine_basis
from .full_residual_streamwise_regions import REGIONS
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


CHANNELS = 56
FUTURE = ("local20","joint20","local100","joint100")
PAST = ("local20","joint20","down20")
GAPS = (0,10,30,70,110,170)


class StripGrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("vertical",cosine_basis(32,"cpu")[:7].float())
        for name, sl in REGIONS.items():
            self.register_buffer(name,cosine_basis(sl.stop-sl.start,"cpu")[:4].float())

    def encode(self, field):
        parts=[]
        for name, sl in REGIONS.items():
            coeff=self.vertical@field[...,sl].transpose(1,2)@getattr(self,name).T
            parts.append(coeff.flatten(2))
        return torch.stack(parts,2)

    def decode(self, coeffs):
        b,t,_,_=coeffs.shape
        parts=[]
        for i,name in enumerate(REGIONS):
            local=coeffs[:,:,i].reshape(b,t,2,7,4)
            parts.append((self.vertical.T@local@getattr(self,name)).transpose(1,2))
        return torch.cat(parts,-1)


class Bank:
    def __init__(self, data, grid):
        self.rows=data.rows
        self.lengths=np.array([data.arrays[r["file"]].shape[1] for r in self.rows])
        self.values=torch.zeros(len(self.rows),self.lengths.max(),3,CHANNELS,device="cuda")
        for i,r in enumerate(self.rows):
            seq=torch.from_numpy(data.arrays[r["file"]])
            for start in range(0,seq.size(1),128):
                chunk=seq[:,start:start+128].cuda()[None]
                self.values[i,start:start+chunk.size(2)]=grid.encode(chunk)[0]

    def sample(self, ids, starts, gap, task):
        i,x,g=[torch.as_tensor(v,device="cuda",dtype=torch.long) for v in (ids,starts,gap)]
        history=self.values[i[:,None],x[:,None]+torch.arange(-80,20,device="cuda")]
        target_start=x+20+g if task=="future" else x-g-10
        y=self.values[i[:,None],target_start[:,None]+torch.arange(10,device="cuda")]
        return history,y-y.mean(1,keepdim=True)


class RegionalObserver(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("clock",cosine_basis(20,"cpu")[1:7].float())
        self.register_buffer("future_clock",cosine_basis(10,"cpu")[1:].float())
        width=64
        self.encode=nn.Sequential(nn.Linear(8*CHANNELS+2,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
        self.region=nn.Embedding(3,width)
        self.time=nn.Embedding(5,width)
        self.distance=nn.Sequential(nn.Linear(2,width),nn.SiLU(),nn.Linear(width,width))
        self.attention=nn.MultiheadAttention(width,4,batch_first=True)
        self.decode=nn.Sequential(nn.Linear(2*width,width*2),nn.LayerNorm(2*width),nn.SiLU(),
                                  nn.Linear(2*width,9*CHANNELS))

    def forward(self,history,gap,view):
        # One query per target region. The local and downstream controls cannot read any hidden region.
        b,t,_,c=history.shape
        n=5 if view.endswith("100") else 1
        if t < n*20:
            raise ValueError("insufficient measured history for this view")
        blocks=history[:,-n*20:].reshape(b,n,20,3,c).transpose(2,3)
        means=blocks.mean(3)
        recent=means[:,-1:]
        wave=blocks-means[:,:,:,None]
        radius=wave[:,-1:].square().mean((3,4)).clamp_min(1e-5).sqrt()
        speed=recent.square().mean(-1).clamp_min(1e-5).sqrt()
        trends=(self.clock@wave).flatten(3)/radius[...,None]
        geom=(recent/speed[...,None]).expand(-1,n,-1,-1)
        features=torch.cat((trends,(means-recent)/radius[...,None],geom,
                            radius.log().expand(-1,n,-1)[...,None],speed.log().expand(-1,n,-1)[...,None]),-1)
        slots=torch.arange(3,device=history.device)
        tokens=self.encode(features)+self.region(slots)[None,None]+self.time(torch.arange(5-n,5,device=history.device))[None,:,None]
        scaled=gap.float()/20
        clock=self.distance(torch.stack((scaled.log1p(),1/(1+scaled)),-1))
        query=(self.region(slots)[None]+clock[:,None]).expand(b,-1,-1)
        if view.startswith("local"):
            keys=tokens.transpose(1,2).reshape(b*3,n,-1)
            local, _=self.attention(query.reshape(b*3,1,-1),keys,keys,need_weights=False)
            context=local.reshape(b,3,-1)
            size=radius[:,0]
        else:
            source=tokens[:,:,-1:] if view=="down20" else tokens
            keys=source.flatten(1,2)
            context, _=self.attention(query,keys,keys,need_weights=False)
            size=radius[:,:,-1].expand(-1,3) if view=="down20" else radius[:,0]
        out=self.decode(torch.cat((query,context),-1)).reshape(b,3,9,c)
        return ((self.future_clock.T@out)*size[:,:,None,None]).transpose(1,2)


def output_file(task,view,seed):
    return ROOT/"weights"/f"full_residual_strip_{task}_{view}_{seed}.pt"


def split(bank):
    regimes=sorted({r["re"] for r in bank.rows})
    held=set(regimes[2::3])
    return ([i for i,r in enumerate(bank.rows) if r["re"] not in held],
            [i for i,r in enumerate(bank.rows) if r["re"] in held])


@torch.no_grad()
def score(net,bank,ids,task,view,role):
    out=[]
    for i in ids:
        # Common target origins for every input view and gap; the supplied 100-frame segment always ends at the same instant.
        starts=np.linspace(80,bank.lengths[i]-200,16).astype(int)
        for gap in ((0,10,30,70) if task=="past" else GAPS):
            x,y=bank.sample(np.full(len(starts),i),starts,np.full_like(starts,gap),task)
            g=torch.full((len(starts),),gap,device="cuda")
            p=net(x,g,view)
            values=torch.stack([(u.double()*v.double()).mean((1,3)) for u,v in ((y,y),(p,p),(p,y))],-1)
            for start,regions in zip(starts,values.tolist()):
                for region,v in zip(REGIONS,regions):
                    out.append(dict(file=bank.rows[i]["file"],condition=bank.rows[i]["re"],role=role,
                                    origin=start,gap=gap,region=region,power=v[0],pred=v[1],dot=v[2]))
    return pd.DataFrame(out)


def fit(bank,task,view,seed,steps):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed)
    net=RegionalObserver().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0013)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00009)
    train,held=split(bank)
    train=np.asarray(train)
    groups=pd.Series([bank.rows[i]["re"] for i in train])
    prob=1/groups.map(groups.value_counts()).to_numpy()
    prob/=prob.sum()
    output=output_file(task,view,seed)
    resume=output.with_name(output.stem+"_resume.pt")
    config=dict(task=task,view=view,seed=seed,steps=steps,code_sha=sha(Path(__file__)),batch=64,
                train_files=[bank.rows[i]["file"] for i in train],held_files=[bank.rows[i]["file"] for i in held])
    begin,curve=0,[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        net.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        rng.bit_generator.state=ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
        begin,curve=ck["step"],ck["curve"]
    for k in range(begin+1,steps+1):
        ids=rng.choice(train,config["batch"],p=prob)
        gaps=rng.choice(GAPS if task=="future" else (0,10,30,70),len(ids))
        starts=80+(rng.random(len(ids))*(bank.lengths[ids]-200-80+1)).astype(int)
        x,y=bank.sample(ids,starts,gaps,task)
        pred=net(x,torch.as_tensor(gaps,device="cuda"),view)
        # Labels and optimization weights are common across views; these training weights never enter the estimator.
        units=x[:,-20:].var(1,unbiased=False).mean(-1,keepdim=True).clamp_min(.003**2)[:,None]
        loss=((pred-y).square()/units).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3))
        if not np.isfinite(grad):
            raise FloatingPointError((k,grad))
        optimizer.step()
        scheduler.step()
        curve.append((k,float(loss),grad))
        if k%400==0 or k==steps:
            atomic_save(dict(config=config,model=net.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                             rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                             step=k,curve=curve),resume)
    atomic_save(dict(config=config,model=net.state_dict()),output)
    d=pd.concat([score(net,bank,idx,task,view,role) for idx,role in ((train,"fit"),(held,"held"))],ignore_index=True)
    d.to_csv(ROOT/"results"/(output.stem+"_source.csv.gz"),index=False)
    pd.DataFrame(curve,columns=["step","loss","grad"]).to_csv(ROOT/"results"/(output.stem+"_training.csv"),index=False)
    eq=d.query('role=="held" and gap==10').groupby(["region","condition","file"])[["dot","pred","power"]].mean()
    eq=eq.groupby(["region","condition"]).mean().groupby("region").mean()
    print(seed,task,view,"held ten-frame gap", (100*(2*eq["dot"]-eq["pred"])/eq["power"]).round(2).to_dict(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    parser.add_argument("--steps",type=int,default=800)
    args=parser.parse_args()
    configure("cuda")
    bank=Bank(Episodes("dipred","fit"),StripGrid().cuda())
    for seed in args.seeds:
        for task,views in (("future",FUTURE),("past",PAST)):
            for view in views:
                fit(bank,task,view,seed,args.steps)
