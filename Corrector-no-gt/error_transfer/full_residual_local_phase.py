"""Learn local signed evolution of spatial quadrature responses from measured source velocities."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from flow import sha
from .data import Episodes, ROOT
from .full_residual_smoother_data import pool
from .full_residual_spatial_response import cosine_basis
from .full_residual_train import atomic_save
from wake_audit.evaluate import configure


GAPS=(0,3,5,10,20,30,50,70,110,170)
PACKETS=6
OSCILLATORS=3
INPUTS=10


class Packets:
    def __init__(self,device="cuda"):
        x=torch.arange(-4,5,dtype=torch.float64,device=device)
        yy,xx=torch.meshgrid(x,x,indexing="ij")
        weights=[]
        # Each quadrature pair is the rotated gradient of a compact scalar spatial wave.
        envelope=(torch.cos(xx*torch.pi/8).clamp_min(0)*torch.cos(yy*torch.pi/8).clamp_min(0)).square()
        for wavelength in (5.,9.):
            for angle in (0.,math.pi/4,-math.pi/4):
                phase=(xx*math.cos(angle)+yy*math.sin(angle))*(2*math.pi/wavelength)
                pair=[]
                for factor in (phase.cos(),phase.sin()):
                    psi=envelope*factor
                    dx=(psi.roll(-1,1)-psi.roll(1,1))*.5
                    dr=(psi.roll(-1,0)-psi.roll(1,0))*.5
                    pair.append(torch.stack((dr,dx)))  # y increases opposite to row in physical space.
                pair=torch.stack(pair)
                weights.extend(pair/pair.square().sum((1,2,3),keepdim=True).sqrt())
        filters=torch.stack(weights)
        eye=torch.eye(1024,device=device,dtype=torch.float64).reshape(-1,2,16,32)
        response=F.conv2d(eye,filters,stride=2)
        self.shape=(PACKETS,2,*response.shape[-2:])
        self.read=response.flatten(1).T.contiguous()
        gram=self.read@self.read.T
        self.inverse=torch.linalg.solve(gram+.035*torch.eye(len(gram),device=device,dtype=gram.dtype),self.read)

    def encode(self,v):
        z=v.transpose(1,2).flatten(2).double()@self.read.T
        return z.unflatten(-1,self.shape).float()

    def decode(self,q):
        z=q.flatten(2).double()@self.inverse
        return z.unflatten(-1,(2,16,32)).transpose(1,2).float()


class Data:
    def __init__(self,basis,data):
        self.rows=data.rows
        self.lengths=np.array([data.arrays[r["file"]].shape[1] for r in self.rows])
        self.values=torch.zeros(len(self.rows),int(max(self.lengths)),*basis.shape,device="cuda")
        for i,row in enumerate(self.rows):
            v=torch.from_numpy(data.arrays[row["file"]]).cuda()
            for lo in range(0,v.size(1),128):
                a=basis.encode(pool(v[None,:,lo:lo+128]))[0]
                self.values[i,lo:lo+len(a)]=a
        held=sorted({r["re"] for r in self.rows})[2::3]
        self.train=np.array([i for i,r in enumerate(self.rows) if r["re"] not in held])
        self.held=np.array([i for i,r in enumerate(self.rows) if r["re"] in held])

    def sample(self,idx,start,gap):
        idx,start,gap=[torch.as_tensor(v,device="cuda",dtype=torch.long) for v in (idx,start,gap)]
        x=self.values[idx[:,None],start[:,None]+torch.arange(20,device="cuda")]
        y=self.values[idx[:,None],(start+20+gap)[:,None]+torch.arange(10,device="cuda")]
        return x,y-y.mean(1,keepdim=True)


def complex_field(z):
    return torch.complex(z[:,:,:,0],z[:,:,:,1])


def shift(z,offset):
    return z.index_select(-1,(torch.arange(z.size(-1),device=z.device)+offset).clamp(0,z.size(-1)-1))


class LocalPhase(nn.Module):
    def __init__(self,view):
        super().__init__()
        self.view=view
        self.register_buffer("clock",cosine_basis(20,"cpu")[1:5].float()/20**.5)
        width=64
        self.encoder=nn.Sequential(nn.Conv2d(11*PACKETS+2,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU(),
                                   nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU())
        self.output=nn.Conv2d(width,PACKETS*OSCILLATORS*(2*INPUTS+2),1)
        nn.init.normal_(self.output.weight,std=.009)
        nn.init.zeros_(self.output.bias)

    def forward(self,x,gap,perm=None):
        if self.view=="shuffled":
            order=perm[:,:,None,None,None,None].expand_as(x)
            x=x.gather(1,order)
        z=complex_field(x)
        mean=z.mean(1,keepdim=True)
        z=z-mean
        power=z.abs().square().mean(1)
        rms=power.mean((1,2,3)).clamp_min(2e-6).sqrt()
        unit=power.clamp_min(1e-7).sqrt()
        normalized=z/unit[:,None]
        lags=[(normalized[:,d:]*normalized[:,:-d].conj()).mean(1) for d in (1,3,6)]
        upstream=shift(normalized,-1)
        cross=(normalized*upstream.conj()).mean(1)
        factors=[unit.log(),(unit/rms[:,None,None,None]).log(),torch.log1p(mean[:,0].abs()/.02),
                 *[a for v in lags for a in (v.real,v.imag)],cross.real,cross.imag]
        ny,nx=z.shape[-2:]
        ones=torch.ones_like(unit[:,:1])
        geometry=[ones*torch.linspace(-1,1,ny,device=x.device)[None,None,:,None],
                  ones*torch.linspace(-1,1,nx,device=x.device)[None,None,None,:]]
        context=self.encoder(torch.cat(factors+geometry,1))
        params=self.output(context).reshape(len(x),PACKETS,OSCILLATORS,2*INPUTS+2,ny,nx)
        weights=torch.complex(params[:,:,:,:INPUTS],params[:,:,:,INPUTS:2*INPUTS])
        flat=z.permute(0,2,3,4,1)
        moment=(flat.real@self.clock.T+1j*(flat.imag@self.clock.T)).permute(0,1,4,2,3)
        terms=torch.cat((moment,shift(moment[:,:,:3],-1),shift(moment[:,:,:3],1)),2)
        amplitude=(weights*terms[:,:,None]).sum(3)
        frequency=torch.atan2(lags[0].imag,lags[0].real.clamp_min(.05))[:,:,None]
        offsets=x.new_tensor([-.25,0.,.25])[None,None,:,None,None]
        frequency=frequency+offsets+.30*params[:,:,:,2*INPUTS].tanh()
        decay=.002+.12*params[:,:,:,2*INPUTS+1].sigmoid()
        t=(gap[:,None]+torch.arange(1,11,device=x.device)[None])[:,:,None,None,None,None]
        field=(amplitude[:,None]*torch.exp(t*(-decay[:,None]+1j*frequency[:,None]))).sum(3)
        q=torch.stack((field.real,field.imag),3)
        return q-q.mean(1,keepdim=True)


def path(view,seed):
    return ROOT/"weights"/f"full_residual_local_phase_{view}_{seed}.pt"


@torch.inference_mode()
def evaluate(net,bank):
    rows=[]
    for role,ids in (("fit",bank.train),("held",bank.held)):
        for i in ids:
            starts=np.linspace(0,bank.lengths[i]-200,18).astype(int)
            for gap in (0,5,10,30,70,170):
                x,y=bank.sample(np.full_like(starts,i),starts,np.full_like(starts,gap))
                order=np.stack([np.random.default_rng(int(231+i*1100+s)).permutation(20) for s in starts])
                pred=net(x,torch.full((len(x),),gap,device="cuda"),torch.tensor(order,device="cuda"))
                vals=torch.stack([a.double().flatten(1).mean(1) for a in (y.square(),(y-pred).square(),y*pred,pred.square())],1)
                for t,v in zip(starts,vals.tolist()):
                    r=bank.rows[i]
                    rows.append(dict(file=r["file"],condition=r["re"],role=role,origin=t,gap=gap,
                                     **dict(zip(("power","mse","dot","pred_power"),v))))
    return pd.DataFrame(rows)


def fit(bank,view,seed,steps):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net=LocalPhase(view).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.0002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    config=dict(steps=steps,view=view,seed=seed,code=sha(Path(__file__)),batch=40,
                train=[bank.rows[i]["file"] for i in bank.train],held=[bank.rows[i]["file"] for i in bank.held])
    dest=path(view,seed)
    resume=dest.with_name(dest.stem+"_resume.pt")
    start=0
    curve=[]
    if resume.exists():
        ck=torch.load(resume,map_location="cpu")
        assert ck["config"]==config
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["schedule"])
        rng.bit_generator.state=ck["numpy"]
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state_all(ck["cuda"])
        start,curve=ck["step"],ck["curve"]
    re=np.array([bank.rows[i]["re"] for i in bank.train])
    prob=np.array([1/sum(re==k) for k in re])
    for k in range(start+1,steps+1):
        ids=rng.choice(bank.train,config["batch"],p=prob/prob.sum())
        gaps=rng.choice(GAPS,len(ids),p=[.15,.10,.14,.20,.10,.10,.05,.08,.04,.04])
        starts=(rng.random(len(ids))*(bank.lengths[ids]-30-gaps+1)).astype(int)
        perm=rng.random((len(ids),20)).argsort(1)
        x,y=bank.sample(ids,starts,gaps)
        pred=net(x,torch.tensor(gaps,device="cuda"),torch.tensor(perm,device="cuda"))
        units=(x-x.mean(1,keepdim=True)).square().flatten(1).mean(1).clamp_min(.002**2)
        loss=((y-pred).square().flatten(1).mean(1)/units).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3))
        if not np.isfinite(grad):
            raise FloatingPointError((k,grad))
        opt.step()
        sched.step()
        curve.append((k,float(loss.detach()),grad))
        if k%300==0 or k==steps:
            atomic_save(dict(config=config,step=k,model=net.state_dict(),optimizer=opt.state_dict(),schedule=sched.state_dict(),
                curve=curve,numpy=rng.bit_generator.state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),resume)
    atomic_save(dict(config=config,model=net.state_dict()),dest)
    scores=evaluate(net,bank)
    scores.to_csv(ROOT/"results"/(dest.stem+"_records.csv.gz"),index=False)
    pd.DataFrame(curve,columns=["step","loss","grad"]).to_csv(ROOT/"results"/(dest.stem+"_curve.csv"),index=False)
    eq=scores.query('role=="held"').groupby(["gap","condition","file"])[["power","mse"]].mean()
    eq=eq.groupby(["gap","condition"]).mean().groupby("gap").mean()
    print(view,seed,"held physical skill",(100*(1-eq.mse/eq.power)).round(2).to_dict(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    p.add_argument("--steps",type=int,default=1200)
    args=p.parse_args()
    configure("cuda")
    bank=Data(Packets(),Episodes("dipred","fit"))
    for seed in args.seeds:
        for view in ("ordered","shuffled"):
            fit(bank,view,seed,args.steps)
