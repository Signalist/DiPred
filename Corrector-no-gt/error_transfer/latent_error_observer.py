"""Screen observability of signed post-Corrector error states using a single denoiser bottleneck."""
import argparse
import time

import pandas as pd
import torch
import torch.nn.functional as F

from .calibrated_modes import SignedGain,file as gain_file
from .data import Episodes, ROOT, groups
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure

RANK=12
EXTRA=32


def blocks(v):
    cells=F.avg_pool3d(v,(5,2,2),(5,2,2))
    cells=cells-cells.mean(2,keepdim=True)
    return cells.transpose(1,2).flatten(2)


class Bottleneck:
    def __init__(self):
        self.path=SignedGain()
        raw=self.path.path.native.native
        self.path.path.native=IssuedDraw(raw)
        self.weights=torch.load(gain_file("ordered","speed_lead",42),map_location="cuda")["w"]
        self.mid=raw.net.net.mid

    def begin(self,x,exclude=None):
        self.path.begin(x,200,"ordered",exclude)
        self.x=x

    def issue(self,t):
        h=self.path.path.strong.h
        seen=[]
        def read(module,args,out):
            # Each call is one denoising step at 176x8x16, not a physical frame.
            seen.append(F.adaptive_avg_pool2d(out,(2,4)).flatten(1))
        hook=self.mid.register_forward_hook(read)
        try:p,f=self.path.predict(t,None,"full")
        finally:hook.remove()
        p=self.path.release(t,p,f,"speed_lead",self.weights,"full")
        b=self.path.path.native.field
        if len(seen)!=4:raise ValueError("unexpected native-call count")
        hidden=torch.cat((seen[0],seen[-1]-seen[0]),-1)
        pooled=torch.cat([F.adaptive_avg_pool3d(a,(4,2,4)).flatten(1) for a in (self.x,h,b,p)],-1)
        return p,b,h,hidden,pooled


@torch.inference_mode()
def collect(role,seed):
    data=Episodes("dipred",role)
    rows=data.cases(200,role,seed)
    if role=="fit":
        files={}
        for row in rows:files.setdefault(row["file"],[]).append(row)
        rows=[r for v in files.values() for r in v[::2]]
    model=Bottleneck()
    collected=[]
    for batch in groups(rows,4):
        seq=data.load(batch,200)
        x=seq[:,:,:20].contiguous()
        model.begin(x,[r["group"] for r in batch] if role=="fit" else None)
        scale=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).sqrt().clamp_min(.003)
        speed=x.square().sum(1).mean((1,2,3)).sqrt()
        prefix=blocks(x)/scale[:,None,None]
        history=[]
        for t in range(0,200,20):
            p,b,h,mid,field=model.issue(t)
            y=seq[:,:,20+t:40+t]
            denom=scale[:,None,None]
            waves=[blocks(a)/denom for a in (h,p,b-p)]
            history.append(dict(y=blocks(y-p)/denom,past=waves[0],issued=waves[1],gap=waves[2],
                                field=field,mid=mid,mse=(y-p).square().mean((1,2,3,4))))
        raw={key:torch.stack([j[key] for j in history],1).cpu() for key in history[0]}
        for i,row in enumerate(batch):
            collected.append(dict(row=row,scale=scale[i].cpu(),speed=speed[i].cpu(),prefix=prefix[i].cpu(),
                                  **{name:a[i] for name,a in raw.items()}))
    return collected


def ridge(x,y,w,amount=.15):
    gram=(x.T*w)@x
    diag=gram.diagonal()
    penalty=amount*diag+.004*diag.mean()+1.e-7
    return torch.linalg.solve(gram+torch.diag(penalty),(x.T*w)@y)


def make_basis(data):
    z=torch.stack([a["y"] for a in data]).flatten(0,2).cuda()
    torch.manual_seed(317)
    _,_,u=torch.pca_lowrank(z,q=RANK+8,center=False,niter=3)
    return u[:,:RANK].contiguous()


def matrix(a,k):
    return torch.stack([row[k] for row in a]).cuda()


def prepare(data,basis,projections):
    y=matrix(data,"y")@basis
    main=[matrix(data,k)@basis for k in ("past","issued","gap")]
    initial=(matrix(data,"prefix")@basis)[:,None].expand(-1,y.size(1),-1,-1)
    main.append(initial)
    n,t,j,_=y.shape
    speed=matrix(data,"speed").clamp_min(.001)
    nodes=torch.eye(4,device=y.device)[None,None].expand(n,t,-1,-1)
    age=torch.arange(t,device=y.device)*20.
    lead=(age/(80+age))[None,:,None,None].expand(n,t,j,1)
    level=(speed/.2).log().clamp(-2,2)[:,None,None,None].expand(n,t,j,1)
    main.extend((nodes,lead,level,level*lead))
    z={}
    for kind in ("field","mid"):
        raw=matrix(data,kind)
        if kind not in projections:
            gen=torch.Generator(device="cuda").manual_seed(341)
            rand=torch.randn(raw.size(-1),EXTRA,device="cuda",generator=gen)
            proj=torch.linalg.qr(rand,mode="reduced")[0]
            value=raw@proj
            projections[kind]=(proj,value.mean((0,1)),value.std((0,1)).clamp_min(.001))
        proj,mu,sd=projections[kind]
        value=((raw@proj-mu)/sd).clamp(-5,5)
        val=value[:,:,None].expand(-1,-1,j,-1)
        # Fixed signed lead basis allows a window-level observation to drive
        # four different physical increments, with identical readout capacity.
        ramp=y.new_tensor([-1.,-1/3,1/3,1.])[None,None,:,None]
        z[kind]=torch.cat((*main,val,val*ramp),-1).flatten(1,2)
    return y.flatten(1,2),z


def transitions(y,weight):
    matrices=[]
    for boundary in (False,True):
        idx=torch.arange(1,y.size(1),device=y.device)
        idx=idx[(idx%4==0)==boundary]
        x=y.index_select(1,idx-1)
        target=y.index_select(1,idx)
        w=weight[:,None].expand(-1,len(idx)).flatten()
        a=ridge(x.flatten(0,1),target.flatten(0,1),w)
        a=a/(torch.linalg.matrix_norm(a,ord=2)/.94).clamp_min(1.)
        matrices.append(a)
    return matrices


def rollout(x,y,a,b,arm,oracle):
    last=y[:,0]*0
    old=[]
    all_states=[]
    for j in range(y.size(1)):
        before=last
        if j and oracle:before=y[:,j-1]
        if arm=="independent" or (j%4==0 and arm=="reset"):before=torch.zeros_like(before)
        incoming=before@a[int(j%4==0)]
        old.append(incoming)
        state=x[:,j]@b+incoming
        all_states.append(state)
        last=state
        if j%4==3 and not oracle:last=state-torch.stack(all_states[-4:],1).mean(1)
    return torch.stack(all_states,1),torch.stack(old,1)


def train(x,y,weights,a,arm):
    n,t=y.shape[:2]
    weight=weights[:,None].expand(-1,t).flatten()
    b=y.new_zeros(x.size(-1),RANK)
    for stage in range(3):
        _,past=rollout(x,y,a,b,arm,oracle=(stage==0))
        b=ridge(x.flatten(0,1),(y-past).flatten(0,1),weight)
    return b


def probe(seed):
    tic=time.perf_counter()
    source=collect("fit",seed)
    basis=make_basis(source)
    projection={}
    y,features=prepare(source,basis,projection)
    counts=pd.Series([r["row"]["re"] for r in source]).value_counts().to_dict()
    weight=y.new_tensor([1/counts[r["row"]["re"]] for r in source])
    a=transitions(y,weight)
    coef={}
    for kind in features:
        for arm in ("ordered","reset","independent"):
            coef[kind,arm]=train(features[kind],y,weight,a,arm)
    names=sorted({r["row"]["file"] for r in source})
    del source,y,features
    dev=collect("dev",seed)
    if set(names)&{v["row"]["file"] for v in dev}:raise ValueError("overlap")
    y,features=prepare(dev,basis,projection)
    y=y.reshape(len(dev),10,4,RANK)
    mse=matrix(dev,"mse")
    scale=matrix(dev,"scale")[:,None]**2/(2*16*32)
    out=[]
    for (kind,arm),b in coef.items():
        for oracle in ((False,True) if arm=="ordered" else (False,)):
            full,_=rollout(features[kind],y.flatten(1,2),a,b,arm,oracle)
            codes=full.reshape_as(y)
            codes=codes-codes.mean(2,keepdim=True)
            codes[:,0]=0.
            energy=codes.square().sum(-1).mean(2)*scale
            work=(codes*y).sum(-1).mean(2)*scale
            cur=mse+energy-2*work
            for i,record in enumerate(dev):
                r=record["row"]
                for t in (0,20,40,60,80,100,120,140,160,180):
                    j=t//20
                    out.append(dict(file=r["file"],origin=r["start"],condition=r["re"],t=t,input=kind,
                                    arm=arm,offline_previous_truth=oracle,base_mse=float(mse[i,j]),mse=float(cur[i,j]),
                                    signed_work=float(work[i,j]),increment_energy=float(energy[i,j])))
    pd.DataFrame(out).to_csv(ROOT/"results/matched"/f"latent_error_observer_dev_s{seed}.csv.gz",index=False)
    torch.save(dict(basis=basis.cpu(),transition=[v.cpu() for v in a],coeff={k:v.cpu() for k,v in coef.items()},
                    projection={k:[a.cpu() for a in v] for k,v in projection.items()},source_files=names,seconds=time.perf_counter()-tic,
                    target="four signed five-frame remaining-error averages after removing window mean; 2x2 spatial cells"),
               ROOT/"weights"/f"latent_error_observer_s{seed}.pt")
    sums=pd.DataFrame(out).query("t>0").groupby(["input","arm","offline_previous_truth","condition","file"])[["mse","base_mse"]].mean()
    avg=sums.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
    print((100*(1-avg.mse/avg.base_mse)).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    configure("cuda")
    probe(args.seed)
