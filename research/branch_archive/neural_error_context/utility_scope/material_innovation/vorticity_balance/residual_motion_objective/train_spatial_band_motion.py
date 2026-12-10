"""Matched low-band and full-grid neural decoders on the same wide forecast."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from fit_cylinder_state import schedule
from joint_lead_model import JointHead
from kinematics_data import digest
from motion_controls import SEEDS
from objective_joint_lead import COEFFICIENT, OUT as PRIOR
from physical_metrics import rows
from run_innovations import read_json, write
from sequence_model import UNIT, low, synthesize
from train_joint_lead import JointPanel, OUT as UNIFORM, STEPS
from train_lead_transition import Issued, PREVIOUS_STACK
from train_prefix import COMPRESS, configure
from train_residual_motion import HERE

OUT=HERE/"band_runs"
ARMS=("low_only","full","full_proxy","full_shift")


def haar(x):
    a,b,c,d=[x[...,i::2,j::2] for i,j in ((0,0),(0,1),(1,0),(1,1))]
    return .5*torch.stack((a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d),dim=2)


def reconstruct(x):
    n,c,_,t,h,w=x.shape
    grid=haar_transform(x)
    block=grid.permute(0,3,1,2,4,5).reshape(n*t,4*c,h,w)
    return F.pixel_shuffle(block,2).reshape(n,t,c,2*h,2*w).transpose(1,2)


def haar_transform(x):
    a,b,c,d=x.unbind(2)
    return .5*torch.stack((a+b+c+d,a-b+c-d,a+b-c-d,a-b-c+d),2)


def edge_features(base,native,history,observed):
    n=haar(native)[:,:,1:]
    h=haar(history)[:,:,1:]
    w=haar(base)[:,:,1:]
    delta=haar(observed[:,:,-1:]-observed[:,:,-2:-1])[:,:,1:].expand_as(w)
    common=torch.cat((w.flatten(1,2),h.flatten(1,2),delta.flatten(1,2)),1)
    return (common/UNIT).asinh(),(n.flatten(1,2)/UNIT).asinh(),(h.flatten(1,2)/UNIT).asinh()


class BandHead(JointHead):
    def __init__(self,width=12):
        super().__init__()
        self.query[0]=nn.Conv2d(58,width,3,padding=1)
        self.output=nn.Conv3d(width,16,1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self,q,tokens,base,direction,arm):
        n,s,c,h,w=tokens.shape
        q=self.query(q.transpose(1,2).reshape(n*20,-1,h,w))
        k=self.encoder(tokens.reshape(n*s,c,h,w)).reshape(n,s,self.width,h,w)
        logits=torch.einsum("btchw,bkchw->btkhw",q.reshape(n,20,self.width,h,w),k)/math.sqrt(self.width)
        context=torch.einsum("btkhw,bkchw->btchw",logits.softmax(2),k)
        field=self.mix(torch.cat((q,context.reshape(n*20,self.width,h,w)),1))
        latent=field.reshape(n,20,self.width,h,w).transpose(1,2)
        latent=latent+F.silu(self.time(latent))
        u,v=self.output(latent).chunk(2,dim=1)
        gain=(1.5*self.log_weight(latent).tanh()).exp()
        bands=haar_transform((u+gain*v).unflatten(1,(2,4))*UNIT)
        delta=synthesize(bands[:,:,0]) if arm=="low_only" else reconstruct(bands)
        unit=synthesize(low(direction))
        axes=(1,3,4)
        coeff=(delta*unit).sum(axes,keepdim=True)/unit.square().sum(axes,keepdim=True).clamp_min(1e-12)
        return base+delta-coeff*unit,latent,gain


class BandPanel(JointPanel):
    @torch.no_grad()
    def prepare(self,frozen):
        super().prepare(frozen)
        self.common,self.native_detail,self.history_detail=edge_features(self.base,self.b,self.h,self.x)

    def predict(self,model,arm,i):
        detail=self.history_detail[i] if arm=="full_proxy" else self.native_detail[i]
        if arm=="full_shift":
            detail=detail.roll(11,dims=-1)
        q=torch.cat((self.proxy[i],self.common[i],detail),1)
        return model(q,self.tokens[i],self.base[i],self.history[i],arm)


def band_rows(meta,point,truth,arm):
    from run_innovations import KEYS
    e=point-truth
    q=haar(e)
    lag1=haar(e[:,:,1:]-e[:,:,:-1])
    lag4=haar(e[:,:,4:]-e[:,:,:-4])
    rec=[]
    for lag,field in ((0,q),(1,lag1),(4,lag4)):
        mse=field.square().mean((1,4,5))*.25
        val=mse.cpu().numpy()
        for j in range(field.shape[3]):
            z=val[:,:,j]
            rec.append(meta[list(KEYS)].assign(arm=arm,lead=j+lag+1,lag=lag,
                       low=z[:,0],horizontal=z[:,1],vertical=z[:,2],diagonal=z[:,3]))
    return pd.concat(rec,ignore_index=True)


def fit_arm(seed,arm,fit,held,draws,scale,first,root):
    p=root/arm
    p.mkdir(exist_ok=True)
    done=p/"receipt.json"
    if done.exists():
        stamp=read_json(done)
        assert all(digest(p/k)==v for k,v in stamp["products"].items())
        return
    torch.manual_seed(seed)
    m=BandHead().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    start=perf_counter()
    trace,validation,scales,products=[],[],[],{}
    for step,ix in enumerate(draws,1):
        opt.zero_grad(set_to_none=True)
        value,z,gain=fit.predict(m,arm,ix)
        if step==1:
            assert torch.equal(value,fit.base[ix])
        mse=(value-fit.truth[ix]).square().mean((1,3,4))
        main=(mse.mean(1)/scale[ix]).mean()
        first_loss=COEFFICIENT*(mse[:,0]/first[ix]).mean()
        loss=main+first_loss
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        q=m.query[0].weight.grad.norm()
        h=m.log_weight.weight.grad.norm()
        if step==4:
            assert min(q.item(),h.item())>0
        opt.step()
        with torch.no_grad():
            metrics=torch.stack((loss,main,first_loss,mse.mean(),mse[:,0].mean(),mse[:,-5:].mean(),
                                 (value-fit.base[ix]).square().mean(),z.var(),gain.var(),gn,q,h)).cpu().tolist()
        assert np.isfinite(metrics).all()
        trace.append((step,*metrics))
        if step in STEPS:
            p_hat=held.issue(m.eval(),arm)
            validation.extend(dict(a,checkpoint=step) for a in rows(held.meta,arm,p_hat,held.truth,held.base))
            scales.append(band_rows(held.idx,p_hat,held.truth,arm).assign(checkpoint=step))
            w=p/f"step{step}.pt"
            torch.save(m.state_dict(),w)
            products[w.name]=digest(w)
            m.train()
            print(seed,arm,step,"fit MSE",f"{metrics[3]:.8f}","seconds",round(perf_counter()-start,2),flush=True)
    cols=("step","loss","whole_weighted","boundary_weighted","mse","first","late5","energy",
          "latent_variance","weight_variance","gradient","query_gradient","weight_gradient")
    pd.DataFrame(trace,columns=cols).to_csv(p/"train.csv",index=False)
    pd.DataFrame(validation).to_csv(p/"physical_leads.csv.gz",index=False,compression=COMPRESS)
    pd.concat(scales,ignore_index=True).to_csv(p/"bands.csv.gz",index=False,compression=COMPRESS)
    products.update({k:digest(p/k) for k in ("train.csv","physical_leads.csv.gz","bands.csv.gz")})
    write(done,dict(model="BandHead",arm=arm,seed=seed,parameters=sum(v.numel() for v in m.parameters()),
                    updates=len(draws),products=products,zero_delta_at_initialization=True,
                    independent_confirmation_opened=0,new_native_denoises=0))


def main(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    old=PRIOR/str(seed)
    p=read_json(old/"lock.json")
    assert digest(old/"lock.json")==read_json(old/"freeze.json")["lock"]
    whole=read_json(UNIFORM/str(seed)/"lock.json")["scales"]
    frozen=Issued(seed)
    fit,held=[BandPanel(p,seed) for p in ("fit","source_held")]
    for piece in (fit,held):
        piece.prepare(frozen)
        piece.target()
    def as_scale(vals):
        return fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in vals.items()}).to_numpy())
    draws=schedule(fit.idx,seed,STEPS[-1])
    source=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert digest(source)==p["draws"] and [v for b in draws for v in b.tolist()]==pd.read_csv(source).position.tolist()
    lock=root/"lock.json"
    proofs=dict(code=digest(Path(__file__)),protocol=digest(HERE/"BAND_CONTROL.md"),
                previous_source=digest(old/"freeze.json"),draws=digest(source),new_native_denoises=0,
                independent_confirmation_opened=0)
    if lock.exists():
        assert read_json(lock)==proofs
    else:
        write(lock,proofs)
    for method in ARMS:
        fit_arm(seed,method,fit,held,draws,as_scale(whole),as_scale(p["source_first"]),root)
    write(root/"freeze.json",dict(seed=seed,lock=digest(lock),checkpoint=600,
          models={k:digest(root/k/"receipt.json") for k in ARMS},new_native_denoises=0,independent_confirmation_opened=0))


def restore(seed,arms=ARMS):
    folder=OUT/str(seed)
    f=read_json(folder/"freeze.json")
    assert f["lock"]==digest(folder/"lock.json")
    out={}
    for arm in arms:
        p=folder/arm
        r=p/"receipt.json"
        w=p/"step600.pt"
        assert digest(r)==f["models"][arm] and digest(w)==read_json(r)["products"][w.name]
        m=BandHead().cuda().eval()
        m.load_state_dict(torch.load(w,map_location="cpu",weights_only=True))
        out[arm]=m
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(p.parse_args().seed)
