"""Filter adjacent five-frame trend errors using directly measured sign pairs."""
import argparse

import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .inflow_observability import Observer
from .residual_sign_state import issue
from .single_diffusion import SingleDiffusion
from wake_audit.evaluate import configure


class TrendsDraw(SingleDiffusion):
    def draw(self,h,seeds=None,capture=False):
        self.field,steps=super().draw(h,seeds,capture=True)
        # The network output at label 33 and its final output already exist
        # in the same draw. Their difference is a feature in physical units.
        self.revision=steps[-1]
        return self.field,[]


def trend(v):
    pooled=F.avg_pool2d(v.flatten(1,2),4,4).reshape(len(v),2,4,5,8,16)
    basis=v.new_tensor([-2.,-1.,0.,1.,2.])/(10**.5)
    return (pooled*basis[None,None,None,:,None,None]).sum(3).transpose(1,2)


def category(v):
    threshold=v.abs().flatten(-2).median(-1).values[...,None,None].clamp_min(1e-8)
    return (1+(v>threshold).long()-(v< -threshold).long()).to(torch.uint8)


def context(device):
    # Four within-window positions, two components, four streamwise strips.
    k=torch.arange(4,device=device)[:,None,None,None]
    c=torch.arange(2,device=device)[None,:,None,None]
    x=torch.arange(16,device=device)[None,None,None,:]//4
    return ((k*2+c)*4+x).expand(4,2,8,16)


@torch.inference_mode()
def collect(seed,transport=False):
    ds=Episodes("dipred","fit")
    rows=ds.cases(200,"fit",seed)
    model=Observer()
    model.gain.path.native=TrendsDraw(model.gain.path.native.native)
    out=[]
    for batch in groups(rows,5):
        seq=ds.load(batch,200)
        x=seq[:,:,:20].contiguous()
        unit=(x-x.mean(2,keepdim=True)).square().mean((2,3,4)).sqrt().clamp_min(.001)
        model.gain.begin(x,200,"ordered",[r["group"] for r in batch])
        items=[]
        for t in range(0,200,20):
            p=issue(model,t,None)
            draw=model.gain.path.native
            obs=category(trend(p))*9+category(trend(p-draw.field))*3+category(trend(draw.revision))
            # Future measured velocity enters only here after the forecast was issued.
            err=seq[:,:,t+20:t+40]-p
            q=trend(err)/unit[:,None,:,None,None]
            values=[obs.cpu(),q.cpu(),err.square().mean((1,2,3,4)).cpu()]
            if transport:
                velocity=F.avg_pool3d(p,(5,4,4),stride=(5,4,4)).transpose(1,2)
                # Five time steps in units of one 4x4 patch. Rows point down.
                delta=velocity*p.new_tensor([1.,-1.])[None,None,:,None,None]*(5*.02/(4*.003421664))
                values.append(delta.cpu())
            items.append(values)
        obs,q,mse,*extra=[torch.stack(z,1) for z in zip(*items)]
        for i,row in enumerate(batch):
            out.append((row,obs[i].flatten(0,1),q[i].flatten(0,1),mse[i],unit[i].cpu(),
                        extra[0][i].flatten(0,1) if extra else None))
    return out


def advect(v,delta,direction):
    """Bilinear pullback with zero padding; missing mass is handled by the caller."""
    ny,nx=v.shape[-2:]
    row=torch.linspace(-1,1,ny,device=v.device)[:,None].expand(ny,nx)
    col=torch.linspace(-1,1,nx,device=v.device)[None,:].expand(ny,nx)
    grid=torch.stack((col,row),-1)[None]-direction*delta.permute(0,2,3,1)*v.new_tensor([2/(nx-1),2/(ny-1)])
    return F.grid_sample(v.contiguous(),grid.to(v.dtype),padding_mode="zeros",align_corners=True)


def book(data,with_revision,direction=0):
    # Counts have mean weight one per fitted origin, equal total weight per Re.
    counts=pd.Series([r["re"] for r,*_ in data]).value_counts()
    size=32*27*2*2
    freq=torch.zeros(size,dtype=torch.float64)
    sums=torch.zeros_like(freq)
    ctx=context("cpu").repeat(10,1,1,1)[1:]
    for r,o,e,_,_,flow in data:
        idx=o[1:].long()
        if not with_revision:
            idx=idx//3*3
        child=(e[1:]>0).long()
        w=len(data)/(len(counts)*counts[r["re"]])
        parent=e[:-1]>0
        if direction:
            masses=advect(torch.cat((~parent,parent),1).float(),flow[1:],direction).chunk(2,1)
            for state,mass in enumerate(masses):
                keys=(((ctx*27+idx)*2+state)*2+child).flatten()
                weight=mass.flatten().double()
                freq+=w*torch.bincount(keys,weights=weight,minlength=size)
                sums+=w*torch.bincount(keys,weights=e[1:].flatten()*weight,minlength=size)
        else:
            keys=(((ctx*27+idx)*2+parent.long())*2+child).flatten()
            freq+=w*torch.bincount(keys,minlength=size)
            sums+=w*torch.bincount(keys,weights=e[1:].flatten().double(),minlength=size)
    freq=freq.reshape(32,27,2,2)
    sums=sums.reshape_as(freq)
    # Sixteen pooled-cell equivalents per context/observation/parent,
    # shrunk toward the same observation's source marginal law.
    marginal=freq.sum(2,keepdim=True)
    observed=marginal.sum(-1,keepdim=True)>0
    smooth=16.*marginal/marginal.sum(-1,keepdim=True).clamp_min(1.)
    overall=sums.sum((2,3),keepdim=True)/marginal.sum(-1,keepdim=True).clamp_min(1.)
    count=freq+smooth
    expected=(sums.sum(-1)+16.*overall[...,0].expand(-1,-1,2)*observed[...,0])/count.sum(-1).clamp_min(1e-15)
    density=count/count.sum((1,3),keepdim=True).clamp_min(1e-15)
    prior=freq.sum((1,3))
    prior=prior/prior.sum(-1,keepdim=True).clamp_min(1.)
    return dict(density=density,expected=expected,prior=prior)


def predict(table,obs,err,mse,unit,flow,with_revision,mode,direction,blocks,pair_diagnostics=False):
    out=[]
    previous=first=None
    for t,(o,e) in enumerate(zip(obs,err)):
        ctx=blocks[t%4]
        idx=o.long() if with_revision else o.long()//3*3
        prior=table["prior"][ctx]
        if previous is not None and mode!="current" and (t%4 or mode!="reset_window"):
            carried=first if mode=="initial" and t%4==0 else previous
            if direction:
                field=carried.permute(0,3,1,2).reshape(1,4,8,16)
                pulled=advect(field,flow[t:t+1],direction)[0].reshape(2,2,8,16).permute(0,2,3,1)
                prior=pulled+(1-pulled.sum(-1,keepdim=True)).clamp(0,1)*prior
            else:
                prior=carried
        joint=table["density"][ctx,idx]*prior[...,None]
        den=joint.sum((-1,-2),keepdim=True)
        posterior=joint/den.clamp_min(1e-15)
        previous=torch.where(den.flatten(-2)>0,posterior.sum(-2),table["prior"][ctx])
        if t==3:
            first=previous
        pred=(table["expected"][ctx,idx]*posterior.sum(-1)).sum(-1)
        if t<4:
            continue
        # Uniform 4x4 patches, unit-norm contrast on five frames.
        direct=((2*pred*e-pred.square())*unit[:,None,None].square()).mean()/5
        energy=(pred.square()*unit[:,None,None].square()).mean()/5
        row=dict(t=t*5,direct=float(direct),energy=float(energy),mse=float(mse[t//4]),
                 accuracy=float(((pred>0)==(e>0)).double().mean()))
        if pair_diagnostics:
            real=(e>0).double()
            row["brier"]=float((previous[...,1]-real).square().mean())
            # Score the measured pair after inference. Its past label enters only this statistic.
            source_joint=table["density"][ctx,idx]*table["prior"][ctx].unsqueeze(-1)
            law=source_joint/source_joint.sum((-1,-2),keepdim=True).clamp_min(1e-15)
            pair=2*(err[t-1]>0).long()+real.long()
            marginal=law.sum(-1,keepdim=True)*law.sum(-2,keepdim=True)
            ratio=law.clamp_min(1e-15).log()-marginal.clamp_min(1e-15).log()
            row["pair_log_gain"]=float(ratio.flatten(-2).gather(-1,pair.unsqueeze(-1)).mean())
        out.append(row)
    return out


@torch.inference_mode()
def screen(seed,transport=False):
    data=collect(seed,transport)
    held=set(sorted({r["re"] for r,*_ in data})[1::3])
    train=[row for row in data if row[0]["re"] not in held]
    cal=[row for row in data if row[0]["re"] in held]
    blocks=context("cpu")
    tables={}
    out=[]
    for revision,direction in ([(False,0),(False,1),(False,-1)] if transport else [(False,0),(True,0)]):
        table=book(train,revision,direction)
        key=f"flow_{direction}" if transport else ("revision" if revision else "field")
        tables[key]=table
        for r,obs,err,mse,unit,flow in cal:
            for mode in (("full","reset_window","current") if transport else ("full","reset_window","current","initial")):
                rows=predict(table,obs,err,mse,unit,flow,revision,mode,direction,blocks,pair_diagnostics=not transport)
                for row in rows:
                    row.update(file=r["file"],condition=r["re"],origin=r["start"],mode=mode,revision=revision)
                    if transport:
                        row["direction"]=direction
                out.extend(rows)
    tag="characteristic" if transport else "source"
    weight="characteristic" if transport else "measured"
    torch.save(dict(tables=tables,seed=seed,fit_files=sorted({r["file"] for r,*_ in train}),
                    eval_files=sorted({r["file"] for r,*_ in cal})),
               ROOT/"weights"/f"{weight}_transition_s{seed}.pt")
    df=pd.DataFrame(out)
    df.to_csv(ROOT/"results"/f"measured_transition_{tag}_s{seed}.csv.gz",index=False)
    kind="direction" if transport else "revision"
    file=df.groupby([kind,"mode","condition","file"])[["direct","mse","energy","accuracy"]].mean()
    groups=file.groupby([kind,"mode","condition"]).mean()
    summary=groups.groupby([kind,"mode"]).mean()
    print((100*summary.direct/summary.mse).round(6).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--transport",action="store_true")
    a=p.parse_args()
    configure("cuda")
    screen(a.seed,a.transport)
