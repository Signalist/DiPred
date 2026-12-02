"""Locate useful measured parent errors on paths that remain inside, or enter, the observed velocity aperture."""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT
from .full_residual_momentum import DT_OVER_DX
from .full_residual_smoother import Bank, MIDDLE, Propagator, coeff, middle
from wake_audit.evaluate import configure


JOBS=(1,4,8)
CLASSES=("initial","upstream","other_edge","zero_support")


def coverage(dataset,metadata):
    # Use only the initial 20 measured native-resolution frames. The archive has no explicit geometry mask.
    batch=[dict(file=r.file,start=r.origin) for r in metadata.itertuples()]
    x=dataset.load(batch,0)
    live=x.ne(0).any(1).any(1)
    return F.avg_pool2d(live[:,None].float(),2)


def support_at(validity,at,norm):
    b,t,h,w,_=at.shape
    grid=(at*norm-1).reshape(b,t*h,w,2)
    return F.grid_sample(validity,grid,align_corners=True,padding_mode="border").reshape(b,t,h,w)


def trace(v,ticks,ratio,validity=None,threshold=.99):
    """Backtrack coarsened cell centers with midpoint velocities to the last observed frame (index 19)."""
    b,_,_,ny,nx=v.shape
    yy,xx=torch.meshgrid(torch.arange(ny,device=v.device),torch.arange(nx,device=v.device),indexing="ij")
    pos=torch.stack((xx,yy),-1).to(v.dtype)[None,None].expand(b,len(ticks),-1,-1,-1).clone()
    which=torch.zeros(pos.shape[:-1],device=v.device,dtype=torch.int8)
    inside_age=torch.zeros_like(which,dtype=torch.int16)
    norm=v.new_tensor([2/(nx-1),2/(ny-1)])
    physical=v.new_tensor([ratio,-ratio])
    def sample(field,at):
        grid=(at*norm-1).reshape(b,len(ticks)*ny,nx,2)
        z=F.grid_sample(field,grid,align_corners=True,mode="bilinear",padding_mode="border")
        return z.reshape(b,2,len(ticks),ny,nx).permute(0,2,3,4,1)*physical
    if validity is not None:
        which.masked_fill_(support_at(validity,pos,norm)<threshold,3)
    for t in range(int(ticks.max()),19,-1):
        live=(which==0)&(ticks[None,:,None,None]>=t)
        mid=pos-.5*sample(v[:,:,t],pos)
        new=pos-sample(.5*(v[:,:,t]+v[:,:,t-1]),mid)
        outside=(new[...,0]<-.5)|(new[...,0]>nx-.5)|(new[...,1]<-.5)|(new[...,1]>ny-.5)
        exit_now=live&outside
        # Classify a corner by the first rectangle edge hit on this last segment.
        displacement=new-pos
        left_fraction=(-.5-pos[...,0])/displacement[...,0].clamp_max(-1e-10)
        yf=torch.where(displacement[...,1]>0,(ny-.5-pos[...,1])/displacement[...,1].clamp_min(1e-10),
                       (-.5-pos[...,1])/displacement[...,1].clamp_max(-1e-10))
        left=(new[...,0]<-.5)&(left_fraction<=yf)
        which=torch.where(exit_now,torch.where(left,1,2).to(which.dtype),which)
        if validity is not None:
            supported=(support_at(validity,mid,norm)>=threshold)&(support_at(validity,new,norm)>=threshold)
            which.masked_fill_(live&~outside&~supported,3)
        inside_age+=live.to(inside_age.dtype)
        pos=torch.where(live[...,None],new,pos)
    return which,inside_age


def audit():
    ticks=torch.tensor([20,24,39],device="cuda")
    v=torch.zeros(1,2,40,16,32,device="cuda")
    _,cols=torch.meshgrid(torch.arange(16,device="cuda"),torch.arange(32,device="cuda"),indexing="ij")
    for speed in (1.,-1.):
        v[:,0]=speed
        m,_=trace(v,ticks,1.)
        x=cols[None]-speed*(ticks-19)[:,None,None]
        truth=torch.where(x<-.5,1,torch.where(x>31.5,2,0))
        assert torch.equal(m[0],truth)
    v.zero_()
    v[:,1]=1
    m,_=trace(v,ticks,1.)
    rows=torch.arange(16,device="cuda")[None,:,None]+(ticks-19)[:,None,None]
    assert torch.equal(m[0],torch.where(rows>15.5,2,0).expand_as(m[0]))
    v.zero_()
    v[:,0]=1
    valid=torch.ones(1,1,16,32,device="cuda")
    valid[:,:,:,6]=0
    m,_=trace(v,ticks,1.,valid)
    assert (m[0,1,:,9]==3).all() and (m[0,0,:,9]==0).all()
    return True


@torch.inference_mode()
def main():
    synthetic=audit()
    bank=Bank()
    source=Episodes("dipred","fit")
    prop=Propagator.__new__(Propagator)
    prop.filters=torch.load(ROOT/"weights/full_residual_smoother_operator.pt",map_location="cuda")
    prop.filters={k:v.double() for k,v in prop.filters.items()}
    ticks=torch.tensor([20*j+k for j in JOBS for k in range(10,20)],device="cuda")
    result=[]
    maxdiff=0.
    for chunk in np.array_split(bank.held.index,32):
        idx=torch.as_tensor(chunk.to_numpy(),device="cuda")
        v=bank.truth[idx].transpose(1,2).flatten(2,3)
        h=bank.issued[idx].transpose(1,2).flatten(2,3)
        fraction=coverage(source,bank.rows.loc[chunk])
        for group,valid,threshold in (("aperture",None,0),("half",fraction,.50),("full",fraction,.99)):
            inferred={name:trace(z,ticks,DT_OVER_DX/2,valid,threshold)[0].unflatten(1,(len(JOBS),10)) for name,z in (("measured",v),("issued",h))}
            for k,j in enumerate(JOBS):
                age=torch.full_like(idx,j)
                parent=(bank.truth[idx,j]-bank.issued[idx,j])[:,:,10:]
                parent=middle((parent-parent.mean(2,keepdim=True)).double())
                _,y=bank.labels(idx,age)
                truth=coeff(parent,10)
                complete=prop.apply(truth,age).double()
                full=(complete*(2*y.double()-complete)).sum(2).mean((1,2,3))/20
                energy=parent.double().square().sum((1,2,3,4))
                agreement=(inferred["measured"][:,k]==inferred["issued"][:,k])
                for origin,fields in inferred.items():
                    m=fields[:,k]
                    summed=torch.zeros_like(complete)
                    credit_sum=torch.zeros_like(full)
                    for code,name in enumerate(CLASSES):
                        mask=m==code
                        part=parent*mask[:,None]
                        action=prop.apply(coeff(part,10),age).double()
                        summed+=action
                        credit=(action*(2*y.double()-complete)).sum(2).mean((1,2,3))/20
                        credit_sum+=credit
                        data=torch.stack((bank.mse[idx,j],full,credit,energy,part.double().square().sum((1,2,3,4)),
                                          mask[...,MIDDLE].double().mean((1,2,3)),agreement[...,MIDDLE].double().mean((1,2,3)),
                                          (parent.double().square()*agreement[:,None]).sum((1,2,3,4))),1)
                        for i,vals in zip(chunk,data.tolist()):
                            result.append(dict(**bank.rows.iloc[i].to_dict(),window=j+1,support=group,flow=origin,region=name,
                                               **dict(zip(("mse","full","credit","energy","part","area","agreement","agree_energy"),vals))))
                    maxdiff=max(maxdiff,float((summed-complete).abs().max()))
                    assert (credit_sum-full).abs().max()<1e-10
    d=pd.DataFrame(result)
    p=ROOT/"results"
    d.to_csv(p/"full_residual_material_origin_records.csv.gz",index=False)
    keys=["support","window","flow","region"]
    cols=["mse","full","credit","energy","part","area","agreement","agree_energy"]
    re=d.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat([re,eq]).reset_index()
    s["credit_pp"]=100*s.credit/s.mse
    s["full_gain_pct"]=100*s.full/s.mse
    s["energy_pct"]=100*s.part/s.energy
    s["energy_agreement_pct"]=100*s.agree_energy/s.energy
    s.to_csv(p/"full_residual_material_origin_summary.csv",index=False)
    (p/"full_residual_material_origin_audit.json").write_text(json.dumps(dict(uniform_flow_checked=synthetic,
         maximum_absolute_response_sum_difference=maxdiff,frame_interval_seconds=.02,coarse_spacing_m=.003421664*2,
         held_files=bank.held.file.nunique(),episodes=len(bank.held)),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and support=="full"')[["window","flow","region","area","energy_pct","credit_pp","energy_agreement_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    main()
