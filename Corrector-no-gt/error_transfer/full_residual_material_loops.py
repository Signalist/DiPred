"""Test whether circulation of backtracked interior loops supplies an additional signed velocity correction."""
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT
from .full_residual_material_origin import coverage,support_at
from .full_residual_momentum import DT_OVER_DX
from .full_residual_smoother import Bank
from wake_audit.evaluate import configure


WINDOWS=(2,5,9)
CUES=("issued","native","initial_mean","stationary","carried","loop","production","measured")
ARMS={"current":[0,1,2],"stationary":[0,1,2,3],"carried":[0,1,2,3,4],
      "loop":[0,1,2,3,4,5],"production":[0,1,2,3,4,5,6],"measured":[0,1,2,3,4,5,6,7]}


class Rings:
    def __init__(self,device="cuda",vertices=16):
        rows,cols=torch.meshgrid(torch.arange(3,14,2,device=device),torch.arange(3,30,3,device=device),indexing="ij")
        centers=torch.stack((cols.flatten(),rows.flatten()),1)
        angle=torch.arange(vertices,device=device,dtype=torch.float64)*(2*torch.pi/vertices)
        shape=2*torch.stack((angle.cos(),angle.sin()),1)
        self.xy=(centers[:,None]+shape[None]).float()
        self.length=float((shape-shape.roll(1,0)).norm(dim=-1).sum())
        self.unit=self.xy.new_tensor([2/31,2/15])
        # Fixed loops lead to a fixed linear map on the 16 x 32 coarse velocity field.
        eye=torch.eye(2*16*32,device=device,dtype=torch.float64).reshape(-1,2,16,32)
        xy=self.xy[None,None].double().expand(len(eye),1,-1,-1,-1)
        c=self.circulation(eye,xy,xy)[:,0].T.contiguous()
        gram=c@c.T
        self.forward=c
        self.inverse=torch.linalg.solve(gram+.08*gram.diagonal().diag(),c)

    def sample(self,v,xy):
        b,t,r,k,_=xy.shape
        grid=(xy*self.unit.to(xy.dtype)-1).reshape(b,t*r,k,2)
        values=F.grid_sample(v,grid,align_corners=True,padding_mode="border")
        return values.reshape(b,v.size(1),t,r,k).permute(0,2,3,4,1)

    def circulation(self,v,positions,curve):
        vel=self.sample(v,positions)
        tangent=(curve.roll(-1,-2)-curve.roll(1,-2))*.5
        return ((vel[...,0]*tangent[...,0]-vel[...,1]*tangent[...,1]).sum(-1)/self.length)

    def backtrack(self,path,ticks,ratio=DT_OVER_DX/2,validity=None):
        xy=self.xy[None,None].expand(len(path),len(ticks),-1,-1,-1).clone()
        valid=torch.ones(xy.shape[:-1],device=path.device,dtype=torch.bool)
        factor=xy.new_tensor([ratio,-ratio])
        endpoints={}
        if validity is not None:
            valid &= support_at(validity,xy,self.unit)>=.99
        for t in range(int(ticks.max()),14,-1):
            active=(ticks>=t)[None,:,None,None]
            mid=xy-.5*self.sample(path[:,:,t],xy)*factor
            old=xy-self.sample(.5*(path[:,:,t]+path[:,:,t-1]),mid)*factor
            within=(old[...,0]>=-.5)&(old[...,0]<=31.5)&(old[...,1]>=-.5)&(old[...,1]<=15.5)
            if validity is not None:
                within &= (support_at(validity,mid,self.unit)>=.99)&(support_at(validity,old,self.unit)>=.99)
            valid=valid&(~active|within)
            xy=torch.where((active&valid)[...,None],old,xy)
            if t in (20,15):
                # Record node spacing separately from aperture coverage; stretched curves need more samples.
                spacing=(xy-xy.roll(-1,-2)).norm(dim=-1).amax(-1)
                endpoints[t-1]=(xy.clone(),valid.all(-1),spacing)
        return endpoints

    def fixed(self,v):
        return v.transpose(1,2).flatten(2).double()@self.forward.T

    def reconstruct(self,a):
        return (a@self.inverse).unflatten(-1,(2,16,32))


def audit():
    rings=Rings(vertices=24)
    row,col=torch.meshgrid(torch.arange(16,device="cuda"),torch.arange(32,device="cuda"),indexing="ij")
    u=.32*(row-7.5)
    v=.025*(col-15.5)
    field=torch.stack((u,v))[None].float()
    vel=field[:,:,None].expand(-1,-1,70,-1,-1)
    ticks=torch.tensor([24,30,39,54],device="cuda")
    ends=rings.backtrack(vel,ticks,ratio=.2)
    pos,valid,spacing=ends[19]
    stationary=rings.xy[None,None].expand_as(pos)
    actual=rings.circulation(field,stationary,stationary)
    material=rings.circulation(field,pos,pos)
    carried=rings.circulation(field,pos,stationary)
    keep=valid&(spacing<2)&(pos[...,0].amin(-1)>=0)&(pos[...,0].amax(-1)<=31)&(pos[...,1].amin(-1)>=0)&(pos[...,1].amax(-1)<=15)
    assert keep.any()
    err=lambda z:float(((z[keep]-actual[keep]).square().mean()/actual[keep].square().mean())**.5)
    a,b=err(material),err(carried)
    z=rings.fixed(field[:,:,None])[:,0]
    forward_error=float((z-actual[:,0]).abs().max())
    assert a<.01 and b>2*a and forward_error<2e-6,(a,b,forward_error)
    return dict(affine_flow_relative_rms=a,carried_velocity_relative_rms=b,fixed_matrix_max_error=forward_error)


def measures(rings,bank,idx,flow,reference,validity):
    dev="cuda"
    ticks=torch.tensor([20*j+k for j in WINDOWS for k in range(20)],device=dev)
    truth=bank.truth[idx].transpose(1,2).flatten(2,3)
    issued=bank.issued[idx].transpose(1,2).flatten(2,3)
    init=issued[:,:,:20]
    paths=rings.backtrack(issued if flow=="issued" else truth,ticks,validity=validity)
    xy,inside,spacing=paths[19]
    older,old_inside,old_spacing=paths[14]
    static=rings.xy[None,None].expand_as(xy)
    circ=rings.circulation(init[:,:,-1],xy,xy).double()
    past=rings.circulation(init[:,:,14],older,older).double()
    carried=rings.circulation(init[:,:,-1],xy,static).double()
    stationary=rings.circulation(init[:,:,-1],static,static).double()
    mean=rings.circulation(init.mean(2),static,static).double()
    # Node spacing threshold is in coarse cells; no measured future enters the issued-path mask.
    valid=inside&(spacing<=2)
    valid_old=old_inside&(old_spacing<=2)
    records=[]
    for k,j in enumerate(WINDOWS):
        ix=slice(20*k,20*k+20)
        keep=valid[:,ix]
        p=bank.issued[idx,j]
        target=bank.truth[idx,j]-p
        b=bank.raw[idx,j]
        pc,bc,yc=[rings.fixed(v) for v in (p,b,bank.truth[idx,j])]
        vals=(pc,bc,mean[:,ix],keep*(stationary[:,ix]-pc),keep*(carried[:,ix]-pc),
              keep*(circ[:,ix]-pc),(keep&valid_old[:,ix])*(circ[:,ix]-past[:,ix]),
              keep*(yc-pc))
        fields=torch.stack([rings.reconstruct(a) for a in vals]+[target.transpose(1,2).double()],1)
        scalars=torch.stack((keep.double().mean((1,2)),inside[:,ix].double().mean((1,2)),
                             ((circ[:,ix]-yc).square()*keep).mean((1,2)),((pc-yc).square()*keep).mean((1,2)),
                             ((carried[:,ix]-yc).square()*keep).mean((1,2))),1)
        for kind,z in (("full",fields),("wave",fields-fields.mean(2,keepdim=True))):
            flat=z.flatten(2)
            g=flat@flat.transpose(1,2)/flat.size(2)
            for i,m,extra in zip(idx.cpu().tolist(),g.cpu().numpy(),scalars.tolist()):
                row=dict(**bank.rows.iloc[i].to_dict(),window=j,flow=flow,component=kind,role=reference,
                         mse=float(bank.mse[i,j-1]),**dict(zip(("support","inside","circ_error","issued_error","carried_error"),extra)))
                for a in range(len(m)):
                    for b in range(a,len(m)):
                        row[f"g{a}{b}"]=m[a,b]
                records.append(row)
    return records


def evaluate(d):
    scores=[]
    fitted={}
    n=len(CUES)+1
    for key,part in d.groupby(["origin_seed","window","flow","component"]):
        gram=np.empty((len(part),n,n))
        for i in range(n):
            for j in range(i,n):
                gram[:,i,j]=gram[:,j,i]=part[f"g{i}{j}"]
        fit=part.role=="fit"
        train=part[fit]
        q=1/(train.groupby("condition").file.transform("nunique")*train.groupby("file").file.transform("size"))
        stat=np.average(gram[fit],axis=0,weights=q)
        for arm,idx in ARMS.items():
            g=stat[np.ix_(idx,idx)]
            scale=g.diagonal().clip(min=1e-24)**.5
            # Near-collinear circulation features are projected using one common relative singular-value cutoff.
            inv=np.linalg.pinv(g/scale[:,None]/scale[None,:],rcond=1e-6)/scale[:,None]/scale[None,:]
            w=inv@stat[idx,-1]
            fitted[(*key,arm)]=w
            gains=2*(gram[:,idx,-1]@w)-np.einsum("i,nij,j->n",w,gram[:,idx][:,:,idx],w)
            scores.append(part[["origin_seed","window","flow","component","role","file","condition","origin","mse","support","inside",
                                "circ_error","issued_error","carried_error"]].assign(arm=arm,gain=gains))
    torch.save(fitted,ROOT/"weights/full_residual_material_loops.pt")
    z=pd.concat(scores,ignore_index=True)
    by=["origin_seed","window","flow","component","role","arm"]
    cols=["gain","mse","support","inside","circ_error","issued_error","carried_error"]
    re=z.groupby(by+["condition","file"])[cols].mean().groupby(by+["condition"]).mean()
    eq=re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,eq)).reset_index()
    s["gain_pct"]=100*s.gain/s.mse
    return s


@torch.inference_mode()
def main():
    checks=audit()
    bank=Bank()
    source=Episodes("dipred","fit")
    rings=Rings()
    rows=[]
    for seed in (42,7):
        for ref,table in (("fit",bank.fit),("held",bank.held)):
            cases=table[table.origin_seed==seed]
            for block in np.array_split(cases.index,len(cases)//4):
                idx=torch.tensor(block.values,device="cuda")
                observed=coverage(source,bank.rows.loc[block])
                for flow in ("issued","measured"):
                    rows.extend(measures(rings,bank,idx,flow,ref,observed))
        print("completed",seed,flush=True)
    d=pd.DataFrame(rows)
    root=ROOT/"results"
    d.to_csv(root/"full_residual_material_loops_records.csv.gz",index=False)
    s=evaluate(d)
    s.to_csv(root/"full_residual_material_loops_summary.csv",index=False)
    (root/"full_residual_material_loops_audit.json").write_text(json.dumps(checks,indent=2)+"\n")
    print(s.query('role=="held" and condition=="equal_Re" and component=="wave" and origin_seed==42').pivot(
        index="arm",columns=["window","flow"],values="gain_pct").round(3).to_string())


if __name__=="__main__":
    configure("cuda")
    main()
