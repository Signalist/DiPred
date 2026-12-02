"""Partition useful parental velocity errors into masked-domain gradient and orthogonal subspaces."""
import json

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT
from .full_residual_material_origin import JOBS, coverage
from .full_residual_smoother import Bank, Propagator, coeff, middle
from wake_audit.evaluate import configure


PIECES=("interior_gradient","boundary_gradient","orthogonal","excluded_cells")


def basis(a):
    if a.size(1)==0:
        return a
    u,s,_=torch.linalg.svd(a,full_matrices=False)
    return u[:,s>max(float(s[0])*1e-9,1e-9)].contiguous()


class Subspaces:
    def __init__(self,mask):
        # Central differences in the valid region, one-sided when one neighbour is unavailable.
        live=mask.cpu().numpy()
        ny,nx=live.shape
        nodes=np.argwhere(live)
        index={tuple(yx):i for i,yx in enumerate(nodes)}
        n=len(nodes)
        g=np.zeros((2*n,n))
        border=np.zeros(n,dtype=bool)
        for i,(y,x) in enumerate(nodes):
            for component,(dy,dx,sign) in enumerate(((0,1,1.),(1,0,-1.))):
                lo=index.get((y-dy,x-dx))
                hi=index.get((y+dy,x+dx))
                if lo is None or hi is None:
                    border[i]=True
                if lo is None and hi is None:
                    continue
                row=i+component*n
                denominator=2 if lo is not None and hi is not None else 1
                g[row,i if hi is None else hi]+=sign/denominator
                g[row,i if lo is None else lo]-=sign/denominator
        gradient=torch.as_tensor(g,device=mask.device)
        self.interior=basis(gradient[:,~border])
        rest=gradient[:,border]
        self.boundary=basis(rest-self.interior@(self.interior.T@rest))
        self.mask=mask
        self.shape=(ny,nx)
        self.gradient=gradient

    def split(self,field):
        b,c,k,ny,nx=field.shape
        flat=field.transpose(1,2)[:,:,:,self.mask].reshape(b,k,-1).double()
        inside=(flat@self.interior)@self.interior.T
        boundary=(flat@self.boundary)@self.boundary.T
        out={}
        for name,part in zip(PIECES[:3],(inside,boundary,flat-inside-boundary)):
            z=field.new_zeros(b,k,2,ny,nx)
            z[:,:,:,self.mask]=part.reshape(b,k,2,-1).to(z.dtype)
            out[name]=z.transpose(1,2)
        out[PIECES[-1]]=field*(~self.mask)
        return out


def audit():
    mask=torch.ones(16,32,device="cuda",dtype=torch.bool)
    mask[6:10,12:22]=False
    space=Subspaces(mask)
    torch.manual_seed(726)
    y=torch.randn(2,2,8,16,32,device="cuda",dtype=torch.float64)
    parts=space.split(y)
    err=float((sum(parts.values())-y).abs().max())
    matrix=torch.stack([p.flatten() for p in parts.values()])
    gram=matrix@matrix.T
    orth=float((gram-gram.diag().diag()).abs().max()/gram.diag().max())
    potential=torch.randn(space.gradient.size(1),device="cuda",dtype=torch.float64)
    analytic=space.gradient@potential
    proj=(space.interior@(space.interior.T@analytic)+space.boundary@(space.boundary.T@analytic))
    grad_err=float((analytic-proj).norm()/analytic.norm())
    assert max(err,orth,grad_err)<1e-8
    return dict(sum_error=err,relative_offdiagonal=orth,relative_gradient_reconstruction_error=grad_err)


@torch.inference_mode()
def gather():
    data=Episodes("dipred","fit")
    bank=Bank()
    prop=Propagator.__new__(Propagator)
    prop.filters=torch.load(ROOT/"weights/full_residual_smoother_operator.pt",map_location="cuda")
    # Apply the fitted operator in FP64 to make credit exactly additive in this diagnostic.
    prop.filters={k:v.double() for k,v in prop.filters.items()}
    rows=[]
    cached={}
    for seed in (42,7):
        for role,table in (("fit",bank.fit),("held",bank.held)):
            for _,group in table[table.origin_seed==seed].groupby("file"):
                idx=torch.tensor(group.index.values,device="cuda")
                fraction=coverage(data,group)[:,0]
                for support,amount in (("full",.999),("half",.5)):
                    # Accommodate record-dependent masks and any transient all-zero initial locations.
                    masks=(fraction>=amount)
                    for key in torch.unique(masks.flatten(1),dim=0):
                        chosen=(masks.flatten(1)==key).all(1)
                        ids=idx[chosen]
                        signature=key.cpu().numpy().tobytes()
                        if signature not in cached:
                            cached[signature]=Subspaces(key.reshape(16,32))
                        space=cached[signature]
                        for j in JOBS:
                            age=torch.full_like(ids,j)
                            h=bank.issued[ids,j]
                            real=coeff((bank.truth[ids,j]-h)[:,:,10:],10).double()
                            issued=coeff((h-bank.raw[ids,j])[:,:,10:],10).double()
                            _,y=bank.labels(ids,age)
                            y=y.double()
                            den=2*20*16*32
                            for driver,input_value in (("measured",real),("issued",issued)):
                                chunks=space.split(input_value)
                                q=torch.stack([middle(z) for z in chunks.values()],1)
                                response=torch.stack([prop.apply(z,age) for z in q.unbind(1)],1)
                                total=response.sum(1)
                                direct=prop.apply(middle(input_value),age)
                                torch.testing.assert_close(total,direct,atol=1e-10,rtol=1e-9)
                                credit=(response*(2*y[:,None]-total[:,None])).flatten(2).sum(2)/den
                                state=q.flatten(2)@middle(input_value).flatten(1)[:,:,None]
                                energy=middle(input_value).flatten(1).square().sum(1)
                                z=torch.cat((response,y[:,None]),1).flatten(2)
                                m=(z@z.transpose(1,2))/den
                                for u,rr,cr,en,ep in zip(ids.tolist(),m.cpu().numpy(),credit.tolist(),state[:,:,0].tolist(),energy.tolist()):
                                    row=dict(**bank.rows.iloc[u].to_dict(),role=role,support=support,driver=driver,window=j+1,
                                             mse=float(bank.mse[u,j]),energy=ep,interior_dim=space.interior.size(1),
                                             boundary_dim=space.boundary.size(1),valid_cells=int(space.mask.sum()))
                                    for a,name in enumerate(PIECES):
                                        row[name+"_credit"]=cr[a]
                                        row[name+"_energy"]=en[a]
                                    for a in range(5):
                                        for b in range(a,5):
                                            row[f"g{a}{b}"]=rr[a,b]
                                    rows.append(row)
    return pd.DataFrame(rows)


def summarize(d):
    keys=["origin_seed","role","window","support","driver"]
    values=["mse","energy"]+[name+suffix for name in PIECES for suffix in ("_credit","_energy")]
    re=d.groupby(keys+["condition","file"])[values].mean().groupby(keys+["condition"]).mean()
    eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s=pd.concat((re,eq)).reset_index()
    for name in PIECES:
        s[name+"_pp"]=100*s[name+"_credit"]/s.mse
        s[name+"_energy_pct"]=100*s[name+"_energy"]/s.energy
    return s


if __name__=="__main__":
    configure("cuda")
    verified=audit()
    d=gather()
    root=ROOT/"results"
    d.to_csv(root/"full_residual_gradient_subspaces_records.csv.gz",index=False)
    s=summarize(d)
    s.to_csv(root/"full_residual_gradient_subspaces_summary.csv",index=False)
    (root/"full_residual_gradient_subspaces_audit.json").write_text(json.dumps(verified,indent=2)+"\n")
    print(s.query('role=="held" and condition=="equal_Re" and support=="full"')[["origin_seed","window","driver"]+
          [n+"_pp" for n in PIECES]].round(3).to_string(index=False))
