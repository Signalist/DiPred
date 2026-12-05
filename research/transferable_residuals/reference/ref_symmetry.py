"""Verify algebraic reference invariance on real data, distinct from physical forecast scores."""
import numpy as np
import pandas as pd
import torch
from ref_model import ROOT
from ref_boundary import affine_coordinate,anchor
from ref_train import dataset
from ref_law import law_load
from fit_state import device
@torch.inference_mode()
def main():
    device();law=law_load().cuda();rows=[]
    for role in ['source_selection','development','historical']:
        data=dataset(role)
        for j in range(0,len(data['rows']),8):
            sl=slice(j,j+8);x,q=data['x'][sl],data['refs']['native'][sl]
            m=x.mean(2,keepdim=True);u=q-m
            h=(x-m).square().mean((2,3,4),keepdim=True).clamp_min(1e-12).sqrt()
            p=law(x[:,:,-3],x[:,:,-2],x[:,:,-1])
            A=q.new_tensor([[1.12,.42],[-.31,.83]])
            fixed=m+torch.einsum('cd,ndthw->ncthw',A.double(),u.double()).float()+h*q.new_tensor([.20,-.12])[None,:,None,None,None]
            angle=torch.linspace(0,.6,20,device=q.device)[None,:,None,None]
            ux,uy=u.unbind(1)
            drift=m+torch.stack((ux*angle.cos()-uy*angle.sin(),ux*angle.sin()+uy*angle.cos()),1)
            rankone=m+torch.stack((ux,1.1*ux),1)
            for mode in ['signed','covariance','diagonal']:
                def normalized(v):
                    a,rank,cond=affine_coordinate(x,v,p,'signed' if mode=='diagonal' else mode)
                    return (anchor(x,v,p)[0] if mode=='diagonal' else a),rank,cond
                ref,_,_=normalized(q)
                for key,change in [('identity',q),('fixed_axes',fixed),('time_dependent',drift),('rank_one',rankone)]:
                    alt,rank,cond=normalized(change)
                    delta=(alt-ref).abs()
                    vals=torch.stack((delta.flatten(1).amax(1),delta.square().mean((1,2,3,4)).sqrt(),rank,cond),1).cpu().numpy()
                    # Invertible full-rank transformation on real fields must reproduce the canonical field.
                    if mode=='signed' and key=='fixed_axes':
                        assert delta.max()<3e-6 and (rank==2).all()
                    rows.extend(dict(role=role,**r,mode=mode,transform=key,max_abs=v[0],rms=v[1],rank=int(v[2]),condition=v[3]) for r,v in zip(data['rows'][sl],vals))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'ref_symmetry_windows.csv.gz',index=False)
    g=d.groupby(['role','mode','transform','file'])[['max_abs','rms','rank','condition']].mean().groupby(['role','mode','transform']).mean()
    g.to_csv(ROOT/'ref_symmetry.csv');print(g.loc['source_selection'])
if __name__=='__main__':main()
