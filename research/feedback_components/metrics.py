"""Independent spatial averages in float64 on actual issued physical fields."""
import numpy as np
import torch
from .common import BANDS,w

PARTS=['raw_mean','raw_var','base_mean','base_var','target_mean','target_var','delta_mean','delta_var',
       'dir_mean','dir_var','net_mean','net_var','mse','ref_mse','motion_dot','motion_truth','motion_pred','step_mse',
       'truth_var','forecast_var']
SPEC=['dc','cycles1_4','cycles5_20','cycles21_100']


def metrics(z,ref,b,y,h):
    z,ref,b,y=[w.flat(v)[0].double() for v in (z,ref,b,y)]
    raw=y-b;e=y-ref;d=z-ref;err=y-z
    def step(a):return a.diff(dim=1,prepend=h[0,:,-1:].double())
    sy,sz=step(y),step(z)
    lead=torch.stack([v.mean((-1,-2)) for v in (err.square(),e.square(),(sy-sz).square())],-1)
    parts=[]
    for l,r in BANDS.values():
        def split(x):
            v=x[:,l:r];m=v.mean(1,keepdim=True);return m,v-m
        def dot(a,b):return (a*b).mean((1,2,3))
        rm,rv=split(raw);em,ev=split(e);dm,dv=split(d);fm,fv=split(err)
        dir0=2*dot(em,dm);dir1=2*dot(ev,dv)
        p0=dot(dm,dm);p1=dot(dv,dv)
        a=sy[:,l:r];c=sz[:,l:r];mm=lead[:,l:r].mean(1)
        parts.append(torch.stack([dot(rm,rm),dot(rv,rv),dot(em,em),dot(ev,ev),dot(fm,fm),dot(fv,fv),p0,p1,
                    dir0,dir1,dir0-p0,dir1-p1,mm[:,0],mm[:,1],dot(a,c),dot(a,a),dot(c,c),mm[:,2],
                    dot(split(y)[1],split(y)[1]),dot(split(z)[1],split(z)[1])],-1))
    part=torch.stack(parts)
    torch.testing.assert_close(part[...,10]+part[...,11],part[...,13]-part[...,12],atol=2e-13,rtol=1e-9)
    def fft(a):
        p=torch.fft.rfft(a,dim=1,norm='forward').abs().square().mean((-1,-2));p[:,1:-1]*=2
        return torch.stack([p[:,l:r].sum(1) for l,r in [(0,1),(1,5),(5,21),(21,101)]],-1)
    freq=fft(err)
    torch.testing.assert_close(freq.sum(1),lead[:,:,0].mean(1),atol=2e-13,rtol=1e-10)
    return [v.cpu().numpy() for v in (part,lead,freq)]
