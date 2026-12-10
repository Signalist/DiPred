"""Isolated future-label upper bound for convex interpolation of the three issued paths."""
import json
import numpy as np
import pandas as pd
import torch
from external_data import CACHE,ROOT
from mean.mean_model import restore
from law import Law
from common import legal
from fit_state import device


def convex(q,last,mean,y):
    u=(last-mean).flatten(1).double();v=(q-mean).flatten(1).double();e=(y-mean).flatten(1).double()
    dot=lambda a,b:(a*b).mean(-1)
    a,b,c,x,z=dot(u,u),dot(v,v),dot(u,v),dot(u,e),dot(v,e)
    t=(x*b-z*c)/(a*b-c*c).clamp_min(1e-24);r=(z*a-x*c)/(a*b-c*c).clamp_min(1e-24)
    zero=torch.zeros_like(t);edge=((x-z-c+b)/(a+b-2*c).clamp_min(1e-15)).clamp(0,1)
    choices=[(zero,zero),(torch.ones_like(t),zero),(zero,torch.ones_like(t)),((x/a.clamp_min(1e-15)).clamp(0,1),zero),(zero,(z/b.clamp_min(1e-15)).clamp(0,1)),(edge,1-edge),(t,r)]
    error=torch.stack([dot(e,e)+a*i*i+b*j*j+2*c*i*j-2*x*i-2*z*j for i,j in choices])
    error[-1]=torch.where((t>=0)&(r>=0)&(t+r<=1),error[-1],float('inf'));return error.min(0).values


@torch.inference_mode()
def main():
    device();net=restore('biv',42,2250);law=Law('separable');out=[]
    for phase in ['confirm','reserve','foil']:
        for rec in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
            d=torch.load(CACHE/phase/rec['cache'],map_location='cuda');x=d['x'];y=d['y'];v=d['v'];z=legal(x,d['b'],v);q=v+net.location(z,law.scale(z))
            m=x.mean(2,keepdim=True).expand_as(y);l=x[:,:,-1:].expand_as(y)
            diag=convex(q,l,m,y)
            for origin,val,last,mean,biv in zip(rec['origins'],diag.tolist(),(l-y).square().flatten(1).mean(1).tolist(),(m-y).square().flatten(1).mean(1).tolist(),(q-y).square().flatten(1).mean(1).tolist()):
                out.append(dict(phase=phase,split=rec['domain'],file=rec['file'],origin=origin,privileged_mse=val,mean=mean,last=last,biv=biv))
    df=pd.DataFrame(out);df.to_csv(ROOT/'history_opportunity_windows.csv',index=False);df.groupby(['phase','split','file']).mean(numeric_only=True).groupby(['phase','split']).mean().to_csv(ROOT/'history_opportunity.csv')


if __name__=='__main__':main()
