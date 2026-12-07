"""Regularize local retrieval by the reuse of each actual support position."""
import torch
from torch.nn import functional as F

from local_match import Matcher,WIDTH,affinity,local_bank,sites

MODES=("balanced_aligned","balanced_displaced","balanced_wrong_keys")
STEPS=3


def neighbors(height,width,device):
    y,x=torch.meshgrid(torch.arange(height,device=device),torch.arange(width,device=device),indexing="ij")
    rows=(y[...,None]+y.new_tensor([-1,-1,-1,0,0,0,1,1,1])).clamp(0,height-1)
    cols=(x[...,None]+x.new_tensor([-1,0,1,-1,0,1,-1,0,1])).clamp(0,width-1)
    return (rows*width+cols).reshape(-1)


def normalize(logit, lag, arm, *, iterations=STEPS):
    n,h,w,t,k=logit.shape
    anchors=h*w
    s=k//9
    edges=neighbors(h,w,logit.device)
    prior=logit.softmax(-1)
    prob=prior.view(n,anchors,t,s,9).permute(0,2,3,1,4).flatten(-2)
    graph=edges.view(1,1,1,-1).expand_as(prob)
    soft=lag[:s].softmax(0)
    for _ in range(iterations):
        load=prob.new_zeros((n,t,s,anchors)).scatter_add(-1,graph,prob)
        ratio=(soft[None,None,:,None]/load.clamp_min(1e-8)).clamp(.05,20).sqrt()
        if arm=="balanced_displaced":
            ratio=ratio.view(n,t,s,h,w).roll(4,dims=-1).flatten(-2)
        prob=prob*ratio.gather(-1,graph)
        p=prob.unflatten(-1,(anchors,9)).permute(0,3,1,2,4)
        p=p/p.sum(dim=(-1,-2),keepdim=True).clamp_min(1e-8)
        prob=p.permute(0,2,3,1,4).flatten(-2)
    return prob.unflatten(-1,(anchors,9)).permute(0,3,1,2,4).reshape(n,h,w,t,k)


def usage(value):
    n,h,w,t,k=value.shape
    source=value.view(n,h*w,t,k//9,9).permute(0,2,3,1,4).flatten(3)
    graph=neighbors(h,w,value.device).view(1,1,1,-1).expand_as(source)
    load=source.new_zeros((n,t,k//9,h*w)).scatter_add(-1,graph,source)
    return load


class BalancedMatcher(Matcher):
    def retrieve(self,query,support,error,arm,visible=None):
        z=self.geometry(query)
        if visible is not None:
            z=z+self.clock(visible)
        q=F.layer_norm(sites(z),(WIDTH,))
        k=F.layer_norm(local_bank(self.geometry(support)),(WIDTH,))
        if arm=="balanced_wrong_keys":
            k=k.flip(4)
        values=self.content(torch.cat((support,error.asinh()),dim=1))
        v=local_bank(torch.cat((values,error),dim=1)).flatten(3,4)
        score=affinity(q,k.flatten(3,4),"patch_match")
        prior=(self.lag[:support.shape[2],None]+self.offset[None,:]).flatten()
        w=normalize(score*self.scale.exp()+prior,self.lag,arm)
        pooled=torch.einsum("nhwtk,nhwkd->ndthw",w,v)
        return q,pooled,w
