"""Fixed legal feature/candidate construction. Sufficient statistics for point-combination fitting."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from budget_lib import torch as _torch
from fit_state import device,load_split,probability
from common import load,legal
from law import Law
from history import features,experts,risk_logits,EXPERTS,local_pool
from readout_parts import restore_parts
from state_data import file_hash

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'cache'
TR=ROOT.parents[1]/'transferable_residuals'
sys.path.insert(0,str(TR/'mean'))
from mean_model import restore as restore_biv
NAMES=tuple(EXPERTS)+('native','strong','H','empirical','BIV')
POOLS=(6,11)


def tile(x):
    return x.reshape(*x.shape[:-2],2,16,4,16).mean((-3,-1))


def tile_bands(x):
    # [B,C,J,T,H,W] -> [B,C,4,2,4,J,1280] continuous local blocks.
    n,c,j=x.shape[:3]
    return x.reshape(n,c,j,4,5,2,16,4,16).permute(0,1,3,5,7,2,4,6,8).reshape(n,c,4,2,4,j,1280)


def expand_weights(w):
    # [B,C,4,2,4,J] -> [B,C,J,20,H,W]
    return w.permute(0,1,5,2,3,4).repeat_interleave(5,3).repeat_interleave(16,4).repeat_interleave(16,5)


class Library:
    def __init__(self):
        self.hnet=restore_parts('learned_risk',42)
        self.scale=Law('separable')
        self.biv=restore_biv('biv',42,2250)

    @torch.inference_mode()
    def __call__(self,x,b,v):
        fields=features(x);hist,scale,mean,normalized,risk=fields
        issued=mean[:,:,None]+scale[:,:,None,None]*normalized
        h=self.hnet.from_features(fields)
        inv=mean+scale[:,:,None]*(risk_logits(risk).softmax(2)*normalized).sum(2)
        z=legal(x,b,v)
        q=v+self.biv.location(z,self.scale.scale(z))
        full=torch.cat((issued,b[:,:,None],v[:,:,None],h[:,:,None],inv[:,:,None],q[:,:,None]),2)
        return full,fields,inv


def meta(x,arr,fields):
    n=len(x);hist,s,m,norm,r=fields
    band=tile_bands((arr-m[:,:,None])/s[:,:,None,None])
    out=[band.mean(-1).asinh(),band.square().mean(-1).sqrt().asinh()]
    def shared(a):
        # [N,C,F,2,4] -> [N,C,4,2,4,F]
        out.append(a.permute(0,1,3,4,2)[:,:,None].expand(-1,-1,4,-1,-1,-1))
    shared(tile(hist).asinh())
    shared(tile(hist.square()).sqrt().asinh())
    shared(tile(r).flatten(2,3))
    shared(tile(m/.1).asinh())
    shared(tile((s/.02).clamp_min(1e-8).log())[:,:,None])
    shared(tile(hist.diff(dim=2).square().mean(2,keepdim=True)).sqrt().asinh())
    shared(tile((hist[:,:,:-1]*hist[:,:,1:]).mean(2,keepdim=True)).asinh())
    coords=torch.stack(torch.meshgrid(*[torch.linspace(-1,1,k,device=x.device) for k in [2,4,2,4]],indexing='ij'),-1)
    out.append(coords[None].expand(n,-1,-1,-1,-1,-1))
    z=torch.cat(out,-1);assert torch.isfinite(z).all()
    return z


def support(x):
    # Raw measured suffix errors, never accessed outside observed X.
    return torch.stack([experts(x[:,:,:cut],8)-x[:,:,None,cut:cut+8] for cut in (10,12)],0)


def support_gram(x):
    e=support(x);gs=[]
    for a,b in [(0,2),(2,5),(5,8)]:
        rr=e[:,:,:,:,a:b]
        c,n,k=rr.shape[1],rr.shape[2],rr.shape[3]
        u=rr.reshape(2,c,n,k,b-a,2,16,4,16).permute(1,2,5,7,3,0,4,6,8).reshape(c,n,2,4,k,-1)
        gs.append(u@u.transpose(-1,-2)/u.shape[-1])
    return torch.stack(gs,2)


def source(role):
    raw=load_split(role);d=load(role)
    assert raw['rows']==d['rows']
    return raw['x'],raw['b'],d['base'],raw['y'],raw['rows']


@torch.inference_mode()
def prepare():
    device();lib=Library();CACHE.mkdir(exist_ok=True);ident={}
    for role in ['fit','source_selection']:
        x,b,v,y,rows=source(role)
        tab=[];grams=[];mae=[];back=[]
        for j in range(0,len(x),4):
            ix=slice(j,j+4);xx,bb,vv,yy=[q[ix].cuda() for q in (x,b,v,y)]
            a,f,_=lib(xx,bb,vv);z=meta(xx,a,f);res=tile_bands(a-yy[:,:,None])
            gram=res@res.transpose(-1,-2)/res.shape[-1]
            tab.append(z.cpu());grams.append(gram.cpu())
            mae.append(res.abs().mean(-1).cpu())
            back.append(support_gram(xx).cpu())
        path=CACHE/f'combo_{role}.pt'
        p=dict(x=torch.cat(tab),gram=torch.cat(grams),mae=torch.cat(mae),support=torch.cat(back),rows=rows)
        torch.save(p,path)
        ident[role]=dict(sha256=file_hash(path),windows=len(rows),source_files=len({q['file'] for q in rows}),
                         features=p['x'].shape[-1],physical_grid=[2,20,32,64])
        print(role,ident[role],flush=True)
        (ROOT/'combination_cache.json').write_text(json.dumps(ident,indent=2))


if __name__=='__main__':prepare()
