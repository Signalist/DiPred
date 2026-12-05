"""Issue selected correction models from one physical prefix and fixed DiPred fields."""
import json
import sys
from pathlib import Path
import torch
from dataset_v5 import ROOT
sys.path.insert(0,str(ROOT/'combination'))
from fast_issue import FastCombination
from anchored_transfer import Anchor,representation,action
from projected_issue import Projected,representations
from innovation_geometry import geometry
from spectral_history import SpectralHistory
from transport_stencil import field
from history import restore_history
from fit_state import restored
from state_data import OUT,UNIT
from common import legal
from point import Local

def read_candidate(path):
    group,tag,arm,seed=path.split('/')
    seed=int(seed)
    if group=='project':n=Projected(arm)
    elif group=='anchor':n=Anchor(arm)
    elif group=='neural':
        sd=ROOT/'signed'/'mixed_source'
        sys.path.insert(0,str(sd));sys.path.insert(1,str(sd.parent))
        from field import MixedField
        n=MixedField(arm)
    else:raise ValueError(path)
    ckpath=(ROOT/f'{group}_{arm}_{tag}_{seed}.pt' if group!='neural' else sd/f'{tag}_{arm}_{seed}_1500.pt')
    n.load_state_dict(torch.load(ckpath,map_location='cpu')['weights']);return group,arm,n.cuda().eval(),ckpath

class Unified:
    def __init__(self,track,paths):
        if track=='multi':
            from exact_budget import ExactFast
            self.combo=ExactFast(seeds=(42,),extra_seeds=(42,))
        else:self.combo=FastCombination(track,seeds=(42,))
        self.hist=SpectralHistory();self.paths={p:read_candidate(p) for p in paths}
        self.simple=restored('simple_fit',42)
        self.history_direct=restore_history('direct',42)
        norm=json.loads((OUT/'cache.json').read_text())['normalization']
        self.mu=torch.tensor(norm['mean'],device='cuda').reshape(1,2,1,1,1);self.sd=torch.tensor(norm['std'],device='cuda').reshape_as(self.mu)
        self.diff=Local('difference').cuda().eval();self.diff.load_state_dict(torch.load(ROOT.parent/'residual_joint_law/difference.pt')['weights'])
    @torch.inference_mode()
    def __call__(self,x,b,v,extras=(),cheap=False):
        filters=['native','strong','H','empirical','BIV','spectral_history','fforma12','stack12','weighted12_42','H_no_support','mean','last'] if cheap else None
        if cheap and 'exact12_42' in self.combo.arms:filters.append('exact12_42')
        out=self.combo(x,b,v,filters)
        q,h,e,s=[out[k] for k in ('BIV','H','empirical','spectral_history')]
        out['simple_refit']=b+UNIT*self.simple.encoder((x-self.mu)/self.sd,(b-self.mu)/self.sd)
        out['history_direct']=self.history_direct(x)
        out['difference']=v+self.diff(legal(x,b,v))
        out.update(extras)
        repre={};geo=None
        for label,(group,arm,net,_) in self.paths.items():
            if group=='project':
                if geo is None:geo=geometry(self.hist,x,q)
                hh,ee,ss,d,qd,p,n=geo
                f,u,sc=representations(x,hh,ee,ss,d,qd,p,n,arm)
                out[label]=ss+field((net(f,sc)[...,None]*u).sum(-2))
            elif group=='anchor':
                hide=arm=='x_only'
                if hide not in repre:repre[hide]=representation(x,e if hide else q,h,e,s)
                out[label]=s+action(net,*repre[hide])
            else:out[label]=net(x,q,h,e,s)
        if not all(v.shape==b.shape and v.isfinite().all() for v in out.values()):raise ValueError('invalid physical forecast')
        return out
