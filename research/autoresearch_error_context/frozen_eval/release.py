"""Pinned physical forecast endpoints. No labels, metadata, or scores cross this interface."""
import json
import sys
import time
import torch
from registry import DEPS,V5
from seven_bank import SevenBank
from core import FixedHistory
from issue_matched import MatchedAffineIssue
from fit_state import restored,WEIGHTS,device
from state_data import Native,acquire,unpack,UNIT,OUT
from spectral_state import prior_fields
from scope_issue import HistoryBank
from common import legal
from budget_lib import restored as restore_flow
from transport import draw
sys.path.insert(0,str(V5/'utility_scope/reverse_review'))
from mix import ReverseMix
from shadow_operator.shadow_data import HistoryReference

def timing(fn):
    torch.cuda.synchronize()
    start=time.perf_counter()
    out=fn()
    torch.cuda.synchronize()
    return out,time.perf_counter()-start

def pad(past):
    return torch.cat((past[:,:,:1].expand(-1,-1,20-past.shape[2],-1,-1),past),2).contiguous()

class Endpoints:
    def __init__(self):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.bank=SevenBank()
        self.hist=FixedHistory()
        self.histbank=HistoryBank()
        self.ff=HistoryReference()
        self.ridge=ReverseMix('expanded','ridge')
        self.aff=MatchedAffineIssue(1200)
        self.simple=restored('simple_fit',42)
        nums=json.loads((OUT/'cache.json').read_text())['normalization']
        self.m,self.s=[torch.tensor(nums[k],device='cuda').reshape(1,2,1,1,1) for k in ('mean','std')]
        self.flow=restore_flow('correlated',72,'full',4800)
    def bv(self,x):
        b,f,_,n=acquire(self.native,x)
        assert n==4*len(x)
        v=b+UNIT*unpack(self.direct((f-self.norm['mean'])/self.norm['scale'])[0])
        return b,v
    def full(self,x,b,v):
        seven=self.bank(x,b,v)
        h,e=prior_fields(self.bank.hist.hist,x)
        ff=self.ff(x)
        rev=torch.stack([ff,e,*[seven[:,:,i] for i in (2,1,0,3,6)]],2)
        return dict(ridge=self.ridge.from_fields(x,rev),history=self.hist.from_bank(x,seven),
            affine=self.aff.from_fields(x,seven),mixed=seven[:,:,0],xonly=seven[:,:,1],
            anchor=seven[:,:,2],spectral=seven[:,:,5],biv=seven[:,:,6],histnet=h,
            inverse=e,fforma=ff,mean=x.mean(2,keepdim=True).expand_as(x),
            last=x[:,:,-1:].expand_as(x),backbone=b,direct=v,
            simple_refit=b+UNIT*self.simple.encoder((x-self.m)/self.s,(b-self.m)/self.s))
    def only_history(self,x):
        z=self.histbank(x)
        return self.hist.from_bank(x,z),z[:,:,2]
    @torch.inference_mode()
    def support(self,x,history_only=False):
        errors=[]
        for cut in (10,14):
            xp=pad(x[:,:,:cut])
            if history_only:
                h,alt=self.only_history(xp)
                pair=(h,alt)
            else:
                pp=self.full(xp,*self.bv(xp))
                pair=(pp['history'],pp['ridge'],pp['anchor'])
            truth=x[:,:,cut:cut+6]
            errors.append(torch.stack([truth-p[:,:,:6] for p in pair],2))
        return torch.stack(errors,2)
    @torch.inference_mode()
    def wide(self,x,p,seed):
        z=legal(x,p['backbone'],p['direct'])
        law=self.bank.ref.scale
        scale=law.scale(z)
        g=torch.Generator(device='cuda').manual_seed(seed)
        eps=law.sample(scale,16,g)
        residual=draw(self.flow,z,scale,torch.cat([eps,-eps]),4)
        return p['direct']+residual.mean(0)
    @torch.inference_mode()
    def native_members(self,x,seed):
        inp=(x-self.native.mean)/self.native.std
        draws=[]
        for k in range(4):
            pred=self.native.net.rollout(inp.repeat(8,1,1,1,1),seed=seed+k,sign=1)
            draws.append((pred*self.native.std+self.native.mean).reshape(8,*x.shape))
        return torch.cat(draws)
