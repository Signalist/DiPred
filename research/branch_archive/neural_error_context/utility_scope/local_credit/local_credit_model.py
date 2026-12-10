"""Local subspace projection and a shared trainable coefficient predictor."""
import sys
from pathlib import Path
import torch
from torch import nn
HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
for path in (SCOPE,SCOPE/'controls',SCOPE/'fixed_center',SCOPE/'dynamics',SCOPE.parent):
    if str(path) not in sys.path:sys.path.insert(0,str(path))
from fixed_history.core import FixedHistory
from seven_bank import SevenBank,V5
from issue_fixed import FixedHead
from issue_matched import MatchedAffineIssue
from fast_issue import FastCombination
from history import experts
from network import representation
from state_data import file_hash
LIB={'history4':[0,1,2,3],'native1':[4],'extra1':[8],'native4':[4,5,6,7],'extra4':[8,9,10,11],'space1':[12],'time1':[13]}
CHANNELS=['history_fixed','empirical','T','level_ar','full_minus_history','B_minus_T','A_minus_X','Q_minus_S','increment_ar','H','S','drift','mismatch_space','mismatch_time']

def tiles(x,granularity):
    n,j,c,t,h,w=x.shape
    nt,nh,nw={'window':(1,1,1),'five':(4,1,1),'local':(4,4,8)}[granularity]
    return x.reshape(n,j,c,nt,t//nt,nh,h//nh,nw,w//nw).permute(0,3,5,7,1,2,4,6,8).reshape(n,nt*nh*nw,j,-1)

def undo(z):
    n=z.shape[0]
    return z.reshape(n,4,4,8,2,5,8,8).permute(0,4,1,5,2,6,3,7).reshape(n,2,20,32,64)

def perpendicular(v):
    hm=v[:,:,:4].double();u=v[:,:,4:].double()
    gram=hm@hm.transpose(-1,-2)
    coef=(u@hm.transpose(-1,-2))@torch.linalg.pinv(gram,rtol=1e-5,hermitian=True)
    rem=(u-coef@hm).float()
    return torch.cat([v[:,:,:4],rem],2)

class Library:
    def __init__(self):
        self.old=FastCombination();self.bank=SevenBank();self.history=FixedHistory();self.aff=MatchedAffineIssue();self.full=FixedHead()
    @torch.inference_mode()
    def __call__(self,x,b,v):
        pred=self.old(x,b,v,['fforma6','empirical','level_ar','increment_ar','H','drift'])
        bank=self.bank(x,b,v);c=self.aff.from_fields(x,bank)
        f,p,t=representation(x,bank,'full');full=self.full.from_features(c,f,p)
        hist=self.history.from_bank(x,bank)
        A,X,T,B,G,S,Q=bank.unbind(2)
        base=pred['fforma6'];nd=full-hist
        dirs=[hist-base,pred['empirical']-base,T-base,pred['level_ar']-base,nd,B-T,A-X,Q-S,pred['increment_ar']-base,pred['H']-base,S-base,pred['drift']-base,nd.roll((16,32),(-2,-1)),nd.roll(10,2)]
        return base,torch.stack(dirs,1)

def history_support(x):
    # Reuse only forecasts whose inputs end before the target five-frame support slice.
    observed=[]
    for cut in (10,15):
        raw=experts(x[:,:,:cut],5);truth=x[:,:,cut:cut+5]
        for idx in (1,2,3,4,5):
            err=truth-raw[:,:,idx]
            observed.append(tiles(err.repeat(1,1,4,1,1)[:,None],'local').squeeze(2))
    return observed

def features(x,base,v):
    m=x.mean(2,True);xs=tiles((x-m)[:,None],'local').squeeze(2)
    base0=tiles((base-m)[:,None],'local').squeeze(2)
    last=tiles((x[:,:,-1:]-m).expand_as(x)[:,None],'local').squeeze(2)
    rms=lambda z:z.square().mean(-1).clamp_min(1e-14).sqrt()
    vol=rms(xs);amp=rms(v);eps=1e-7
    to=lambda z:z[...,None].expand_as(amp)
    dircos=lambda z:(v*z.unsqueeze(2)).mean(-1)/(amp*rms(z).unsqueeze(2)).clamp_min(1e-14)
    lead=torch.linspace(0,1,4,device=x.device).view(1,4,1).expand(x.shape[0],4,32).reshape(x.shape[0],128)
    vals=[to(vol.log()),to(lead),to((rms(base0)/vol).log()),to((rms(last)/vol).log()),(amp/vol.unsqueeze(2)).log(),dircos(base0),dircos(last),dircos(xs), (v.mean(-1)/amp)]
    raw_n=len(vals);signed=[]
    for err in history_support(x):
        cs=dircos(err).clamp(-1,1)
        vals.extend([to((rms(err)/vol).log()),cs.square()]);signed.append(cs)
    value=torch.stack(vals+signed,-1).clamp(-24,24)
    return value

class Coeff(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.net=nn.Sequential(nn.Linear(78,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU(),nn.Linear(48,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,f):
        if self.mode!='signed':
            cap=9 if self.mode=='raw' else 29
            f=torch.cat([f[...,:cap],torch.zeros_like(f[...,cap:])],-1)
        pooled=f.mean(1,keepdim=True).expand_as(f)
        return self.net(torch.cat([f,pooled],-1)).squeeze(-1).tanh()
