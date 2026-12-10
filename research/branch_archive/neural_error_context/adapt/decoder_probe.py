"""Supervised field readout of only middle-pass, signed decoder-half contrasts."""
import argparse,csv,json,os,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from fit_state import device,load_split,probability
from common import load
from adapt_train import STUDY,ROOT,SOURCEMAN
from state_data import file_hash,unpack
from adapt_score import Biv
sys.path.insert(0,str(ROOT.parent))
from spectral_state import SpectralIssue
CACHE=Path(os.environ.get('DIPRED_V5_CONTRAST_CACHE','/tmp/dipred-v5-contrast-readout'))
ARMS=('x_only','x_internal','x_mismatch','q','q_internal','q_mismatch')

def contrast(f):
    # 4 physical tensors then (prediction, half-contrast) for each of 3 native calls.
    dims=(2,20,32,64)
    return torch.cat([unpack(f[...,i:i+32]).reshape(len(f),*dims) for i in (160,224)],1)

def groups(rows):
    banks=[]
    for i,r in enumerate(rows):
        ok=[j for j,s in enumerate(rows) if r['file']!=s['file'] and r['re']==s['re']]
        if not ok:raise RuntimeError('No independent donor at same source Re')
        banks.append(np.asarray(ok))
    return banks

@torch.no_grad()
def prep(role):
    path=CACHE/(role+'.pt');CACHE.mkdir(exist_ok=True,parents=True)
    ident=dict(source=json.loads(SOURCEMAN.read_text())['splits'][role]['cache'],S=file_hash(ROOT.parent/'spec_x_only_orig_42.pt'),q=file_hash(STUDY/'mean/biv_42_2250.pt'),code=file_hash(Path(__file__)))
    if path.exists():
        stored=torch.load(path,map_location='cuda')
        if stored['ident']==ident:return stored
        del stored
    raw=load_split(role);base=load(role);assert raw['rows']==base['rows']
    spectral=SpectralIssue('x_only',42,'orig');biv=Biv();qs=[];ss=[];cs=[]
    for i in range(0,len(raw['rows']),5):
        sl=slice(i,i+5)
        x,b,v=[z[sl].cuda() for z in (raw['x'],raw['b'],base['base'])]
        qs.append(biv(x,b,v));ss.append(spectral(x,b,v));cs.append(contrast(raw['f'][sl].cuda()).half())
    result={k:raw[k].cuda() for k in ('x','b','y')};result.update(v=base['base'].cuda(),q=torch.cat(qs),s=torch.cat(ss),c=torch.cat(cs),rows=raw['rows'],ident=ident)
    tmp=path.with_suffix('.part');torch.save(result,tmp);tmp.replace(path)
    return result

def prev(z,x):return torch.cat((x[:,:,-1:],z[:,:,:-1]),2)
def high(z):
    n,c,t,h,w=z.shape
    f=z.transpose(1,2).reshape(n*t,c,h,w)
    low=F.avg_pool2d(F.pad(f,(1,1,1,1),mode='replicate'),3,1)
    return z-low.reshape(n,t,c,h,w).transpose(1,2)

class Readout(nn.Module):
    def __init__(self,arm):
        super().__init__();self.arm=arm
        self.register_buffer('mean_c',torch.zeros(1,4,1,1,1));self.register_buffer('sd_c',torch.ones(1,4,1,1,1))
        self.history=nn.Sequential(nn.Conv2d(42,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,16,3,padding=1),nn.SiLU())
        self.read=nn.Sequential(nn.Conv2d(35,24,1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,2,1))
        nn.init.zeros_(self.read[-1].weight);nn.init.zeros_(self.read[-1].bias)
    def forward(self,x,b,v,q,s,c):
        n,_,t,h,w=x.shape;m=x.mean(2,keepdim=True)
        from_x=self.arm.startswith('x_')
        if from_x:b=v=q=s
        baseline=s if from_x else q
        hist=self.history(torch.cat(((x-m).flatten(1,2)/.02,m[:,:,0]/.1),1).contiguous(memory_format=torch.channels_last))
        # Full absolute q is determined by m and q-m; absolute history m is explicitly present.
        hv=high(baseline)/.02;hs=high(s)/.02
        fields=[(s-m)/.02,(q-m)/.02,(q-v)/.02,(v-b)/.02,(baseline-prev(baseline,x))/.02,hv,hs]
        if self.arm.endswith(('internal','mismatch')):
            detail=(c-self.mean_c)/self.sd_c
        else:
            detail=torch.cat((hv,hs),1)
        clock=torch.linspace(0,1,t,device=x.device)[None,None,:,None,None].expand(n,1,t,h,w)
        z=torch.cat((hist[:,:,None].expand(-1,-1,t,-1,-1),*fields,detail,clock),1)
        delta=self.read(z.transpose(1,2).flatten(0,1).contiguous(memory_format=torch.channels_last)).float()
        return baseline+.02*delta.reshape(n,t,2,h,w).transpose(1,2)

def donor(bank,ix,rng):
    return np.array([rng.choice(bank[int(i)]) for i in ix])
def get(data,ix,ci):
    return [data[k][ix].float() for k in ('x','b','v','q','s')]+[data['c'][ci].float()]

def norm(d):
    mean=torch.zeros(4,device='cuda',dtype=torch.double);sec=torch.zeros_like(mean);ww=probability(d['rows'])
    for i in range(0,len(ww),8):
        a=d['c'][i:i+8].double();p=torch.tensor(ww[i:i+8],device='cuda')[:,None]
        mean+=(a.mean((2,3,4))*p).sum(0);sec+=(a.square().mean((2,3,4))*p).sum(0)
    return mean.float().reshape(1,4,1,1,1),(sec-mean.square()).sqrt().float().reshape(1,4,1,1,1)

def fit(arm,seed,steps,tr,va,tag,sc,banks):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);m=Readout(arm).cuda()
    m.mean_c.copy_(sc[0]);m.sd_c.copy_(sc[1]);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    ix=rng.choice(len(tr['rows']),(steps,6),p=probability(tr['rows']));other=np.random.default_rng(seed+4211)
    mism=arm.endswith('mismatch');vp=torch.tensor(probability(va['rows']),device='cuda',dtype=torch.float)
    index=np.arange(len(va['rows']));vci=donor(banks[1],index,np.random.default_rng(6721)) if mism else index
    path=ROOT/f'dec_{arm}_{seed}{tag}.pt';best=float('inf');start=time.perf_counter()
    with path.with_suffix('.csv').open('w') as f:
        log=csv.writer(f);log.writerow(['step','train','first','early','late','grad','grad_history','validation','val_first','val_late','seconds'])
        for j in range(steps+1):
            val=[None]*3
            if j%125==0 or j==steps:
                with torch.no_grad():
                    z=torch.cat([m(*get(va,ii,vci[ii])) for ii in np.array_split(index,10)])
                    l=vp@(z-va['y']).square().mean((1,3,4));val=[float(l.mean()),float(l[0]),float(l[-5:].mean())]
                if val[0]<best:
                    best=val[0];tmp=path.with_suffix('.tmp');torch.save(dict(seed=seed,step=j,arm=arm,budget=steps,validation=val,weights=m.state_dict()),tmp);tmp.replace(path)
            if j==steps:log.writerow([j,None,None,None,None,None,None,*val,time.perf_counter()-start]);break
            ci=donor(banks[0],ix[j],other) if mism else ix[j]
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=m(*get(tr,ix[j],ci));err=(z-tr['y'][ix[j]]).square().mean((0,1,3,4));loss=err.mean()/.02**2
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(m.parameters(),4);gh=float(m.history[0].weight.grad.norm())
            if j==1:assert gh>0
            opt.param_groups[0]['lr']=.001 if j<steps*2/3 else .0003;opt.step()
            log.writerow([j,float(err.mean()),float(err[0]),float(err[:5].mean()),float(err[-5:].mean()),float(g),gh,*val,time.perf_counter()-start])
            if j%125==0:f.flush()
    print(arm,seed,best,time.perf_counter()-start,flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=list(ARMS));ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--steps',type=int,default=1500);ap.add_argument('--tag',default='');a=ap.parse_args();device()
    tr=prep('fit');va=prep('source_selection');sc=norm(tr);banks=groups(tr['rows']),groups(va['rows']);print('prepared',len(tr['rows']),len(va['rows']),flush=True)
    for s in a.seeds:
        for arm in a.arms:fit(arm,s,a.steps,tr,va,a.tag,sc,banks)
