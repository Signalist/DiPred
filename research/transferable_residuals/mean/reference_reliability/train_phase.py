"""Matched source-only training on correct and equally energetic, wrong-phase forecasts."""
import argparse
import json
import math
import time
import numpy as np
import pandas as pd
from phase_gate import HERE,torch,F,PhaseGate
from anchored_risk import AnchoredRisk
from train_rel import batch,views,val,weights
from fit_state import device,probability

def donor_index(meta,x):
    df=pd.DataFrame(meta);amp=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4)).clamp_min(1.e-15).log().cpu().numpy()
    ids=[]
    for i,row in df.iterrows():
        same=np.flatnonzero(((df.file!=row.file)&(df.re==row.re)).to_numpy());ids.append(same[np.argmin(np.abs(amp[i]-amp[same]))])
    return np.array(ids)
def perturb(x,q,xd,qd,gen,fraction):
    m=x.mean(2,keepdim=True);a=q-m;d=(qd-xd.mean(2,keepdim=True)).flip(2)
    d=d*(a.square().mean(2,keepdim=True)/(d.square().mean(2,keepdim=True)+1.e-20)).sqrt()
    sample=torch.rand(len(x),1,8,16,device=x.device,generator=gen)
    mask=F.interpolate(sample,size=x.shape[-2:],mode='nearest')[:,:,None]<fraction
    return m+torch.where(mask,d,a)
@torch.inference_mode()
def phase_val(net,va,donors):
    x,q,y,meta=va;parts=[]
    for i in range(0,len(x),5):
        sl=slice(i,i+5);jj=donors[sl];gen=torch.Generator(device='cuda').manual_seed(43107+i)
        r=perturb(x[sl],q[sl],x[jj],q[jj],gen,.5);out=net(x[sl],r)
        cols=[(p-y[sl]).square().flatten(1).mean(1) for p in [out,r,x[sl].mean(2,keepdim=True),x[sl,:,-1:]]]
        parts.extend(torch.stack(cols,1).cpu().tolist())
    g=pd.DataFrame(parts,columns=['p','q','mean','last']).join(pd.DataFrame(meta)).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean()
    return float((g.p/g[['q','mean','last']].min(1)).mean())
def run(arm,seed,tr,va):
    torch.manual_seed(seed);model=PhaseGate(arm).cuda();x,q,y,meta=tr;steps=1800
    donors=donor_index(meta,x);vd=donor_index(va[3],va[0]);rng=torch.Generator(device='cuda').manual_seed(9267+seed)
    idx=np.random.default_rng(seed).choice(len(x),(steps,8),p=probability(meta))
    opt=torch.optim.AdamW(model.gate.parameters(),lr=.002);best=None;logs=[];start=time.perf_counter()
    for k in range(steps+1):
        row=dict(step=k)
        if k%150==0:
            n,s,j=val(model,va);p=phase_val(model,va,vd);score=.4*math.log(n)+.2*(math.log(s)+math.log(j)+math.log(p))
            key=(n>1.04,score);row.update(nominal=n,slow=s,noise=j,phase=p,score=score)
            if best is None or key<best:
                best=key;torch.save(dict(arm=arm,seed=seed,step=k,scores=[n,s,j,p],weights=model.state_dict()),HERE/f'{arm}_{seed}.pt')
            print(arm,seed,k,n,s,j,p,flush=True)
        if k<steps:
            ii=idx[k];jj=donors[ii];mode='train' if k%4 in (1,3) else 'nominal'
            h,r,t=views(x[ii],q[ii],y[ii],rng,mode)
            if k%4==2:
                r=perturb(h,r,x[jj],q[jj],rng,torch.rand((len(ii),1,1,1,1),device=x.device,generator=rng))
            out=model(h,r);loss=((out-t).square().flatten(1).mean(1)*weights(h,t)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.gate.parameters(),2)
            opt.step();row.update(loss=float(loss),gradient=float(grad),mode=mode)
            if k==1260:opt.param_groups[0]['lr']=.0005
        logs.append(row)
        if k%150==0:pd.DataFrame(logs).to_csv(HERE/f'{arm}_{seed}_curve.csv',index=False)
    with (HERE/'runs.jsonl').open('a') as f:f.write(json.dumps(dict(arm=arm,seed=seed,updates=steps,seconds=time.perf_counter()-start,selection=best[1]))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['phase','phase_blind']);p.add_argument('--seeds',type=int,nargs='+',default=[42]);a=p.parse_args()
    device();tr=batch('fit');va=batch('source_selection');ref=AnchoredRisk('anchor_patch').cuda();ref.load_state_dict(torch.load(HERE/'anchor_patch_42.pt')['weights'])
    print('frozen anchor patch source phase',phase_val(ref,va,donor_index(va[3],va[0])),flush=True)
    for arm in a.arms:
        for seed in a.seeds:run(arm,seed,tr,va)
