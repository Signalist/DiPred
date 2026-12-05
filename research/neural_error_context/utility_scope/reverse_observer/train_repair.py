"""Matched physical MSE optimization on exact Gram statistics from real velocity fields."""
import argparse,hashlib,json,os,time
import numpy as np
import pandas as pd
import torch
from issued import HERE,CACHE,bundle,SOURCES
from reverse_net import Reverse
from observer_field import prepared,Repair,tile,rms,output
from fit_state import device
from state_data import file_hash
from fit_reverse import rates
def load_reverse(track):
    with torch.inference_mode(False):
        n=Reverse().cuda().eval()
        n.load_state_dict(torch.load(HERE/f'reverse_{track}.pt',map_location='cpu'));return n.requires_grad_(False)
def kind(arm):return arm if arm in ('persistence','raw','history') else 'signed'
@torch.no_grad()
def cache(role,track,mode,flip=False):
    base_path=HERE/(role+'_identity.json')
    if not base_path.exists():bundle(role)
    ids=[file_hash(base_path),file_hash(HERE/'observer_field.py'),file_hash(HERE/'reverse_net.py'),file_hash(HERE/f'reverse_{track}.pt')]
    if flip:ids=ids+['reflect-native-deviation-v1']
    key=hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
    dest=CACHE/'statistics'/f'{role}_{track}_{mode}_{key}.pt';dest.parent.mkdir(exist_ok=True)
    if dest.exists():return torch.load(dest,map_location='cpu')
    pack=bundle(role);x,z,y=pack['data'];rev=load_reverse(track);parts=[]
    for i in range(0,len(x),4):
        sl=slice(i,i+4);fields=z[sl].cuda()
        if flip:
            fields=fields.clone()
            for j,k in ((4,3),(5,2),(6,0)):fields[:,:,j]=2*fields[:,:,k]-fields[:,:,j]
        f,p,b=prepared(x[sl].cuda(),fields,rev,mode);e=tile(y[sl].cuda()-b)
        g=p@p.transpose(-1,-2)/512;d=(e[...,None,:]*p).mean(-1);er=e.square().mean(-1)
        parts.append([t.cpu() for t in (f,g,d,er)])
    data=dict(rows=pack['rows'],parts=[torch.cat(col) for col in zip(*parts)],identity=ids)
    tmp=dest.with_suffix('.'+str(os.getpid())+'.part');torch.save(data,tmp);tmp.replace(dest)
    return data

def risk(net,ds,ix):
    f,g,d,e=(z[ix].cuda() for z in ds['parts'])
    w=net(f);dot=(d*w).sum(-1);en=(w[...,None,:]@g@w[...,None])[...,0,0]
    return e-2*dot+en,e,dot,en,w
def units(data):
    r=pd.DataFrame(data['rows']);r['mse']=data['parts'][-1].flatten(1).mean(1).numpy()
    return r.groupby(['domain','file']).mse.mean().groupby('domain').mean()
@torch.no_grad()
def assess(net,ds):
    rec=[]
    for role,b in ds.items():
        for i in range(0,len(b['rows']),10):
            sl=slice(i,i+10);e,base,dot,en,coeff=risk(net,b,sl)
            stats=torch.stack([a.flatten(1).mean(1) for a in (e,base,e[:,:1],e[:,-1:],dot,en,coeff.square())],1).tolist()
            for r,vals in zip(b['rows'][sl],stats):rec.append(dict(**r,role=role,**dict(zip(('mse','base','early4','late4','dot','energy','coeff_power'),vals))))
    tab=pd.DataFrame(rec)
    by=tab.groupby(['role','domain','file'])[['mse','base']].mean().groupby(['role','domain']).mean()
    score=float(np.log((by.mse/by.base).groupby('role').mean()).mean())
    return score,tab

def fit(track,arms,seeds,steps,provider=cache,treatment=''):
    device()
    tr=['fit','sim_fit'];va=['source_selection','sim_validation']
    if track=='expanded':tr+=['train'];va+=['valid']
    for mode in sorted(set(kind(a) for a in arms)):
        ds={r:provider(r,track,mode) for r in tr+va}
        prob={r:rates(ds[r]['rows']) for r in tr}
        scale={r:torch.tensor(pd.DataFrame(ds[r]['rows']).domain.map(units(ds[r])).to_numpy(),device='cuda') for r in tr}
        for arm in arms:
            if kind(arm)!=mode:continue
            for seed in seeds:
                torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Repair(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001)
                label=f'{track}{treatment}_{arm}_{seed}_{steps}';best=np.inf;logs=[];started=time.monotonic()
                for it in range(steps+1):
                    rec=dict(update=it)
                    if it%150==0 or it==steps:
                        s,out=assess(net,{r:ds[r] for r in va});rec['validation']=s
                        if it==0:assert np.allclose(out.mse,out.base,rtol=0,atol=0)
                        if s<best:
                            best=s;out.to_csv(HERE/(label+'_windows.csv.gz'),index=False)
                            torch.save(dict(weights=net.state_dict(),selected=it,criterion=s,arm=arm,track=track,treatment=treatment,budget=steps,seed=seed),HERE/(label+'.pt'))
                    if it<steps:
                        losses=[];parts=[]
                        for r in tr:
                            ix=rng.choice(len(prob[r]),12//len(tr),p=prob[r]);e,_,dp,en,w=risk(net,ds[r],ix)
                            losses.append((e.flatten(1).mean(1)/scale[r][ix]).mean())
                            parts.append(torch.stack([a.mean() for a in (e,e[:,:1],e[:,-1:],en,dp,w.square())]))
                        loss=torch.stack(losses).mean();opt.zero_grad();loss.backward()
                        hg=net.mlp[0].weight.grad.norm();rec['hidden_grad']=float(hg)
                        if it==1:assert hg>0
                        rec['grad']=float(torch.nn.utils.clip_grad_norm_(net.parameters(),3));rec['objective']=float(loss)
                        rec.update(zip(('mse','early4','late4','energy','dot','coef_energy'),torch.stack(parts).mean(0).tolist()))
                        opt.param_groups[0]['lr']=.001 if it<steps*2/3 else .00025;opt.step()
                    logs.append(rec)
                pd.DataFrame(logs).to_csv(HERE/(label+'_curve.csv'),index=False)
                print(label,best,round(time.monotonic()-started,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['wake','expanded']);p.add_argument('--arms',nargs='+',default=['signed','power','library','persistence','raw','history'])
    p.add_argument('--seeds',type=int,nargs='+',default=[42]);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();fit(a.track,a.arms,a.seeds,a.steps)
