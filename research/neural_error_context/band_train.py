"""Source-balanced training and raw held-file scoring for the scale-dependent field update."""
import argparse
import json
import time
import sys
import pandas as pd
import numpy as np
import torch
from dataset_v5 import ROOT,LOCAL,iterdata,Reference,file_hash
from spectral_history import SpectralHistory
from spectral_state import prior_fields
from transport_stencil import blocks
from band_transfer import analyse,coeff,BandHead,deploy
from project_train import weights
from fit_state import device
sys.path.insert(0,str(ROOT/'signed/mixed_source'));sys.path.insert(1,str(ROOT/'signed'))
from field import MixedField

def frozen():
    n=MixedField('signed').cuda().eval()
    n.load_state_dict(torch.load(ROOT/'signed/mixed_source/mixed_signed_42_1500.pt')['weights'])
    return n
@torch.inference_mode()
def prepare(role,noq):
    folder=LOCAL/'band';folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{role}_hide{int(noq)}.pt'
    identity=[file_hash(ROOT/s) for s in ('band_transfer.py','band_train.py','signed/mixed_source/mixed_signed_42_1500.pt','spec_x_only_orig_42.pt','dataset_v5.py')]
    if role.startswith('sim_'):identity+=[file_hash(ROOT/(role+'_lineage.json')),file_hash(ROOT/(role+'_cache.json'))]
    if path.exists():
        o=torch.load(path)
        if o['identity']==identity:return o['data'],o['rows']
    hist=SpectralHistory();ref=Reference();base=frozen();arrays=[];rows=[]
    for raw,meta in iterdata(role):
        x,b,v,y=[raw[k].cuda() for k in ('x','b','v','y')];q=ref(x,b,v)
        h,e=prior_fields(hist.hist,x);s=hist.from_prior(x,h,e);a=base(x,q,h,e,s)
        by,(mat,zones)=analyse(x,q,s,a,noq)
        target=coeff(blocks(y-a),mat);fs=[];gs=[];ds=[]
        for (f,p),zone in zip(by,zones):
            truth=target[...,zone].flatten(-2);fs.append(f);gs.append(p@p.transpose(-1,-2)/128)
            ds.append((p*truth[...,None,:]).sum(-1)/128)
        refs=torch.stack([(k-y).square().flatten(1).mean(1) for k in (a,s,q,e,h)],1)
        arrays.append([value.cpu() for value in (torch.stack(fs,-2),torch.stack(gs,-3),torch.stack(ds,-2),blocks(y-a).square().mean(-1),refs)]);rows+=meta
    arr=[torch.cat(col) for col in zip(*arrays)]
    torch.save(dict(data=arr,rows=rows,identity=identity),path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    return arr,rows

def risk(net,arr,ix):
    f,g,d,base=[a[ix].cuda() for a in arr[:4]]
    a=net(f);dot=(a*d).sum((-1,-2));energy=(a[...,None,:]@g@a[...,None])[...,0,0].sum(-1)
    return base+energy-2*dot,dot,energy

def grouped(meta,arr):
    tab=pd.DataFrame(meta);tab[['a','s','q','e','h']]=arr[-1].cpu().numpy()
    return tab.groupby(['domain','file'])[['a','s','q','e','h']].mean().groupby('domain').mean().min(axis=1)

@torch.no_grad()
def assess(n,data,roles):
    parts=[];criteria=[]
    for r in roles:
        arr,ids=data[r]
        val=[]
        for ix in np.array_split(np.arange(len(ids)),max(1,len(ids)//8)):
            rr=risk(n,arr,ix)
            val+=torch.stack([x.flatten(1).mean(1) for x in rr]+[rr[0][:,:5].flatten(1).mean(1),rr[0][:,-5:].flatten(1).mean(1)],1).cpu().tolist()
        tab=pd.DataFrame(ids).assign(role=r)
        tab[['mse','dot','energy','early','late']]=val
        tab[['a','s','q','e','h']]=arr[-1].cpu().numpy()
        den=grouped(ids,arr);avg=tab.groupby(['domain','file']).mse.mean().groupby('domain').mean()
        criteria.append(float((avg/den).mean()));parts.append(tab)
    return float(np.log(criteria).mean()),criteria,pd.concat(parts)

def train(arms,seeds,steps):
    device();tr=['fit','sim_fit'];va=['source_selection','sim_validation']
    for hide in sorted({m=='no_q' for m in arms}):
        d={r:prepare(r,hide) for r in tr+va};pr={r:weights(d[r][1]) for r in tr};sc={}
        for r in tr:
            a,rows=d[r];ca=grouped(rows,a)
            sc[r]=torch.from_numpy(pd.DataFrame(rows).domain.map(ca).to_numpy()).float().cuda()
        for arm in arms:
            if (arm=='no_q')!=hide:continue
            for seed in seeds:
                torch.manual_seed(seed);rng=np.random.default_rng(seed);n=BandHead(arm).cuda();o=torch.optim.AdamW(n.parameters(),lr=.0015)
                best=np.inf;log=[];t0=time.monotonic();name=f'band_{arm}_{seed}'
                for j in range(steps+1):
                    line=dict(step=j)
                    if j%150==0 or j==steps:
                        val,ss,tab=assess(n,d,va);line.update(validation=val,source_selection=ss[0],sim_validation=ss[1])
                        if val<best:
                            best=val;tab.to_csv(ROOT/(name+'_source.csv'),index=False);torch.save(dict(weights=n.state_dict(),selected=j,criterion=best,seed=seed,steps=steps),ROOT/(name+'.pt'))
                    if j<steps:
                        ls=[];dots=[];ens=[]
                        for r in tr:
                            arr,rows=d[r];ix=rng.choice(len(rows),4,p=pr[r]);er,dot,en=risk(n,arr,ix)
                            ls.append((er.flatten(1).mean(1)/sc[r][ix]).mean());dots.append(dot.mean());ens.append(en.mean())
                        loss=torch.stack(ls).mean();o.zero_grad();loss.backward();grad=torch.nn.utils.clip_grad_norm_(n.parameters(),3)
                        o.param_groups[0]['lr']=.0015 if j<steps*2/3 else .0004;o.step()
                        line.update(loss=float(loss),grad=float(grad),dot=float(torch.stack(dots).mean()),energy=float(torch.stack(ens).mean()))
                    log.append(line)
                pd.DataFrame(log).to_csv(ROOT/(name+'_curve.csv'),index=False)
                print(name,best,time.monotonic()-t0,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['signed','band','blend','square','no_q']);p.add_argument('--seeds',nargs='+',type=int,default=[42]);p.add_argument('--steps',type=int,default=1500);a=p.parse_args();train(a.arms,a.seeds,a.steps)
