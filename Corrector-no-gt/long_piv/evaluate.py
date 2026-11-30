"""Frozen autonomous releases; target arrays are opened only after the batch's policies have issued."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from flow import Native
from reliability.backbone import configure
from spatial_subspace.common import Background
from residual_evolution.intervention import Intervention
from residual_evolution.score import window_stats
from . import backbone, correction
from .io_data import CACHE, RESULTS, SEEDS
from .acquire import checksum
from .targets import COHORTS

SYSTEMS=('fno_cylinder','fno_naca','legacy_fno','legacy_dipred')
LEGACY=('native','background','center','plus','minus','energy','shuffle','early','late')
COMMON=('common_plus','common_minus','common_energy')
SP = (1,21,181,381,781)


class System:
    def __init__(self,name,seed):
        self.name=name
        self.legacy=name.startswith('legacy')
        self.model=Native() if name=='legacy_dipred' else backbone.load('cylinder' if name=='fno_cylinder' else 'naca',seed)
        if self.legacy:
            self.bg=Background()
            self.correct=Intervention('plus',seed)
            self.arms=LEGACY
        else:
            self.correct=correction.load(name[4:],seed)
            self.arms=correction.ARMS

    def initialize(self,observed,naca,horizon):
        self.gain=torch.ones_like(observed[:,:1,:1,:1,:1])
        if self.legacy and not naca:
            self.gain=self.bg.templates.speed.median()/observed.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt()
        self.x=observed*self.gain
        if self.legacy:
            self.mu=self.bg.memory(self.x)
            self.correct.initialize(self.x,self.mu,horizon)
        else:
            self.correct.begin(self.x,horizon)

    def issue(self,b,h,t,arm):
        if not self.legacy:
            return self.correct.issue(b,h,t,arm)
        if arm=='native':
            return b
        c=self.bg.correction(self.x,h,b,t,self.mu)
        if arm=='background':
            return b+c
        center,p,odd,d=self.correct.components(self.x,h,b,t,self.mu,c)
        if arm=='center':
            return b+center
        self.correct.arm=arm
        return b+(center+self.correct.effect(p,odd,d,t))


@torch.no_grad()
def predict(system,x,naca=False,horizon=800):
    system.initialize(x,naca,horizon)
    arms=system.arms
    histories={a:system.x for a in arms}
    preds={a:[] for a in (*arms,*COMMON)}
    for t in range(0,horizon,20):
        inputs=torch.cat([histories[a] for a in arms],0)
        # Keep the same per-example model for autonomous and common-history interventions.
        backbones=torch.cat([system.model(s.contiguous()) for s in inputs.split(12)],0).split(len(x))
        for arm,b in zip(arms,backbones):
            h=histories[arm]
            if arm=='center':
                for name in COMMON:
                    pred=system.issue(b,h,t,name.split('_')[1])
                    preds[name].append((pred/system.gain).cpu())
            v=system.issue(b,h,t,arm)
            histories[arm]=v.contiguous()
            preds[arm].append((v/system.gain).cpu())
    return {key:torch.cat(items,dim=2) for key,items in preds.items()}


def equality(preds,x):
    p=preds['center'].double()
    plus=preds['common_plus'].double()
    minus=preds['common_minus'].double()
    dims=(3,4,5)
    def shape(v):
        return v.reshape(len(v),2,-1,20,32,64)
    def energy(v):
        return (v-v.mean(3,keepdim=True)).square().mean(dims)
    plus,minus,p=map(shape,(plus,minus,p))
    unit=x.double().square().mean((2,3,4)).sqrt().clamp_min(1e-9)[:,:,None]
    mean_gap=((plus-minus).mean(3).square().mean((3,4)).sqrt()/unit).max().item()
    energy_gap=((energy(plus)-energy(minus)).abs()/unit.square()).max().item()
    norm=shape(preds['common_energy'].double())
    matched=((energy(plus)-energy(norm)).abs()/unit.square()).max().item()
    # Normalize by the observed scale; near-static late blocks can have vanishing energies.
    assert max(mean_gap,energy_gap,matched)<1e-4,(mean_gap,energy_gap,matched)
    return mean_gap,energy_gap,matched


@torch.no_grad()
def metrics(preds,x,y,keys):
    frames=[];windows=[]
    for arm,forecast in preds.items():
        assert forecast.shape==y.shape and torch.isfinite(forecast).all(),arm
        forecast=forecast.cuda(); target=y.cuda()
        pl=tl=x[:,:,-1].cuda()
        errors=(forecast-target).square().mean((1,3,4)).cpu().numpy()
        for i,key in enumerate(keys):
            frames.append(pd.DataFrame(dict(**key,arm=arm,lead=np.arange(1,801),mse=errors[i])))
        for j in range(0,800,20):
            v=forecast[:,:,j:j+20];actual=target[:,:,j:j+20]
            stats=window_stats(v,actual,pl,tl)
            mat=torch.stack(list(stats.values()),1).cpu().numpy()
            for row,key in zip(mat,keys):
                windows.append(dict(**key,arm=arm,first=j+1,**dict(zip(stats,row))))
            pl,tl=v[:,:,-1],actual[:,:,-1]
    return pd.concat(frames,ignore_index=True),pd.DataFrame(windows)


def arrays(directory,rows,label):
    output=[]
    for r in rows:
        p=directory/(r['item']+'-'+label+'.npy')
        assert checksum(p,'sha256')==r['prefix_sha256' if label=='x' else 'target_sha256']
        output.append(torch.from_numpy(np.load(p)))
    return torch.stack(output)


def run(domain,system_name,seed,batch=6):
    from .freeze import verified
    seal=verified()
    records=json.loads((RESULTS/f'sources_{domain}.json').read_text())
    assert {(r['file'],s) for r in seal['cohorts'][domain] for s in r['starts']}=={(r['file'],r['start']) for r in records}
    directory=CACHE/'confirm'/domain
    configure()
    system=System(system_name,seed)
    all_f=[];all_w=[];gaps=[];times=[]
    cheap=(system_name=='fno_cylinder' and seed==7)
    for i in range(0,len(records),batch):
        rows=records[i:i+batch]
        keys=[dict(file=r['file'],re=r['re'],start=r['start']) for r in rows]
        x=arrays(directory,rows,'x')
        begin=time.monotonic()
        released=predict(system,x.cuda(),domain=='naca')
        times.append(time.monotonic()-begin)
        gaps.append(equality(released,x))
        if cheap:
            released['persistence']=x[:,:,-1:].expand(-1,-1,800,-1,-1)
            released['prefix_mean']=x.mean(2,keepdim=True).expand(-1,-1,800,-1,-1)
        y=arrays(directory,rows,'y')
        f,w=metrics(released,x,y,keys)
        all_f.append(f);all_w.append(w)
    tag=f'{domain}_{system_name}_{seed}'
    for typ,parts in [('frames',all_f),('windows',all_w)]:
        dest=RESULTS/f'{typ}_{tag}.csv.gz'
        tmp=dest.with_suffix('.tmp.gz')
        pd.concat(parts,ignore_index=True).to_csv(tmp,index=False)
        tmp.replace(dest)
    audit=dict(domain=domain,system=system_name,seed=seed,records=len(records),batch=batch,
               max_normalized_common_mean_rms=float(np.max(gaps,0)[0]),
               max_normalized_common_energy_gap=float(np.max(gaps,0)[1]),
               max_normalized_matched_energy_gap=float(np.max(gaps,0)[2]),batch_release_seconds=times)
    (RESULTS/f'audit_{tag}.json').write_text(json.dumps(audit)+'\n')
    print(tag,len(records),round(sum(times),1),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--domains',nargs='+',default=COHORTS);ap.add_argument('--systems',nargs='+',default=SYSTEMS)
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=ap.parse_args()
    for domain in args.domains:
        for system in args.systems:
            for seed in args.seeds:
                run(domain,system,seed)
