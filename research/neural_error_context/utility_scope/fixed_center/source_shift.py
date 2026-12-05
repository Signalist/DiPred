"""Source-family removal test for the incremental information of a DiPred-dependent direction."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from issue_fixed import ROOT,FixedHead
from fixed_history.core import FixedHistory
from score_panel import SevenBank,MatchedAffineIssue
from fast_issue import FastCombination
from network import representation
from dataset_v5 import iterdata
from fit_state import device
HERE=Path(__file__).resolve().parent
@torch.inference_mode()
def moments(roles,destination):
    raw=FastCombination();banker=SevenBank();h=FixedHistory()
    aff=MatchedAffineIssue(1200);signed=FixedHead();arr=[]
    for role in roles:
        if role in ('well_confirmation','well_replication','seoul','convection'):
            if role=='seoul':
                from seoul_panel import iteration
                stream=iteration()
            elif role=='convection':
                from cohorts.rayleigh.rb_panel import iteration
                stream=iteration()
            else:
                from panel_data import iteration
                stream=iteration(role.split('_',1)[1])
            stream=((dict(obs,y=y),meta) for obs,y,meta in stream)
        else:stream=iterdata(role)
        for obs,meta in stream:
            x,b,v,y=(obs[k].cuda() for k in ('x','b','v','y'))
            library=raw(x,b,v,['fforma6','empirical','level_ar'])
            z=banker(x,b,v);c=aff.from_fields(x,z);f,p,_=representation(x,z,'full')
            full=signed.from_features(c,f,p);history=h.from_bank(x,z)
            ff=library['fforma6']
            # A single equal-size extra direction: history AR, or full minus history-refit.
            dirs=torch.stack([history-ff,library['empirical']-ff,z[:,:,2]-ff,library['level_ar']-ff,full-history],1)
            g=dirs.flatten(2);r=(y-ff).flatten(1);n=g.shape[-1]
            gram=g@g.transpose(1,2)/n;ds=(g*r[:,None]).mean(-1)
            base=r.square().mean(-1)
            # Context depends on X alone, shared across all controls.
            var=(x-x.mean(2,True)).square().flatten(1).mean(1).clamp_min(1e-12)
            pace=x.diff(dim=2).square().flatten(1).mean(1)/var
            drift=(x[:,:,-1]-x[:,:,0]).square().flatten(1).mean(1)/var
            fs=torch.stack([var.log(),pace.clamp_min(1e-12).log(),drift.clamp_min(1e-12).log()],1)
            for i,row in enumerate(meta):
                line=dict(**row,role=role,base=float(base[i]))
                line.update({f'c{k}':float(fs[i,k]) for k in range(3)})
                for j in range(5):
                    line[f'd{j}']=float(ds[i,j])
                    for k in range(5):line[f'g{j}{k}']=float(gram[i,j,k])
                arr.append(line)
    pd.DataFrame(arr).to_csv(HERE/destination,index=False)

def get(d,idx):
    a=d[[f'd{i}' for i in idx]].to_numpy()
    g=d[[f'g{i}{j}' for i in idx for j in idx]].to_numpy().reshape(len(d),len(idx),len(idx))
    return g,a

def train(tr,val,idx):
    count=tr.groupby(['domain','file']).origin.transform('size')
    files=tr.groupby('domain').file.transform('nunique')
    risk=tr.groupby(['domain','file']).base.mean().groupby('domain').mean()
    # Match normalized source-family exposure; every training family has equal mass.
    w=(1/(count*files*tr.domain.map(risk))).to_numpy();w/=w.sum()
    x=tr[['c0','c1','c2']].to_numpy();mu=w@x;std=(w@(x-mu)**2).clip(1e-6)**.5
    def features(d):return np.column_stack([np.ones(len(d)),((d[['c0','c1','c2']].to_numpy()-mu)/std).clip(-4,4)])
    phi=features(tr);g,target=get(tr,idx)
    A=np.einsum('n,nk,nl,nij->kilj',w,phi,phi,g).reshape(4*len(idx),-1)
    rhs=np.einsum('n,nk,ni->ki',w,phi,target).ravel()
    # Same trace-relative penalty in each fit; coefficients remain signed.
    coef=np.linalg.solve(A+.03*np.trace(A)/len(A)*np.eye(len(A)),rhs).reshape(4,len(idx))
    pv=features(val)@coef;gv,dv=get(val,idx)
    return val.base.to_numpy()-2*(pv*dv).sum(1)+np.einsum('ni,nij,nj->n',pv,gv,pv)

def analyze(external=False):
    d=pd.read_csv(HERE/'shift_moments.csv.gz')
    tr=d[d.role.isin(['fit','sim_fit'])];va=d[~d.role.isin(['fit','sim_fit'])]
    if external:va=pd.read_csv(HERE/'shift_external_moments.csv.gz')
    results=[]
    for (role,dom),v in va.groupby(['role','domain']):
        designs=[('all_source_families',tr)] if external else [('all_source_families',tr),('without_target_family',tr[tr.domain!=dom])]
        for kind,t in designs:
            vv=v[['file','group','origin','rate','domain','base']].copy()
            vv['design']=kind;vv['role']=role
            for arm,idx in [('history3',[0,1,2]),('history4',[0,1,2,3]),('native4',[0,1,2,4]),('native5',[0,1,2,3,4])]:
                vv[arm]=train(t,v,idx)
            results.append(vv)
    prefix='shift_external' if external else 'shift'
    out=pd.concat(results);out.to_csv(HERE/(prefix+'_windows.csv.gz'),index=False)
    cols=['base','history3','history4','native4','native5']
    out.groupby(['role','domain','design','file'])[cols].mean().groupby(['role','domain','design']).mean().to_csv(HERE/(prefix+'_domains.csv'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse',action='store_true');p.add_argument('--external',action='store_true');a=p.parse_args();device()
    if not a.reuse:
        if a.external:moments(('well_confirmation','well_replication','seoul','convection'),'shift_external_moments.csv.gz')
        else:moments(('fit','sim_fit','source_selection','sim_validation'),'shift_moments.csv.gz')
    analyze(a.external)
