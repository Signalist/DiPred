"""File-weighted held evaluation of stage correlations and signed forecast actions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from probe_native import DEST,HERE,ROLES,file_hash,device

COR_MODES={'physical':list(range(5)),'stage_power':list(range(11)),
           'stage_relation':list(range(17)),'shuffled_relation':list(range(11))+list(range(17,23))}
ACTIONS={'unchanged':[],'native':[0],'physical_relation':[0,1],'stage_relation':[0,2],'shuffled_relation':[0,3]}
RIDGE=.03

def load(role):
    p=DEST/f'{role}.pt'
    ref=json.loads((HERE/f'{role}_identity.json').read_text())
    assert file_hash(p)==ref['cache_sha']
    a=torch.load(p,map_location='cpu')
    assert a['identity']=={k:v for k,v in ref.items() if k!='cache_sha'}
    f=pd.DataFrame(a['rows'])
    nw=f.groupby(['domain','file']).file.transform('size')
    ng=f.groupby('domain').file.transform('nunique')
    w=1/(nw*ng*f.domain.nunique())
    return f,a['raw'],w.to_numpy()

@torch.no_grad()
def fit_corr(sets):
    moments=[]
    for f,t,weight in sets:
        for i in range(0,len(weight),20):
            idx=slice(i,i+20)
            x=t['cor_features'][idx].flatten(1,-2).cuda()
            y=t['cor_target'][idx].flatten(1).cuda()
            x=torch.cat((torch.ones_like(x[...,:1]),x),-1).double()
            w=torch.tensor(weight[idx],device='cuda',dtype=torch.float64)
            m=torch.einsum('n,nka,nkb->ab',w,x,x)/x.size(1)
            yy=torch.einsum('n,nka,nk->a',w,x,y.double())/x.size(1)
            moments.append((m.cpu().numpy(),yy.cpu().numpy()))
    m=sum(t[0] for t in moments);v=sum(t[1] for t in moments)
    mu=m[0,1:]/m[0,0]
    sig=np.maximum(m.diagonal()[1:]/m[0,0]-mu**2,1e-8).clip(1e-8)**.5
    out={}
    for arm,feat in COR_MODES.items():
        cols=[0]+[j+1 for j in feat]
        sub=m[np.ix_(cols,cols)]
        c=np.eye(len(cols))
        c[0,1:]=-mu[feat]/sig[feat]
        c[np.arange(1,len(cols)),np.arange(1,len(cols))]=1/sig[feat]
        reg=np.eye(len(cols))*RIDGE*m[0,0]
        reg[0,0]=1e-10
        beta=np.linalg.solve(c.T@sub@c+reg,c.T@v[cols])
        out[arm]={'features':feat,'beta':(c@beta).tolist()}
    return out

@torch.no_grad()
def fit_actions(sets):
    acc=[];vec=[]
    for f,t,w in sets:
        q=t['base'].mean((1,2)).numpy()
        scale=(pd.DataFrame({'domain':f.domain,'file':f.file,'risk':q})
               .groupby(['domain','file']).risk.mean().groupby('domain').mean())
        coeff=torch.tensor(w/f.domain.map(scale).to_numpy().clip(1e-12))
        a=t['gram'].reshape(len(f),32,4,5,4,4).mean((1,3)).double()
        b=t['align'].reshape(len(f),32,4,5,4).mean((1,3)).double()
        acc.append((coeff[:,None,None,None]*a).sum(0).numpy())
        vec.append((coeff[:,None,None]*b).sum(0).numpy())
    G=sum(acc);A=sum(vec);out={}
    for arm,cols in ACTIONS.items():
        beta=np.zeros((4,4))
        if cols:
            for j in range(4):
                g=G[j][np.ix_(cols,cols)]
                reg=np.eye(len(cols))*(RIDGE*np.trace(g)/len(cols)+1e-11)
                beta[j,cols]=np.clip(np.linalg.solve(g+reg,A[j,cols]),-1,1)
        out[arm]=beta.tolist()
    return out

def association(f,sets,models):
    rows=[]
    for r,t in sets.items():
        tab,vals,_=t
        for mode,c in models.items():
            coef=torch.tensor(c['beta'])
            features=vals['cor_features'][...,c['features']]
            p=(features@coef[1:]+coef[0]).clamp(-1,1)
            y=vals['cor_target']
            y=y.reshape(len(tab),-1)
            p=p.reshape(len(tab),-1)
            cost=(p-y).square().mean(1)
            for j,row in tab.iterrows():rows.append(dict(row,model=mode,corr_mse=float(cost[j])))
    data=pd.DataFrame(rows)
    data.to_csv(HERE/'covariance_windows.csv.gz',index=False)
    return data

def actions(sets,weights):
    rows=[]
    for role,(f,val,_) in sets.items():
        for arm,w in weights.items():
            beta=torch.tensor(w).repeat_interleave(5,0)
            dot=(beta*val['align']).sum(-1)
            energy=torch.einsum('ta,nptab,tb->npt',beta,val['gram'],beta)
            risk=(val['base']+energy-2*dot).clamp_min(0)
            for j,row in f.iterrows():
                for k,(a,b,c,d) in enumerate(zip(risk[j].mean(0),val['base'][j].mean(0),energy[j].mean(0),dot[j].mean(0)),1):
                    rows.append(dict(row,model=arm,lead=k,mse=float(a),history_mse=float(b),energy=float(c),alignment=float(d)))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/'action_leads.csv.gz',index=False)
    return out

def summarize(d,metric,file):
    keys=['role','domain','file','model']
    full=d.groupby(keys)[metric].mean().unstack('model')
    out=[]
    for (r,g),block in full.groupby(level=['role','domain']):
        ref='physical' if metric=='corr_mse' else 'physical_relation'
        rng=np.random.default_rng(71)
        samples=rng.integers(0,len(block),size=(5000,len(block)))
        for a in block:
            q=block[a].values
            p=block[ref].values
            g0=100*(1-q.mean()/p.mean())
            ci=np.quantile(100*(1-q[samples].mean(1)/p[samples].mean(1)),[.025,.975])
            out.append(dict(role=r,domain=g,metric=metric,model=a,base=ref,files=len(q),value=q.mean(),
                            gain=g0,lo=ci[0],hi=ci[1],wins=int((q<p).sum())))
    pd.DataFrame(out).to_csv(HERE/file,index=False)

def main():
    device()
    allsets={r:load(r) for r in ROLES}
    source=[allsets[r] for r in ('fit','sim_fit')]
    val={r:allsets[r] for r in ('source_selection','sim_validation')}
    a=set((r.domain,r.file) for f,_,_ in source for _,r in f.iterrows())
    b=set((r.domain,r.file) for f,_,_ in val.values() for _,r in f.iterrows())
    assert not a&b
    rel=fit_corr(source);coeff=fit_actions(source)
    cov=association(allsets,val,rel)
    risks=actions(val,coeff)
    summarize(cov,'corr_mse','covariance_summary.csv')
    summarize(risks,'mse','action_summary.csv')
    q=risks.groupby(['role','domain','file','lead','model'])[['mse','history_mse','energy','alignment']].mean().groupby(level=['role','domain','lead','model']).mean()
    q.to_csv(HERE/'action_curves.csv')
    identity={r:file_hash(HERE/f'{r}_identity.json') for r in ROLES}
    (HERE/'readout.json').write_text(json.dumps(dict(correlation=rel,actions=coeff,identity=identity,code=file_hash(Path(__file__))),indent=2)+'\n')
    print('files',len(a),len(b),'windows',sum(len(f) for f,_,_ in source),sum(len(f) for f,_,_ in val.values()),flush=True)
if __name__=='__main__':main()
