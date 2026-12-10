"""Can two legal consistency signals warn of a harmful mean correction?

Retrospective diagnostic of Q1--3 only. Train on source selection, perform
leave-file-out validation there, and issue on other regimes without refitting.
The probe never chooses a model or changes a forecast.
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from common import load,legal
from budget_lib import restored,WidthVelocity
from fit_state import device
from law import Law
from state_data import file_hash
from queries import query
from transfer import ROOT,CACHE
from transport import draw

FEATURES=['energy','seed_disagreement','centre_disagreement','direct_overlap']


@torch.inference_mode()
def collect():
    device()
    law=Law('separable')
    models=[restored('correlated',72,'full',4800),WidthVelocity(72).cuda().eval()]
    models[1].load_state_dict(torch.load(ROOT/'budget_correlated_72_full_seed43_4800.pt')['weights'])
    unit=torch.load(ROOT.parent/'conditional_residual_transport/audit_scalar.pt',map_location='cuda')['query_unit'][:3]
    records=[]
    def measure(z,err,meta,noise_seed):
        n=len(z)
        m=z[:,:2,None]*.1
        hist,ref,cor=z[:,2:].reshape(n,3,2,20,32,64).unbind(1)
        x=hist*.02+m;v=ref*.02+m;b=v-cor*.02
        alt=legal(x,b,b)
        # One frozen DiPred forecast. Both centres are computed from it.
        def issued(z,model):
            s=law.scale(z)
            e0=law.sample(s,8,torch.Generator(device='cuda').manual_seed(noise_seed))
            return query(draw(model,z,s,torch.cat((e0,-e0)),4).mean(0))[:,:3]/unit
        a=issued(z,models[0]); alt_a=issued(alt,models[0]); repeat=issued(z,models[1])
        target=query(err)[:,:3]/unit
        vec=dict(energy=a.square().mean(1),seed_disagreement=(a-repeat).square().mean(1),
             centre_disagreement=(a-alt_a).square().mean(1),direct_overlap=(a*query(v-b)[:,:3]/unit).mean(1),
             net=(2*a*target-a.square()).mean(1))
        for i,row in enumerate(meta):
            records.append(dict(**row,**{k:float(val[i]) for k,val in vec.items()}))
    for role in ['source_selection','development','historical']:
        d=load(role)
        for j in range(0,len(d['rows']),2):
            sl=slice(j,j+2);measure(d['z'][sl].cuda(),d['e'][sl].cuda(),[dict(split=role,**r) for r in d['rows'][sl]],71177+j)
    for j,r in enumerate(json.loads((ROOT/'transfer_cache.json').read_text())['rows']):
        path=CACHE/r['cache'];assert file_hash(path)==r['sha256']
        p=torch.load(path,map_location='cuda')
        measure(legal(p['x'],p['b'],p['v']),p['y']-p['v'],[dict(split=r['domain'],file=r['file'],origin=o) for o in r['origins']],71177+j)
    return pd.DataFrame(records)


def predict(train,test):
    x=train[FEATURES].to_numpy();y=train.net.to_numpy()
    # Smooth positive features and the signed overlap, then use unit ridge.
    scale=np.maximum(np.abs(x).mean(0),1e-8)
    transform=lambda a: np.arcsinh(a/scale)
    z=transform(x)
    mu=z.mean(0);std=z.std(0).clip(1e-5)
    h=(z-mu)/std
    w=np.linalg.solve(h.T@h+len(h)*np.eye(h.shape[1]),h.T@(y-y.mean()))
    return y.mean()+(transform(test[FEATURES].to_numpy())-mu)/std@w


if __name__=='__main__':
    data=collect();data.to_csv(ROOT/'alignment_probe_windows.csv.gz',index=False)
    files=data.groupby(['split','file'])[FEATURES+['net']].mean().reset_index()
    source=files[files.split=='source_selection']
    results=[]
    for role,g in files.groupby('split'):
        g=g.copy()
        if role=='source_selection':
            g['prediction']=[predict(source[source.file!=f],g[g.file==f])[0] for f in g.file]
        else: g['prediction']=predict(source,g)
        g['constant']=source.net.mean() if role!='source_selection' else [(source[source.file!=f].net.mean()) for f in g.file]
        results.append(g)
    results=pd.concat(results);results.to_csv(ROOT/'alignment_probe_files.csv',index=False)
    rows=[]
    for role,g in results.groupby('split'):
        rho=spearmanr(g.prediction,g.net)[0]
        rows.append(dict(split=role,files=len(g),actual_positive=(g.net>0).sum(),forecast_positive=(g.prediction>0).sum(),
                         correct_sign=((g.prediction>0)==(g.net>0)).mean(),constant_correct=((g.constant>0)==(g.net>0)).mean(),
                         spearman=rho,rmse=np.sqrt(((g.net-g.prediction)**2).mean()),constant_rmse=np.sqrt(((g.net-g.constant)**2).mean())))
    pd.DataFrame(rows).to_csv(ROOT/'alignment_probe_summary.csv',index=False)
