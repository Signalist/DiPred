"""Evaluate the source-frozen combination on source plus explicitly open development domains."""
import json
import hashlib
import numpy as np
import pandas as pd
from risk_net import HERE,PrefixRisk,torch
from train_rel import batch,views
from prefix_reliability import Reliability
from fit_state import device
from state_data import file_hash
from common import legal
from law import Law
from mean.mean_model import restore
from external_data import CACHE,ROOT
from physical_metrics import rows as metrics

def pair(a,b):
    s=pd.concat([a.rename('ref'),b.rename('score')],axis=1,join='inner').dropna()
    v=s.to_numpy();rng=np.random.default_rng(6249);ii=rng.integers(0,len(v),(5000,len(v)))
    g=100*(1-v[:,1].mean()/v[:,0].mean())
    boot=100*(1-v[ii,1].mean(1)/v[ii,0].mean(1));lo,hi=np.quantile(boot,[.025,.975])
    return dict(gain=g,lo=lo,hi=hi,wins=int((v[:,1]<v[:,0]).sum()),n=len(v),mse=v[:,1].mean(),base=v[:,0].mean())
@torch.inference_mode()
def main(family='base'):
    device();prefix='' if family=='base' else family+'_'
    lock=json.loads((HERE/('freeze.json' if family=='base' else family+'_issuance.json')).read_text())
    nets={}
    for name,info in lock['models'].items():
        path=HERE/info['filename'];assert file_hash(path)==info['sha256']
        ck=torch.load(path,map_location='cuda')
        if ck['arm'].startswith('trend') or ck['arm']=='hist_clean':
            from trend_net import TrendMix
            n=TrendMix(ck['arm']).cuda().eval()
        elif ck['arm'].startswith('phase'):
            from phase_gate import PhaseGate
            n=PhaseGate(ck['arm']).cuda().eval()
        elif ck['arm'].startswith('anchor_'):
            from anchored_risk import AnchoredRisk
            n=AnchoredRisk(ck['arm']).cuda().eval()
        else:
            n=PrefixRisk(ck['arm']).cuda().eval()
        n.load_state_dict(ck['weights']);nets[name]=n
    baseline=Reliability('learned').cuda().eval();baseline.load_state_dict(torch.load(ROOT/'prefix_learned_42.pt')['weights'])
    weights=torch.as_tensor(lock['global_weights'],device='cuda',dtype=torch.float32)
    leads=[];windows=[]
    def add(x,q,y,meta):
        mean=x.mean(2,keepdim=True)
        last=x[:,:,-1:];d=last-mean
        fields=dict(biv=q,last=last.expand_as(x),mean=mean.expand_as(x),previous=baseline(x,q),
                    global_ls=mean+weights[None,:,:,0,None,None]*d+weights[None,:,:,1,None,None]*(q-mean))
        flat=lambda t:t.flatten(1).mean(1)
        extras={}
        for name,net in nets.items():
            details=net(x,q,True);pred,w,alpha=details[:3];fields[name]=pred
            h=mean+(details[3] if len(details)==5 else alpha*d)
            actual=(y-h);delta=q-h
            # Future-dependent diagnostics, never used to compute the forecast.
            rho=flat(actual*delta);power=flat(delta.square())
            extras[name]=torch.stack([flat(w),flat(alpha),flat(w.square()),rho,power,
                          flat((y-h).square()),flat(actual*delta*w),flat((w*delta).square())],1).cpu().tolist()
        for name,out in fields.items():
            vals=metrics(meta,name,out,y,q);leads.extend(vals)
            if name in extras:
                for row,v in zip(meta,extras[name]):
                    windows.append(dict(**row,arm=name,**dict(zip(['trust','hist_last_coef','trust2','oracle_dot',
                        'q_disagreement','history_risk','learned_alignment','learned_power'],v))))
    x,q,y,meta=batch('source_selection')
    for i in range(0,len(x),5):
        for kind in ('nominal','slow','noise'):
            h,r,t=views(x[i:i+5],q[i:i+5],y[i:i+5],torch.Generator(device='cuda').manual_seed(11829+i),kind)
            add(h,r,t,[dict(domain='source_'+kind,file=a['file'],group=str(a['re']),origin=a['origin']) for a in meta[i:i+5]])
    model=restore('biv',42,2250);law=Law('separable')
    for phase in ['confirm','foil']:
        assert phase in lock['opened_development_only']
        for rec in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
            path=CACHE/phase/rec['cache'];assert file_hash(path)==rec['sha256']
            data=torch.load(path,map_location='cuda');x,b,v,y=[data[k] for k in ('x','b','v','y')]
            z=legal(x,b,v);q=v+model.location(z,law.scale(z))
            add(x,q,y,[dict(domain=rec['domain'],file=rec['file'],group=str(rec['group']),origin=o) for o in rec['origins']])
    d=pd.DataFrame(leads)
    d.to_csv(HERE/(prefix+'leads.csv.gz'),index=False);pd.DataFrame(windows).to_csv(HERE/(prefix+'weights.csv.gz'),index=False)
    tab=d.groupby(['domain','arm','file']).mean(numeric_only=True)
    tab.groupby(level=[0,1]).mean().to_csv(HERE/(prefix+'scores.csv'))
    d.groupby(['domain','group','arm','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/(prefix+'conditions.csv'))
    pairs=[]
    for dom in tab.index.get_level_values(0).unique():
        dt=tab.loc[dom]
        for name in dt.index.get_level_values(0).unique():
            for ref in ['biv','mean','last','previous','global_ls','free_42','population_42','risk_42']:
                if ref!=name:
                    pairs.append(dict(domain=dom,arm=name,ref=ref,**pair(dt.loc[ref].mse,dt.loc[name].mse)))
    pd.DataFrame(pairs).to_csv(HERE/(prefix+'pairs.csv'),index=False)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--family',choices=['base','trend','anchor','phase','history'],default='base')
    main(parser.parse_args().family)
