"""Unselected physical, lead and regional scoring, retaining original per-window predictions' scores."""
import argparse
import json
import pandas as pd
import torch
from external_data import ROOT,CACHE
from fit_state import device
from state_data import file_hash
from common import legal
from campaign_tables import paired
from physical_metrics import rows
from evaluate_v2 import Evaluator
from law import Law
from mean.mean_model import restore
from issue_risk import GlobalRisk,inputs,restore_parts

ARMS=['full','no_risk','history_only','x_only']
class GlobalForecast:
    def __init__(self,arms=ARMS,seeds=(42,43,44)):
        self.hist=restore_parts('learned_risk',42)
        self.scale=Law('separable');self.center=restore('biv',42,2250)
        self.nets={}
        for a in arms:
            for s in seeds:
                net=GlobalRisk(a).cuda().eval()
                net.load_state_dict(torch.load(ROOT/f'issue_risk_{a}_{s}.pt',map_location='cpu')['weights'])
                self.nets[a,s]=net

    def from_reference(self,x,q):
        f,p,emp=inputs(self.hist,x,q)
        preds={'history':p[:,:,1],'biv':q,'empirical':emp}
        weights={}
        for (a,s),net in self.nets.items():
            name=f'{a}_{s}'
            preds[name]=net.issue(f,p)
            weights[name]=net(f)
        return preds,weights

@torch.inference_mode()
def run(ph):
    device();net=GlobalForecast()
    scores=[];weights=[];ev=Evaluator('global');single=[]
    for j,r in enumerate(json.loads((ROOT/f'{ph}_cache.json').read_text())['records']):
        f=CACHE/ph/r['cache'];assert file_hash(f)==r['sha256']
        d=torch.load(f,map_location='cuda');x=d['x'];v=d['v'];y=d['y'];z=legal(x,d['b'],v);s=net.scale.scale(z)
        q=v+net.center.location(z,s)
        preds,w=net.from_reference(x,q)
        preds.update(native=d['b'],strong=v,simple=d['simple'],linear=d['linear'],mean=x.mean(2,keepdim=True).expand_as(x),last=x[:,:,-1:].expand_as(x))
        meta=[dict(split=r['domain'],file=r['file'],group=r['group'],origin=o) for o in r['origins']]
        for arm,p in preds.items():scores.extend(rows(meta,arm,p,y,v))
        for arm,k in w.items():
            for m,vec in zip(meta,k.mean((1,2)).tolist()):weights.append(dict(**m,arm=arm,**dict(zip(['q','h','mean','last','drift','level','increment','spectral'],vec))))
        noise=net.scale.sample(s,32,torch.Generator(device='cuda').manual_seed(54819+j))
        for arm in ['full_42','x_only_42','no_risk_42','history','biv','empirical']:
            field=noise+preds[arm]-v
            ev.ensemble(meta,arm,field,y-v,[32])
            for row,loss in zip(meta,(field[0]-(y-v)).square().flatten(1).mean(1).tolist()):single.append(dict(**row,arm=arm,mse=loss))
    raw=pd.DataFrame(scores)
    for kind,tab in [('leads',raw),('weights',pd.DataFrame(weights)),('queries',pd.DataFrame(ev.out)),('fields',pd.DataFrame(ev.fields)),('single',pd.DataFrame(single))]:tab.to_csv(ROOT/f'{ph}_global_{kind}.csv.gz',index=False)
    df=pd.concat([raw,*[raw[raw.arm.isin([f'{arm}_{s}' for s in (42,43,44)])].assign(arm=arm) for arm in ARMS]])
    metrics=['mse','dynamic','mean_field','lag1','lag4','fluct_corr','fluctuation']
    df.groupby(['split','file','arm'])[metrics].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{ph}_global_scores.csv')
    res=[]
    for dom,blk in df.groupby('split'):
        for seg,data in [('all',blk),('first',blk[blk.lead==1]),('first5',blk[blk.lead<=5]),('last5',blk[blk.lead>15])]:
            for metric in (metrics[:5] if seg=='all' else ['mse']):
                z=data.groupby(['file','arm'])[metric].mean().unstack()
                for base in [*ARMS[1:],'history','biv','empirical','native','strong','simple','linear','mean','last']:
                    res.append(dict(split=dom,segment=seg,metric=metric,arm='full',baseline=base,**paired(z.full,z[base])))
    pd.DataFrame(res).to_csv(ROOT/f'{ph}_global_pairs.csv',index=False)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('ph',nargs='+')
    for phase in parser.parse_args().ph:run(phase)
