"""Score reference reliability with an explicit X,q-only API and physical baselines."""
import argparse
import json
import pandas as pd
import torch
from common import legal
from fit_state import device
from law import Law
from mean.mean_model import restore
from external_data import CACHE,ROOT
from physical_metrics import rows
from state_data import file_hash
from prefix_reliability import Reliability
from backcast import Resolve
from campaign_tables import paired


class Context:
    def __init__(self,config):
        self.config=config;self.nets={}
        for route,arm,seed in config:
            f=ROOT/f'{route}_{arm}_{seed}.pt'
            if route=='backcast':
                m=Resolve(arm).cuda();part=m.net
            elif route=='span':
                from observed_span import Span
                m=Span(arm).cuda();part=m
            elif route=='episode':
                from episodic_transition import Episode
                m=Episode(arm).cuda();part=m
            elif route in ('prefix','variant'):
                m=Reliability(arm).cuda();part=m
            else:raise ValueError(route)
            if arm not in ('project','fixed_features'):part.load_state_dict(torch.load(f,map_location='cuda')['weights'])
            self.nets[f'{route}_{arm}_{seed}']=m.eval()
        self.biv=restore('biv',42,2250);self.prior=Law('separable')

    def __call__(self,x,b,v):
        z=legal(x,b,v);q=v+self.biv.location(z,self.prior.scale(z))
        m=x.mean(2,keepdim=True).expand_as(q);last=x[:,:,-1:].expand_as(q)
        fields=dict(biv=q,mean=m,last=last,strong=v,native=b)
        for k,net in self.nets.items():fields[k]=net(x,q)
        return fields


@torch.inference_mode()
def run(phase,config,tag):
    device();net=Context(config);out=[]
    for rec in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
        path=CACHE/phase/rec['cache'];assert file_hash(path)==rec['sha256'];d=torch.load(path,map_location='cuda')
        forecasts=net(d['x'],d['b'],d['v']);forecasts.update(simple=d['simple'],linear=d['linear'])
        meta=[dict(phase=phase,split=rec['domain'],group=rec['group'],file=rec['file'],origin=o) for o in rec['origins']]
        for k,p in forecasts.items():out+=rows(meta,k,p,d['y'],d['v'])
    df=pd.DataFrame(out);df.to_csv(ROOT/f'{phase}_{tag}_leads.csv.gz',index=False)
    df.groupby(['split','file','arm'])[['mse','dynamic','mean_field','lag1','lag4','fluct_corr']].mean().groupby(['split','arm']).mean().to_csv(ROOT/f'{phase}_{tag}_scores.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phases',nargs='+');p.add_argument('--tag',default='reverse');p.add_argument('--variant',action='store_true')
    p.add_argument('--span',action='store_true');p.add_argument('--episode',nargs='+',default=[]);p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args();cfg=[('backcast',k,42) for k in ['learned','boundary','without']]+[('prefix',k,42) for k in ['learned','free','history','plain']]
    if a.variant:cfg+=[('variant',k,42) for k in ['learned','free']]
    if a.span:cfg=[('span',k,42) for k in ['learned','permuted','no_history','project']]
    if a.episode:cfg=[('episode',k,seed) for seed in a.seeds for k in a.episode]
    for ph in a.phases:run(ph,cfg,a.tag)
