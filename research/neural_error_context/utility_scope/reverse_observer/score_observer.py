"""Evaluate frozen forecasts in physical units; supervision is separate from the forecast call."""
import argparse,gzip,json
import pandas as pd
import torch
from issue_reverse import read,ARMS,ORDINARY
from issued import HERE,Library,bundle,LABELS
from train_repair import kind,load_reverse
from observer_field import prepared,output
from fit_state import device
from physical_metrics import rows as metrics

def models(full=True):
    items=[(track,arm,42,1200) for track in ('wake','expanded') for arm in ARMS]
    if full:items.extend(('expanded',a,s,1200) for a in ('signed','power','raw','history') for s in (7,109))
    return items
def label(track,arm,seed,budget):return f'obs_{track}_{arm}_{seed}_{budget}'
class FieldSuite:
    def __init__(self,config):
        self.nets={key:read(*key) for key in config}
        self.obs={track:load_reverse(track) for track in {k[0] for k in config}}
    @torch.no_grad()
    def __call__(self,x,z):
        out={k:v for k,v in zip(LABELS,z.unbind(2))}
        for track,r in self.obs.items():
            selected=[key for key in self.nets if key[0]==track]
            for arm in ORDINARY:
                for key in selected:
                    if key[1]==arm:out[label(*key)]=self.nets[key](x,z)
            modes={kind(key[1]) for key in selected if key[1] not in ORDINARY}
            for mode in modes:
                f,p,base=prepared(x,z,r,mode)
                for key in selected:
                    if key[1] not in ORDINARY and kind(key[1])==mode:
                        out[label(*key)]=output(self.nets[key],f,p,base)
        if not all(v.shape==x.shape and torch.isfinite(v).all() for v in out.values()):raise ValueError('Nonfinite physical forecast')
        return out

def run(role,config):
    device();suite=FieldSuite(config);data=bundle(role);x,z,y=data['data']
    dest=HERE/f'{role}_leads.csv.gz';tmp=dest.with_suffix('.part')
    with gzip.open(tmp,'wt') as handle:
        for i in range(0,len(x),4):
            sl=slice(i,i+4);pred=suite(x[sl].cuda(),z[sl].cuda())
            lab=y[sl].cuda();rows=data['rows'][sl];part=[]
            for name,v in pred.items():part+=metrics(rows,name,v,lab,pred['fforma6'])
            pd.DataFrame(part).to_csv(handle,index=False,header=i==0)
    tmp.replace(dest)
    print(role,len(x),len(suite.nets),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');p.add_argument('--primary-only',action='store_true');p.add_argument('--available',action='store_true');a=p.parse_args()
    items=models(not a.primary_only)
    if a.available:items=[k for k in items if (HERE/('_'.join(map(str,k))+'_curve.csv')).exists()]
    for role in a.roles:run(role,items)
