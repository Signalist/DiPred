"""Multi-source retuning of fixed-bank comparators. No target-panel reads."""
import argparse
import json
import os
import sys
import numpy as np
import pandas as pd
import torch
from combine_data import ROOT,CACHE,NAMES,Library,meta,tile_bands,support_gram,device,file_hash
from combine_model import CombinationSuite
from bank_twelve import AugmentedLibrary,full_or_subset
import combine_fit as original_fit
from combine_fit import cols,simplex,xgb

OUT=ROOT/'multi'
sys.path.insert(0,str(ROOT.parent))

def groups(rows):
    groups={}
    for i,r in enumerate(rows):
        groups.setdefault(r['domain'],{}).setdefault(r['file'],[]).append(i)
    weights=np.zeros(len(rows))
    for files in groups.values():
        for indices in files.values():weights[indices]=1/(len(groups)*len(files)*len(indices))
    return weights

@torch.inference_mode()
def make(role):
    from dataset_v5 import iterdata
    if role in ('fit','source_selection'):
        from dense_combine import realiter
        manifest=ROOT/'combination_cache.json';factory=realiter
    elif role in ('sim_fit','sim_validation'):
        manifest=ROOT.parent/f'{role}_cache.json';factory=iterdata
    else:raise ValueError(role)
    key=file_hash(manifest)+'_'+file_hash(ROOT.parent/'spec_x_only_orig_42.pt')[:16]+'_'+file_hash(ROOT/'bank_twelve.py')[:12]
    if role.startswith('sim'):key+='_'+file_hash(ROOT.parent/f'{role}_lineage.json')[:12]
    path=CACHE/f'{role}_{key}.pt'
    if path.is_file():return torch.load(path,map_location='cpu')
    lib=AugmentedLibrary()
    datasets=[];rows=[]
    for d,r in factory(role):
        x,b,v,y=[d[k].cuda() for k in ('x','b','v','y')]
        arr,f,_=lib(x,b,v);g=tile_bands(arr-y[:,:,None])
        datasets.append([a.cpu() for a in [meta(x,arr,f),g@g.transpose(-1,-2)/g.shape[-1],g.abs().mean(-1),support_gram(x)]])
        rows.extend(r)
    keys=('x','gram','mae','support')
    data={k:torch.cat(v) for k,v in zip(keys,zip(*datasets))};data['rows']=rows
    tmp=path.with_suffix('.'+str(os.getpid())+'.tmp');torch.save(data,tmp);tmp.replace(path)
    print(role,manifest,file_hash(manifest),len(rows),flush=True)
    return data

def packed(role,track):
    orig=make('fit' if role=='fit' else 'source_selection')
    oldrows=orig['rows']
    if track=='matched':
        orig['raw_weights']=groups(oldrows)
        orig['norm']=np.ones(len(oldrows))
        return orig
    sim=make('sim_fit' if role=='fit' else 'sim_validation')
    a={k:torch.cat((orig[k],sim[k])) for k in ('x','gram','mae','support')}
    a['rows']=oldrows+sim['rows']
    w=np.concatenate((groups(oldrows)*.5,groups(sim['rows'])*.5));a['raw_weights']=w
    assert np.isclose(w.sum(),1)
    # Evaluate MSE / frozen BIV MSE for each domain. Physical costs are retained separately.
    norm=np.ones(len(w))
    if role=='validation':
        risk=a['gram'][...,10,10].mean((1,2,3,4)).numpy()
        for dom in set(r['domain'] for r in a['rows']):
            keep=np.array([r['domain']==dom for r in a['rows']])
            norm[keep]=w[keep]@risk[keep]/w[keep].sum()
    a['norm']=norm
    return a

def arrays(d,k):
    x=full_or_subset(d['x'].numpy(),k);g=d['gram'][...,:k,:k].numpy().copy()
    g/=d['norm'][:,None,None,None,None,None,None]
    weights=(len(x)*d['raw_weights']).astype('f')
    w=np.repeat(weights,np.prod(g.shape[1:-2]));return x.reshape(-1,x.shape[-1]),g.reshape(-1,k,k),w

def constants(tr):
    obj={'pool':{},'local':json.loads((ROOT/'combine_constants.json').read_text())['local']}
    wt=torch.tensor(tr['raw_weights'],dtype=torch.float64)
    for k in (6,11):
        g=tr['gram'][...,:k,:k].double().mean((1,2,3,4));g=(g*wt[:,None,None]).sum(0)
        p=g.new_full((k,),1/k)
        for _ in range(3000):p=simplex(p-(g@p)/g.trace().clamp_min(1e-20))
        obj['pool'][str(k)]=p.tolist()
    sg=tr['support'].diagonal(dim1=-2,dim2=-1).clamp_min(0).sqrt().median(-1).values.mean((2,3,4))
    mae=tr['mae'][...,6:11].mean((2,3,4))
    obj['extra_mae_ratio']=((mae*wt[:,None,None]).sum(0)/(sg*wt[:,None]).sum(0)[:,None].clamp_min(1e-12)).tolist()
    obj['local']['calibration_scope']='Reused original-only chosen lambda for the X-only covariance control'
    (OUT/'combine_constants.json').write_text(json.dumps(obj,indent=2))

class MultiSuite(CombinationSuite):
    def __init__(self):
        self.lib=None;self.trees={}
        self.constants=json.loads((OUT/'combine_constants.json').read_text())
    def tree(self,name):
        if name not in self.trees:
            b=xgb.Booster(params={'nthread':2});b.load_model(str(OUT/f'combine_{name}.json'));b.set_param({'nthread':2});self.trees[name]=b
        return self.trees[name]

def train(track):
    global OUT
    device();OUT=ROOT/track;OUT.mkdir(exist_ok=True)
    tr=packed('fit',track);val=packed('validation',track)
    original_fit.arrays=arrays;original_fit.ROOT=OUT
    constants(tr)
    for kind in ('stack','fforma'):
        for k in ((6,11,12) if track=='multi' else (12,)):
            original_fit.train(kind,k,tr,val)
            path=OUT/f'combine_{kind}{k}_curve.csv'
            if track=='multi':pd.read_csv(path).rename(columns={'source_mse':'halfweighted_domain_mse_over_BIV'}).to_csv(path,index=False)
    refs={}
    for r,d in [('fit',tr),('validation',val)]:
        for domain in sorted({v['domain'] for v in d['rows']}):
            ix=np.array([v['domain']==domain for v in d['rows']]);p=d['raw_weights'][ix]
            refs[f'{r}/{domain}']=dict(files=len({v['file'] for v,b in zip(d['rows'],ix) if b}),windows=int(ix.sum()),mass=float(p.sum()),physical_biv_mse=float(np.average(d['gram'][ix,...,10,10].mean((1,2,3,4)).numpy(),weights=p)))
    frozen={p.name:file_hash(p) for p in sorted(OUT.glob('combine_*.json'))}
    (OUT/'freeze.json').write_text(json.dumps(dict(weights=frozen,source_references=refs,source_pool_hashes={k:file_hash(ROOT.parent/f'{k}_cache.json') for k in (('sim_fit','sim_validation') if track=='multi' else ())}),indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('track',choices=['multi','matched']);train(parser.parse_args().track)
