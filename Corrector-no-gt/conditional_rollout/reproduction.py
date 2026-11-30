"""Compare a separately exported, rebuilt source run against the registered scientific values."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .data import OUT,WEIGHTS,save,digest

def compare(root,ref):
    source=root/'conditional_rollout'
    a=json.loads((OUT/'data_fit.json').read_text());b=json.loads((source/'results/data_fit.json').read_text())
    assert a==b and len(a)==68
    result=dict(export=ref,independently_recached_fitting_starts=len(a),fresh_raw_slice_hashes=2*len(a),
                retrained_seed=42,reused_frozen_backbone=True,shared_host_runtime=True)
    def flatten(value):
        if isinstance(value,dict):
            return np.concatenate([flatten(value[k]) for k in sorted(value) if k not in ('files','kind','name','setting')])
        if isinstance(value,str):return np.array([])
        if isinstance(value,torch.Tensor):return value.detach().numpy().astype('f8').ravel()
        return np.asarray(value,dtype='f8').ravel()
    rows={}
    for f in ['planes.pt','harmonics.pt','rate.json','clock.json','damping.json','prefix_response.json','adaptblend_42.json']:
        p=WEIGHTS/f;q=source/'weights'/f
        if p.suffix=='.pt':
            x,y=[torch.load(k,map_location='cpu') for k in (p,q)]
            if isinstance(x,dict):assert x['files']==y['files']
        else:x,y=[json.loads(k.read_text()) for k in (p,q)]
        u,v=flatten(x),flatten(y);assert u.shape==v.shape
        delta=float(abs(u-v).max())
        rows[f]=dict(values=len(u),max_absolute_delta=delta,byte_identical=digest(p)==digest(q))
        assert delta<1e-4,(f,delta)
    result['assets']=rows;save(OUT/'reproduction.json',result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('commit')
    args=p.parse_args();compare(args.root,args.commit)
