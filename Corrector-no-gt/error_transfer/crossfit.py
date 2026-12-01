"""Train frozen surrogate replicas with one complete source Reynolds group omitted."""
import json
import numpy as np
import torch
from long_piv import backbone
from complement.data import records,read
from .data import ROOT
from wake_audit.evaluate import configure


def run():
    rows=records('forced_fit')
    groups=sorted({int(r['re']) for r in rows})
    original_path,original_results=backbone.path,backbone.RESULTS
    backbone.path=lambda domain,seed:ROOT/'weights'/f'fno_{domain}_{seed}.pt'
    backbone.RESULTS=ROOT/'results'
    try:
        for group in groups:
            tag=f'omit_{group}'
            subset=[dict(r,start=int(s)) for r in rows if int(r['re'])!=group for s in np.linspace(0,3730,6,dtype=int)]
            if not backbone.path(tag,42).exists():
                backbone.train(tag,42,read(subset,0,260))
            receipt=ROOT/'results'/f'train_fno_{tag}_42.json'
            obj=json.loads(receipt.read_text())
            obj['training_files']=sorted({r['file'] for r in subset})
            obj['omitted_condition']=group
            receipt.write_text(json.dumps(obj)+'\n')
    finally:
        backbone.path,backbone.RESULTS=original_path,original_results


def replicas():
    nets={}
    for row in records('forced_fit'):
        group=int(row['re'])
        if group in nets:continue
        net=backbone.FourierForecast().cuda().eval().requires_grad_(False)
        net.load_state_dict(torch.load(ROOT/'weights'/f'fno_omit_{group}_42.pt',map_location='cuda'))
        nets[group]=net
    return nets


if __name__=='__main__':
    configure('cuda');run()
