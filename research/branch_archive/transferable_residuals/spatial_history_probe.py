"""Measured-history controls to localize absolute forecast headroom; no future used in candidate construction."""
import json
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from external_data import CACHE,ROOT
from fit_state import device


def smooth(x,k):
    if k==1:return x
    return F.avg_pool2d(F.pad(x,(k//2,)*4,mode='replicate'),k,1)


def methods(x):
    means=x.mean(2);last=x[:,:,-1];phase=torch.arange(1,21,device=x.device)[None,None,:,None,None]
    for spatial in [1,3,5]:
        mean=smooth(means,spatial);tail=smooth(last,spatial)
        yield f'mean_s{spatial}',mean[:,:,None]
        yield f'last_s{spatial}',tail[:,:,None]
        for count in [4,8,16]:
            past=x[:,:,-count:]
            t=torch.arange(count,device=x.device,dtype=x.dtype)-(count-1)/2
            slope=smooth((past*t[None,None,:,None,None]).sum(2)/t.square().sum(),spatial)
            for trans in ['linear','relax','osc']:
                if trans=='linear':lead=phase
                elif trans=='relax':lead=4*(1-(-phase/4).exp())
                else:lead=4*torch.sin(phase/4)
                yield f'{trans}_{count}_s{spatial}',tail[:,:,None]+lead*slope[:,:,None]


@torch.inference_mode()
def main():
    device();out=[]
    for phase in ['confirm','reserve','foil']:
        for rec in json.loads((ROOT/f'{phase}_cache.json').read_text())['records']:
            d=torch.load(CACHE/phase/rec['cache'],map_location='cuda');x=d['x'];y=d['y']
            for arm,pred in methods(x):
                mse=(pred-y).square().flatten(1).mean(1)
                for origin,m in zip(rec['origins'],mse.tolist()):out.append(dict(phase=phase,split=rec['domain'],file=rec['file'],origin=origin,arm=arm,mse=m))
    d=pd.DataFrame(out);d.to_csv(ROOT/'spatial_history_windows.csv.gz',index=False)
    d.groupby(['phase','split','file','arm']).mse.mean().groupby(['phase','split','arm']).mean().unstack().to_csv(ROOT/'spatial_history_summary.csv')


if __name__=='__main__':main()
