"""Fit only the unavailable support-error proxy scales for zero-future-feedback 12-member medians."""
import argparse,json
import torch
from combine_data import ROOT,device,file_hash
from multi_combine import packed

def fit(track):
    device();d=packed('fit',track);wt=torch.tensor(d['raw_weights'])
    sg=d['support'].diagonal(dim1=-2,dim2=-1).clamp_min(0).sqrt().median(-1).values.mean((2,3,4))
    mae=d['mae'][...,6:].mean((2,3,4))
    ratio=((mae*wt[:,None,None]).sum(0)/(sg*wt[:,None]).sum(0)[:,None].clamp_min(1e-12))
    path=ROOT/track/'online12.json';path.write_text(json.dumps(dict(extra_mae_ratio=ratio.tolist(),windows=len(wt),raw_weights='same file/domain probabilities as tree objective'),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('track',choices=['matched','multi']);fit(p.parse_args().track)
