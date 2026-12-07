"""Issue the direct, source-selected six-query joint law on a physical velocity prefix."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from registry import ROOT,read,sha
from risk import smooth,channel_unit,lift
from scores import queries
from predict_prefix import Predictor

@torch.inference_mode()
def issue(mu,x,head,seed):
    if len(mu)!=1:raise ValueError('Use a single prefix per issued ensemble')
    g=torch.Generator(device=x.device).manual_seed(seed)
    # Advance the RNG as in the frozen common-random-number comparison.
    torch.randn((32,*x.shape[1:]),device=x.device,generator=g)
    torch.randn((32,head['donors']),device=x.device,generator=g)
    zz=torch.randn((32,6),device=x.device,generator=g)
    scale=(smooth((x-x.mean(2,keepdim=True)).square().mean(2))+.000001).sqrt()[:,:,None]
    delta=head['direct_mean'].to(x.device)+zz@head['direct_chol'].to(x.device).T
    values=queries(mu)[None]+delta[:,None]*channel_unit(scale)[None]
    return lift(mu,values)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input');p.add_argument('output')
    p.add_argument('--seed',type=int,default=20261207)
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.input,allow_pickle=False),device='cuda',dtype=torch.float32)
    if x.ndim==4:x=x[None]
    packet=ROOT/'runs/locked/direct_task.pt'
    assert sha(packet)==read(ROOT/'runs/locked/direct_packet.json')['sha256']
    study=read(ROOT/'candidate_lock.json')
    center=Predictor(study['diagnostic_center'])(x)
    fields=issue(center,x,torch.load(packet,map_location='cpu'),a.seed)
    np.savez(a.output,fields=fields[:,0].cpu().numpy(),queries=queries(fields)[:,0].cpu().numpy(),point=center[0].cpu().numpy())
