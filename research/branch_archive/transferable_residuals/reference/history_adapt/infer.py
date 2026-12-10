"""Issue an X-only forecast. X may have shape [C,20,H,W] or [B,C,20,H,W]."""
import argparse
from pathlib import Path
import numpy as np
import torch
from history import restore_history
from modal import restore_modal
from kriging import restore_kernel

def restore(arm='backtest',seed=42,device='cuda',tag=''):
    if arm in ('learned_risk','explicit_only'):
        from readout_parts import restore_parts
        return restore_parts(arm,seed,device)
    if arm.startswith('kernel_'):
        return restore_kernel(arm[len('kernel_'):],seed,device,tag)
    if arm.endswith('_modal'):
        return restore_modal(arm[:-len('_modal')],seed,device,tag or '_modal')
    return restore_history(arm,seed,device,tag)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--arm',default='backtest');p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tag',default='');p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    x=torch.as_tensor(np.load(a.input,allow_pickle=False),dtype=torch.float32,device=a.device)
    single=x.ndim==4
    if single:x=x[None]
    with torch.inference_mode():forecast=restore(a.arm,a.seed,a.device,a.tag)(x)
    np.save(a.output,(forecast[0] if single else forecast).cpu().numpy())
