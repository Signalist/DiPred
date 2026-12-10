"""Velocity array in physical units -> one future velocity array in physical units."""
import argparse
import numpy as np
import torch
from wave_model import ARMS,restore

class Forecast:
    def __init__(self,task='future',arm='local',seed=42):
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        self.task=task
        self.arm=arm
        if task=='transfer':
            from wave_transfer_model import Transfer
            from wave_model import ROOT
            self.net=Transfer().cuda().eval()
            self.net.load_state_dict(torch.load(ROOT/f'transfer_{arm}_{seed}.pt')['state'])
            self.short=restore('prefix','fixed' if arm=='fixed' else 'local',seed)
        else:
            self.net=restore(task,arm,seed)
        if task!='prefix':
            from fit_state import restored,WEIGHTS,device
            from state_data import Native
            device()
            self.native=Native()
            self.direct=restored('direct_long',42)
            self.stats=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')

    @torch.inference_mode()
    def __call__(self,x):
        length=8 if self.task=='prefix' else 20
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,length,32,64):
            raise ValueError(f'Expected [N,2,{length},32,64] physical velocities.')
        if self.task=='prefix':
            return self.net(x)
        from state_data import acquire,UNIT,unpack
        b,raw,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        v=b+UNIT*unpack(self.direct((raw-self.stats['mean'])/self.stats['scale'])[0])
        if self.task=='transfer':
            from wave_transfer_model import inputs
            return v+self.net(inputs(x,b,v,self.short(x[:,:,-8:]),self.arm))
        return self.net(x,b,v)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--task',choices=['prefix','future','transfer'],default='future')
    p.add_argument('--arm',choices=ARMS+('history','amplitude'),default='local')
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    allowed=('fixed','local','amplitude','history') if args.task=='transfer' else ARMS
    if args.arm not in allowed:
        p.error(f'{args.arm} is not available for {args.task}')
    x=torch.as_tensor(np.load(args.input,allow_pickle=False),dtype=torch.float32,device='cuda')
    out=Forecast(args.task,args.arm,args.seed)(x[None] if x.ndim==4 else x).cpu().numpy()
    np.save(args.output,out[0] if x.ndim==4 else out)
