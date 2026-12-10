"""Single native four-step forecast from a measured physical prefix."""
import argparse
import numpy as np
import torch
from state_data import Native,acquire,UNIT,unpack
from geometry import ROOT,baselines,correction
from signals import Head,design,summarize

class Forecast:
    def __init__(self,arm='shift',seed=42):
        if arm not in ('native','simple','direct','gain','shift','add'):
            raise ValueError(arm)
        self.native=Native()
        self.stats,self.direct,self.simple=baselines()
        self.arm=arm
        if arm not in ('direct','simple','native'):
            self.scales=torch.load(ROOT/'method/stats.pt',map_location='cuda')
            self.model=Head(len(self.scales['mu'])).cuda().eval()
            self.model.load_state_dict(torch.load(ROOT/'method'/f'{arm}_{seed}.pt',map_location='cuda')['model'])

    @torch.inference_mode()
    def components(self,observed):
        if tuple(observed.shape[1:])!=(2,20,32,64):raise ValueError(observed.shape)
        b,signals,_,calls=acquire(self.native,observed.contiguous())
        assert calls==4*len(b)
        f=(signals-self.stats['mean'])/self.stats['scale']
        v=b+UNIT*unpack(self.direct(f)[0])
        if self.arm=='native':return b,v,b,calls
        if self.arm=='simple':return b+UNIT*unpack(self.simple(f)[0]),v,b,calls
        if self.arm=='direct':return v,v,b,calls
        x=(design(summarize(f),'full')-self.scales['mu'])/self.scales['scale']
        return v+correction(b-observed.mean(2,keepdim=True),self.model(x),self.arm),v,b,calls

    def __call__(self,observed,windows=1,stride=20):
        if windows not in (1,10) or stride not in (1,20):raise ValueError((windows,stride))
        history=observed
        output=[]
        for step in range(20*windows//stride):
            forecast,_,_,_=self.components(history)
            accepted=forecast[:,:,:stride]
            if not torch.isfinite(accepted).all():
                raise FloatingPointError(f'Nonfinite forecast in accepted block starting at lead {1+step*stride}.')
            output.append(accepted)
            history=accepted if stride==20 else torch.cat((history[:,:,1:],accepted),2).contiguous()
        return torch.cat(output,2)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('prefix')
    parser.add_argument('output')
    parser.add_argument('--arm',choices=['native','simple','direct','gain','shift','add'],default='shift')
    parser.add_argument('--windows',type=int,choices=[1,10],default=1)
    parser.add_argument('--stride',type=int,choices=[1,20],default=20)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    x=np.load(args.prefix,allow_pickle=False)
    single=x.ndim==4
    value=Forecast(args.arm,args.seed)(torch.as_tensor(x[None] if single else x,device='cuda',dtype=torch.float32),args.windows,args.stride)
    np.save(args.output,(value[0] if single else value).cpu().numpy())
