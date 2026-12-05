"""Issue physical point forecasts, marginal and regional Gaussian forecasts from X only."""
import argparse
import numpy as np
import torch
from fit_state import device,restored,WEIGHTS
from state_data import Native,UNIT,acquire,unpack
from common import legal
from law import Law,ROOT,patch
from point import Local
from region import features as region_features, issue as region_issue

class Forecast:
    def __init__(self,arm='separable',model_seed=42):
        device()
        self.native=Native()
        self.direct=restored('direct_long',42)
        self.norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        self.arm=arm
        if arm in ('difference','unrestricted'):
            self.model=Local(arm).cuda().eval()
            suffix='' if model_seed==42 else f'_{model_seed}'
            self.model.load_state_dict(torch.load(ROOT/(arm+suffix+'.pt'))['weights'])
        elif arm!='strong':
            self.law=Law('independent' if arm in ('regional_scalar','amplitude','coherence') else arm)
            if arm in ('amplitude','coherence'):
                self.region_params=torch.load(ROOT/'region.pt',map_location='cuda')['all',arm]

    @torch.inference_mode()
    def issue(self,x,members=0,seed=42):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64):raise ValueError('Expected [N,2,20,32,64] velocities')
        b,f,_,calls=acquire(self.native,x.contiguous())
        assert calls==4*len(x)
        f=(f-self.norm['mean'])/self.norm['scale']
        v=b+UNIT*unpack(self.direct(f)[0])
        z=legal(x,b,v)
        if self.arm in ('unrestricted','difference'):return {'point':v+self.model(z)}
        out={'point':v}
        if self.arm=='strong':return out
        s=self.law.scale(z)
        if self.arm in ('amplitude','coherence'):
            offset,amp,coh=region_features(z,s)
            regional=region_issue(amp if self.arm=='amplitude' else coh,offset,self.region_params)
        elif self.arm=='regional_scalar':
            regional=patch(s).square().mean((1,2,3)).sqrt()*self.law.params['regional']
        else:
            out['marginal_std']=s
            regional=self.law.region_std(s)
        mu=patch(v).mean((1,2,3))
        out.update(region_mean=mu,region_std=regional,region_q05=mu-1.64485362695*regional,region_q95=mu+1.64485362695*regional)
        if members:
            if self.arm in ('regional_scalar','amplitude','coherence'):raise ValueError('Scalar-only regional forecast provides no field ensemble')
            rng=torch.Generator(device=x.device).manual_seed(seed)
            out['members']=v+self.law.sample(s,members,rng)
        return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--arm',choices=['strong','unrestricted','difference','regional_scalar','amplitude','coherence','independent','separable','joint'],default='separable')
    p.add_argument('--model-seed',type=int,choices=[42,7,109],default=42)
    p.add_argument('--members',type=int,default=0)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    if a.members<0 or (a.members and a.arm not in ('separable','independent','joint')):p.error('Field sampling requires a joint field law and nonnegative count')
    x=torch.as_tensor(np.load(a.input,allow_pickle=False),dtype=torch.float32,device='cuda')
    result=Forecast(a.arm,a.model_seed).issue(x.unsqueeze(0) if x.ndim==4 else x,a.members,a.seed)
    np.savez_compressed(a.output,**{k:t.cpu().numpy() for k,t in result.items()})
