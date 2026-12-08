"""Matched single-head training, with and without the frozen input Jacobian."""
import time
import numpy as np
import torch
from research.protocol180.models import unpack
from .common import *

class Closed:
    def __init__(self,seed,checkpoint=None):
        self.readout=parent_model('A','A3-closed',seed)
        if checkpoint is not None:self.readout.weights=torch.load(checkpoint,map_location='cuda')['weights']

    def reset(self):pass
    def update(self,*args):pass
    def delta(self,h,b,anchor,state,k):
        return self.readout.delta(h,b,anchor,state,k)

def fit(seed,spec,folder):
    setup(seed);rng=np.random.default_rng(seed)
    model=Closed(seed);decoder=model.readout;initial=decoder.weights.detach()
    g=decoder.gram
    # Coordinates use only the training Gram of the common closed parent.
    e,u=torch.linalg.eigh(g);white=(u*(e+g.diagonal().mean()*.003).clamp_min(1e-8).rsqrt())@u.T
    white=white.float();offset=torch.nn.Parameter(torch.zeros_like(initial))
    opt=torch.optim.Adam([offset],lr=spec.get('lr',.0008))
    native=Native();stage={s:data(s) for s in ('train','inner')};best=float('inf');curve=[]
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    counts={'train':0,'inner':0,'exposures':0,'updates':0}
    def run(stage_name):
        rows,x,y=stage[stage_name];training=stage_name=='train'
        order=rng.permutation(len(rows)) if training else np.arange(len(rows))
        scale=training_scales('A',stage_name)
        total=0.
        for idx in np.array_split(order,(len(rows)+5)//6):
            h=x[idx];a=h;state=torch.zeros_like(h);weights=x.new_tensor([1/scale[rows[i]['domain']] for i in idx])
            loss=0.
            for k in range(9):
                theta=initial+white@offset
                if not training or not spec['cross'] or k%spec['span']==0:
                    b=native(h)
                else:b=differentiable(native,h)
                counts[stage_name]+=len(idx)
                c=.02*unpack(decoder.features(h,b,a,state,k)@theta)
                z=b+c
                l=((z-y[idx,k]).square().mean((1,2,3,4))*weights).mean()
                total+=l.item()*len(idx);loss=loss+l
                h=b.detach() if training and spec.get('behavior')=='native' else (z if spec['cross'] else z.detach())
                state=c if spec['cross'] else c.detach()
                if (k+1)%spec['span']==0 or k==8:
                    if training:
                        opt.zero_grad(set_to_none=True)
                        (loss/(k%spec['span']+1)).backward()
                        torch.nn.utils.clip_grad_norm_([offset],2.)
                        opt.step();counts['updates']+=1
                    h=h.detach();state=state.detach();loss=0.
            if training:counts['exposures']+=9*len(idx)
        return total/(9*len(rows))
    folder.mkdir(parents=True,exist_ok=True)
    for epoch in range(spec.get('epochs',8)+1):
        tr=run('train') if epoch else None
        with torch.no_grad():val=run('inner')
        curve.append(dict(epoch=epoch,train=tr,inner=val))
        if val<best:
            best=val
            torch.save({'weights':(initial+white@offset).detach().cpu()},folder/'model.pt')
    torch.cuda.synchronize()
    save(folder/'fit.json',dict(spec=spec,seed=seed,curve=curve,counts=counts,batch_native_calls=native.calls,
         seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
         weight=digest(folder/'model.pt')))
