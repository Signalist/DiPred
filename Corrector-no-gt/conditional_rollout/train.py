"""Fit the deployable gain on source-only autonomous trajectories of each frozen Fourier operator."""
import argparse
import json
import time
import numpy as np
import torch
from reliability.backbone import configure
from long_piv import backbone
from .data import WEIGHTS,OUT,array,dataset,save,digest
from .center import unit
from .policy import Memory,load_bank,parameters,deploy,index_memory

CONFIG={'state':('ordered','state'),'lead':('ordered','lead'),'fixed':('ordered','fixed'),
        'hold':('hold','state'),'noangle':('noangle','state'),'blend':('blend','state'),
        'single':('ordered','state'),'shufflefit':('shuffle','state')}
STEPS=100

def fit(seed,names):
    configure()
    net=backbone.load('cylinder',seed)
    rows=dataset('fit');x=array(rows,'x');y=array(rows,'y')
    cfg=json.loads((WEIGHTS/'clock.json').read_text())
    m=Memory(x,load_bank(),cfg,[r['file'] for r in rows]); scale=unit(x)
    for name in names:
        file=WEIGHTS/f'{name}_{seed}.json'
        arch,setting=CONFIG[name]
        k=parameters().requires_grad_();opt=torch.optim.Adam([k],lr=.025)
        rng=np.random.default_rng(909);losses=[];start=time.monotonic()
        for step in range(STEPS):
            ids=rng.integers(len(x),size=6)
            mem=index_memory(m,ids);h=x[ids]; denom=scale[ids];truth=y[ids]
            # Every fifth update covers the entire 1,200-frame horizon. Each gradient can cross up to
            # ten autonomous windows. The other updates focus on the two preregistered endpoints.
            span=1200 if step%5==4 else 200
            weights=np.ones(span//20)
            if span==200:weights[-2:]+=2
            weights/=weights.sum();opt.zero_grad(set_to_none=True)
            loss=0.; total=0.
            for chunk,t in enumerate(range(0,span,20),1):
                b=net(h); h=deploy(mem,b,h,t,k,arch,setting)
                # The target and native forecast refer to the current policy's own actual history.
                err=(h-b)-(truth[:,:,t:t+20]-b)
                loss=loss+weights[chunk-1]*(err.square()/denom).mean()
                if name=='single':h=h.detach()
                if chunk%10==0:
                    total+=float(loss.detach());loss.backward();h=h.detach();loss=0.
            torch.nn.utils.clip_grad_norm_([k],.3);opt.step()
            with torch.no_grad():k.clamp_(-1.5,1.5)
            if step==69:opt.param_groups[0]['lr']=.008
            if step==89:opt.param_groups[0]['lr']=.003
            losses.append(total)
        assert torch.isfinite(k).all() and all(p.grad is None for p in net.parameters())
        save(file,dict(name=name,arch=arch,setting=setting,seed=seed,weights=k.detach().tolist()))
        save(OUT/f'train_{name}_{seed}.json',dict(loss=losses,seconds=time.monotonic()-start,
                                                 frozen_backbone=digest(backbone.path('cylinder',seed))))
        print(name,seed,round(time.monotonic()-start,2),round(np.mean(losses[-10:]),6),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[42,7,109])
    p.add_argument('--names',nargs='+',choices=CONFIG,default=list(CONFIG));args=p.parse_args()
    for seed in args.seeds:fit(seed,args.names)
