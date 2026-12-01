"""Does the measured first-window response help after feedback through the frozen predictor?"""
import argparse
import torch
from .data import Episodes,groups
from .metrics import record,save
from .paired import Response,weights_file
from .conditional_path import Corrector,model_file
from wake_audit.evaluate import configure


@torch.inference_mode()
def score(d,role,H,seed=42):
    ds=Episodes(d,role);cases=ds.cases(H,role,seed);out=[]
    weights=torch.load(model_file(d,'anchor',seed,42),map_location='cuda')['w']
    for mode in ['ordered','unordered','reverse','zero','half']:
        name='unordered' if mode=='unordered' else 'ordered'
        raw=Response(d,name);w=torch.load(weights_file(d,name,seed,42),map_location='cuda')['weights'][0]
        model=Corrector(d,42,'anchor')
        for batch in groups(cases,8):
            a=ds.load(batch,H);x=a[:,:,:20].contiguous();s=x.square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1.e-8)
            model.initialize(x,H,None,None)
            r=model.ref[:,:,:20];p,f=raw.inputs(x,x,r,0,s)
            delta=s*raw.residual(f,w,raw.budget(x,r,s),'ordered')
            if mode=='reverse':delta=delta.flip(2)
            if mode=='zero':delta=delta*0
            if mode=='half':delta=delta*.5
            for t in range(0,H,20):
                h=model.step(t,weights,'normal')[0]
                if t==0:model.h=h=(h+delta).contiguous()
                record(out,d,seed,role,'pulse_'+mode,batch,t,h,a[:,:,20+t:40+t])
        print('pulse',d,mode,flush=True)
    save(out,d,role,H,seed)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('--role',default='dev');p.add_argument('--horizon',type=int,default=400)
    a=p.parse_args();configure('cuda');score(a.domain,a.role,a.horizon)
