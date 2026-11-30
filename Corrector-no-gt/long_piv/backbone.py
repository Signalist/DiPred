"""Direct twenty-frame FNO using the published spectral operator implementation."""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from .vendor.fourier2d import FNO2d
from .io_data import train_cache, WEIGHTS, RESULTS, SEEDS

STEPS = 750


class FourierForecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.operator=FNO2d([8]*4,[8]*4,width=24,layers=[24]*5,fc_dim=64,in_dim=42,out_dim=40,pad_ratio=[.10,.10])
        nn.init.normal_(self.operator.fc3.weight,std=.002)
        nn.init.zeros_(self.operator.fc3.bias)
        y,x=torch.meshgrid(torch.linspace(-1,1,32),torch.linspace(-1,1,64),indexing='ij')
        self.register_buffer('coordinates',torch.stack([x,y])[None])

    def forward(self,h):
        scale=h.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt().clamp_min(1e-8)
        z=h/scale
        features=torch.cat([z.flatten(1,2),self.coordinates.expand(len(h),-1,-1,-1)],1)
        correction=self.operator(features.permute(0,2,3,1)).permute(0,3,1,2).reshape_as(h)
        return (z[:,:,-1:]+correction)*scale


def path(domain,seed):
    return WEIGHTS/f'fno_{domain}_{seed}.pt'


def load(domain,seed):
    m=FourierForecast().cuda()
    m.load_state_dict(torch.load(path(domain,seed),map_location='cpu'))
    return m.eval().requires_grad_(False)


def train(domain,seed,data):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=FourierForecast().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=1e-5)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS,eta_min=1e-4)
    logs=[]
    st=time.monotonic()
    for step in range(STEPS):
        blocks=1 if step<240 else (2 if step<500 else 4)
        batch=8
        ids=rng.integers(len(data),size=batch)
        starts=rng.integers(260-20*(blocks+1)+1,size=batch)
        chunk=torch.stack([data[i,:,s:s+20*(1+blocks)] for i,s in zip(ids,starts)])
        h=chunk[:,:,:20]
        unit=h.square().sum(1).mean((1,2,3)).clamp_min(1e-10)
        losses=[]
        for j in range(blocks):
            h=net(h)
            target=chunk[:,:,20*(j+1):20*(j+2)]
            losses.append(((h-target).square().mean((1,2,3,4))/unit).mean())
        loss=sum(losses)/blocks
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        logs.append(float(loss.detach()))
        if (step+1)%150==0:
            print(domain,seed,step+1,round(np.mean(logs[-100:]),6),round(time.monotonic()-st,1),flush=True)
    torch.save({k:v.cpu() for k,v in net.state_dict().items()},path(domain,seed))
    obj=dict(domain=domain,seed=seed,steps=STEPS,training_seconds=time.monotonic()-st,loss=logs,
             real_parameters=sum(p.numel()*(2 if p.is_complex() else 1) for p in net.parameters()))
    (RESULTS/f'train_fno_{domain}_{seed}.json').write_text(json.dumps(obj)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--domains',nargs='+',default=['naca','cylinder'])
    parser.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    args=parser.parse_args()
    for domain in args.domains:
        values=train_cache(domain)
        data=torch.from_numpy(np.array(values)).cuda().flatten(0,1)
        for seed in args.seeds:
            train(domain,seed,data)
        del data
