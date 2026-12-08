"""A second source-registered experiment with a nonlinear 20-frame bottleneck and zero-mean corrections."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from .data import Bases,OUT,ROLES,common_tape,common_windows,read_cases
from .model import Moments,UNIT
from .score import Scores
from .stream import Forecast

KINDS=('physical','residual','scrambled','direct')


def center(v):
    return v-v.mean(2,keepdim=True)


class Delay(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(42,24,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(24,12,3,padding=2,dilation=2),nn.SiLU())
        self.decoder=nn.Conv2d(12,40,1)

    def forward(self,x):
        mu=x.mean(2)
        state=torch.cat([center(x).flatten(1,2)/UNIT,mu/.15],1)
        return UNIT*center(self.decoder(self.encoder(state)).reshape_as(x))


def combined(net,a,b,c):
    return torch.stack(net(torch.cat((a,b,c))).chunk(3)).mean(0)


def features(net,kind,h,r,b,p):
    zero=center(b)
    if kind=='direct':
        response=combined(net,h,r,b)
        defect=net(h)-net(h-r)
    elif kind=='residual':
        response=net(r)
        defect=net(h)-net(h-r)
    else:
        z=net(h-r)
        response=net(h)-z
        defect=z-zero
    common=[center(h), center(r), zero, center(p-b)]
    # Every feature has zero time mean, even after its bounded nonlinear transform.
    return torch.stack([center((v/UNIT).tanh()) for v in (*common,response,defect)],-1)


def prediction(net,kind,w,h,r,b,p):
    z=features(net,kind,h,r,b,p)
    delta=(z*w[None,:,None,None,None,:]).sum(-1)
    # One scalar per pixel scales all leads, preserving the zero-mean constraint.
    rms=delta.square().mean(2,keepdim=True).sqrt().clamp_min(1e-10)
    cap=.45*center(p).square().mean(2,keepdim=True).sqrt().clamp_min(.005)
    return p+delta*(cap/rms).clamp(max=1)


def train(base,proto,uv,rows):
    pair=common_tape(base,'fit',proto,uv,rows).cuda()
    seq=uv.cuda().unflatten(2,(10,20)).transpose(1,2)
    b,p=pair.unbind(2)
    y=seq[:,1:]
    hist=seq[:,:-1]
    zero=torch.zeros_like(b[:,:1])
    residual=y-b
    past_true=torch.cat((zero,residual[:,:-1]),1)
    h=hist if proto=='B' else torch.cat((hist[:,:1],p[:,:-1]),1)
    r=past_true if proto=='B' else torch.cat((zero,(p-b)[:,:-1]),1)
    logs=[]
    for kind in KINDS:
        rng=np.random.default_rng(42)
        permutation_rng=np.random.default_rng(917)
        torch.manual_seed(42)
        net=Delay().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0005)
        for k in range(300):
            ix=rng.integers(0,len(uv),8)
            j=rng.integers(0,9,8)
            target=y[ix,j]
            if kind=='direct':
                inputs=(h[ix,j],r[ix,j],b[ix,j])
                target=target-b[ix,j]
            else:
                field=hist[ix,j] if kind!='residual' else past_true[ix,j]
                inputs=(field,field,field)
                if kind=='residual':
                    target=target-b[ix,j]
                if kind=='scrambled':
                    # Independent target-lead permutation per sample and update.
                    perm=np.stack([permutation_rng.permutation(20) for _ in ix])
                    target=target.gather(2,torch.as_tensor(perm,device='cuda')[:,None,:,None,None].expand_as(target))
            guess=combined(net,*inputs)
            loss=((guess-center(target))/UNIT).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            logs.append(dict(kind=kind,step=k+1,loss=float(loss.detach())))
        net=net.eval().requires_grad_(False)
        stats=[Moments(),Moments()]
        for i,j,H,R,B,P,Y in common_windows(uv,pair,proto):
            z=features(net,kind,H,R,B,P)[:,:,:,j%2::2,(i+j)%2::2]
            target=center(Y-P)[:,:,:,j%2::2,(i+j)%2::2]
            for c,m in enumerate(stats):
                m.add(z[:,c].reshape(-1,6),target[:,c].reshape(-1,1))
        w=torch.stack([m.solve()[:,0] for m in stats])
        torch.save(dict(core=net.cpu().state_dict(),w=w.cpu()),OUT/f'delay-{proto}-{kind}.pt')
    pd.DataFrame(logs).to_csv(OUT/f'delay-{proto}-fit.csv.gz',index=False)


def load(proto,kind):
    path=OUT/f'delay-{proto}-{kind}.pt'
    lock=json.loads((OUT/'delay-lock.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=lock[path.name]:
        raise ValueError('Delay weights do not match fit lock')
    ck=torch.load(path,map_location='cuda')
    net=Delay().cuda()
    net.load_state_dict(ck['core'])
    return net.eval().requires_grad_(False),ck['w']


class DelayForecast(Forecast):
    def __init__(self,observed,protocol,kind='physical',base=None,model=None):
        super().__init__(observed,protocol,'reference',base)
        self.net,self.w=load(protocol,kind) if model is None else model
        self.kind=kind

    def issue(self):
        h,r=self.h,self.r
        p=super().issue()
        p=prediction(self.net,self.kind,self.w,h,r,self.native,p)
        if self.protocol=='A':
            self.h=p.detach().clone()
            self.r=self.h-self.native
        return p


@torch.no_grad()
def evaluate(base,role,proto):
    uv,rows=read_cases(role)
    scores=Scores(rows)
    for kind in KINDS:
        net,w=load(proto,kind)
        for i in range(0,len(uv),5):
            seq=uv[i:i+5].cuda()
            stream=DelayForecast(seq[:,:,:20],proto,kind,base,(net,w))
            for j in range(9):
                p=stream.issue()
                y=seq[:,:,20*j+20:20*j+40]
                scores.add(i,j,kind,p,y,seq[:,:,:20])
                if proto=='B':
                    stream.reveal(y)
    scores.save(f'delay-{role}-{proto}')
    print('delay',role,proto,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['fit','score'])
    ap.add_argument('roles',nargs='*')
    opts=ap.parse_args()
    base=Bases()
    if opts.stage=='fit':
        uv,rows=read_cases('fit')
        for proto in ('A','B'):
            train(base,proto,uv,rows)
            print('fit',proto,flush=True)
        paths=[OUT/f'delay-{proto}-{kind}.pt' for proto in ('A','B') for kind in KINDS]
        lock={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        (OUT/'delay-lock.json').write_text(json.dumps(lock,indent=2)+'\n')
    else:
        for role in opts.roles or ROLES:
            for proto in ('A','B'):
                evaluate(base,role,proto)

if __name__=='__main__':
    main()
