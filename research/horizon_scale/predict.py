"""Issue from physical observations; labels enter online state only in reveal."""
import argparse
import torch
from research.structured_residual.core import Native
from .data import DEVICE,CFG,OUT,read_json,setup
from .evaluate import restore,basepath
from .train import delta
from .online import Stream


@torch.no_grad()
def forecast(h,l,net,native,closed=False):
    if h.shape[1:]!=(2,20,32,64) or l not in CFG['lengths']:raise ValueError('expected batched 20-frame physical histories and a registered length')
    path=[];issued=[];ctx=h
    for j in range(l//20):
        raw=native(ctx);path.append(raw)
        if closed:
            d=delta(net,ctx,raw[:,None])[:,0] if net.kind=='old' else delta(net,h,torch.stack(path,1))[:,-1]
            ctx=raw+d;issued.append(ctx)
        else:ctx=raw
    base=torch.stack(path,1)
    z=torch.stack(issued,1) if closed else base+delta(net,h,base)
    return z.transpose(1,2).flatten(2,3)


class Session:
    def __init__(self,l,arm='direct1',seed=42,adapt=True):
        self.l=l;self.native=Native(device=DEVICE)
        lr=read_json(OUT/'C-lock.json')['learning_rates'][str(l)]
        self.stream=Stream(restore(OUT/'C'/str(l)/arm/str(seed)),arm.endswith('1'),lr if adapt else 0)
        self.h=None
    def reset(self,h):
        if h.shape!=(1,2,20,32,64):raise ValueError('expected one real 20-frame history')
        self.stream.reset();self.h=h.to(DEVICE).detach().clone()
    @torch.no_grad()
    def predict(self):
        if self.h is None or self.stream.pending is not None:raise RuntimeError('reset or reveal first')
        blocks=[];ctx=self.h
        for _ in range(self.l//20):
            ctx=self.native(ctx);blocks.append(ctx)
        return self.stream.predict(self.h,torch.stack(blocks,1)).transpose(1,2).flatten(2,3)
    def reveal(self,y):
        if y.shape!=(1,2,self.l,32,64):raise ValueError('expected entire issued window')
        y=y.to(DEVICE)
        self.stream.reveal(y.reshape(1,2,self.l//20,20,32,64).transpose(1,2))
        self.h=y[:,:,-20:].detach().clone()


if __name__=='__main__':
    setup();p=argparse.ArgumentParser();p.add_argument('input');p.add_argument('output')
    p.add_argument('--length',type=int,choices=CFG['lengths'],required=True);p.add_argument('--route',choices=['open','closed'],default='open')
    p.add_argument('--head',choices=['direct','frame'],default='direct')
    p.add_argument('--seed',type=int,choices=CFG['seeds'],default=42);a=p.parse_args()
    if a.head=='frame' and a.length!=200:p.error('frame head was fitted at length 200')
    root=OUT/'z-frame' if a.head=='frame' else basepath(a.length,'direct')
    net=restore(root/str(a.seed))
    torch.save(forecast(torch.load(a.input,map_location=DEVICE),a.length,net,Native(device=DEVICE),a.route=='closed').cpu(),a.output)
