"""Information-matched physical parameterizations and orthogonal residual corrections."""
import torch
from torch import nn
from research.window_transfer.model import Increment,predict_increment
from .common import mean,w

DYNAMIC=('Dmean','Dfull','compact')
ABOVE=DYNAMIC+('extraMean',)
CONTROLS=('own','constant','equivY','Yonly','publicFit')


class Reader(Increment):
    def __init__(self,mode):
        super().__init__('GF')
        self.mode=mode
        if mode=='compact':
            j=torch.linspace(0,1,200);centers=torch.linspace(0,1,4)
            self.time_logits=nn.Parameter(-12*(centers[:,None]-j)**2)

    def source(self,h,b,mb,mr,intervention):
        m=mean(mr)
        raw_b=(mb-self.mean)/self.sd
        if self.mode in ('equivY','Yonly'):
            observed=(mean(mb)+m-self.mean)/self.sd
            if self.mode=='Yonly':raw_b=torch.zeros_like(raw_b)
            return raw_b,observed.expand_as(mr)
        if self.mode=='Dfull':
            history=m+(mr-m)
        elif self.mode=='compact':
            r=w.flat(mr-m).flatten(3).transpose(1,2).reshape(len(mr),200,-1)
            basis=self.time_logits.float().softmax(-1)
            coeff=basis@r
            approx=(self.time_logits.T.float().softmax(-1)@coeff).reshape(len(mr),200,2,32,64).transpose(1,2)
            history=m+w.blocked(approx)
        else:history=m.expand_as(mr)
        return raw_b,history/.02


def correction(net,args):
    z=predict_increment(net,*args)
    if net.mode in ('constant','extraMean'):
        return mean(z).expand_as(z)
    if net.mode in DYNAMIC:
        return z-mean(z)
    return z


class Pool(nn.Module):
    def __init__(self):
        super().__init__()
        self.score=nn.Sequential(nn.Linear(4,12),nn.Tanh(),nn.Linear(12,1))
        nn.init.zeros_(self.score[-1].weight);nn.init.zeros_(self.score[-1].bias)

    def forward(self,h,b,bank_b,bank_m,age,valid,uniform=False):
        # One token per actual source, matched B/R pairs share each scalar weight.
        old=bank_b.mean((2,4));r=bank_m.squeeze(2).squeeze(3)
        current=h.mean(2)[:,None];recent=mean(b).squeeze(1).squeeze(2)[:,None]
        features=torch.stack([age/4,(old+r-current).square().mean((2,3,4)).sqrt()/.02,
                (old-recent).square().mean((2,3,4)).sqrt()/.02,r.square().mean((2,3,4)).sqrt()/.02],-1)
        logits=torch.zeros_like(age) if uniform else self.score(features).squeeze(-1)
        weights=logits.masked_fill(~valid,-1.e8).softmax(1)*valid
        scale=weights.reshape(len(h),-1,1,1,1,1,1)
        return (bank_b*scale).sum(1),(bank_m*scale).sum(1).expand_as(b),weights


def pooled(pool,net,args,history,uniform=False):
    h,b,_,_,valid,clock=args
    bs,ms,ts,mask=history
    mb,mr,weights=pool(h,b,bs,ms,clock[:,1:2]-ts,mask,uniform)
    source=torch.where(valid,(weights*ts).sum(1),clock[:,1])
    pooled_args=h,b,mb,mr,valid,torch.stack([source,clock[:,1]],1)
    return predict_increment(net,*pooled_args),weights
