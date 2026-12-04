"""Deploy from H or from an already-generated, shared Open forecast."""
import torch
from research.structured_residual.core import Native
from .train import restored
from .model import predict_increment
from .common import *


class Session:
    def __init__(self,arm,seed,adapt=False,intervention=None):
        self.arm=arm;self.seed=seed;self.adapt=adapt;self.intervention=intervention
        self.c0=old_model('direct0',seed)
        self.net=restored(arm,seed) if arm not in ('C0','Native','hold','motion') else None
        self.original={k:v.detach().clone() for k,v in self.net.state_dict().items()} if self.net else None
        self.native=None;self.reset()

    def reset(self):
        self.prev=self.pending=self.last_snapshot=self.latest_h=None
        self.k=self.steps=0
        if self.net:self.net.load_state_dict(self.original)
        self.opt=torch.optim.AdamW(self.net.parameters(),lr=1e-5,weight_decay=.0001) if self.adapt else None

    @torch.no_grad()
    def issue(self,h,b,issue_time):
        if self.pending is not None:raise RuntimeError('pending issue must be revealed')
        if h.shape!=(1,2,20,32,64) or b.shape!=(1,N,2,20,32,64):raise ValueError('expected one H20 and B200')
        h,b=h.detach().clone(),b.detach().clone()
        has_old=self.prev is not None
        if has_old:
            old_b,old_r,seen,last_time=self.prev
            assert self.k==seen+1 and abs(issue_time-last_time-L*DT)<2e-5
            assert torch.equal(h,self.latest_h)
        else:last_time=issue_time
        if not has_old or not self.net or self.net.representation=='none':
            old_b=torch.zeros_like(b);old_r=torch.zeros_like(b)
        valid=torch.tensor([has_old],device=b.device)
        args=(h,b,old_b,old_r,valid,h.new_tensor([[last_time,issue_time]]))
        base=b+old_delta(self.c0,h,b)
        if self.net:z=base+predict_increment(self.net,*args,intervention=self.intervention)
        elif self.arm=='C0':z=base
        elif self.arm=='Native':z=b
        else:
            last=h[:,:,-1:]
            slope=(last-h[:,:,:1])/19 if self.arm=='motion' else torch.zeros_like(last)
            lead=torch.arange(1,L+1,device=b.device)[None,None,:,None,None]
            z=blocked(last+slope*lead)
        self.pending=(args,base,issue_time)
        return z

    def reveal(self,y):
        if self.pending is None or y.shape!=self.pending[0][1].shape:raise ValueError('need complete pending issue')
        args,base,time=self.pending
        y=y.detach().clone()
        allowed=self.net and (bool(args[4]) or self.arm=='always')
        if self.opt and allowed:
            d=predict_increment(self.net,*args,intervention=self.intervention)
            loss=((y-base-d)/.02).square().mean()
            self.opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(),2.);self.opt.step();self.steps+=1
        self.prev=(args[1],y-args[1],self.k,time)
        self.latest_h=y[:,-1].contiguous()
        self.last_snapshot=args
        self.k+=1;self.pending=None

    @torch.no_grad()
    def forecast(self,h,issue_time):
        if self.native is None:self.native=Native(device=DEVICE)
        path=[];ctx=h
        for _ in range(N):
            ctx=self.native(ctx);path.append(ctx)
        return flat(self.issue(h,torch.stack(path,1),issue_time))

    def reveal_fields(self,y):
        if y.shape!=(1,2,L,32,64):raise ValueError('expected a complete physical Y200')
        self.reveal(blocked(y))
