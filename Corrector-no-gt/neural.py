"""Spatially varying signed correction in a lead basis constructed from the issued forecast."""
import argparse
import math
import torch
from torch import nn
import torch.nn.functional as F

from correct import modes
from flow import ROOT,Native,cases,fields,zero,blocks

SHIFTS=(-2,0,2)


def descriptors(init,h,b,t):
    speed=init.square().sum(1).mean((1,2,3)).clamp_min(1e-8).sqrt().reshape(-1,1,1,1)
    ai=init.mean(2)
    ah=h.mean(2)
    ab=b.mean(2)
    xs=[ai,ah-ai,ab-ah]
    for z in (init,h,b):
        xs += [modes(z).flatten(1,2),z.std(2,unbiased=False)]
    f=torch.cat(xs,1)/speed
    time=b.new_ones((len(b),1,*b.shape[-2:]))
    if isinstance(t,torch.Tensor):
        t=t.reshape(-1,1,1,1)
    f=torch.cat([f,time*(t==0),time*(t>=60)],1)
    return f,speed


class Head(nn.Module):
    def __init__(self,kind,stride):
        super().__init__()
        self.kind,self.stride=kind,stride
        nout=2*stride if kind=='nnfree' else 8
        self.net=nn.Sequential(nn.Conv2d(32,40,3,padding=1),nn.SiLU(),nn.Conv2d(40,40,3,padding=2,dilation=2),
                               nn.SiLU(),nn.Conv2d(40,40,3,padding=4,dilation=4),nn.SiLU(),nn.Conv2d(40,nout,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,init,h,b,t):
        f,s=descriptors(init,h,b,t)
        z=self.net(f).reshape(len(b),2,-1,*b.shape[-2:])
        if self.kind=='nnfree':
            return z*s[:,None]*.1
        bias=z[:,:,:1]*s[:,None]*.1
        if self.kind=='nnshared':
            return bias.expand_as(b)
        times=torch.arange(self.stride,device=b.device)
        if self.kind=='nncos':
            amp=b.std(2,unbiased=False,keepdim=True)
            basis=[amp*(math.sqrt(2)*((times+.5)*math.pi*k/self.stride).cos()).reshape(1,1,-1,1,1) for k in (1,2,3)]
        else:
            basis=[b.index_select(2,(times+lag).clamp(0,self.stride-1)) for lag in SHIFTS]
            basis=[v-v.mean(2,keepdim=True) for v in basis]
            if self.kind=='nnreverse':
                basis=[v.flip(2) for v in basis]
        return bias+sum(z[:,:,k+1:k+2]*v for k,v in enumerate(basis))


def load_net(arm,stride,seed):
    net=Head(arm,stride).cuda().eval()
    net.load_state_dict(torch.load(ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r1.pt',map_location='cuda'))
    return net


@torch.no_grad()
def cache(native,dataset,stride,net):
    hist,base,res,index,offset=[],[],[],[],[]
    for i,(init,y) in enumerate(dataset):
        for t,h,b,p in blocks(native,init,200,stride,net):
            hist.append(h)
            base.append(b)
            res.append(y[:,:,t:t+stride]-b)
            index.append(torch.arange(len(init),device='cuda')+i*8)
            offset.append(torch.full((len(init),),t,device='cuda',dtype=torch.long))
    return tuple(torch.cat(v) for v in (hist,base,res,index,offset))


def train(arms,stride,seed):
    native=Native()
    rows=cases('train',[20,100,200,260],200)
    dataset=[(fields(rows[i:i+8],0,20),fields(rows[i:i+8],20,200)) for i in range(0,len(rows),8)]
    init=torch.cat([v[0] for v in dataset])
    native_cache=cache(native,dataset,stride,zero)
    for arm in arms:
        torch.manual_seed(seed)
        net=Head(arm,stride).cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        generator=torch.Generator(device='cuda').manual_seed(seed)
        total=0
        for rnd in range(2):
            own=native_cache if rnd==0 else cache(native,dataset,stride,net.eval())
            net.train()
            for j in range(550):
                data=own if rnd==0 or j%2==0 else native_cache
                ix=torch.randint(len(data[0]),(12,),device='cuda',generator=generator)
                h,b,r,ids,t=[v[ix] for v in data]
                est=net(init[ids],h,b,t)
                loss=((est-r)/.012).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
                total+=1
                for group in opt.param_groups:
                    group['lr']=.0001+.0009*(1+math.cos(math.pi*total/1100))/2
            p=ROOT/'models'/f'{arm}_s{stride}_seed{seed}_r{rnd}.pt'
            torch.save(net.state_dict(),p)
            print(p.name,'loss',float(loss),flush=True)
            del own


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--arms',nargs='+',default=['nnlag','nncos','nnreverse','nnshared','nnfree'])
    a.add_argument('--stride',type=int,default=20)
    a.add_argument('--seed',type=int,default=42)
    args=a.parse_args()
    train(args.arms,args.stride,args.seed)
