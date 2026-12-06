"""Shared support/query encoder and physical vector forecast."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from evidence import KEYS, VALUE, key, normalize, hist_fields

ARMS=('shared','pool','unsigned','mispair','no_error','history','blend')
QUERY_CANDIDATES=3


class MemoryRepair(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm=arm
        self.embed=nn.Sequential(nn.Conv2d(KEYS,20,1),nn.SiLU(),nn.Conv2d(20,12,1))
        self.value=nn.Sequential(nn.Conv2d(KEYS+VALUE,24,1),nn.SiLU(),nn.Conv2d(24,12,1))
        self.history=nn.Sequential(nn.Conv2d(44,20,3,padding=1),nn.SiLU(),nn.Conv2d(20,16,3,padding=1),nn.SiLU())
        self.decoder=nn.Sequential(nn.Conv2d(69,32,1),nn.SiLU(),nn.Conv2d(32,32,3,padding=1),nn.SiLU(),
                                   nn.Conv2d(32,14,1))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def retrieve(self,k_support,v_support,k_query,mode):
        n,q=k_query.shape[:2]
        s=k_support.size(1)
        h,w=k_support.shape[-2:]
        sup=self.embed(k_support.flatten(0,1)).reshape(n,s,12,h,w)
        qry=self.embed(k_query.flatten(0,1)).reshape(n,q,12,h,w)
        if mode=='pool':
            qry=qry.mean(1,keepdim=True).expand_as(qry)
        values=self.value(torch.cat((k_support,v_support),2).flatten(0,1)).reshape(n,s,12,h,w)
        logits=torch.einsum('nqchw,nschw->nqshw',qry,sup)/math.sqrt(12)
        scores=logits.softmax(2)
        result=torch.einsum('nqshw,nschw->nqchw',scores,values)
        return result,scores

    def forward(self,x,z,h,keys,signed,magnitude,intervention=None,details=False):
        mode=self.arm if intervention is None else intervention
        if self.arm=='history':
            z=hist_fields(z)
            directions=z[:,:,[2,3,0]]-z[:,:,[3,1,2]]
        else:
            directions=z[:,:,[4,5,6]]-z[:,:,[3,2,1]]
        n=len(x)
        m,s=normalize(x)
        q=h[:,:,None].expand(-1,-1,QUERY_CANDIDATES,-1,-1,-1)
        kq,_=key(x,q,directions)
        if mode=='unsigned':
            value=magnitude
        elif mode=='mispair':
            # Permute complete measured value tokens with their original spatial fields.
            value=signed.roll(7,1)
        elif mode=='no_error':
            value=torch.zeros_like(signed)
        else:
            value=signed
        ctx,scores=self.retrieve(keys,value,kq.flatten(1,2),mode)
        ctx=ctx.reshape(n,3,20,12,8,16).permute(0,2,1,3,4,5).flatten(2,3)
        history_in=torch.cat((((x-m)/s).asinh().flatten(1,2),(m/s).squeeze(2).asinh(),s.squeeze(2).log()),1)
        hist=self.history(history_in)[:,None].expand(-1,20,-1,-1,-1)
        bank=((z-m[:,:,None])/s[:,:,None]).asinh().permute(0,3,1,2,4,5).reshape(n,20,14,32,64)
        center=((h-m)/s).asinh().transpose(1,2)
        up=F.interpolate(ctx.flatten(0,1),size=(32,64),mode='bilinear',align_corners=False).unflatten(0,(n,20))
        lead=torch.linspace(0,1,20,device=x.device)[None,:,None,None,None].expand(n,-1,1,32,64)
        a=torch.cat((hist,bank,center,up,lead),2).flatten(0,1)
        coef=self.decoder(a).reshape(n,20,2,7,32,64).permute(0,2,3,1,4,5)
        if self.arm=='blend':
            delta=(coef.tanh()*(z-h[:,:,None])).sum(2)
        else:
            delta=s*(coef.sum(2)/math.sqrt(7))
        p=h+delta
        if details:
            entropy=-(scores*scores.clamp_min(1e-12).log()).sum(2).mean()
            ctx_var=ctx.var(dim=1,unbiased=False).mean()
            return p,delta,entropy,ctx_var
        return p
