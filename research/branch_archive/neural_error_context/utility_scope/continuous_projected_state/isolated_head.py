"""Read a trainable first slow coordinate separately within the legal field span."""

from dataclasses import dataclass

import torch

from block_data import BLOCK,BLOCKS,blocks
from continuous_head import ContinuousHead,ContinuousPacket,prepare

MODES = ("endpoint_whole","endpoint_local")


@dataclass
class EndpointPacket:
    original: ContinuousPacket
    temporal: torch.Tensor
    first_normal: torch.Tensor
    later_normal: torch.Tensor

    @property
    def anchor(self):
        return self.original.anchor


def normals(d,t):
    waves = t.view(BLOCKS,BLOCK,-1)
    products = torch.einsum("ncbkxy,bkf->nbcfxy",blocks(d.double()),waves)
    matrix = products.flatten(2)
    gram = matrix@matrix.transpose(1,2)
    v,e = torch.linalg.eigh(gram)
    floor = torch.maximum(v[:,-1:]*1e-9,torch.full_like(v[:,-1:],1e-24))
    weight = torch.where(v>floor,v.clamp_min(1e-24).rsqrt(),0.)
    q = ((e.transpose(1,2)*weight[:,:,None])@matrix).reshape_as(products)
    return q.float()


@torch.no_grad()
def packet(rows,fields,ends,alpha,anchor):
    p,w = prepare(rows,fields,ends,alpha,anchor)
    time = p.temporal.double()
    e = torch.eye(time.shape[1],device=time.device,dtype=time.dtype)
    v = e[0]-time[0]/time[0].norm()
    q = e-2*torch.outer(v,v)/v.square().sum()
    t = time@q
    assert t[0,0]>0 and t[0,1:].abs().max()<1e-12
    new = [torch.cat([normals(b,t[:,part]) for b in p.raw_difference.split(32)]) for part in (slice(0,1),slice(1,3))]
    return EndpointPacket(p,t.float(),*new),w


def remove(coefficients,span):
    along = torch.einsum("nbcfhw,ncfhw->nb",span,coefficients)
    return coefficients-torch.einsum("nb,nbcfhw->ncfhw",along,span)


class EndpointHead(ContinuousHead):
    def forward(self,p,idx,mode):
        assert mode in MODES
        _,total,state,previous_low = super().forward(p.original,idx,"signed_parallel")
        high = total-previous_low
        common = p.original.features.phase.scale[idx]
        v = self.decode_velocity(torch.cat((state,state,state),1),common,tuple(p.anchor.shape[-2:]))
        masses = p.temporal.view(BLOCKS,BLOCK,-1).sum(1)
        coeff = torch.einsum("bf,ncbhw->ncfhw",masses,v)
        boundary = coeff[:,:,:1] if mode=="endpoint_whole" else v[:,:,:1]*masses[:,0].norm()
        first = remove(boundary,p.first_normal[idx])
        later = remove(coeff[:,:,1:],p.later_normal[idx])
        slow = torch.einsum("tf,ncfhw->ncthw",p.temporal,torch.cat((first,later),2))
        slow = slow-slow.mean(2,keepdim=True)
        velocity = high+slow
        return p.anchor[idx]+velocity,velocity,state,slow


@torch.inference_mode()
def forecast(model,p,mode):
    ix = torch.arange(len(p.anchor),device=p.anchor.device)
    return torch.cat([model(p,i,mode)[0].cpu() for i in ix.split(12)])
