"""Add globally demeaned block structure outside all actual mixing directions."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from block_data import BLOCK, BLOCKS, blocks
from state_head import BlockHead, Packet, pack

SLOW_ARMS = ("slow_signed_recurrent","slow_signed_parallel","slow_motion_recurrent")


@dataclass
class SlowPacket:
    high: Packet
    basis: torch.Tensor
    raw_difference: torch.Tensor

    @property
    def anchor(self):
        return self.high.anchor


@torch.no_grad()
def orthonormal_means(d):
    b,c,t,h,w = d.shape
    average = blocks(d).mean(3)
    eye = torch.eye(BLOCKS,device=d.device,dtype=d.dtype)-1/BLOCKS
    source_block = average.transpose(1,2)[:,:,:,None]
    candidate = (source_block*eye[None,:,None,:,None,None]).reshape(b,BLOCKS,c*BLOCKS*h*w).double()
    gram = candidate@candidate.transpose(1,2)
    values,vectors = torch.linalg.eigh(gram)
    threshold = torch.maximum(values[:,-1:]*1e-9,torch.full_like(values[:,-1:],1e-24))
    wgt = torch.where(values>threshold,values.clamp_min(1e-24).rsqrt(),0.)
    orthogonal = (vectors.transpose(1,2)*wgt[:,:,None])@candidate
    return orthogonal.reshape(b,BLOCKS,c,BLOCKS,h,w).to(d.dtype)


def slow_project(value,basis):
    v = value-value.mean(2,keepdim=True)
    w = torch.einsum("nacbhw,ncbhw->na",basis,v)
    fixed = v-torch.einsum("na,nacbhw->ncbhw",w,basis)
    return fixed-fixed.mean(2,keepdim=True)


def slow_pack(rows,fields,points,alpha):
    p = pack(rows,fields,points,alpha)
    d = (points[1]-points[0]).cuda()
    basis = torch.cat([orthonormal_means(sample) for sample in d.split(32)])
    sample = min(16,len(d))
    d_mean = blocks(d[:sample]).mean(3)
    control = slow_project(blocks(p.anchor[:sample]).mean(3),basis[:sample])
    normalize = d_mean.square().mean((1,3,4)).clamp_min(1e-20).sqrt()
    assert (((control*d_mean).mean((1,3,4))/normalize).abs().max()<3e-6)
    return SlowPacket(p,basis,d)


class SlowHead(BlockHead):
    def forward(self,p,idx,arm):
        _,fast,state = super().forward(p.high,idx,arm[5:])
        encoded = self.decode(torch.cat((state,state,state),1))
        n,c,t,h,w = encoded.shape
        v = F.pixel_shuffle(encoded.transpose(1,2).reshape(n*t,c,h,w),2)
        v = F.interpolate(v,size=p.anchor.shape[-2:],mode="bilinear",align_corners=False)
        v = v.reshape(n,t,2,*p.anchor.shape[-2:]).transpose(1,2)*p.high.phase.scale[idx]
        slow = slow_project(v,p.basis[idx]).repeat_interleave(BLOCK,2)
        total = fast+slow
        return p.anchor[idx]+total,total,state,slow
