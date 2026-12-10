"""Cross-lead relation readout from cached clean-stage changes."""

import torch
from torch import nn
from torch.nn import functional as F

from hidden_resolution import block_mean, grow

WIRING=("signed_stages","unsigned_stages","displaced_stages","physical_relation")


def similarity(vector):
    norm=vector.square().sum(1,keepdim=True).sqrt().clamp_min(1e-6)
    unit=vector/norm
    return torch.einsum("ncthw,ncrhw->nrthw",unit,unit)


@torch.no_grad()
def relation_inputs(base, clean, frames):
    query,anchor,scale=base
    q=query["aligned"]
    step=clean.cuda().float()
    native=F.avg_pool3d(frames["b"].cuda(),(1,4,4))
    remainder=(step[:,-1]-native).square().mean((1,2,3,4)).sqrt()
    assert remainder.max()<2e-4, remainder.max()
    assert step.shape[1:]==(4,2,20,8,16)
    delta=step.diff(dim=1)
    signed=similarity(delta.flatten(1,2))
    energy=delta.square().sum(2).sqrt()
    unsigned=similarity(energy)
    control=signed.roll((5,5),dims=(1,2))
    torch.testing.assert_close(control.square().sum((1,2,3,4)),signed.square().sum((1,2,3,4)),
                               rtol=4e-6,atol=2e-7)
    history=F.avg_pool3d(frames["h"].cuda(),(1,4,4))
    locked=F.avg_pool3d(anchor,(1,4,4))
    sketch=native-history
    temporal=torch.cat((torch.zeros_like(sketch[:,:,:1]),torch.diff(sketch,dim=2)),dim=2)
    physical=similarity(torch.cat((native-locked,sketch,temporal),1))
    common=torch.cat((q,grow((energy/scale).log1p(),2)),dim=1)
    matrix={}
    for arm,edges in zip(WIRING,(signed,unsigned,control,physical)):
        matrix[arm]=torch.cat((common,grow(edges,2)),dim=1)
    assert len(matrix)==len(WIRING) and matrix[WIRING[0]].shape[1:]==(77,20,16,32)
    return (matrix,anchor,scale), remainder.cpu()


class DenoiseRelationReadout(nn.Module):
    def __init__(self,width=12):
        super().__init__()
        self.encoder=nn.Conv3d(57,width,(1,3,3),padding=(0,1,1))
        self.query=nn.Conv3d(width,8,1)
        self.key=nn.Conv3d(width,8,1)
        self.value=nn.Conv3d(width,width,1)
        self.condition=nn.Conv3d(width,1,1)
        self.readout=nn.Conv3d(2*width,4,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,x,anchor,scale,mode):
        current=F.silu(self.encoder(x[:,:57]))
        edge=x[:,57:]
        q,k,v=self.query(current),self.key(current),self.value(current)
        weights=torch.einsum("ncthw,ncrhw->nrthw",q,k)*(8**-.5)
        weights=weights+self.condition(current).tanh()*edge
        state=torch.einsum("nrthw,ncrhw->ncthw",weights.softmax(dim=1),v)
        mid,fine=self.readout(torch.cat((current,state),1)).split(2,1)
        mid=grow(F.avg_pool3d(mid,(1,2,2)),2)
        small=grow(F.avg_pool3d(fine,(1,2,2)),2)
        out=(mid-block_mean(mid))+(fine-small)
        return anchor+grow(out,2)*scale,state
