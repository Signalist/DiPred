"""Local spatial states with legal forward and reverse physical-lead updates."""
import torch
from torch import nn
from torch.nn import functional as F

from ridge_data import SCALE

ARMS=("bidirectional","causal","parallel","zero_native")


def scan(gate,value,initial):
    """Evaluate the affine recurrence in parallel using products of carries."""
    assert gate.shape==value.shape and initial.shape[2]==1
    log_prefix=gate.log().cumsum(2)
    w=log_prefix.unsqueeze(3)-log_prefix.unsqueeze(2)
    chronological=torch.ones(w.shape[2:4],device=w.device,dtype=torch.bool).tril()
    w=w.masked_fill(~chronological[None,None,:,:,None,None],-torch.inf).exp()
    return (w*((1-gate)*value).unsqueeze(2)).sum(3)+log_prefix.exp()*initial


class Smoother(nn.Module):
    def __init__(self):
        super().__init__()
        width=12
        self.image=nn.Conv3d(18,width,3,padding=1)
        self.support=nn.Conv3d(14,width,3,padding=1)
        self.initialize=nn.Conv3d(width,2*width,1)
        self.evidence=nn.Conv3d(2*width,2*width,1)
        self.current=nn.Conv3d(2*width,width,3,padding=1)
        self.out=nn.Conv3d(width,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,query,support,arm):
        z=F.silu(self.image(query))
        local=F.avg_pool3d(z,(1,2,2))
        obs=F.avg_pool3d(F.silu(self.support(support)),(1,2,2)).mean(2,keepdim=True)
        start,end=self.initialize(obs).tanh().chunk(2,1)
        control,evidence=self.evidence(torch.cat((local,obs.expand_as(local)),dim=1)).chunk(2,1)
        evidence=evidence.tanh()
        carry=.1+.8*control.sigmoid()
        if arm=="parallel":
            distance=(control.unsqueeze(3)-control.unsqueeze(2)).square()
            # All positions see the complete legal issued sequence.
            before=((-distance+control.unsqueeze(2)).softmax(3)*evidence.unsqueeze(2)).sum(3)+start
            after=((-distance-control.unsqueeze(2)).softmax(3)*evidence.unsqueeze(2)).sum(3)+end
        else:
            before=scan(carry,evidence,start)
            if arm=="causal":
                after=scan(1-carry,evidence,end)
            else:
                after=scan((1-carry).flip(2),evidence.flip(2),end).flip(2)
        state=torch.cat((before,after),1)
        mapped=F.interpolate(F.silu(self.current(state)),size=z.shape[2:],mode="trilinear",align_corners=False)
        value=F.interpolate(self.out(z+mapped),size=(20,32,64),mode="trilinear",align_corners=False)
        return (value-value.mean(2,keepdim=True))*SCALE,state
