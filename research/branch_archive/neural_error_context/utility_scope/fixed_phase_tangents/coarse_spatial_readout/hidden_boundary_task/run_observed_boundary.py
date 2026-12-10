"""Compare fine residual time convolutions with measured or missing pre-issue features."""

from pathlib import Path

import torch
from torch.nn import functional as F

from hidden_resolution import ResolutionReadout, block_mean, detailed, grow, permute_tiles
from local_corrector import pool
from matched_training import run


HERE=Path(__file__).resolve().parent
MODES={"symmetric_detail":("symmetric","exact"),
       "causal_zero":("zero","exact"),
       "causal_observed":("observed","exact"),
       "causal_observed_permuted":("observed","permuted")}


@torch.no_grad()
def before_issue(record):
    q,a,s=detailed(record)
    base=q["aligned"]
    observed=record[0]["x"].cuda()
    values=observed[:,:,-2:]-observed[:,:,-1:]
    look=base[:,:,:1].expand(-1,-1,2,-1,-1).clone()
    conventional=grow(pool(values/s).asinh(),4)
    look[:,5:7]=conventional
    look[:,7:9]=conventional
    look[:,9:14]=0
    look[:,14:15]=look.new_tensor([-1,0]).div(20).asinh()[None,None,:,None,None]
    look[:,16:18]=0
    high=F.avg_pool3d(values/s,(1,2,2))
    look[:,38:40]=(high-block_mean(high)).asinh()
    look[:,40:46]=0
    alternate=look.clone()
    alternate[:,34:]=permute_tiles(look[:,34:])
    torch.testing.assert_close(alternate[:,34:].square().sum((3,4)),look[:,34:].square().sum((3,4)),atol=4e-6,rtol=4e-6)
    return {"exact":torch.cat((look,base),2),"permuted":torch.cat((alternate,base),2)},a,s


class ObservedBoundaryReadout(ResolutionReadout):
    def forward(self,query,anchor,scale,mode):
        if mode=="symmetric":
            return super().forward(query[:,:,2:],anchor,scale,"detail")
        spatial=self.spatial(query)
        current=spatial[:,:,2:]
        if mode=="zero":
            spatial=torch.cat((torch.zeros_like(spatial[:,:,:2]),current),2)
        kernel=self.temporal[0]
        decoded=F.conv3d(spatial,kernel.weight,kernel.bias)
        z=self.temporal[1](decoded)
        output=self.readout(torch.cat((current,z),1))
        coarse=block_mean(output[:,:2])
        detail=output[:,2:]-block_mean(output[:,2:])
        return anchor+grow(coarse+detail,2)*scale,z


if __name__=="__main__":
    run(ObservedBoundaryReadout,MODES,before_issue,HERE/"observed_boundary_fit",
        HERE/"OBSERVED_BOUNDARY_PROTOCOL.md",__file__,42)
