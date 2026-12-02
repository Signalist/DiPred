"""Check that the matched controls remove only the specified component of each learned message."""
import json

import torch
from research.corrector_simple_baseline.model import SimpleCorrector

from .data import ROOT
from .simple_res_velocity import VelocityCorrespondence,sources


@torch.inference_mode()
def audit():
    torch.manual_seed(802)
    head=SimpleCorrector().double()
    head.net[-1].weight.normal_(std=.1)
    head.net[-1].bias.normal_(std=.1)
    units=torch.tensor([.12,.018],dtype=torch.float64).view(1,2,1,1,1)
    net=VelocityCorrespondence(head,"pool_fixed",units,.01).double()
    h,p=(torch.randn(2,2,20,5,11,dtype=torch.float64) for _ in range(2))
    captures=[]
    def inspect(k,d,g,m):
        captures.append(g)
    net.observe=inspect
    full=net(h,p);g4,g20=captures
    net.observe=None
    outputs={}
    for arm in ("pool_shared","pool_magnitude","pool_fixed_mean"):
        net.arm=arm
        outputs[arm]=net(h,p)
    a,b=(v.mean(2,keepdim=True) for v in sources(h,p,"moving"))
    contrast=(a-b)*.5
    signed=(g4-g20)*net.physical_units
    direct=head(h,p)
    shared_message=(g4+g20)*((a+b)*.5-p)*net.physical_units
    errors={
        "shared_recovers_same_additive_head":(outputs["pool_shared"]-shared_message-direct).abs().max(),
        "signed_difference":(full-outputs["pool_shared"]-signed*contrast).abs().max(),
        "unsigned_difference":(outputs["pool_magnitude"]-outputs["pool_shared"]-signed*contrast.abs()).abs().max(),
        "mean_control_matches_temporal_average":(outputs["pool_fixed_mean"]-direct-(full-direct).mean(2,keepdim=True)).abs().max(),
    }
    errors={k:float(v) for k,v in errors.items()}
    assert max(errors.values())<2e-12,errors
    (ROOT/"results"/"simple_res_pool_algebra.json").write_text(json.dumps(errors,indent=2)+"\n")
    print(errors)


if __name__=="__main__":
    audit()
