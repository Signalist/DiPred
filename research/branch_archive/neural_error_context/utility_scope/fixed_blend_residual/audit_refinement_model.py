"""Audit the candidate operators using a previously opened physical input packet."""

from dataclasses import replace
from pathlib import Path

import torch

from audit_coverage import write
from fit_dynamic import setup
from calibration_data import held_archive,held_fold
from refinement_net import ARMS,RefineHead,project
from stage_refinement_fields import HERE,filestamp


@torch.inference_mode()
def check():
    setup()
    _,meta,p,_,_=held_fold(3,42,held_archive())
    j=torch.arange(3,device=p.mean.device)
    torch.manual_seed(40183)
    net=RefineHead().cuda().eval()
    for name in ARMS:
        q,d,_=net(p,j,name)
        assert torch.equal(q,p.mean[j]) and torch.count_nonzero(d)==0
    # Exercise nonzero operator paths without fitting on this case.
    net.out.weight.normal_(0,.04)
    net.out.bias.normal_(0,.005)
    altered=p.query.clone()
    altered[:,:,10:]=altered[:,:,10:].flip(2)
    detail={}
    d0=p.difference[j]
    for name in ARMS:
        now,delta,_=net(p,j,name)
        tail,_,_=net(replace(p,query=altered),j,name)
        torch.testing.assert_close(now[:,:,:10],tail[:,:,:10],rtol=1e-6,atol=1e-7)
        pr=project(delta,d0)
        line=(delta*d0).mean((1,3,4)).abs().max().item()
        if name=="span":
            assert (delta-pr).abs().max()<3e-7
        if name in ("outside","unsigned_outside"):
            assert line<2e-8
        detail[name]=dict(projection_abs_max=line,late_flipped_query_changes_prediction=float((tail-now).abs().max()))
    assert torch.count_nonzero(project(net(p,j,"direct")[1],d0*0))==0
    count=sum(a.numel() for a in net.parameters())
    write(HERE/"model_audit.json",dict(code=filestamp(Path(__file__)),input_hashes=meta.input_sha256.iloc[:3].tolist(),
         parameters=count,zero_init=True,no_held_true_target_used_in_fit=True,prefix_exact_to_tolerance=True,
         zero_difference_defined=True,nonzero_path_test=detail,new_native_denoises=0,new_confirmation_opened=0))


if __name__=="__main__":
    check()
