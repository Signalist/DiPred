"""Independent stencil, loss and endpoint-input invariants."""
import torch

from research.corrector_cross_window_spacetime.loss import (
    boundary_differences, loss_values as archived_loss, weights_for as archived_weights,
)
from research.corrector_cross_window_spacetime.matrix import grid as archived_grid

from research.corrector_cross_window_spacetime.model import design as old_design

from .diagnostics import free_output
from .loss import BOUNDARIES, flow_offsets, loss_values, weights_for
from .model import design
from .protocol import COMMON, grid


def verify():
    rng=torch.Generator().manual_seed(42)
    shape=(2,2,20,4,5)
    prediction,target,observed,native,previous=[
        torch.randn(shape,generator=rng,dtype=torch.float64) for _ in range(5)]
    prediction.requires_grad_()
    observed.requires_grad_()
    native.requires_grad_()
    scale=2.3
    history=((observed-previous)/scale).detach().requires_grad_()
    offset=flow_offsets(native,observed,scale)
    legacy=weights_for(grid()["R-local_legacy"],{})
    old=archived_weights(archived_grid()["CR-R-J4-cross-add"],COMMON)
    assert legacy==old
    prior=archived_loss(prediction,target,history,old)
    recent=loss_values(prediction,target,history,legacy,offset)
    assert set(prior)==set(recent) and all(torch.equal(prior[key],recent[key]) for key in prior)
    for truth in (target,torch.zeros_like(target)):
        actual=loss_values(prediction,truth,history,legacy,offset)
        if truth is not target:
            assert recent["magnitude"].item()>0
            assert torch.equal(actual["magnitude"],recent["magnitude"])
            assert not actual["direction"].item() and recent["direction"].item()>0
    assert torch.equal(recent["velocity"],prediction.diff(dim=2).square().mean())
    assert torch.equal(recent["acceleration"],prediction.diff(n=2,dim=2).square().mean())
    assert prediction.diff(dim=2).shape[2]==19 and prediction.diff(n=2,dim=2).shape[2]==18

    velocity,a1,a2=boundary_differences(prediction,history)
    h=history.detach()
    splice=torch.cat((h[:,:,-2:],prediction),dim=2)
    assert torch.equal(velocity,splice.diff(dim=2)[:,:,1])
    torch.testing.assert_close(a1,splice.diff(n=2,dim=2)[:,:,0],rtol=0,atol=1e-14)
    torch.testing.assert_close(a2,splice.diff(n=2,dim=2)[:,:,1],rtol=0,atol=1e-14)
    grad,hgrad=torch.autograd.grad(sum(recent[k] for k in BOUNDARIES[:2]),
                                  (prediction,history),allow_unused=True,retain_graph=True)
    assert hgrad is None and torch.count_nonzero(grad[:,:,:2]) and not torch.count_nonzero(grad[:,:,2:])
    r1,r2=prediction[:,:,:2].unbind(2)
    n1,n2=native[:,:,:2].unbind(2)
    p19,p20=previous[:,:,-2:].unbind(2)
    w19,w20=observed[:,:,-2:].unbind(2)
    u1,u2=n1+scale*r1,n2+scale*r2
    f1=(u1-2*w20+w19)/scale
    f2=(u2-2*u1+w20)/scale
    torch.testing.assert_close(f1,a1+(n1-2*p20+p19)/scale,rtol=0,atol=1e-14)
    torch.testing.assert_close(f2,a2+(n2-2*n1+p20)/scale,rtol=0,atol=1e-14)
    flow=loss_values(prediction,target,history,{BOUNDARIES[2]:1/18},offset)[BOUNDARIES[2]]
    torch.testing.assert_close(flow,f1.square().mean()+f2.square().mean(),rtol=0,atol=1e-14)
    fgrad,*past=torch.autograd.grad(flow,(prediction,history,native,observed),allow_unused=True)
    assert all(x is None for x in past)
    assert torch.count_nonzero(fgrad[:,:,:2]) and not torch.count_nonzero(fgrad[:,:,2:])

    past=(observed.detach()-previous).float()
    obs,point=observed.detach().float(),native.detach().float()
    norm=dict(mean=0.,std=1.)
    local=design(obs,point,norm,scale,"R-local",past)
    assert torch.equal(local,old_design(obs,point,norm,scale,"CR-R",past))
    endpoint=design(obs,point,norm,scale,"R-endpoint",past)
    assert torch.equal(local[:,:8],endpoint[:,:8]) and not torch.count_nonzero(local[:,8:])
    last=past[:,:,-1:]
    trend=last-past[:,:,-2:-1]
    assert torch.equal(endpoint[:,8:10],(last/scale).expand_as(past))
    assert torch.equal(endpoint[:,10:12],(trend/scale).expand_as(past))
    changed=past.clone()
    changed[:,:,-2]+=1.
    updated=design(obs,point,norm,scale,"R-endpoint",changed)
    assert torch.equal(endpoint[:,8:10],updated[:,8:10])
    updated_trend=(changed[:,:,-1:]-changed[:,:,-2:-1])/scale
    assert torch.equal(updated[:,10:12],updated_trend.expand_as(changed))

    from .publication import PreviousRelease, issue

    class Native:
        norm=dict(mean=0.,std=1.)

        @staticmethod
        def native(window):
            return window*.25

    def head(inputs):
        return inputs[:,6:8]

    forecaster=Native()
    earlier=previous.float()
    version="fixture-reference"
    cached=PreviousRelease("trajectory",(0,20),version,forecaster.native(earlier))
    hot,new=issue(forecaster,head,obs,"trajectory",20,version,"R-endpoint",scale,previous=cached)
    recompute,_=issue(forecaster,head,obs,"trajectory",20,version,"R-endpoint",scale,earlier=earlier)
    assert torch.equal(hot,recompute)
    assert new.trajectory=="trajectory" and new.version==version and new.target==(20,40)
    assert torch.equal(new.native,forecaster.native(obs))
    for invalid in (cached._replace(trajectory="other"),cached._replace(target=(1,21)),
                    cached._replace(version="stale")):
        try:
            issue(forecaster,head,obs,"trajectory",20,version,"R-endpoint",scale,previous=invalid)
        except AssertionError:
            pass
        else:
            raise AssertionError("publication accepted a mismatched previous release")

    y=target[:,:,:2]
    anchor=h[:,:,-1:]
    estimate=free_output(y,anchor,((1.,0.),),(1/19,))
    torch.testing.assert_close(estimate[:,:,0],(y[:,:,0]/20+anchor[:,:,0]/19)/(1/20+1/19))
    torch.testing.assert_close(estimate[:,:,1],y[:,:,1])
    return dict(passed=True,original_terms_identical=True,independent_MAG_DIR_masks=True,
                internal_vel=19,internal_acc=18,boundary_vel=19,boundary_acc=18,flow_acc=18,
                history_stopped=True,flow_history_cancels=True,first_two_gradient_support=True,
                analytic_first_order=True,local_archive_layout=True,full_history_and_derived_slots=True,
                previous_release_identity_checked=True,cache_recompute_equal=True)
