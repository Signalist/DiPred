"""Floating-point and gradient sanity using one real source history."""
import json
import torch
from local_data import HERE, device
from issued import bundle
from spatial_cycle import center_net
from phase_net import move
from time_clock import resample_time
from clock_controls import ClockControl


def main():
    device();torch.manual_seed(421)
    x,bank,y=[v[:1].cuda().contiguous() for v in bundle('source_selection')['data']]
    c=center_net('signed')(x,bank)
    scale=c.std().item()
    zeros=torch.zeros_like(c)
    xt=torch.ones_like(c)*.224
    xn=torch.ones_like(c)*-.354
    resp=resample_time(x,c,xt)
    exp=.776*c+.224*torch.cat((c[:,:,1:],c[:,:,-1:]),2)
    assert torch.allclose(resp,exp,atol=2e-6)
    pred=resample_time(x,c,xn)
    expected=.646*c+.354*torch.cat((x[:,:,-1:],c[:,:,:-1]),2)
    assert torch.allclose(pred,expected,atol=2e-6)
    backward_error=(pred-expected).abs().max().item()
    shift=zeros.clone();shift[:,0]=1
    check=move(c,shift)
    expected=c[:,:,:,:,:-1]-c[:,:,:,:,1:]
    assert torch.allclose(check[:,:,:,:,1:],expected,atol=2e-6)
    q=ClockControl('symmetric_time').cuda()
    p,_,_,_=q(x,bank,c,True);assert torch.equal(p,c)
    (p-y).square().mean().backward()
    grad=q.head[-1].weight.grad[2:].norm().item();assert grad>0
    # A nonzero random motion verifies the explicit two-sided interpolation against its direct expression.
    with torch.no_grad():
        q.head[-1].weight.normal_(0,.02)
        _,a,_,path=q(x,bank,c,True)
        actual=q(x,bank,c)
        exact=.5*(resample_time(x,c,path)+resample_time(x,c,-path))+a
        err=(actual-exact).abs().max().item()
        assert err<1e-5
    (HERE/'numerics.json').write_text(json.dumps(dict(identity_spatial=(move(c,zeros).abs().max()).item(),
            fractional_time_forward=(resp-exp).abs().max().item(),fractional_time_backward=backward_error,
            unit_spatial_error=(check[:,:,:,:,1:]-expected).abs().max().item(),symmetric_head_initial_grad=grad,
            symmetric_actual_expression_max=err,source_field_sd=scale),indent=2)+'\n')

if __name__=='__main__':
    main()
