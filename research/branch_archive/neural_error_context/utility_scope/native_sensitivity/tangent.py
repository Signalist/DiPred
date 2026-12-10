"""Forward-mode derivative of the physical native predictor at a legitimate history direction."""
import torch
from native_vjp import Sensitivity

def tangent(native,x,capture=None):
    v=torch.zeros_like(x);v[:,:,-4:]=Sensitivity.perturbations(x)[0]
    with torch.autograd.forward_ad.dual_level():
        dual=torch.autograd.forward_ad.make_dual(x,v)
        # torch.no_grad on the released call does not disable forward-mode AD.
        native_dual=native(dual)
        a,j=torch.autograd.forward_ad.unpack_dual(native_dual)
        if j is None:raise RuntimeError('Native discarded forward AD')
    return a.detach(),j.detach()

if __name__=='__main__':
    from sv_paths import source,HERE
    from flow import Native
    from fit_state import device
    import json
    device();n=Native();out=[]
    for r in ('source_selection','sim_validation'):
        x=source(r)['x'][:2].cuda();a,j=tangent(n,x);primal=n(x);v=torch.zeros_like(x);v[:,:,-4:]=Sensitivity.perturbations(x)[0]
        eps=.01;fd=(n(x+eps*v)-n(x-eps*v))/(2*eps)
        out.append(dict(role=r,primal_error=float((a-primal).abs().max()),fd_relative=float((j-fd).norm()/j.norm()),J_rms=float(j.square().mean().sqrt())))
        assert torch.equal(a,primal) and out[-1]['fd_relative']<.01
    (HERE/'tangent_e0.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
