"""Verify the conditional transition inputs on a small registered physical batch."""

import torch

from episode_data import Support
from history_basis import native_defaults
from kinematics_data import device
from projected_phase import select
from signed_transition import design, freeze_inputs, previous_errors


def main():
    device()
    native_defaults()
    pool,_,_ = select("fit")
    x,h,c,b,y = (pool[k][:4] for k in ("x","h","combo","native","y"))
    helper = Support()
    for mode in ("observed","ordinary","strong_history"):
        z,driver,a,centre = freeze_inputs(mode,x,h,c,b,helper,verify=True)
        t = x[:,:,16:] if mode=="observed" else y
        f = design(z,driver,a["ordered"])
        g = design(z,driver,a["mispaired"],previous_errors(t-centre))
        assert f.isfinite().all() and g.isfinite().all()
        if mode=="observed":
            xp=x.clone()
            xp[:,:,16:]+=1
            zz,dd,aa,cc=freeze_inputs(mode,xp,h*0,c*0,b*0,helper,verify=True)
            assert torch.equal(zz,z) and torch.equal(dd,driver) and torch.equal(cc,centre)
            assert all(torch.equal(aa[k],a[k]) for k in a)
        print(mode, tuple(f.shape), tuple(g.shape), "legal fields, finite stable maps, and shuffled marginals verified.",flush=True)


if __name__=="__main__":
    main()
