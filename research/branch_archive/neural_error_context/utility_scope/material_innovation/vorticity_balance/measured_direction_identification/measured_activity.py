"""Use strictly observed activity to express correction features in local velocity units."""

import torch

MODES = {"scale_signed":"signed","scale_motion":"motion","input_only_signed":"signed"}


def activity(part):
    past = part["features"][0][:,6:8].sinh()
    return past.square().mean(dim=(1,2,3,4)).sqrt()


def reference(part):
    scales = activity(part)
    rate = torch.as_tensor(part["rows"].rate.to_numpy(),device=scales.device)
    centre = torch.stack([scales[rate.eq(r)].median() for r in (1,2)])
    assert centre.min()>1e-4 and centre.isfinite().all()
    return centre


def adapt(part, rates, centre, mode):
    e0,error,q0,d0 = part["features"]
    if MODES[mode]=="motion":
        error = part["motion"]
    factor = (activity(part)/centre[rates-1]).clamp(.25,4)
    z = factor.view(-1,1,1,1,1)
    e = (e0.sinh()/z).asinh()
    q = (q0.sinh()/z).asinh()
    d = torch.cat(((d0[:,:10].sinh()/z).asinh(),d0[:,10:]),dim=1)
    output = torch.ones_like(z) if mode.startswith("input_only") else z
    return dict(part,features=(e,error/z,q,d),physical_factor=output,activity_ratio=factor)


@torch.no_grad()
def predict(net, part, batch_size=8):
    result = []
    for idx in torch.arange(len(part["c"]),device=part["c"].device).split(batch_size):
        delta,_ = net(*(v[idx] for v in part["features"]),"solve_aligned")
        result.append((part["c"][idx]+delta*part["physical_factor"][idx]).cpu())
    return torch.cat(result)
