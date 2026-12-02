"""Check physical-lead interventions, common training draws, and the temporal error identity."""
import json
import numpy as np
import torch

from .data import ROOT
from .full_residual import FullResidual, weights
from .full_residual_resolution_effect import contrast
from wake_audit.evaluate import configure


def inputs_probe():
    torch.manual_seed(71)
    x = torch.randn(2,2,20,32,64,device="cuda")*.05
    b = x.roll(2,2)*.94
    moved = b.clone()
    moved[:,:,16] += .3
    permuted = b.clone()
    permuted[:,:,[16,18]] = b[:,:,[18,16]]
    rows = []
    for kind,interaction,architecture in (("ordered","temporal","resolution"),("bag","temporal","resolutionbag"),
                                         ("independent","independent","resolution")):
        torch.manual_seed(574)
        net = FullResidual(32,interaction,architecture=architecture).cuda().eval()
        ctx = net.prepare(x)
        def result(z):
            a,c = net(ctx,x,z,20)
            return a+c
        with torch.no_grad():
            value = result(b)
            change = float((result(moved)-value)[:,:,:5].abs().max())
            swap = float((result(permuted)-value)[:,:,:5].abs().max())
            if kind=="independent":
                assert change==0 and swap==0
            elif kind=="ordered":
                assert change>1e-7 and swap>1e-7
            else:
                assert change>1e-7 and swap<5e-8
        moved_grad = b.detach().requires_grad_()
        off = torch.autograd.grad(result(moved_grad)[:,:,:5].square().sum(),moved_grad)[0][:,:,16].norm()
        assert float(off)>0 if kind!="independent" else float(off)==0
        rows.append(dict(arm=kind,parameters=sum(p.numel() for p in net.parameters()),
                         distant_perturbation=change,within_five_swap=swap,distant_gradient=float(off)))
    assert len({r["parameters"] for r in rows})==1
    v = torch.randn(2,2,180,5,6,dtype=torch.float64)
    q = torch.randn_like(v)
    terms = contrast(v,q)
    assert len(terms)==5
    return rows


def training():
    states = []
    for interaction,variant in (("temporal","resolutionunits"),("temporal","resolutionbagunits"),
                                ("independent","resolutionunits")):
        p = weights(32,interaction,"direct",42,variant)
        states.append(torch.load(p.with_name(p.stem+"_resume.pt"),map_location="cpu"))
    assert all(a["numpy_rng"]==states[0]["numpy_rng"] for a in states)
    for steps in zip(*(s["progress"] for s in states)):
        for k in ("step","start_window","unroll","lr"):
            assert len({r[k] for r in steps})==1
    assert all(s["step"]==640 for s in states) and len({s["backbone_sample_calls"] for s in states})==1
    assert all(s["extra_label_calls"]==0 for s in states)
    assert all(torch.equal(s["torch_rng"],states[0]["torch_rng"]) for s in states)
    return dict(steps=[s["step"] for s in states],optimizer_calls=[s["backbone_sample_calls"] for s in states],
                same_source_draw_state=True,extra_label_calls=[s["extra_label_calls"] for s in states])


if __name__=="__main__":
    configure("cuda")
    d = dict(intervention=inputs_probe(),training=training())
    (ROOT/"results/full_residual_resolution_audit.json").write_text(json.dumps(d,indent=2)+"\n")
    print(d)
