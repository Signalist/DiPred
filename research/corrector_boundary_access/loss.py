"""Original four residual regularizers and independently named boundary priors."""
import torch

from research.corrector_cross_window_spacetime.loss import boundary_differences
from research.corrector_residual_optimization.model import components

from .protocol import COMMON, TERMS

BOUNDARIES = ("boundary_velocity","boundary_acceleration","flow_acceleration")


def flow_offsets(native, observed, scale):
    p1,p2=native.detach()[:, :, :2].unbind(dim=2)
    w19,w20=observed.detach()[:, :, -2:].unbind(dim=2)
    return torch.stack(((p1-2*w20+w19)/scale,(p2-2*p1+w20)/scale),dim=2)


def weights_for(spec, mu):
    tag=spec["objective"]
    if tag=="MSE":
        return {}
    if tag=="only":
        return {spec["term"]:COMMON[spec["term"]]}
    if tag=="drop":
        return {k:v for k,v in COMMON.items() if k!=spec["term"]}
    if tag=="J4":
        return dict(COMMON)
    if tag=="legacy":
        return {**COMMON,BOUNDARIES[0]:1/19,BOUNDARIES[1]:1/18}
    index,key,divisor={"weak-RV":(0,"RV",19),"weak-RA":(1,"RA",18),
                       "FLOW-A":(2,"FLOW-A",18)}[tag]
    return {**COMMON,BOUNDARIES[index]:mu[key]/divisor}


def loss_values(prediction,target,history,weights,offsets):
    parts=components(prediction,target,tuple(term for term in weights if term in TERMS))
    if BOUNDARIES[0] in weights or BOUNDARIES[1] in weights:
        v,a1,a2=boundary_differences(prediction,history)
        if BOUNDARIES[0] in weights:
            parts[BOUNDARIES[0]]=v.square().mean()
        if BOUNDARIES[1] in weights:
            parts[BOUNDARIES[1]]=a1.square().mean()+a2.square().mean()
    if BOUNDARIES[2] in weights:
        r1,r2=prediction[:, :, :2].unbind(dim=2)
        f1,f2=offsets.detach().unbind(dim=2)
        parts[BOUNDARIES[2]]=(r1+f1).square().mean()+(r2-2*r1+f2).square().mean()
    return parts
