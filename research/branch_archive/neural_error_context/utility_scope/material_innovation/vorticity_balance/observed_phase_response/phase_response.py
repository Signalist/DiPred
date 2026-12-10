"""Measure local phase responses using the same frozen short predictor."""

from dataclasses import dataclass

import torch

from episode_model import UNIT, coarse
from support_age import AGES, physical_history, positions

AGES_04 = (*AGES[1]["earlier"], *AGES[1]["recent"])
EPSILON = .10
CONTROLS = ("phase", "rotated", "motion", "prior_error")


def issue(model, inputs):
    n,t,c,length,h,w = inputs.shape
    flattened = inputs.reshape(n*t,c,length,h,w)
    outputs = []
    for group in flattened.split(160):
        labels = torch.ones(len(group),dtype=torch.long,device=inputs.device)
        outputs.append(model(group,2*labels,labels)[0])
    return torch.cat(outputs).reshape(n,t,2,h,w).transpose(1,2)


def perturbation(inputs):
    past = inputs[:,:,:,:4]
    change = past.diff(dim=3)
    first = change[:,:,:,:1]
    zero = torch.zeros_like(first)
    return torch.cat((first,change,zero),dim=3)


def rotate(v):
    a,b = v.unbind(2)
    return torch.stack((-b,a),dim=2)


def response(model, inputs, offset, step):
    plus, minus = [issue(model,inputs+s*step*offset) for s in (1,-1)]
    return (plus-minus)/(2*step)


def prefixes(path, indices):
    # A common index for all samples or one index table per sample.
    if indices.ndim == 2:
        return path[:,:,indices].permute(0,2,1,3,4,5).contiguous()
    rows = torch.arange(len(path),device=path.device)[:,None,None]
    return path.permute(0,2,1,3,4)[rows,indices].permute(0,1,3,2,4,5).contiguous()


@dataclass
class ObservedResponse:
    phase: torch.Tensor
    rotated: torch.Tensor
    error: torch.Tensor
    motion: torch.Tensor
    actual: torch.Tensor
    center: torch.Tensor
    last: torch.Tensor
    linear_error: float
    input_relative_shift: float


@torch.no_grad()
def observe(model, x, rate, audit=False):
    clock = coarse(physical_history(x,rate))
    index, target = positions(x.device,AGES_04,1)
    input_fields = prefixes(clock,index)
    assert input_fields.shape[2:4] == (2,5)
    tangent = perturbation(input_fields)
    assert torch.count_nonzero(tangent[:,:,:,-1]).item() == 0
    turned = rotate(tangent)
    torch.testing.assert_close(tangent.square().sum(2),turned.square().sum(2),rtol=0,atol=0)
    center = issue(model,input_fields)
    primary = response(model,input_fields,tangent,EPSILON)
    rotated = response(model,input_fields,turned,EPSILON)
    rms_error = float("nan")
    if audit:
        check = input_fields[:2]
        perturb = tangent[:2]
        half = response(model,check,perturb,EPSILON/2)
        same_shape = response(model,check,perturb,EPSILON)
        magnitude = same_shape.square().sum().clamp_min(1e-20)
        rms_error = float(((same_shape-half).square().sum()/magnitude).sqrt())
        for i, prefix in enumerate(index):
            allowed = torch.zeros(10,dtype=torch.bool,device=x.device)
            allowed[prefix] = True
            modified = clock[:2].clone()
            modified[:,:,~allowed] += .25
            original = issue(model,check)
            replacement = issue(model,prefixes(modified,index))
            torch.testing.assert_close(original[:,:,i],replacement[:,:,i],rtol=0,atol=0)
    actual = clock[:,:,target]
    last = input_fields[:,:,:,-1].transpose(1,2)
    shift = EPSILON * (tangent.square().mean()/input_fields.square().mean().clamp_min(1e-20)).sqrt()
    return ObservedResponse(primary,rotated,actual-center,center-last,actual,center,last,rms_error,float(shift))


@torch.no_grad()
def future_response(model, x, issued, rate):
    live = coarse(torch.cat((x,issued),dim=2))
    stride = (2/rate).to(dtype=torch.long)
    lead = torch.arange(20,40,device=x.device)
    offsets = torch.arange(5,0,-1,device=x.device)
    ids = lead[None,:,None] - stride[:,None,None]*offsets
    assert int(ids.min()) >= 0 and (ids<lead[None,:,None]).all()
    inputs = prefixes(live,ids)
    assert inputs.shape[2:4] == (2,5)
    shift = perturbation(inputs)
    center = issue(model,inputs)
    phase = response(model,inputs,shift,EPSILON)
    turned = response(model,inputs,rotate(shift),EPSILON)
    return phase,turned,center-inputs[:,:,:,-1].transpose(1,2)


def cells(field):
    n,c,t,h,w = field.shape
    return field.reshape(n,c,t,h//4,4,w//4,4).permute(0,2,3,5,1,4,6).flatten(4)


def unit(v, cutoff=1e-11):
    d = v.norm(dim=-1,keepdim=True)
    return torch.where(d>cutoff,v/d.clamp_min(cutoff),0.)


def matched(v, ref, cutoff=1e-11):
    mag = ref.norm(dim=-1,keepdim=True)
    v_unit = unit(v,cutoff)
    shared = (v.norm(dim=-1,keepdim=True)>cutoff) & (mag>cutoff)
    return torch.where(shared,mag*v_unit,ref)


def field_from_cells(cell):
    n,t,h,w,_ = cell.shape
    return cell.reshape(n,t,h,w,2,4,4).permute(0,4,1,2,5,3,6).reshape(n,2,t,4*h,4*w)


def observed_axes(data):
    primary = cells(data.phase)
    signed = cells(data.error)
    prior = signed[:,:2].mean(1,keepdim=True).expand_as(signed)
    entries = (primary,cells(data.rotated),cells(data.motion),prior)
    common = torch.stack([z.norm(dim=-1,keepdim=True)>1e-11 for z in entries]).all(0)
    return {name: torch.where(common,unit(value),0.) for name,value in zip(CONTROLS,entries)}


def encode_motion(v):
    return (v/UNIT).asinh()
