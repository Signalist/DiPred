"""Bounded sensitivity tests for the original full-correction regularizer."""
import argparse
from itertools import permutations
import torch
from spatial_subspace.patches import patches, Projector, decompose, diagnostics
from spatial_subspace.train import train, auxiliary
from .core import WEIGHTS, OUT


class LeadingModes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gram):
        values, vec = decompose(gram)
        usable, _, rank = diagnostics(values.clamp_min(0),4)
        gap = values.diff(dim=-1)[..., -4:].amin(-1)/values[..., -1].clamp_min(1e-24)
        usable = usable & (gap>.01)
        ctx.save_for_backward(values, vec, usable)
        ctx.mark_non_differentiable(usable, gap, rank)
        return vec[..., -4:], usable, gap, rank

    @staticmethod
    def backward(ctx, dq, *unused):
        values, vec, usable = ctx.saved_tensors
        q = vec[..., -4:]
        delta = values[..., None, -4:] - values[..., :, None]
        good = usable[...,None,None] & (delta.abs()>0)
        coeff = (vec.transpose(-1,-2) @ dq) / torch.where(good,delta,torch.ones_like(delta))
        part = vec @ (coeff*good) @ q.transpose(-1,-2)
        return (part+part.transpose(-1,-2))*.5


def penalty(c, arm, fixed, step):
    if arm=='half':
        return auxiliary(c,'C',fixed,step)
    m = patches(c)
    gram = (m @ m.transpose(-1,-2))/m.size(-1)
    if arm=='rank2':
        p,ok,gap,rank = Projector.apply(gram,2)
        score = (p[:,1:]*p[:,:-1]).sum((-1,-2))/2
    elif arm=='matched':
        q,ok,gap,rank = LeadingModes.apply(gram)
        sim = (q[:,1:].transpose(-1,-2) @ q[:,:-1]).square()
        perms = torch.tensor(list(permutations(range(4))),device=c.device)
        score = sim[...,torch.arange(4,device=c.device),perms].mean(-1).amax(-1)
    else:
        raise ValueError(arm)
    mask = ok[:,1:] & ok[:,:-1]
    return ((1-score)*mask).sum()/mask.sum().clamp_min(1), dict(valid=mask.float().mean().item(),
            gap05=gap.quantile(.05).item(),effective_rank=rank.mean().item(),rms=c.detach().square().mean().sqrt().item())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',type=int,nargs='+',required=True)
    parser.add_argument('--arms',nargs='+',required=True,choices=['A','matched','half','rank2'])
    a=parser.parse_args()
    train(a.arms,a.seeds,penalty=penalty,gradient_fractions={'half':.05},weights=WEIGHTS,out=OUT)
