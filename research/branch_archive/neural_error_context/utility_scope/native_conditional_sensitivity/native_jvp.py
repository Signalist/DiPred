"""Differentiate one original Native rollout along legal observed directions."""

from context_data import MOTION

from hashlib import sha256
import inspect
from time import perf_counter

import numpy as np
import torch

from dynamic_corrector import DERANGEMENTS
from revision_data import ReferenceIssue

DRIVES = ("signed","scrambled","motion")
STEPS = (99,66,33,0)
RESPONSES = ("signed","scrambled","motion","first_stage","clean_revision")


def native_loader():
    issue = ReferenceIssue.__init__.__globals__["Issue"]
    native = issue.__init__.__globals__["Native"]
    return native()


def rms(x):
    return x.square().mean((1,2,3,4),keepdim=True).sqrt()


def centered(x):
    return x-x.mean(2,keepdim=True)


def embed_last4(v):
    return torch.cat((v.new_zeros((len(v),2,16,*v.shape[-2:])),v),dim=2)


def legal_drives(x,error):
    """Return true observed-only perturbations with matched norms."""
    assert x.shape[1:]==(2,20,32,64) and error.shape[1:]==(2,4,32,64)
    truth = centered(error)
    key = x.detach().cpu().contiguous().numpy()
    ids = [int.from_bytes(sha256(v.tobytes()).digest()[:8],"little") for v in key]
    order = torch.as_tensor([DERANGEMENTS[i%len(DERANGEMENTS)] for i in ids],device=x.device)
    q = truth.gather(2,order[:,None,:,None,None].expand_as(truth))
    move = centered(x[:,:,-5:].diff(dim=2))
    known = centered(x[:,:,-4:])
    heading = x[:,:,-1:].expand_as(move)
    axis = torch.zeros_like(heading)
    axis[:,0] = 1.
    ve = next_unit(move,known,heading,axis)
    amp = truth.norm(dim=1,keepdim=True)
    motion = ve*amp
    torch.testing.assert_close(rms(truth),rms(q),atol=1e-7,rtol=3e-6)
    torch.testing.assert_close(motion.norm(dim=1,keepdim=True),amp,atol=1e-7,rtol=3e-6)
    return {name:embed_last4(v) for name,v in zip(DRIVES,(truth,q,motion))}


def next_unit(move,known,heading,axis):
    basis = axis
    for candidate in (heading,known,move):
        basis = torch.where(candidate.norm(dim=1,keepdim=True)>1e-12,candidate,basis)
    return basis/basis.norm(dim=1,keepdim=True)


def linearized(output,observation,drivers,check=False):
    # The reverse pass is linear in a dummy output cotangent. Differentiating
    # with respect to only that cotangent gives exact J d for the same graph.
    seed = torch.zeros_like(output,requires_grad=True)
    pullback, = torch.autograd.grad(output,observation,grad_outputs=seed,create_graph=True,retain_graph=True)
    fields = {}
    for i,(name,d) in enumerate(drivers.items()):
        answer, = torch.autograd.grad(pullback,seed,grad_outputs=d,retain_graph=i<len(drivers)-1)
        fields[name] = answer.detach()
    evidence = None
    if check:
        s = torch.linspace(-1.,1.,output[0].numel(),device=output.device,dtype=output.dtype).reshape_as(output[:1])
        s = s.expand_as(output)
        exact, = torch.autograd.grad(output,observation,grad_outputs=s,retain_graph=True)
        v = drivers["signed"]
        a = (fields["signed"].double()*s).flatten(1).sum(1)
        b = (exact.double()*v).flatten(1).sum(1)
        torch.testing.assert_close(a,b,rtol=8e-4,atol=3e-5)
        evidence = (a-b).abs().cpu().tolist()
    return fields,evidence


def timed_forward(native,past,expected):
    steps,clean = [],[]
    def capture(_,args,output):
        steps.append(tuple(args[1].detach().cpu().tolist()))
        clean.append(output)

    handle = native.net.net.register_forward_hook(capture)
    t = perf_counter()
    try:
        original = inspect.unwrap(type(native.net).rollout)
        state = original(native.net,(past-native.mean)/native.std)
        issued = state*native.std+native.mean
        torch.cuda.synchronize()
    finally:
        handle.remove()
    assert steps==[(j,)*len(past) for j in STEPS]
    mismatch = rms(issued.detach()-expected).flatten()
    torch.testing.assert_close(issued.detach(),expected,atol=3e-5,rtol=4e-4)
    return issued,clean,mismatch,perf_counter()-t,4*len(past)


@torch.enable_grad()
def response(native,x,error,previous,check=False):
    past = x.cuda().float().contiguous().detach().clone().requires_grad_(True)
    driver = legal_drives(past.detach(),error.cuda())
    torch.cuda.synchronize()
    issued,clean,mismatch,seconds,calls = timed_forward(native,past,previous.cuda())
    start = perf_counter()
    result,evidence = linearized(issued,past,driver,check)
    early,_ = linearized(clean[0]*native.std+native.mean,past,{"signed":driver["signed"]})
    result.update(first_stage=early["signed"],clean_revision=(clean[-1]-clean[0]).detach()*native.std)
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    assert all(torch.isfinite(v).all() for v in result.values())
    assert all(p.grad is None for p in native.net.parameters())
    aux = {"forward_seconds":seconds,"derivative_seconds":elapsed,"calls":calls,
           "cached_rms":mismatch.cpu().tolist(),"adjoint_error":evidence}
    return {k:v.cpu() for k,v in result.items()},aux
