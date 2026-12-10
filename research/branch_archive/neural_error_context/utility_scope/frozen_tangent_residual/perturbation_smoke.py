"""Check true-supervised reverse gradients through the lawful initial-latent JVP."""

import json
from pathlib import Path
import time

import torch
from flow import configure
from frozen_inputs import load_activity
from kinematics_data import device, digest
from latent_tangent_probe import generator, native_map, STEPS
from state_data import Native


HERE=Path(__file__).resolve().parent


def differentiable_tangent(native,cond,direction):
    ad=torch.autograd.forward_ad
    with ad.dual_level():
        initial=ad.make_dual(torch.zeros_like(cond),direction)
        primal,v=ad.unpack_dual(native_map.__wrapped__(native,cond,initial))
        assert v is not None
    return primal,v


def center(x):
    return x-x.mean(2,keepdim=True)


def main():
    device()
    data,table,identity=load_activity("fit")
    ii=[v.index[0] for _,v in table.groupby("domain")]
    assert len(ii)==2
    x,b,c,y=(data[k][ii] for k in ("x","native","simple_refit","y"))
    native=Native()
    configure()
    cond=(x-native.mean)/native.std
    shape=torch.zeros_like(cond).requires_grad_()
    tags=[]
    hook=native.net.net.register_forward_pre_hook(lambda _m,a:tags.append(int(a[1][0])))
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.monotonic()
    try:
        zero,j=differentiable_tangent(native,cond,shape)
        assert tags==list(STEPS)
        assert torch.equal(j,torch.zeros_like(j))
        diff=(zero-b).abs().max().item()
        assert diff<2e-6
        loss=(c+center(j)-y).square().mean()
        grad,=torch.autograd.grad(loss,shape)
        torch.cuda.synchronize()
        runtime=(time.monotonic()-start)*1000
        peak=torch.cuda.max_memory_allocated()
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)>0
        # The direction passes through the dual lane, with both native primals unchanged.
        v=generator(cond)
        eps=.008
        signed=[]
        with torch.no_grad():
            for sign in (-1,1):
                tags.clear()
                p,d=differentiable_tangent(native,cond,v*sign*eps)
                assert tags==list(STEPS) and torch.equal(p,zero)
                signed.append((c+center(d)-y).square().mean())
            numeric=(signed[1]-signed[0])/(2*eps)
            analytic=(grad*v).sum()
    finally:
        hook.remove()
    delta=float((numeric-analytic).abs()/analytic.abs().clamp_min(1e-6))
    assert delta<.12,(delta,float(analytic),float(numeric))
    proof=dict(code=digest(Path(__file__)),activity_cache=identity,windows=len(ii),files=table.iloc[ii].file.to_list(),
               primal_error=diff,zero_increment=True,gradient_rms=float(grad.square().mean().sqrt()),
               reverse_grad_ms_for_batch=runtime,peak_gpu_bytes=peak,derivative=numeric.item(),
               analytic=analytic.item(),relative_error=delta,native_evaluations_per_variant=4,
               diagnostic_comparison_denoises=len(ii)*8,confirmation_opened=0)
    (HERE/"perturbation_smoke.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(proof,flush=True)


if __name__=="__main__":
    main()
