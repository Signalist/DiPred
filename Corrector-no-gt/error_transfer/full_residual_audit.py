"""Verify gradients, future-frame intervention, feedback and offline target identity."""
import json

import torch

from flow import Native,fields,records,sha,CHECKPOINT
from .data import ROOT
from .full_residual import FullResidual,draw
from wake_audit.evaluate import configure


def input_controls(native,x):
    results={}
    x=x.detach().requires_grad_()
    for arch in ("issued","decoder"):
        torch.manual_seed(81)
        m=FullResidual(32,"temporal",architecture=arch).cuda()
        ctx=m.prepare(x)
        calls=[]
        hook=native.net.net.register_forward_hook(lambda net,args,out:calls.append(int(args[1][0])))
        try:
            b,a,c=m.issue(native,ctx,x,20)
        finally:
            hook.remove()
        assert calls==[99,66,33,0] and torch.equal(b.detach(),native(x.detach()))
        gx,gw=torch.autograd.grad((a+c+b).square().mean(),(x,m.decoder_adapter.weight))
        assert gx.isfinite().all() and gw.isfinite().all() and gw.norm()>0
        results[arch]=dict(parameters=sum(p.numel() for p in m.parameters()),labels=calls,
                           adapter_weight_gradient_norm=float(gw.norm()))
    assert results["issued"]["parameters"]==results["decoder"]["parameters"]
    with torch.no_grad():
        other=x+torch.randn_like(x)*.02
        for target in ("future","blindfuture"):
            torch.manual_seed(42)
            m=FullResidual(64,"independent",target=target).cuda()
            ctx=m.prepare(x)
            a,c=m(ctx,x,x,20)
            u,v=m(ctx,x,other,20)
            gap=float(((x+a+c)-(other+u+v)).abs().max())
            if target=="blindfuture":assert gap<4e-7
            else:assert gap>1e-6
            results[target]=dict(max_change_when_replacing_issued_field=gap)
    return results


def audit():
    configure("cuda")
    torch.manual_seed(428)
    r=dict(records("train")[0],start=0)
    seq=fields([r],0,60)
    x=seq[:,:,:20].contiguous()
    native=Native()
    out={"backbone_sha256":sha(CHECKPOINT),"parameter_gradients_disabled":all(not p.requires_grad for p in native.net.parameters())}
    assert out["parameter_gradients_disabled"]
    for mode in ("independent","temporal"):
        torch.manual_seed(428)
        m=FullResidual(32,mode).cuda()
        ctx=m.prepare(x)
        calls=[]
        def trace(net,args,result):
            calls.append(int(args[1][0]))
        hook=native.net.net.register_forward_hook(trace)
        try:
            b=draw(native,x)
            a,c=m(ctx,x,b,0)
            first=(b+a+c).contiguous()
            b_next=draw(native,first)
            u,v=m(ctx,first,b_next,20)
            loss=(b_next+u+v-seq[:,:,40:60]).square().mean()
            chain=torch.autograd.grad(loss,first,retain_graph=True)[0]
            through_native=torch.autograd.grad(b_next.square().mean(),first)[0]
        finally:
            hook.remove()
        assert calls==[99,66,33,0]*2
        assert torch.isfinite(chain).all() and chain.norm()>0 and through_native.norm()>0
        assert not any(p.grad is not None for p in native.net.parameters())
        with torch.no_grad():
            check=native(first)
            assert torch.equal(b_next,check)
            b2=b.clone()
            b2[:,:,7]+=0.02*torch.randn_like(b2[:,:,7])
            a2,c2=m(ctx,x,b2,0)
            # Subtract the summed heads as a unit to avoid reassociation.
            cross=(a+c)-(a2+c2)
            at_other=cross[:,:,torch.arange(20,device=x.device)!=7].abs().max()
            assert (at_other==0) if mode=="independent" else (at_other>0)
            clean=native(seq[:,:,20:40].contiguous())
            ym=seq[:,:,40:60]-clean
            yh=clean-check
            identity=(seq[:,:,40:60]-check-ym-yh).abs().max()
            assert identity<1e-7
            out[mode]=dict(parameters=sum(p.numel() for p in m.parameters()),calls=calls,draws_per_window=1,
                           next_loss_gradient_to_first_field=float(chain.norm()),
                           next_native_output_gradient_to_first_field=float(through_native.norm()),
                           max_grad_enabled_vs_native_difference=float((check-b_next).abs().max()),
                           max_response_other_leads=float(at_other),split_identity_max_abs=float(identity))
    assert out["independent"]["parameters"]==out["temporal"]["parameters"]
    out["input_controls"]=input_controls(native,x)
    (ROOT/"results/full_residual_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__=="__main__":
    audit()
