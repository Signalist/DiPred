"""Verify a later signed-velocity error acts on preceding corrections and latent memory."""
import json
import torch

from flow import fields, records
from .data import ROOT
from .neural_transport import NeuralPath, ResidualTransport


def run():
    torch.manual_seed(27)
    row=dict(records("train")[0],start=12)
    x=fields([row],0,20)
    y=fields([row],60,20)
    net=ResidualTransport().cuda()
    model=NeuralPath(net,"ordered")
    native=model.base.native.native
    calls=[]
    def count(module,args):
        calls.extend(args[1].detach().tolist())
    handle=native.net.net.register_forward_pre_hook(count)
    try:
        model.begin(x,60,[row['group']])
        first,old,_,_=model.step(0)
        assert torch.equal(first,old)
        current,old,_,delta=model.step(20)
        memory=model.state
        future,_,b,_=model.step(40)
        target=(future-y).square().mean()
        g_v,g_m=torch.autograd.grad(target,(current,memory),retain_graph=True)
        gb=torch.autograd.grad((b*torch.randn_like(b)).mean(),current,retain_graph=True)[0]
        target.backward()
        assert all(p.grad is None and not p.requires_grad for p in native.net.parameters())
        assert calls==[99,66,33,0]*3
        info=dict(train_file=row["file"],source_origin=12,network_calls=calls,first_release_exact=True,
                  max_abs_added_block_mean=float((current-old).mean(2).abs().max()),
                  grad_later_loss_wrt_previous_publication=float(g_v.norm()),
                  grad_later_loss_wrt_previous_latent=float(g_m.norm()),grad_actual_backbone_wrt_previous_field=float(gb.norm()),
                  grad_later_loss_wrt_prefix_encoder=float(net.initial[0].weight.grad.norm()),
                  frozen_backbone_parameters_with_grad=sum(p.grad is not None for p in native.net.parameters()),
                  parameters=sum(p.numel() for p in net.parameters()))
        for k in [k for k in info if k.startswith('grad_')]:assert info[k]>0
        assert info["max_abs_added_block_mean"]<1e-6
    finally:
        handle.remove()
    path=ROOT/"results/neural_transport_gradient.json"
    path.write_text(json.dumps(info,indent=2)+"\n")
    print(path.read_text(),flush=True)


if __name__=="__main__":
    run()
