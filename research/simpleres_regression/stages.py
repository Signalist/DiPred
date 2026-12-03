"""Paired decoder-feature intervention, fitted only on the original 123 windows."""
import json
import torch
import pandas as pd
from torch import nn
from torch.nn import functional as F
from research.structured_residual.core import Native
from research.structured_residual.train import batches
from research.diffusion_ts.data import load_simple
from research.residual_20to20.data import digest
from .data import OUT, CFG, base_data, save


@torch.no_grad()
def signals(h, b):
    native = Native()
    outputs = []
    def hook(layer, inputs, full):
        v = inputs[0]
        k = v.shape[1]//2
        left = F.conv2d(v[:,:k],layer.weight[:,:k].contiguous(),padding=layer.padding)
        outputs.append((2*left-full).unflatten(1,(2,20)))
    token = native.predictor.net.out.register_forward_hook(hook)
    fields=[]
    try:
        for x,ref in zip(h.split(12),b.split(12)):
            outputs.clear()
            issued = native(x.contiguous())
            torch.testing.assert_close(issued,ref,rtol=1e-4,atol=3e-6)
            assert len(outputs)==4
            fields.append(outputs[-1].clone())
    finally:
        token.remove()
    return torch.cat(fields)


class StageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv3d(6,8,3,padding=1),nn.SiLU(),
                                  nn.Conv3d(8,8,3,padding=1),nn.SiLU(),nn.Conv3d(8,2,3,padding=1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, h, b, g):
        x=torch.cat((h,b,g),1).contiguous(memory_format=torch.channels_last_3d)
        return self.layers(x)*.02


def inputs(h,b,g,mean,scale,gmean,gs):
    return ((h-mean)/scale,(b-mean)/scale,(g-gmean)/gs)


def run():
    fit,val = (base_data(role) for role in ("fit","selection"))
    _,mean,scale,_=load_simple(42,"cuda")
    gf,gv = [signals(d[0],d[1]) for d in (fit,val)]
    dims=(0,2,3,4)
    gm,gs=gf.mean(dims,keepdim=True),gf.std(dims,keepdim=True)
    hf,bf,xf=inputs(fit[0],fit[1],gf,mean,scale,gm,gs)
    hv,bv,xv=inputs(val[0],val[1],gv,mean,scale,gm,gs)
    r=fit[2]-fit[1]
    factor=(r/scale).square().mean()/r.square().mean()
    log=[]
    for seed in CFG["seeds"]:
        for feature in ("copy","stage"):
            torch.manual_seed(seed)
            model=StageCNN().cuda().to(memory_format=torch.channels_last_3d)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.0001)
            f,v=(bf,bv) if feature=="copy" else (xf,xv)
            best=float("inf")
            for step,ids in enumerate(batches(seed,len(r),300)+batches(seed+1103,len(r),600),1):
                pred=model(hf[ids],bf[ids],f[ids])
                loss=(pred-r[ids]).square().mean()*factor
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                if step in CFG["checkpoints"]:
                    with torch.no_grad():
                        d=model(hv,bv,v)
                        score=(d-(val[2]-val[1])).square().mean().item()
                    log.append(dict(seed=seed,feature=feature,step=step,selection_mse=score))
                    if score < best:
                        best=score
                        torch.save(dict(model=model.state_dict(),mean=mean.cpu(),scale=scale.cpu(),
                                        gm=gm.cpu(),gs=gs.cpu(),step=step),OUT/f"stage-{feature}-{seed}.pt")
            print(feature,seed,best,flush=True)
    pd.DataFrame(log).to_csv(OUT/"stage-selection.csv",index=False)
    save(OUT/"stage-lock.json",dict(design="Secondary, fixed pair. Only report held results after both locks. No revision to primary.",
                                   weights={p.name:digest(p) for p in sorted(OUT.glob("stage-*.pt"))}))


if __name__=="__main__":
    run()
