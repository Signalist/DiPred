"""Count actual Conv/Linear MACs and measure synchronized inference from observed H only."""
import json
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from .deploy import Predictor
from .common import OUT,configure,write_json
from .long200.data import LONG,get
from .long200.evaluate import RAW,flat


@torch.no_grad()
def main():
    configure()
    h,_,y,_=get("selection")
    chosen=json.loads((LONG/"deployment.json").read_text())["chosen"]
    checks=[]
    for horizon,stride,name in [(20,20,"simple"),(20,20,"transport"),(200,20,chosen["20"]),(200,1,chosen["1"])]:
        m=Predictor(horizon,stride,42,name)
        histories=[]
        handle=m.native.register_forward_pre_hook(lambda mod,values: histories.append(values[0].clone()))
        pred=m(h)
        handle.remove()
        expected=h.cuda()
        for j,past in enumerate(histories):
            torch.testing.assert_close(past,expected,rtol=0,atol=0)
            next_part=pred[:,:,j*stride:(j+1)*stride]
            expected=torch.cat([expected,next_part],2)[:,:,-20:]
        assert len(histories)==horizon//stride and tuple(pred.shape)==(len(h),2,horizon,32,64)
        actual=(pred-flat(y.cuda())[:,:,:horizon]).square().mean((-1,-2)).cpu().numpy()
        if horizon==200:
            reference=np.load(RAW/f"selection-{stride}-{name}-42.npz")["mse"]
        else:
            bag=np.load(OUT/"lead-selection-42.npz")
            reference=bag[("SimpleRes" if name=="simple" else name)+".mse"]
            # The old short selection list may use different start times or ordering.
            from .common import panel
            hs,_,ys,meta=panel("selection")
            actual=(m(hs)-ys).square().mean((-1,-2)).cpu().numpy()
        np.testing.assert_allclose(actual,reference,atol=1e-8,rtol=.0003)
        checks.append(dict(horizon=horizon,stride=stride,method=name,calls=len(histories),
            max_score_error=float(np.max(abs(actual-reference))),history_verified=True))
    write_json(OUT/"entrypoint-check.json",checks)
    rows=[]
    variants=[(20,20,k) for k in ("native","simple","direct","transport","stationary","old_anchor","transport_only")]
    variants.extend((200,20,k) for k in ("native","simple","direct","anchor","recent","anchor_only","trajectory_direct","trajectory_anchor","trajectory_recent","parallel","pdf","corr"))
    variants.extend((200,1,k) for k in ("native","simple","direct","anchor","single_direct","single_anchor"))
    for horizon,stride,name in variants:
        m=Predictor(horizon,stride,42,name)
        mac=[0]
        def count(mod,input,output):
            mac[0]+=output.numel()*(mod.weight.numel()//mod.weight.shape[0])
        hooks=[layer.register_forward_hook(count) for layer in m.modules() if isinstance(layer,(nn.Conv2d,nn.Conv3d,nn.Linear))]
        one=h[:1].cuda()
        m(one)
        calls=m.native.calls
        for hook in hooks: hook.remove()
        ts=[]
        for _ in range(3):
            torch.cuda.synchronize()
            start=time.perf_counter()
            m(one)
            torch.cuda.synchronize()
            ts.append(1000*(time.perf_counter()-start))
        rows.append(dict(horizon=horizon,stride=stride,method=name,seed=42,
            parameters=sum(p.numel() for p in m.parameters()),head_parameters=sum(p.numel() for p in m.head.parameters()) if m.head else 0,
            conv_linear_macs=mac[0],native_calls=calls,denoiser_calls=4*calls,
            milliseconds=np.median(ts),min_ms=min(ts),max_ms=max(ts),device=torch.cuda.get_device_name()))
        print(rows[-1],flush=True)
    pd.DataFrame(rows).to_csv(OUT/"costs.csv",index=False)


if __name__=="__main__": main()
