"""Isolated per-window timings, floating-point convolution work and live state size."""
import time
import pandas as pd
import numpy as np
import torch
from torch import nn
from .data import OUT,DEVICE,CFG,setup,sync,rows,load,read_json
from .stream import Stream
from .predict import OnlinePredictor
from research.structured_residual.core import Native


def size(values):
    objects={}
    def visit(v):
        if torch.is_tensor(v):
            objects[v.storage().data_ptr()]=v.storage().size()*v.element_size()
        if isinstance(v,(tuple,list,dict)):
            for item in (v.values() if isinstance(v,dict) else v):
                visit(item)
    visit(values)
    return sum(objects.values())


def main():
    choice=read_json(OUT/"choice.json")
    x,b=[v.to(DEVICE) for v in load(rows("selection")[0])]
    native=Native(device=DEVICE)
    times=[]
    for i in range(13):
        sync();t=time.perf_counter();native(x[i:i+1]);sync()
        if i>=3:times.append((time.perf_counter()-t)*1000)
    common=np.median(times)
    results=[]
    for arm in ("Simple-M1","SimpleWide-M1","IF-single-M1","DY-M1"):
        for steps in (0,choice["steps"]):
            stream=Stream(arm,42,steps,choice["lr"])
            pt=[];ut=[]
            for i in range(13):
                sync();t=time.perf_counter()
                stream.predict(x[i:i+1],b[i:i+1]);sync()
                if i>=3:pt.append((time.perf_counter()-t)*1000)
                t=time.perf_counter();stream.reveal(x[i+1:i+2]);sync()
                if i>=3:ut.append((time.perf_counter()-t)*1000)
            work=[0,0]
            def count(layer,inp,out):
                # Dense padded-kernel MAC estimate; omit biases and non-linear ops.
                mac=out.numel()*layer.weight[0].numel()
                work[0]+=mac
                work[1]+=mac*(int(layer.weight.requires_grad)+int(inp[0].requires_grad))
            hooks=[l.register_forward_hook(count) for l in stream.net.modules() if isinstance(l,(nn.Linear,nn.Conv2d,nn.Conv3d))]
            sample=stream.replay[0]
            result=stream.net(*sample)
            for h in hooks:h.remove()
            pars=sum(p.numel() for p in stream.net.parameters())
            results.append(dict(arm=arm,steps=steps,parameters=pars,backbone_ms=common,issue_ms=np.median(pt),
                update_ms=np.median(ut),cycle_ms=common+np.median(pt)+np.median(ut),forward_mac=work[0],
                online_gradient_mac=steps*work[1],online_forward_mac=steps*work[0],memory_replay_bytes=size([stream.mem,stream.replay]),
                weight_backup_bytes=size(stream.initial),optimizer_bytes=size(stream.opt.state) if steps else 0))
    pd.DataFrame(results).to_csv(OUT/"cost.csv",index=False)
    predictor=OnlinePredictor()
    predictor.reset(x[:1]);first=predictor.predict()
    predictor.reveal(x[1:2]);second=predictor.predict()
    predictor.reset(x[:1]);again=predictor.predict()
    assert all(torch.equal(a,b) for a,b in zip(first,again))
    assert torch.equal(second[0],predictor.backbone(x[1:2]))
    print("Public reset/predict/reveal smoke check passed. Timings include a fresh backbone call.",flush=True)


if __name__=="__main__":
    setup();main()
