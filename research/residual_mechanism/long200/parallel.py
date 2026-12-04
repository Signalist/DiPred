"""One frozen native call, ten independent age-conditioned readouts of its first forecast."""
import pandas as pd
import torch
from .data import C,LONG,get
from .model import LongHead
from .train import optim_stage,feed
from ..common import base_model,forecast,configure,write_json
from research.residual_20to20.data import digest


def arrays(raw,spec):
    h=raw[0].cuda()
    b=raw[1][:,0].cuda()
    f=forecast(spec,h,b)
    return h,*[v.repeat_interleave(10,0) for v in (h,b,f)],raw[2].flatten(0,1).cuda()


@torch.no_grad()
def load_parallel(seed):
    m=LongHead("direct").cuda().eval()
    path=LONG/f"parallel-{seed}.pt"
    import json
    assert digest(path)==json.loads((LONG/"parallel-lock.json").read_text())[str(seed)]
    m.load_state_dict(torch.load(path,map_location="cuda")["model"])
    return m


@torch.no_grad()
def parallel_forecast(m,h,b,spec):
    f=forecast(spec,h,b)
    return torch.stack([f+m(h,h,b,f,b.new_full((len(h),),j/9),*spec[2:])[0] for j in range(10)],1)


@torch.no_grad()
def issue(h,b,spec,seed):
    return parallel_forecast(load_parallel(seed),h,b,spec)


def main():
    configure()
    raw,val=get("fit"),get("selection")
    import json
    budget=json.loads((LONG/"pilot.json").read_text())["budget"]
    history=[]
    for seed in C["seeds"]:
        spec=base_model(seed)
        train,valid=arrays(raw,spec),arrays(val,spec)
        torch.manual_seed(seed)
        m=LongHead("direct").cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.0009,weight_decay=.0001)
        best=float("inf")
        start=0
        for step in sorted(set([0,450,900,budget])):
            optim_stage(m,opt,train,seed,start,step,*spec[2:])
            start=step
            with torch.no_grad():
                mse=torch.cat([feed(m,valid,ix,*spec[2:]) for ix in torch.arange(len(valid[1]),device="cuda").split(20)]).square().mean().item()
            if mse<best:
                best=mse
                torch.save(dict(model=m.state_dict(),step=step),LONG/f"parallel-{seed}.pt")
            history.append(dict(seed=seed,step=step,validation=mse))
        del train,valid
    pd.DataFrame(history).to_csv(LONG/"parallel-training.csv",index=False)
    write_json(LONG/"parallel-lock.json",{str(s):digest(LONG/f"parallel-{s}.pt") for s in C["seeds"]})


if __name__=="__main__": main()
