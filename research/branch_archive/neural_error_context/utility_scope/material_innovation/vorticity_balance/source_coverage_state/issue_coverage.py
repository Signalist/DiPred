"""Issue a learnt direct reference and residual state on one 20-frame history."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from clean_direct import load
from condition_issue import Native,STEPS as NATIVE_STEPS,native_defaults,native_map
from coverage_data import Banks
from episode_data import Support
from fit_coverage import ARMS,BASE,PURE,ROOT,SCOPES,STEPS,OUT,model,model_input
from run_innovations import read_json
from train_prefix import configure


class Issue:
    def __init__(self,scope,arm):
        self.arm=arm
        self.native=None if arm=="history" else Native()
        self.history=load(PURE)
        self.direct=None if self.native is None else load(BASE)
        self.helper=Support()
        self.steps=[]
        folder=OUT/scope/arm
        assert read_json(OUT/"receipt.json")["fits"][f"{scope}/{arm}"]==sha_file(folder/"receipt.json")
        self.state=model(folder,STEPS[-1])
        if self.native is not None:
            self.hook=self.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))

    @torch.no_grad()
    def read(self,x,b,rate):
        clock=torch.full((len(x),),rate,device=x.device)
        past=x[:,:,-1:].expand_as(x)
        proxy=self.history(x,past,clock)
        base=proxy if self.direct is None else self.direct(x,b,clock)
        features=model_input(x,base,proxy,proxy if self.direct is None else b,clock,self.helper)
        update=self.state(*features,self.arm)[0]
        return (base+update).cpu()

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        self.steps.clear()
        torch.cuda.synchronize()
        begin=perf_counter()
        if self.native is None:
            b=None
        else:
            p=(x-self.native.mean)/self.native.std
            b=native_map(self.native,p,torch.zeros_like(p))
        assert tuple(self.steps)==(() if self.native is None else tuple(NATIVE_STEPS))
        issued=self.read(x,b,rate)
        torch.cuda.synchronize()
        self.elapsed=(perf_counter()-begin)*1000
        return issued,b


@torch.no_grad()
def audit():
    pack=Banks().panels["held"]
    meta,raw,refs=pack
    examples=[meta[meta.domain.eq("source")].index[0]]
    numeric=meta.index[meta.domain.eq("numerical_controlled_cylinder")]
    examples.extend(next(j for j in numeric if meta.loc[j,"rate"]==rate) for rate in (1,2))
    z=[]
    for arm in ("k4","history"):
        engine=Issue("broad",arm)
        for j in examples:
            a=meta.iloc[j]
            x=raw["x"][j:j+1].cuda().contiguous()
            b=refs["native"][j:j+1].cuda()
            actual,current=engine(x,int(a.rate))
            expected=engine.read(x,b,int(a.rate))
            e=(actual-expected).abs()
            if arm=="history":
                assert torch.equal(expected,engine.read(x,b.neg(),int(a.rate)))
            else:
                assert (b-current).square().mean().sqrt()<8e-5
            z.append(dict(domain=a.domain,file=a.file,rate=int(a.rate),arm=arm,
                          denoises=len(engine.steps),elapsed_ms=engine.elapsed,rms_m_s=e.square().mean().sqrt().item(),
                          peak_m_s=e.max().item()))
    q=pd.DataFrame(z)
    assert sorted(q.denoises.tolist())==[0,0,0,4,4,4] and q.rms_m_s.lt(1e-4).all(),q
    f=ROOT/"online.csv"
    q.to_csv(f,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),weights=sha_file(OUT/"receipt.json"),table=sha_file(f),
                                 new_native_denoises=int(q.denoises.sum()),target_reads_in_issuer=0))
    print(q.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--rate",type=int,choices=(1,2),default=1)
    p.add_argument("--arm",choices=ARMS,default="k4")
    p.add_argument("--scope",choices=SCOPES,default="broad")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.forecast is None:
        p.error("physical observation and output NumPy paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    out,_=Issue(a.scope,a.arm)(x[None].contiguous(),a.rate)
    np.save(a.forecast,out[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
