"""Issue an observed-error residual head with one frozen 20-frame DiPred forecast."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from clean_direct import load
from coverage_data import Banks
from episode_data import Support
from fit_coverage import PURE,STEPS
from fit_observed_transition import OUT as FIT,ROOT,model
from issue_strong import Context,Issue,UNIT,acquire,device,unpack
from ridge_data import features
from run_innovations import read_json
from train_prefix import configure
from transition_model import ARMS,encode_history


class ObservedIssue:
    def __init__(self,scope,arms):
        self.native=Issue("strong")
        self.point=Context()
        self.proxy=load(PURE)
        self.helper=Support()
        self.steps=[]
        self.hook=self.native.native.net.net.register_forward_pre_hook(lambda _,a:self.steps.append(int(a[1][0])))
        self.models={}
        r=read_json(FIT/"receipt.json")
        for arm in arms:
            path=FIT/scope/arm
            assert r["fits"][f"{scope}/{arm}"]==sha_file(path/"receipt.json")
            self.models[arm]=model(path,STEPS[-1])

    @torch.inference_mode()
    def correct(self,x,b,base,rate):
        proxy=self.proxy(x,x[:,:,-1:].expand_as(x),rate)
        q=F.avg_pool3d(features(x,base,proxy,b,rate),(1,2,2)).asinh()
        h,u=encode_history(x,rate,self.helper)
        outputs={}
        for name,m in self.models.items():
            d,_=m(q,h,u["signed" if name=="parallel" else name],rate,name=="parallel")
            outputs[name]=base+d
        return outputs,u

    @torch.inference_mode()
    def __call__(self,x,rate):
        assert x.shape==(1,2,20,32,64) and x.isfinite().all() and rate in (1,2)
        x=x.contiguous()
        clock=torch.tensor([rate],device="cuda")
        self.steps.clear()
        torch.cuda.synchronize()
        t=perf_counter()
        b,f,_,calls=acquire(self.native.native,x)
        assert calls==4 and self.steps==[99,66,33,0]
        v=b+UNIT*unpack(self.native.direct((f-self.native.norm["mean"])/self.native.norm["scale"])[0])
        _,guess=self.point(x,b,v,benchmarks=False)
        base=guess["prior_final"]
        p,support=self.correct(x,b,base,clock)
        torch.cuda.synchronize()
        self.elapsed=(perf_counter()-t)*1000
        return p,b,base,support


def audit():
    info,raw,refs=Banks().panels["held"]
    m=ObservedIssue("cold",("signed","parallel"))
    test=[info[info.domain.eq("source")].index[0]]
    numeric=info[info.domain.eq("numerical_cylinder")]
    f,boundary=numeric.iloc[0][["file","boundary"]]
    members=numeric[numeric.file.eq(f)&numeric.boundary.eq(boundary)].sort_values("rate")
    assert members.rate.tolist()==[1,2]
    test+=members.index.to_list()
    score=[]
    support_pair=[]
    with torch.inference_mode():
        for j in test:
            row=info.loc[j]
            clock=torch.tensor([int(row.rate)],device="cuda")
            x=raw["x"][j:j+1].cuda()
            b0=refs["native"][j:j+1].cuda()
            a0=refs["prior_final"][j:j+1].cuda()
            p,b,a,belief=m(x,int(row.rate))
            same,tags=m.correct(x,b0,a0,clock)
            torch.testing.assert_close(belief["signed"],tags["signed"],atol=0.,rtol=0.)
            pieces=lambda x:x.reshape(1,14,2,3,8,16)
            reference=pieces(belief["signed"])
            wrong=pieces(belief["shuffled"])
            assert torch.equal(reference[:,:10],wrong[:,:10])
            assert torch.equal(reference[:,10:12].roll(1,3),wrong[:,10:12])
            support_pair.append(belief["signed"])
            for arm,out in p.items():
                score.append(dict(domain=row.domain,file=row.file,rate=int(row.rate),arm=arm,denoises=len(m.steps),
                                  elapsed_two_heads_ms=m.elapsed,point_rms_m_s=(a-a0).square().mean().sqrt().item(),
                                  prediction_rms_m_s=(out-same[arm]).square().mean().sqrt().item(),
                                  native_rms_m_s=(b-b0).square().mean().sqrt().item()))
    torch.testing.assert_close(support_pair[1],support_pair[2],atol=7e-6,rtol=2e-5)
    q=pd.DataFrame(score)
    assert q.denoises.eq(4).all() and q.prediction_rms_m_s.lt(2e-4).all()
    p=ROOT/"online.csv"
    q.to_csv(p,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),fit=sha_file(FIT/"receipt.json"),table=sha_file(p),
                                actual_native_denoises=4*len(test),truth_reads_at_issue=0,faster_slower_backcast_match=True))
    print(q.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--scope",choices=("cold","wide"),default="cold")
    p.add_argument("--arm",choices=ARMS,default="signed")
    p.add_argument("--rate",choices=(1,2),type=int,default=1)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    device()
    if a.audit:
        audit()
    else:
        if a.observed is None or a.forecast is None:
            p.error("observed and forecast NumPy paths are required")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
        guess,*_=ObservedIssue(a.scope,(a.arm,))(x[None],a.rate)
        np.save(a.forecast,guess[a.arm][0].cpu().numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
