"""Issue the fitted point-response window-mean probe on one trajectory."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from issue_history_response import ROOT,load_responses
from issue_two_responses import Issuer
from learn_response import CHECKPOINTS,design
from matched_modality import paths,validate
from point_decompose import OUT,SEEDS,score_at
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


class MeanIssuer(Issuer):
    def __init__(self,fold,seed):
        super().__init__(fold,"point_response")
        self.folder=OUT/f"{fold}_{seed}_point_mean"
        assert read_json(OUT/"receipt.json")["fits"][self.folder.name]==sha_file(self.folder/"receipt.json")

    @torch.no_grad()
    def read(self,x,u,p,b,t,h,rate):
        a=self.history.point(x,u,p,rate)
        data=SimpleNamespace(observed=x,upstream=u,strict=p,native=b,anchor=a,rows=[{"rate":rate} for _ in x])
        fields=dict(upstream_difference=u-a,proxy_difference=p-a,native_point=b-a,native_tangent=t,
                    mistimed_tangent=t.roll(4,dims=2),history_secant=h[0],upstream_secant=h[1])
        z,v=design(data,fields,self.history.path.helper)["point_response"]
        d=score_at(z,v,self.folder,"point_mean",CHECKPOINTS[-1])
        assert torch.equal(d,d[:,:,:1].expand_as(d))
        return (a+d).cpu()


def audit():
    path,_=paths()
    validate(path)
    q=torch.load(path,map_location="cpu",weights_only=False)
    hist=load_responses()
    assert q["rows"]==hist["rows"]
    m=MeanIssuer(0,42)
    _,ids=fold_arrays(q["rows"],FOLDS[0])
    rows=[]
    for rate in (1,2):
        i=next(j for j in ids if q["rows"][j]["rate"]==rate)
        ix=slice(i,i+1)
        x=q["x"][ix].cuda().contiguous()
        h=torch.stack([hist[k][ix].cuda() for k in ("strong_history","upstream_history")])
        b=q["shared"]["native"][ix].cuda()
        u=q["shared"]["strong_state_history"][ix].cuda()
        p=torch.stack([c["strict_full"][ix] for c in q["pred"].values()]).mean(0).cuda()
        actual=m(x,rate)
        error=(actual-m.read(x,u,p,b,h[1],h,rate)).abs()
        rows.append(dict(file=q["rows"][i]["file"],rate=rate,denoises=len(m.steps),history_passes=3,
                         elapsed_ms=m.elapsed,rms=error.square().mean().sqrt().item(),max_abs=error.max().item()))
    result=pd.DataFrame(rows)
    assert result.denoises.eq(4).all() and result.rms.lt(8e-5).all()
    table=ROOT/"mean_online.csv"
    result.to_csv(table,index=False)
    write(ROOT/"mean_online.json",dict(code=sha_file(__file__),core=sha_file(Path(__file__).with_name("issue_two_responses.py")),
          observed=sha_file(path),fits=sha_file(OUT/"receipt.json"),table=sha_file(table),target_reads=0,
          new_native_denoises=int(result.denoises.sum()),history_passes=int(result.history_passes.sum())))
    print(result.to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("predicted",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--fold",type=int,default=0,choices=range(len(FOLDS)))
    p.add_argument("--seed",type=int,default=42,choices=SEEDS)
    p.add_argument("--rate",type=int,default=2,choices=(1,2))
    args=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if args.audit:
        audit()
        return
    if args.observed is None or args.predicted is None:
        p.error("both input observations and output forecast paths are required")
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
    assert x.shape==(2,20,32,64)
    out=MeanIssuer(args.fold,args.seed)(x.unsqueeze(0).contiguous(),args.rate)
    np.save(args.predicted,out[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
