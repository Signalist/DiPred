"""Issue the corrected measured head bound to its outer-fold reference weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_outer import OUT,ROOT
from fit_rotating import ARMS,STEPS,model
from issue_centres import load_centres,observed
from issue_rotating import Issue
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from train_prefix import configure


def build(fold,arm):
    # Reuse the audited observation-only reference paths, with the correctly fitted decoder.
    issue=Issue(fold,"measured",arm)
    f=OUT/f"measured_{fold}_42_{arm}"
    proof=read_json(OUT/"receipt.json")
    assert proof["fits"][f.name]==sha_file(f/"receipt.json")
    issue.model=model(f,STEPS[-1])
    return issue


@torch.no_grad()
def audit():
    pack,_=observed("measured")
    base=load_centres("measured")
    _,ids=fold_arrays(pack["rows"],FOLDS[0])
    data=[]
    for arm in ("k4","history"):
        runner=build(0,arm)
        for r in (1,2):
            i=next(k for k in ids if pack["rows"][k]["rate"]==r)
            j=slice(i,i+1)
            x=pack["x"][j].cuda().contiguous()
            p=torch.stack([model["strict_full"][j] for model in pack["pred"].values()]).mean(0).cuda()
            pure=arm=="history"
            b=p if pure else pack["shared"]["native"][j].cuda()
            v=(base["anchor"][j]+base["mean_history" if pure else "mean_native"][j]).cuda()
            fresh=runner(x,r)
            saved=runner.read(x,v,p,b,r)
            delta=(fresh-saved).abs()
            data.append(dict(rate=r,arm=arm,file=pack["rows"][i]["file"],native_denoises=len(runner.steps),
                             rms_m_s=delta.square().mean().sqrt().item(),peak_m_s=delta.max().item(),millis=runner.millis))
    t=pd.DataFrame(data)
    assert t.rms_m_s.lt(1e-4).all() and sorted(t.native_denoises.tolist())==[0,0,4,4]
    path=ROOT/"outer_online.csv"
    t.to_csv(path,index=False)
    write(ROOT/"outer_online.json",dict(code=sha_file(__file__),fits=sha_file(OUT/"receipt.json"),
          table=sha_file(path),new_denoises=int(t.native_denoises.sum()),target_reads=0))
    print(t.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--arm",choices=ARMS,default="k4")
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.forecast is None:
        p.error("both physical NumPy paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    m=build(a.fold,a.arm)
    np.save(a.forecast,m(x[None].contiguous(),a.rate)[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
