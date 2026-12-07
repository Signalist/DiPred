"""Issue one chosen corrector from a single native trajectory and a physical observation window."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_larger_sources import OUT as LARGER
from fit_native_order import ROOT
from fit_operator import restore as direct_reader
from fit_support_routing import OUT as ROUTING,reader as routing_reader,support_views
from fit_transition_correction import OUT as TRANSITION,restore as transition_reader
from issue_observed_coordinates import base
from issue_prospective_band import Forecaster
from issue_training_windows import previous
from local_context_operator import observed_features,pool,query_features
from native_components_history import SEEDS
from physical_delay_correction import OUT as DELAY,prepare as delay_features,restore as delay_reader
from ridge_data import FOLDS
from run_innovations import read_json
from support_coordinate_operator import observed
from train_prefix import configure


MODELS={
    "transition":(TRANSITION,"ordered_signed",transition_reader),
    "physical_delay":(DELAY,"physical_signed",delay_reader),
    "support_routing":(ROUTING,"adaptive_signed",routing_reader),
    "expanded_support":(LARGER,"expanded_signed",direct_reader),
}


class Corrector:
    def __init__(self,name,seed,fold):
        self.name=name
        self.helper=Support()
        root,arm,reader=MODELS[name]
        parent=root/str(seed)
        loc=f"{fold}/{arm}"
        note=parent/"receipt.json"
        assert sha_file(parent/loc/"receipt.json")==read_json(note)["fits"][loc]
        self.model=reader(parent/loc,480)
        self.arm=arm
        self.weight=sha_file(note)

    @torch.inference_mode()
    def __call__(self,x,c,h,b,rate):
        if x.shape!=(1,2,20,32,64) or rate not in (1,2) or not x.isfinite().all():
            raise ValueError("expected one finite [1,2,20,32,64] observation and a registered cadence")
        r=x.new_full((1,),rate,dtype=torch.long)
        query,direct=query_features(x,c,h,b,r)
        panel=dict(x=x,c=c,h=h,b=b,rows=pd.DataFrame({"rate":[rate]}))
        if self.name=="physical_delay":
            q=delay_features(panel,{"features":(direct,)},self.helper)
            d,_=self.model(*q,self.arm)
        elif self.name=="transition":
            history,error=observed(panel,self.helper)
            d,_=self.model(direct,pool(b-h),history,error,self.arm)
        elif self.name=="support_routing":
            short,error=support_views(x,r,self.helper)
            d,_,_=self.model(direct,short,error,self.arm)
        else:
            a,e=observed_features(x,self.helper)
            d,_=self.model(a,e,query,direct,"solve_aligned")
        return (c+d).cpu()


def audit(names):
    raw,proof=previous()
    assert proof["target"] is None and "y" not in raw
    engine=Forecaster()
    model={k:Corrector(k,42,0) for k in names}
    count=0
    rows=[]
    for rate in (1,2):
        i=next(i for i,r in enumerate(raw["rows"]) if r["rate"]==rate and r["group"] in FOLDS[0])
        k=slice(i,i+1)
        x=raw["x"][k].cuda().contiguous()
        v,h=(torch.stack([raw["predictions"][str(s)][f][k] for s in SEEDS]).mean(0).cuda() for f in ("full","strict_full"))
        b=raw["shared"]["native"][k].cuda()
        torch.cuda.synchronize()
        start=perf_counter()
        fields,steps=base(engine,x,rate)
        torch.cuda.synchronize()
        base_ms=(perf_counter()-start)*1000
        count+=steps
        for name,reader in model.items():
            known=reader(x,v,h,b,rate)
            torch.cuda.synchronize()
            start=perf_counter()
            forecast=reader(x,*fields,rate)
            torch.cuda.synchronize()
            rms=(known-forecast).square().mean().sqrt().item()
            assert rms<1e-4
            rows.append(dict(arm=name,rate=rate,file=raw["rows"][i]["file"],base_ms=base_ms,
                             head_ms=(perf_counter()-start)*1000,physical_rms_m_s=rms,native_denoises_per_window=steps))
    p=pd.DataFrame(rows)
    out=ROOT/"online.csv"
    p.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),past_only=proof,target_values_read=0,new_confirmation_opened=0,
                                  new_native_denoises=count,shared_trajectory=True,
                                  models={k:v.weight for k,v in model.items()},products={out.name:sha_file(out)}))
    print(p.to_string(index=False),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed",type=Path,nargs="?")
    cli.add_argument("forecast",type=Path,nargs="?")
    cli.add_argument("--mode",choices=MODELS,default="physical_delay")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--fold",type=int,choices=range(3),default=0)
    cli.add_argument("--rate",type=int,choices=(1,2),default=2)
    cli.add_argument("--audit",nargs="+",choices=MODELS)
    args=cli.parse_args()
    configure()
    if args.audit:
        audit(args.audit)
        return
    if args.observed is None or args.forecast is None:
        cli.error("provide observed and forecast NumPy files")
    p=np.load(args.observed,allow_pickle=False)
    if p.shape!=(2,20,32,64) or not np.isfinite(p).all():
        cli.error("expected finite physical velocities [2,20,32,64]")
    x=torch.as_tensor(p[None],device="cuda",dtype=torch.float32)
    model=Corrector(args.mode,args.seed,args.fold)
    fields,_=base(Forecaster(),x,args.rate)
    y=model(x,*fields,args.rate)
    with args.forecast.open("xb") as handle:
        np.save(handle,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
