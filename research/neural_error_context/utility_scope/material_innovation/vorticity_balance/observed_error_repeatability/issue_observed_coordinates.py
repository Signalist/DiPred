"""Issue a velocity forecast from one untouched DiPred trajectory and 20 observed frames."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from conditional_exposure import OUT as EXPOSURE, observation as exposure_observation, reader as exposure_reader, tensors
from coverage_directions import REPLACEMENTS,checked_model
from episode_data import Support
from fit_excitation_coverage import STEPS
from fit_operator import predict
from issue_prospective_band import Forecaster,TIMES
from issue_training_windows import previous
from local_context_operator import observed_features,query_features
from native_components_history import SEEDS
from probe_repeatability import ROOT
from ridge_data import FOLDS
from run_innovations import read_json
from support_coordinate_operator import OUT as OPERATOR, build, observed, restore
from train_prefix import configure


CANDIDATES=("operator","exposure")


class Corrector:
    def __init__(self,name,seed,fold):
        self.kind=name
        self.helper=Support()
        self.a=checked_model(seed,fold,"broad")
        if name=="exposure":
            self.n=checked_model(seed,fold,"narrow")
            self.r=checked_model(REPLACEMENTS[seed],fold,"broad")
            self.weight_dir=EXPOSURE/str(seed)
            self.arm="exposure_signed"
        else:
            self.weight_dir=OPERATOR/str(seed)
            self.arm="signed"
        self.location=self.weight_dir/str(fold)/self.arm
        note=self.weight_dir/"receipt.json"
        assert sha_file(self.location/"receipt.json")==read_json(note)["fits"][f"{fold}/{self.arm}"]
        self.weight_hash=sha_file(note)
        self.net=None

    @torch.inference_mode()
    def forecast(self,x,v,h,b,rate):
        z=(x,v,h,b)
        if any(t.shape!=(1,2,20,32,64) or not t.isfinite().all() for t in z):
            raise ValueError("expected one finite physical velocity sequence with 2×20×32×64 values")
        rate_input=x.new_full((1,),rate,dtype=torch.long)
        old=observed_features(x,self.helper)
        fields=query_features(x,v,h,b,rate_input)
        data={"c":v,"features":(*old,*fields)}
        a=predict(self.a,data,[0],"solve_blank").cuda()
        panel=dict(x=x,c=v,h=h,b=b,rows=pd.DataFrame({"rate":[rate]}))
        if self.kind=="operator":
            query=build(panel,a,observed(panel,self.helper))
            if self.net is None:
                self.net=restore(self.location,STEPS[-1])
            delta,_=self.net(*query,self.arm)
        else:
            n,r=(predict(q,data,[0],"solve_blank").cuda() for q in (self.n,self.r))
            query=tensors(panel,a,n,r,exposure_observation(x),self.arm)
            if self.net is None:
                self.net=exposure_reader(self.location,query[0].shape[1],STEPS[-1])
            delta,_=self.net(*query)
        return (v+delta).cpu()


def base(forecaster,x,rate):
    shared,refs=forecaster(x,rate)
    engine=forecaster.spatial.engine
    assert engine.steps==TIMES and engine.reference.denoises==4
    assert all(q.pure_history.spatial.engine.steps==[] for q in forecaster.seed.values())
    v,h=(torch.stack([refs[str(s)][k] for s in SEEDS]).mean(0).cuda() for k in ("full","strict_full"))
    return (v,h,shared["native"].cuda()),engine.reference.denoises


def audit():
    raw,evidence=previous()
    assert "y" not in raw and evidence["target"] is None
    engine=Forecaster()
    correctors={mode:Corrector(mode,42,0) for mode in CANDIDATES}
    rows=[]
    count=0
    for rate in (1,2):
        idx=next(i for i,row in enumerate(raw["rows"]) if row["rate"]==rate and row["group"] in FOLDS[0])
        use=slice(idx,idx+1)
        x=raw["x"][use].cuda().contiguous()
        archived=[torch.stack([raw["predictions"][str(s)][k][use] for s in SEEDS]).mean(0).cuda()
                  for k in ("full","strict_full")]
        archived.append(raw["shared"]["native"][use].cuda())
        torch.cuda.synchronize()
        begin=perf_counter()
        release,steps=base(engine,x,rate)
        torch.cuda.synchronize()
        backbone_ms=(perf_counter()-begin)*1000
        count+=steps
        for name,reader in correctors.items():
            guess=reader.forecast(x,*archived,rate)
            torch.cuda.synchronize()
            begin=perf_counter()
            live=reader.forecast(x,*release,rate)
            torch.cuda.synchronize()
            readout_ms=(perf_counter()-begin)*1000
            drift=(guess-live).square().mean().sqrt().item()
            assert drift<1e-4
            rows.append(dict(name=name,file=raw["rows"][idx]["file"],rate=rate,rms_m_s=drift,
                             shared_base_ms=backbone_ms,additional_readout_ms=readout_ms,native_denoises=steps))
    out=ROOT/"online.csv"
    table=pd.DataFrame(rows)
    table.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),source=evidence,target_values_read=0,new_confirmation_opened=0,
                                  new_native_denoises=count,shared_native_across_heads=True,
                                  weights={mode:x.weight_hash for mode,x in correctors.items()},
                                  products={out.name:sha_file(out)}))
    print(table.to_string(index=False),flush=True)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed",type=Path,nargs="?")
    cli.add_argument("forecast",type=Path,nargs="?")
    cli.add_argument("--model",choices=CANDIDATES,default="operator")
    cli.add_argument("--rate",type=int,choices=(1,2),default=2)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--fold",type=int,choices=range(3),default=0)
    cli.add_argument("--audit",action="store_true")
    arg=cli.parse_args()
    configure()
    if arg.audit:
        audit()
        return
    if arg.observed is None or arg.forecast is None:
        cli.error("provide observation and forecast NumPy paths")
    value=np.load(arg.observed,allow_pickle=False)
    if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
        cli.error("expected finite physical velocity [2,20,32,64]")
    x=torch.as_tensor(value[None],device="cuda",dtype=torch.float32)
    reader=Corrector(arg.model,arg.seed,arg.fold)
    fields,_=base(Forecaster(),x,arg.rate)
    result=reader.forecast(x,*fields,arg.rate)
    with arg.forecast.open("xb") as f:
        np.save(f,result[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
