"""Issue one fixed DiPred trajectory through the matched excitation corrections."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from excitation_data import ROOT
from fit_excitation_coverage import OUT as COVERAGE,STEPS
from fit_excitation_time_factor import OUT as TIMED
from fit_fixed_coverage_state import CONTROLS,OUT as STATE,apply,error_cues,feats,restore as state_restore
from fit_operator import predict as field_predict,restore as field_restore
from fit_orthogonal_confidence import ARMS as ORTH,OUT as CONFIDENCE,build_inputs,restore as confidence_restore
from issue_prospective_band import Forecaster,TIMES
from issue_training_windows import previous
from local_context_operator import observed_features,query_features
from native_components_history import SEEDS
from regime_data import prepare_fields
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ARMS=("broad_direct","mixed_broad_direct",*CONTROLS,*ORTH)


def pinned(base,key):
    folder=base/key
    assert sha_file(folder/"receipt.json")==read_json(base/"receipt.json")["fits"][key]
    return folder


class ExcitationIssue:
    def __init__(self,arm,seed,fold):
        self.arm=arm
        self.helper=Support()
        self.forecaster=Forecaster()
        repository=TIMED if arm=="mixed_broad_direct" else COVERAGE
        self.field_path=repository/str(seed)/"receipt.json"
        self.direct=field_restore(pinned(repository/str(seed),f"{fold}/broad_field_blank"),STEPS[-1],False)
        self.additional=None
        if arm in CONTROLS:
            self.additional=STATE/str(seed)/"receipt.json"
            self.next=state_restore(pinned(STATE/str(seed),f"{fold}/{arm}"),STEPS[-1])
        elif arm in ORTH:
            self.additional=CONFIDENCE/str(seed)/"receipt.json"
            self.next=confidence_restore(pinned(CONFIDENCE/str(seed),f"{fold}/{arm}"),43,STEPS[-1])

    @torch.inference_mode()
    def read(self,x,c,h,b,rate):
        rates=x.new_full((len(x),),rate,dtype=torch.long)
        past=observed_features(x,self.helper)
        q=query_features(x,c,h,b,rates)
        tab=pd.DataFrame({"rate":[rate]*len(x)})
        field=dict(c=c,features=(*past,*q))
        available=list(range(len(x)))
        a=field_predict(self.direct,field,available,"solve_blank").cuda()
        if self.arm in CONTROLS:
            p=dict(x=x,h=h,b=b,rows=tab)
            z=feats(p,available,a,error_cues(x),self.arm)
            return apply(self.next,z,self.arm,a)
        if self.arm in ORTH:
            _,fixed,extras=prepare_fields(x,c,h,b,rates,self.helper)
            p=dict(c=c,fixed=fixed,extras=extras)
            obs=build_inputs(p,available,a,self.arm)
            return (c+self.next(*obs,self.arm)[0]).cpu()
        return a.cpu()

    def __call__(self,x,rate):
        if x.shape!=(1,2,20,32,64) or rate not in (1,2) or not x.isfinite().all():
            raise ValueError("expected one finite [1,2,20,32,64] history and its registered physical cadence")
        native,refs=self.forecaster(x,rate)
        assert self.forecaster.spatial.engine.steps==TIMES and self.forecaster.spatial.engine.reference.denoises==4
        assert all(p.pure_history.spatial.engine.steps==[] for p in self.forecaster.seed.values())
        c,h=(torch.stack([refs[str(s)][k] for s in SEEDS]).mean(0).cuda() for k in ("full","strict_full"))
        return self.read(x,c,h,native["native"].cuda(),rate)


def audit(arms):
    z,proof=previous()
    assert "y" not in z
    rows,weights=[],{}
    for arm in arms:
        tool=ExcitationIssue(arm,42,0)
        weights[arm]={"direct":sha_file(tool.field_path)}
        if tool.additional is not None:
            weights[arm]["increment"]=sha_file(tool.additional)
        for rate in (1,2):
            n=next(i for i,x in enumerate(z["rows"]) if x["group"] in FOLDS[0] and x["rate"]==rate)
            sl=slice(n,n+1)
            x=z["x"][sl].cuda().contiguous()
            c,h=(torch.stack([z["predictions"][str(s)][k][sl] for s in SEEDS]).mean(0).cuda()
                 for k in ("full","strict_full"))
            guess=tool.read(x,c,h,z["shared"]["native"][sl].cuda(),rate)
            torch.cuda.synchronize()
            start=perf_counter()
            issued=tool(x,rate)
            torch.cuda.synchronize()
            elapsed=(perf_counter()-start)*1000
            rms=(issued-guess).square().mean().sqrt().item()
            assert rms<.0001
            rows.append(dict(arm=arm,file=z["rows"][n]["file"],rate=rate,rms_m_s=rms,elapsed_ms=elapsed,
                             native_denoises=tool.forecaster.spatial.engine.reference.denoises))
    out=ROOT/"online.csv"
    table=pd.DataFrame(rows)
    table.to_csv(out,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),target_values_read=0,weights=weights,
        inputs=proof,new_native_denoises=int(table.native_denoises.sum()),new_confirmation_opened=0,
        products={out.name:sha_file(out)}))
    print(table.to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--arm",choices=ARMS,default="recurrent_signed")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--audit",nargs="+",choices=ARMS)
    args=p.parse_args()
    configure()
    if args.audit:
        audit(args.audit)
    else:
        if args.observed is None or args.forecast is None:
            p.error("provide observed and forecast NumPy paths")
        x=np.load(args.observed,allow_pickle=False)
        if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
            p.error("expected finite physical velocity [2,20,32,64]")
        api=ExcitationIssue(args.arm,args.seed,args.fold)
        forecast=api(torch.as_tensor(x[None],device="cuda",dtype=torch.float32),args.rate)
        with args.forecast.open("xb") as f:
            np.save(f,forecast[0].numpy(),allow_pickle=False)
