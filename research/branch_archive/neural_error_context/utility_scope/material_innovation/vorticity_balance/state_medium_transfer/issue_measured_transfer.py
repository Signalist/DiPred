"""Issue one measured 20-frame forecast with a selected medium-trained corrector."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_horizon_state import fixed_forecast,save_receipt
from fit_medium_transfer import OUT as MODELS,ROLES,MODES,ROOT
from fit_private import load,predict
from issue_horizon import HorizonIssuer
from issue_numeric_seed import bind
from issue_prospective_band import TIMES
from measured_replay import PIV,observations
from private_state import features
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure

ARMS=tuple(r+"_"+m for r in ROLES for m in MODES)


class Transfer(HorizonIssuer):
    def __init__(self,fold,arms):
        super().__init__(fold,())
        folder=MODELS/"42"
        note=read_json(folder/"receipt.json")
        self.medium_heads={}
        for arm in arms:
            role,mode=arm.split("_",1)
            key=f"{role}/{fold}/{mode}"
            p=folder/key
            assert sha_file(p/"receipt.json")==note["fits"][key]
            self.medium_heads[arm]=load(p,960)
            self.forecast_weights[arm]=sha_file(p/"step960.pt")

    @torch.inference_mode()
    def correct(self,x,rate,native,history,center,arms):
        dt=x.new_full((len(x),),rate)
        old,d,z=self.prepare(x,dt,native,history,center)
        records=pd.DataFrame(dict(rate=[rate]*len(x)))
        conditioned=bind(x,history,native,d,None,records,old["features"][:2])
        cues=features(conditioned,x,z,d,dt)
        base=fixed_forecast(d,z).cpu()
        result={}
        for arm in arms:
            _,name=arm.split("_",1)
            delta,_=predict(self.medium_heads[arm],cues,name)
            prediction=base+delta
            assert torch.equal(prediction[:,:,:1],base[:,:,:1]) and prediction.isfinite().all()
            result[arm]=prediction
        return result


def audit():
    f=0
    arms=("measured_recurrent_seed","mixed_recurrent_seed","mixed_parallel_seed")
    system=Transfer(f,arms)
    pack,identity=observations()
    data=pack["measured_original"]
    receipt=PIV/"recenter/issue.json"
    proof=read_json(receipt)
    path=CACHE/proof["cache"]
    assert sha_file(path)==proof["tensor"] and proof["targets_read"]==0
    centers=torch.load(path,map_location="cpu",weights_only=False)
    metadata=["file","group","boundary","rate"]
    assert data["rows"][metadata].to_dict("records")==[{k:r[k] for k in metadata} for r in centers["rows"]]
    expected=centers["centres"][str(f)][:,0]
    rows=[]
    for rate,u in data["rows"][data["rows"].group.isin(FOLDS[f])].groupby("rate"):
        index=u.index[:1].tolist()
        x=data["x"][index].cuda().contiguous()
        stored=tuple(t[index].cuda() for t in (data["refs"]["native"],data["refs"][HISTORY],expected))
        check=system.correct(x,int(rate),*stored,arms)
        torch.cuda.synchronize()
        begin=perf_counter()
        original=system.forecasts(x,int(rate))
        torch.cuda.synchronize()
        elapsed=(perf_counter()-begin)*1000
        begin=perf_counter()
        actual=system.correct(x,int(rate),*original,arms)
        torch.cuda.synchronize()
        readout=(perf_counter()-begin)*1000
        for arm,result in actual.items():
            err=(result-check[arm]).square().mean().sqrt().item()
            assert err<2e-4,err
            rows.append(dict(arm=arm,rate=int(rate),file=u.iloc[0].file,rms_m_s=err,
                             single_trajectory_and_legal_references_ms=elapsed,shared_three_heads_ms=readout))
    out=ROOT/"online"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),observation=identity,reference=sha_file(receipt),
                 fold=f,native_steps=TIMES,new_native_denoises=8,future_values_read=0,
                 weights=system.forecast_weights,new_confirmation_opened=0)
    print(pd.DataFrame(rows).round(8).to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=ARMS,default="mixed_recurrent_seed")
    p.add_argument("--fold",type=int,choices=range(3),default=0)
    p.add_argument("--audit",action="store_true")
    opt=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if opt.audit:
        if opt.fold!=0 or opt.input or opt.output:
            p.error("Audit uses the fixed first fold and archived observation windows")
        audit()
        return
    if opt.input is None or opt.output is None or opt.rate is None or opt.output.exists():
        p.error("Supply observed velocities, cadence, and a new output path")
    values=np.load(opt.input,allow_pickle=False)
    if values.shape!=(2,20,32,64) or not np.isfinite(values).all():
        p.error("Expected physical velocity with shape (2,20,32,64)")
    x=torch.as_tensor(values,device="cuda",dtype=torch.float32).unsqueeze(0)
    model=Transfer(opt.fold,(opt.arm,))
    y=model.correct(x,opt.rate,*model.forecasts(x,opt.rate),(opt.arm,))[opt.arm]
    with opt.output.open("xb") as f:
        np.save(f,y[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
