"""Isolate the width effect with the same consolidated features and training."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from capacity_target_support import OUT as WIDE, WidePanel, wide_features
from fit_cylinder_state import schedule
from kinematics_data import digest
from motion_controls import SEEDS
import run_hindcast as runner
from run_innovations import read_json, write
from target_support_model import SupportHead
from train_prefix import configure
from train_target_support import HERE, FrozenForecast

OUT=HERE/"narrow_budget"
STEPS=(600,1200,2400)


class NativePanel(WidePanel):
    @torch.no_grad()
    def prepare(self,frozen):
        output=[]
        for start in range(0,len(self.x),8):
            i=slice(start,start+8)
            output.append(wide_features(frozen,self.x[i],self.a[i],self.h[i],self.b[i],self.aux[i],
                                        self.rates[i],self.past[i],"wide_native"))
        self.inputs={"wide_native":tuple(map(torch.cat,zip(*output)))}
        self.activate("wide_native")


def run(seed):
    configure()
    old=WIDE/str(seed)
    freeze=read_json(old/"freeze.json")
    assert digest(old/"lock.json")==freeze["lock"]
    wide=read_json(old/"wide_native/receipt.json")
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    f=FrozenForecast(seed)
    fit,held=[NativePanel(name,seed) for name in ("fit","source_held")]
    for p in (fit,held):
        p.prepare(f)
        p.target()
    schedule_wide=pd.read_csv(old/"draws.csv")
    batches=schedule(fit.idx,seed,STEPS[-1])
    for k, d in schedule_wide.groupby("step"):
        assert batches[int(k)-1].tolist()==d.position.tolist()
    scales=read_json(old/"lock.json")["scales"]
    scale=fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in scales.items()}).to_numpy())
    old_items=(runner.ResidualHead,runner.STEPS)
    try:
        runner.ResidualHead,runner.STEPS=SupportHead,STEPS
        receipts=runner.train("wide_native",seed,[fit,held],batches,scale,root)
    finally:
        runner.ResidualHead,runner.STEPS=old_items
    assert receipts["parameters"]<wide["parameters"]
    tests=[(root/"wide_native",receipts,"narrow"),(old/"wide_native",wide,"wide")]
    result=[]
    for folder,record,arm in tests:
        path=folder/"physical_leads.csv.gz"
        assert digest(path)==record["products"][path.name]
        rows=pd.read_csv(path)
        mse=rows.groupby(["checkpoint","rate","file"]).mse.mean().groupby(level=[0,1]).mean().reset_index()
        result.append(mse.assign(arm=arm,parameters=record["parameters"],seed=seed))
    summary=root/"source_mse.csv"
    scores=pd.concat(result,ignore_index=True)
    scores.to_csv(summary,index=False)
    write(root/"receipt.json",dict(code=digest(Path(__file__)),wide=digest(old/"freeze.json"),
          narrow=digest(root/"wide_native/receipt.json"),earlier_draws=digest(old/"draws.csv"),
          source_mse=digest(summary),steps=list(STEPS),same_encoder_inputs=True,training_loss="whole-20 scaled MSE",
          independent_confirmation_opened=0,new_native_denoises=0))
    print(scores.round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    for s in p.parse_args().seeds:
        run(s)
