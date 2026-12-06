"""Match the two consecutive heads' exact draw sequence in one wide head."""

import argparse
from pathlib import Path

import pandas as pd

from capacity_target_support import OUT as WIDE, WideHead
from fit_cylinder_state import schedule
from kinematics_data import digest
from motion_controls import SEEDS
from narrow_budget_support import NativePanel
import run_hindcast as runner
from run_innovations import read_json, write
from train_prefix import configure
from train_target_support import HERE, OUT as STACK, FrozenForecast

OUT=HERE/"repeated_schedule"


def main(seed):
    configure()
    source=WIDE/str(seed)
    prior=STACK/str(seed)
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    fit,held=[NativePanel(k,seed) for k in ("fit","source_held")]
    f=FrozenForecast(seed)
    for p in (fit,held):
        p.prepare(f)
        p.target()
    draws=schedule(fit.idx,seed,600)
    ordered=pd.read_csv(prior/"draws.csv")
    for step,shown in ordered.groupby("step"):
        assert draws[int(step)-1].tolist()==shown.position.tolist()
    scale=read_json(source/"lock.json")["scales"]
    denom=fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in scale.items()}).to_numpy())
    proof=dict(code=digest(Path(__file__)),wide=digest(source/"freeze.json"),stack=digest(prior/"freeze.json"),
               data_order_per_pass=digest(prior/"draws.csv"),passes=2,fixed_steps=[600,1200],
               new_native_denoises=0,independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    old=runner.ResidualHead,runner.STEPS
    try:
        runner.ResidualHead,runner.STEPS=WideHead,(600,1200)
        item=runner.train("wide_native",seed,[fit,held],draws+draws,denom,root)
    finally:
        runner.ResidualHead,runner.STEPS=old
    loc=root/"wide_native/physical_leads.csv.gz"
    assert digest(loc)==item["products"][loc.name]
    t=pd.read_csv(loc)
    result=t.groupby(["checkpoint","file"]).mse.mean().groupby(level=0).mean()
    write(root/"receipt.json",dict(lock=digest(lock),arm=digest(root/"wide_native/receipt.json"),
          source_mse={str(k):v for k,v in result.items()},independent_confirmation_opened=0))
    print(result.to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(p.parse_args().seed)
