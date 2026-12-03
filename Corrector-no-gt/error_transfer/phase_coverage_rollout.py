"""Run phase-coverage readers on their own 400-frame histories, using one native draw."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import rollout_rows, timing_rows
from .data import Episodes, ROOT
from .fixed_norm_future_residual import FixedNormResidual
from .full_residual_train import atomic_save
from .history_perturbation_score import aggregate
from .matched_full_score import KEYS, load
from .multiscale_residual_score import NativeOnly
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .phase_coverage_response import ARMS, R, STEPS, TAG


class CoverageForecast(FixedNormResidual):
    def issue(self, native, context, history, t):
        # Direction training starts on self-generated histories. The first
        # release only has an observed prefix and uses the complete core.
        if t==0:
            return self.core.issue(native,context[0],history,t)
        return super().issue(native,context,history,t)


def readers(native, seed):
    loaded = {}
    for arm in ARMS:
        stem=f"{TAG}_{seed}_{arm}"
        training=ROOT/"weights"/f"{stem}_resume.pt"
        state=torch.load(training,map_location="cpu")
        config=state["config"]
        core,parent,_=load(native,"independent",seed)
        model=CoverageForecast(core,"ordered").cuda()
        assert config["core"]==parent and config["arm"]==arm and config["steps"]==STEPS
        assert config["backbone"]==sha(CHECKPOINT)
        source_code = sha(Path(__file__).with_name("phase_coverage_response.py"))
        provenance = R/f"{TAG}_{seed}_budget.json"
        if provenance.is_file():
            budget = json.loads(provenance.read_text())
            assert config["code"]==budget["code"] and source_code==budget["evaluation_code"]
        else:
            assert config["code"]==source_code
        assert config["trainer"]==sha(Path(__file__).with_name("signed_child_response.py"))
        model.read.load_state_dict(state["reader"])
        path=ROOT/"weights"/f"{stem}_release.pt"
        if not path.is_file():
            atomic_save(dict(model=model.state_dict(),reader=sha(training),core=parent,backbone=sha(CHECKPOINT),first_window_branch=False),path)
        published=torch.load(path,map_location="cpu")
        assert published["reader"]==sha(training) and published["core"]==parent
        assert published["first_window_branch"] is False
        model.load_state_dict(published["model"])
        loaded[arm]=(model.eval(),sha(path),path.stat().st_size)
    for arm,key in (("parent","independent"),("simple","matched_simple")):
        loaded[arm]=load(native,key,seed)
    loaded["no_corrector"]=(NativeOnly(),sha(CHECKPOINT),0)
    return loaded


def rollout(native,dev,seed,models):
    computed={}
    for arm,(model,digest,_) in models.items():
        path=R/f"{TAG}_{seed}_{arm}_rollout_parts.csv.gz"
        delta=R/f"{TAG}_{seed}_{arm}_rollout_motion.csv.gz"
        if not path.is_file() or not delta.is_file():
            rows,motion=rollout_rows(native,dev,model)
            save(rows,path,dict(sha256=digest))
            save(motion,delta,dict(sha256=digest))
        a,b=pd.read_csv(path),pd.read_csv(delta)
        assert len(a)==144 and len(b)==936 and a.weight_sha256.eq(digest).all() and b.weight_sha256.eq(digest).all()
        assert a.groupby(["lo","hi"]).size().eq(24).all()
        computed[arm]=a
    compare=[]
    for arm in ARMS:
        for control in ("dense","spread","sparse","parent","simple","no_corrector"):
            if control==arm:
                continue
            x=computed[arm].merge(computed[control],on=KEYS,suffixes=("","_ref"),validate="one_to_one")
            for (lo,hi),s in x.groupby(["lo","hi"]):
                by_file=s.groupby(["condition","file"])[["mse","mse_ref"]].mean()
                goods=by_file.assign(a=-by_file.mse,b=-by_file.mse_ref,field_energy=by_file.mse_ref)
                compare.append(dict(seed=seed,candidate=arm,control=control,lo=lo,hi=hi,**gain_difference(goods,"a","b")))
    p=pd.DataFrame(compare)
    p.to_csv(R/f"{TAG}_{seed}_rollout_paired.csv",index=False)
    d=[]
    for arm,f in computed.items():
        for (lo,hi),s in f.groupby(["lo","hi"]):
            condition=aggregate(s,["mse","within","evolving","constant"])
            for k,v in [("equal_Re",condition.mean()),*condition.iterrows()]:
                d.append(dict(seed=seed,lo=lo,hi=hi,arm=arm,condition=k,**v.to_dict()))
    pd.DataFrame(d).to_csv(R/f"{TAG}_{seed}_rollout_by_condition.csv",index=False)
    print(p.query("lo==21 and hi==200").round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    native,dev=Native(),Episodes("dipred","dev")
    heads=readers(native,a.seed)
    rollout(native,dev,a.seed,heads)
    x=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    active={name:value for name,value in heads.items() if name!="no_corrector"}
    costs=timing_rows(native,a.seed,active,x)
    costs.to_csv(R/f"{TAG}_{a.seed}_runtime.csv",index=False)
    print(costs.groupby("arm").median(numeric_only=True).round(4).to_string(),flush=True)
