"""Pair autonomous scores and measure changes in the actual signed error field."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from flow import Native, sha
from .data import Episodes, groups
from .full_residual import draw
from .prefix_state_summary import baseline
from .residual_change_data import segments
from .simple_res_dynamics import SCALE, issue
from .six_window_feedback import STEPS, load as matched_load, paths as matched_paths, stem as matched_name
from .vector_contrast_probe import quarter_turn, rotate
from .vector_rotation_corrector import ARMS, R, TAG, paths, prepare

KEYS = ["file","condition","origin"]
PHASE = ("normal","no_angle","reverse","window_angle")


def paired(extra):
    cohort="extra" if extra else "dev"
    overview,boots=[],[]
    for seed in (42,7):
        ref={a:baseline(a,seed,extra) for a in ("simple","pool_fixed","no_corrector")}
        for model,arm in (("simple_full","simple_full"),("full","dual_full")):
            ref[arm]=pd.read_csv(R/f"{matched_name(model,seed,extra)}_parts.csv.gz")
        for arm in ARMS:
            best,last,_=paths(arm,seed)
            resume=torch.load(last,map_location="cpu")
            src=torch.load(matched_paths("simple_full",seed)[1],map_location="cpu")
            assert resume["step"]==STEPS and resume["optimizer"]["state"]
            assert resume["config"]["schedule"]==src["config"]["schedule"]
            assert resume["calls"]==src["calls"] and resume["config"]["parameters"]==src["config"]["params"]
            actions=PHASE if arm=="ordered" and not extra else ("normal",)
            for action in actions:
                name=f"{TAG}_{arm}_{seed}_{cohort}_{action}"
                data=pd.read_csv(R/f"{name}_parts.csv.gz")
                assert data.weight_sha256.unique().tolist()==[sha(best)]
                np.testing.assert_allclose(data.constant+data.evolving+data.within,data.mse,rtol=2e-10)
                ref[arm if action=="normal" else f"ordered@{action}"]=data
        template=ref["ordered"]
        for name,other in ref.items():
            if name=="ordered":
                continue
            fields=["mse","within"]
            frames=KEYS+["lo","hi"]
            comparison=template.merge(other[frames+fields],on=frames,validate="one_to_one",suffixes=("","_reference"))
            for (lo,hi),part in comparison.groupby(["lo","hi"]):
                assert len(part)==(36 if extra else 24)
                d=part.groupby(["condition","file"])[fields+[f+"_reference" for f in fields]].mean()
                if (lo,hi)==(21,200):
                    boots.append(d[["mse","mse_reference"]].assign(arm=name,seed=seed).reset_index())
                levels=d.groupby(level=0).mean()
                for re,v in [("equal_Re",levels.mean()),*levels.iterrows()]:
                    subset=d if re=="equal_Re" else d.xs(re)
                    overview.append(dict(seed=seed,arm=name,condition=re,lo=lo,hi=hi,mse=v.mse,
                        reference_mse=v.mse_reference,gain_pct=100*(1-v.mse/v.mse_reference),
                        within_pp=100*(v.within_reference-v.within)/v.mse_reference,
                        files=len(subset),better=int((subset.mse<subset.mse_reference).sum())))
    output=[]
    for name,d in pd.concat(boots).groupby("arm"):
        files=d.groupby(["condition","file"])[["mse","mse_reference"]].mean()
        assert len(files)==12 and len(d)==24
        rng=np.random.default_rng(114)
        boot=[]
        for _,g in files.groupby(level=0):
            rows=g.to_numpy()
            indices=rng.integers(len(rows),size=(10000,len(rows)))
            boot.append(rows[indices].mean(axis=1))
        first,second=np.mean(boot,axis=0).T
        lo,hi=np.percentile(100*(1-first/second),(2.5,97.5))
        v=files.groupby(level=0).mean().mean()
        output.append(dict(arm=name,gain_pct=100*(1-v.mse/v.mse_reference),p025=lo,p975=hi,
                           files=len(files),better=int((files.mse<files.mse_reference).sum())))
    pd.DataFrame(overview).to_csv(R/f"{TAG}_{cohort}_summary.csv",index=False)
    table=pd.DataFrame(output)
    table.to_csv(R/f"{TAG}_{cohort}_paired.csv",index=False)
    print(table.round(4).to_string(index=False),flush=True)


def selected(native,arm,seed):
    best,last,_=paths(arm,seed)
    chosen=torch.load(best,map_location="cpu")
    resume=torch.load(last,map_location="cpu")
    assert resume["step"]==STEPS and min(resume["curve"],key=lambda v:v["mse"])["step"]==chosen["step"]
    model,parent=prepare(native,arm,seed)
    assert chosen["config"]["parent"]==parent
    model.load_state_dict(chosen["model"])
    return model.eval(),sha(best)


@torch.inference_mode()
def physical_changes(native, dev):
    out=[]
    labels=[]

    def record(_,args):
        if not labels:
            assert args[0].count_nonzero()==0
        labels.append(int(args[1][0]))

    hook=native.net.net.register_forward_pre_hook(record)
    try:
        for seed in (42,7):
            for arm in ARMS:
                model,digest=selected(native,arm,seed)
                for batch in groups(dev.cases(200,"dev"),4):
                    truth=dev.load(batch,200)
                    history=truth[:,:,:20].contiguous()
                    previous=None
                    for t in range(0,200,20):
                        labels.clear()
                        raw=draw(native,history)
                        assert labels==[99,66,33,0]
                        x,p=[(v-native.mean)/native.std for v in (history,raw)]
                        model.action="normal"
                        adjustment=SCALE*model(x,p)
                        model.action="no_angle"
                        level=SCALE*model(x,p)
                        if arm=="ordered":
                            torch.testing.assert_close(adjustment.square().sum(1),level.square().sum(1),rtol=3e-6,atol=1e-10)
                        target=truth[:,:,20+t:40+t]-raw
                        remaining=target-level
                        angular_change=adjustment-level
                        _,oracle,_=rotate(level,4,5,remaining)
                        off_axis=quarter_turn(level)
                        def cell_moment(value):
                            pooled=value.mean(dim=1,keepdim=True)
                            return torch.nn.functional.avg_pool3d(pooled,(5,4,4))
                        expected=cell_moment(remaining*off_axis)
                        measured=cell_moment(angular_change*off_axis)
                        signed_mass=expected.abs()
                        correctly_signed=signed_mass*(measured*expected>0)
                        controls=[
                            angular_change.square().mean((1,2,3,4)),
                            (angular_change*remaining).mean((1,2,3,4)),
                            (remaining-oracle).square().mean((1,2,3,4)),
                            signed_mass.mean((1,2,3,4)),
                            correctly_signed.mean((1,2,3,4)),
                        ]
                        actual,baseline_,label=[segments(v) for v in (adjustment,level,target)]
                        tests={"within":(actual.diff(dim=2),baseline_.diff(dim=2),label.diff(dim=2))}
                        if previous is not None:
                            tests["boundary"] = tuple(latest[:,:,:1]-old[:,:,-1:]
                                                      for latest,old in zip((actual,baseline_,label),previous))
                            tests["corresponding"] = tuple(latest-old for latest,old in zip((actual,baseline_,label),previous))
                        for relation,(a,b,y) in tests.items():
                            values=[(yy.square()).mean((1,2,3,4))
                                    for yy in (a-y,b-y,y,target-adjustment,target-level)]
                            for source,v in zip(batch,torch.stack(values+controls,dim=1).tolist()):
                                out.append(dict(seed=seed,arm=arm,relation=relation,file=source["file"],condition=source["re"],
                                    origin=source["start"],t=t,weight_sha256=digest,**dict(zip(
                                    ("change_mse","no_angle_change_mse","change_energy","mse","no_angle_mse","angular_energy",
                                     "angular_dot","oracle_mse","sign_mass","correct_sign_mass"),v))))
                        history=(raw+adjustment).contiguous()
                        previous=actual,baseline_,label
    finally:
        hook.remove()
    scores=pd.DataFrame(out)
    scores.to_csv(R/f"{TAG}_dev_changes.csv.gz",index=False)
    fields=["change_mse","no_angle_change_mse","change_energy","mse","no_angle_mse",
            "angular_energy","angular_dot","oracle_mse","sign_mass","correct_sign_mass"]
    summary=[]
    for (seed,arm,relation),data in scores.query("20<=t<200").groupby(["seed","arm","relation"]):
        by_re=data.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
        for re,v in [("equal_Re",by_re.mean()),*by_re.iterrows()]:
            summary.append(dict(seed=seed,arm=arm,condition=re,relation=relation,
                explained_change_pct=100*(1-v.change_mse/v.change_energy),
                angle_change_gain_pct=100*(1-v.change_mse/v.no_angle_change_mse),
                angle_field_gain_pct=100*(1-v.mse/v.no_angle_mse),
                oracle_gain_pct=100*(1-v.oracle_mse/v.no_angle_mse),
                weighted_sign_accuracy=100*v.correct_sign_mass/v.sign_mass,**v.to_dict()))
    report=pd.DataFrame(summary)
    report.to_csv(R/f"{TAG}_dev_changes_summary.csv",index=False)
    print(report.query('condition=="equal_Re"').round(6).to_string(index=False),flush=True)


@torch.inference_mode()
def runtime(native,dev):
    case=dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    heads={arm:matched_load(native,arm,42)[0] for arm in ("simple_full","full")}
    heads["ordered"]=selected(native,"ordered",42)[0]
    checkpoints={a:matched_paths(a,42)[0].stat().st_size for a in ("simple_full","full")}
    checkpoints["ordered"]=paths("ordered",42)[0].stat().st_size

    def run(arm):
        history=case
        for _ in range(10):
            history,_=issue(heads[arm],native,history,"simple")
        return history

    arms=list(heads)
    for arm in arms:
        for _ in range(3):
            run(arm)
    stats=[]
    for repeat in range(15):
        k=repeat%len(arms)
        for arm in arms[k:]+arms[:k]:
            torch.cuda.synchronize()
            before=torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            result=run(arm)
            b.record()
            b.synchronize()
            stats.append(dict(arm=arm,repeat=repeat,h200_ms=a.elapsed_time(b),
                extra_peak_mib=(torch.cuda.max_memory_allocated()-before)/2**20,
                parameters=sum(p.numel() for p in heads[arm].parameters()),weight_file_bytes=checkpoints[arm],
                device=torch.cuda.get_device_name()))
            del result
    table=pd.DataFrame(stats)
    table.to_csv(R/f"{TAG}_runtime.csv",index=False)
    print(table.groupby("arm").median(numeric_only=True).round(4).to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("pair","changes","runtime"))
    p.add_argument("--extra",action="store_true")
    a=p.parse_args()
    if a.task=="pair":
        paired(a.extra)
    else:
        {"changes":physical_changes,"runtime":runtime}[a.task](Native(),Episodes("dipred","dev"))
