"""Compare physical residual coordination in autonomous rollouts and common-history interventions."""
import argparse
import os

import pandas as pd
import torch

from flow import Native, sha
from .boundary_supervision import paths as reference
from .conditional_window_score import BATCH, rollout_rows, timing_rows
from .data import Episodes
from .matched_full_score import KEYS, load
from .output_residual_coordination import ARMS, R, TAG, paths as trained_paths, trained
from .parent_innovation_denoising_score import gain_difference

COMPARISONS = (*ARMS,"field","simple","parent")
ACTION = {"swap":"reversed","remove":"separate"}


def model_for(native,arm,seed,action):
    if arm in ARMS:
        model,meta = trained(native,seed,arm,action=="last")
        if action in ACTION:
            assert arm=="coupled"
            model.output.arm = ACTION[action]
        return model,meta
    kind = "matched_simple" if arm=="simple" else "independent"
    model,checksum,size = load(native,kind,seed)
    meta = dict(seed=seed,arm=arm,sha256=checksum,size=size)
    if arm in ("field","simple"):
        chosen,resume,_ = reference(arm,seed)
        state = torch.load(resume,map_location="cpu")
        ck = torch.load(chosen,map_location="cpu")
        assert ck["config"]==state["config"] and state["step"]==160
        assert ck["config"]["parent"]==checksum
        assert ck["step"]==min(state["curve"],key=lambda v:v["primary"])["step"]
        model.load_state_dict(ck["model"])
        meta.update(sha256=sha(chosen),size=chosen.stat().st_size,
                    calls=state["calls"],parameters=state["config"]["parameters"],
                    schedule=state["config"]["schedule"],seconds=state["seconds"],
                    steps=state["step"],selected=ck["step"])
    return model.eval(),meta


class Intervention:
    def __init__(self,model):
        self.module = model.output
        self.rows = []
        self.snapshot = None

    def __enter__(self):
        self.handle = self.module.register_forward_hook(self.capture)
        return self

    def __exit__(self,*exc):
        self.handle.remove()

    def capture(self,_,inputs,outputs):
        self.snapshot = inputs,outputs

    def inspect(self,keys,t,h,y):
        if t not in (20,80,160,300):
            return
        inputs,(mean,wave) = self.snapshot
        old = (mean+wave).double()
        e = (h-y).double()
        dims = (1,2,3,4)
        mse = e.square().mean(dims)
        baseline = old.square().mean(dims)
        for mode in ("separate","reversed","base_core"):
            if mode=="base_core":
                shift = -old
            else:
                previous = self.module.arm
                try:
                    self.module.arm = mode
                    dm,dw = self.module.forward(*inputs)
                finally:
                    self.module.arm = previous
                shift = (dm+dw).double()-old
            data = torch.stack((mse,baseline,shift.square().mean(dims),
                                 (2*e*shift+shift.square()).mean(dims)),1).cpu().tolist()
            self.rows.extend(dict(**key,t=t,mode=mode,mse=m,published_head_energy=p,shift_energy=s,mse_change=d)
                             for key,(m,p,s,d) in zip(keys,data))


def save(rows,path,meta):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    pd.DataFrame(rows).assign(weight_sha256=meta["sha256"],batch_size=BATCH).to_csv(tmp,index=False,compression="gzip")
    tmp.replace(path)


def path(seed,arm,action,suffix):
    return R/f"{TAG}_{seed}_{arm}_{action}_{suffix}.csv.gz"


def score(native,dev,seed,arm,action):
    net,meta = model_for(native,arm,seed,action)
    if action=="last" and meta["steps"]==meta["selected"]:
        return
    if arm=="coupled" and action in ("normal","last"):
        with Intervention(net) as d:
            part,motion = rollout_rows(native,dev,net,d.inspect)
        save(d.rows,path(seed,arm,action,"interventions"),meta)
    else:
        part,motion = rollout_rows(native,dev,net)
    save(part,path(seed,arm,action,"parts"),meta)
    save(motion,path(seed,arm,action,"motion"),meta)
    print(seed,arm,action,meta.get("selected"),len(part),len(motion),flush=True)


def pool(table,fields):
    return table.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()


def summarize(seeds):
    comparisons,split,budgets,temporal,interventions = [],[],[],[],[]
    for seed in seeds:
        tables={}
        for arm in COMPARISONS:
            _,meta = model_for(None,arm,seed,"normal")
            if arm!="parent":
                budgets.append(meta)
            actions = ("normal","last","swap","remove") if arm=="coupled" else ("normal","last") if arm in ARMS else ("normal",)
            for action in actions:
                if action=="last" and meta["steps"]==meta["selected"]:
                    continue
                label = arm if action=="normal" else f"{arm}_{action}"
                tab = pd.read_csv(path(seed,arm,action,"parts"))
                digest = sha(trained_paths(seed,arm)[1]) if action=="last" else meta["sha256"]
                assert len(tab)==144 and tab.weight_sha256.eq(digest).all() and tab.batch_size.eq(BATCH).all()
                tables[label]=tab
                for (lo,hi),g in tab.groupby(["lo","hi"]):
                    stats=pool(g,["mse","within","evolving","constant"])
                    for re,vals in [("equal_Re",stats.mean()),*stats.iterrows()]:
                        split.append(dict(seed=seed,arm=label,condition=re,lo=lo,hi=hi,**vals.to_dict()))
                d = pd.read_csv(path(seed,arm,action,"motion"))
                assert len(d)==936 and d.weight_sha256.eq(digest).all() and d.batch_size.eq(BATCH).all()
                for kind,g in d[(d.t>=20)&(d.t<200)].groupby("kind"):
                    stats=pool(g,["mse","energy"])
                    for re,q in [("equal_Re",stats.mean()),*stats.iterrows()]:
                        temporal.append(dict(seed=seed,arm=label,condition=re,kind=kind,
                                             explained_pct=100*(1-q.mse/q.energy),mse=q.mse,energy=q.energy))
                if arm=="coupled" and action in ("normal","last"):
                    data=pd.read_csv(path(seed,arm,action,"interventions"))
                    assert len(data)==24*4*3 and data.weight_sha256.eq(digest).all()
                    for (mode,t),part in data.groupby(["mode","t"]):
                        stats=pool(part,["mse","published_head_energy","shift_energy","mse_change"])
                        for re,q in [("equal_Re",stats.mean()),*stats.iterrows()]:
                            interventions.append(dict(seed=seed,arm=label,condition=re,mode=mode,t=t,
                                mse_increase_pct=100*q.mse_change/q.mse,shift_energy_pct=100*q.shift_energy/q.mse,
                                head_energy_pct=100*q.published_head_energy/q.mse))
        for candidate in ("coupled","coupled_last","separate","reversed"):
            if candidate not in tables:
                continue
            controls = ("simple","field","parent") if candidate not in ("coupled","coupled_last") else tables
            for control in controls:
                if control==candidate:
                    continue
                d = tables[candidate].merge(tables[control],on=KEYS,validate="one_to_one",suffixes=("","_ref"))
                d=d.assign(seed=seed,candidate=candidate,control=control)
                comparisons.append(d)
    budget=pd.DataFrame(budgets)
    assert budget.groupby("seed").calls.nunique().eq(1).all()
    assert budget.groupby("seed").schedule.nunique().eq(1).all()
    assert budget[budget.arm.isin(ARMS)].parameters.nunique()==1
    budget.to_csv(R/f"{TAG}_budget.csv",index=False)
    pd.DataFrame(split).to_csv(R/f"{TAG}_summary.csv",index=False)
    pd.DataFrame(temporal).to_csv(R/f"{TAG}_changes.csv",index=False)
    pd.DataFrame(interventions).to_csv(R/f"{TAG}_interventions.csv",index=False)
    rows=[]
    for key,data in pd.concat(comparisons).groupby(["candidate","control","lo","hi"]):
        for seed in [*sorted(data.seed.unique()),"combined"]:
            section = data if seed=="combined" else data[data.seed.eq(seed)]
            v = section.groupby(["condition","file"])[["mse","mse_ref","within","within_ref"]].mean()
            q=v.assign(new=-v.mse,base=-v.mse_ref,field_energy=v.mse_ref)
            g = gain_difference(q,"new","base")
            z=v.groupby(level=0).mean().mean()
            rows.append(dict(zip(("candidate","control","lo","hi"),key),seed=seed,
                             within_pp=100*(z.within_ref-z.within)/z.mse_ref,**g))
    p=pd.DataFrame(rows)
    p.to_csv(R/f"{TAG}_paired.csv",index=False)
    print(p.query('seed=="combined" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


def runtime(native,dev,seed):
    active={}
    for arm in ("coupled","separate","field","simple","parent"):
        model,meta = model_for(native,arm,seed,"normal")
        active[arm]=(model,meta["sha256"],meta["size"])
    first = dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    rows=timing_rows(native,seed,active,first)
    rows.to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)
    print(rows.groupby("arm").median(numeric_only=True).round(5).to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("score","summary","runtime"))
    parser.add_argument("--seeds",nargs="+",type=int,default=(42,))
    a=parser.parse_args()
    if a.task=="summary":
        summarize(a.seeds)
        raise SystemExit
    native=Native()
    dev=Episodes("dipred","dev")
    for seed in a.seeds:
        if a.task=="runtime":
            runtime(native,dev,seed)
            continue
        for arm in COMPARISONS:
            actions=("normal","last","swap","remove") if arm=="coupled" else ("normal","last") if arm in ARMS else ("normal",)
            for action in actions:
                score(native,dev,seed,arm,action)
