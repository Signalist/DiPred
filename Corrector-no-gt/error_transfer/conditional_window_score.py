"""Score matched window-exchange heads on their own rollout histories."""
import argparse
import os

import pandas as pd
import torch

from flow import Native, sha
from .boundary_supervision import release
from .conditional_window_corrector import ARMS, R, TAG, paths, trained
from .contrast_evolution_score import components
from .data import Episodes, groups
from .matched_full_score import KEYS, PERIODS, load
from .parent_innovation_denoising_score import gain_difference

ACTIONS = ("normal","swap_exchange","remove_exchange","last")
REFERENCES = {"parent":"independent","initial_simple":"matched_simple"}
BATCH = 4


def part_path(seed,arm,action):
    return R/f"{TAG}_{seed}_{arm}_{action}_parts.csv.gz"


def restore(net,seed,arm,action):
    best,last,_ = paths(seed,arm)
    if action=="last":
        state = torch.load(last,map_location="cpu")
        net.load_state_dict(state["model"])
        return sha(last)
    if action in ("swap_exchange","remove_exchange"):
        assert arm=="coupled"
        net.blocks[-1].arm = "reversed" if action=="swap_exchange" else "separate"
    return sha(best)


@torch.inference_mode()
def score(native,dev,seed,arm,action):
    if arm in REFERENCES:
        assert action=="normal"
        model,digest,_ = load(native,REFERENCES[arm],seed)
    else:
        model,meta = trained(native,arm,seed)
        if action=="last" and meta["selected"]==meta["steps"]:
            print(seed,arm,action,"reuses the scored selected checkpoint",flush=True)
            return
        digest = restore(model,seed,arm,action)
    paths_to_write = (part_path(seed,arm,action),R/f"{TAG}_{seed}_{arm}_{action}_change.csv.gz")
    if all(p.is_file() for p in paths_to_write):
        old = [pd.read_csv(p) for p in paths_to_write]
        if all(len(d)==n and "batch_size" in d and d.batch_size.eq(BATCH).all() and d.weight_sha256.eq(digest).all()
               for d,n in zip(old,(144,936))):
            print(seed,arm,action,"reuses verified rollout rows",flush=True)
            return
    outputs,motions = rollout_rows(native,dev,model)
    for path,rows in zip(paths_to_write,(outputs,motions)):
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        pd.DataFrame(rows).assign(weight_sha256=digest,batch_size=BATCH).to_csv(tmp,index=False,compression="gzip")
        tmp.replace(path)
    print(seed,arm,action,len(outputs),len(motions),flush=True)


@torch.inference_mode()
def rollout_rows(native,dev,model,inspect=None):
    stages = []
    outputs = []
    motions = []

    def observe(_, args):
        if not stages:
            assert args[0].count_nonzero()==0
        stages.append(int(args[1][0]))

    hook = native.net.net.register_forward_pre_hook(observe)
    try:
        for batch in groups(dev.cases(400,"dev"),BATCH):
            seq = dev.load(batch,400)
            h = seq[:,:,:20].contiguous()
            ctx = model.prepare(h)
            errors = []
            old = None
            keys = [dict(file=case["file"],condition=case["re"],origin=case["start"]) for case in batch]
            for t in range(0,400,20):
                stages.clear()
                h, raw = release(model,native,ctx,h,t)
                assert stages==[99,66,33,0] and h.isfinite().all()
                y = seq[:,:,20+t:40+t]
                if inspect is not None:
                    inspect(keys,t,h,y)
                errors.append(h-y)
                estimated = h-raw
                target = y-raw
                differences = [("within",estimated[:,:,4:]-estimated[:,:,:-4],
                                target[:,:,4:]-target[:,:,:-4])]
                if old is not None:
                    a,b = old
                    differences.append(("between",estimated[:,:,:5].mean(2)-a[:,:,-5:].mean(2),
                                        target[:,:,:5].mean(2)-b[:,:,-5:].mean(2)))
                for kind,p,q in differences:
                    shape = tuple(range(1,p.ndim))
                    pairs = torch.stack(((p-q).square().mean(shape),q.square().mean(shape)),1).tolist()
                    motions.extend(dict(**key,t=t,kind=kind,mse=mse,energy=energy)
                                   for key,(mse,energy) in zip(keys,pairs))
                old = (estimated,target)
            for i,key in enumerate(keys):
                for lo,hi in PERIODS:
                    c = components([e[i:i+1] for e in errors[(lo-1)//20:hi//20]])
                    outputs.append(dict(**key,lo=lo,hi=hi,**c))
    finally:
        hook.remove()
    return outputs,motions


def summarize(seeds):
    scores,stats,budget,changes = [],[],[],[]
    for seed in seeds:
        tables = {}
        for arm in ARMS:
            _, meta = trained(None,arm,seed)
            budget.append(meta)
            options = ACTIONS if arm=="coupled" else ("normal","last")
            for action in options:
                evaluated = "normal" if action=="last" and meta["selected"]==meta["steps"] else action
                path = part_path(seed,arm,evaluated)
                if not path.exists() and action!="normal":
                    continue
                table = pd.read_csv(path)
                expected = sha(paths(seed,arm)[1 if evaluated=="last" else 0])
                assert len(table)==144 and table.batch_size.eq(BATCH).all() and table.weight_sha256.eq(expected).all()
                label = arm if action=="normal" else f"{arm}_{action}"
                tables[label] = table
                d = pd.read_csv(R/f"{TAG}_{seed}_{arm}_{evaluated}_change.csv.gz")
                assert len(d)==936 and d.batch_size.eq(BATCH).all() and d.weight_sha256.eq(expected).all()
                for (kind,lo,hi) in ((k,lo,hi) for k in ("within","between") for lo,hi in PERIODS if lo>1):
                    z = d[d.kind.eq(kind)&d.t.ge(lo-1)&d.t.lt(hi)]
                    pooled = z.groupby(["condition","file"])[["mse","energy"]].mean().groupby(level=0).mean()
                    for re,x in [("equal_Re",pooled.mean()),*pooled.iterrows()]:
                        changes.append(dict(seed=seed,arm=label,kind=kind,lo=lo,hi=hi,condition=re,
                                            explained_pct=100*(1-x.mse/x.energy),mse=x.mse,energy=x.energy))
        for label,base in REFERENCES.items():
            table = pd.read_csv(part_path(seed,label,"normal"))
            assert len(table)==144 and table.batch_size.eq(BATCH).all()
            assert table.weight_sha256.eq(load(None,base,seed)[1]).all()
            tables[label] = table
        all_arms = pd.concat([d.assign(arm=k) for k,d in tables.items()],ignore_index=True)
        fields = ["mse","within","constant","evolving"]
        for (arm,lo,hi),d in all_arms.groupby(["arm","lo","hi"]):
            re = d.groupby(["condition","file"])[fields].mean().groupby(level=0).mean()
            for k,v in [("equal_Re",re.mean()),*re.iterrows()]:
                stats.append(dict(seed=seed,arm=arm,lo=lo,hi=hi,condition=k,**v.to_dict()))
        comparisons = [("coupled",control) for control in tables if control!="coupled" and not control.endswith("_last")]
        comparisons += [(arm,"simple") for arm in ("separate","reversed","framewise")]
        comparisons += [("coupled_last",control) for control in tables if control.endswith("_last") and control!="coupled_last"]
        for candidate,control in comparisons:
            d = tables[candidate].merge(tables[control],on=KEYS,suffixes=("","_control"),validate="one_to_one")
            for (lo,hi),part in d.groupby(["lo","hi"]):
                scores.append(part.assign(seed=seed,candidate=candidate,control=control,lo=lo,hi=hi))
    df = pd.DataFrame(budget)
    assert df.groupby("seed").sample_calls.nunique().eq(1).all()
    assert df.groupby("seed").schedule.nunique().eq(1).all()
    assert df.query("arm!='simple'").parameters.nunique()==1
    df.to_csv(R/f"{TAG}_budget.csv",index=False)
    pd.DataFrame(stats).to_csv(R/f"{TAG}_summary.csv",index=False)
    pd.DataFrame(changes).to_csv(R/f"{TAG}_changes.csv",index=False)
    assembled = pd.concat(scores,ignore_index=True)
    result = []
    for key,d in assembled.groupby(["candidate","control","lo","hi"]):
        for seed in [*sorted(d.seed.unique()),"combined"]:
            section = d if seed=="combined" else d[d.seed.eq(seed)]
            files = section.groupby(["condition","file"])[["mse","mse_control","within","within_control"]].mean()
            base = files.assign(candidate=-files.mse,control=-files.mse_control,field_energy=files.mse_control)
            summary = gain_difference(base,"candidate","control")
            z = files.groupby(level=0).mean().mean()
            result.append(dict(zip(("candidate","control","lo","hi"),key),seed=seed,
                               within_pp=100*(z.within_control-z.within)/z.mse_control,**summary))
    q = pd.DataFrame(result)
    q.to_csv(R/f"{TAG}_paired.csv",index=False)
    print(q.query('seed=="combined" and lo==21 and hi==200').round(5).to_string(index=False),flush=True)


@torch.inference_mode()
def timing(native,dev,seed):
    active = {}
    for arm in ("coupled","separate","framewise","simple"):
        model,meta = trained(native,arm,seed)
        active[arm] = (model,meta["weight_sha256"],paths(seed,arm)[0].stat().st_size)
    active["parent"] = load(native,"independent",seed)
    x = dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    out = timing_rows(native,seed,active,x)
    out.to_csv(R/f"{TAG}_{seed}_runtime.csv",index=False)
    print(out.groupby("arm").median(numeric_only=True).round(5).to_string(),flush=True)


@torch.inference_mode()
def timing_rows(native,seed,active,x):
    def rollout(arm):
        model = active[arm][0]
        ctx = model.prepare(x)
        h = x
        for t in range(0,200,20):
            h,_ = release(model,native,ctx,h,t)
        return h

    order = list(active)
    for a in order:
        for _ in range(3):
            rollout(a)
    rows = []
    for repeat in range(15):
        i = repeat%len(order)
        for arm in order[i:]+order[:i]:
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            x_end = rollout(arm)
            end.record()
            end.synchronize()
            net,digest,size = active[arm]
            params = sum(v.numel() for v in net.parameters())
            rows.append(dict(seed=seed,arm=arm,repeat=repeat,h200_ms=start.elapsed_time(end),
                             extra_peak_mib=(torch.cuda.max_memory_allocated()-initial)/2**20,
                             params=params,parameter_bytes=4*params,checkpoint_bytes=size,weight_sha256=digest,
                             device=torch.cuda.get_device_name()))
            del x_end
    return pd.DataFrame(rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("score","summary","runtime"))
    p.add_argument("--seeds",nargs="+",type=int,default=(42,))
    p.add_argument("--arms",nargs="+",choices=(*ARMS,*REFERENCES),default=(*ARMS,*REFERENCES))
    p.add_argument("--fixed-and-intervene",action="store_true")
    a = p.parse_args()
    if a.task=="summary":
        summarize(a.seeds)
        raise SystemExit
    native = Native()
    dev = Episodes("dipred","dev")
    for seed in a.seeds:
        if a.task=="runtime":
            timing(native,dev,seed)
            continue
        for arm in a.arms:
            options = ("normal",)
            if a.fixed_and_intervene and arm not in REFERENCES:
                options = ACTIONS if arm=="coupled" else ("normal","last")
            for action in options:
                score(native,dev,seed,arm,action)
