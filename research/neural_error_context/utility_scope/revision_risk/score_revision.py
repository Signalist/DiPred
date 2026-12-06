"""Compare full-window physical corrections and held revision utility."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_revision import SCREEN, SPECIAL_KEYS, restore, targets
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool
from physical_metrics import rows as physical_rows
from readout_data import VALID
from revision_data import HERE, REFS, load_roles
from revision_model import ANCHORS, ARMS
from revision_refs import ISSUED_REFS, compare_simple
from score_calibrator import METRICS, REFS as PRIOR_REFS
from score_directions import IDS, PRIOR


PRECEDENT = HERE.parent / "observed_error_types" / "screen" / "physical_leads.csv.gz"
GROUP = ["seed","anchor","role","domain","file","rate","arm"]
DISPLAY = dict(native="Native DiPred",fixed="Frozen anchor",point="Ordinary point MSE",
               aligned_revision="Real revision utility",donor_revision="Donor revision",same_issue="Same-issue risk")


@torch.inference_mode()
def evaluate(pool, table, models, seed, issued=False):
    rows = []
    keys = SPECIAL_KEYS if issued else ("x","h","combo","native","y")
    for j in range(0,len(table),12):
        k = slice(j,j+12)
        x,h,c,q,y = (pool[name][k] for name in keys)
        ids = [dict(r,seed=seed) for r in table.iloc[k].to_dict("records")]
        bases = dict(zip(ANCHORS,(h,c)))
        for a,v in bases.items():
            tags = [dict(r,anchor=a) for r in ids]
            rows.extend(physical_rows(tags,"fixed",v,y,v))
            if issued:
                for b in ISSUED_REFS:
                    rows.extend(physical_rows(tags,b,pool[b][k],y,v))
        for name,net in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result,_,_ = net(x,h,c,q)
            for a,v in bases.items():
                tags = [dict(r,anchor=a) for r in ids]
                rows.extend(physical_rows(tags,name,result[a],y,v))
    return pd.DataFrame(rows)


def canonical_references(raw, seed):
    wanted = [*IDS,"lead"]
    key = [*wanted,"anchor"]
    earlier = pd.read_csv(PRECEDENT,low_memory=False)
    comparison = raw[raw.arm.eq("fixed")].merge(earlier[earlier.arm.eq("fixed")][key+["mse"]],
                                               on=key,validate="one_to_one")
    assert len(comparison)==14880
    assert ((comparison.mse_x-comparison.mse_y).abs()<=1e-9+1e-7*comparison.mse_y).all()
    previous = earlier[earlier.arm.eq("aligned")].assign(arm="observed_error_type",seed=seed)
    classic = pd.read_csv(PRIOR,low_memory=False)
    classic = classic[classic.arm.isin(PRIOR_REFS)&classic.seed.eq(42)]
    tags = raw[raw.arm.eq("fixed")][key]
    replica = tags.merge(classic.drop(columns="seed"),on=wanted,validate="many_to_many").assign(seed=seed)
    return pd.concat((raw,previous,replica),ignore_index=True)


def report(data, dest):
    keys = [*IDS, "seed","anchor","arm","lead"]
    assert not data.duplicated(keys).any()
    assert data.groupby(keys[:-1]).lead.nunique().eq(20).all()
    data.to_csv(dest/"physical_leads.csv.gz",index=False)
    fields = ["mse","mean_field","dynamic","lag1","lag4","energy","dot","fluctuation","fluct_corr"]
    cells = data.groupby(GROUP)[fields].mean()
    for key, mask in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        cells[key] = data[mask].groupby(GROUP).mse.mean()
    files = cells.reset_index()
    files.to_csv(dest/"files.csv.gz",index=False)
    absolute = files.groupby(["seed","anchor","role","domain","file","arm"])[[*METRICS,"energy","dot","fluctuation","fluct_corr"]].mean()
    absolute.groupby(level=["seed","anchor","domain","arm"]).mean().to_csv(dest/"absolute.csv")
    curves = data.groupby([*GROUP,"lead"]).mse.mean()
    curves = curves.groupby(level=["seed","anchor","domain","rate","arm","lead"]).mean().reset_index()
    curves.to_csv(dest/"curves.csv",index=False)
    for (seed,a,d,r),z in curves.groupby(["seed","anchor","domain","rate"]):
        if d not in ("source","numerical_cylinder"):
            continue
        shown = z[z.arm.isin(DISPLAY)].pivot(index="lead",columns="arm",values="mse")
        render(shown,DISPLAY,dest/f"{a}_{d}_r{r}_{seed}")
    pairs = []
    for (seed,anchor),part in files.groupby(["seed","anchor"]):
        for cohort,frame in [("all_domains",part),*part.groupby("domain")]:
            for arm in ARMS:
                for ref in sorted(set(frame.arm)-{arm}):
                    for score in (METRICS if arm=="aligned_revision" else ("mse","dynamic","lag1","late5")):
                        result = paired(frame[frame.arm.isin((arm,ref))],score,"arm",arm,ref)
                        if result:
                            pairs.append(dict(seed=seed,anchor=anchor,cohort=cohort,arm=arm,reference=ref,
                                              metric=score,**result))
    pd.DataFrame(pairs).to_csv(dest/"paired.csv",index=False)


@torch.inference_mode()
def auxiliary(pool, table, models, out):
    scale = models["aligned_revision"].scale
    ids, meta, states, _ = targets(pool,table,scale)
    records = []
    for j in range(0,len(ids),8):
        sl = slice(j,j+8)
        x,h,c,q,_ = [pool[k][ids[sl]] for k in SPECIAL_KEYS]
        target = states["aligned_revision"][sl].squeeze(1)
        keep = states["mask"][sl]
        ids_here = meta.iloc[sl].to_dict("records")
        for name,net in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                _,state,_ = net(x,h,c,q)
            s = state["ordinary"].squeeze(1)
            methods = [(name,s)]
            if name=="point":
                methods.append(("zero",torch.zeros_like(s)))
            for m,estimate in methods:
                mse = (estimate-target).square().mean((-2,-1))
                sign = ((estimate>0)==(target>0)).float().mean((-2,-1))
                energy = target.square().mean((-2,-1))
                batch = torch.stack((mse,sign,energy),-1).tolist()
                for info,outward,mask in zip(ids_here,batch,keep.tolist()):
                    records.extend(dict(info,arm=m,lead=t,mse=v,sign_accuracy=k,target_energy=e)
                                   for t,((v,k,e),allowed) in enumerate(zip(outward,mask),1) if allowed)
    trace = pd.DataFrame(records)
    assert len(trace)==3220
    trace.to_csv(out/"auxiliary_leads.csv.gz",index=False)
    return trace


def main(a):
    device()
    native_defaults()
    fitted = {k:restore(a.output,a.seed,k) for k in ARMS}
    models = {k:v[0] for k,v in fitted.items()}
    for label in ("canonical","staggered"):
        out = a.output/label
        out.mkdir(exist_ok=True)
        if label=="canonical":
            pool,index,identity = load_pool(VALID)
            assert len(index)==372
            data = canonical_references(evaluate(pool,index,models,a.seed),a.seed)
            auxiliary_records = 0
        else:
            pool,index,identity = load_roles(("source_selection","sim_validation"),("x","y",*REFS))
            assert len(index)==69
            compare_simple(pool)
            data = evaluate(pool,index,models,a.seed,issued=True)
            auxiliary_records = len(auxiliary(pool,index,models,out))
        report(data,out)
        (out/"score.json").write_text(json.dumps(dict(
            code=digest(Path(__file__)),seeds=[a.seed],physical_rows=len(data),auxiliary_rows=auxiliary_records,
            data=identity,original_files=index.groupby(["role","domain","file"]).ngroups,
            model_weights={k:v[1]["weights"] for k,v in fitted.items()},new_denoises=0,
            independent_confirmation_opened=0,
        ),indent=2)+"\n")
        print(label,len(index),"real complete windows,",len(data),"physical results",flush=True)
        del pool,data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    main(p.parse_args())
