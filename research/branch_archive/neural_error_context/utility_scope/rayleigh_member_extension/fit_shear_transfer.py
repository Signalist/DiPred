"""Substitute locked shear source windows for one matched numerical slot."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import SEEDS, SIGNED
from crossed_native import fields_for
from episode_data import Support
from fit_dynamic import setup
from fit_members import HERE, STAGES, STATE, source_bank
from fit_phase import GZIP, output_rows, save, training, trusted
from fit_regime_coverage import load_source_model
from history_basis import XOnlyCenter
from kinematics_data import digest
from phase_corrector import predict
from replay_transfer import transfer_data
from shear_source_preflight import OUT as LOCK
from strict_motion import motion_only

OUT = HERE/"shear_source_transfer"
HISTORY = "history_only"
HIST_QUERY = "ridge_history_query"


def banks():
    lock = trusted(LOCK,"manifest.csv.gz")
    manifest = pd.read_csv(LOCK/"manifest.csv.gz")
    _,old,base,held,settings,identity = source_bank()
    assert lock["historical_training_only"] and lock["new_confirmation_opened"]==0
    assert lock["data"]==identity
    raw,fields,issue = transfer_data("train","shear_flow",XOnlyCenter(),Support())
    assert lock["shear"]==issue and set(fields)==set(base)
    keys = ["input_sha256","target_sha256","file","member","origin","rate"]
    assert not raw.duplicated(keys).any()
    i = raw.reset_index(names="raw_index")[keys+["raw_index"]]
    rows = manifest.merge(i,on=keys,how="left",validate="one_to_one",sort=False)
    assert rows.raw_index.notna().all() and len(rows)==76 and rows.file.nunique()==8
    data = {k:v[rows.raw_index.to_numpy()] for k,v in fields.items()}
    assert all(set(rows.file).isdisjoint(r.file) for r,_ in [(old,base),*held])
    for field in keys[:2]:
        assert all(set(rows[field]).isdisjoint(r[field]) for r,_ in [(old,base),*held])
    source_risk = (data["y"]-data[settings["anchor"]]).square().mean((1,2,3,4)).numpy()
    weights = dict(settings["fixed_risk"])
    weights["shear_flow"] = float(rows.assign(mse=source_risk).groupby("file").mse.mean().mean())
    src = pd.concat((old,manifest),ignore_index=True)
    values = {k:torch.cat((v,data[k]),dim=0) for k,v in base.items()}
    return len(old),src,values,held,settings["anchor"],weights,identity


def draws(previous,rows,base_size,seed):
    trusted(previous,"draws.csv.gz")
    q = pd.read_csv(previous/"draws.csv.gz").query('design=="expanded_full"')
    old = q.source_index.to_numpy().reshape(STAGES[-1],8)
    assert old.max()<base_size
    rng = np.random.default_rng(seed+63742)
    new = rows.iloc[base_size:]
    by_case = {(int(o),f):rng.permutation(p.index) for (o,f),p in new.groupby(["origin","file"])}
    origins = {o:rng.permutation(p.file.unique()) for o,p in new.groupby("origin")}
    visits = dict.fromkeys(origins,0)
    changed = old.copy()
    log = []
    domain,panel,origin,rate = (rows[k].to_numpy() for k in ("domain","panel","origin","rate"))
    for step,choices in enumerate(old):
        permitted = (domain[choices]=="rayleigh_benard") & (panel[choices]=="canonical")
        permitted &= np.isin(origin[choices],list(origins)) & (rate[choices]==1)
        slots = np.flatnonzero(permitted)
        if len(slots)==0:
            continue
        j = rng.choice(slots)
        o = int(origin[choices[j]])
        ix = visits[o]
        files = origins[o]
        f = files[ix%len(files)]
        candidates = by_case[o,f]
        repl = candidates[(ix//len(files))%len(candidates)]
        visits[o] = ix+1
        changed[step,j] = repl
        log.append(dict(step=step+1,slot=j,origin=o,rate=1,old_index=choices[j],new_index=repl,
                        old_file=rows.file.iloc[choices[j]],new_file=f,new_member=rows.member.iloc[repl]))
    different = changed!=old
    assert different.sum()==len(log) and different.sum(axis=1).max()==1
    assert np.equal(changed[domain[old]=="source"],old[domain[old]=="source"]).all()
    assert np.array_equal(origin[changed],origin[old]) and np.array_equal(rate[changed],rate[old])
    assert len(set(changed[different]))==len(new)
    assert all(len(set(rows.file.iloc[v]))==8 for v in changed)
    full = q.assign(old_source_index=old.flatten(),source_index=changed.flatten(),substituted=different.flatten())
    return changed,full,pd.DataFrame(log)


def features(arm,fields,rows,anchor):
    if arm==HISTORY:
        return fields_for(fields,rows,"strict_history","strict_history"),SIGNED
    if arm==HIST_QUERY:
        return fields_for(fields,rows,anchor,"strict_history"),SIGNED
    return motion_only(fields,rows,anchor),arm


def fit(seed,arms):
    base_size,src,fields,held,anchor,weights,identity = banks()
    previous = HERE/f"fits_{seed}"
    draw,raw_draw,audit = draws(previous,src,base_size,seed)
    out = OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    raw_draw.to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    audit.to_csv(out/"substitutions.csv",index=False)
    definition = out/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"SHEAR_NEXT.md"),data=identity,seed=seed,
                          manifest=digest(LOCK/"receipt.json"),previous=digest(previous/"receipt.json"),anchor=anchor,
                          draws=digest(out/"draws.csv.gz"),loss_scale=weights,origin_and_rate_matched=True,
                          new_native_denoises=0,new_confirmation_opened=0))
    y = fields["y"].cuda()
    scale = y.new_tensor([weights[k] for k in src.domain])
    for name in arms:
        train,arm = features(name,fields,src,anchor)
        eval_packs = [(r,v,features(name,v,r,anchor)[0]) for r,v in held]
        folder = out/name
        training(folder,train,y,scale,draw,arm,seed,digest(definition),STAGES)
        raw = []
        for stage in STAGES:
            net = load_source_model(folder,train.shared.shape[1],stage)
            for rows,bank,pack in eval_packs:
                outpoint = predict(net,pack,arm).cpu()
                output_rows(raw,rows,name,stage,seed,outpoint,bank["y"],bank[anchor])
        f = out/f"{name}_physical_leads.csv.gz"
        pd.DataFrame(raw).to_csv(f,index=False,compression=GZIP)
        print(seed,name,len(draw),len(audit),flush=True)
    released = {k:digest(out/k/"receipt.json") for k in (*STATE,HISTORY,HIST_QUERY) if (out/k/"receipt.json").is_file()}
    save(out,definition=digest(definition),fits=released,training_steps_per_arm=len(draw),source_replacements=len(audit),
         updates=len(draw)*len(released),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p.add_argument("--arms",nargs="+",choices=(*STATE,HISTORY,HIST_QUERY),default=list(STATE))
    a = p.parse_args()
    setup()
    fit(a.seed,a.arms)
