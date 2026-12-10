"""Fit matched residual heads after adding new source initial conditions."""

from prepare_members import HERE, OUT as CACHE

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import MOTION, SEEDS, SIGNED, load_groups
from fit_crossfit import POINT, STRICT, thaw
from fit_dynamic import setup
from fit_parity import ROOT as PARITY_ROOT, parity_pack, replay_model
from fit_phase import GZIP, output_rows, save, training, trusted
from fit_regime_coverage import BLEND_PARTS, REFERENCES, coarse_blend, load_source_model, moments, predict_blend
from kinematics_data import digest
from phase_corrector import predict
from strict_motion import motion_only

STAGES = (240,480)
TRAINED = ("new_120","union_240","expanded_full")
STATE = (SIGNED,MOTION)
PARITY = PARITY_ROOT/"parity"/"odd_aligned"
OLD_DOSE = HERE.parent/"rayleigh_source_coverage"


def source_bank():
    registered = trusted(CACHE,"velocity_bank.pt")
    assert registered["source_only"] and registered["new_confirmation_opened"]==0
    assert registered["new_native_denoises"]==480
    new = pd.read_csv(CACHE/"windows.csv.gz")
    extension = torch.load(CACHE/"velocity_bank.pt",map_location="cpu",weights_only=True)
    (old,values),held,fixed,identity = load_groups(with_shear=True)
    assert set(extension)==set(values)
    assert all(len(v)==len(new) for v in extension.values())
    assert set(new.input_sha256).isdisjoint(old.input_sha256)
    assert set(new.target_sha256).isdisjoint(old.target_sha256)
    assert set(new.file)==set(old[old.domain.eq("rayleigh_benard")].file)
    assert new.groupby(["file","origin"]).physical_horizon.nunique().eq(1).all()
    data = {k:torch.cat((v,extension[k]),dim=0) for k,v in values.items()}
    return old,pd.concat((old,new),ignore_index=True),data,held,fixed,identity


def old_schedule(folder):
    trusted(folder,"draws.csv.gz")
    q = pd.read_csv(folder/"draws.csv.gz")
    assert len(q)==STAGES[-1]*8
    return q.source_index.to_numpy().reshape(-1,8)


def schedules(old,combined,seed):
    new = combined.iloc[len(old):]
    pairs = {k:g.index.to_numpy() for k,g in new.groupby(["file","origin"])}
    assert len(pairs)==40 and all(len(x)==3 for x in pairs.values())
    rng = np.random.default_rng(seed+249016)
    order = {k:rng.permutation(q) for k,q in pairs.items()}
    dose = old_schedule(OLD_DOSE/f"dose_120_{seed}")
    released = old_schedule(POINT/str(seed))
    assert len(np.unique(dose[:,4:]))==120
    names,origins,panels,domains = (old[k].to_numpy() for k in ("file","origin","panel","domain"))
    context = {}
    new_only,union = dose.copy(),dose.copy()
    for i,j in np.ndindex(dose.shape):
        if j<4:
            continue
        k = (names[dose[i,j]],origins[dose[i,j]])
        n = context.get(k,0)
        alt = order[k][n%3]
        new_only[i,j] = alt
        if n%2:
            union[i,j] = alt
        context[k] = n+1
    alternate = released.copy()
    context = {}
    for i,j in np.ndindex(released.shape):
        source = released[i,j]
        if not (domains[source]=="rayleigh_benard" and panels[source]=="canonical"):
            continue
        k = (names[source],origins[source])
        n = context.get(k,0)
        if n%2:
            alternate[i,j] = order[k][n//2%3]
        context[k] = n+1
    assert (new_only[:,:4]==dose[:,:4]).all() and (union[:,:4]==dose[:,:4]).all()
    assert len(np.unique(new_only[:,4:]))==120 and len(np.unique(union[:,4:]))==240
    tests = {"new_120":new_only,"union_240":union,"expanded_full":alternate,"old_full":released}
    for name,draw in tests.items():
        prior = released if name.endswith("full") else dose
        check = combined.iloc[draw.flatten()]
        ref = old.iloc[prior.flatten()]
        assert np.array_equal(check[["file","origin","panel","domain"]],ref[["file","origin","panel","domain"]])
        if name.endswith("full"):
            keep = ((domains[prior]!="rayleigh_benard") | (panels[prior]!="canonical"))
            assert np.array_equal(prior[keep],draw[keep])
        assert all(len(set(old.file.iloc[v]))==8 for v in prior)
    return tests


def archive_head(seed,arm,pack,stage):
    parent = POINT/str(seed)/SIGNED if arm==SIGNED else STRICT/str(seed)/"trained"
    return thaw(parent,pack,stage=stage)


def run(seed):
    old,src,fields,held,fixed,identity = source_bank()
    out = HERE/f"fits_{seed}"
    out.mkdir(exist_ok=True)
    all_draws = schedules(old,src,seed)
    rows = []
    for tag,draw in all_draws.items():
        rows.append(pd.DataFrame(draw).stack().reset_index(name="source_index").assign(design=tag))
    pd.concat(rows,ignore_index=True).to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    anchor = fixed["anchor"]
    p = motion_only(fields,src,anchor)
    y = fields["y"].cuda()
    w = y.new_tensor([fixed["fixed_risk"][d] for d in src.domain])
    g,b = moments(fields,anchor,w)
    checkpoints = out/"definition.json"
    write(checkpoints,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),
        data=identity,source=digest(CACHE/"receipt.json"),draws=digest(out/"draws.csv.gz"),
        archived_draws=digest(POINT/str(seed)/"draws.csv.gz"),seed=seed,anchor=anchor,steps=list(STAGES)))
    raw,old_points,coefficients,receipts = [],[],[],{}
    cache = [(r,v,motion_only(v,r,anchor)) for r,v in held]
    for rows,bank,pack in cache:
        old_odd,_ = replay_model(PARITY,parity_pack(rows,bank,anchor),"odd_aligned",480)
        references = {k:bank[k] for k in REFERENCES}
        references.update(frozen_point=bank[anchor],prior_odd=old_odd)
        for name,value in references.items():
            output_rows(old_points,rows,name,0,seed,value,bank["y"],bank[anchor])
    for tag,draw in all_draws.items():
        if tag in TRAINED:
            branch = out/tag
            branch.mkdir(exist_ok=True)
        for arm in STATE:
            if tag in TRAINED:
                folder = branch/arm
                training(folder,p,y,w,draw,arm,seed,digest(checkpoints),STAGES)
                receipts[f"{tag}/{arm}"] = digest(folder/"receipt.json")
                print(f"{seed} {tag}/{arm}: {len(draw)} updates",flush=True)
            for ck in STAGES:
                net = (load_source_model(folder,p.shared.shape[1],ck) if tag in TRAINED else archive_head(seed,arm,p,ck))
                for rows,bank,pack in cache:
                    value = predict(net,pack,arm).cpu()
                    output_rows(raw,rows.assign(experiment="member_extension",side=tag),arm,ck,seed,value,bank["y"],bank[anchor])
        for ck in STAGES:
            q = coarse_blend(g,b,draw,ck)
            coefficients.append(dict(design=tag,checkpoint=ck,**dict(zip(BLEND_PARTS,q))))
            for rows,bank,pack in cache:
                value = predict_blend(bank,anchor,q)
                output_rows(raw,rows.assign(experiment="member_extension",side=tag),"batch_blend",ck,seed,value,bank["y"],bank[anchor])
    pd.DataFrame(old_points).to_csv(out/"references.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(raw).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coefficients).to_csv(out/"coefficients.csv",index=False)
    save(out,definition=digest(checkpoints),fits=receipts,source=digest(CACHE/"receipt.json"),
         staged_existing_weights=True,updates=len(TRAINED)*len(STATE)*STAGES[-1],
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--seed",type=int,choices=SEEDS,default=42)
    p = a.parse_args()
    setup()
    run(p.seed)
