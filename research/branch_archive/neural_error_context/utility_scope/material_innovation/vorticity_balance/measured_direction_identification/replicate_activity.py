"""Replicate the activity-coordinate signal with signed, absolute and mispaired ablations."""

from pathlib import Path

import pandas as pd
from PIL import Image
import torch

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from build_direct_oof import data_source, fold_data
import fit_measured_activity as first
from fit_measured_scope import OUT as BASE, SEEDS, STEPS, with_columns
from fit_signed_state import inputs, readouts, schedule
from measured_activity import adapt, predict, reference
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"activity_replicated"
CORE = ("scale_signed","scale_motion")
EXTRA = ("scale_absolute","scale_mispaired")
ARMS = (*CORE,*EXTRA)
NAMES = {"scale_signed":"Activity coordinates, signed","scale_motion":"Activity coordinates, motion",
         "scale_mispaired":"Activity coordinates, mispaired","expanded_motion":"Physical coordinates, motion",
         "expanded_signed":"Physical coordinates, signed","native":"Native DiPred","simple_refit":"SimpleRes",
         "measured_mean":"Frozen measured point"}


def transform(p, scale, name):
    rates = torch.as_tensor(p["rows"].rate.to_numpy(),device=scale.device)
    if name not in EXTRA:
        return adapt(p,rates,scale,name)
    a,e,q,d = p["features"]
    errors = e.abs() if name=="scale_absolute" else e.roll(4,dims=(2,))
    return adapt(dict(p,features=(a,errors,q,d)),rates,scale,"scale_signed")


def run():
    data, groups, identity = data_source()
    old = checked(first.OUT,"physical_leads.csv.gz")
    old_core = old[old.arm.isin(CORE)]
    for seed in SEEDS:
        prior = BASE/str(seed)
        baseline = read_json(prior/"receipt.json")
        out = OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        lock = out/"definition.json"
        arms = EXTRA if seed==first.SEED else ARMS
        notes = dict(code=sha_file(__file__),trainer=sha_file(first.__file__),
                     protocol=sha_file(ROOT/"REPLICATE_PROTOCOL.md"),source=identity,
                     source_base=sha_file(prior/"receipt.json"),first=sha_file(first.OUT/"receipt.json"),
                     modes=list(arms),seed=seed,steps=list(STEPS))
        if not lock.exists():
            write(lock,notes)
        assert read_json(lock)==notes
        rows, refs = [], {}
        for fold,held in enumerate(groups):
            fit, panel, valid, ids, scope = fold_data(data,held,fold)
            factor = reference(fit)
            expected = checked(first.OUT,"fit_activity.csv").set_index("fold").loc[fold,["fast","slow"]].tolist()
            torch.testing.assert_close(factor,factor.new_tensor(expected))
            archived = prior/f"{fold}/expanded_signed"
            order = schedule(fit,list(range(len(fit["rows"]))),seed+fold)
            assert sha_file(archived/"receipt.json")==baseline["fits"][f"{fold}/expanded_signed"]
            assert read_json(archived/"order.json")==order
            labels = inputs(panel,ids)
            for arm in arms:
                donor, legal = transform(fit,factor,arm), transform(valid,factor,arm)
                name = f"{fold}/{arm}"
                branch = out/name
                first.train(donor,order,branch,sha_file(lock),seed=seed)
                refs[name] = sha_file(branch/"receipt.json")
                for step in STEPS:
                    p = predict(first.restore(branch,step),legal)
                    rows.extend(dict(r,scope=scope) for r in readouts(labels,p,arm,step,seed,"measured",fold))
                print(seed,fold,arm,"completed activity replication",flush=True)
        q = with_columns(pd.DataFrame(rows))
        if seed==first.SEED:
            q = pd.concat((q,old_core),ignore_index=True)
        keys = ["scope","file","boundary","rate","seed","arm","checkpoint"]
        assert not q.duplicated(keys+["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
        scores = out/"physical_leads.csv.gz"
        q.to_csv(scores,index=False,compression=GZIP)
        write(out/"receipt.json",dict(definition=sha_file(lock),fits=refs,updates=len(refs)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={scores.name:sha_file(scores)}))


def score():
    built = [OUT/str(seed) for seed in SEEDS]
    old = [BASE/str(seed) for seed in SEEDS]
    f = pd.concat([checked(v,"physical_leads.csv.gz") for v in (*built,*old)],ignore_index=True)
    refs = ("measured_mean","native","simple_refit","source_oof_simplex","expanded_signed","expanded_blank",
            "expanded_motion","expanded_mispaired")
    pairs = [("scale_signed",r) for r in (*ARMS[1:],*refs)]
    pairs.extend((a,"expanded_motion") for a in ARMS[1:])
    dest = OUT/"score"
    dest.mkdir(exist_ok=True)
    table = fit_scores(f,pairs,STEPS)
    table.to_csv(dest/"paired.csv",index=False)
    by_seed = [fit_scores(p,pairs,STEPS).assign(seed=s) for s,p in f.groupby("seed")]
    pd.concat(by_seed,ignore_index=True).to_csv(dest/"by_seed.csv",index=False)
    observed = f[f.arm.isin(NAMES) & f.checkpoint.isin((0,STEPS[-1]))]
    curves = []
    for (scope,rate),p in observed.groupby(["scope","rate"]):
        q = p.groupby(["file","lead","arm"]).mse.mean().groupby(level=["lead","arm"]).mean().unstack("arm")
        assert q.index.tolist()==list(range(1,21))
        render(q,NAMES,dest/f"{scope}_{rate}")
        curves.append(q.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    pictures = list(dest.glob("*.png"))
    assert len(pictures)==8 and all(Image.open(p).size==(1500,600) for p in pictures)
    write(dest/"receipt.json",dict(code=sha_file(__file__),new_native_denoises=0,new_confirmation_opened=0,
          fits={p.name:sha_file(p/"receipt.json") for p in built},
          references={p.name:sha_file(p/"receipt.json") for p in old},
          products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    print(table.query("arm=='scale_signed'&view=='full'&rate==0&checkpoint==480&metric=='mse'")[
        ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    run()
    score()
