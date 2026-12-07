"""Evaluate licensed measured training expansion with capacity-matched support inputs."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from episode_data import Support
from expert_model import simplex_fit
from fit_mixed_native import KEYS, packed
import fit_operator
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts, schedule
from fit_smoother import targets
from issue_measured_source import ISSUE, TARGET
from issue_source_anchors import OUT as ANCHORS
from local_context_operator import CUTS, SCALE, observed_features, pool, query_features
from measured_replay import EXPANDED, PIV, STRONG, cache, observations
from physical_scores import fit_scores
from regime_data import CENTER, HISTORY
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "measured_fit"
SEEDS = (42, 7, 109)
STEPS = (160, 480)
ARMS = {
    "old_matched_signed": ("old", "signed"),
    "new_matched_signed": ("matched", "signed"),
    "expanded_signed": ("wide", "signed"),
    "expanded_absolute": ("wide", "absolute"),
    "expanded_mispaired": ("wide", "mispaired"),
    "expanded_motion": ("wide", "motion"),
    "expanded_blank": ("wide", "blank"),
}
REFERENCE = (STRONG, "measured_zero_mean", "native", CENTER, HISTORY, "simple_refit", "ordinary_ridge",
             "strong_state_history", "empirical", "source_oof_simplex")


def verified(note, key, checksum):
    n = read_json(note)
    file = CACHE/n[key]
    assert sha_file(file) == n[checksum]
    return torch.load(file,map_location="cpu",weights_only=False),sha_file(note)


def load():
    p, provenance = observations()
    old, origin = targets("measured")
    new, extended = cache(EXPANDED,"target.json")
    fresh, training = verified(ISSUE, "cache", "cache_sha256")
    labels, labeled = verified(TARGET, "cache", "cache_sha256")
    assert read_json(TARGET)["issue"] == training
    recenter, after = verified(ANCHORS, "anchor_cache", "anchor_sha256")
    assert read_json(ANCHORS)["identity"]["issuance"]==training
    assert fresh["rows"] == labels["rows"] == recenter["rows"]
    close = PIV/"recenter"/"issue.json"
    archived, recentered = verified(close,"cache","tensor")
    assert p["measured_original"]["rows"].to_dict("records")==archived["rows"]
    for (scope,a), target in zip(p.items(),(old,new["y"])):
        a["y"] = target
    p["source_new"] = dict(x=fresh["x"],refs=fresh["refs"],y=labels["y"],rows=pd.DataFrame(fresh["rows"]))
    assert set(p["source_new"]["rows"].file).isdisjoint(set(archived_row["file"] for archived_row in archived["rows"]) |
                                                        set(p["measured_expanded"]["rows"].file))
    old_anchor = [archived["centres"][str(j)] for j in range(len(FOLDS))]
    added = recenter["anchors"]
    measured = CACHE/read_json(PIV/"known_anchor"/"issue.json")["cache"]
    assert sha_file(measured) == read_json(PIV/"known_anchor"/"issue.json")["tensor"]
    previous = torch.load(measured,map_location="cpu",weights_only=True)["measured_zero_mean"]
    return p, old_anchor, added, previous, dict(observation=provenance, old_labels=origin,
                   expanded_labels=extended, training=training, labeled=labeled, added_anchor=after, old_anchor=recentered)


@torch.no_grad()
def design(raw, choices, helper):
    x = raw["x"].cuda().contiguous()
    p, e = (torch.cat(t) for t in zip(*(observed_features(z, helper) for z in x.split(8))))
    motion = torch.cat([x[:, :, t:t+4] - x[:, :, t-1:t+3] for t in CUTS], dim=2)
    speed = pool(motion) / SCALE
    energy = e.square().mean(dim=2,keepdim=True).sqrt()
    motion_rms = speed.square().mean(dim=2,keepdim=True).sqrt()
    movement = speed * (energy/motion_rms.clamp_min(1e-8))
    active = motion_rms > 1e-8
    assert torch.allclose(energy[active], movement.square().mean(dim=2,keepdim=True).sqrt()[active], atol=3e-5, rtol=2e-4)
    raw["moved"] = movement
    raw["shared"] = (p,e)
    raw["anchors"] = choices


def part(p, ids, fold):
    x = p["x"][ids].cuda().contiguous()
    y = p["y"][ids].cuda()
    strong = p["anchors"][fold][ids].cuda()
    ranks = p["rows"].iloc[ids].reset_index(drop=True)
    rate = torch.as_tensor(ranks.rate.to_numpy(), device=x.device)
    h = p["refs"][HISTORY][ids].cuda()
    b = p["refs"]["native"][ids].cuda()
    q, d = query_features(x, strong[:,0], h, b, rate)
    refs = dict({name:f[ids].cuda() for name,f in p["refs"].items() if name != STRONG},
           **{STRONG:strong[:,0], "measured_zero_mean": strong[:,1]})
    return dict(c=strong[:,0], y=y, rows=ranks, refs=refs, motion=p["moved"][ids],
                features=(*[p["shared"][i][ids] for i in (0,1)],q,d))


def corresponding(older, newer):
    def freq(v):
        return float(Path(v).stem.split("_")[-1])

    left, right = [], []
    for group, older_rows in older.groupby("group"):
        a = sorted(older_rows.file.unique(),key=freq)
        b = sorted(newer[newer.group.eq(group)].file.unique(),key=freq)
        n = min(len(a),len(b))
        assert n > 0
        error, p, q = min((sum(abs(freq(i)-freq(j)) for i,j in zip(s,t)),s,t)
                          for s in combinations(a,n) for t in combinations(b,n))
        left.extend(p)
        right.extend(q)
    return older.index[older.file.isin(left)].tolist(),newer.index[newer.file.isin(right)].tolist()


def format_inputs(p, mode):
    a, e, q, d = p["features"]
    if mode == "absolute":
        e = e.abs()
    elif mode == "mispaired":
        e = e.roll(4,dims=2)
    elif mode == "motion":
        e = p["motion"]
    return dict(p,features=(a,e,q,d))


def combine(old,new):
    out = packed((old,new))
    out["motion"] = torch.cat((old["motion"],new["motion"]))
    out["refs"] = {key:torch.cat((old["refs"][key],new["refs"][key])) for key in old["refs"].keys() & new["refs"].keys()}
    return out


def mix_fit(source):
    """Fit an honest source-only constant simplex at each registered cadence."""
    choices = (STRONG,"measured_zero_mean",CENTER,HISTORY)
    values = torch.stack([source["refs"][a] for a in choices], dim=1)
    residuals = (values - source["y"].unsqueeze(1)).double()
    rates = torch.as_tensor(source["rows"].rate.to_numpy(), device=residuals.device)
    weights = []
    for r in (1,2):
        e = residuals[rates.eq(r)].transpose(0,1).flatten(1)
        cov = (e@e.T)/e.shape[-1]
        weights.append(simplex_fit(cov).float())
    return choices, torch.stack(weights)


def mix_predict(model, part):
    choices, mix = model
    p = torch.stack([part["refs"][a] for a in choices], dim=1)
    index = torch.as_tensor(part["rows"].rate.to_numpy(), device=p.device)-1
    return (p * mix[index,:,None,None,None,None]).sum(1)


def with_columns(frame):
    return frame.assign(first=frame.mse.where(frame.lead.eq(1)), early5=frame.mse.where(frame.lead.le(5)),
                        late5=frame.mse.where(frame.lead.ge(16)))


def run(seeds):
    panels, archived, added, new_zero, identity = load()
    expanded = panels["measured_expanded"]
    alternate = torch.stack((expanded["refs"][STRONG],new_zero),dim=1)
    helper = Support()
    design(panels["measured_original"], archived, helper)
    design(panels["source_new"], added, helper)
    design(expanded,[alternate]*3,helper)
    held_extended=tuple(sorted({int(g) for g in expanded["rows"].group}))
    splits = (*FOLDS, held_extended)
    previous = panels["measured_original"]
    current = panels["source_new"]
    for seed in seeds:
        out = OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        binding = out/"definition.json"
        evidence = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"MEASURED_FIT_PROTOCOL.md"),
                        data=identity, trainer=sha_file(fit_operator.__file__), seed=seed, update_points=list(STEPS),
                        arms={k:list(v) for k,v in ARMS.items()}, all_groups=[list(s) for s in splits])
        if binding.exists():
            assert read_json(binding)==evidence
        else:
            write(binding,evidence)
        pieces, fits, registry, static = [], {}, [], []
        for fold, held in enumerate(splits):
            anchor_fold = fold if fold<len(FOLDS) else 0
            train_old, tested_old = fold_arrays(previous["rows"].to_dict("records"),held)
            train_new, _ = fold_arrays(current["rows"].to_dict("records"),held)
            a,b = corresponding(previous["rows"].iloc[train_old],current["rows"].iloc[train_new])
            old, new = part(previous,a,anchor_fold),part(current,b,anchor_fold)
            assert old["rows"].group.value_counts().to_dict()==new["rows"].group.value_counts().to_dict()
            all_train = combine(part(previous,train_old,anchor_fold),part(current,train_new,anchor_fold))
            donors = {"old":old,"matched":new,"wide":all_train}
            if fold<len(FOLDS):
                actual, ids, scope = previous, tested_old, "measured_original"
            else:
                actual, ids, scope = expanded, list(range(len(expanded["rows"]))), "measured_expanded"
            section = part(actual,ids,anchor_fold)
            assert len(section["rows"])>0
            assert {int(g) for g in section["rows"].group}.isdisjoint(int(g) for g in all_train["rows"].group)
            assert set(section["rows"].file).isdisjoint(set(all_train["rows"].file))
            m = inputs(actual,ids)
            model = mix_fit(all_train)
            for q, mode in enumerate(model[1]):
                static.append(dict(fold=fold,rate=q+1,**{k:float(v) for k,v in zip(model[0],mode)}))
            refs = {k:v for k,v in section["refs"].items() if k in REFERENCE}
            refs["source_oof_simplex"] = mix_predict(model,section)
            for name, field in refs.items():
                pieces.extend(dict(rec,scope=scope) for rec in readouts(m,field,name,0,seed,"measured",fold))
            for kind,p in donors.items():
                registry.append(p["rows"][KEYS].assign(fold=fold,pool=kind))
            draws = {name:schedule(p,list(range(len(p["rows"]))),seed+fold) for name,p in donors.items()}
            for arm,(source,mode) in ARMS.items():
                path=out/str(fold)/arm
                mode_use = "solve_blank" if mode == "blank" else "solve_aligned"
                fit_operator.train_model(format_inputs(donors[source],mode),mode_use,seed,draws[source],
                                         path,sha_file(binding),False)
                fits[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
                target = format_inputs(section,mode)
                for step in STEPS:
                    prediction=predict(restore(path,step),target,list(range(len(target["rows"]))),mode_use)
                    pieces.extend(dict(rec,scope=scope) for rec in readouts(m,prediction,arm,step,seed,"measured",fold))
                print(seed,fold,arm,"finished",flush=True)
        frame=with_columns(pd.DataFrame(pieces))
        keys=["scope",*KEYS,"arm","checkpoint"]
        assert not frame.duplicated(keys+["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
        table=fit_scores(frame,[(a,b) for a in ("expanded_signed","expanded_blank","new_matched_signed","old_matched_signed")
                  for b in (STRONG,"source_oof_simplex","expanded_absolute","expanded_motion","expanded_mispaired",
                            "expanded_blank","old_matched_signed","new_matched_signed") if a!=b],STEPS)
        products={"physical_leads.csv.gz":frame,"paired.csv":table,"source_roster.csv":pd.concat(registry,ignore_index=True),
                  "stack_weights.csv":pd.DataFrame(static)}
        for name,value in products.items():
            value.to_csv(out/name,index=False,compression=GZIP if name.endswith(".gz") else None)
        write(out/"receipt.json",dict(definition=sha_file(binding),fits=fits,updates=len(fits)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={key:sha_file(out/key) for key in products}))
        print(table.query("checkpoint==480 & view=='full' & rate==0 & metric=='mse' & arm=='expanded_signed'")[
              ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=[42])
    run(parser.parse_args().seeds)
