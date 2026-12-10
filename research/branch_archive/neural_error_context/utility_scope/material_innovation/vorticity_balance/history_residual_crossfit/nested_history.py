"""Construct paired inner histories with or without exposure to each source file."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from acquire import save
from acquire_poitiers import CACHE, sha_file, write
from load_signal import ROOT as PREVIOUS, measured_fold, source_provenance
from ridge_data import FOLDS, SCALE, features
from run_innovations import read_json
from scale_screen import Readout, binding, feature_views
from train_prefix import configure
from train_ridge import BATCH, LR, Residual, inputs, schedule

ROOT = Path(__file__).resolve().parent
FILES = ROOT / "inner_design.json"
ISSUE = ROOT / "inner_issue.json"
RUNS = ROOT / "inner_models"
SEED = 42
STEPS = 320
ARMS = ("crossfit", "matched_seen")


def select_replacements(eligible, measured):
    """Remove equal numbers of whole files, cycling over other conditions."""
    groups = {}
    for row in measured:
        if row["file"] in eligible:
            groups.setdefault(int(row["group"]), set()).add(row["file"])
    pools = [sorted(names) for _, names in sorted(groups.items())]
    ordered = [names[j] for j in range(max(map(len,pools))) for names in pools if j < len(names)]
    assert sorted(ordered) == sorted(eligible)
    return ordered


def design(rows):
    registration = PREVIOUS / "inner_folds.json"
    inherited = read_json(registration)
    assert inherited["target_reads"] == 0
    items = []
    for draft in inherited["scopes"]:
        outer = draft["outer_fold"]
        blocked = set(FOLDS[outer])
        observed = set(draft["out_of_fit_files"])
        unseen = set(draft["inner_training_files"])
        assert set(draft["outer_held_groups"]) == blocked and not observed & unseen
        removed = set(select_replacements(unseen, rows)[:len(observed)])
        assert len(removed) == len(observed)
        seen = (unseen - removed) | observed
        assert len(seen) == len(unseen)
        assert observed <= seen
        for archive in (seen, unseen, observed):
            assert not any(int(row["group"]) in blocked for row in rows if row["file"] in archive)
        index = {label: [j for j,r in enumerate(rows) if r["file"] in files] for label,files in
                 (("crossfit",unseen),("matched_seen",seen),("scored",observed))}
        assert len(index["crossfit"]) == len(index["matched_seen"]) == draft["inner_training_windows"]
        assert len(index["scored"]) == draft["out_of_fit_windows"]
        assert not set(index["crossfit"]) & set(index["scored"])
        assert set(index["scored"]) <= set(index["matched_seen"])
        items.append(dict(outer=outer, inner=int(draft["inner_held_group"]), indices=index,
                          removed=sorted(removed), included=sorted(observed),
                          training={arm: sorted({rows[j]["file"] for j in index[arm]}) for arm in ARMS}))
    packed = dict(code=sha_file(__file__), parent=sha_file(registration), protocol=sha_file(ROOT/"PROTOCOL.md"),
                  source=source_provenance(), seed=SEED, steps=[STEPS,STEPS], groups=items)
    if FILES.exists():
        assert read_json(FILES) == packed
    else:
        write(FILES,packed)
    return items


def prepare(blob, target):
    a = blob["shared"]
    x, h = blob["x"].cuda(), a["strong_state_history"].cuda()
    p = torch.stack([v["strict_full"] for v in blob["pred"].values()]).mean(0).cuda()
    rate = torch.tensor([r["rate"] for r in blob["rows"]],device=x.device)
    plain = inputs(features(x,h,p,p,rate),"without_native")
    augmented = feature_views(x,h,p,p,rate)["zero_native"]
    return h, plain, augmented, target.cuda()


def fit_stage(model_type, z, h, y, order, folder):
    folder.mkdir(parents=True,exist_ok=True)
    local = folder/"order.json"
    latest = folder/"step320.pt"
    note = folder/"receipt.json"
    torch.manual_seed(SEED)
    m=model_type().cuda()
    if note.exists():
        previous=read_json(note)
        assert previous["design"]==sha_file(FILES) and previous["checkpoint"]==sha_file(latest)
        assert order==read_json(local) and previous["train"]==sha_file(folder/"train.csv")
        m.load_state_dict(torch.load(latest,map_location="cuda",weights_only=True))
        return m.eval()
    write(local,order)
    assert len(order)==STEPS and all(len(x)==BATCH for x in order)
    optim=torch.optim.AdamW(m.parameters(),lr=LR,weight_decay=.0001)
    logs=[]
    for step, i in enumerate(order,1):
        update=m(z[i])
        loss=((h[i]+update-y[i])/SCALE).square().mean()
        if step==1:
            assert update.abs().max()==0
        optim.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1).item()
        optim.step()
        if step in (1,2) or step%20==0:
            logs.append((step,loss.item(),norm,update.square().mean().item()))
    assert np.isfinite(logs).all() and logs[1][2]>0
    save(m.state_dict(),latest)
    with (folder/"train.csv").open("w") as f:
        table=csv.writer(f)
        table.writerow(("step","scaled_mse","gradient","correction_m_s2"))
        table.writerows(logs)
    write(note,dict(design=sha_file(FILES), order=sha_file(local), train=sha_file(folder/"train.csv"),
                    checkpoint=sha_file(latest),steps=STEPS,params=sum(w.numel() for w in m.parameters())))
    return m.eval()


def compute(blob, target, proof, limit):
    items=design(blob["rows"])
    h, q1, q2, y=prepare(blob,target)
    runs=[]
    issued={}
    if limit:
        items=items[:1]
    for row in items:
        f,g=row["outer"],row["inner"]
        lead=row["indices"]["scored"]
        issued[(f,g)]={}
        order=schedule(list(range(len(row["indices"][ARMS[0]]))),SEED)
        for arm in ARMS:
            train=row["indices"][arm]
            where=RUNS/f"{f}_{g}_{arm}"
            q=fit_stage(Residual,q1[train],h[train],y[train],order,where/"first")
            with torch.no_grad():
                center=h+q(q1)
            m=fit_stage(Readout,q2[train],center[train],y[train],order,where/"second")
            with torch.no_grad():
                issued[(f,g)][arm]=(center[lead]+m(q2[lead])).cpu()
            assert all(torch.isfinite(a).all() for a in issued[(f,g)].values())
            runs.append(dict(outer=f,inner=g,arm=arm,
                first=sha_file(where/"first"/"receipt.json"),second=sha_file(where/"second"/"receipt.json")))
            print(f,g,arm,len(train),"train,",len(lead),"issue windows",flush=True)
    if limit:
        return
    by_fold={}
    audit=[]
    for f in range(len(FOLDS)):
        ordinary=measured_fold(blob,target,proof,f,SEED,True,"fit")
        source_ids=[j for j,r in enumerate(blob["rows"]) if int(r["group"]) not in FOLDS[f]]
        result={arm: torch.empty_like(ordinary.anchor.cpu()) for arm in ARMS}
        consumed=[]
        for row in items:
            if row["outer"]!=f:
                continue
            ids=row["indices"]["scored"]
            positions=[source_ids.index(j) for j in ids]
            consumed.extend(positions)
            for arm in ARMS:
                result[arm][positions]=issued[(f,row["inner"])][arm]
        assert sorted(consumed)==list(range(len(source_ids)))
        by_fold[f]=dict(rows=ordinary.rows,centers=result)
        for arm, center in dict(result,outer_in_sample=ordinary.anchor.cpu()).items():
            delta=(center-ordinary.target.cpu()).double()
            dynamic=delta-delta.mean(2,keepdim=True)
            audit.extend(dict(file=r["file"],group=int(r["group"]),rate=r["rate"],boundary=r["boundary"],
                              fold=f,arm=arm,mse=a,dynamic=b)
                         for r,a,b in zip(ordinary.rows,delta.square().mean((1,2,3,4)).tolist(),
                                          dynamic.square().mean((1,2,3,4)).tolist()))
    path=cache_path()
    save(by_fold,path)
    table=ROOT/"anchor_errors.csv"
    with table.open("w") as f:
        out=csv.DictWriter(f,fieldnames=list(audit[0]))
        out.writeheader()
        out.writerows(audit)
    write(ISSUE,dict(design=sha_file(FILES),tensor=sha_file(path),errors=sha_file(table),runs=runs,
                    anchor_models=2*len(runs),training_updates=2*len(runs)*STEPS,
                    outer_held_target_reads_by_inner_fits=0,new_denoises=0))


def cache_path():
    return CACHE / f"nested-history-{sha_file(FILES)[:20]}.pt"


def already_issued():
    p=read_json(ISSUE)
    assert p["design"]==sha_file(FILES) and p["tensor"]==sha_file(cache_path())
    assert p["outer_held_target_reads_by_inner_fits"]==0
    return torch.load(cache_path(),map_location="cpu",weights_only=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    compute(blob,y,frozen,a.one)


if __name__=="__main__":
    main()
