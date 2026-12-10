"""Match the original-file schedule while varying the number of distinct labeled windows."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import configuration, source
from episode_data import Support
from fit_coordinate import ARMS, STEPS, fit, issue, restore
from fit_signed_state import BASE, PURE, inputs, readouts, schedule
from prepare_density import ISSUED, ROOT, TARGET, verified
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure
from utility_data import backtest


OUT = ROOT / "fit"
DENSITIES = ("original", "added")
HEADS = ("fixed", "no_support", "zero_native")
REFS = (BASE, PURE, "native", "simple_refit", "strong_direct", "ordinary_ridge",
        "strong_state_history", "empirical", "strict_full")


def training_source():
    if not ISSUED.is_file() or not TARGET.is_file():
        raise RuntimeError("Run the separate observed issuance and target stages first")
    assert read_json(TARGET)["issue"]==sha_file(ISSUED)
    issued, target = verified(ISSUED,"issued"), verified(TARGET,"targets")
    assert issued["rows"]==target["rows"]
    x = issued["x"].cuda()
    helper = Support()
    auxiliary = torch.cat([backtest(x[i:i+8],helper) for i in range(0,len(x),8)])
    rows = pd.DataFrame(issued["rows"])
    return dict(x=x, y=target["y"].cuda(), rows=rows, support=auxiliary,
                rate=torch.as_tensor(rows.rate.to_numpy(),device=x.device),
                refs={"native":issued["native"].cuda()}), issued["anchors"]


def matched_draws(old, new, old_ids, new_ids, seed):
    pairs = {}
    for file, group in new.iloc[new_ids].groupby("file"):
        pairs[file] = [list(j.index) for _, j in group.sort_values("rate").groupby("boundary")]
        assert all(new.loc[j,"rate"].tolist() == [1,2] for j in pairs[file])
    assert set(pairs) == set(old.iloc[old_ids].file)
    order = schedule(dict(rows=old),old_ids,seed)
    old_pos = {v:j for j,v in enumerate(old_ids)}
    new_pos = {v:len(old_ids)+j for j,v in enumerate(new_ids)}
    rng = np.random.default_rng(seed+250319)
    result = {k:[] for k in DENSITIES}
    for ids in order:
        modified = []
        swap = set(rng.choice(4,2,replace=False))
        for j in range(4):
            current = ids[2*j:2*j+2]
            files = old.loc[current,"file"].unique()
            assert len(files)==1 and old.loc[current,"rate"].tolist()==[1,2]
            if j in swap:
                candidates = pairs[files[0]]
                modified.extend(new_pos[i] for i in candidates[rng.integers(len(candidates))])
            else:
                modified.extend(old_pos[i] for i in current)
        result["original"].append([old_pos[i] for i in ids])
        result["added"].append(modified)
    assert len(result["original"])==STEPS[-1]
    return result


@torch.no_grad()
def prepared(old, new, old_indices, new_indices, centres, anchors, arm):
    _, _, native, support, pure = ARMS[arm]
    old_target = old["y"][old_indices]
    old_base = centres[old_indices,int(pure)]
    new_base = anchors[:,int(pure)]
    q = {k: new[k][new_indices] for k in ("x","support","rate")}
    q["refs"] = {"native":new["refs"]["native"][new_indices],"strict_full":anchors[:,2]}
    old_features = configuration(old,old_indices,old_base,old_base,native,support)
    new_features = configuration(q,list(range(len(new_indices))),new_base,new_base,native,support)
    features = tuple(torch.cat((a,b)) for a,b in zip(old_features,new_features))
    return torch.cat((old_base,new_base)), features, torch.cat((old_target,new["y"][new_indices]))


def main(seed):
    configure()
    torch.set_num_threads(4)
    data, folds, stamps = source()
    more, issued = training_source()
    old = data["old"]
    out = OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    definition = out/"definition.json"
    metadata = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"PROTOCOL.md"),
                    issue=sha_file(ISSUED), target=sha_file(TARGET), existing_sources=stamps,
                    model=sha_file(ROOT.parent/"piv_signed_utility/signed_state_model.py"),
                    optimizer=sha_file(ROOT.parent/"anchor_coordinate/fit_coordinate.py"),
                    steps=list(STEPS), source_densities=list(DENSITIES), arms=list(HEADS),
                    seed=seed, expanded_fold=0)
    if definition.exists():
        assert read_json(definition)==metadata
    else:
        write(definition,metadata)
    stamp = sha_file(definition)
    fits, rows, terms, summary = {}, [], [], []
    for fold, (old_indices, held, centres, _) in folds.items():
        added = issued[str(fold)]
        new_indices, new_centres = added["indices"],added["fields"].cuda()
        assert set(more["rows"].iloc[new_indices].file).isdisjoint(old["rows"].iloc[held].file)
        orders = matched_draws(old["rows"],more["rows"],old_indices,new_indices,seed+fold)
        exam = [("old",old,held)]
        if fold==0:
            expand = data["expanded"]
            exam.append(("expanded",expand,list(range(len(expand["x"])))))
        panels = [(tag,panel,ids,inputs(panel,ids)) for tag,panel,ids in exam]
        for tag,panel,ids,meta in panels:
            for ref in REFS:
                if ref in panel["refs"]:
                    rows.extend(readouts(meta,panel["refs"][ref][ids],ref,0,seed,tag,fold))
        for density, order in orders.items():
            visited = {i for batch in order for i in batch}
            summary.append(dict(fold=fold, density=density, training_originals=len(set(old["rows"].iloc[old_indices].file)),
                used_old_windows=sum(i<len(old_indices) for i in visited),
                used_added_windows=sum(i>=len(old_indices) for i in visited),
                updated_windows=sum(map(len,order))))
        for arm in HEADS:
            bank = prepared(old,more,old_indices,new_indices,centres,new_centres,arm)
            for density, order in orders.items():
                key = f"{fold}/{density}/{arm}"
                folder = out/key
                fit(bank,order,arm,folder,stamp,seed)
                fits[key] = sha_file(folder/"receipt.json")
                for step in STEPS:
                    model = restore(folder,step)
                    label = f"{density}_{arm}"
                    for tag,panel,ids,meta in panels:
                        prediction,decomposition = issue(panel,ids,model,arm)
                        rows.extend(readouts(meta,prediction,label,step,seed,tag,fold))
                        for r, a in zip(meta.rows,decomposition.tolist()):
                            terms.extend(dict(panel=tag,file=r["file"],group=r["group"],rate=r["rate"],boundary=r["boundary"],
                                seed=seed,checkpoint=step,arm=label,lead=i,
                                anchor_mse=x[0],twice_dot=x[1],energy=x[2]) for i,x in enumerate(a,1))
                print(seed,fold,density,arm,"fit and evaluated",flush=True)
    raw = pd.DataFrame(rows)
    keys = ["panel","file","boundary","rate","arm","checkpoint","seed"]
    assert not raw.duplicated(keys+["lead"]).any() and raw.groupby(keys).lead.nunique().eq(20).all()
    raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),late5=raw.mse.where(raw.lead.ge(16))
               ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(summary).to_csv(out/"coverage.csv",index=False)
    write(out/"receipt.json",dict(definition=stamp,fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,products={n:sha_file(out/n) for n in ("physical_leads.csv.gz","signed_leads.csv.gz","coverage.csv")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    main(parser.parse_args().seed)
