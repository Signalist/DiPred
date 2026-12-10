"""Train on different starting times with identical window counts and file draws."""
import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from canonical_fields import source
from fit_coordinate import STEPS, fit, issue, restore
from fit_density import OUT as REFERENCE, prepared, training_source
from fit_signed_state import BASE, inputs, readouts
from run_innovations import read_json
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from score_signed_state import exact, signed
from train_prefix import configure


ROOT = Path(__file__).resolve().parent
FIT = ROOT / "fit"
NEW_ARMS = ("interior", "mixed")
HEAD = "no_support"
NARROW = "original_no_support"
WIDE = "added_no_support"
LABELS = {"native":"DiPred", "simple_refit":"SimpleRes", BASE:"Frozen measured anchor",
          NARROW:"Two edge starts", "interior":"Two interior starts", "mixed":"One edge + one interior", WIDE:"Six starts"}
CONTRASTS = [(a,r) for a in NEW_ARMS for r in (NARROW,WIDE,BASE)]
CONTRASTS.extend((("mixed","interior"),(WIDE,BASE),(WIDE,NARROW)))


def boundary_plan(old):
    unique = old[["group","file"]].drop_duplicates().sort_values(["group","file"])
    return {r.file: dict(interior=(200,800) if (j//2)%2==0 else (400,600), retained_edge_rank=j%2)
            for j,r in enumerate(unique.itertuples(index=False))}


def by_boundary(rows):
    return {(file, boundary):p.sort_values("rate").index.tolist()
            for (file,boundary),p in rows.groupby(["file","boundary"])}


def orders(old, new, original, wide, plan):
    packet = pd.concat((old,new), ignore_index=True)
    named = by_boundary(packet)
    boundary = old.groupby("file").boundary.unique().map(sorted)
    result = {"original_no_support":original,"added_no_support":wide, "interior":[], "mixed":[]}
    for enclosing in original:
        pairs = [enclosing[j:j+2] for j in range(0,len(enclosing),2)]
        next_interior, next_mixed = [], []
        for ids in pairs:
            f = old.loc[ids[0],"file"]
            b = old.loc[ids[0],"boundary"]
            rank = boundary[f].index(b)
            interior = named[f,plan[f]["interior"][rank]]
            assert len(interior)==2
            next_interior.extend(interior)
            next_mixed.extend(ids if rank == plan[f]["retained_edge_rank"] else interior)
        result["interior"].append(next_interior)
        result["mixed"].append(next_mixed)
    cols = ["file","rate"]
    for arm, values in result.items():
        assert len(values)==len(original)==STEPS[-1]
        for a,b in zip(original,values):
            assert packet.loc[a,cols].values.tolist()==packet.loc[b,cols].values.tolist()
        counts = packet.loc[sorted({j for batch in values for j in batch})].groupby("file").boundary.nunique()
        assert counts.eq(6 if arm==WIDE else 2).all()
    return result,packet


def check_fitted(reference, fold, arm):
    control = reference / str(fold) / arm / HEAD
    proof = control / "receipt.json"
    assert sha_file(proof)==read_json(reference/"receipt.json")["fits"][f"{fold}/{arm}/{HEAD}"]
    choices = control/"order.json"
    assert sha_file(choices)==read_json(proof)["products"][choices.name]
    return read_json(choices)


def collect_seed(seed, data, folds, more, issued, sources, plan):
    prior = REFERENCE/str(seed)
    out = FIT/str(seed)
    out.mkdir(exist_ok=True, parents=True)
    stamp = out/"definition.json"
    model = ROOT.parent/"anchor_coordinate/fit_coordinate.py"
    config = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),trainer=sha_file(model),
                  compared=sha_file(prior/"receipt.json"),existing_sources=sources,seed=seed,
                  source_plan={k:dict(interior=list(v["interior"]),retained_edge_rank=v["retained_edge_rank"])
                               for k,v in plan.items()}, parameters=21542, steps=list(STEPS))
    if stamp.exists():
        assert read_json(stamp)==config
    else:
        write(stamp,config)
    old = data["old"]
    raw, evidence, exposure, fits = [],[],[],{}
    for fold,(fit_ids,held,center,_) in folds.items():
        v = issued[str(fold)]
        ids = v["indices"]
        x = old["rows"].iloc[fit_ids].reset_index(drop=True)
        y = more["rows"].iloc[ids].reset_index(drop=True)
        assert set(x.file)==set(y.file) and set(x.file).isdisjoint(old["rows"].iloc[held].file)
        original,wide = (check_fitted(prior,fold,s) for s in ("original","added"))
        schedules, descriptors = orders(x,y,original,wide,plan)
        for name,seq in schedules.items():
            counts = Counter(j for batch in seq for j in batch)
            exposure.extend(dict(descriptors.loc[i,["file","group","boundary","rate"]], fold=fold,
                                 arm=name, draws=n, source="original" if i<len(x) else "interior")
                            for i,n in sorted(counts.items()))
        bank = prepared(old,more,fit_ids,ids,center,v["fields"].cuda(),HEAD)
        tests = [("old",old,held)]
        if fold==0:
            ext = data["expanded"]
            tests.append(("expanded",ext,list(range(len(ext["x"])))))
        for arm in NEW_ARMS:
            target = out/str(fold)/arm
            fit(bank,schedules[arm],HEAD,target,sha_file(stamp),seed)
            fits[f"{fold}/{arm}"] = sha_file(target/"receipt.json")
            for step in STEPS:
                net = restore(target,step)
                for panel,known,picks in tests:
                    field, terms = issue(known,picks,net,HEAD)
                    meta = inputs(known,picks)
                    scored = readouts(meta,field,arm,step,seed,panel,fold)
                    raw.extend(scored)
                    for row, moment in zip(meta.rows,terms.tolist()):
                        evidence.extend(dict(panel=panel,file=row["file"],group=row["group"],rate=row["rate"],
                             boundary=row["boundary"],seed=seed,checkpoint=step,arm=arm,lead=j,
                             anchor_mse=v[0],twice_dot=v[1],energy=v[2]) for j,v in enumerate(moment,1))
            print(seed,fold,arm,"trained and evaluated",flush=True)
    joined = pd.DataFrame(raw)
    physical = joined.assign(first=joined.mse.where(joined.lead.eq(1)),early5=joined.mse.where(joined.lead.le(5)),
                             late5=joined.mse.where(joined.lead.ge(16)))
    physical.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(evidence).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(exposure).to_csv(out/"optimizer_exposure.csv",index=False)
    receipt = out/"receipt.json"
    products = ("physical_leads.csv.gz","signed_leads.csv.gz","optimizer_exposure.csv")
    write(receipt,dict(definition=sha_file(stamp),fits=fits,updated=len(fits)*STEPS[-1],
                       new_native_denoises=0,new_confirmation_opened=0,products={n:sha_file(out/n) for n in products}))
    return receipt


def score(raw, setting):
    output = []
    shared = raw[(raw.rate.eq(1)&raw.lead.mod(2).eq(0)) | (raw.rate.eq(2)&raw.lead.le(10))]
    for view,pool,ms in (("full",raw,METRICS),("common",shared,("mse",))):
        for step in STEPS:
            selected = pool[pool.checkpoint.isin((0,step))]
            for panel,g in selected.groupby("panel"):
                records = g.assign(clock=g.rate,label=g.arm).groupby(["domain","file","group","clock","label"],
                            as_index=False)[list(ms)].mean()
                for a,b in CONTRASTS:
                    for m in ms:
                        interval,n = grouped_bounds(records,m,a,b)
                        for k in compare(records,m,a,b):
                            if k["domain"]!="macro":
                                r = k["rate"]
                                output.append(dict(setting=setting,view=view,panel=panel,checkpoint=step,metric=m,arm=a,
                                    reference=b,groups=n,group_lo=interval[0,r],group_hi=interval[1,r],**k))
    return output


def load_scoring(receipt):
    cfg = read_json(receipt)
    assert all(sha_file(receipt.parent/k)==h for k,h in cfg["products"].items())
    return tuple(pd.read_csv(receipt.parent/n) for n in ("physical_leads.csv.gz","signed_leads.csv.gz"))


def render_scores(raw, folder):
    charts = []
    stage = raw[raw.checkpoint.isin((0,STEPS[-1])) & raw.arm.isin(LABELS)]
    for (panel,rate),g in stage.groupby(["panel","rate"]):
        scores = g.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert scores.index.tolist()==list(range(1,21))
        render(scores,LABELS,folder/f"{panel}_rate{rate}")
        charts.append(scores.reset_index().assign(panel=panel,rate=rate))
    pd.concat(charts,ignore_index=True).to_csv(folder/"curves.csv",index=False)
    plots = list(folder.glob("*.png"))
    assert len(plots)==8 and all(Image.open(p).size==(1500,600) for p in plots)


def main(seeds):
    configure()
    torch.set_num_threads(4)
    data, folds, sources = source()
    more, issued = training_source()
    plan = boundary_plan(data["old"]["rows"])
    joined, energy, output, receipts = [],[],[],{}
    for seed in seeds:
        receipt = collect_seed(seed,data,folds,more,issued,sources,plan)
        new, additional = load_scoring(receipt)
        before, earlier = load_scoring(REFERENCE/str(seed)/"receipt.json")
        controls = [NARROW,WIDE]
        panel = pd.concat((before[before.checkpoint.eq(0) | before.arm.isin(controls)],new),ignore_index=True)
        evidence = pd.concat((earlier[earlier.arm.isin(controls)],additional),ignore_index=True)
        joined.append(panel)
        energy.append(evidence)
        output.extend(score(panel,str(seed)))
        receipts[str(seed)] = sha_file(receipt)
    results = pd.concat(joined,ignore_index=True)
    terms = pd.concat(energy,ignore_index=True)
    assert results.groupby(["panel","file","rate","boundary","seed","arm","checkpoint"]).lead.nunique().eq(20).all()
    gap = exact(results,terms)
    if len(seeds)>1:
        output.extend(score(results,"all"))
    summary = ROOT/"score"/("_".join(map(str,seeds)))
    summary.mkdir(exist_ok=True,parents=True)
    table = pd.DataFrame(output)
    table.to_csv(summary/"paired.csv",index=False)
    signed(terms).to_csv(summary/"signed_summary.csv",index=False)
    render_scores(results,summary)
    write(summary/"receipt.json",dict(code=sha_file(__file__),fitted=receipts,max_mse_decomposition_error=gap,
          products={p.name:sha_file(p) for p in summary.iterdir() if p.name!="receipt.json"},
          new_native_denoises=0,new_confirmation_opened=0))
    cols = ["setting","panel","checkpoint","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(table.query("rate==0 & view=='full' & metric=='mse'")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42,7,109])
    opts = p.parse_args()
    main(opts.seeds)
