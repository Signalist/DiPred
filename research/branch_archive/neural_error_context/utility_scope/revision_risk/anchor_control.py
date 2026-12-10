"""Test the true utility about the frozen history with matched alternate labels."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired, render
from fit_revision import RISK_WEIGHT, SCREEN, SPECIAL, restore, schedule, targets, train_arm
from history_basis import native_defaults
from kinematics_data import device, digest
from local_data import load_pool, sample_scale
from readout_data import FIT, VALID
from revision_data import ARCHIVE, HERE, REFS, load_roles
from revision_model import ARMS
from revision_refs import compare_simple
from score_calibrator import METRICS
from score_directions import IDS
from score_revision import DISPLAY, GROUP, evaluate


VARIANTS = ("anchor_relative","anchor_donor")
OUTPUT = HERE/"anchor_control"
SEED = 42


def independent_targets(index, donor, mask, scale):
    keys = ["role","domain","file","shift"]
    basis = pd.read_csv(ARCHIVE/"target_alignment_tiles.csv.gz")
    basis = basis[basis.role.isin(("fit","sim_fit"))]
    table = basis.pivot(index=keys,columns=["lead","tile"],values="utility_revision_at_history")
    table = table.reindex(pd.MultiIndex.from_frame(index[keys]))
    assert table.notna().sum(axis=1).eq((20-index["shift"].to_numpy())*32).all()
    p = torch.from_numpy(table.fillna(0.).to_numpy()).cuda().float()
    tail = p.reshape(len(index),1,16,4,8)
    results = torch.zeros((len(index),1,20,4,8),device="cuda")
    results[:,:,:16]=tail.div(scale**2).asinh()
    return dict(anchor_relative=results,anchor_donor=results[donor], mask=mask)


def train(root):
    ordinary, table, old = load_pool(FIT)
    pool, keys, pairs = load_roles(("fit","sim_fit"),SPECIAL)
    scale = float(sample_scale(ordinary["x"]).median())
    use, flags, marks, donor = targets(pool,keys,scale)
    labels = independent_targets(flags,donor,marks["mask"],scale)
    special = {k:v[use] for k,v in pool.items()}
    plan = schedule(table,flags,SEED,900)
    folder = root/str(SEED)
    folder.mkdir(parents=True,exist_ok=True)
    metadata = dict(ordinary=old,staggered={k:v["cache_sha"] for k,v in pairs.items()},
                    true_utility_table=digest(ARCHIVE/"target_alignment_tiles.csv.gz"),auxiliary_weight=RISK_WEIGHT)
    for name in VARIANTS:
        train_arm(folder,name,ordinary,special,plan,labels,SEED,scale,metadata)
        previous = json.loads((SCREEN/str(SEED)/"aligned_revision.json").read_text())
        current = json.loads((folder/f"{name}.json").read_text())
        assert all(current[k]==previous[k] for k in ("draw_hash","parameters","updates"))
        assert current["velocity_scale"]==previous["velocity_scale"]


def summarize(added, prior, panel, root):
    key = [*IDS,"anchor","seed","lead"]
    a = added[added.arm.eq("fixed")].merge(prior[prior.arm.eq("fixed")][key+["mse"]],on=key,validate="one_to_one")
    assert len(a)==len(added[added.arm.eq("fixed")])
    assert ((a.mse_x-a.mse_y).abs()<=1e-9+1e-7*a.mse_y).all()
    raw = added[~added.arm.eq("fixed")]
    raw.to_csv(root/f"{panel}_physical_leads.csv.gz",index=False)
    data = pd.concat((raw,prior),ignore_index=True)
    risk = data.groupby(GROUP)[["mse","dynamic","lag1","lag4","mean_field","energy","dot"]].mean()
    for label, mask in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        risk[label] = data[mask].groupby(GROUP).mse.mean()
    risk = risk.reset_index()
    risk[risk.arm.isin(VARIANTS)].to_csv(root/f"{panel}_files.csv",index=False)
    curves = data.groupby(GROUP+["lead"]).mse.mean()
    curves = curves.groupby(level=["anchor","domain","rate","arm","lead"]).mean().reset_index()
    for (anchor,dist,rate), group in curves.groupby(["anchor","domain","rate"]):
        if dist in ("source","numerical_cylinder"):
            display = dict(DISPLAY,anchor_relative="At fresh history",anchor_donor="Donor at fresh history")
            keep = ["native","fixed","point","aligned_revision",*VARIANTS]
            tab = group[group.arm.isin(keep)].pivot(index="lead",columns="arm",values="mse")
            render(tab,{k:display[k] for k in keep},root/f"{panel}_{anchor}_{dist}_r{rate}")
    rows = []
    for (anchor,domain),block in risk.groupby(["anchor","domain"]):
        for m in VARIANTS:
            for ref in ("fixed",*ARMS,*ISSUE_REFERENCES,*VARIANTS):
                if ref==m or ref not in set(block.arm):
                    continue
                for metric in METRICS:
                    q = paired(block[block.arm.isin((m,ref))],metric,"arm",m,ref)
                    if q:
                        rows.append(dict(panel=panel,anchor=anchor,domain=domain,arm=m,reference=ref,metric=metric,**q))
    return rows


ISSUE_REFERENCES = ("ordinary_logit","strong_state_history","adapt_matrix","native","simple_refit","strong_direct")


def score(root):
    results = []
    fitted = {k:restore(root,SEED,k) for k in VARIANTS}
    models = {k:v[0] for k,v in fitted.items()}
    for panel in ("canonical","staggered"):
        if panel=="canonical":
            pack,index,_ = load_pool(VALID)
        else:
            pack,index,_ = load_roles(("source_selection","sim_validation"),("x","y",*REFS))
            compare_simple(pack)
        added = evaluate(pack,index,models,SEED,issued=False) if panel=="canonical" else evaluate(pack,index,models,SEED,issued=True)
        added = added[added.arm.isin(("fixed",*VARIANTS))]
        prior = pd.read_csv(SCREEN/panel/"physical_leads.csv.gz",low_memory=False)
        results.extend(summarize(added,prior,panel,root))
    pd.DataFrame(results).to_csv(root/"paired.csv",index=False)
    (root/"receipt.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),seed=SEED,views=2,new_denoises=0,independent_confirmation_opened=0,
        baseline_receipts={p:digest(SCREEN/p/"score.json") for p in ("canonical","staggered")},
        targets=digest(ARCHIVE/"target_alignment_tiles.csv.gz"),
        weights={k:v[1]["weights"] for k,v in fitted.items()},
    ),indent=2)+"\n")
    print("Finished the isolated two-arm anchor-relative auxiliary test.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--phase",choices=("all","fit","score"),default="all")
    a = p.parse_args()
    device()
    native_defaults()
    if a.phase in ("all","fit"):
        train(a.output)
    if a.phase in ("all","score"):
        score(a.output)
