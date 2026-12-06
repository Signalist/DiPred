"""Measure actual same-time revisions and full issue baselines by original file."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_pairs import SHIFTS
from kinematics_data import device, digest
from revision_data import ARCHIVE, HERE, REFS, ROLES, load_roles
from revision_refs import ISSUED_REFS, compare_simple
from score_pairs import evaluate


KEY = ["role", "domain", "file", "shift", "predictor"]
VALUES = ["old_mse", "new_mse", "update_energy", "update_alignment"]
PROBE = ["native", "ordinary_logit", "strong_state_history", "persistence",
         "ordinary_increment_refresh", "ordinary_increment_translation"]


def interval(r, a, b, reps=4000):
    rng = np.random.default_rng(210)
    first, second = r[a].to_numpy(), r[b].to_numpy()
    draw = rng.integers(len(first), size=(reps,len(first)))
    gain = 100*(1-first[draw].mean(1)/second[draw].mean(1))
    lo, hi = np.quantile(gain, [.025,.975])
    return dict(gain=100*(1-first.mean()/second.mean()), lower=lo, upper=hi, files=len(r))


@torch.inference_mode()
def panels(pool, table):
    common, complete = [], []
    for _, group in table.groupby(["role","domain","file"], sort=False):
        ordered = group.sort_values("shift")
        index = ordered.index.to_list()
        x, truth = (pool[k][index] for k in ("x","y"))
        ref = {m: pool[m][index] for m in ISSUED_REFS}
        info = ordered.iloc[0][["role","domain","file","base","rate"]].to_dict()
        for j, gap in enumerate(SHIFTS):
            for name, field in ref.items():
                frame = (field[j]-truth[j]).square().mean((0,2,3)).tolist()
                complete.extend(dict(info, shift=gap, lead=i, predictor=name, mse=v) for i,v in enumerate(frame,1))
            if j == 0:
                continue
            size = 20-gap
            target = truth[0,:,gap:]
            assert torch.equal(target,truth[j,:,:size])
            entered = x[j,:,20-gap:]
            assert torch.equal(entered,truth[0,:,:gap])
            for name in PROBE[:4]:
                field = ref[name]
                common.extend(evaluate(info,name,target,field[0,:,gap:],field[j,:,:size],gap))
            ordinary = ref["ordinary_logit"]
            h = ref["strong_state_history"]
            carried = h[j,:,:size] + (ordinary[0]-h[0])[:,gap:]
            latest = ordinary[j,:,:size]
            rolled = carried+(latest-carried).roll((8,16),(-2,-1))
            common.extend(evaluate(info,PROBE[-2],target,carried,latest,gap))
            common.extend(evaluate(info,PROBE[-1],target,carried,rolled,gap))
    return pd.DataFrame(common), pd.DataFrame(complete)


def report(common, complete):
    common.to_csv(ARCHIVE / "same_time_leads.csv.gz",index=False)
    complete.to_csv(ARCHIVE / "complete_leads.csv.gz",index=False)
    data = common.groupby(KEY)[VALUES].mean().reset_index()
    data.to_csv(ARCHIVE / "same_time_files.csv",index=False)
    f = complete.groupby(KEY).mse.mean().reset_index()
    f.to_csv(ARCHIVE / "complete_files.csv",index=False)
    pilot = pd.read_csv(HERE.parent / "staggered_issue/pair_inventory.csv")
    pilot_files = set(zip(pilot.role,pilot.file))
    data["outside_pilot"] = [(a,b) not in pilot_files for a,b in zip(data.role,data.file)]
    stats = []
    for role, subset in data.groupby("role"):
        for scope, block in (("all",subset),("outside_pilot",subset[subset.outside_pilot])):
            for (name,gap), cell in block.groupby(["predictor","shift"]):
                stats.append(dict(role=role,scope=scope,predictor=name,shift=gap,
                                  **interval(cell,"new_mse","old_mse")))
            for gap, z in block.groupby("shift"):
                tab = z.pivot(index="file",columns="predictor",values="new_mse")
                stats.append(dict(role=role,scope=scope,predictor="ordinary_vs_history",shift=gap,
                                  **interval(tab,"ordinary_logit","strong_state_history")))
                tab = z.pivot(index="file",columns="predictor",values="update_energy")
                assert (tab[PROBE[-2]]-tab[PROBE[-1]]).abs().max() < 1e-8
    pd.DataFrame(stats).to_csv(ARCHIVE / "same_time_paired.csv",index=False)
    f.groupby(["role","domain","shift","predictor"]).mse.mean().to_csv(ARCHIVE / "complete_summary.csv")


def main():
    device()
    pool, table, identity = load_roles(ROLES, ("x","y",*REFS))
    compare_simple(pool)
    assert table.groupby(["role","file"]).ngroups == 102 and len(table) == 306
    split = table.role.isin(["fit","sim_fit"])
    assert set(zip(table[split].domain,table[split].file)).isdisjoint(zip(table[~split].domain,table[~split].file))
    for key in ("x_sha","y_sha"):
        assert set(table[split][key]).isdisjoint(table[~split][key])
    shared = table[table["shift"].eq(0)]
    pilot = pd.read_csv(HERE.parent / "staggered_issue/pair_inventory.csv").query("shift == 0")
    merged = shared.merge(pilot,on=["role","domain","file"],validate="one_to_one")
    assert len(merged)==8 and (merged.x_sha_x==merged.x_sha_y).all() and (merged.y_sha_x==merged.y_sha_y).all()
    common, full = panels(pool,table)
    assert len(common)==17136 and len(full)==79560
    report(common,full)
    (ARCHIVE / "revision_audit.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), same_time_rows=len(common), full_twenty_rows=len(full), windows=len(table),
        original_files=102, issues_reused=306, new_calls=0, independent_confirmation_opened=0,
        caches={k:v["cache_sha"] for k,v in identity.items()},
    ),indent=2)+"\n")
    print("Verified 102 original file roles and scored 306 real issues on full and common target times.")


if __name__=="__main__":
    main()
