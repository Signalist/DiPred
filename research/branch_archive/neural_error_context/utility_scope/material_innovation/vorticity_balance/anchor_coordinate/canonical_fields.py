"""Bind paired physical anchors with original-file isolation and no additional issuance."""
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE
from acquire_poitiers import CACHE as ARCHIVE_CACHE, sha_file
from fit_signed_state import FOLDS, BASE, PURE, anchors
from ridge_data import fold_arrays
from run_innovations import read_json
from signed_state_model import prepare
from utility_data import backtest, banks

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / "history_residual_crossfit/leave_file"
MATCHED = ROOT.parent / "piv_signed_utility/recenter/issue.json"


def verify(file, expected):
    assert sha_file(file) == expected, file
    return torch.load(file, map_location="cpu", weights_only=False)


@torch.no_grad()
def source():
    all_, proof, helper = banks()
    frozen = anchors(all_)
    loc = PREVIOUS / "anchor_issue.json"
    saved = read_json(loc)
    plan = PREVIOUS / "mapping.json"
    assert saved["mapping"] == sha_file(plan) and saved["no_outer_target_training"]
    defined = read_json(plan)
    x = ARCHIVE_CACHE / f"dipred-file-omission-{saved['mapping'][:19]}.pt"
    alternative = verify(x, saved["tensor"])
    m = read_json(MATCHED)
    assert m["targets_read"] == 0 and m["new_native_denoises"] == 0
    stable = verify(DEV_CACHE / m["cache"], m["tensor"])
    old = all_["old"]["rows"]
    expected = list(old[["file", "boundary", "rate"]].itertuples(index=False, name=None))
    actual = [(r["file"], r["boundary"], r["rate"]) for r in stable["rows"]]
    assert expected == actual
    variants = {}
    for fold, group in enumerate(FOLDS):
        fit, held = fold_arrays(old.to_dict("records"), group)
        entry = defined["folds"][fold]
        assert entry["indices"] == fit and entry["outer_groups"] == list(group)
        words = [(r["file"],r["boundary"],r["rate"]) for r in alternative[fold]["rows"]]
        assert words == [expected[i] for i in fit]
        assert not {expected[i][0] for i in fit} & {expected[i][0] for i in held}
        legal = stable["centres"][str(fold)].cuda()
        for j,k in enumerate((BASE,PURE)):
            expected_field = all_["old"]["refs"][k][held]
            assert (legal[held,j] - expected_field).square().mean().sqrt().item() < .0002
        variants[fold] = (fit, held, legal, {k: v.cuda() for k,v in alternative[fold]["centers"].items()})
    for p in all_.values():
        x = p["x"]
        p["support"] = torch.cat([backtest(x[j:j+8], helper) for j in range(0,len(x),8)])
        p["rate"] = torch.as_tensor(p["rows"].rate.to_numpy(), device=x.device)
    stamp = dict(base=proof, frozen_expanded=frozen, inner=sha_file(loc), inner_rows=sha_file(plan),
                 matched_centres=sha_file(MATCHED))
    return all_, variants, stamp


def configuration(panel, indices, origin, aux, native, support):
    x = panel["x"][indices]
    b = panel["refs"]["native" if native else "strict_full"][indices]
    p = panel["support"][indices]
    mode = "parallel" if support else "no_support"
    return prepare(x, origin, b, aux, p, panel["rate"][indices], mode)


def supervision_table(data, variants):
    a = data["old"]
    report = []
    for fold, (fit, _, fixed, other) in variants.items():
        hold = a["y"][fit]
        c = fixed[fit, 0]
        for label, f in dict(stable=c, **other).items():
            e = f-hold
            moving = e-e.mean(2, keepdim=True)
            q = a["rows"].iloc[fit][["file","group","boundary","rate"]].reset_index(drop=True)
            p = torch.stack((e.square().mean((1,2,3,4)),moving.square().mean((1,2,3,4)),
                             (c-f).square().mean((1,2,3,4))),1).cpu().numpy()
            report.append(pd.concat((q,pd.DataFrame(p,columns=["target_mse","dynamic_mse","coordinate_mse"])),
                                    axis=1).assign(fold=fold,anchor=label))
    return pd.concat(report,ignore_index=True)
