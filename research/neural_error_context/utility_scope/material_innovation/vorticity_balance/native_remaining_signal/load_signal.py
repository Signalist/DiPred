"""Read previously issued development archives and their frozen historical centers."""
from dataclasses import dataclass
from pathlib import Path

import torch

from acquire_poitiers import sha_file
from external_ridge import BASE_ISSUE, BASE_TARGET, POINT_ISSUE, RELEASE, base_paths, extra_path, validate_issue
from poitiers_panel import VELOCITY_RATIO
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from scale_screen import ROOT as PILOT, binding, feature_views, frozen_center, restore
from train_ridge import SEEDS

ROOT = Path(__file__).resolve().parent


@dataclass
class Batch:
    rows: list
    observed: torch.Tensor
    native: torch.Tensor
    upstream: torch.Tensor
    strict: torch.Tensor
    anchor: torch.Tensor
    target: torch.Tensor
    mask: torch.Tensor
    competitors: dict


@torch.no_grad()
def measured_fold(blob, y, checkpoints, fold, seed, stronger=True, select="held"):
    if select == "held":
        _, ids = fold_arrays(blob["rows"], FOLDS[fold])
    elif select == "fit":
        ids, _ = fold_arrays(blob["rows"], FOLDS[fold])
    else:
        raise ValueError(select)
    h, b = (blob["shared"][k][ids].cuda() for k in ("strong_state_history", "native"))
    p = torch.stack([v["strict_full"][ids] for v in blob["pred"].values()]).mean(0).cuda()
    x = blob["x"][ids].cuda()
    rows = [blob["rows"][i] for i in ids]
    rates = torch.tensor([r["rate"] for r in rows], device=x.device)
    anchor = frozen_center(x, h, p, p, rates, fold, seed, checkpoints)
    if stronger:
        state = restore(seed,fold,"zero_native",320)
        anchor = anchor + state(feature_views(x, h, p, p, rates)["zero_native"])
    targets = y[ids].cuda()
    mask = torch.ones_like(targets[:,0], dtype=torch.bool)
    refs = {k: blob["shared"][k][ids].cuda() for k in
            ("ordinary_ridge","simple_refit","strong_direct","prior_final","persistence","empirical","fforma6")}
    return Batch(rows,x,b,h,p,anchor,targets,mask,refs)


def source_provenance():
    return dict(
        previous_binding=sha_file(PILOT/"binding.json"),
        old_history_weights=read_json(PILOT/"binding.json")["frozen"],
        strengthened_weights={str(fold): sha_file(PILOT/"runs"/f"42_{fold}_zero_native"/"step320.pt")
                              for fold in range(len(FOLDS))},
    )


def measured_batches():
    blob, y, frozen = binding()
    for f in range(len(FOLDS)):
        yield "measured_strong",42,measured_fold(blob,y,frozen,f,42,True)
        for s in SEEDS:
            yield "measured_issued",s,measured_fold(blob,y,frozen,f,s,False)


@torch.no_grad()
def poitiers_batches():
    inp, target = base_paths()
    proof, sidecar = read_json(BASE_TARGET), read_json(POINT_ISSUE)
    assert validate_issue(inp)["labels_read"]==0 and sidecar["external_targets_read"]==0
    assert proof["issue"]==sidecar["upstream_issue"]==sha_file(BASE_ISSUE)
    assert sidecar["weights"]==sha_file(RELEASE)
    assert proof["labels"]==sha_file(target) and sidecar["tensor"]==sha_file(extra_path())
    assert not any(r["excluded_content"] for r in proof["target_ledger"])
    a=torch.load(inp,map_location="cpu",weights_only=False)
    side=torch.load(extra_path(),map_location="cpu",weights_only=False)
    outcomes=torch.load(target,map_location="cpu",weights_only=True)
    assert a["rows"]==side["rows"]
    shared=a["shared"]
    x=a["x"].cuda()/VELOCITY_RATIO
    h,b=(shared[key].cuda() for key in ("strong_state_history","native"))
    strict=torch.stack([d["strict_full"] for d in a["predictions"].values()]).mean(0).cuda()
    refs={key: shared[key].cuda() for key in
          ("ordinary_ridge","simple_refit","strong_direct","prior_final","persistence","empirical","fforma6")}
    y,m=(outcomes[key].cuda() for key in ("y","mask"))
    for s in SEEDS:
        yield "poitiers_issued",s,Batch(a["rows"],x,b,h,strict,side["pred"][s]["history_without_native"].cuda(),y,m,refs)
