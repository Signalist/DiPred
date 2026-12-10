"""Bind the expanded source windows to the existing frozen lower-level forecast."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file
from fit_horizon_state import save_receipt, verify
from hidden_cache import tensor_keys
from issue_centres import identity
from issue_more_observed import OUT as NATIVE
from prepare_density import train_anchors
from ridge_data import FOLDS
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "base_issued"


def original_issued():
    receipt = verify(NATIVE)
    path = CACHE/receipt["cache"]
    assert sha_file(path) == receipt["tensor"]
    assert receipt["future_targets_read"] == receipt["new_confirmation_opened"] == 0
    assert receipt["design"]["single_trajectory"] and receipt["design"]["stages"] == [99,66,33,0]
    data = torch.load(path, map_location="cpu", weights_only=False)
    assert set(data) == {"x","native","clean","hidden","rows"}
    assert len({r["file"] for r in data["rows"]}) == 30 and len(data["rows"]) == len(data["x"]) == 240
    return data


def load_anchors():
    receipt = verify(OUT)
    assert receipt["native_receipt"] == sha_file(NATIVE/"receipt.json") and receipt["additional_targets_read"] == 0
    path = CACHE/receipt["cache"]
    assert sha_file(path) == receipt["tensor"]
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def run():
    if (OUT/"receipt.json").is_file():
        load_anchors()
        return
    data = original_issued()
    anchors = train_anchors(data["x"],data["native"],data["rows"])
    rows = pd.DataFrame(data["rows"])
    keys = tensor_keys(data["x"])
    audit = []
    for fold, groups in enumerate(FOLDS):
        selected = anchors[str(fold)]["indices"]
        assert rows.iloc[selected].group.isin(groups).sum() == 0
        assert all(fold in data["rows"][i]["training_folds"] for i in selected)
        assert len(selected) == len(anchors[str(fold)]["fields"]) == 192
        audit.append(rows.iloc[selected].assign(source_row=selected, fold=fold,
                     observation_sha256=[keys[i] for i in selected],
                     history_adjusted_native_sha256=tensor_keys(anchors[str(fold)]["fields"][:,0])))
    OUT.mkdir(exist_ok=True)
    path = CACHE/f"broader-development-{sha_file(NATIVE/'receipt.json')[:20]}-base.pt"
    save(anchors,path)
    pd.concat(audit, ignore_index=True).to_csv(OUT/"anchors.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),native_receipt=sha_file(NATIVE/"receipt.json"),
                 frozen_reference=identity(),cache=path.name,tensor=sha_file(path),
                 fold_windows={k:len(v["indices"]) for k,v in anchors.items()},additional_targets_read=0,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
