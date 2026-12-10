"""Freeze the broader source contexts while the new supervision remains closed."""

from dataclasses import fields
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from build_direct_oof import OUT as GROUPS
from data_band import MatchedWindows
from density_inputs import CoverageSource, DensityArchive
from density_model import CoverageInputs, prepare, with_query
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from hidden_cache import HiddenArchive, tensor_keys
from issue_base_broad import NATIVE, OUT as LOWER, load_anchors, original_issued
from pair_model import PairInputs
from ridge_data import FOLDS
from score_components import checked
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"context"


class BroadStages(DensityArchive):
    def __init__(self, windows, keys):
        self.slots = {key:i for i,key in enumerate(keys)}
        self.clean = windows["clean"]
        self.hidden = windows["hidden"]
        self.original = HiddenArchive()


class BroadSource(CoverageSource):
    def __init__(self):
        self.windows = original_issued()
        self.windows["anchors"] = load_anchors()
        self.rows = pd.DataFrame(self.windows["rows"])
        self.keys = tensor_keys(self.windows["x"])
        assert len(set(self.keys)) == len(self.keys)
        self.archive = BroadStages(self.windows, self.keys)
        self.splits = checked(GROUPS,"nested_groups.csv")


def encode(prepared):
    pair = {f.name:getattr(prepared.pair,f.name).cpu() for f in fields(PairInputs) if f.name != "item"}
    query = tuple(x.cpu() for x in prepared.pair.item.base.fine.fields)
    return dict(pair=pair,query=query,axes=prepared.axes.cpu())


def load_context(fold, device):
    note = verify(OUT)
    child = note["folds"][str(fold)]
    path = CACHE/child["cache"]
    assert child["sha256"] == sha_file(path)
    raw = torch.load(path,map_location="cpu",weights_only=True)
    pair = PairInputs(item=with_query(tuple(x.to(device) for x in raw["query"])),
                      **{k:v.to(device) for k,v in raw["pair"].items()})
    return CoverageInputs(pair,raw["axes"].to(device)), raw["source_indices"]


@torch.no_grad()
def run():
    if (OUT/"receipt.json").is_file():
        for fold in range(len(FOLDS)):
            load_context(fold,"cpu")
        return
    OUT.mkdir(exist_ok=True)
    source = BroadSource()
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts, aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    design = dict(input=sha_file(NATIVE/"receipt.json"),base=sha_file(LOWER/"receipt.json"),
                  experts=sha_file(EXPERTS/"receipt.json"), aux=sha_file(AUX/"receipt.json"),
                  schedule=sha_file(COVERAGE/"receipt.json"),measured=bank.provenance,
                  code=sha_file(__file__))
    fold_rows, tags = [], {}
    for fold, group in enumerate(FOLDS):
        pack, p_new, x_new, rows, ids, roster, old_measured = source.added(bank,fold)
        old,y,_,_ = batches(bank,archive,fold,coverage,basis,experts,held=False)
        p_old = issued(old,torch.arange(len(y),device=y.device))
        difference = old_measured-p_old[roster.medium.eq("measured").to_numpy()]
        error = float(difference.square().mean((1,2,3,4)).sqrt().max())
        assert error < 3e-6 and difference.abs().max() < 3e-5
        assert set(rows.group).isdisjoint(group)
        inputs = prepare(pack,p_new,x_new,auxiliary(fold,aux))
        frozen = encode(inputs)
        frozen["source_indices"] = [int(i) for i in ids]
        name = f"broader-development-context-{design['input'][:16]}-{design['code'][:12]}-fold{fold}.pt"
        path = CACHE/name
        temporary = path.with_suffix(".partial")
        torch.save(frozen,temporary)
        temporary.replace(path)
        tags[str(fold)] = dict(cache=name,sha256=sha_file(path),old_anchor_rms_m_s=error,
                               windows=len(inputs),originals=rows.file.nunique())
        fold_rows.append(rows.assign(fold=fold,source_row=ids,forecast_sha256=tensor_keys(p_new),
                        observed_sha256=[source.keys[i] for i in ids]))
        print(f"Fold {fold}: frozen p for {len(inputs)} windows on {rows.file.nunique()} "
              f"originals; sparse anchor max RMS {error:.3g} m/s",flush=True)
    pd.concat(fold_rows,ignore_index=True).to_csv(OUT/"source_roster.csv",index=False)
    save_receipt(OUT,"receipt.json",binding=design,folds=tags,additional_targets_read=0,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
