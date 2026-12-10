"""Test matched measured, numerical and mixed source coverage for the same fine head."""

from dataclasses import fields
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from actual_transfer_model import Issuance
from data_band import MatchedWindows
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_predictor_span import predict, restore
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids, ordered_draws
from repeat_fine_query import train
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
ROLES = ("measured","mixed","numerical")
STEPS = (240,480)


def meld(left,right):
    merged = {f.name:torch.cat((getattr(left,f.name),getattr(right,f.name))) for f in fields(Issuance)}
    return Issuance(**merged)


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    path = ROOT/"coverage"
    path.mkdir(exist_ok=True)
    definition = path/"definition.json"
    names = ("COVERAGE.md","fit_fine_coverage.py","fine_query.py","repeat_fine_query.py")
    ident = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=42,budget=480,
                 definitions={str((ROOT/n).relative_to(ROOT.parent)):sha_file(ROOT/n) for n in names},
                 arms=list(ROLES),steps=list(STEPS))
    if not definition.exists():
        write(definition,ident)
    assert read_json(definition) == ident
    scores, proofs, roster = [], {}, []
    for fold in range(len(FOLDS)):
        real, calc, targets, groups, _, cutoff, *_ = bank.fold(fold)
        base, proxy = strategy("measured",fold,42,cutoff)
        experts = [load(root/str(fold)/"pair_mse",960) for root in (NATIVE_FITS,HISTORY_FITS)]
        coefs = coefficients(fold)
        n_real = len(real.data["rows"])
        listing = matched_ids(groups,n_real)
        rids = listing["measured"]
        nids = [k-n_real for k in listing["numerical"]]
        r = input_bundle(real,rids,archive,base,proxy,experts,coefs,fold)
        n = input_bundle(calc,nids,archive,base,proxy,experts,coefs)
        query = design(meld(r,n),verify=True)["fine_actual"]
        actual = torch.cat((real.data["y"][rids],calc.data["y"][nids]))
        remap = {old:new for new,old in enumerate(listing["mixed"])}
        schedule = ordered_draws(groups,n_real,480,220+fold)
        identities = []
        for domain,panel,indices in (("measured",real,rids),("numerical",calc,nids)):
            identity = tensor_keys(panel.data["x"][indices])
            identities.extend(identity)
            table = panel.data["rows"].iloc[indices][["file","group","boundary","rate"]]
            roster.extend(table.assign(fold=fold,domain=domain,observation_sha256=identity).to_dict("records"))
        seen = set(identities)
        held = []
        for target in targets:
            assert seen.isdisjoint(tensor_keys(target.data["x"]))
            legal = input_bundle(target,slice(None),archive,base,proxy,experts,coefs)
            held.append((target,design(legal)["fine_actual"]))
            records(scores,target,fold,"frozen",0,42,legal.centers[:,0].cpu())
        for role in ROLES:
            arm = f"source_{role}"
            draws = [([remap[k] for k in picked],None,None) for picked in schedule[role]]
            out = path/str(fold)/arm
            train(out,query,actual,draws,held,42,STEPS,sha_file(definition))
            proofs[f"{fold}/{arm}"] = sha_file(out/"receipt.json")
            for step in STEPS:
                model = restore(out,step)
                for panel,x in held:
                    result = predict(model,x,0,"inverse_span")[0]
                    records(scores,panel,fold,arm,step,42,result.cpu())
            print(f"Fold {fold} {arm} complete",flush=True)
        write(path/f"order_{fold}.json",schedule)
    physical = with_columns(pd.DataFrame(scores))
    key = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not physical.duplicated(key+["lead"]).any() and physical.groupby(key).lead.nunique().eq(20).all()
    physical.to_csv(path/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(roster).to_csv(path/"source.csv",index=False)
    save_receipt(path,"receipt.json",definition=sha_file(definition),fits=proofs,updates=480*len(proofs),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
