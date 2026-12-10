"""Train matched expert mixtures with restricted direct Native query channels."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from conditioned_model import describe, prepare
from data_band import MatchedWindows
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import PREVIOUS, ROOT, STEPS, metadata
from fit_episode import strategy
from fit_experts import initial, predict, restore, train
from fit_fine_coverage import meld
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ARMS = ("expert_coarse_native","expert_history_query")
OUTPUT = ROOT/"query_fits"


def build(data, scale, meta, check=False):
    q = design(data,verify=check)
    default = q["fine_actual"]
    x = default.query
    alternate = torch.cat((x[:,:12],x[:,14:16],x[:,14:]),dim=1)
    if check:
        assert torch.equal(x[:,:12],alternate[:,:12]) and torch.equal(x[:,14:],alternate[:,14:])
        assert torch.equal(x[:,14:16],alternate[:,12:14])
        assert not torch.equal(x[:,12:14],alternate[:,12:14])
    common = prepare(default,describe(data.past,data.sound,data.movement),scale,meta)
    return {
        "expert_coarse_native":replace(common,fine=q["fine_coarse_native"]),
        "expert_history_query":replace(common,fine=replace(default,query=alternate)),
    }


def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    prior = PREVIOUS/"coverage"
    source = verify(prior)
    norm = ROOT/"fits"/"42"
    baseline = verify(norm)
    experts = ROOT/"expert_fits"/"42"
    OUTPUT.mkdir(exist_ok=True)
    definition = OUTPUT/"definition.json"
    programs = ("NATIVE.md","fit_expert_query.py","fit_experts.py","experts_model.py","conditioned_model.py")
    note = dict(source=bank.provenance,native=sha_file(RECORD/"receipt.json"),seed=42,steps=list(STEPS),
                arms=list(ARMS),source_coverage=sha_file(prior/"receipt.json"),base=sha_file(norm/"receipt.json"),
                complete_input_experts=sha_file(experts/"receipt.json"),
                code={name:sha_file(ROOT/name) for name in programs})
    if not definition.exists():
        write(definition,note)
    assert note == read_json(definition)
    result,terms,fits = [],[],{}
    for fold in range(len(FOLDS)):
        a,b,targets,match,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        heads = [load(root/str(fold)/"pair_mse",960) for root in (NATIVE_FITS,HISTORY_FITS)]
        coefs = coefficients(fold)
        size = len(a.data["rows"])
        ids = matched_ids(match,size)
        real,calc = ids["measured"],[j-size for j in ids["numerical"]]
        data = meld(input_bundle(a,real,archive,base,proxy,heads,coefs,fold),
                    input_bundle(b,calc,archive,base,proxy,heads,coefs))
        meta = pd.concat((metadata(a,real,"measured"),metadata(b,calc,"numerical")),ignore_index=True)
        truth = torch.cat((a.data["y"][real],b.data["y"][calc]))
        stat_file = norm/f"stats_{fold}.json"
        assert sha_file(stat_file) == baseline["products"][stat_file.name]
        stats = read_json(stat_file)
        scale = tuple(data.past.new_tensor(stats[k]) for k in ("center","scale"))
        train_packs = build(data,scale,meta,check=True)
        book = prior/f"order_{fold}.json"
        assert sha_file(book) == source["products"][book.name]
        lookup = {k:i for i,k in enumerate(ids["mixed"])}
        schedule = [[lookup[i] for i in row] for row in read_json(book)["mixed"]]
        assert len(schedule) == 480
        seen = set(tensor_keys(a.data["x"][real])+tensor_keys(b.data["x"][calc]))
        held = {arm:[] for arm in ARMS}
        for panel in targets:
            assert seen.isdisjoint(tensor_keys(panel.data["x"]))
            category = "measured" if panel.scope.startswith("measured") else "numerical"
            legal = input_bundle(panel,slice(None),archive,base,proxy,heads,coefs)
            records(result,panel,fold,"frozen",0,42,legal.centers[:,0].cpu())
            for arm,pack in build(legal,scale,metadata(panel,slice(None),category)).items():
                held[arm].append((panel,pack))
        states = initial(fold)
        for arm in ARMS:
            target = OUTPUT/str(fold)/arm
            train(target,train_packs[arm],truth,schedule,held[arm],42,"expert_aligned",states,sha_file(definition))
            fits[f"{fold}/{arm}"] = sha_file(target/"receipt.json")
            for step in STEPS:
                model = restore(target,step,states)
                for panel,pack in held[arm]:
                    value,delta,_ = predict(model,pack,"expert_aligned")
                    records(result,panel,fold,arm,step,42,value.cpu())
                    if step == 480:
                        signed_rows(terms,panel,arm,"source_inverse",fold,42,step,value.cpu(),delta.cpu())
            print(f"Fold {fold} {arm} passed",flush=True)
    physical = with_columns(pd.DataFrame(result))
    keys = ["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not physical.duplicated(keys+["lead"]).any() and physical.groupby(keys).lead.nunique().eq(20).all()
    physical.to_csv(OUTPUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(OUTPUT/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(OUTPUT,"receipt.json",definition=sha_file(definition),fits=fits,updates=480*len(fits),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
