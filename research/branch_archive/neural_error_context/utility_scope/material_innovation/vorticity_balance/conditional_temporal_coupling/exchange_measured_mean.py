"""Compare fixed mean and dynamic forecast components on both used PIV panels."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from build_direct_oof import data_source,fold_data
from fit_measured_activity import OUT as FIRST,restore
from fit_measured_scope import OUT as BASE,SEEDS,with_columns
from fit_operator import predict as direct_predict,restore as restore_direct
from fit_signed_state import inputs,readouts
from measured_activity import predict
from physical_scores import fit_scores
from replicate_activity import OUT as ACTIVITY,transform
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"mean_exchange"
CONTROLS = ("ordinary_ridge","fixed_direct","scale_motion")


@torch.no_grad()
def exchange(one,two):
    shift = one.mean(dim=2,keepdim=True)-two.mean(dim=2,keepdim=True)
    return one-shift,two+shift


def names(control):
    return f"{control}_mean_signed_dynamic",f"signed_mean_{control}_dynamic"


def run():
    panels,groups,identity = data_source()
    OUT.mkdir(exist_ok=True)
    old = [BASE/str(s) for s in SEEDS]
    activated = [ACTIVITY/str(s) for s in SEEDS]
    source = [sha_file(p/"receipt.json") for p in old+activated]
    proof = OUT/"definition.json"
    data = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"EXCHANGE_PROTOCOL.md"),
                archive=identity,first=sha_file(FIRST/"receipt.json"),models=source,steps=480)
    if not proof.exists():
        write(proof,data)
    assert read_json(proof)==data
    rows = []
    definitions = checked(FIRST,"fit_activity.csv").set_index("fold")
    for fold,held in enumerate(groups):
        _,panel,legal,ids,scope = fold_data(panels,held,fold)
        scales = legal["c"].new_tensor(definitions.loc[fold,["fast","slow"]].tolist())
        tags = []
        for seed,baseline,trained in zip(SEEDS,old,activated):
            types = {"ordinary_ridge":legal["refs"]["ordinary_ridge"].cpu()}
            source = FIRST if seed==42 else trained
            receipt = read_json(source/"receipt.json")
            for arm in ("scale_signed","scale_motion"):
                key = f"{fold}/{arm}"
                saved = source/key
                assert sha_file(saved/"receipt.json")==receipt["fits"][key]
                types[arm] = predict(restore(saved,480),transform(legal,scales,arm))
            key = f"{fold}/expanded_blank"
            assert sha_file(baseline/key/"receipt.json")==read_json(baseline/"receipt.json")["fits"][key]
            types["fixed_direct"] = direct_predict(restore_direct(baseline/key,480),legal,list(range(len(ids))),
                                                   "solve_blank")
            for ctrl in CONTROLS:
                for a,v in zip(names(ctrl),exchange(types["scale_signed"],types[ctrl])):
                    types[a] = v
            tags.append((seed,types))
        batch = inputs(panel,ids)
        for seed,types in tags:
            for arm,field in types.items():
                rows.extend(dict(x,scope=scope) for x in readouts(batch,field,arm,480,seed,"measured",fold))
        print(fold,scope,len(ids),"fixed exchange recorded",flush=True)
    result = with_columns(pd.DataFrame(rows))
    fields = ["scope","fold","seed","file","boundary","rate","arm"]
    assert not result.duplicated(fields+["lead"]).any() and result.groupby(fields).lead.nunique().eq(20).all()
    ledger = result.groupby(fields)[["mse","mean_field","dynamic"]].mean()
    defect = (ledger.mse-ledger.mean_field-ledger.dynamic).abs().max()
    assert defect<1e-8
    pairs = []
    for rival in CONTROLS:
        hybrids = names(rival)
        pairs.extend((a,b) for a in (*hybrids,"scale_signed") for b in (rival,"scale_signed") if a!=b)
    scores = fit_scores(result,pairs,(480,))
    csvs = {"physical_leads.csv.gz":result,"paired.csv":scores}
    for name,row in csvs.items():
        row.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(proof),max_mse_decomposition_m2_s2=float(defect),
          new_native_denoises=0,new_confirmation_opened=0,products={x:sha_file(OUT/x) for x in csvs}))
    k = scores.query("view=='full' & metric=='mse' & rate==0 & reference=='ordinary_ridge'")
    print(k[["scope","arm","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
