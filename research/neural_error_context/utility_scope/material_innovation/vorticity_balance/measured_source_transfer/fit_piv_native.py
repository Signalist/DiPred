"""Test native query timing and genuinely zero-native measured correction."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_direct_oof import data_source, fold_data
import fit_operator
from fit_operator import predict, restore
from fit_measured_scope import OUT as BASE, SEEDS, STEPS, with_columns
from fit_signed_state import inputs, readouts, schedule
from regime_data import HISTORY
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"piv_native"
ARMS=("native_mean_signed","native_reversed_signed","strict_signed","strict_blank")


def intervention(part, name):
    if name.startswith("strict"):
        return part
    a,e,q,d=part["features"]
    z=d.clone()
    gap=d[:,8:10]
    if name=="native_mean_signed":
        z[:,8:10]=gap.sinh().mean(dim=2,keepdim=True).asinh().expand_as(gap)
    else:
        z[:,8:10]=gap.flip(dims=(2,))
    return dict(part,features=(a,e,q,z))


def run():
    panels, groups, evidence=data_source()
    strict = {name:dict(p, anchors=[a.flip(dims=(1,)) for a in p["anchors"]],
                        refs=dict(p["refs"],native=p["refs"][HISTORY])) for name,p in panels.items()}
    fit_operator.STEPS=STEPS
    for seed in SEEDS:
        before=BASE/str(seed)
        raw=read_json(before/"receipt.json")
        target=OUT/str(seed)
        target.mkdir(parents=True,exist_ok=True)
        spec=target/"definition.json"
        ident=dict(code=sha_file(__file__), protocol=sha_file(ROOT/"MEASURED_NATIVE_PROTOCOL.md"),
                   baseline=sha_file(before/"receipt.json"), data=evidence,
                   trainer=sha_file(fit_operator.__file__), arms=list(ARMS), seed=seed, steps=list(STEPS))
        if spec.exists():
            assert read_json(spec)==ident
        else:
            write(spec,ident)
        rows,fits=[],{}
        roster=checked(before,"source_roster.csv")
        for fold,held in enumerate(groups):
            c, test, legal, ids, scope=fold_data(panels,held,fold)
            s, _, none, same, _=fold_data(strict,held,fold)
            assert ids==same
            keys=["file","group","boundary","rate"]
            assert c["rows"][keys].equals(s["rows"][keys])
            assert c["rows"][keys].reset_index(drop=True).equals(
                roster[roster.fold.eq(fold)&roster.pool.eq("wide")][keys].reset_index(drop=True))
            assert not s["features"][-1][:,8:10].any() and not none["features"][-1][:,8:10].any()
            past=before/str(fold)/"expanded_signed"
            assert sha_file(past/"receipt.json")==raw["fits"][f"{fold}/expanded_signed"]
            draws=schedule(c,list(range(len(c["rows"]))),seed+fold)
            assert draws==read_json(past/"order.json")
            labels=inputs(test,ids)
            for arm in ARMS:
                key=f"{fold}/{arm}"
                donor=s if arm.startswith("strict") else c
                actual=none if arm.startswith("strict") else legal
                fmt="solve_blank" if arm.endswith("blank") else "solve_aligned"
                data=intervention(donor,arm)
                eval_=intervention(actual,arm)
                p=target/key
                fit_operator.train_model(data,fmt,seed,draws,p,sha_file(spec),False)
                fits[key]=sha_file(p/"receipt.json")
                for step in STEPS:
                    forecast=predict(restore(p,step),eval_,list(range(len(ids))),fmt)
                    rows.extend(dict(r,scope=scope) for r in readouts(labels,forecast,arm,step,seed,"measured",fold))
                print(seed,fold,arm,"native test complete",flush=True)
        q=with_columns(pd.DataFrame(rows))
        keys=["scope","file","group","boundary","rate","arm","checkpoint"]
        assert not q.duplicated(keys+["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
        artifact=target/"physical_leads.csv.gz"
        q.to_csv(artifact,index=False,compression=GZIP)
        write(target/"receipt.json",dict(definition=sha_file(spec),fits=fits,updates=len(fits)*480,
              new_native_denoises=0,new_confirmation_opened=0,products={artifact.name:sha_file(artifact)}))


if __name__=="__main__":
    run()
