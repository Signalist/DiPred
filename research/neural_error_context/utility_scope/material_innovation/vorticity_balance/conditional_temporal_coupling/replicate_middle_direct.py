"""Replicate the matched direct competitor on the expanded measured time coverage."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file,write
from build_direct_oof import data_source,fold_data
from episode_data import Support
import fit_operator
from fit_measured_scope import OUT as BASE,SEEDS,STEPS,combine,design,format_inputs,part,with_columns
from fit_middle_coverage import OUT as SCREEN,match_orders
from fit_signed_state import inputs,readouts,schedule
from issue_middle_source import ANCHORS,ISSUE,TARGET,checked
from physical_scores import fit_scores
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked as table
from score_external import GZIP
from verify_middle_content import CONTENT

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"direct_replication"
MODES = ("mixed_direct_signed","mixed_direct_motion","mixed_direct_mispaired","mixed_direct_blank")


def draws(donor,transferred,fold,seed):
    registered = match_orders(donor,transferred,fold)
    if seed==42:
        return registered["mixed"]
    relation = {}
    for a,b in zip(registered["endpoint"],registered["middle"]):
        relation.update(zip(a,b))
    assert len(relation)==len(donor["rows"])
    seed_draw = schedule(donor,list(range(len(donor["rows"]))),seed+fold)
    rng = np.random.default_rng(41935+fold)
    result = []
    for batch in seed_draw:
        row = []
        for i,j in zip(batch[::2],batch[1::2]):
            row.extend((relation[i],relation[j]) if rng.integers(2) else (i,j))
        result.append(row)
    used = pd.concat((donor["rows"],transferred["rows"]),ignore_index=True)
    for a,b in zip(seed_draw,result):
        assert used.iloc[a][["file","rate"]].reset_index(drop=True).equals(used.iloc[b][["file","rate"]].reset_index(drop=True))
    return result


def run():
    verify = read_json(CONTENT)
    assert verify["unique_vector_frames"]==3600 and verify["targets"]==sha_file(TARGET)
    labels,anchors,issued = (checked(q) for q in (TARGET,ANCHORS,ISSUE))
    assert labels["rows"]==anchors["rows"]==issued["rows"]
    panels,groups,archive = data_source()
    mid = dict(x=issued["x"],y=labels["y"],refs=issued["refs"],rows=pd.DataFrame(issued["rows"]))
    design(mid,anchors["anchors"],Support())
    old42 = table(SCREEN,"physical_leads.csv.gz")
    use42 = ("mixed_direct_motion","mixed_direct_blank")
    proved = read_json(SCREEN/"receipt.json")
    fit_operator.STEPS=STEPS
    for seed in SEEDS:
        out = OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        lock = out/"definition.json"
        arms = tuple(a for a in MODES if seed!=42 or a not in use42)
        note = dict(code=sha_file(__file__),trainer=sha_file(fit_operator.__file__),
                    protocol=sha_file(ROOT/"DIRECT_REPLICATION_PROTOCOL.md"),provenance=archive,
                    data=sha_file(CONTENT),screen=sha_file(SCREEN/"receipt.json"),
                    prior=sha_file(BASE/str(seed)/"receipt.json"),arms=list(arms),steps=list(STEPS),seed=seed)
        if not lock.exists():
            write(lock,note)
        assert read_json(lock)==note
        scores,ledger = [],{}
        for fold,h in enumerate(groups):
            p,observed,legal,ids,scope = fold_data(panels,h,fold)
            selection,_ = fold_arrays(mid["rows"].to_dict("records"),h)
            source = part(mid,selection,fold if fold<len(FOLDS) else 0)
            train = combine(p,source)
            order = draws(p,source,fold,seed)
            for shared in use42:
                key = f"{fold}/{shared}"
                assert sha_file(SCREEN/key/"receipt.json")==proved["fits"][key]
                if seed==42:
                    assert read_json(SCREEN/key/"order.json")==order
            y = inputs(observed,ids)
            for arm in arms:
                typ = arm.rsplit("_",1)[-1]
                train_data,test_data = format_inputs(train,typ),format_inputs(legal,typ)
                mode = "solve_blank" if typ=="blank" else "solve_aligned"
                tag = f"{fold}/{arm}"
                save = out/tag
                fit_operator.train_model(train_data,mode,seed,order,save,sha_file(lock),False)
                ledger[tag]=sha_file(save/"receipt.json")
                for step in STEPS:
                    field = fit_operator.predict(fit_operator.restore(save,step),test_data,list(range(len(ids))),mode)
                    scores.extend(dict(r,scope=scope) for r in readouts(y,field,arm,step,seed,"measured",fold))
                print(seed,fold,arm,"verified matched direct replication",flush=True)
        frame = with_columns(pd.DataFrame(scores))
        if seed==42:
            frame = pd.concat((frame,old42[old42.arm.isin(use42)]),ignore_index=True)
        raw = out/"physical_leads.csv.gz"
        index = ["scope","file","boundary","rate","arm","checkpoint"]
        assert not frame.duplicated(index+["lead"]).any() and frame.groupby(index).lead.nunique().eq(20).all()
        frame.to_csv(raw,index=False,compression=GZIP)
        write(out/"receipt.json",dict(definition=sha_file(lock),fits=ledger,updates=len(ledger)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={raw.name:sha_file(raw)}))
    rows = []
    baselines = ("expanded_signed","expanded_motion","expanded_blank","source_oof_simplex","measured_mean","native","simple_refit")
    for seed in SEEDS:
        rows.append(table(OUT/str(seed),"physical_leads.csv.gz"))
        rows.append(table(BASE/str(seed),"physical_leads.csv.gz").query("arm in @baselines"))
    frame = pd.concat(rows,ignore_index=True)
    pairs = [(a,b) for a in MODES for b in baselines]
    pairs += [("mixed_direct_signed",r) for r in MODES[1:]]
    pairs.append(("mixed_direct_motion","mixed_direct_blank"))
    result = fit_scores(frame,pairs,STEPS)
    dest = OUT/"score"
    dest.mkdir(exist_ok=True)
    result.to_csv(dest/"paired.csv",index=False)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits={str(s):sha_file(OUT/str(s)/"receipt.json") for s in SEEDS},
           new_native_denoises=0,new_confirmation_opened=0,products={"paired.csv":sha_file(dest/"paired.csv")}))
    print(result.query("view=='full'&rate==0&checkpoint==480&metric=='mse'&arm in ['mixed_direct_signed','mixed_direct_motion']")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
