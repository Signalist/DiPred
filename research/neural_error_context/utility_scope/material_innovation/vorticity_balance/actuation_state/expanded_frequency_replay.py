"""Replay frozen estimators on file-held development cases in previously seen Reynolds groups."""

from pathlib import Path

import numpy as np
import pandas as pd

from acquire_poitiers import sha_file
from audit_coverage import SOURCE,label
from fit_horizon_state import save_receipt,verify
from hidden_cache import tensor_keys
from issue_base_broad import original_issued
from measured_replay import observations
from probe_actuation import OUT as PROBE,ROOT,describe,metrics,predict
from ridge_data import FOLDS
from score_components import checked

OUT=ROOT/"expanded_frequency"


def run():
    stored=verify(PROBE)
    coefficients=PROBE/"state.npz"
    assert sha_file(coefficients)==stored["products"][coefficients.name]
    roster=label(checked(SOURCE,"source_roster.csv"))
    prior=original_issued()
    archive,stamp=observations()
    panel=archive["measured_expanded"]
    held=label(panel["rows"])
    assert set(roster.file).isdisjoint(held.file)
    past=panel["x"]
    assert set(tensor_keys(prior["x"])).isdisjoint(tensor_keys(past))
    active,ordered=describe(past,held.rate.to_numpy())
    _,shuffled=describe(past,held.rate.to_numpy(),shuffle=True)
    pieces=[]
    with np.load(coefficients,allow_pickle=False) as book:
        for fold,groups in enumerate(FOLDS):
            eligible=roster[roster.fold.eq(fold)]
            assert set(held.group).issubset(eligible.group) and set(held.group).isdisjoint(groups)
            origin=eligible.drop_duplicates("file")
            row=held.assign(fold=fold,part="expanded_seen_group",frequency_seen=held.forcing_hz.isin(eligible.forcing_hz))
            pieces.append(row.assign(arm="mean",predicted_hz=origin.forcing_hz.mean()))
            for arm,data in (("activity",active),("ordered",ordered),("shuffled",shuffled)):
                state=tuple(book[f"{fold}_{arm}_{i}"] for i in range(4))
                pieces.append(row.assign(arm=arm,predicted_hz=predict(state,data)))
    raw=pd.concat(pieces,ignore_index=True)
    pool=raw.groupby(["part","arm","file","group","rate","boundary"],as_index=False).agg(
        predicted_hz=("predicted_hz","mean"),forcing_hz=("forcing_hz","first"),frequency_seen=("frequency_seen","all"))
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"fold_predictions.csv",index=False)
    pool.to_csv(OUT/"pooled_predictions.csv",index=False)
    table=metrics(pool)
    table.to_csv(OUT/"metrics.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(Path(__file__)),state=sha_file(PROBE/"receipt.json"),data=stamp,
                 originals=len(set(held.file)),windows=len(held),group_held=False,file_held=True,
                 new_native_denoises=0,future_velocity_reads=0,independent_confirmation_opened=0)
    print(table.query("view=='all'").round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
