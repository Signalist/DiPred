"""Verify matched exposures, exact holdout separation and the single-call issue audit."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire import CACHE
from acquire_poitiers import sha_file
from fit_broad_coverage import CONTEXT, OUT, ROOT, TARGETS, TREATMENTS
from fit_coverage_density import OUT as BEFORE
from fit_horizon_state import save_receipt,verify
from issue_base_broad import NATIVE,OUT as LOWER
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked


def audit_schedule(draws, registered, matched_before):
    key = ["fold","step","slot"]
    assert len(draws) == 3*480*8 and not draws.duplicated(key).any()
    dense = draws.wide_index.ne(draws.sparse_index)
    limited = draws.matched_index.ne(draws.sparse_index)
    assert (draws[limited].wide_index == draws[limited].matched_index).all()
    assert not (dense & draws.medium.eq("numerical")).any()
    join = ["fold","file","group","rate","boundary"]
    for column in ("matched","wide"):
        chosen = draws[draws[f"{column}_index"].ne(draws.sparse_index)].rename(
            columns={f"{column}_boundary":"boundary"})
        joined = chosen.merge(registered[join],on=join,validate="many_to_one",how="left",indicator=True)
        assert joined._merge.eq("both").all()
        assert chosen.groupby(["fold","step","file","boundary"]).rate.apply(lambda x: sorted(x)
                                    ).map(lambda a:a==[1,2]).all()
    assert np.array_equal(draws.sparse_index,matched_before.sparse_index)
    old = matched_before.assign(s=matched_before.dense_index.ne(matched_before.sparse_index)).groupby("fold").s.sum()
    assert draws.assign(s=limited).groupby("fold").s.sum().equals(old)
    log = []
    for fold,g in draws.groupby("fold"):
        measured = g[g.medium.eq("measured")]
        prior = matched_before[matched_before.fold.eq(fold)]
        for k in ("legacy","matched","wide"):
            changes = (prior[prior.dense_index.ne(prior.sparse_index)] if k == "legacy" else
                       g[g[f"{k}_index"].ne(g.sparse_index)])
            windows = changes.dense_index.nunique() if k == "legacy" else changes[f"{k}_index"].nunique()
            log.append(dict(fold=fold,scheme=k, measured_examples=len(measured),
                            replacement_examples=len(changes), replacement_share=len(changes)/len(measured),
                            exposed_originals=changes.file.nunique(),fresh_windows=windows))
    return pd.DataFrame(log)


def main():
    base = verify(LOWER)
    stored = verify(NATIVE)
    filled = verify(CONTEXT)
    targets = verify(TARGETS)
    assert base["additional_targets_read"] == filled["additional_targets_read"] == 0
    assert stored["future_targets_read"] == 0 and targets["prior_frame_content_matches"] == 0
    assert all(s["new_confirmation_opened"] == 0 for s in (base,stored,filled,targets))
    for note in (base,stored,targets):
        assert sha_file(CACHE/note["cache"]) == note["tensor"]
    assert targets["issued"] == sha_file(NATIVE/"receipt.json")
    assert filled["binding"]["base"] == sha_file(LOWER/"receipt.json")
    assert filled["binding"]["input"] == sha_file(NATIVE/"receipt.json")
    reg = checked(CONTEXT,"source_roster.csv")
    for fold, groups in enumerate(FOLDS):
        assert set(reg[reg.fold.eq(fold)].group).isdisjoint(groups)
    fitted = OUT/"42"
    stamp = verify(fitted)
    assert stamp["updates"] == 5760 and stamp["new_native_denoises"] == stamp["new_confirmation_opened"] == 0
    spec = fitted/"definition.json"
    assert stamp["definition"] == sha_file(spec)
    assert all(sha_file(ROOT/k) == v for k,v in read_json(spec)["code"].items())
    for key,h in stamp["fits"].items():
        path = fitted/key
        assert sha_file(path/"receipt.json") == h
        model = verify(path)
        assert model["updates"] == 480 and model["examples"] == 3840 and model["parameters"] == 21154
        history = pd.read_csv(path/"train.csv")
        assert history.step.tolist() == list(range(1,481))
        assert history.update_power.iloc[0] == 0 and history.query_grad.iloc[1] > 0
        dev = pd.read_csv(path/"validation.csv")
        assert len(dev) == 50 and dev.max_orthogonal_defect.max()<2e-7
    draws = checked(fitted,"schedule.csv.gz")
    earlier = checked(BEFORE/"42","schedule.csv.gz")
    cover = audit_schedule(draws,reg,earlier)
    assert len(stamp["fits"]) == len(FOLDS)*len(TREATMENTS)*2
    score = ROOT/"scores_42"
    verify(score)
    assert len(list(score.glob("*.png")))==20 and all(Image.open(i).size == (1500,600) for i in score.glob("*.png"))
    curves = checked(score,"curves.csv")
    assert len(curves)==200 and all(g.lead.tolist() == list(range(1,21))
                                   for _,g in curves.groupby(["scope","rate"]))
    live = ROOT/"online/measured_42_wide_dose_paired_error_480"
    issue = verify(live)
    assert issue["native_stages"] == [99,66,33,0] and issue["new_native_denoises"] == 8
    assert issue["future_labels_read"] == issue["new_confirmation_opened"] == 0
    assert issue["forecaster"]["broad_issuer"] == sha_file(ROOT/"issue_broad_coverage.py")
    assert checked(live,"windows.csv").rms_delta_m_s.max()<2e-4
    directory = ROOT/"verified"
    directory.mkdir(exist_ok=True)
    cover.to_csv(directory/"exposure.csv",index=False)
    save_receipt(directory,"receipt.json",code=sha_file(Path(__file__)),fitted=sha_file(fitted/"receipt.json"),
                 context=sha_file(CONTEXT/"receipt.json"),scored=sha_file(score/"receipt.json"),
                 issue=sha_file(live/"receipt.json"))
    print(cover.round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
