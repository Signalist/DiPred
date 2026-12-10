"""Audit the input boundary, identical sampling exposure, and primary outcome artifacts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file
from capture_density import CACHE_RECORD
from density_model import ARMS,DENSITIES
from fit_coverage_density import OUT,ROOT
from fit_horizon_state import save_receipt,verify
from prepare_density import ISSUED,TARGET
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked


def audit_schedule(path, anchors):
    order = checked(path,"schedule.csv.gz")
    key = ["fold","step","slot"]
    assert len(order) == 3*480*8 and not order.duplicated(key).any()
    assert order.groupby(["fold","step"]).medium.apply(lambda x: x.eq("measured").sum()).eq(4).all()
    altered = order.sparse_index.ne(order.dense_index)
    assert order.loc[altered,"medium"].eq("measured").all()
    assert order.loc[altered,"dense_boundary"].ne(order.loc[altered,"sparse_boundary"]).all()
    assert order.loc[~altered,"dense_boundary"].eq(order.loc[~altered,"sparse_boundary"]).all()
    subset = order[altered]
    assert subset.groupby(["fold","step"]).size().eq(2).all()
    assert subset.groupby(["fold","step"]).rate.apply(lambda x: sorted(x)).map(lambda x: x == [1,2]).all()
    match = ["fold","file","group","rate","boundary"]
    replacements = subset.rename(columns={"dense_boundary":"boundary"}).merge(
        anchors[match], on=match,how="left",validate="many_to_one",indicator=True)
    assert replacements._merge.eq("both").all()
    summary = []
    for fold,t in order.groupby("fold"):
        hit = t[t.sparse_index.ne(t.dense_index)]
        originals = t[t.medium.eq("measured")]
        summary.append(dict(fold=fold, eligible_files=anchors[anchors.fold.eq(fold)].file.nunique(),
                            source_files=originals.file.nunique(), measured_examples=len(originals),
                            replacements=len(hit), replacement_fraction=len(hit)/len(originals),
                            distinct_added_windows=hit.dense_index.nunique(),
                            distinct_matched_windows=t.sparse_index.nunique(),
                            distinct_dense_windows=t.dense_index.nunique()))
    return pd.DataFrame(summary)


def run(seeds):
    capture = verify(CACHE_RECORD)
    assert capture["targets_read"] == capture["new_confirmation_opened"] == 0
    assert capture["source"] == sha_file(ISSUED)
    assert capture["stages"] == [99,66,33,0] and capture["windows"] == 128
    assert capture["new_native_denoises"] == 512
    native = checked(CACHE_RECORD,"windows.csv")
    assert native.native_rms_m_s.max()<2e-4 and native.file.nunique()==16
    original = verify(ROOT/"anchors")
    assert original["density"] == sha_file(ISSUED) and original["added_targets_read"] == 0
    assert original["code"] == sha_file(ROOT/"density_inputs.py")
    anchors = checked(ROOT/"anchors","anchor_manifest.csv")
    for fold, held in enumerate(FOLDS):
        assert set(anchors[anchors.fold.eq(fold)].group).isdisjoint(held)
    assert read_json(TARGET)["issue"] == sha_file(ISSUED)
    summaries, fits = [], {}
    for seed in seeds:
        path = OUT/str(seed)
        note = verify(path)
        assert note["updates"] == 5760 and len(note["fits"]) == 12
        assert note["new_native_denoises"] == note["new_confirmation_opened"] == 0
        assert note["definition"] == sha_file(path/"definition.json")
        for k,v in read_json(path/"definition.json")["code"].items():
            assert v == sha_file(ROOT/k)
        fits[str(seed)] = sha_file(path/"receipt.json")
        summaries.append(audit_schedule(path,anchors).assign(seed=seed))
        for folder, digest in note["fits"].items():
            p = path/folder
            assert sha_file(p/"receipt.json") == digest
            model = verify(p)
            assert model["parameters"] == 21154 and model["examples"] == 3840
            train = pd.read_csv(p/"train.csv")
            assert np.isfinite(train.to_numpy()).all()
            assert train.step.tolist() == list(range(1,481))
            assert train.update_power.iloc[0] == 0 and train.query_grad.iloc[1] > 0
            validation = pd.read_csv(p/"validation.csv")
            assert len(validation) == 50 and validation.max_orthogonal_defect.max()<2e-7
    name = "_".join(map(str,seeds))
    main = ROOT/("scores_"+name)
    files = list(main.glob("*.png"))
    verify(main)
    assert len(files)==20 and all(Image.open(p).size == (1500,600) for p in files)
    x = checked(main,"curves.csv")
    assert len(x)==200 and all(r.lead.tolist()==list(range(1,21)) for _,r in x.groupby(["scope","rate"]))
    audit = ROOT/"online/measured_42_dense_paired_error_480"
    issue = verify(audit)
    assert issue["native_stages"] == [99,66,33,0] and issue["new_native_denoises"] == 8
    assert issue["future_labels_read"] == issue["new_confirmation_opened"] == 0
    assert issue["forecaster"]["coverage_issuer"] == sha_file(ROOT/"issue_coverage_density.py")
    assert len(checked(audit,"windows.csv")) == 2
    d = ROOT/("verified_"+name)
    d.mkdir(exist_ok=True)
    report = pd.concat(summaries,ignore_index=True)
    report.to_csv(d/"exposure.csv",index=False)
    manifest = ROOT/("directional_"+name)/"receipt.json"
    assert sha_file(manifest)
    save_receipt(d,"receipt.json",code=sha_file(Path(__file__)),fits=fits,
                 scoring=sha_file(main/"receipt.json"),directional=sha_file(manifest),audit=sha_file(audit/"receipt.json"))
    print(report.round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(cli.parse_args().seeds)
