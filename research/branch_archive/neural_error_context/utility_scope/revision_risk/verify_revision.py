"""Validate original-file splits, weights, physical decomposition and native call budgets."""

import argparse
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fit_revision import SCREEN
from issue_revision import RevisionIssue
from kinematics_data import digest
from revision_data import ARCHIVE, COUNTS, HERE, ROLES
from revision_model import ARMS
from score_directions import IDS


def read(file):
    return json.loads(file.read_text())


def verify_issues():
    entries = []
    for role in ROLES:
        doc = read(ARCHIVE/f"{role}.json")
        raw = ARCHIVE/f"{role}_inventory.csv"
        table = pd.read_csv(raw)
        assert doc["original_files"]==COUNTS[role]==table.file.nunique()
        assert doc["windows"]==len(table)==3*COUNTS[role]
        assert doc["native_denoises"]==4*len(table) and doc["calls_per_window"]==4
        assert doc["input_sha"]==digest(raw)
        assert doc["identity"]["input_code"]==digest(HERE/"revision_data.py")
        entries.append(table)
    all_rows = pd.concat(entries,ignore_index=True)
    split = all_rows.role.isin(["fit","sim_fit"])
    assert not all_rows.duplicated(["role","domain","file","origin"]).any()
    for k in ("x_sha","y_sha"):
        assert set(all_rows[split][k]).isdisjoint(all_rows[~split][k])
    assert set(zip(all_rows[split].domain,all_rows[split].file)).isdisjoint(zip(all_rows[~split].domain,all_rows[~split].file))
    pairs = pd.read_csv(ARCHIVE/"same_time_leads.csv.gz")
    assert len(pairs)==17136 and ((pairs.older_lead-pairs.newer_lead)==pairs["shift"]).all()
    assert (pairs.old_mse-pairs.new_mse-2*pairs.update_alignment+pairs.update_energy).abs().max()<2e-8
    exact = pd.read_csv(ARCHIVE/"complete_leads.csv.gz")
    assert len(exact)==79560 and exact.groupby(["role","file","shift","predictor"]).lead.nunique().eq(20).all()


def replay(root):
    online = read(root/"issue.json")
    assert online["code"]==digest(HERE/"audit_revision.py")
    assert online["observed_only_entry"] and online["offline_other_origin_not_an_input"]
    assert list(inspect.signature(RevisionIssue.__call__).parameters)==["self","observed"]
    audit = pd.read_csv(root/"issue.csv")
    assert len(audit)==4 and audit.windows.sum()==24 and audit.denoises_per_window.eq(4).all()
    assert audit.relative_mse_drift.max()<.004


def compare(root, seed):
    methods = set()
    folder = root/str(seed)
    checksum = {}
    donors = pd.read_csv(folder/"label_donors.csv")
    assert len(donors)==158 and donors.file.ne(donors.donor_file).all()
    for arm in ARMS:
        c = read(folder/f"{arm}.json")
        assert c["updates"]==900 and c["training_cache"]["label_donors"]==digest(folder/"label_donors.csv")
        assert c["seed"]==seed and c["code"]==digest(HERE/"fit_revision.py")
        checksum[arm] = digest(folder/f"{arm}.pt")
        assert c["weights"]==checksum[arm]
        assert c["new_native_calls"]==0 and not c["selected_on_dev"]
        methods.add((c["draw_hash"],c["parameters"],c["velocity_scale"]))
        trace = pd.read_csv(folder/f"{arm}_training.csv")
        assert len(trace)==900 and np.isfinite(trace.to_numpy()).all()
        assert trace.correction_energy.iloc[0]==0 and trace.correction_energy.iloc[1]>0
        assert trace.query_gradient.iloc[1:6].max()>0
    assert len(methods)==1
    keys = [*IDS,"seed","anchor","arm"]
    for panel,n,f,number in (("canonical",372,63,12),("staggered",69,23,8)):
        dest = root/panel
        codes = read(dest/"score.json")
        assert codes["code"]==digest(HERE/"score_revision.py") and codes["model_weights"]==checksum
        assert codes["original_files"]==f and codes["new_denoises"]==0 and codes["independent_confirmation_opened"]==0
        raw = pd.read_csv(dest/"physical_leads.csv.gz",low_memory=False)
        assert len(raw)==codes["physical_rows"] and not raw.duplicated(keys+["lead"]).any()
        special = raw[raw.arm.isin(("fixed",*ARMS))]
        assert len(special)==n*20*2*5 and special.groupby(keys).lead.nunique().eq(20).all()
        by = [*IDS,"seed","anchor"]
        f = special.groupby(by+["arm"])[["mse","energy","dot","mean_field","dynamic"]].mean().reset_index()
        field = f.merge(f[f.arm.eq("fixed")][by+["mse"]].rename(columns={"mse":"base"}),on=by,validate="many_to_one")
        assert (field.mse+2*field["dot"]-field.energy-field.base).abs().max()<2e-8
        assert (field.mse-field.mean_field-field.dynamic).abs().max()<2e-8
        assert len(list(dest.glob("*.png")))==number
        for img in dest.glob("*.png"):
            with Image.open(img) as figure:
                assert 2*figure.width==5*figure.height
        if panel=="staggered":
            assert len(pd.read_csv(dest/"auxiliary_leads.csv.gz"))==3220


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=SCREEN)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    verify_issues()
    compare(a.output,a.seed)
    replay(a.output)
    print("Verified revision/correction records, raw twenty-lead charts and observed-only native issues.")
