"""Verify content, original-file retrieval, and physical score identities."""

import json

import numpy as np
import pandas as pd
from PIL import Image

from analogue import COUNTS, GROUPS, ID, MODES, OUT, REFERENCES
from kinematics_data import digest
from learned_basis import ANCHOR


def differences(angles):
    file_key=[*GROUPS,"file","block","arm"]
    measures=("cosine","positive","centered_cosine")
    files = angles.groupby(file_key)[list(measures)].mean().reset_index()
    records=[]
    rng=np.random.default_rng(1220)
    for scope,part in files.groupby(list(GROUPS)):
        for block,g in [(0,part)]+list(part.groupby("block")):
            for metric in measures:
                pivot=g.groupby(["file","arm"])[metric].mean().unstack("arm")
                for mode in MODES:
                    if mode=="native_query":
                        continue
                    residual=(pivot.native_query-pivot[mode]).to_numpy()
                    pulls=rng.integers(len(residual),size=(4000,len(residual)))
                    lo,hi=np.quantile(residual[pulls].mean(1),(.025,.975))
                    records.append(dict(zip(GROUPS,scope),block=block,metric=metric,reference=mode,
                                        gain=residual.mean(),lower=lo,upper=hi,files=len(residual)))
    return pd.DataFrame(records)


def verify(root=OUT):
    receipt=json.loads((root/"receipt.json").read_text())
    check=json.loads((root/"frame_relation_receipt.json").read_text())
    assert receipt["code"]==digest(root.parent/"analogue.py")
    assert check["code"]==digest(root.parent/"frame_relations.py")
    assert receipt["new_native_calls"]==check["new_native_calls"]==0 and not check["confirmation_opened"]
    base=pd.read_csv(root/"windows.csv",low_memory=False)
    held=base[base.split.eq("development")]
    ids=pd.read_csv(root/"content_hashes.csv")
    assert ids.groupby("x_sha256").split.nunique().max()==1
    assert receipt["target_and_simple_refit_poison_invariance"]
    assert check["same_neighbor_ledger"]==digest(root/"neighbors.csv.gz")
    neighbors=pd.read_csv(root/"neighbors.csv.gz")
    assert len(neighbors)==len(held)*16*5*len(MODES)
    assert not neighbors.duplicated(["window","tile","block","arm"]).any()
    numbers=neighbors[[f"donor{i}" for i in range(1,9)]].to_numpy()
    labels=(base.domain+"/"+base.file).to_numpy()
    donors=np.sort(labels[numbers].astype(str),axis=1)
    assert (donors[:,1:]!=donors[:,:-1]).all()
    head=neighbors.window.to_numpy()
    assert (base.domain.to_numpy()[numbers]==base.domain.to_numpy()[head,None]).all()
    assert (base.rate.to_numpy()[numbers]==base.rate.to_numpy()[head,None]).all()
    assert (labels[numbers]!=labels[head,None]).all()
    assert (base.split.to_numpy()[numbers]=="fit").all()
    assert (base.split.to_numpy()[head]=="development").all()
    assert not base.same_issue.to_numpy()[numbers].any()
    leads=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    assert len(leads)==receipt["lead_rows"]==len(held)*20*len(COUNTS)*(len(REFERENCES)+3*len(MODES))
    key=[*ID,"k","arm"]
    assert not leads.duplicated([*key,"lead"]).any()
    assert set(leads.lead)==set(range(1,21))
    assert leads.groupby(key,dropna=False).lead.size().eq(20).all()
    angles=pd.read_csv(root/"orientations.csv.gz")
    assert len(angles)==receipt["orientation_rows"]==len(held)*len(COUNTS)*5*len(MODES)
    energy=angles.pivot(index=["window","block","k"],columns="arm",values="equal_energy").to_numpy()
    relative=np.ptp(energy,axis=1)/np.maximum(energy.max(axis=1),1e-12)
    assert relative.max()<5e-7
    differences(angles).to_csv(root/"orientation_paired.csv",index=False)
    ref=leads[leads.arm.eq(ANCHOR)].groupby([*ID,"k"],dropna=False).mse.mean()
    updates=leads[leads.arm.str.endswith(("_calibrated","_equal","_raw"))].groupby(key,dropna=False)[["mse","energy","dot"]].mean()
    base_error=ref.reindex(updates.index.droplevel("arm")).to_numpy()
    assert np.allclose(updates.mse,base_error+updates.energy-2*updates["dot"],rtol=1e-5,atol=2e-9)
    rel=pd.read_csv(root/"frame_relations.csv.gz")
    assert len(rel)==check["unique_lead_scores"]==len(held)*35*(len(MODES)+1)
    assert not rel.duplicated(["window","lag","lead","arm"]).any()
    assert rel.lead.gt(rel.lag).all()
    figures=list(root.glob("*.png"))
    assert len(figures)==2*len(held.groupby(["panel","domain","stratum","rate"]))
    for path in figures:
        with Image.open(path) as fig:
            assert 2*fig.width==5*fig.height
    strong=json.loads((root/"strong"/"receipt.json").read_text())
    assert strong["neighbors_exactly_equal"] and strong["base_neighbors"]==check["same_neighbor_ledger"]
    assert strong["code"]==digest(root.parent/"strong_check.py")
    strong_raw=pd.read_csv(root/"strong"/"physical_leads.csv.gz",low_memory=False)
    assert len(strong_raw)==strong["physical_rows"]==len(leads)
    base_idx=[*key,"lead"]
    before=leads[leads.arm.isin(REFERENCES)].set_index(base_idx).mse.sort_index()
    after=strong_raw[strong_raw.arm.isin(REFERENCES)].set_index(base_idx).mse.sort_index()
    pd.testing.assert_series_equal(before,after)
    print(len(held),"held windows;",len(leads),"physical leads per anchor;",len(rel),
          "lag scores;",len(neighbors),"eight-donor lists;",len(figures),"5:2 curves.")
    print("No exact observation overlap; maximum relative matched-energy difference",relative.max())


if __name__=="__main__":
    verify()
