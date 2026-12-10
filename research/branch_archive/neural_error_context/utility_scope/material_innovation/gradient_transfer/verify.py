"""Verify the continuation controls and issue the learned point on genuine inputs."""

import json
import struct

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_material import ANCHOR, inputs, model_from, output, set_device
from frozen_inputs import load_activity
from issue_material import Issue
from kinematics_data import digest
from projected_phase import short_issues
from train_probe import ARMS, CHECKS, HERE, REFERENCES


@torch.inference_mode()
def replay(root,rec):
    bank,index,source=load_activity("development")
    support=Support()
    bank["support"]=short_issues(bank["x"],support)
    model=Issue("native_material",seed=42,root=HERE.parent/"replication")
    values=[]
    for arm in ("projected","mixed"):
        path=root/f"{arm}_360.pt"
        assert digest(path)==rec["weights"][arm]["weights"]["360"]
        model.net=model_from(path)
        for domain,group in index[index.stratum.eq("transition")].groupby("domain"):
            ids=group.index.to_numpy()[:3]
            x,y=bank["x"][ids],bank["y"][ids]
            center,d,*_=model.parts(x)
            assert model.steps==(99,66,33,0) and model.calls==4*len(x)
            a=float((center+d-y).square().mean())
            d0,*_=output(model.net,inputs(bank,ids,"native_material"),"native_material")
            b=float((bank[ANCHOR][ids]+d0-y).square().mean())
            gap=abs(a/b-1)
            assert gap<.004
            values.append(dict(arm=arm,domain=domain,windows=len(x),calls_per_window=4,
                               mse=a,cached_mse=b,relative_mse_drift=gap))
    table=pd.DataFrame(values)
    table.to_csv(root/"online.csv",index=False)
    (root/"online.json").write_text(json.dumps(dict(audit_code=digest(HERE/"verify.py"),activity_cache=source,
        extra_calls=int(4*table.windows.sum()),windows=int(table.windows.sum()),constraints_online="observed_only"),indent=2)+"\n")


def main():
    set_device()
    root=HERE/"screen42"
    rec=json.loads((root/"receipt.json").read_text())
    assert rec["code"]==digest(HERE/"train_probe.py") and rec["steps"]==360
    ref=HERE.parent/"replication/42"
    assert digest(ref/"native_material_360.pt")==rec["initial"]
    assert digest(ref/"native_material_720.pt")==rec["original_full_budget"]
    book=json.loads((ref/"receipt.json").read_text())
    assert book["upstream"]==rec["source"] and rec["optimizer_reset_matched"]
    assert not rec["reserved_files_opened"] and rec["training_domains_not_used_at_issue"]
    starts=pd.read_csv(root/"frozen_gradients.csv")
    assert len(starts)==32
    assert abs(starts.coeff.mean()-rec["fixed_train_only_coefficient"])<1e-8
    for arm in ARMS:
        payload=rec["weights"][arm]
        assert payload["steps"]==360 and payload["parameters"]==book["training"]["native_material"]["parameters"]
        for step,sha in payload["weights"].items():
            assert digest(root/f"{arm}_{step}.pt")==sha
        d=pd.read_csv(root/f"{arm}_training.csv")
        assert np.isfinite(d.select_dtypes("number")).all().all()
        expected={"projected":d.projected_factor,"mixed":0,"fixed_weight":rec["fixed_train_only_coefficient"]}[arm]
        assert np.allclose(d.applied_extra_measured,expected,atol=1e-8,rtol=1e-8)
    assert len({z["batches"] for z in rec["weights"].values()})==1
    raw=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==rec["physics_rows"]==414*20*len(CHECKS)*(len(ARMS)+len(REFERENCES))
    names=["panel","domain","file","member","origin","rate","role","stratum","arm","checkpoint"]
    assert raw.groupby(names).lead.nunique().eq(20).all()
    assert np.isfinite(raw[["mse","dynamic","lag1","lag4","mean_field"]]).all().all()
    published=raw.groupby(names).mse.mean()
    expected=raw.assign(again=raw.dynamic+raw.mean_field).groupby(names).again.first()
    assert np.allclose(published,expected,rtol=3e-6,atol=1e-9)
    for image in root.glob("*.png"):
        with image.open("rb") as f:
            w,h=struct.unpack(">II",f.read(24)[16:24])
        assert w*2==5*h
    replay(root,rec)
    print("Verified the three same-window continuation arms,",len(raw),"scored leads and four-step observed-only replay.")


if __name__=="__main__":
    main()
