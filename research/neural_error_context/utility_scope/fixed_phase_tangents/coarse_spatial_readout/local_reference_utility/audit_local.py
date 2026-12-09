"""Verify released tables, source exclusion and target-free cached issuance."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

from clock_support import causality, pairs, prepare
from differential_data import Support
from fit_dynamic import setup
from fit_phase import save, trusted
from innovation_assay import measures
from score_innovation_assay import files
from stage_refinement_fields import filestamp

import strong_measured as reference_test
from reference_data import measured


HERE=Path(__file__).resolve().parent
OUT=HERE/"audit"


def verify_products():
    count=0
    for root in ("headroom","results","spatial_competitor","strong_measured","figures"):
        paths=list((HERE/root).rglob("receipt.json"))
        assert paths
        for p in paths:
            source=json.loads(p.read_text())
            for name,sha in source.get("products",{}).items():
                assert filestamp(p.parent/name)==sha,str(p.parent/name)
                count+=1
    base=json.loads((HERE/"results"/"receipt.json").read_text())
    strong=json.loads((HERE/"strong_measured"/"receipt.json").read_text())
    assert base["protocol"]==filestamp(HERE/"PROTOCOL.md")
    assert strong["protocol"]==filestamp(HERE/"STRONG_MEASURED_PROTOCOL.md")
    held=pd.read_csv(HERE/"results"/"fits_and_holds.csv",dtype={"fit_id":str})
    for row in held.itertuples():
        tag=HERE/"results"/"fits"/row.source_domain/row.fit_id
        trusted(tag,"training_rows.csv")
        source=pd.read_csv(tag/"training_rows.csv")
        assert row.group not in set(source.group)
        result=HERE/"results"/"held"/row.scope/str(row.group)
        locked=trusted(result,"leads.csv.gz")
        assert locked["held_windows"]==row.rows and filestamp(tag/"receipt.json")==locked["fit"]
        assert row.rows*20==len(pd.read_csv(result/"leads.csv.gz").query('arm=="projected_residual" and checkpoint==384'))
    return count


def inference():
    setup()
    torch.set_num_threads(4)
    helper=Support()
    p=measured()
    upstream=trusted(reference_test.OOF,"nested_groups.csv")
    folder=Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE","/tmp/dipred-controlled-transfer-v1"))
    f=folder/upstream["pack"]
    assert filestamp(f)==upstream["pack_sha256"]
    z=torch.load(f,map_location="cpu",weights_only=True)
    errors=[]
    verified=0
    for j,stage in enumerate(z["folds"]):
        role=stage["scope"]
        v=reference_test.packet(stage["outer"],stage["outer_issue"],p[role])
        rate=torch.as_tensor(v.meta.rate.to_numpy(),device="cuda")
        obs=v.obs.cuda()
        ctx=prepare(obs,rate,helper)[0]
        match=pairs(obs,rate,v.meta,ctx)
        assert len(match)*2==len(obs)
        causality(obs[:2],rate[:2],helper)
        verified+=len(match)
        root=HERE/"strong_measured"/str(j)
        trusted(root,"leads.csv.gz")
        scored=pd.read_csv(root/"leads.csv.gz")
        k=0
        row=v.meta.iloc[k]
        args=dict(observed=v.obs[:1],native=v.native[:1],history=v.history[:1],anchor=v.anchor[:1],
                  rate=rate[:1].cpu())
        wt=root/"direct_signed"/"step384.pt"
        trusted(wt.parent,wt.name)
        with tempfile.TemporaryDirectory(prefix="dipred-local-reference-check-") as d:
            q=Path(d)
            torch.save(args,q/"inputs.pt")
            subprocess.run([sys.executable,str(HERE/"issue_local.py"),"direct_signed",str(wt),
                            str(q/"inputs.pt"),str(q/"estimate.pt")],cwd=q,check=True)
            pred=torch.load(q/"estimate.pt",map_location="cpu",weights_only=True)["prediction"]
        y,a=v.target[:1],v.anchor[:1]
        risk=measures(y,pred,torch.ones_like(y[:,:1]),a,pred-a)["mse"][0]
        expected=scored[(scored.file.eq(row.file))&scored.rate.eq(row.rate)&scored.boundary.eq(row.boundary)&
                        scored.arm.eq("direct_signed")&scored.checkpoint.eq(384)].sort_values("lead")
        assert expected.lead.tolist()==list(range(1,21))
        np.testing.assert_allclose(expected.mse.to_numpy(),risk.numpy(),atol=2e-8,rtol=1e-6)
        errors.append(dict(fold=j,case=role,source_file=row.file,
                           max_mse_error=float(np.max(np.abs(expected.mse.to_numpy()-risk.numpy())))))
    return errors,verified


def dynamics():
    sections={"base":HERE/"results","strong":HERE/"strong_measured"/"replication","ceiling":HERE/"headroom",
              "spatial":HERE/"spatial_competitor"}
    kept=[]
    for method,p in sections.items():
        trusted(p,"leads.csv.gz")
        q=pd.read_csv(p/"leads.csv.gz")
        if "checkpoint" in q:
            q=q[q.checkpoint.eq(384)]
        q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
        metrics=["mse","first","early5","late5","mean_field","dynamic","lag1","lag4","fluctuation",
                 "fluct_corr","energy","alignment","utility"]
        for tag,v in (("full",q),*((f"rate{r}",z) for r,z in q.groupby("rate"))):
            t=files(v,["scope","arm"],metrics).groupby(level=["scope","arm"]).mean().reset_index()
            kept.append(t.assign(experiment=method,clock=tag))
    return pd.concat(kept,ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    count=verify_products()
    issue,matches=inference()
    pd.DataFrame(issue).to_csv(OUT/"target_free_issue.csv",index=False)
    dynamics().to_csv(OUT/"physical_metrics.csv",index=False)
    save(OUT,verified_artifact_hashes=count,common_observed_pairs=matches,
         max_issue_mse_error=max(r["max_mse_error"] for r in issue),code=filestamp(__file__),
         issuer=filestamp(HERE/"issue_local.py"),new_native_denoises=0,new_confirmation_opened=0)
    print(json.dumps({"hashes":count,"actual_measured_pairs":matches,"standalone_checked":len(issue)}),flush=True)


if __name__=="__main__":
    main()
