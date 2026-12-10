"""Check a fresh standalone pure-history process against its real recorded forecast."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

import pandas as pd
import torch

from differential_data import Support
from field_data import development
from fit_dynamic import setup
from innovation_assay import measures
from innovation_packets import numeric_inputs
from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent


def run():
    setup()
    torch.set_num_threads(4)
    panel=dict(development(Support()))["strong"]
    raw,_,_=numeric_inputs()
    row=panel["meta"].iloc[0]
    weights=HERE/"results"/str(int(row.group))/"strict_history"/"step384.pt"
    base=panel["center"][:1].cpu()
    truth=panel["truth"][:1].cpu()
    history=panel["references"]["frozen_history_spatial"][:1]
    inputs=dict(observed=raw["x"][:1],history=history,rate=torch.tensor([row.rate]))
    with tempfile.TemporaryDirectory(prefix="dipred-issue-valid-") as d:
        path=Path(d)
        p=path/"inputs.pt"
        output=path/"prediction.pt"
        torch.save(inputs,p)
        subprocess.run([sys.executable,str(HERE/"issue.py"),"strict_history",str(weights),str(p),str(output)],check=True,cwd=path)
        v=torch.load(output,map_location="cpu",weights_only=True)["prediction"]
    scores=measures(truth,v,torch.ones_like(truth[:,:1]),base,v-base)["mse"][0].tolist()
    r=pd.read_csv(HERE/"results"/"leads.csv.gz")
    table=r[r.file.eq(row.file)&r.rate.eq(row.rate)&r.origin.eq(row.origin)&r.boundary.eq(row.boundary)&
            r.checkpoint.eq(384)&r.arm.eq("strict_history")].sort_values("lead")
    assert table.lead.tolist()==list(range(1,21))
    delta=max(abs(a-b) for a,b in zip(table.mse,scores))
    assert delta<1e-8, delta
    verification=dict(source_file=row.file,group=int(row.group),rate=int(row.rate),origin=int(row.origin),
                      keys=sorted(inputs),actual_leads=len(scores),mse_error=delta,
                      weight_sha256=filestamp(weights),program_sha256=filestamp(HERE/"issue.py"),
                      new_native_denoises=0,new_confirmation_opened=0)
    (HERE/"cli_verification.json").write_text(json.dumps(verification,indent=2)+"\n")
    print(verification)


if __name__=="__main__":
    run()
