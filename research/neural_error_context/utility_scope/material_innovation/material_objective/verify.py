"""Check matched optimizer trials and replay the new objective's frozen heads."""

import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd
import torch

from fit_material import inputs, model_from, output, set_device
from frozen_inputs import load_activity
from episode_data import Support
from issue_material import Issue as MaterialIssue
from kinematics_data import digest
from material import ANCHOR
from projected_phase import short_issues

from train_objective import CHECKS, COMPS, HERE, SPECS, changes


@torch.inference_mode()
def audit(out,rec):
    p,index,identity=load_activity("development")
    support=Support()
    pack={**p,"support":short_issues(p["x"],support)}
    evidence=[]
    for arm in ("moving_supervised","fixed_supervised"):
        mode=rec["models"][arm]["variant"]
        model=MaterialIssue(mode,seed=42,root=HERE.parent/"replication")
        head=out/f"{arm}_720.pt"
        assert digest(head)==rec["models"][arm]["weights"]["720"]
        model.net=model_from(head)
        for dom,g in index[index.stratum.eq("transition")].groupby("domain"):
            ids=g.index.to_numpy()[:3]
            x,y=p["x"][ids],p["y"][ids]
            fixed=p[ANCHOR][ids]
            derived=inputs(pack,ids,mode)
            replay,*_=output(model.net,derived,mode)
            s,d,*_=model.parts(x)
            assert model.calls==4*len(x) and model.steps==(99,66,33,0)
            actual=(s+d-y).square().mean()
            old=(fixed+replay-y).square().mean()
            gap=abs(float(actual/old)-1)
            assert gap<.004
            actual_zero=changes((s+d-y).float(),torch.zeros_like(derived[2]),"forward")
            fixed_zero=changes((s+d-y).float(),derived[2],"fixed")
            assert torch.allclose(actual_zero,fixed_zero,rtol=5e-4,atol=1e-5)
            evidence.append(dict(domain=dom,arm=arm,files=len(g.file.unique()),windows=len(x),calls_per_window=4,
                                 anchor_max_drift=float((s-fixed).abs().max()),relative_mse_drift=gap))
    table=pd.DataFrame(evidence)
    table.to_csv(out/"online.csv",index=False)
    (out/"online.json").write_text(json.dumps(dict(data=identity,code=digest(Path(__file__)),windows=int(table.windows.sum()),
        timesteps=[99,66,33,0],native_denoises=4*int(table.windows.sum()),additional_targets_online=False),indent=2)+"\n")
    return len(table)


def main():
    set_device()
    root=HERE/"screen42"
    rec=json.loads((root/"receipt.json").read_text())
    assert rec["code"]==digest(HERE/"train_objective.py") and rec["aux_multiplier"]==.5
    reference=HERE.parent/"replication"/"42"
    known=json.loads((reference/"receipt.json").read_text())
    assert rec["sources"]==known["upstream"] and rec["supplied_training_scales"]==known["fixed_training_mse_scale"]
    assert rec["extra_native_calls"]==0 and not rec["confirmation_used"]
    for name,trained in rec["models"].items():
        orig=known["training"][trained["variant"]]
        assert orig["identical_blocks_sha"]==trained["source_batches"]
        assert trained["params"]==orig["parameters"]
        assert trained["updates"]==720
        for step,sha in trained["weights"].items():
            assert digest(root/f"{name}_{step}.pt")==sha
        trace=pd.read_csv(root/f"{name}_training.csv")
        assert len(trace)==720 and np.isfinite(trace.select_dtypes("number")).all().all()
        assert np.allclose(trace.loss,trace.primary+.5*trace.aux,rtol=3e-7,atol=1e-7)
        assert trace.recurrent_grad.iloc[2]>0
    raw=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==414*20*len(CHECKS)*(len(SPECS)+len(COMPS)+3)==rec["registered_records"]
    keys=["domain","file","member","role","rate","origin","panel","arm","checkpoint"]
    assert raw.groupby(keys).lead.nunique().eq(20).all()
    comps=raw.groupby(keys).mse.mean().sort_index()
    rebuilt=raw.assign(mm=raw.dynamic+raw.mean_field).groupby(keys).mm.first().sort_index()
    assert np.allclose(comps,rebuilt,rtol=4e-6,atol=1e-9)
    for image in root.glob("*.png"):
        with image.open("rb") as f:
            w,h=struct.unpack(">II",f.read(24)[16:24])
        assert 2*w==5*h
    online=audit(root,rec)
    print("Verified five matched derivative-loss heads,",len(raw),"physical lead records,",
          online,"old-panel batches with exactly four native calls per window.")


if __name__=="__main__":
    main()
