"""Verify equal-capacity transport arm records and one-issue replay."""

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from fit_utility import KEYS
from issue_transport import OUT, TransportIssue
from kinematics_data import digest
from local_data import load_pool
from readout_data import VALID
from score_directions import IDS
from transport_corrector import ARMS


@torch.inference_mode()
def verify():
    r = json.loads((OUT/"receipt.json").read_text())
    identities = []
    for arm in ARMS:
        w = OUT/"42"/f"{arm}.pt"
        j = json.loads(w.with_suffix(".json").read_text())
        assert j["weights"]==digest(w)==r["model_weights"][arm]
        assert j["updates"]==750 and j["new_denoises"]==0
        trace = pd.read_csv(w.with_name(f"{arm}_training.csv"))
        assert len(trace)==750 and np.isfinite(trace.to_numpy()).all()
        assert trace.correction_energy.iloc[0]==0 and trace.context_gradient.iloc[1:6].max()>0
        identities.append((j["draws"],j["trainable"],j["scale"]))
    assert len(set(identities))==1
    f = pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    assert len(f)==44640 and f.groupby([*IDS,"anchor","arm"]).lead.nunique().eq(20).all()
    assert (f.groupby([*IDS,"anchor","arm"]).mse.mean()-f.groupby([*IDS,"anchor","arm"]).mean_field.mean()
            -f.groupby([*IDS,"anchor","arm"]).dynamic.mean()).abs().max()<3e-8
    for path in OUT.glob("*.png"):
        with Image.open(path) as im:
            assert im.width*2==im.height*5
    online = TransportIssue("ordinary","transport_aligned")
    pool,table,_ = load_pool(VALID)
    test = [table[table.domain.eq(name)].index[0] for name in ("source","rayleigh_benard","numerical_cylinder")]
    x,h,c,q,e,y = (pool[k][test] for k in KEYS)
    shift = q.clone()
    shift[:,:,12:] += .09
    with torch.autocast("cuda",dtype=torch.bfloat16):
        p,_,_ = online.net(x,h,c,q,e,anchors=("ordinary",))
        a,_,_ = online.net(x,h,c,shift,e,anchors=("ordinary",))
    p,a = p["ordinary"],a["ordinary"]
    assert torch.equal(p[:,:,:12],a[:,:,:12])
    assert not torch.equal(p[:,:,12:],a[:,:,12:])
    act = online(x)
    assert online.denoises==12 and list(inspect.signature(TransportIssue.__call__).parameters)==["self","observed"]
    drift = abs(float((act-y).square().mean()/(p-y).square().mean())-1)
    peak = float((act-p).abs().max())
    assert drift<.004 and peak<.003,(drift,peak)
    (OUT/"online.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),windows=3,denoises_per_window=4,relative_mse_drift=drift,velocity_drift=peak,
        only_observed_entry=True,no_future_target=True,independent_confirmation_opened=0,
    ),indent=2)+"\n")
    print("Verified 20 physical leads, matched 750-step fits and three observed-only native replays.")


if __name__=="__main__":
    verify()
