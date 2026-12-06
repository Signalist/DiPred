"""Check fixed means, dynamic scores and legal one-issue replays."""

import inspect
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from fit_modal import FEATURES, HERE, OUT, selected
from issue_modal import ModalIssue
from kinematics_data import digest
from modal_model import ANCHORS, ARMS, spaces


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def replay():
    result = []
    table,pool,_ = selected("development")
    for anchor in ANCHORS:
        net = ModalIssue(anchor,"native_temporal")
        for domain,records in table.groupby("domain"):
            inds = records.index.to_numpy()[:3]
            x,h,c,q,e,y = (pool[k][inds] for k in FEATURES)
            context = spaces(x,h,q)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                before,_,_ = net.model(x,h,c,q,e,context,use=(anchor,))
            p = before[anchor]
            actual = net(x)
            relative = abs(float((actual-y).square().mean()/(p-y).square().mean())-1.)
            maximum = float((actual-p).abs().max())
            assert net.denoises==4*len(x) and relative<.004 and maximum<.003
            timing = []
            for i in range(4):
                torch.cuda.synchronize()
                start = time.monotonic()
                f = net(x[:1])
                torch.cuda.synchronize()
                if i:
                    timing.append((time.monotonic()-start)*1000)
            assert net.denoises==4 and f.shape==(1,2,20,32,64)
            result.append(dict(anchor=anchor,domain=domain,windows=len(x),denoises_per_window=4,
                               relative_mse_drift=relative,peak_drift=maximum,median_a100_ms=float(np.median(timing))))
    t = pd.DataFrame(result)
    t.to_csv(OUT/"online.csv",index=False)
    (OUT/"online.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)),real_window_replays=int(t.windows.sum()),only_input="observed_history",
        original_native_denoises_per_window=4,truth_at_issue=False,independent_confirmation_opened=0,
    ),indent=2)+"\n")


def verify():
    mode_data, hashes = set(),{}
    for name in ARMS:
        p = OUT/"42"/f"{name}.pt"
        j = read(p.with_suffix(".json"))
        hashes[name] = digest(p)
        assert j["weights"]==hashes[name] and j["new_native_calls"]==0
        assert j["true_velocity_supervision_only"] and j["iterations"]==750
        assert j["model"]==digest(HERE/"modal_model.py") and j["fit"]==digest(HERE/"fit_modal.py")
        d = pd.read_csv(p.with_name(f"{name}_training.csv"))
        assert len(d)==750 and np.isfinite(d.to_numpy()).all()
        assert d.increment.iloc[0]==0 and d.recurrent_grad.iloc[1:6].max()>0 and d.mean_drift.max()<2e-6
        mode_data.add((j["parameters"],j["registration"]["paired_draws"],j["scale"]))
    assert len(mode_data)==1
    for panel,n,plots in (("canonical",372,16),("activity",42,16)):
        path = OUT/panel
        r = read(path/"score.json")
        assert r["code"]==digest(HERE/"score_modal.py") and r["weights"]==hashes
        assert r["windows"]==n and r["physical_rows"]==n*200 and not r["confirmations_opened"]
        raw = pd.read_csv(path/"physical_leads.csv.gz",low_memory=False)
        assert raw.mean_drift.dropna().max()<2e-6
        assert len(raw)==r["physical_rows"]
        assert raw.groupby(["role","domain","file","member","origin","rate","anchor","arm"]).lead.nunique().eq(20).all()
        assert len(list(path.glob("*.png")))==plots
        for p in path.glob("*.png"):
            with Image.open(p) as im:
                assert im.width*2==im.height*5
    assert list(inspect.signature(ModalIssue.__call__).parameters)==["self","observed"]
    replay()
    print("Verified all complete mean-preserving model scores and 12 observed-only replays.")


if __name__=="__main__":
    verify()
