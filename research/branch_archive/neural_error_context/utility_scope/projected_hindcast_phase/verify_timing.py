"""Verify cached evidence and the real standalone lookup inference entrances."""

import argparse
import inspect
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from issue_lookup import LookupIssue
from kinematics_data import digest
from learned_lookup import ARMS, HERE, OUT, batch, format_data, physical_output, select


def read(path):
    return json.loads(path.read_text())


def verify_file_cadence(root,model):
    for panel,n in (("activity",42),("canonical",372)):
        path = root/panel
        raw = pd.read_csv(path/"physical_leads.csv.gz",low_memory=False)
        assert len(raw)==n*100
        keys = ["role","domain","file","member","origin","rate","anchor","arm"]
        assert raw.groupby(keys).lead.nunique().eq(20).all()
        assert raw.groupby(keys[:-1]).arm.nunique().eq(5).all()
        assert np.isfinite(raw[["mse","dynamic","mean_field","fluctuation"]]).all().all()
        plots = tuple(path.glob("*.png"))
        assert len(plots)==8,(path,len(plots))
        for f in plots:
            with Image.open(f) as im:
                assert im.width*2==im.height*5,(f,im.size)
        record = model["panels"][panel]
        assert record["records"]==len(raw)
        assert record["rotation_max_abs_drift"]<3e-6


def verify(seed):
    for method in ("probe","probe_h"):
        here = HERE/method
        model = read(here/"receipt.json")
        # The archived run predates the generic plotting signature for neural arms.
        recorded = subprocess.check_output(["git","show","65e0270d:./projected_phase.py"],cwd=HERE)
        import hashlib
        assert model["code"]==hashlib.sha256(recorded).hexdigest()
        assert model["fit_windows"]==[2199,90] and model["native_calls"]==model["confirmation_opened"]==0
        verify_file_cadence(here,model)
    bridge = HERE/"bridge"
    model = read(bridge/"receipt.json")
    assert model["code"]==digest(HERE/"observed_bridge.py")
    assert model["actual_keys_use_future"] is False and model["true_query_key_results_are_hindsight"] is True
    assert model["native_calls"]==model["confirmation_opened"]==0
    for panel,n in (("activity",42),("canonical",372)):
        raw = pd.read_csv(bridge/panel/"windows.csv.gz")
        assert len(raw)==20*n==model["panels"][panel]["score_rows"]
        assert np.isfinite(raw[["mse","dynamic","energy","dot"]]).all().all()
        assert raw.query("task!=fit_task").arm.str.startswith("true").sum()==0
    neural = OUT/str(seed)
    mod = read(neural/"receipt.json")
    assert mod["code"]==digest(HERE/"learned_lookup.py")
    assert mod["fit_windows"]==[2199,90] and mod["new_denoises"]==mod["confirmation_opened"]==0
    assert len(set(v["parameters"] for v in mod["models"].values()))==1
    for arm in ARMS:
        path = neural/f"{arm}.pt"
        assert mod["models"][arm]["weights"]==digest(path)
        trace = pd.read_csv(path.with_name(f"{arm}_training.csv"))
        assert len(trace)==mod["models"][arm]["updates"]==600
        assert trace.increment.iloc[0]==0 and trace.increment.iloc[1]>0
        assert trace.key_gradient.iloc[1:6].max()>0 and trace.query_gradient.iloc[1:6].max()>0
        assert trace.mean_drift.max()<1e-6
    verify_file_cadence(neural,mod)
    assert set(inspect.signature(LookupIssue.__call__).parameters)=={"self","observed"}
    print("Verified real file-level scores, twenty leads, 5:2 figures, loss traces and immutable weights.",flush=True)


@torch.inference_mode()
def replay(seed):
    rows = []
    for arm in ("learned","history_only"):
        run = LookupIssue(arm,seed=seed)
        data,index,_ = select("development")
        candidate = format_data(data,index,run.support)
        for domain,g in index.groupby("domain"):
            i = g.index.to_numpy()[:3]
            h = data["h"][i]
            f,b,_,_ = batch(candidate,i,arm)
            reference = h+physical_output(run.net,f,b)[0]
            actual = run(data["x"][i])
            y = data["y"][i]
            count = 4 if arm=="learned" else 0
            assert run.denoises==len(i)*count
            relative = abs(float((actual-y).square().mean()/(reference-y).square().mean())-1.)
            peak = (actual-reference).abs().max().item()
            assert relative<.004 and peak<.003,(arm,domain,relative,peak)
            elapsed = []
            for k in range(4):
                torch.cuda.synchronize()
                now = time.monotonic()
                x = run(data["x"][i[:1]])
                torch.cuda.synchronize()
                if k:
                    elapsed.append((time.monotonic()-now)*1000)
            assert x.shape==(1,2,20,32,64) and run.denoises==count
            rows.append(dict(arm=arm,domain=domain,windows=len(i),denoises_per_window=count,
                             relative_mse_drift=relative,max_abs_difference=peak,
                             median_a100_ms=float(np.median(elapsed))))
    here = OUT/str(seed)
    a = pd.DataFrame(rows)
    a.to_csv(here/"online.csv",index=False)
    audit = dict(code=digest(Path(__file__)),issue_code=digest(HERE/"issue_lookup.py"),
                 only_input="observed_velocity_20",real_replay_windows=int(a.windows.sum()),
                 calls_each=dict(learned=4,history_only=0),confirmation_opened=0)
    (here/"online.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("Verified observed-only lookup issues with four native denoises and history-only with zero.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--online",action="store_true")
    args = p.parse_args()
    verify(args.seed)
    if args.online:
        replay(args.seed)
