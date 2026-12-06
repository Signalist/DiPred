"""Validate transition evidence shapes and the two observed-only issue paths."""

import hashlib
import inspect
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from issue_transition import TransitionIssue
from kinematics_data import digest
from projected_phase import select
from transition_probe import HERE, MODES


def verify_file(f,n,arms,lo,hi):
    x=pd.read_csv(f,low_memory=False)
    assert len(x)==n*len(arms)*(hi-lo+1)
    assert set(x.arm)==set(arms) and x.lead.min()==lo and x.lead.max()==hi
    keys=["role","domain","file","member","origin","rate"]
    assert not x.duplicated([*keys,"arm","lead"]).any()
    groups=x.groupby([*keys,"arm"],dropna=False)
    assert groups.lead.nunique().eq(hi-lo+1).all()
    assert np.isfinite(x[["mse","dynamic","mean_field","lag1","energy","dot"]]).all().all()


def figures(path):
    images=list(path.glob("*.png"))
    assert len(images)==8
    for p in images:
        with Image.open(p) as im:
            assert im.width*2==im.height*5


def verify():
    dag=HERE/"screen/receipt.json"
    r=json.loads(dag.read_text())
    assert r["code"]==digest(HERE/"transition_probe.py")
    assert r["transition_code"]==digest(HERE/"signed_transition.py")
    assert r["teacher_features_never_enter_free"]
    assert r["new_native_calls"]==r["confirmation_opened"]==0
    cross=json.loads((HERE/"cross/receipt.json").read_text())
    assert cross["code"]==digest(HERE/"cross_cut.py")
    aux=HERE/"innovation/receipt.json"
    info=json.loads(aux.read_text())
    assert info["code"]==digest(HERE/"innovation_probe.py")
    assert info["base_fit"]==digest(HERE/"screen/fit_receipt.json")
    assert info["supplied_is_offline_only"] and info["integrated_uses_only_observation_and_issue"]
    assert info["new_native_calls"]==info["confirmation_opened"]==0
    core=["ordered","mispaired","isotropic","current"]
    for k,n in (("activity",42),("canonical",372)):
        for mode in MODES:
            end=4 if mode=="observed" else 20
            for f,start,arms in (("free",1,[*core,"fixed","motion"]),
                                 ("teacher",2,[*core,"fixed","motion","previous"])):
                d=HERE/"screen"/k/f/mode
                verify_file(d/"physical_leads.csv.gz",n,arms,start,end)
                if f=="free" and mode!="observed":
                    figures(d)
            d=HERE/"innovation"/k/"supplied"/mode
            verify_file(d/"physical_leads.csv.gz",n,[*core,"previous","fixed"],2,end)
            if mode!="observed":
                d=HERE/"innovation"/k/"integrated"/mode
                verify_file(d/"physical_leads.csv.gz",n,[*core,"level_ordered","fixed"],1,20)
                figures(d)
        q=pd.read_csv(HERE/"cross"/k/"physical_leads.csv.gz",low_memory=False)
        assert len(q)==n*21 and q.lead.min()==2 and q.lead.max()==4
        assert np.isfinite(q[["mse","energy","alignment"]]).all().all()
    print("Verified complete real leads and immutable receipts in all three experiments.",flush=True)


@torch.inference_mode()
def observed_replay():
    stats=[]
    pool,index,_=select("development")
    for kind,mode in (("level","strong_history"),("integrated","ordinary")):
        run=TransitionIssue(mode,"ordered",kind)
        for domain,g in index.groupby("domain"):
            i=g.index.to_numpy()[:3]
            x,h,c,b,y=(pool[k][i] for k in ("x","h","combo","native","y"))
            ref=run.cached(x,h,c,b)
            forecast=run(x)
            assert run.denoises==4*len(x)
            err=float((forecast-ref).abs().max())
            loss=abs(float((forecast-y).square().mean()/(ref-y).square().mean())-1.)
            assert err<.004 and loss<.004,(kind,mode,domain,err,loss)
            delay=[]
            for m in range(4):
                torch.cuda.synchronize()
                start=time.monotonic()
                f=run(x[:1])
                torch.cuda.synchronize()
                if m:
                    delay.append((time.monotonic()-start)*1000)
                assert f.shape==(1,2,20,32,64) and run.denoises==4
            stats.append(dict(readout=kind,anchor=mode,domain=domain,windows=len(x),denoises_per_window=4,
                              maximum_velocity_drift=err,relative_mse_drift=loss,
                              median_a100_ms=float(np.median(delay))))
    assert set(inspect.signature(TransitionIssue.__call__).parameters)=={"self","observed"}
    out=pd.DataFrame(stats)
    out.to_csv(HERE/"online.csv",index=False)
    r=dict(code=digest(HERE/"issue_transition.py"),windows=int(out.windows.sum()),
           original_native_denoises_per_window=4,only_input="twenty_observed_velocity_frames",
           teacher_uses_only_offline=True,independent_confirmation_opened=0)
    (HERE/"online.json").write_text(json.dumps(r,indent=2)+"\n")
    print("Verified both observed-only issue paths with four original denoises.",flush=True)


if __name__=="__main__":
    verify()
    observed_replay()
