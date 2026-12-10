"""Issue the frozen readouts online and verify Native and strict X-only paths against archived issues."""
from time import perf_counter

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from external_ridge import RELEASE, checkpoint
from history_basis import XOnlyCenter, native_defaults
from kinematics_data import physical
from matched_modality import paths, validate
from revision_data import ReferenceIssue
from ridge_data import ROOT, features
from run_innovations import read_json
from strict_motion_band import StrictIssue
from train_prefix import configure
from train_ridge import SEEDS, Residual, inputs


def restore(base, arm, seed):
    _,weight=checkpoint(base,arm,seed)
    lock=read_json(RELEASE)
    assert lock["checkpoints"][f"{base}_{arm}_{seed}"]==sha_file(weight)
    model=Residual().cuda().eval()
    model.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
    return model


def correction(m, x, r, h, b, rate, arm):
    scales = torch.full((len(x),),rate,device=x.device)
    return r+m(inputs(features(x,r,h,b,scales),arm))


def main():
    configure()
    artifact,_=paths()
    validate(artifact)
    old=torch.load(artifact,map_location="cpu",weights_only=False)
    rows=old["rows"]
    meta=pd.DataFrame(rows)
    chosen=meta.drop_duplicates("rate").index.to_list()
    native_issue=ReferenceIssue()
    history=XOnlyCenter()
    assert history.issue.native is None
    strict=[StrictIssue(seed=s) for s in SEEDS]
    checks=[]
    models={
        "ridge":restore("ridge","with_native",42),
        "history":restore("history","without_native",42),
    }
    for i in chosen:
        idx=slice(i,i+1)
        x=old["x"][idx].cuda().contiguous()
        rate=rows[i]["rate"]
        with torch.no_grad():
            torch.cuda.synchronize()
            st=perf_counter()
            native_defaults()
            src=native_issue(x)
            torch.cuda.synchronize()
            native_ms=1000*(perf_counter()-st)
            assert native_issue.denoises==4
            live=correction(models["ridge"],x,src["ordinary_ridge"],src["strong_state_history"],src["native"],rate,"with_native")
            values=[old["shared"][k][idx].cuda() for k in ("ordinary_ridge","strong_state_history","native")]
            cached=correction(models["ridge"],x,*values,rate,"with_native")
            drift=(live-cached).abs()
            checks.append(dict(regime="ridge_with_native",rate=rate,original=rows[i]["file"],native_denoises=4,
                               maximum_drift=float(drift.max()),rms=float(drift.square().mean().sqrt()),
                               baseline_issue_ms=native_ms))
            torch.cuda.synchronize()
            st=perf_counter()
            center=physical(history(x)[0])
            companion=torch.stack([m(x,rate) for m in strict]).mean(0)
            assert all(not m.source.spatial.engine.steps for m in strict)
            out=correction(models["history"],x,center,companion,companion,rate,"without_native")
            torch.cuda.synchronize()
            history_ms=1000*(perf_counter()-st)
            anchor=old["shared"]["strong_state_history"][idx].cuda()
            proxy=torch.stack([p["strict_full"][idx] for p in old["pred"].values()]).mean(0).cuda()
            ref=correction(models["history"],x,anchor,proxy,proxy,rate,"without_native")
            drift=(out-ref).abs()
            checks.append(dict(regime="zero_native_history",rate=rate,original=rows[i]["file"],native_denoises=0,
                               maximum_drift=float(drift.max()),rms=float(drift.square().mean().sqrt()),
                               baseline_issue_ms=history_ms))
    out=ROOT/"online_audit.csv"
    tab=pd.DataFrame(checks)
    tab.to_csv(out,index=False)
    assert tab.maximum_drift.lt(6e-3).all() and tab.rms.lt(1e-3).all(),tab
    write(ROOT/"online_audit.json",dict(code=sha_file(__file__),artifact=sha_file(artifact),release=sha_file(RELEASE),
                                  checks=len(tab), table=sha_file(out),target_tensors_read=0))
    print(tab.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
