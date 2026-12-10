"""Check structural constraints, information flow and independent native replay on real fields."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from differential_data import HERE,FrozenContexts,bundle,stream,prepare,velocity_memory,device
from differential_model import ARMS,DefectField,from_potential,kinematics
from state_data import digest
from field_variants import ANCHOR_ARMS


@torch.inference_mode()
def numerical():
    device()
    pack = bundle("source_selection")
    observe,z,y = [f[:1].cuda() for f in pack["data"]]
    raw,keys=next(iter(stream("source_selection")))
    assert torch.equal(observe.cpu(),raw["x"][:1]) and pack["rows"][0]==keys[0]
    x=observe.clone()
    b=raw["b"][:1].cuda()
    sources = FrozenContexts()
    support,views = sources.caches(x,z,b)
    perturb = x.clone()
    perturb[:,:,12:]+=0.013
    altered = velocity_memory(sources.support,perturb).half()
    assert torch.equal(altered[:,:1],support[:,:1])
    perturb = x.clone()
    perturb[:,:,8:12]+=0.011
    changed = velocity_memory(sources.support,perturb).half()
    assert torch.equal(changed[:,0,:,:6],support[:,0,:,:6])
    assert not torch.equal(changed[:,0,:,6:],support[:,0,:,6:])
    h,q,s,c=views["full"]
    n=DefectField("potential").cuda().eval()
    assert torch.equal(n(h.float(),support.float(),q.float(),c,s),c)
    torch.manual_seed(19)
    # Use an actual measured field to check that the two discrete operators commute.
    rotation,gradient=from_potential(x[:,:,0],details=True)
    err_div = float(kinematics(rotation)[:,1].abs().max())
    err_curl = float(kinematics(gradient)[:,0].abs().max())
    assert max(err_div,err_curl)<2e-7
    # Nonzero deterministic decoder verifies that later per-lead input cannot alter earlier latent predictions.
    n.output[-1].weight.normal_(std=.02)
    q1=q.float().clone()
    q1[:,10:]+=0.39
    p1=n(h.float(),support.float(),q.float(),c,s)
    p2=n(h.float(),support.float(),q1,c,s)
    assert torch.equal(p1[:,:,:10],p2[:,:,:10])
    assert not torch.equal(p1[:,:,10:],p2[:,:,10:])
    # The direct spatial neighbor of the first edge is in-range, not the far boundary.
    point=x[:,:,0].clone()
    point[:,:,:,-1]+=.09
    first=from_potential(point)[...,0]
    second=from_potential(x[:,:,0])[...,0]
    assert torch.equal(first,second)
    out=dict(input_sha=digest(x),rotational_divergence_max=err_div,potential_curl_max=err_curl,
             first_cutoff_only_observed_labels=True,causal_lead_check=True,nonwrapping_boundary=True,
             parameters={arm:sum(p.numel() for p in DefectField(arm).parameters()) for arm in ARMS})
    assert len(set(out["parameters"].values())) == 1
    (HERE/"numerical_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


@torch.inference_mode()
def issue_audit():
    from issue_differential import DifferentialIssue
    device()
    p=bundle("source_selection")
    obs,z,_=[f[:1].cuda() for f in p["data"]]
    pref,_=next(iter(stream("source_selection")))
    assert torch.equal(obs.cpu(),pref["x"][:1])
    b=pref["b"][:1].cuda()
    cache=prepare("source_selection")
    checks=[]
    for arm in ("potential","direct","history","no_error","history_anchor","history_anchor_withdrawal"):
        engine=DifferentialIssue(arm)
        name="history" if arm in ("history",)+ANCHOR_ARMS else "ridge"
        query="history_issue" if arm=="history" else "issue"
        expected=engine.predict_features(cache["memory"][:1].cuda(),(cache["hist"][:1].cuda(),
                    cache[query][:1].cuda(),cache["scale"][:1].cuda(),cache[name][:1].cuda()))
        issued=engine.from_fields(obs,z,b)
        if arm=="history":
            assert torch.equal(issued,engine.from_fields(obs,z,b+.1))
        timed=[]
        for _ in range(4):
            torch.cuda.synchronize()
            start=time.perf_counter()
            result=engine(obs)
            torch.cuda.synchronize()
            timed.append(1000*(time.perf_counter()-start))
        assert engine.calls==(0 if arm=="history" else 4)
        delta=(result-expected).abs()
        assert delta.max()<1e-4 and delta.square().mean().sqrt()<1.2e-5,(arm,delta.max().item())
        checks.append(dict(arm=arm,denoises=engine.calls,issue_ms=np.median(timed),max_delta=delta.max().item(),
                           rmse=delta.square().mean().sqrt().item(),device=torch.cuda.get_device_name(),
                           legal_sha=digest(obs)))
    pd.DataFrame(checks).to_csv(HERE/"issue_audit.csv",index=False)

if __name__=="__main__":
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--issue",action="store_true")
    arg=q.parse_args()
    numerical()
    if arg.issue:
        issue_audit()
