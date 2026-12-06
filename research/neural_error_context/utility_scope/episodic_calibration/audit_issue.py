"""Check the observed assignment boundary and genuine frozen-backbone issue behavior."""
import time

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_proposal import CENTER, final_proposal,location
from horizon_data import horizon_cache,horizon_tokens
from issue_calibrated import WindowIssue
from kinematics_data import device,physical,prepare
from readout_data import batches,frozen_state
from support_data import HERE,context_tokens,token_cache
from calibrator import strip_context


@torch.inference_mode()
def run():
    device()
    role="sim_validation"
    raw=prepare(role)
    meta,y,scale,catalog=next(batches(role,frozen_state()))
    x=raw["x"][:8].cuda().contiguous()
    assert meta[:8]==raw["meta"][:8]
    aux=Support()
    sample=x[:1]
    altered=sample.clone()
    altered[:,:,8:12]+=.021
    standard=context_tokens(sample,aux)
    changed=context_tokens(altered,aux)
    assert torch.equal(standard["key"][...,:2,:],changed["key"][...,:2,:])
    assert not torch.equal(standard["paired"][...,:2,:],changed["paired"][...,:2,:])
    h0=horizon_tokens(sample,aux)
    h1=horizon_tokens(altered,aux)
    assert torch.equal(h0["key"][...,:6,:],h1["key"][...,:6,:])
    assert not torch.equal(h0["aligned"][...,:6,:],h1["aligned"][...,:6,:])
    assert torch.equal(h0["aligned"][...,1,:],h1["aligned"][...,1,:])
    complete=token_cache(role)
    intervals=horizon_cache(role)
    scale=scale[:8,0,...,0]
    h,u,poses,feat=catalog[CENTER]
    h,u,feat,direction=([f[:8] for f in (h,u,feat,poses["aligned"])])
    truth=physical(y[:8])
    records=[]
    scenarios=(("calibrated","aligned_support"),("horizon","long_aligned"),("robust","risk_robust"))
    for kind,arm in scenarios:
        net=WindowIssue(kind,"cylinder_high",42,arm)
        yhat=net(x)
        if kind=="calibrated":
            p=location("proposal","cylinder_high",42,"interleaved")
            first,_=final_proposal(p,"cylinder_high",42,feat.shape[-1])
            original=first(feat,scale)
            t={k:complete[k][:8].cuda() for k in ("key","paired")}
            coefficient,_,_=net.model(strip_context(feat),original,scale,t["key"],t["paired"])
        elif kind=="horizon":
            v=[intervals[k][:8].cuda() for k in ("key","aligned","misplaced")]
            coefficient,_,_=net.model(strip_context(feat),scale,*v,arm)
        else:
            coefficient=net.model(feat,scale)
        candidate=physical(h+(coefficient[:,None,:,:,None,:]*torch.stack((u,direction),-1)).sum(-1))
        delta=float((yhat-candidate).abs().max())
        error=(candidate-truth).square().mean().item()
        rel=abs((yhat-truth).square().mean().item()/error-1)
        assert delta<.001 and rel<.004 and net.denoises==32,(kind,delta,rel)
        times=[]
        for i in range(4):
            torch.cuda.synchronize()
            time0=time.monotonic()
            value=net(sample)
            torch.cuda.synchronize()
            if i:
                times.append(1000*(time.monotonic()-time0))
        assert value.shape==(1,2,20,32,64) and value.isfinite().all() and net.denoises==4
        records.append(dict(method=kind,batch_max_diff=delta,batch_mse_rel_drift=rel,
            single_native_denoises=net.denoises,warm_A100_median_ms=np.median(times),
            visibility_boundary_verified=True))
    pd.DataFrame(records).to_csv(HERE/"issue_audit.csv",index=False)


if __name__=="__main__":
    run()
