"""Issue the consolidated capacity control with Native-aware or strict history inputs."""

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import pandas as pd
import torch

from build_issue import aux_full, load, short_forecasts
from capacity_target_support import ARMS, OUT, restore_wide, wide_features
from cylinder_data import HISTORY
from episode_data import Support
from fit_confidence import clock_apply
from fit_cylinder_state import predict, restore
from history_basis import native_defaults
from innovation_fields import InnovationReadout
from issue_cylinder_state import TIMES, frozen_spatial_issue
from issue_hindcast import Issue as FrozenIssue, pinned_head
from issue_innovations import estimate
from issue_prefix_adapt import restore as restore_prefix
from kinematics_data import digest
from motion_controls import SEEDS
from motion_query import RESULTS as QUERY, legal_bank
from projected_phase import short_issues
from run_factorial import OUT as FACTORIAL, WEIGHTS
from run_hindcast import OUT as ANCHORS
from run_innovations import read_json, write
from train_prefix import anchor_model, configure
from train_target_support import HERE


class StrictHistory:
    def __init__(self,seed):
        self.spatial=frozen_spatial_issue("history_endpoint")
        self.helper=Support()
        p=FACTORIAL/str(seed)
        self.head=pinned_head(p/"strict_history"/"history",InnovationReadout)
        key=read_json(WEIGHTS)["models"]["motion_zero_native"][str(seed)]
        self.state=restore("history_only",600,QUERY/"motion_zero_native"/str(seed),{"heads":{"history_only":key}})
        self.clock={int(k):v for k,v in read_json(p/"lock.json")["strict_clock"].items()}

    def __call__(self,x,rate):
        native_defaults()
        endpoint=self.spatial.engine.run(x)
        assert self.spatial.engine.steps==[]
        idx=pd.DataFrame(dict(rate=[rate]*len(x),dt=.02*rate,dx=self.spatial.dx,dy=self.spatial.dy))
        spatial=self.spatial.predict(x,endpoint,idx)
        bank=dict(x=x,hindcast=short_issues(x,self.helper),history_endpoint=endpoint,**{HISTORY:spatial})
        raw=predict(self.state,legal_bank(bank,idx,"motion_zero_native"),idx,"history_only")
        blended,_=clock_apply(self.clock,idx,spatial,raw-spatial)
        return estimate(self.head,x,blended,spatial,endpoint,spatial,rate,"history")


class Issue:
    def __init__(self,seed=42,arm="wide_native"):
        if arm not in ARMS:
            raise ValueError(f"unknown capacity arm {arm}")
        self.arm=arm
        self.model=restore_wide(seed,arm,1200)
        prefix,_=restore_prefix(seed,())
        coefs=read_json(ANCHORS/str(seed)/"lock.json")["coefficients"]
        if arm=="wide_history":
            self.upstream=StrictHistory(seed)
            self.helper=self.upstream.helper
            span=None
        else:
            self.upstream=FrozenIssue(seed)
            self.helper=self.upstream.native.old.helper
            span=anchor_model(seed)
        self.frozen=SimpleNamespace(prefix=prefix,span=span,blends=[coefs[str(k)] for k in (1,2)])

    def prepare(self,x,rate):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all() or rate not in (1,2):
            raise ValueError("expected finite [B,2,20,32,64] and rate code 1 or 2")
        with torch.inference_mode(False), torch.enable_grad():
            x=x.clone() if x.is_inference() else x
            if self.arm=="wide_history":
                return None,self.upstream(x,rate),None
            return self.upstream.prepare(x,rate)

    @torch.inference_mode()
    def readout(self,x,a,h,b,rate,aux=None,past=None):
        rates=x.new_full((len(x),),rate)
        if aux is None:
            aux=aux_full(x,self.helper).cuda() if self.arm!="wide_native" else None
        if past is None:
            past=short_forecasts(x,self.helper).cuda()
        info=wide_features(self.frozen,x,a,h,b,aux,rates,past,self.arm)
        return self.model(*info)[0]

    def __call__(self,x,rate):
        return self.readout(x,*self.prepare(x,rate),rate)


def audit(seed):
    arms=("wide_native","wide_history")
    archive,idx=load("registered_replay",past_only=True)
    log=[]
    for arm in arms:
        tool=Issue(seed,arm)
        for rate,t in idx.groupby("rate"):
            for i in t.index[~t.file.duplicated()][:2]:
                x=archive["x"][i:i+1].cuda().contiguous()
                h=archive["anchors"][seed]["H"][i:i+1].cuda()
                a=archive["anchors"][seed]["A"][i:i+1].cuda() if arm=="wide_native" else None
                b=archive["references"]["native"][i:i+1].cuda() if arm=="wide_native" else None
                aux=archive["auxiliary"][i:i+1].cuda()
                past=archive["past_issues"][i:i+1].cuda()
                expected=tool.readout(x,a,h,b,int(rate),aux,past)
                torch.cuda.synchronize()
                start=perf_counter()
                with torch.inference_mode():
                    measured=tool(x,int(rate))
                torch.cuda.synchronize()
                elapsed=1000*(perf_counter()-start)
                error=measured-expected
                rms=error.square().mean().sqrt().item()
                assert rms<.001 and error.abs().max().item()<.006
                steps=tool.upstream.spatial.engine.steps if arm=="wide_history" else tool.upstream.native.steps
                assert steps==([] if arm=="wide_history" else TIMES)
                log.append(dict(arm=arm,file=idx.file.iloc[i],rate=rate,origin=idx.origin.iloc[i],
                                total_ms=elapsed,native_steps=steps,rms=rms,max_diff=error.abs().max().item()))
    table=pd.DataFrame(log)
    path=HERE/"capacity_online.csv"
    table.to_csv(path,index=False)
    write(HERE/"capacity_online_receipt.json",dict(code=digest(Path(__file__)),csv=digest(path),
          freeze=digest(OUT/str(seed)/"freeze.json"),native_windows=4,zero_native_windows=4,
          native_denoises=16,independent_confirmation_opened=0))
    print(table.groupby("arm")[["total_ms","rms"]].median().to_string(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    configure()
    audit(p.parse_args().seed)
