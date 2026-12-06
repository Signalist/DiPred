"""Run the learned stage state with exactly the original four denoises."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from archive_stage import matching_bank
from episode_data import Support
from fit_material import set_device
from fit_stage_state import HERE, OUT, STEPS, predict, restore
from fit_state import restored
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from revision_data import ReferenceIssue
from stage_directions import BASE
from stage_state import ARMS, common_span, decode, input_fields
from state_data import OUT as STATE, UNIT


class Issue:
    def __init__(self,seed,arm,step):
        root=OUT/str(seed)
        info=json.loads((root/"receipt.json").read_text())
        self.model=restore(root,arm,step,info["weights"][arm])
        self.arm=arm
        self.reference=ReferenceIssue()
        self.simple=restored("simple_fit",42)
        self.support=Support()
        n=json.loads((STATE/"cache.json").read_text())["normalization"]
        self.mean=torch.as_tensor(n["mean"],device="cuda").reshape(1,2,1,1,1)
        self.std=torch.as_tensor(n["std"],device="cuda").reshape(1,2,1,1,1)
        self.steps=[]

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] observations")
        x=x.contiguous()
        configure()
        self.steps.clear()
        staged=[]
        runner=self.reference
        network=runner.native.native.net.net
        registered=[network.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0]))),
                    network.out.register_forward_hook(lambda _,args,out:staged.append(out.unflatten(1,(2,20))*self.std+self.mean))]
        try:
            refs=runner(x)
        finally:
            for hook in registered:
                hook.remove()
        assert self.steps==[99,66,33,0] and runner.denoises==4*len(x) and len(staged)==4
        b=refs["native"]
        assert (staged[-1]-b).abs().max()<3e-6
        p=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        native_defaults()
        know=dict(refs,x=x,simple_refit=p,support=short_issues(x,self.support),stage66=staged[1],stage33=staged[2],stage0=staged[3])
        a,q=input_fields(know,self.arm)
        out,_=self.model(a,q,self.arm=="parallel_ordered")
        return .5*(p+refs["ordinary_logit"])+decode(out,common_span(know))


@torch.inference_mode()
def audit(seed,arm):
    root=OUT/str(seed)
    stamp=json.loads((root/"receipt.json").read_text())
    if stamp["code"]!=digest(HERE/"fit_stage_state.py") or stamp["model"]!=digest(HERE/"stage_state.py"):
        raise ValueError("trained code identity has changed")
    for k,r in stamp["weights"].items():
        for step,identity in r["weights"].items():
            assert digest(root/f"{k}_{step}.pt")==identity
    r=pd.read_csv(root/"physical_leads.csv.gz")
    keys=["panel","stratum","file","origin","shift","arm","checkpoint"]
    assert len(r)==stamp["physical_leads"] and not r.duplicated([*keys,"lead"]).any()
    assert r.groupby(keys).lead.nunique().eq(20).all()
    plots=list(root.glob("*.png"))
    assert len(plots)==4
    for a in plots:
        with Image.open(a) as view:
            assert view.width*2==view.height*5
    live=Issue(seed,arm,STEPS[-1])
    bank,index,_,_=matching_bank()
    ids=index.loc[index.role.eq("source_selection")].index[:3].to_numpy()
    test={k:v[ids] for k,v in bank.items()}
    test["support"]=short_issues(test["x"],live.support)
    expected=.5*(test[BASE]+test["ordinary_logit"])+predict(live.model,test,arm)
    verified=[]
    for j,idx in enumerate(ids):
        x,y=(test[k][j:j+1] for k in ("x","y"))
        torch.cuda.synchronize()
        start=perf_counter()
        value=live(x)
        torch.cuda.synchronize()
        ms=1000*(perf_counter()-start)
        truth=expected[j:j+1]
        drift=float((value-truth).abs().max())
        relative=float(((value-y).square().mean()/(truth-y).square().mean()-1).abs())
        assert value.shape==x.shape and value.isfinite().all() and drift<.004 and relative<.012
        verified.append(dict(file=index.loc[idx,"file"],denoise_steps=list(live.steps),elapsed_ms=ms,
                             drift_m_s=drift,relative_mse=relative))
    pd.DataFrame(verified).to_csv(root/f"online_{arm}.csv",index=False)
    evidence=dict(code=digest(HERE/"issue_stage_state.py"),paired_training=digest(root/"receipt.json"),
                  verified_live_windows=len(verified),official_physical_leads=len(r),independent_confirmation_opened=0)
    (root/f"online_{arm}.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("Verified",len(verified),"real measured forecasts at four original denoises",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--arm",choices=ARMS,default="ordered")
    p.add_argument("--step",choices=STEPS,type=int,default=STEPS[-1])
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if not a.audit and (a.observed is None or a.forecast is None):
        p.error("supply observed and forecast files or use --audit")
    set_device()
    if a.audit:
        audit(a.seed,a.arm)
    else:
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        yhat=Issue(a.seed,a.arm,a.step)(x[None] if single else x)
        np.save(a.forecast,(yhat[0] if single else yhat).cpu().numpy())
