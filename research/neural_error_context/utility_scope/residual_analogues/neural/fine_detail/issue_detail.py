"""Issue a trained finest-detail update with the original native budget."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from detail_state import ARMS, BASE, encode_inputs, physical
from episode_data import Support
from fit_detail_state import HERE, OUT, STEPS, predict, restore
from fit_material import set_device
from fit_state import restored
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from revision_data import ReferenceIssue, load_roles
from revision_refs import compare_simple
from state_data import OUT as STATE_OUT, UNIT


class Issue:
    def __init__(self,seed,arm,step):
        root=OUT/str(seed)
        rec=json.loads((root/"receipt.json").read_text())
        self.model=restore(root,arm,step,rec["weights"][arm])
        self.arm=arm
        self.reference=ReferenceIssue()
        self.simple=restored("simple_fit",42)
        self.support=Support()
        norm=json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean=torch.as_tensor(norm["mean"],device="cuda").reshape(1,2,1,1,1)
        self.std=torch.as_tensor(norm["std"],device="cuda").reshape(1,2,1,1,1)
        self.steps=[]

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] history at the official grid")
        x=x.contiguous()
        configure()
        self.steps.clear()
        runner=self.reference
        hook=runner.native.native.net.net.register_forward_pre_hook(lambda _,args:self.steps.append(int(args[1][0])))
        try:
            cache=runner(x)
        finally:
            hook.remove()
        assert self.steps==[99,66,33,0] and runner.denoises==len(x)*4
        b=cache["native"]
        p=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        native_defaults()
        known=dict(cache,x=x,simple_refit=p,support=short_issues(x,self.support))
        e,q=encode_inputs(known,self.arm)
        d,_=self.model(e,q,self.arm=="parallel_native")
        return .5*(p+cache["ordinary_logit"])+physical(d)


@torch.inference_mode()
def audit(seed,arm):
    root=OUT/str(seed)
    lock=json.loads((root/"receipt.json").read_text())
    assert lock["code"]==digest(HERE/"fit_detail_state.py") and lock["network"]==digest(HERE/"detail_state.py")
    for k,reading in lock["weights"].items():
        for step,w in reading["weights"].items():
            assert digest(root/f"{k}_{step}.pt")==w
    d=pd.read_csv(root/"physical_leads.csv.gz")
    grouping=["panel","stratum","origin","shift","file","arm","checkpoint"]
    assert len(d)==lock["scored_physical_leads"] and not d.duplicated([*grouping,"lead"]).any()
    assert d.groupby(grouping).lead.nunique().eq(20).all()
    figs=list(root.glob("*.png"))
    assert len(figs)==8
    for png in figs:
        with Image.open(png) as img:
            assert img.width*2==img.height*5
    runtime=Issue(seed,arm,STEPS[-1])
    keys=["x","y",BASE,"native","ordinary_logit","empirical"]
    bank,idx,_=load_roles(("source_selection",),keys)
    ids=idx.loc[idx["shift"].eq(4)].index[:3].to_numpy()
    subset={key:v[ids] for key,v in bank.items()}
    compare_simple(subset)
    subset["support"]=short_issues(subset["x"],runtime.support)
    expected=.5*(subset[BASE]+subset["ordinary_logit"])+predict(runtime.model,subset,arm)
    verified=[]
    for pos,i in enumerate(ids):
        x,y=(subset[k][pos:pos+1] for k in ("x","y"))
        torch.cuda.synchronize()
        start=perf_counter()
        forecast=runtime(x)
        torch.cuda.synchronize()
        ms=1000*(perf_counter()-start)
        e=expected[pos:pos+1]
        gap=float((forecast-e).abs().max())
        relative=float(((forecast-y).square().mean()/(e-y).square().mean()-1).abs())
        assert forecast.isfinite().all() and forecast.shape==x.shape and gap<.004 and relative<.012
        verified.append(dict(file=idx.loc[i,"file"],native_steps=list(runtime.steps),max_velocity_difference=gap,
                             relative_mse_difference=relative,elapsed_ms=ms))
    pd.DataFrame(verified).to_csv(root/f"online_{arm}.csv",index=False)
    result=dict(code=digest(Path(__file__)),train_receipt=digest(root/"receipt.json"),scored_rows=len(d),
                original_grid_dependencies_inference=0,live_verified_examples=len(verified),independent_confirmation_opened=0)
    (root/f"online_{arm}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Verified",len(verified),"real single-trajectory four-denoise issues",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--arm",choices=ARMS,default="state_native")
    p.add_argument("--step",type=int,choices=STEPS,default=STEPS[-1])
    args=p.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        p.error("provide observation and forecast .npy paths, or use --audit")
    set_device()
    if args.audit:
        audit(args.seed,args.arm)
    else:
        x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        z=Issue(args.seed,args.arm,args.step)(x[None] if single else x)
        np.save(args.forecast,(z[0] if single else z).cpu().numpy())
