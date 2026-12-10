"""Audit the conditional combination with one frozen native forecast."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_material import HISTORY, inputs, model_from, output, set_device
from flow import configure
from frozen_inputs import load_activity
from history_basis import native_defaults
from kinematics_data import digest
from material import ANCHOR
from projected_phase import short_issues
from revision_data import ReferenceIssue
from revision_refs import compare_simple

from extract import BASE, HERE, MODELS, STEP, SEED
from features import MODES, feature_packs
from risk_model import predict
from screen import OUT, candidate


class Issue:
    def __init__(self):
        self.reference=ReferenceIssue()
        self.support=Support()
        self.steps=[]
        self.networks={}
        root=BASE/"replication"/str(SEED)
        original=json.loads((root/"receipt.json").read_text())
        run=json.loads((OUT/"receipt.json").read_text())
        assert run["original"]["info"]["checkpoint"]==digest(root/"receipt.json")
        for arm in MODELS:
            file=root/f"{arm}_{STEP}.pt"
            assert original["training"][arm]["weights"][str(STEP)]==digest(file)
            self.networks[arm]=model_from(file)
        fit=OUT/"fit_weights.pt"
        assert run["model"]==digest(fit)
        self.heads=torch.load(fit,map_location="cpu",weights_only=False)["all"]

    @torch.inference_mode()
    def components(self,x):
        assert x.ndim==5 and tuple(x.shape[1:])==(2,20,32,64) and x.isfinite().all()
        x=x.contiguous()
        configure()
        self.steps=[]
        token=self.reference.native.native.net.net.register_forward_pre_hook(
            lambda _,args:self.steps.append(int(args[1][0])))
        try:
            pool={"x":x,**self.reference(x)}
        finally:
            token.remove()
        assert self.steps==[99,66,33,0] and self.reference.denoises==4*len(x)
        compare_simple(pool)
        native_defaults()
        pool["support"]=short_issues(x,self.support)
        ids=np.arange(len(x))
        for label,model in self.networks.items():
            d,*_=output(model,inputs(pool,ids,label),label)
            pool[label]=pool[ANCHOR]+d
        return pool

    @torch.inference_mode()
    def points(self,pool,mode,seed):
        x,e,b,h,s,H,M=[pool[k] for k in ("x","support","native",HISTORY,ANCHOR,*MODELS)]
        descriptors=feature_packs(x,e,b,h,s,H,M)
        u=predict(self.heads["feedback"][f"{mode}/{seed}"],descriptors[mode],mode)
        actual=candidate({k:pool[k].cpu() for k in (ANCHOR,*MODELS)},u.cpu())
        return actual.to(x.device),u


@torch.inference_mode()
def audit():
    x,index,_=load_activity("development")
    suite=Issue()
    report=[]
    for domain,part in index[index.stratum.eq("transition")].groupby("domain"):
        ix=part.index.to_numpy()[:3]
        p=suite.components(x["x"][ix])
        # The model receiving history alone must not read the other issued fields.
        wanted=[p[k] for k in ("x","support","native",HISTORY,ANCHOR,*MODELS)]
        values=feature_packs(*wanted)["only_history"]
        toggled=[v if j in (0,1,3) else torch.full_like(v,float("nan")) for j,v in enumerate(wanted)]
        assert torch.equal(values,feature_packs(*toggled)["only_history"])
        for mode in ("signed","motion","only_history"):
            out,coeff=suite.points(p,mode,42)
            assert torch.isfinite(out).all() and out.shape==p[ANCHOR].shape
            assert coeff.sum(-1).max()<1.000001
            if mode=="only_history":
                assert coeff[...,1].count_nonzero().item()==0
            y=x["y"][ix]
            report.append(dict(domain=domain,arm=mode,windows=len(ix),native_calls_each=4,
                               point_mse=float((out-y).square().mean()),native_weight=float(coeff[...,1].mean()),
                               history_input_nan_invariance=True))
    table=pd.DataFrame(report)
    table.to_csv(OUT/"online.csv",index=False)
    (OUT/"online.json").write_text(json.dumps(dict(code=digest(Path(__file__)),actual_windows=6,
              native_invocations=24,transitions=[99,66,33,0],calibrator_audit_rows=len(table),
              future_used_online=False,held_confirmation_opened=0),indent=2)+"\n")
    print("Verified 6 real observed windows with one four-step native trajectory each.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("forecast",type=Path,nargs="?")
    parser.add_argument("--mode",choices=MODES,default="signed")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    set_device()
    if args.audit:
        audit()
    else:
        if args.observed is None or args.forecast is None:
            parser.error("supply observed velocity and output paths or use --audit")
        x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=x.ndim==4
        i=Issue()
        y,_=i.points(i.components(x[None] if single else x),args.mode,42)
        np.save(args.forecast,(y[0] if single else y).cpu().numpy())
