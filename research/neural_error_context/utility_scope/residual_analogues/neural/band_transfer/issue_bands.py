"""Reproduce the band diagnostic through one live native DiPred issue."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image
import torch

from band_readout import BASE
from episode_data import Support
from fit_material import set_device
from fit_state import restored
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from replicate_bands import FITTED, HERE, OUT, predict
from revision_data import ReferenceIssue, load_roles
from revision_refs import compare_simple
from state_data import OUT as STATE_OUT, UNIT


class Issue:
    def __init__(self, fit, arm):
        archive = json.loads((OUT/"receipt.json").read_text())
        self.arm = arm
        if arm!="midpoint":
            reading = archive["fits"][fit]["parameters"][arm]
            self.w = {arm:[[torch.as_tensor(v,device="cuda") for v in seq] for seq in reading]}
        self.references = ReferenceIssue()
        self.simple = restored("simple_fit",42)
        self.auxiliary = Support() if arm!="midpoint" else None
        ident = json.loads((STATE_OUT/"cache.json").read_text())["normalization"]
        self.mean = torch.as_tensor(ident["mean"],device="cuda").reshape(1,2,1,1,1)
        self.std = torch.as_tensor(ident["std"],device="cuda").reshape(1,2,1,1,1)
        self.calls = []

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite [N,2,20,32,64] physical observations")
        x=x.contiguous()
        configure()
        runner=self.references
        self.calls.clear()
        observe=runner.native.native.net.net.register_forward_pre_hook(lambda _,args:self.calls.append(int(args[1][0])))
        try:
            refs=runner(x)
        finally:
            observe.remove()
        assert self.calls==[99,66,33,0] and runner.denoises==4*len(x)
        b=refs["native"]
        p=b+UNIT*self.simple.encoder((x-self.mean)/self.std,(b-self.mean)/self.std)
        if self.arm=="midpoint":
            return .5*(p+refs["ordinary_logit"])
        native_defaults()
        pack=dict(refs,x=x,support=short_issues(x,self.auxiliary),simple_refit=p)
        return p+predict(pack,self.w)[self.arm]


@torch.inference_mode()
def audit(fit,arm):
    lock=json.loads((OUT/"receipt.json").read_text())
    assert lock["code"]==digest(HERE/"replicate_bands.py")
    raw=pd.read_csv(OUT/"physical_leads.csv.gz")
    cols=["fit","panel","stratum","file","origin","shift","arm"]
    assert len(raw)==lock["real_future_leads"]
    assert not raw.duplicated([*cols,"lead"]).any() and raw.groupby(cols).lead.nunique().eq(20).all()
    figs=list(OUT.glob("*.png"))
    assert len(figs)==8
    for path in figs:
        with Image.open(path) as image:
            assert image.width*2==image.height*5
    person=Issue(fit,arm)
    fields=["x","y","native",BASE,"empirical","strong_state_history","ordinary_logit"]
    bank,index,_=load_roles(("source_selection",),fields)
    ix=index.loc[index["shift"].eq(4)].index[:3].to_numpy()
    work={k:v[ix] for k,v in bank.items()}
    compare_simple(work)
    if arm=="midpoint":
        expected=.5*(work[BASE]+work["ordinary_logit"])
    else:
        work["support"]=short_issues(work["x"],person.auxiliary)
        expected=work[BASE]+predict({k:v for k,v in work.items() if k!="y"},person.w)[arm]
    verified=[]
    for pos,i in enumerate(ix):
        x,y=(work[k][pos:pos+1] for k in ("x","y"))
        torch.cuda.synchronize()
        start=perf_counter()
        yhat=person(x)
        torch.cuda.synchronize()
        ms=1e3*(perf_counter()-start)
        cached=expected[pos:pos+1]
        velocity_drift=float((yhat-cached).abs().max())
        mse_drift=float(((yhat-y).square().mean()/(cached-y).square().mean()-1.).abs())
        assert yhat.shape==x.shape and yhat.isfinite().all()
        assert velocity_drift<.004 and mse_drift<.012
        verified.append(dict(file=index.loc[i,"file"],denoise_steps=list(person.calls),elapsed_ms=ms,
                             max_velocity_drift=velocity_drift,relative_mse_drift=mse_drift))
    pd.DataFrame(verified).to_csv(OUT/f"online_{arm}.csv",index=False)
    evidence=dict(code=digest(Path(__file__)),fit_receipt=digest(OUT/"receipt.json"),fit=fit,arm=arm,
                  verified_live_windows=len(verified),verified_physical_rows=len(raw),independent_confirmation_opened=0)
    (OUT/f"online_{arm}.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print("Verified",len(verified),"live measured issues with four native denoises",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--arm",choices=(*FITTED,"midpoint"),default="native_signed")
    p.add_argument("--fit",choices=("registry","three_starts"),default="registry")
    args=p.parse_args()
    if not args.audit and (args.observed is None or args.forecast is None):
        p.error("supply observation and forecast paths, or use --audit")
    set_device()
    if args.audit:
        audit(args.fit,args.arm)
    else:
        z=torch.as_tensor(np.load(args.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        single=z.ndim==4
        out=Issue(args.fit,args.arm)(z[None] if single else z)
        np.save(args.forecast,(out[0] if single else out).cpu().numpy())
