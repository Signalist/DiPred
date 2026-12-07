"""Issue frame or surrogate residual predictions from one actual frozen DiPred trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_frame_context import OUT as FRAME,STEPS,restore as frame_restore
from fit_regime_probe import restore as probe_restore
from fit_surrogate_regime import ARMS as SHORT_ARMS,OUT as LEARNER,extras,pack
from frame_context import ARMS as FRAME_ARMS,inputs as frame_inputs,support_raw
from issue_prospective_band import Forecaster,TIMES
from issue_training_windows import previous
from native_components_history import SEEDS
from regime_data import ROOT,assemble,directions,fixed_features,moments
from ridge_data import FOLDS
from run_innovations import read_json
from short_surrogate import OUT as SHORT,episodes,forecasters,restore as short_restore
from train_prefix import configure


class RegimeIssue:
    def __init__(self,arm,fold,seed):
        self.arm=arm
        self.frame=arm in FRAME_ARMS
        released=FRAME if self.frame else LEARNER
        self.folder=released/str(seed)
        k=f"{fold}/{arm}"
        assert sha_file(self.folder/k/"receipt.json")==read_json(self.folder/"receipt.json")["fits"][k]
        self.regime_path=self.folder/k
        self.main=Forecaster()
        self.helper=Support()
        if self.frame:
            self.net=frame_restore(self.regime_path,STEPS[-1])
        else:
            root=SHORT/str(seed)
            key=f"{fold}/full"
            assert sha_file(root/key/"receipt.json")==read_json(root/"receipt.json")["fits"][key]
            self.aux=short_restore(root/key)
            self.net=probe_restore(self.regime_path,40,STEPS[-1])

    @torch.inference_mode()
    def read(self,x,c,h,b,rate):
        rates=torch.full((len(x),),rate,device=x.device)
        if self.frame:
            cues=frame_inputs(x,c,h,b,rates,support_raw(x,self.helper),self.arm)
            return (c+self.net(*cues)[0]).cpu()
        basis,norm=directions(c,h,b)
        fixed=fixed_features(x,c,h,b,rates,norm)
        data=dict(x=x,rows=pd.DataFrame({"rate":[rate]*len(x)}),fixed=fixed)
        source=episodes(data)
        short=forecasters(source,list(range(len(x))),self.aux)
        cond,_=extras(data,source,short)
        features=pack(fixed,cond,self.arm)
        active=torch.cat([moments(d,d)>.5 for d in basis],dim=1)
        return assemble(c,basis,self.net(features)*active).cpu()

    def __call__(self,x,rate):
        if x.shape!=(1,2,20,32,64) or rate not in (1,2) or not x.isfinite().all():
            raise ValueError("expected one finite physical history and its registered clock")
        shared,details=self.main(x,rate)
        c,h=(torch.stack([details[str(s)][k] for s in SEEDS]).mean(0).cuda() for k in ("full","strict_full"))
        assert self.main.spatial.engine.steps==TIMES and self.main.spatial.engine.reference.denoises==4
        assert all(p.pure_history.spatial.engine.steps==[] for p in self.main.seed.values())
        return self.read(x,c,h,shared["native"].cuda(),rate)


@torch.no_grad()
def audit():
    old,note=previous()
    assert "y" not in old
    rows=[]
    identities={}
    for arm in ("flow_signed","learned_signed"):
        api=RegimeIssue(arm,0,42)
        identities[arm]=sha_file(api.folder/"receipt.json")
        for rate in (1,2):
            j=next(i for i,r in enumerate(old["rows"]) if r["group"] in FOLDS[0] and r["rate"]==rate)
            w=slice(j,j+1)
            x=old["x"][w].cuda().contiguous()
            c,h=(torch.stack([old["predictions"][str(s)][k][w] for s in SEEDS]).mean(0).cuda()
                 for k in ("full","strict_full"))
            ref=api.read(x,c,h,old["shared"]["native"][w].cuda(),rate)
            torch.cuda.synchronize()
            t=perf_counter()
            y=api(x,rate)
            torch.cuda.synchronize()
            ms=(perf_counter()-t)*1000
            rms=(ref-y).square().mean().sqrt().item()
            assert rms<.0001
            rows.append(dict(arm=arm,rate=rate,file=old["rows"][j]["file"],rms_m_s=rms,elapsed_ms=ms,
                             calls=api.main.spatial.engine.reference.denoises))
    file=ROOT/"online.csv"
    pd.DataFrame(rows).to_csv(file,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),weights=identities,previous=note,
        target_values_read=0,new_native_denoises=sum(r["calls"] for r in rows),new_confirmation_opened=0,
        products={file.name:sha_file(file)}))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("observed",type=Path,nargs="?")
    cli.add_argument("forecast",type=Path,nargs="?")
    cli.add_argument("--arm",choices=(*FRAME_ARMS,*SHORT_ARMS),default="learned_signed")
    cli.add_argument("--seed",type=int,default=42)
    cli.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    cli.add_argument("--rate",type=int,choices=(1,2),default=2)
    cli.add_argument("--audit",action="store_true")
    a=cli.parse_args()
    configure()
    if a.audit:
        audit()
    else:
        if a.observed is None or a.forecast is None:
            cli.error("provide input and output NumPy paths")
        x=np.load(a.observed,allow_pickle=False)
        if x.shape!=(2,20,32,64) or not np.isfinite(x).all():
            cli.error("expected finite velocity [2,20,32,64]")
        p=RegimeIssue(a.arm,a.fold,a.seed)
        y=p(torch.as_tensor(x[None],device="cuda",dtype=torch.float32).contiguous(),a.rate)
        with a.forecast.open("xb") as f:
            np.save(f,y[0].numpy(),allow_pickle=False)
