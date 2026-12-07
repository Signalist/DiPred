"""Run the supervised frozen-state readout without additional native denoises."""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from condition_issue import directions,native_defaults
from cylinder_data import BASE
from issue_centres import CHOICES,means,observed
from issue_cylinder_state import TIMES
from issue_history_response import PureHistory
from issue_prospective_band import Forecaster
from kinematics_data import physical
from projected_phase import short_issues
from reuse_readout import ARMS,OUT,ROOT,SEED,STEPS,Readout,inputs
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from spectral_phase_data import load as panels
from train_prefix import configure


class Issue:
    def __init__(self,fold,domain,arm):
        self.domain=domain
        self.arm=arm
        self.truth_free=PureHistory(fold) if domain=="measured" else None
        self.native=Forecaster()
        frozen=self.native.spatial.engine.forecast

        def record(x):
            self.context=frozen(x)
            return self.context

        self.native.spatial.engine.forecast=record
        path=OUT/f"{domain}_{fold}_{arm}_{STEPS[-1]}.pt"
        assert read_json(OUT/"receipt.json")["products"][path.name]==sha_file(path)
        self.net=Readout().cuda().eval()
        self.net.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
        self.steps=[]

    @torch.no_grad()
    def __call__(self,x,rate):
        assert x.shape[1:]==(2,20,32,64) and rate in (1,2) and x.isfinite().all()
        native_defaults()
        torch.cuda.synchronize()
        now=perf_counter()
        _,forecasts=self.native(x,rate)
        k=self.context
        self.context=None
        spatial=self.native.spatial
        self.steps=list(spatial.engine.steps)
        assert self.steps==TIMES and spatial.engine.reference.denoises==4*len(x)
        table=pd.DataFrame(dict(rate=[rate]*len(x),dx=spatial.dx,dy=spatial.dy,dt=.02*rate))
        with torch.enable_grad():
            point=spatial.predict(x,k["midpoint"],table,k["native"]).detach()
        extra=short_issues(x,self.native.helper)
        bank=dict(x=x,native=k["native"],history_endpoint=k["history_endpoint"],hindcast=extra,**{BASE:point})

        if self.truth_free is None:
            base=forecasts[str(SEED)]["full"].cuda()
        else:
            hist=self.truth_free
            strict=torch.stack([s["strict_full"].cuda() for s in forecasts.values()]).mean(0)
            u=physical(hist.path.center(x)[0])
            h=hist.point(x,u,strict,rate)
            tangent=hist.secant(x,rate,directions(x,hist.path.helper)["aligned"])
            mean,_=means((x,k["native"],table.to_dict("records")),h,strict,u,tangent,hist.fold,hist.path.helper)
            base=h+mean
            assert hist.path.native is None and hist.path.center.issue.native is None
            assert all(not m.source.spatial.engine.steps for m in hist.path.strict)
        q,local,obs,state=inputs(SimpleNamespace(x=x,native=k["native"]),bank,table,base)
        d,_=self.net(q,local,state[self.arm],obs)
        torch.cuda.synchronize()
        self.millis=(perf_counter()-now)*1000
        return (base+d).cpu()


@torch.no_grad()
def audit():
    record=[]
    steps=STEPS[-1]
    expected=pd.read_csv(OUT/"physical_leads.csv.gz").query("checkpoint==@steps and arm=='recurrent'")
    sets,_=panels()
    for domain in CHOICES:
        index,_=observed(domain)
        _,held=fold_arrays(index["rows"],FOLDS[0])
        tool=Issue(0,domain,"recurrent")
        for rate in (1,2):
            j=next(i for i in held if index["rows"][i]["rate"]==rate)
            x=index["x"][j:j+1].cuda().contiguous()
            obs=index["rows"][j]
            prediction=tool(x,rate)
            y=sets[domain].target[j:j+1].cpu()
            current=(prediction-y).double().square().mean((0,1,3,4))
            e=expected[expected.modality.eq(domain)&expected.rate.eq(rate)&expected.file.eq(obs["file"])
                       &expected.origin.eq(obs["origin"])].sort_values("lead")
            assert e.lead.tolist()==list(range(1,21))
            drift=(torch.from_numpy(e.mse.to_numpy())-current).abs().max().item()
            assert drift<5e-6,drift
            record.append(dict(domain=domain,file=obs["file"],rate=rate,elapsed_ms=tool.millis,
                               native_denoises=len(tool.steps),maximum_physical_mse_drift=drift))
    t=pd.DataFrame(record)
    assert t.native_denoises.tolist()==[4,4,4,4]
    p=ROOT/"online.csv"
    t.to_csv(p,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),fits=sha_file(OUT/"receipt.json"),table=sha_file(p),
          native_denoises=int(t.native_denoises.sum()),target_reads_inside_issue=0))
    print(t.to_string(index=False),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    p.add_argument("--domain",choices=CHOICES,default="measured")
    p.add_argument("--rate",type=int,choices=(1,2),default=2)
    p.add_argument("--fold",type=int,choices=range(len(FOLDS)),default=0)
    p.add_argument("--arm",choices=ARMS,default="recurrent")
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    configure()
    torch.set_num_threads(4)
    if a.audit:
        audit()
        return
    if a.observed is None or a.forecast is None:
        p.error("physical observation and forecast paths are required")
    x=torch.as_tensor(np.load(a.observed,allow_pickle=False),dtype=torch.float32,device="cuda")
    assert x.shape==(2,20,32,64)
    prediction=Issue(a.fold,a.domain,a.arm)(x[None].contiguous(),a.rate)
    np.save(a.forecast,prediction[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
