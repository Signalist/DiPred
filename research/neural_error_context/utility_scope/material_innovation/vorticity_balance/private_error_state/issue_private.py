"""Issue a measured error-state forecast from one legal 20-frame observation."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from detail_state import features as detail_features
from fit_detail import OUT as DETAIL, predict as detail_predict, load as detail_load
from fit_horizon_state import fixed_forecast, save_receipt
from fit_private import OUT as PRIVATE, ROOT, predict, load
from issue_horizon import HorizonIssuer
from issue_prospective_band import TIMES
from measured_replay import STRONG, observations
from private_state import features
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ARMS = ("seed_only", "recurrent_seed", "parallel_seed", "detail_aligned")


class Issuer(HorizonIssuer):
    def __init__(self, fold, arms):
        super().__init__(fold, ())
        self.models = {}
        for arm in arms:
            if arm == "seed_only":
                continue
            folder = DETAIL/"42" if arm == "detail_aligned" else PRIVATE/"main/42"
            key = f"{fold}/{arm}"
            path = folder/key
            assert sha_file(path/"receipt.json") == read_json(folder/"receipt.json")["fits"][key]
            read = detail_load if arm == "detail_aligned" else load
            self.models[arm] = read(path,480)
            self.forecast_weights[arm] = sha_file(path/"step480.pt")

    @torch.inference_mode()
    def read(self, x, rate, native, history, center, arms):
        dt = x.new_full((len(x),),rate)
        part, point, first = self.prepare(x,dt,native,history,center)
        initialized = fixed_forecast(point,first).cpu()
        output = {}
        for name in arms:
            if name == "seed_only":
                output[name] = initialized
                continue
            if name == "detail_aligned":
                delta = detail_predict(self.models[name],detail_features(part,x,first,point,dt,74027+self.fold),name)
            else:
                delta,_ = predict(self.models[name],features(part,x,first,point,dt),name)
            new = initialized+delta
            assert torch.equal(new[:,:,0],initialized[:,:,0]) and new.isfinite().all() and new.shape==x.shape
            output[name] = new
        return output


def audit():
    issuer = Issuer(3, ARMS)
    panels, source = observations()
    observed = panels["measured_expanded"]
    records = []
    for rate,group in observed["rows"].groupby("rate"):
        ids = group.index[:1].tolist()
        x = observed["x"][ids].cuda().contiguous()
        supplied = tuple(observed["refs"][key][ids].cuda() for key in ("native",HISTORY,STRONG))
        ref = issuer.read(x,int(rate),*supplied,ARMS)
        torch.cuda.synchronize()
        start = perf_counter()
        same = issuer.forecasts(x,int(rate))
        torch.cuda.synchronize()
        upstream_ms = (perf_counter()-start)*1000
        for arm in ARMS:
            start = perf_counter()
            y = issuer.read(x,int(rate),*same,(arm,))[arm]
            torch.cuda.synchronize()
            runtime = (perf_counter()-start)*1000
            rms = (y-ref[arm]).square().mean().sqrt().item()
            assert rms < 2e-4
            records.append(dict(rate=rate,file=group.iloc[0].file,arm=arm,rms_m_s=rms,
                                upstream_ms=upstream_ms,readout_ms=runtime))
    out = ROOT/"online"
    out.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out/"windows.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),observations=source,weights=issuer.forecast_weights,
                 fold=3,native_steps=TIMES,new_native_denoises=8,future_values_read=0,new_confirmation_opened=0)
    print(pd.DataFrame(records).round(8).to_string(index=False),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=ARMS,default="parallel_seed")
    p.add_argument("--fold",type=int,choices=range(4),default=3)
    p.add_argument("--audit",action="store_true")
    opts = p.parse_args()
    configure()
    torch.set_num_threads(4)
    if opts.audit:
        if opts.input or opts.output or opts.fold!=3:
            p.error("Audit uses the fixed fourth fold and two archival observations")
        audit()
        return
    if opts.input is None or opts.rate is None or opts.output is None or opts.output.exists():
        p.error("Supply observed velocities, the sampling interval and a new output path")
    value = np.load(opts.input,allow_pickle=False)
    if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
        p.error("Observed velocities must be finite and shaped (2,20,32,64)")
    x = torch.as_tensor(value,device="cuda",dtype=torch.float32).unsqueeze(0)
    issuer = Issuer(opts.fold,(opts.arm,))
    output = issuer.read(x,opts.rate,*issuer.forecasts(x,opts.rate),(opts.arm,))[opts.arm]
    with opts.output.open("xb") as stream:
        np.save(stream,output[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
