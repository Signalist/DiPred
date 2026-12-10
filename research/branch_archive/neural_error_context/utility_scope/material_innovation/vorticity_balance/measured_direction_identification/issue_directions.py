"""Run the measured direction experiments from a single observed velocity window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from fit_direction import OUT as ODD, correction, load_head
from fit_measured_activity import OUT as SCALE_FITS, restore as restore_scale
from issue_measured_corrector import MeasuredCorrector
from issue_prospective_band import TIMES
from issue_source_anchors import reference_batch
from local_context_operator import CUTS, SCALE, observed_features, pool, query_features
from measured_activity import adapt, predict
from regime_data import HISTORY
from run_innovations import read_json
from score_components import checked
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
METHODS = ("odd","activity_signed","activity_motion")


class DirectionIssuance:
    def __init__(self, fold):
        self.base = MeasuredCorrector(fold,42)
        path = ODD/"42"/f"{fold}/unique_signed"
        parent = read_json(ODD/"42"/"receipt.json")
        assert sha_file(path/"receipt.json")==parent["fits"][f"{fold}/unique_signed"]
        self.odd = load_head(path,480)
        stamp = read_json(SCALE_FITS/"receipt.json")
        self.activity = {}
        self.pins = dict(odd=sha_file(path/"step480.pt"),direct=self.base.weights["expanded_blank"])
        for arm in ("scale_signed","scale_motion"):
            folder = SCALE_FITS/f"{fold}/{arm}"
            assert sha_file(folder/"receipt.json")==stamp["fits"][f"{fold}/{arm}"]
            self.activity[arm] = restore_scale(folder,480)
            self.pins[arm] = sha_file(folder/"step480.pt")
        value = checked(SCALE_FITS,"fit_activity.csv").set_index("fold").loc[fold,["fast","slow"]].tolist()
        self.units = torch.tensor(value,device="cuda")

    @torch.no_grad()
    def forecast(self,x, rate):
        b, f = self.base.forecaster(x,rate)
        engine = self.base.forecaster.spatial.engine
        assert engine.steps==TIMES and engine.reference.denoises==4*len(x)
        h = torch.stack([v["strict_full"] for v in f.values()]).mean(0).to(x)
        native = b["native"].to(x)
        upstream = b["strong_state_history"].to(x)
        center = reference_batch(x,rate,native,h,upstream,[self.base.anchor])[0][:,0].to(x)
        return native,h,center

    @torch.no_grad()
    def read(self,x, rate, native, h, center, methods):
        support = self.base.support
        a,e = observed_features(x,support)
        keys,query = query_features(x,center,h,native,x.new_full((len(x),),rate))
        motion = pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in CUTS],dim=2))/SCALE
        motion = motion*(e.square().mean(dim=2,keepdim=True).sqrt()/
                         motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
        part = dict(c=center,features=(a,e,keys,query),motion=motion)
        values = {}
        for name in methods:
            if name=="odd":
                from support_direction import prepare

                frozen = self.base.read(x,rate,native,h,center,"expanded_blank")
                prepared = prepare(part,frozen.cuda())
                values[name] = frozen+correction(self.odd,prepared,"unique_signed")
            else:
                bits = x.new_full((len(x),),rate,dtype=torch.long)
                kind = "scale_signed" if name=="activity_signed" else "scale_motion"
                values[name] = predict(self.activity[kind],adapt(part,bits,self.units,kind))
            assert values[name].shape==x.shape and values[name].isfinite().all()
        return values


def audit(method):
    from measured_replay import STRONG, observations

    panels, frozen = observations()
    packet = panels["measured_expanded"]
    rows = []
    for rate, group in packet["rows"].groupby("rate"):
        chosen = int(group.index[0 if rate==1 else -1])
        x = packet["x"][[chosen]].cuda().contiguous()
        baseline = (packet["refs"][k][[chosen]].cuda() for k in ("native",HISTORY,STRONG))
        expected = method.read(x,int(rate),*baseline,METHODS)
        torch.cuda.synchronize()
        start = perf_counter()
        fields = method.forecast(x,int(rate))
        torch.cuda.synchronize()
        forecast_ms = (perf_counter()-start)*1000
        start = perf_counter()
        result = method.read(x,int(rate),*fields,METHODS)
        torch.cuda.synchronize()
        correction_ms = (perf_counter()-start)*1000
        for name,p in result.items():
            rms = (p-expected[name]).square().mean().sqrt().item()
            assert rms<2e-4, (name,rate,rms)
            rows.append(dict(method=name,rate=int(rate),file=packet["rows"].iloc[chosen].file,
                             rms_m_s=rms,shared_forecast_ms=forecast_ms,all_readouts_ms=correction_ms))
    output = ROOT/"online.csv"
    q = pd.DataFrame(rows)
    q.to_csv(output,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),weights=method.pins,archive=frozen,fold=3,
          native_steps=TIMES,native_denoises=8,target_values_read=0,new_confirmation_opened=0,
          products={output.name:sha_file(output)}))
    print(q.round(6).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=METHODS,default="activity_signed")
    p.add_argument("--fold",type=int,choices=range(4),default=3)
    p.add_argument("--audit",action="store_true")
    args = p.parse_args()
    if args.audit:
        if args.fold!=3 or args.input or args.output:
            p.error("Audit uses the fixed fourth fold and archived observations")
    elif None in (args.input,args.output,args.rate) or args.output.exists():
        p.error("Use an existing input, required rate and a new output filename")
    configure()
    torch.set_num_threads(4)
    method = DirectionIssuance(args.fold)
    if args.audit:
        audit(method)
        return
    value = np.load(args.input,allow_pickle=False)
    if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
        p.error("Expected a finite physical velocity array of shape (2,20,32,64)")
    x = torch.as_tensor(value,device="cuda",dtype=torch.float32).unsqueeze(0)
    fields = method.forecast(x,args.rate)
    estimate = method.read(x,args.rate,*fields,(args.arm,))[args.arm]
    with args.output.open("xb") as f:
        np.save(f,estimate[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
