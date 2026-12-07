"""Issue a measured zero-mean dynamic correction from one observed 20-frame window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from coupled_state import inputs as graph_features
from cross_covariance import ARMS as COVARIANCES,prepare
from fit_coupling import OUT as GRAPH,prediction,restore
from fit_cross_covariance import OUT as COVARIANCE,cues,predict as covariance_predict,restore as covariance_restore
from issue_measured_corrector import MeasuredCorrector
from issue_prospective_band import TIMES
from issue_source_anchors import reference_batch
from local_context_operator import CUTS,SCALE,observed_features,pool,query_features
from measured_replay import STRONG,observations
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
METHODS = ("graph_signed","covariance_oriented","node_motion")


class Forecast:
    def __init__(self,fold):
        self.direct = MeasuredCorrector(fold,42)
        self.models = {}
        self.weights = {"direct":self.direct.weights["expanded_blank"]}
        for arm in METHODS:
            home,load = (COVARIANCE,covariance_restore) if arm in COVARIANCES else (GRAPH,restore)
            branch = home/"42"
            path = branch/f"{fold}/{arm}"
            assert sha_file(path/"receipt.json")==read_json(branch/"receipt.json")["fits"][f"{fold}/{arm}"]
            self.models[arm] = load(path,480)
            self.weights[arm] = sha_file(path/"step480.pt")

    @torch.no_grad()
    def fields(self,x,rate):
        shared,forecasts = self.direct.forecaster(x,rate)
        engine = self.direct.forecaster.spatial.engine
        assert engine.steps==TIMES and engine.reference.denoises==4*len(x)
        h = torch.stack([r["strict_full"] for r in forecasts.values()]).mean(0).to(x)
        b = shared["native"].to(x)
        center = reference_batch(x,rate,b,h,shared["strong_state_history"].to(x),[self.direct.anchor])[0][:,0].to(x)
        return b,h,center

    @torch.no_grad()
    def read(self,x,rate,b,h,center,methods):
        p = self.direct.read(x,rate,b,h,center,"expanded_blank")
        a,e = observed_features(x,self.direct.support)
        q,d = query_features(x,center,h,b,x.new_full((len(x),),rate))
        motion = pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in CUTS],dim=2))/SCALE
        motion = motion*(e.square().mean(dim=2,keepdim=True).sqrt()/
                         motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
        legal = dict(c=center,rows=pd.DataFrame(dict(rate=[rate]*len(x))),motion=motion,features=(a,e,q,d))
        graph = graph_features(legal,p.cuda()) if any(v not in COVARIANCES for v in methods) else None
        outputs = {}
        for arm in methods:
            if arm in COVARIANCES:
                linked = prepare(legal,p.cuda())
                delta = covariance_predict(self.models[arm],cues(linked,arm))
            else:
                delta,_ = prediction(self.models[arm],graph,arm)
            y = p+delta
            assert y.shape==x.shape and torch.isfinite(y).all()
            assert (y.mean(dim=2)-p.mean(dim=2)).abs().amax()<1e-6
            outputs[arm] = y
        return outputs


def audit(engine):
    data,archive = observations()
    panel = data["measured_expanded"]
    rows=[]
    for rate,group in panel["rows"].groupby("rate"):
        select = group.index[:1].tolist()
        d = panel["x"][select].cuda().contiguous()
        known = tuple(panel["refs"][a][select].cuda() for a in ("native",HISTORY,STRONG))
        archived = engine.read(d,int(rate),*known,METHODS)
        torch.cuda.synchronize()
        begin = perf_counter()
        fresh = engine.fields(d,int(rate))
        torch.cuda.synchronize()
        native_ms = (perf_counter()-begin)*1000
        begin = perf_counter()
        outputs = engine.read(d,int(rate),*fresh,METHODS)
        torch.cuda.synchronize()
        readout_ms = (perf_counter()-begin)*1000
        for name,result in outputs.items():
            diff = (result-archived[name]).square().mean().sqrt().item()
            assert diff<2e-4,(rate,name,diff)
            rows.append(dict(rate=int(rate),file=group.iloc[0].file,arm=name,rms_m_s=diff,
                             shared_forecast_ms=native_ms,three_readouts_ms=readout_ms))
    path = ROOT/"online.csv"
    data = pd.DataFrame(rows)
    data.to_csv(path,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),archive=archive,weights=engine.weights,
          fold=3,native_steps=TIMES,native_denoises=8,target_values_read=0,
          new_confirmation_opened=0,products={path.name:sha_file(path)}))
    print(data.round(7).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--fold",type=int,choices=range(4),default=3)
    p.add_argument("--arm",choices=METHODS,default="graph_signed")
    p.add_argument("--audit",action="store_true")
    args = p.parse_args()
    if args.audit:
        if args.fold!=3 or args.input or args.output:
            p.error("Audit uses two archived observations and fixed fold 3")
    elif args.input is None or args.rate is None or args.output is None or args.output.exists():
        p.error("Provide input, cadence and a new output file")
    configure()
    torch.set_num_threads(4)
    model = Forecast(args.fold)
    if args.audit:
        audit(model)
        return
    value = np.load(args.input,allow_pickle=False)
    if value.shape!=(2,20,32,64) or not np.isfinite(value).all():
        p.error("Expected finite (2,20,32,64) physical velocity")
    x = torch.as_tensor(value,device="cuda",dtype=torch.float32).unsqueeze(0)
    result = model.read(x,args.rate,*model.fields(x,args.rate),(args.arm,))[args.arm]
    with args.output.open("xb") as f:
        np.save(f,result[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
