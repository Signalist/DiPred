"""Issue the measured initializer or transport from one honest observed window."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from episode_data import Support
from fit_initial_seed import OUT as INIT,prediction,restore
from fit_learned_transport import OUT as TRANSPORT,predict as advance,restore as load_transport
from fit_middle_coverage import OUT as MOTION
from fit_measured_scope import SEEDS,format_inputs
import fit_operator
from initial_inputs import ROOT
from initial_seed import features
from issue_history_response import PureHistory
from issue_prospective_band import Forecaster,TIMES
from issue_source_anchors import reference_batch
from learned_transport import make_features
from local_context_operator import CUTS,SCALE,observed_features,pool,query_features
from measured_replay import STRONG,observations
from regime_data import HISTORY
from run_innovations import read_json
from train_prefix import configure

ARMS=("seed_signed","seed_motion","transport_seed")
SEED=42


class Issuer:
    def __init__(self,fold):
        self.fold=fold
        self.engine=Forecaster()
        self.pure=PureHistory(fold if fold<3 else 0)
        self.helper=Support()
        name=f"{fold}/mixed_direct_motion"
        p=MOTION/name
        assert sha_file(p/"receipt.json")==read_json(MOTION/"receipt.json")["fits"][name]
        self.direct=fit_operator.restore(p,480)
        self.weights={"motion":sha_file(p/"step480.pt")}
        self.heads={}
        for mode in ARMS[:2]:
            model=INIT/str(SEED)
            name=f"{fold}/{mode}"
            f=model/name
            assert sha_file(f/"receipt.json")==read_json(model/"receipt.json")["fits"][name]
            self.heads[mode]=restore(f,480)
            self.weights[mode]=sha_file(f/"step480.pt")
        name=f"{fold}/transport_seed"
        q=TRANSPORT/name
        assert sha_file(q/"receipt.json")==read_json(TRANSPORT/"receipt.json")["fits"][name]
        self.transition=load_transport(q,480)
        self.weights["transport_seed"]=sha_file(q/"step480.pt")

    @torch.no_grad()
    def forecasts(self,x,rate):
        shared,side=self.engine(x,rate)
        live=self.engine.spatial.engine
        assert live.steps==TIMES and live.reference.denoises==4*len(x)
        b=shared["native"].to(x)
        h=torch.stack([side[str(seed)]["strict_full"] for seed in SEEDS]).mean(0).to(x)
        c=reference_batch(x,rate,b,h,shared["strong_state_history"].to(x),[self.pure])[0][:,0].to(x)
        return b,h,c

    @torch.no_grad()
    def read(self,x,rate,b,h,c,arms):
        a,e=observed_features(x,self.helper)
        q,d=query_features(x,c,h,b,x.new_full((len(x),),rate))
        obs=pool(torch.cat([x[:,:,t:t+4]-x[:,:,t-1:t+3] for t in CUTS],dim=2))/SCALE
        motion=obs*(e.square().mean(dim=2,keepdim=True).sqrt()/
                     obs.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
        info=dict(c=c,refs={"native":b,HISTORY:h},features=(a,e,q,d),motion=motion)
        reference=fit_operator.predict(self.direct,format_inputs(info,"motion"),list(range(len(x))),"solve_aligned")
        f=features(info,x,reference.cuda(),27890+self.fold)
        first={}
        for s in set("seed_signed" if mode=="transport_seed" else mode for mode in arms):
            first[s]=prediction(self.heads[s],f,s)
        result={}
        for mode in arms:
            point=reference.clone()
            source="seed_signed" if mode=="transport_seed" else mode
            point[:,:,0]+=first[source]
            if mode=="transport_seed":
                delta,_=advance(self.transition,make_features(info,x,first[source].cuda(),reference.cuda()),mode)
                point+=delta
            assert point.shape==x.shape and point.isfinite().all()
            result[mode]=point
        return result


def audit(issuer):
    cohorts,source=observations()
    panel=cohorts["measured_expanded"]
    rows=[]
    for rate,group in panel["rows"].groupby("rate"):
        rows_idx=group.index[:1].tolist()
        x=panel["x"][rows_idx].cuda().contiguous()
        matches=(panel["refs"][k][rows_idx].cuda() for k in ("native",HISTORY,STRONG))
        expected=issuer.read(x,int(rate),*matches,ARMS)
        torch.cuda.synchronize()
        begin=perf_counter()
        shared=issuer.forecasts(x,int(rate))
        torch.cuda.synchronize()
        before=(perf_counter()-begin)*1000
        begin=perf_counter()
        actual=issuer.read(x,int(rate),*shared,ARMS)
        torch.cuda.synchronize()
        after=(perf_counter()-begin)*1000
        for arm,value in actual.items():
            rms=(expected[arm]-value).square().mean().sqrt().item()
            assert rms<2e-4,(arm,rate,rms)
            rows.append(dict(file=group.iloc[0].file,rate=int(rate),arm=arm,rms_m_s=rms,
                             shared_forecast_ms=before,all_readouts_ms=after))
    f=ROOT/"online.csv"
    q=pd.DataFrame(rows)
    q.to_csv(f,index=False)
    write(ROOT/"online.json",dict(code=sha_file(__file__),observation=source,weights=issuer.weights,
          fold=3,seed=SEED,native_steps=TIMES,native_denoises=8,target_values_read=0,
          new_confirmation_opened=0,products={f.name:sha_file(f)}))
    print(q.round(7).to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--fold",type=int,choices=range(4),default=3)
    p.add_argument("--rate",type=int,choices=(1,2))
    p.add_argument("--arm",choices=ARMS,default="seed_signed")
    p.add_argument("--audit",action="store_true")
    args=p.parse_args()
    if args.audit:
        if args.fold!=3 or args.input or args.output:
            p.error("Audit uses the fixed fourth fold and two archived observations")
    elif args.input is None or args.output is None or args.rate is None or args.output.exists():
        p.error("Provide an existing observation, cadence, and a new .npy output path")
    configure()
    torch.set_num_threads(4)
    issuer=Issuer(args.fold)
    if args.audit:
        audit(issuer)
        return
    u=np.load(args.input,allow_pickle=False)
    if u.shape!=(2,20,32,64) or not np.isfinite(u).all():
        p.error("Expected finite physical velocities of shape (2,20,32,64)")
    x=torch.as_tensor(u,device="cuda",dtype=torch.float32).unsqueeze(0)
    fore=issuer.read(x,args.rate,*issuer.forecasts(x,args.rate),(args.arm,))[args.arm]
    with args.output.open("xb") as f:
        np.save(f,fore[0].numpy(),allow_pickle=False)


if __name__=="__main__":
    main()
