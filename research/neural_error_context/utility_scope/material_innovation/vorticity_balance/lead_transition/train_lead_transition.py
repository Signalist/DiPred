"""Fit matched time decoders above a fixed wide corrector."""

import argparse
from pathlib import Path

import pandas as pd
import torch

import run_hindcast as runner
from capacity_target_support import OUT as PREVIOUS_WIDE, WidePanel, restore_wide, wide_features
from fit_cylinder_state import schedule
from issue_target_support import restore as restore_stacked
from kinematics_data import digest
from lead_transition_model import ARMS, LeadHead, lead_query
from motion_controls import SEEDS
from run_innovations import read_json, write
from train_prefix import configure
from train_target_support import OUT as PREVIOUS_STACK, FrozenForecast

HERE=Path(__file__).resolve().parent
OUT=HERE/"runs"


class Issued:
    def __init__(self,seed,stack=False):
        self.frozen=FrozenForecast(seed)
        self.wide=restore_wide(seed,"wide_native",1200)
        self.stack=restore_stacked(seed,("raw",))["raw"] if stack else None

    def readout(self,x,a,h,b,aux,rates,past,proxy=True):
        native,raw,reference,direction=wide_features(self.frozen,x,a,h,b,aux,rates,past,"wide_native")
        wide=self.wide(native,raw,reference,direction)[0]
        if proxy:
            alternative=wide_features(self.frozen,x,a,h,b,aux,rates,past,"wide_proxy")[0]
            alternative=lead_query(x,wide,aux[:,1],alternative)
        else:
            alternative=None
        stack=None
        if self.stack is not None:
            q,r,p,d,state=self.frozen.from_issued(x,a,h,b,rates,past,("raw",))
            stack=self.stack(q,torch.cat((r,state["raw"]),2),p,d)[0]
        return dict(current=lead_query(x,wide,b,native),proxy=alternative,tokens=raw,
                    base=wide,history=direction,reference=reference,stack=stack)


class LeadPanel(WidePanel):
    @torch.no_grad()
    def prepare(self,bundle,proxy=True):
        fields=[]
        for i in range(0,len(self.x),8):
            s=slice(i,i+8)
            fields.append(bundle.readout(self.x[s],self.a[s],self.h[s],self.b[s],
                                         self.aux[s],self.rates[s],self.past[s],proxy))
        for k in fields[0]:
            if fields[0][k] is not None:
                setattr(self,k,torch.cat([v[k] for v in fields]))

    def predict(self,model,arm,i):
        features=self.proxy if arm=="edge_proxy" else self.current
        return model(features[i],self.tokens[i],self.base[i],self.history[i],arm)


def main(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    p=[LeadPanel(k,seed) for k in ("fit","source_held")]
    f=Issued(seed)
    for panel in p:
        panel.prepare(f)
        panel.target()
    fit=p[0]
    draws=schedule(fit.idx,seed,runner.STEPS[-1])
    old=pd.read_csv(PREVIOUS_STACK/str(seed)/"draws.csv")
    assert [i for b in draws for i in b.tolist()]==old.position.tolist()
    variance=fit.idx.assign(var=(fit.base-fit.truth).square().mean((1,2,3,4)).cpu().numpy())
    variance=variance.groupby(["file","rate"])["var"].mean().groupby("rate").mean()
    scale=fit.x.new_tensor(fit.idx.rate.map(variance).to_numpy())
    lock=root/"lock.json"
    proof=dict(code=digest(Path(__file__)),model=digest(HERE/"lead_transition_model.py"),protocol=digest(HERE/"PROTOCOL.md"),
               previous_wide=digest(PREVIOUS_WIDE/str(seed)/"freeze.json"),
               draws=digest(PREVIOUS_STACK/str(seed)/"draws.csv"),
               scales={str(k):v for k,v in variance.items()},samples_per_update=len(draws[0]),
               independent_confirmation_opened=0,new_native_denoises=0)
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    old_head=runner.ResidualHead
    try:
        runner.ResidualHead=LeadHead
        models={arm:runner.train(arm,seed,p,draws,scale,root) for arm in ARMS}
    finally:
        runner.ResidualHead=old_head
    assert len({v["parameters"] for v in models.values()})==1
    write(root/"freeze.json",dict(seed=seed,checkpoint=600,lock=digest(lock),
          arms={k:digest(root/k/"receipt.json") for k in ARMS},independent_confirmation_opened=0,new_native_denoises=0))


def restore(seed,arms=ARMS):
    root=OUT/str(seed)
    proof=read_json(root/"freeze.json")
    assert proof["lock"]==digest(root/"lock.json")
    out={}
    for arm in arms:
        location=root/arm
        record=location/"receipt.json"
        assert proof["arms"][arm]==digest(record)
        path=location/"step600.pt"
        assert digest(path)==read_json(record)["products"][path.name]
        model=LeadHead().cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
        out[arm]=model
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(p.parse_args().seed)
