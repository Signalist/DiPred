"""Consolidate the two newest residual readouts at matched parameter count."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from build_issue import load
from fit_cylinder_state import schedule
from hindcast_model import query, support
from issue_target_support import restore as restore_stacked
from kinematics_data import digest
from motion_controls import SEEDS
from prefix_model import context
import run_hindcast as runner
from run_innovations import KEYS, read_json, write
from sequence_model import UNIT, low
from target_support_model import SupportHead, support_states
from train_prefix import COMPRESS, Panel, anchor_fields, configure
from train_target_support import HERE, OUT as STACK, FrozenForecast, TargetPanel

OUT=HERE/"capacity_runs"
ARMS=("wide_native","wide_proxy","wide_history")
STEPS=(300,600,900,1200)


class WideHead(SupportHead):
    def __init__(self):
        super().__init__(width=18)


def wide_features(frozen,x,a,h,b,aux,rates,past,arm):
    """Return matched tensors. arm=wide_history is called with a=b=None."""
    if arm=="wide_history":
        assert a is None and b is None
        key_a,key_b=aux[:,0],aux[:,1]
        q=query(x,key_a,h,key_b,rates)
        tokens=support(x,past,rates)[0]["observed"]
        base=h
        direction=h-key_a
    else:
        q,tokens,direction,_,base=anchor_fields(x,a,h,b,rates,past,frozen.blends,frozen.span)
        key_a,key_b=a,b
        if arm=="wide_proxy":
            key_b=aux[:,1]
            q=query(x,key_a,h,key_b,rates)
    inactive,_=context(frozen.prefix,x,base,rates,("no_step",))
    extra=support_states(frozen.prefix,x,rates,("raw",))["raw"]
    fields=[(low(base-v)/UNIT).asinh() for v in (key_a,key_b)]
    current=torch.cat((q,inactive["no_step"][:,:4],*fields),dim=1)
    return current,torch.cat((tokens,extra),dim=2),base,direction


class WidePanel(Panel):
    def __init__(self,name,seed):
        obs,self.idx=load(name,past_only=True)
        self.x=obs["x"].cuda()
        self.rates=self.x.new_tensor(self.idx.rate.to_numpy())
        self.a,self.h=(obs["anchors"][seed][k].cuda() for k in ("A","H"))
        self.b=obs["references"]["native"].cuda()
        self.past=obs["past_issues"].cuda()
        self.aux=obs["auxiliary"].cuda()
        self.meta=self.idx[list(KEYS)].to_dict("records")
        self.name=name

    @torch.no_grad()
    def prepare(self,frozen):
        self.inputs={}
        for arm in ARMS:
            blocks=[]
            for start in range(0,len(self.x),8):
                i=slice(start,start+8)
                a,b=(None,None) if arm=="wide_history" else (self.a[i],self.b[i])
                blocks.append(wide_features(frozen,self.x[i],a,self.h[i],b,self.aux[i],
                                             self.rates[i],self.past[i],arm))
            self.inputs[arm]=tuple(map(torch.cat,zip(*blocks)))
        self.base=self.inputs["wide_native"][2]
        self.history=self.inputs["wide_native"][3]

    def activate(self,arm):
        self.base=self.inputs[arm][2]
        self.history=self.inputs[arm][3]

    def predict(self,model,arm,i):
        return model(*(v[i] for v in self.inputs[arm]))


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    frozen=FrozenForecast(seed)
    panels=[WidePanel(k,seed) for k in ("fit","source_held")]
    for p in panels:
        p.prepare(frozen)
        p.target()
    fit,held=panels
    batches=schedule(fit.idx,seed,STEPS[-1])
    draws=root/"draws.csv"
    order=pd.DataFrame([dict(step=k,position=int(i),file=fit.idx.file.iloc[i],rate=fit.idx.rate.iloc[i])
                        for k,d in enumerate(batches,1) for i in d])
    order.to_csv(draws,index=False)
    old=pd.read_csv(STACK/str(seed)/"draws.csv")
    assert order.iloc[:len(old)].equals(old)
    scale=fit.idx.assign(var=(fit.base-fit.truth).square().mean((1,2,3,4)).cpu().numpy())
    scale=scale.groupby(["file","rate"])["var"].mean().groupby("rate").mean()
    denom=fit.x.new_tensor(fit.idx.rate.map(scale).to_numpy())
    proof=dict(code=digest(Path(__file__)),protocol=digest(HERE/"REPLICATION.md"),
               feature_model=digest(HERE/"target_support_model.py"),draws=digest(draws),
               stack=digest(STACK/str(seed)/"freeze.json"),steps=list(STEPS),
               scales={str(k):v for k,v in scale.items()},new_native_denoises=0,independent_confirmation_opened=0)
    receipt=root/"lock.json"
    if receipt.exists():
        assert read_json(receipt)==proof
    else:
        write(receipt,proof)
    old_model,old_steps=runner.ResidualHead,runner.STEPS
    results={}
    try:
        runner.ResidualHead,runner.STEPS=WideHead,STEPS
        for arm in ARMS:
            for p in panels:
                p.activate(arm)
            results[arm]=runner.train(arm,seed,panels,batches,denom,root)
    finally:
        runner.ResidualHead,runner.STEPS=old_model,old_steps
    assert len({v["parameters"] for v in results.values()})==1
    narrow=read_json(STACK/str(seed)/"raw/receipt.json")["parameters"]+11330
    assert abs(results["wide_native"]["parameters"]/narrow-1)<0.005
    write(root/"freeze.json",dict(seed=seed,lock=digest(receipt),stage_parameters=narrow,
          params=results["wide_native"]["parameters"],arms={a:digest(root/a/"receipt.json") for a in ARMS},
          checkpoint=1200,independent_confirmation_opened=0,new_native_denoises=0))


def restore_wide(seed,arm,step):
    root=OUT/str(seed)
    f=read_json(root/"freeze.json")
    assert digest(root/"lock.json")==f["lock"]
    loc=root/arm
    assert digest(loc/"receipt.json")==f["arms"][arm]
    p=loc/f"step{step}.pt"
    assert digest(p)==read_json(loc/"receipt.json")["products"][p.name]
    m=WideHead().cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return m


@torch.no_grad()
def evaluate(seeds):
    from score_prefix import tensor_hash
    configure()
    out=HERE/"capacity_results"
    out.mkdir(exist_ok=True)
    lead=[]
    pins={}
    for seed in seeds:
        for panel in ("source_held","registered_replay"):
            anchors=FrozenForecast(seed)
            wide=WidePanel(panel,seed)
            wide.prepare(anchors)
            stacked=TargetPanel(panel,seed)
            stacked.prepare(anchors,("raw",))
            forecasts={("wide_native",0):wide.base,("incumbent",0):stacked.base,
                       ("strict_history",0):wide.h}
            for arm in ARMS:
                for step in (600,1200):
                    forecasts[arm,step]=wide.issue(restore_wide(seed,arm,step),arm)
            forecasts["stacked",1200]=stacked.issue(restore_stacked(seed,("raw",))["raw"],"raw")
            pins[f"{seed}/{panel}"]={f"{k}/{s}":tensor_hash(k,v) for (k,s),v in forecasts.items()}
            wide.target()
            wide.activate("wide_native")
            wide.reference=wide.base
            for (arm,step),forecast in forecasts.items():
                lead.extend(dict(row,seed=seed) for row in wide.score(arm,forecast,step))
    raw=out/"leads.csv.gz"
    full=pd.DataFrame(lead)
    full.to_csv(raw,index=False,compression=COMPRESS)
    keys=["panel","seed","arm","checkpoint"]
    scores=full.groupby([*keys,"rate","file"]).mse.mean().groupby(level=[*keys,"rate"]).mean().reset_index()
    summary=out/"mse.csv"
    scores.to_csv(summary,index=False)
    write(out/"receipt.json",dict(code=digest(Path(__file__)),raw=digest(raw),summary=digest(summary),
          freeze={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},observed_only_issues=pins,
          native_denoises_added=0,independent_confirmation_opened=0,physical_leads=len(full)))
    print(scores.round(8).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=[42])
    p.add_argument("--score",action="store_true")
    args=p.parse_args()
    if args.score:
        evaluate(args.seeds)
    else:
        for seed in args.seeds:
            train(seed)
