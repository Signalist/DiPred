"""Cross the history query with free fields and the origin boundary term."""

import argparse
from pathlib import Path

import pandas as pd
import torch

from fit_cylinder_state import schedule
from kinematics_data import digest
from lead_transition_model import LeadHead
from motion_controls import SEEDS
from physical_metrics import rows
import run_hindcast as runner
from run_innovations import KEYS, read_json, write
from score_prefix import tensor_hash
from train_lead_transition import HERE, OUT as INITIAL, Issued, LeadPanel, PREVIOUS_STACK
from train_prefix import COMPRESS, configure

OUT=HERE/"boundary_runs"
ARMS=("direct_proxy","edge_open")


class BoundaryHead(LeadHead):
    def __init__(self):
        super().__init__()
        d=torch.eye(20)
        d[1:,:-1]-=torch.eye(19)
        normal=torch.eye(20)+d.T@d
        normal[0,0]-=1
        opened=torch.linalg.inv(normal)
        self.register_buffer("open_inverse",opened)
        self.register_buffer("open_edges",opened@d.T)

    def decode(self,value,edge,arm):
        if arm=="direct_proxy":
            return super().decode(value,edge,"direct")
        loc=torch.einsum("st,bcthw->bcshw",self.open_inverse,value)
        move=torch.einsum("st,bcthw->bcshw",self.open_edges,edge)
        return loc+move


class ProxyPanel(LeadPanel):
    def predict(self,model,arm,i):
        return model(self.proxy[i],self.tokens[i],self.base[i],self.history[i],arm)


def train(seed):
    configure()
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    source=INITIAL/str(seed)
    freeze=read_json(source/"freeze.json")
    prior=read_json(source/"lock.json")
    assert digest(source/"lock.json")==freeze["lock"]
    fit,held=[ProxyPanel(name,seed) for name in ("fit","source_held")]
    f=Issued(seed)
    for p in (fit,held):
        p.prepare(f)
        p.target()
    order=schedule(fit.idx,seed,600)
    old=PREVIOUS_STACK/str(seed)/"draws.csv"
    assert [j for d in order for j in d.tolist()]==pd.read_csv(old).position.tolist()
    denom=fit.x.new_tensor(fit.idx.rate.map({int(k):v for k,v in prior["scales"].items()}).to_numpy())
    proof=dict(code=digest(Path(__file__)),protocol=digest(HERE/"BOUNDARY_CONTROL.md"),
               matched_prior=digest(source/"freeze.json"),draws=digest(old),new_native_denoises=0,
               independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        assert read_json(lock)==proof
    else:
        write(lock,proof)
    old_model=runner.ResidualHead
    try:
        runner.ResidualHead=BoundaryHead
        trained={a:runner.train(a,seed,[fit,held],order,denom,root) for a in ARMS}
    finally:
        runner.ResidualHead=old_model
    assert len({v["parameters"] for v in trained.values()}|{read_json(source/"edge_proxy/receipt.json")["parameters"]})==1
    write(root/"freeze.json",dict(lock=digest(lock),arms={k:digest(root/k/"receipt.json") for k in ARMS},
          seed=seed,checkpoint=600,independent_confirmation_opened=0))


def model(seed,arm):
    base=OUT/str(seed)
    freeze=read_json(base/"freeze.json")
    assert freeze["lock"]==digest(base/"lock.json")
    arm_path=base/arm
    record=arm_path/"receipt.json"
    assert freeze["arms"][arm]==digest(record)
    weights=arm_path/"step600.pt"
    assert digest(weights)==read_json(record)["products"][weights.name]
    m=BoundaryHead().cuda().eval()
    m.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return m


@torch.no_grad()
def compare(seeds):
    from sampling_context.score_context import METRICS, boot, gain
    from score_innovations import shared_clock
    configure()
    dest=HERE/"boundary_results"
    dest.mkdir(exist_ok=True)
    raw=HERE/"results/physical_leads.csv.gz"
    assert digest(raw)==read_json(HERE/"results/receipt.json")["products"][raw.name]
    previous=pd.read_csv(raw)
    shoots={}
    evidence=[]
    for seed in seeds:
        f=Issued(seed)
        models={a:model(seed,a) for a in ARMS}
        for panel in ("source_held","registered_replay"):
            z=ProxyPanel(panel,seed)
            z.prepare(f)
            predictions={a:z.issue(m,a) for a,m in models.items()}
            shoots[f"{seed}/{panel}"]={a:tensor_hash(a,v) for a,v in predictions.items()}
            z.target()
            for a,v in predictions.items():
                evidence.extend(dict(q,seed=seed) for q in rows(z.meta,a,v,z.truth,z.base))
    old=previous[previous.seed.isin(seeds)&previous.arm.isin(("edge_proxy","wide","direct","edge","smoothed","fit_clock"))]
    t=pd.concat([pd.DataFrame(evidence),old],ignore_index=True)
    keys=t.groupby([*KEYS,"seed","arm"]).lead
    assert keys.size().eq(20).all() and keys.nunique().eq(20).all()
    trace=dest/"physical_leads.csv.gz"
    t.to_csv(trace,index=False,compression=COMPRESS)
    t=t.assign(first=t.mse.where(t.lead.eq(1)),early5=t.mse.where(t.lead.le(5)),
               late5=t.mse.where(t.lead.ge(16)))
    records=[]
    for panel,f in t.groupby("panel"):
        for scope,v in (("whole",f),("common_clock",shared_clock(f))):
            for rate,g in [("all",v),*((str(k),d) for k,d in v.groupby("rate"))]:
                for seed,h in [(0,g),*g.groupby("seed")]:
                    metrics=METRICS if scope=="whole" else ("mse",)
                    groups=h.groupby(["group","file","arm"])[list(metrics)].mean()
                    for metric in metrics:
                        w=groups[metric].unstack("arm")
                        for a in ("edge_proxy","edge_open"):
                            for b in ("direct_proxy","edge_open","edge_proxy","wide"):
                                if a!=b:
                                    val=boot(w[[a,b]].dropna(),gain)
                                    if val:
                                        records.append(dict(panel=panel,scope=scope,rate=rate,seed=seed,metric=metric,
                                                            arm=a,reference=b,**val))
    summary=dest/"paired.csv"
    q=pd.DataFrame(records)
    q.to_csv(summary,index=False)
    write(dest/"receipt.json",dict(code=digest(Path(__file__)),base=digest(HERE/"results/receipt.json"),
          inputs={str(s):digest(OUT/str(s)/"freeze.json") for s in seeds},observed_only_sha256=shoots,
          raw=digest(trace),paired=digest(summary),new_native_denoises=0,independent_confirmation_opened=0,
          physical_leads=len(t)))
    t=q[q.seed.eq(0)&q.rate.eq("all")&q.scope.eq("whole")&q.metric.isin(("mse","first","lag1"))]
    print(t[["panel","arm","reference","metric","effect_pct","file_lo","file_hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    p.add_argument("--score",action="store_true")
    args=p.parse_args()
    if args.score:
        compare(args.seeds)
    else:
        for s in args.seeds:
            train(s)
