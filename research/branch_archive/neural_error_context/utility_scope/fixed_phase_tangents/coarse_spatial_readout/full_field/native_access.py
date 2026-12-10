"""Isolate whether the neural increment requires explicit Native feature alignment."""

import pandas as pd
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import save, trusted
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

import train_full_field as run
from field_data import FORECAST, HERE, development, numerical_source
from spatial_model import ARMS


ROOT=run.OUT
OUT=ROOT/"native_access"
CONTROL=("without_explicit_native","displaced_explicit_native")
REFERENCE="empty_recurrent"


def intervention(q):
    f=q["query"][REFERENCE]
    indices=[band*12+i for band in range(4) for i in (4,5,10,11)]
    off=f.clone()
    off[:,indices]=0.
    displaced=f.clone()
    a=f[:,indices]
    b=a.roll((a.shape[-2]//4,a.shape[-1]//2),dims=(-2,-1))
    displaced[:,indices]=b
    torch.testing.assert_close(a.square().sum((1,3,4)),b.square().sum((1,3,4)),rtol=2e-6,atol=2e-6)
    q["query"].update(without_explicit_native=off,displaced_explicit_native=displaced)
    return q


def compare():
    results=[]
    for scope in ("source_held","registered_replay","numeric_strong","numeric_midpoint"):
        parts=[]
        for seed in run.SEEDS:
            a=OUT/"scores"/str(seed)/scope
            b=ROOT/"scores"/str(seed)/scope
            trusted(a,"leads.csv.gz")
            trusted(b,"leads.csv.gz")
            v=pd.read_csv(a/"leads.csv.gz")
            w=pd.read_csv(b/"leads.csv.gz")
            common=["file","group","origin","rate","boundary","seed","checkpoint","lead"]
            x=v[v.arm.eq("frozen_spatial")].merge(w[w.arm.eq("frozen_spatial")],on=common,validate="one_to_one")
            assert len(x)==len(v[v.arm.eq("frozen_spatial")])
            assert x.mse_x.equals(x.mse_y)
            parts.extend([v[v.arm.isin(CONTROL)],w[w.arm.eq(REFERENCE)]])
        d=pd.concat(parts,ignore_index=True)
        d=d.assign(first=d.mse.where(d.lead.eq(1)),early5=d.mse.where(d.lead.le(5)),late5=d.mse.where(d.lead.ge(16)))
        metrics=("mse","first","early5","late5","dynamic","mean_field","lag1","lag4","coarse","detail")
        for step,q in d.groupby("checkpoint"):
            same=[("full",q),*((f"rate{k}",v) for k,v in q.groupby("rate")),
                    *((f"matched{k}",v) for k,v in shared_clock(q).groupby("rate"))]
            for clock,s in same:
                for seed,p in ((0,s),*s.groupby("seed")):
                    active=("mse",) if clock.startswith("matched") else metrics
                    f=files(p,["arm"],active)
                    for metric in active:
                        wide=f[metric].unstack("arm")
                        for control in CONTROL:
                            results.append(dict(scope=scope,step=step,clock=clock,seed=int(seed),metric=metric,
                                                arm=REFERENCE,reference=control,**boot(wide[[REFERENCE,control]],gain)))
    paired=pd.DataFrame(results)
    paired.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"NATIVE_ACCESS_PROTOCOL.md"),
         original_fit={str(s):filestamp(ROOT/"fits"/str(s)/"receipt.json") for s in run.SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)
    print(paired.query('step==384 and seed==0 and metric=="mse" and clock=="full"')
          [["scope","reference","effect_pct","reynolds_lo","reynolds_hi","candidate_mse","reference_mse"]]
          .round(7).to_string(index=False),flush=True)


def main():
    run.OUT=OUT
    setup()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    helper=Support()
    source=intervention(numerical_source("fit",helper))
    held=intervention(numerical_source("source_held",helper))
    old=FORECAST/"smoothing_scope"/"physical_leads.csv.gz"
    for key in CONTROL:
        ARMS[key]=ARMS[REFERENCE]
    for seed in run.SEEDS:
        x=ROOT/"fits"/str(seed)
        trusted(x,"draws.csv")
        draw=pd.read_csv(x/"draws.csv",header=None).to_numpy()
        model={key:run.train(key,seed,source,held,draw,run.STEPS) for key in CONTROL}
        run.output("source_held",held,{s:run.issued(held,model,s) for s in run.STEPS},seed,run.STEPS,old)
        replay=intervention(numerical_source("registered_replay",helper))
        run.output("registered_replay",replay,{s:run.issued(replay,model,s) for s in run.STEPS},seed,run.STEPS,old)
        for tag,pack in development(helper):
            pack=intervention(pack)
            run.output("numeric_"+tag,pack,{s:run.issued(pack,model,s) for s in run.STEPS},seed,run.STEPS,old)
    compare()


if __name__=="__main__":
    main()
