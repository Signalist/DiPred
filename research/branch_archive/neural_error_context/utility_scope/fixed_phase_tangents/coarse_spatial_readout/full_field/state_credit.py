"""Match a spatial state with restart and with blocked cross-step training credit."""

import numpy as np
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
from spatial_model import ARMS, SpatialCorrector, inverse_haar


ROOT=run.OUT
OUT=ROOT/"state_credit"
REF="empty_recurrent"
OTHERS=("empty_nonrecurrent","empty_detached","empty_same_weights_reset")


class StateIntervention(SpatialCorrector):
    policy="detach"

    def forward(self,q,scale,recurrent):
        if not recurrent:
            return super().forward(q,scale,recurrent)
        f=self.spatial(q)
        nt=f.shape[2]
        start=self.initial(f.mean(2)).tanh()
        prefix=torch.cat((start[:,:,None],f),dim=2)[:,:,:nt].cumsum(2)
        prefix=prefix/torch.arange(1,nt+1,device=f.device,dtype=f.dtype)[None,None,:,None,None]
        state=start
        states=[]
        for t in range(nt):
            if self.policy=="reset":
                previous=start
            else:
                previous=state.detach() if t else start
            state=self.cell(f[:,:,t],previous+prefix[:,:,t])
            states.append(state)
        states=torch.stack(states,dim=2)
        return inverse_haar(self.read(torch.cat((states,f),dim=1)))*scale,states


class ResetState(StateIntervention):
    policy="reset"


@torch.no_grad()
def invariant(pack):
    torch.manual_seed(913)
    direct=SpatialCorrector().cuda()
    changed=StateIntervention().cuda()
    with torch.no_grad():
        direct.read.weight.normal_(0,.03)
    changed.load_state_dict(direct.state_dict())
    clone=pack["query"][REF][:1]
    scale=pack["scale"][:1]
    x,z=changed(clone,scale,True)
    y,w=direct(clone,scale,True)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    torch.testing.assert_close(z,w,atol=0,rtol=0)


def metric(p,g):
    q=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),
               late5=p.mse.where(p.lead.ge(16)))
    rows=[]
    for step, d in q.groupby("checkpoint"):
        parts=[("full",d),*((f"rate{k}",v) for k,v in d.groupby("rate")),
               *((f"matched{k}",v) for k,v in shared_clock(d).groupby("rate"))]
        for clock,z in parts:
            active=("mse",) if clock.startswith("matched") else ("mse","first","early5","late5","dynamic","lag1","lag4")
            for seed,s in ((0,z),*z.groupby("seed")):
                p=files(s,["arm"],active)
                for name in active:
                    wide=p[name].unstack("arm")
                    for a,b in ((REF,OTHERS[0]),(REF,OTHERS[1]),(REF,OTHERS[2]),
                                (OTHERS[1],OTHERS[0]),*((k,"frozen_spatial") for k in (REF,*OTHERS))):
                        if g=="numeric_midpoint" and b=="frozen_spatial":
                            continue
                        rows.append(dict(scope=g,checkpoint=step,clock=clock,seed=int(seed),arm=a,
                                         reference=b,metric=name,**boot(wide[[a,b]],gain)))
    return pd.DataFrame(rows)


def score_all():
    paired=[]
    for g in ("source_held","registered_replay","numeric_strong","numeric_midpoint"):
        data=[]
        for seed in run.SEEDS:
            b=ROOT/"scores"/str(seed)/g
            s=OUT/"scores"/str(seed)/g
            trusted(b,"leads.csv.gz")
            trusted(s,"leads.csv.gz")
            p=pd.read_csv(b/"leads.csv.gz")
            q=pd.read_csv(s/"leads.csv.gz")
            data.extend((p[p.arm.isin((REF,"frozen_spatial"))],q[q.arm.isin(OTHERS)]))
        paired.append(metric(pd.concat(data,ignore_index=True),g))
    pairs=pd.concat(paired,ignore_index=True)
    pairs.to_csv(OUT/"paired.csv",index=False)
    save(OUT,code=filestamp(__file__),protocol=filestamp(HERE/"TEMPORAL_PROTOCOL.md"),
         forward_detach_exact=True,original_recipe={str(s):filestamp(ROOT/"fits"/str(s)/REF/"receipt.json") for s in run.SEEDS},
         new_native_denoises=0,new_confirmation_opened=0)
    print(pairs.query('checkpoint==384 and seed==0 and clock=="full" and metric=="mse" and arm==@REF')
          [["scope","reference","effect_pct","reynolds_lo","reynolds_hi"]].round(6).to_string(index=False),flush=True)


def run_test():
    run.OUT=OUT
    setup()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    helper=Support()
    source=numerical_source("fit",helper)
    held=numerical_source("source_held",helper)
    invariant(held)
    for key in OTHERS:
        ARMS[key]=("empty",key!="empty_nonrecurrent",False)
        for p in (source,held):
            p["query"][key]=p["query"][REF]
    old=FORECAST/"smoothing_scope"/"physical_leads.csv.gz"
    for seed in run.SEEDS:
        fit=ROOT/"fits"/str(seed)
        trusted(fit,"draws.csv")
        draw=pd.read_csv(fit/"draws.csv",header=None).to_numpy()
        learned={}
        for arm,kind in zip(OTHERS[:2],(SpatialCorrector,StateIntervention)):
            run.SpatialCorrector=kind
            learned[arm]=run.train(arm,seed,source,held,draw,run.STEPS)
        weights={}
        for s in run.STEPS:
            trusted(fit/REF,f"step{s}.pt")
            weights[s]=torch.load(fit/REF/f"step{s}.pt",map_location="cpu",weights_only=True)
        panels=[("source_held",held),("registered_replay",numerical_source("registered_replay",helper)),
                *((f"numeric_{name}",q) for name,q in development(helper))]
        for scope,p in panels:
            for key in OTHERS:
                p["query"][key]=p["query"][REF]
            done={}
            for s in run.STEPS:
                run.SpatialCorrector=SpatialCorrector
                forecasts=run.issued(p,learned,s)
                run.SpatialCorrector=ResetState
                diagnostic=run.issued(p,{OTHERS[2]:weights},s)
                done[s]={**forecasts,OTHERS[2]:diagnostic[OTHERS[2]]}
            run.output(scope,p,done,seed,run.STEPS,old)
    score_all()


if __name__=="__main__":
    run_test()
