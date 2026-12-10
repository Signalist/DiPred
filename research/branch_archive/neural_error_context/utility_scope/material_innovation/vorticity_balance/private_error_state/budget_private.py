"""Extend matched private and immediate heads while reproducing the first 480 updates."""

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
import fit_direct_control as direct
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt
from fit_measured_scope import with_columns
import fit_private as private
from fit_signed_state import inputs
from initial_inputs import KEYS, fields, fold, sources
from physical_scores import fit_scores
from replicate_middle_direct import draws
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_horizon import reference_table

OUT = private.ROOT/"budget"
STEPS = (480,960)
MODES = ("recurrent_seed","parallel_seed","recurrent_stop","immediate_query")


def run():
    p,groups,middle,provenance=sources()
    bank=fields((*p.values(),middle))
    nested=open_cache()
    prior={arm: (private.OUT/f"credit/42" if arm=="recurrent_stop" else (
        direct.OUT/"42" if arm=="immediate_query" else private.OUT/"main/42")) for arm in MODES}
    definition=OUT/"definition.json"
    stage=dict(code=sha_file(__file__),protocol=sha_file(OUT/"PROTOCOL.md"),arms=list(MODES),checkpoints=list(STEPS),
               archive=provenance,starting_seed=42,continuation_order_seed=143,
               prior={arm:sha_file(path/"receipt.json") for arm,path in prior.items()})
    if not definition.exists():
        write(definition,stage)
    assert read_json(definition)==stage
    private.STEPS=STEPS
    direct.STEPS=STEPS
    rows,fits=[],{}
    for f,held in enumerate(groups):
        a,b,fit,panel,legal,ids,scope=fold(p,held,middle,f)
        artifact=nested["folds"][f]
        assert artifact["train_rows"]==fit["rows"][KEYS].to_dict("records")
        assert artifact["outer_rows"]==legal["rows"][KEYS].to_dict("records") and artifact["scope"]==scope
        d,w,z,u=(artifact[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        source=private.pack(fit,bank,d,z)
        cues=private.pack(legal,bank,w,u)
        centre=fixed_forecast(d,z)
        target=inputs(panel,ids)
        held_base=fixed_forecast(w,u).cpu()
        first_order,extra_order=draws(a,b,f,42),draws(a,b,f,143)
        assert len(first_order)==len(extra_order)==480
        for arm in MODES:
            log=prior[arm]/str(f)
            if arm!="immediate_query":
                log=log/arm
            assert read_json(log/"order.json")==first_order
            tag=f"{f}/{arm}"
            shard=OUT/tag
            shard.mkdir(exist_ok=True,parents=True)
            if arm=="immediate_query":
                direct.optimize(shard,source,centre,fit["y"],first_order+extra_order,42,sha_file(definition))
                pred={t: direct.test(shard,cues,t) for t in STEPS}
            else:
                private.train(shard,source,centre,fit["y"],first_order+extra_order,arm,42,sha_file(definition))
                pred={t: private.predict(private.load(shard,t),cues,arm)[0] for t in STEPS}
            fits[tag]=sha_file(shard/"receipt.json")
            for step,delta in pred.items():
                point=held_base+delta
                assert torch.equal(point[:,:,0],held_base[:,:,0])
                add_rows(rows,target,[(arm,step,point)],scope,42,f)
            print(f,arm,"exact budget extension evaluated",flush=True)
    q=with_columns(pd.DataFrame(rows))
    assert q.groupby(["scope","file","boundary","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    keys=["scope","file","boundary","rate","lead"]
    detail={}
    for arm in MODES:
        historic=checked(prior[arm],"physical_leads.csv.gz").query("arm==@arm and checkpoint==480")
        fresh=q.query("arm==@arm and checkpoint==480")
        merged=historic.merge(fresh,on=keys,validate="one_to_one")
        assert len(merged)==len(historic)==len(fresh)
        detail[arm]=float((merged.mse_x-merged.mse_y).abs().max())
        assert detail[arm]<3e-8
    pairs=[(a,"joint_by_rate_lead") for a in MODES]
    pairs.extend(("recurrent_seed",x) for x in MODES[1:])
    pairs.append(("parallel_seed","immediate_query"))
    raw=pd.concat((q,reference_table()),ignore_index=True)
    change=fit_scores(raw,pairs,STEPS)
    change.to_csv(OUT/"paired.csv",index=False)
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",definition=sha_file(definition),fits=fits,updates=len(fits)*960,
                 new_updates_after_old_budget=len(fits)*480,max_480_risk_parity=detail,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
