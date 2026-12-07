"""Confirm the longer training budget without changing the comparison protocol."""

import argparse

import pandas as pd

from acquire_poitiers import sha_file,write
from budget_private import STEPS
import fit_direct_control as direct
from fit_horizon_state import add_rows,fixed_forecast,open_cache,save_receipt
from fit_measured_scope import with_columns
import fit_private as private
from fit_signed_state import inputs
from initial_inputs import KEYS,fields,fold,sources
from physical_scores import fit_scores
from replicate_middle_direct import draws
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_horizon import reference_table

ROOT=private.ROOT/"long_replication"
MODES=("recurrent_seed","parallel_seed","immediate_query")
PAIRS=(("recurrent_seed","parallel_seed"),("recurrent_seed","immediate_query"),
       ("parallel_seed","immediate_query"),*((a,"joint_by_rate_lead") for a in MODES))


def run(seed):
    p,groups,middle,evidence=sources()
    bank=fields((*p.values(),middle))
    archive=open_cache()
    out=ROOT/str(seed)
    out.mkdir(exist_ok=True)
    path=out/"definition.json"
    evidence=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),arms=list(MODES),steps=list(STEPS),
                  seed=seed,second_order=seed+101,data=evidence,
                  model=sha_file(private.ROOT/"private_state.py"),direct=sha_file(direct.__file__))
    if not path.exists():
        write(path,evidence)
    assert read_json(path)==evidence
    private.STEPS=STEPS
    direct.STEPS=STEPS
    rows,receipts=[],{}
    for f,held in enumerate(groups):
        a,b,source,panel,legal,ids,scope=fold(p,held,middle,f)
        c=archive["folds"][f]
        assert c["train_rows"]==source["rows"][KEYS].to_dict("records")
        assert c["outer_rows"]==legal["rows"][KEYS].to_dict("records") and c["scope"]==scope
        d,w,z,u=(c[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        known,cues=private.pack(source,bank,d,z),private.pack(legal,bank,w,u)
        base,point=fixed_forecast(d,z),fixed_forecast(w,u).cpu()
        actual=inputs(panel,ids)
        a0,a1=draws(a,b,f,seed),draws(a,b,f,seed+101)
        assert len(a0)==len(a1)==480
        for arm in MODES:
            candidate=arm=="immediate_query"
            parent=(direct.OUT/str(seed)/str(f) if candidate else private.OUT/"main"/str(seed)/str(f)/arm)
            assert a0==read_json(parent/"order.json")
            tag=f"{f}/{arm}"
            fit=out/tag
            fit.mkdir(exist_ok=True,parents=True)
            if candidate:
                direct.optimize(fit,known,base,source["y"],a0+a1,seed,sha_file(path))
                delta={step:direct.test(fit,cues,step) for step in STEPS}
            else:
                private.train(fit,known,base,source["y"],a0+a1,arm,seed,sha_file(path))
                delta={step:private.predict(private.load(fit,step),cues,arm)[0] for step in STEPS}
            receipts[tag]=sha_file(fit/"receipt.json")
            for step,val in delta.items():
                final=point+val
                assert (final[:,:,0]==point[:,:,0]).all()
                add_rows(rows,actual,[(arm,step,final)],scope,seed,f)
            print(seed,f,arm,"960 updates evaluated",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    assert raw.groupby(["scope","file","boundary","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    all_sources=pd.concat((raw,reference_table()),ignore_index=True)
    fit_scores(all_sources,PAIRS,STEPS).to_csv(out/"paired.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(path),fits=receipts,updates=len(receipts)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(7,109),required=True)
    run(p.parse_args().seed)
