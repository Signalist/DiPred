"""Report complete physical coverage for fixed source-trained directional references."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from fit_middle_coverage import OUT as OLD
from fit_measured_scope import with_columns
from fit_signed_state import inputs,readouts
import frame_reference
from initial_inputs import KEYS,ROOT,SEED,fields,fold,observed,sources
from issue_nested_motion import OUT as NESTED
from physical_scores import fit_scores
from probe_first_frame import OUT as PROBE
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

OUT=ROOT/"frame_reference"
NAMES=("frame_coefficients","frame_coefficients_zero_mean","frame_coefficients_no_explicit_native")


def run():
    p,groups,middle,data=sources()
    bank=fields((*p.values(),middle))
    proof=read_json(NESTED/"receipt.json")
    path=CACHE/proof["cache"]
    assert sha_file(path)==proof["cache_sha256"] and not proof["future_targets_in_cache"]
    nested=torch.load(path,map_location="cpu",weights_only=True)
    OUT.mkdir(exist_ok=True)
    definition=OUT/"definition.json"
    lock=dict(code=sha_file(__file__),axes=sha_file(frame_reference.__file__),data=data,
              nested=sha_file(NESTED/"receipt.json"),protocol=sha_file(ROOT/"BRIDGE_PROTOCOL.md"),
              arms=list(NAMES))
    if not definition.exists():
        write(definition,lock)
    assert read_json(definition)==lock
    rows,coefs=[],[]
    for f,h in enumerate(groups):
        _,_,fit,test,held,ids,scope=fold(p,h,middle,f)
        release=nested["folds"][f]
        assert release["train_rows"]==fit["rows"][KEYS].to_dict("records")
        assert release["outer_rows"]==held["rows"][KEYS].to_dict("records")
        d,e=(release[k].cuda() for k in ("train","outer"))
        a=frame_reference.fields(fit,observed(fit,bank),d)
        v=frame_reference.fields(held,observed(held,bank),e)
        r,s=(frame_reference.rate_id(x,d) for x in (fit,held))
        labels=inputs(test,ids)
        baseline=readouts(labels,e,"fixed_motion",0,SEED,"measured",f)
        rows.extend(dict(d,scope=scope) for d in baseline)
        for name in NAMES:
            which=[0,2,3] if name.endswith("_no_explicit_native") else [0,1,2,3]
            zero=name.endswith("_zero_mean")
            coeff=frame_reference.fit(a[:,which],fit["y"]-d,r,zero)
            delta=frame_reference.predict(v[:,which],coeff,s,zero)
            if zero:
                assert delta.mean(dim=2).abs().amax()<1e-7
            rows.extend(dict(t,scope=scope) for t in readouts(labels,e+delta,name,480,SEED,"measured",f))
            coefs.extend(dict(scope=scope,fold=f,arm=name,rate=rate,lead=lead,weights=vals)
                         for rate,slab in enumerate(coeff.tolist(),1) for lead,vals in enumerate(slab,1))
        print(f,scope,"complete source coefficient profile evaluated",flush=True)
    q=with_columns(pd.DataFrame(rows))
    keys=("scope","file","boundary","rate","arm","checkpoint")
    assert q.groupby(list(keys)).lead.nunique().eq(20).all()
    first=checked(PROBE,"physical_leads.csv.gz")
    first=first[first.arm.isin(("source_axes","source_axes_no_explicit_native"))&first.lead.eq(1)]
    exact=q[q.arm.isin((NAMES[0],NAMES[-1]))&q.lead.eq(1)].assign(arm=lambda a:a.arm.replace(
        {NAMES[0]:"source_axes",NAMES[-1]:"source_axes_no_explicit_native"}))
    aligned=first.merge(exact,on=["scope","fold","file","boundary","rate","arm"],validate="one_to_one")
    assert len(aligned)==len(first)==len(exact)
    err=(aligned.mse_x-aligned.mse_y).abs().max()
    assert err<1e-8
    external=checked(OLD,"physical_leads.csv.gz")
    external=external[external.arm.isin(("mixed_direct_blank","mixed_node_motion")) & external.checkpoint.eq(480)].assign(checkpoint=0)
    pairs=[(a,b) for a in NAMES for b in ("fixed_motion","mixed_direct_blank","mixed_node_motion")]
    pairs.extend(((NAMES[0],NAMES[-1]),(NAMES[0],NAMES[1])))
    result=fit_scores(pd.concat((q,external),ignore_index=True),pairs,(480,))
    products={"physical_leads.csv.gz":q,"paired.csv":result,"coefficients.csv":pd.DataFrame(coefs)}
    for k,v in products.items():
        v.to_csv(OUT/k,index=False,compression=GZIP if k.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(definition),first_frame_precision_max=float(err),
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in products}))
    print(result.query("view=='full'&rate==0&reference=='fixed_motion'&metric in ['mse','first','dynamic','lag1','lag4']")[
        ["scope","arm","metric","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
