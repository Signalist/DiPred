"""Evaluate already matched weights on unseen originals at common intermediate times."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from excitation_data import POOLS,ROOT
from fit_excitation_coverage import ARMS,OUT as FIT,STEPS,prep
from fit_numerical import terms
from fit_operator import predict,restore as restore_field
from fit_regime_probe import evaluate,restore as restore_probe
from fit_signed_state import inputs,readouts
from regime_data import CENTER,HISTORY,cue_pack
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_excitation_coverage import paired
from score_external import GZIP
from score_signed_state import exact,signed

OUT=ROOT/"period"


def middle(seed,middle,encoded):
    base=FIT/str(seed)
    receipt=read_json(base/"receipt.json")
    logs,diagnosis=[],[]
    for fold,g in enumerate(FOLDS):
        _,j=fold_arrays(middle["rows"].to_dict("records"),g)
        assert all(int(n) in g for n in middle["rows"].iloc[j].group)
        phase=inputs(middle,j)
        for label,field in middle["refs"].items():
            if label in (CENTER,HISTORY,"native"):
                logs.extend(readouts(phase,field[j],label,0,seed,"numerical",fold))
        for arm in ARMS:
            style=arm.split("_")[1]
            if arm.startswith("projection"):
                q=cue_pack(middle["fixed"][j],tuple(e[j] for e in middle["extras"]),style)
            for group in POOLS:
                label=group+"_"+arm
                key=f"{fold}/{label}"
                if key not in receipt["fits"]:
                    continue
                folder=base/key
                assert sha_file(folder/"receipt.json")==receipt["fits"][key]
                for s in STEPS:
                    if arm.startswith("projection"):
                        with torch.inference_mode():
                            coeff=restore_probe(folder,q.shape[1],s)(q)*middle["active"][j]
                        a,b,_=evaluate(phase,middle,j,coeff,label,s,seed,fold)
                        logs.extend(a)
                        diagnosis.extend(b)
                    else:
                        mode="solve_aligned" if style=="signed" else "solve_blank"
                        pred=predict(restore_field(folder,s,False),encoded,j,mode)
                        logs.extend(readouts(phase,pred,label,s,seed,"numerical",fold))
                        diagnosis.extend(terms(phase,middle["c"][j].cpu(),pred,label,s,seed,fold))
        print(seed,fold,"mid-trajectory holdouts scored",flush=True)
    p=pd.DataFrame(logs)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    k=["file","boundary","rate","arm","checkpoint"]
    assert p.groupby(k).lead.nunique().eq(20).all()
    return p.assign(scope="original_middle"),pd.DataFrame(diagnosis).assign(scope="original_middle")


def join_period(new,old):
    e=old[old.scope.eq("original_endpoints")]
    broad=old[old.scope.eq("broader_middle")]
    return pd.concat((new,broad,e[e.boundary.eq(38)].assign(scope="original_38"),
                      e[e.boundary.eq(956)].assign(scope="original_956")),ignore_index=True)


def main(seeds):
    data,enc,pin=prep()
    _,original,_=data
    _,middle_field,_=enc
    dest=OUT/("_".join(map(str,seeds)))
    dest.mkdir(parents=True,exist_ok=True)
    raw,physics,directions,tests=[],[],[],[]
    proofs,decompose={},{}
    for seed in seeds:
        folder=FIT/str(seed)
        old_data=checked(folder,"physical_leads.csv.gz")
        old_diagnosis=checked(folder,"signed_leads.csv.gz")
        p,d=middle(seed,original,middle_field)
        decompose[str(seed)]=exact(p,d)
        raw.append(p)
        z=join_period(p,old_data)
        directions.append(join_period(d,old_diagnosis))
        physics.append(z)
        tests.extend(paired(z,str(seed)))
        proofs[str(seed)]=sha_file(folder/"receipt.json")
    all_data=pd.concat(physics,ignore_index=True)
    if len(seeds)>1:
        tests.extend(paired(all_data,"all"))
    score=pd.DataFrame(tests)
    score.to_csv(dest/"paired.csv",index=False)
    pd.concat(raw,ignore_index=True).to_csv(dest/"middle_leads.csv.gz",index=False,compression=GZIP)
    diag=pd.concat(directions,ignore_index=True)
    pd.concat([signed(p).assign(scope=s) for s,p in diag.groupby("scope")],ignore_index=True).to_csv(dest/"signed_summary.csv",index=False)
    write(dest/"receipt.json",dict(protocol=sha_file(ROOT/"TIMING_PROTOCOL.md"),code=sha_file(__file__),fits=proofs,
        inputs=pin,decomposition=decompose,updates=0,new_native_denoises=0,new_confirmation_opened=0,
        products={f.name:sha_file(f) for f in dest.iterdir() if f.name!="receipt.json"}))
    cols=["seed_set","scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi"]
    print(score.query("view=='full' & metric=='mse' & rate==0 & arm in ['broad_field_blank','broad_field_signed']")
          .loc[:,cols].round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[42])
    main(parser.parse_args().seeds)
