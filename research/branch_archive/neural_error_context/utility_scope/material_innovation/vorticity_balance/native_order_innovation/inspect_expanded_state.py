"""Measure forward dependence on observed support in the frozen enlarged-source signed heads."""

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_larger_sources import OUT as LARGER
from fit_native_order import ROOT,from_panels
from fit_operator import predict,restore
from fit_signed_state import inputs,readouts
from probe_repeatability import PANEL_NAMES,load_panels
from regime_data import moments,spread
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_orthogonal_confidence import comparisons


OUT=ROOT/"expanded_state_audit"
SEEDS=(42,7,109)


def main():
    panels,encoded,identity=load_panels()
    reverse=tuple(from_panels(p,q,"reversed") for p,q in zip(panels,encoded))
    OUT.mkdir(parents=True,exist_ok=True)
    raw,energy=[],[]
    hashes={}
    for seed in SEEDS:
        path=LARGER/str(seed)
        proof=read_json(path/"receipt.json")
        hashes[str(seed)]=sha_file(path/"receipt.json")
        receipt=checked(path,"physical_leads.csv.gz")
        reproduced=[]
        for fold,held in enumerate(FOLDS):
            name=f"{fold}/expanded_signed"
            loc=path/name
            assert sha_file(loc/"receipt.json")==proof["fits"][name]
            net=restore(loc,480,False)
            for scope,p,q,alternate in zip(PANEL_NAMES,panels,encoded,reverse):
                _,j=fold_arrays(p["rows"].to_dict("records"),held)
                a,b,c=(predict(net,q,j,mode) for mode in ("solve_aligned","solve_blank","solve_mismatch"))
                rev=predict(net,alternate,j,"solve_aligned")
                d=a-b
                shifted=c-b
                u=moments(d,d)
                v=moments(shifted,shifted)
                match=shifted*spread((u/v.clamp_min(1e-14)).sqrt())+b
                sample=p["rows"].iloc[j][["file","boundary","rate","group"]].copy()
                sample["support_energy"]=u.mean((1,2,3,4)).numpy()
                sample["matched_error"]=(moments(match-b,match-b)-u).abs().mean((1,2,3,4)).numpy()
                sample["state_dot"]=(moments(p["y"][j].cpu()-b,d)).mean((1,2,3,4)).numpy()
                energy.append(sample.assign(scope=scope,seed=seed))
                meta=inputs(p,j)
                for label,y in (("signed",a),("masked",b),("mismatched",c),("same_energy_mismatch",match),("reversed_native",rev)):
                    reproduced.extend(dict(z,scope=scope) for z in readouts(meta,y,label,480,seed,"numerical",fold))
        r=pd.DataFrame(reproduced)
        keys=["scope","file","boundary","rate","lead","seed"]
        original=receipt[(receipt.arm=="expanded_signed")&receipt.checkpoint.eq(480)]
        compare=r[r.arm=="signed"][keys+["mse"]].merge(original[keys+["mse"]],on=keys,validate="one_to_one")
        assert len(compare)==len(original) and (compare.mse_x-compare.mse_y).abs().max()<5e-9
        raw.append(r)
    p=pd.concat(raw,ignore_index=True)
    p=p.assign(first=p.mse.where(p.lead.eq(1)),early5=p.mse.where(p.lead.le(5)),late5=p.mse.where(p.lead.ge(16)))
    p.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(energy,ignore_index=True).to_csv(OUT/"support_energy.csv",index=False)
    pairs=[("signed",b) for b in ("masked","mismatched","same_energy_mismatch","reversed_native")]
    table=comparisons(p,pairs)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),data=identity,weights=hashes,updates=0,new_native_denoises=0,
                                  new_confirmation_opened=0,
                                  products={f.name:sha_file(f) for f in OUT.iterdir() if f.name!="receipt.json"}))
    cols=["scope","reference","effect_pct","file_lo","file_hi"]
    print(table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")[cols].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()
