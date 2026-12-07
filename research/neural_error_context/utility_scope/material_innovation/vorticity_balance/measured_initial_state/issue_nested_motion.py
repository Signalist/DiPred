"""Issue group-held training predictions of the stronger measured motion corrector."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE,save
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as PRIOR
import fit_operator
from fit_measured_scope import STEPS,format_inputs,with_columns
from fit_middle_coverage import OUT as PREVIOUS
from fit_signed_state import inputs,readouts
from initial_inputs import KEYS,ROOT,SEED,fold,inner_draws,sources
from run_innovations import read_json
from score_components import checked

OUT = ROOT/"nested_motion"


def run():
    panels,groups,middle,evidence = sources()
    nested = checked(PRIOR,"nested_groups.csv")
    outer_receipt = read_json(PREVIOUS/"receipt.json")
    OUT.mkdir(exist_ok=True)
    definition = OUT/"definition.json"
    bind = dict(code=sha_file(__file__),data=sha_file(ROOT/"initial_inputs.py"),
                protocol=sha_file(ROOT/"ANCHOR_PROTOCOL.md"),archive=evidence,
                prior=sha_file(PRIOR/"receipt.json"),outer=sha_file(PREVIOUS/"receipt.json"),
                seed=SEED,steps=list(STEPS))
    if not definition.exists():
        write(definition,bind)
    assert read_json(definition)==bind
    final = OUT/"receipt.json"
    if final.exists():
        proven=read_json(final)
        assert proven["cache_sha256"]==sha_file(CACHE/proven["cache"])
        return
    packed,proofs,checks,roster = [],{},[],[]
    fit_operator.STEPS=STEPS
    for j,hold in enumerate(groups):
        original,added,whole,panel,legal,ids,scope = fold(panels,hold,middle,j)
        split = nested[nested.fold.eq(j)].set_index("group").inner
        a = original["rows"].group.map(split)
        b = whole["rows"].group.map(split)
        assert a.notna().all() and b.notna().all()
        donor = format_inputs(whole,"motion")
        target = format_inputs(legal,"motion")
        issued = torch.empty_like(donor["c"],device="cpu")
        for inner in (0,1,2):
            train = np.flatnonzero(a.to_numpy()!=inner).tolist()
            verify = np.flatnonzero(b.to_numpy()==inner).tolist()
            order = inner_draws(original,added,j,train)
            used = {v for batch in order for v in batch}
            assert used.isdisjoint(verify)
            assert set(whole["rows"].iloc[list(used)].group).isdisjoint(whole["rows"].iloc[verify].group)
            key = f"{j}/{inner}"
            folder = OUT/key
            fit_operator.train_model(donor,"solve_aligned",SEED,order,folder,sha_file(definition),False)
            proofs[key] = sha_file(folder/"receipt.json")
            issued[verify] = fit_operator.predict(fit_operator.restore(folder,480),donor,verify,"solve_aligned")
            roster.append(pd.DataFrame(dict(fold=j,inner=inner,train_windows=len(used),predicted_windows=len(verify),
                     train_groups=[sorted(set(whole["rows"].iloc[list(used)].group))],
                     held_groups=[sorted(set(whole["rows"].iloc[verify].group))])))
            print(j,inner,"issued grouped training direct",flush=True)
        assert issued.isfinite().all()
        name = f"{j}/mixed_direct_motion"
        old = PREVIOUS/name
        assert sha_file(old/"receipt.json")==outer_receipt["fits"][name]
        v = fit_operator.predict(fit_operator.restore(old,480),target,list(range(len(ids))),"solve_aligned")
        packed.append(dict(scope=scope,train_rows=whole["rows"][KEYS].to_dict("records"),train=issued,
                           outer_rows=legal["rows"][KEYS].to_dict("records"),outer=v))
        rows = readouts(inputs(panel,ids),v,"mixed_direct_motion",480,SEED,"measured",j)
        checks.extend(dict(r,scope=scope) for r in rows)
    fields=["scope","fold","file","boundary","rate","lead"]
    prev=checked(PREVIOUS,"physical_leads.csv.gz").query("checkpoint==480 & arm=='mixed_direct_motion'")
    current=with_columns(pd.DataFrame(checks))
    check=current.merge(prev,on=fields,validate="one_to_one")
    assert len(check)==len(prev)==len(current)
    maximum=(check.mse_x-check.mse_y).abs().max()
    assert maximum<3e-8
    proof=OUT/"nested_groups.csv"
    pd.concat(roster,ignore_index=True).to_csv(proof,index=False)
    cache=CACHE/f"dipred-measured-motion-nested-{sha_file(definition)[:20]}.pt"
    save(dict(folds=packed,definition=sha_file(definition)),cache)
    write(final,dict(definition=sha_file(definition),fits=proofs,cache=cache.name,cache_sha256=sha_file(cache),
          max_outer_mse_delta=float(maximum),future_targets_in_cache=False,updates=len(proofs)*480,
          new_native_denoises=0,new_confirmation_opened=0,products={proof.name:sha_file(proof)}))


if __name__=="__main__":
    run()
