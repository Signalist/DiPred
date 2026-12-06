"""Pair fixed combination and both fitted diagnostics on identical error curves."""

import json

import pandas as pd

from analyze_alignment import paired, render
from fit_material import METRICS
from kinematics_data import digest
from replicate_bands import HERE, OUT as EXPANDED
from orthogonal_bands import OUT as ORTHOGONAL

OUT=HERE/"midpoint"
CORE=("native","simple_refit","ordinary_logit")
LABELS=dict(native="Native DiPred",simple_refit="Frozen SimpleRes",ordinary_logit="Ordinary combination",
            midpoint="Fixed 50/50 combination",native_signed_midpoint="Combination plus orthogonal residual",
            direct_unconstrained="Direct band readout",signed_unconstrained="Signed band readout")


def main():
    OUT.mkdir(exist_ok=True)
    fixed=pd.read_csv(ORTHOGONAL/"physical_leads.csv.gz",low_memory=False)
    regression=pd.read_csv(EXPANDED/"physical_leads.csv.gz",low_memory=False)
    regression=regression[regression.fit.eq("registry")].drop(columns="fit")
    identities=["panel","stratum","role","domain","file","rate","member","origin","shift","lead","arm"]
    control=fixed[fixed.arm.isin(CORE)].merge(regression[regression.arm.isin(CORE)],on=identities,validate="one_to_one")
    assert len(control)==8100 and (control.mse_x-control.mse_y).abs().max()<1e-11
    selected=regression[regression.arm.isin(("core_direct","native_signed"))].copy()
    selected["arm"]=selected.arm.map(dict(native_signed="signed_unconstrained",core_direct="direct_unconstrained"))
    values=pd.concat((fixed[fixed.arm.isin(LABELS)],selected),ignore_index=True)
    assert not values.duplicated(identities).any()
    keys=["panel","stratum","role","domain","file","rate","arm"]
    values=values.assign(first=values.mse.where(values.lead.eq(1)),early5=values.mse.where(values.lead.le(5)),
                         late5=values.mse.where(values.lead.ge(16)))
    records=values.groupby(keys)[list(METRICS)].mean().reset_index()
    records.to_csv(OUT/"physical_files.csv",index=False)
    output=[]
    for group,frame in records.groupby(keys[:2]):
        for ref in sorted(set(frame.arm)-{"midpoint"}):
            pair=frame[frame.arm.isin(("midpoint",ref))]
            for metric in METRICS[:8]:
                stats=paired(pair,metric,"arm","midpoint",ref)
                output.append(dict(panel=group[0],stratum=group[1],arm="midpoint",ref=ref,metric=metric,**stats))
    pd.DataFrame(output).to_csv(OUT/"paired.csv",index=False)
    curves=values.groupby([*keys,"lead"]).mse.mean().groupby(level=[*keys[:2],"arm","lead"]).mean().reset_index()
    curves.to_csv(OUT/"curves.csv",index=False)
    for (panel,stratum),g in curves.groupby(keys[:2]):
        m=g.pivot(index="lead",columns="arm",values="mse")
        assert list(m.index)==list(range(1,21))
        render(m,LABELS,OUT/f"{panel}_{stratum}")
    verified=dict(code=digest(HERE/"compare_midpoint.py"), unconstrained=digest(EXPANDED/"receipt.json"),
                  projected=digest(ORTHOGONAL/"receipt.json"), exactly_matched_leads=len(control),
                  physical_leads=len(values),independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(verified,indent=2)+"\n")


if __name__=="__main__":
    main()
