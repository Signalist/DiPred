"""Test whether moving confidence across space improves equal-energy corrections."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from cf_archive import HERE, SEEDS, read_cache
from confidence_model import correction, input_fields
from cylinder_data import BASE, ID
from fit_confidence import MODES, OUT, STEPS, process, restore, tag
from fit_material import set_device
from kinematics_data import digest
from motion_controls import RESULTS as MOTION
from physical_metrics import rows

TARGET=HERE/"spatial_audit"
MODALITIES=("aligned","observed","pure")


def fixed(db):
    return {int(k):v for k,v in db["input_scale"].items()}


def interventions(center,d,a):
    flat=a.mean((3,4),keepdim=True)
    local=correction(center,d,a)
    actual=local-center
    j=(actual.square().sum((1,3,4),keepdim=True)/d.square().sum((1,3,4),keepdim=True).clamp_min(1e-22)).sqrt()
    matched=center+d*j
    residual=(actual.square().sum((1,3,4))- (matched-center).square().sum((1,3,4))).abs().max()
    return dict(spatial=local,spatial_average=center+flat*d,energy_matched_flat=matched),float(residual)


def main():
    set_device()
    TARGET.mkdir(exist_ok=True)
    stamp=json.loads((OUT/"receipt.json").read_text())
    fixed_scale=fixed(json.loads((MOTION/"receipt.json").read_text()))
    raw,parts=[],[]
    max_err=0.
    for panel,bank,index,stored in read_cache():
        if panel=="fit":
            continue
        c,y=bank[BASE],bank["y"]
        facts=index[list(ID)].to_dict("records")
        fields={k:v for k,v in bank.items() if k!="y"}
        e=y-c
        for seed in SEEDS:
            root=OUT/str(seed)
            for mode in MODALITIES:
                family,evidence,_=MODES[mode]
                d=stored[tag(family,seed,False)]
                w=stamp["models"][str(seed)]["heads"][mode]
                assistant=restore(root,mode,STEPS[-1],w)
                _,gate=process(assistant,input_fields(fields,d,index,evidence,fixed_scale),c,d)
                choices,err=interventions(c,d,gate)
                max_err=max(max_err,err)
                oracle=(d*e).sum((1,3,4),keepdim=True)/d.square().sum((1,3,4),keepdim=True).clamp_min(1e-20)
                # A local diagnostic upper bound on the fixed correction direction at each physical lead.
                choices.update(frozen=c+d,baseline=c,oracle_flat=c+d*oracle.clamp(0,2))
                for method,q in choices.items():
                    for r in rows(facts,method,q,y,c):
                        raw.append(dict(r,gate_head=mode,seed=seed))
                    z=q-c
                    actual=(y-q).square().mean((1,3,4))
                    base=e.square().mean((1,3,4))
                    energy=z.square().mean((1,3,4))
                    align=(z*e).mean((1,3,4))
                    assert ((actual-base)-(energy-2*align)).abs().max()<2e-7
                    u=torch.stack((actual,base,energy,align),-1).cpu().tolist()
                    for k,series in zip(facts,u):
                        for j,(a,b,p,s) in enumerate(series,1):
                            parts.append(dict(k,gate_head=mode,seed=seed,arm=method,lead=j,score=a,base=b,
                                              correction_energy=p,signed_inner=s))
    table=pd.DataFrame(raw)
    assert len(table)==84*3*3*6*20
    assert max_err<2e-5
    table.to_csv(TARGET/"physical_leads.csv.gz",index=False)
    pd.DataFrame(parts).to_csv(TARGET/"signed_leads.csv.gz",index=False)
    tab=table.assign(first=table.mse.where(table.lead.eq(1)),late5=table.mse.where(table.lead.ge(16)))
    common=["panel","rate","file","role","domain","gate_head","arm"]
    marks=("mse","first","late5","dynamic","lag1","lag4")
    scores=tab.groupby([*common,"seed"])[list(marks)].mean().groupby(level=common).mean().reset_index()
    final=[]
    for (panel,rate,head),g in scores.groupby(["panel","rate","gate_head"]):
        for ref in ("frozen","baseline","spatial_average","energy_matched_flat","oracle_flat"):
            for metric in marks:
                sub=g[g.arm.isin(("spatial",ref))]
                final.append(dict(panel=panel,rate=rate,head=head,ref=ref,metric=metric,**paired(sub,metric,"arm","spatial",ref)))
    pd.DataFrame(final).to_csv(TARGET/"paired.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),confidence=digest(OUT/"receipt.json"),physical_leads=len(table),
                 absolute_max_energy_mismatch=max_err,independent_confirmation_opened=0,native_calls=0)
    (TARGET/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified equal-energy spatial interventions and signed terms",flush=True)


if __name__=="__main__":
    main()
