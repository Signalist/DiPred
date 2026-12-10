"""Separate corrections from spatial and endpoint-blend directions at a fixed center."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from cylinder_data import BASE, HERE, HISTORY, ID, read
from fit_cylinder_state import OUT, SNAPSHOTS, predict, restore
from fit_material import set_device
from kinematics_data import digest
from physical_metrics import rows
from sequence_model import ARMS, MAIN, low, synthesize
from transport_directions import group, length, remove, scalar, ungroup, unit

RESULTS = HERE/"attribution"
COMMON_ARMS = tuple(a for a in ARMS if a!="history_only")


def attribution(bank, table, changes):
    center,y=bank[BASE],bank["y"]
    old = (center-bank["midpoint"],bank["native_endpoint"]-bank["history_endpoint"],
           bank[HISTORY]-bank["history_endpoint"])
    basis = []
    for z in old:
        lowest = synthesize(low(z))
        basis.append(unit(remove(group(lowest.double()),basis)))
    rot = {k:group(v.double()) for k,v in changes.items()}
    perp = {k:remove(v,basis) for k,v in rot.items()}
    norms = torch.stack([length(v) for v in perp.values()])
    same = norms.amin(0)
    projections = {k:unit(v)*same for k,v in perp.items()}
    err = max(float((length(v)-same).abs().max()) for v in projections.values())
    assert err<1e-8
    measured = group((y-center).double())
    base = table[list(ID)].to_dict("records")
    score = rows(base,"baseline",center,y,center)
    detail = []
    for name,z in rot.items():
        removed = z-perp[name]
        attribution = {
            "actual":z,"existing_span":removed,"orthogonal":perp[name],"matched_orthogonal":projections[name]
        }
        for mode,v in attribution.items():
            p = center+ungroup(v,center.shape).float()
            score.extend(rows(base,f"{name}_{mode}",p,y,center))
        vector = torch.stack((scalar(z,z).flatten(1).sum(1),scalar(perp[name],perp[name]).flatten(1).sum(1),
                              scalar(z,measured).flatten(1).sum(1),scalar(perp[name],measured).flatten(1).sum(1)),1).cpu().tolist()
        for key,(a,b,c,d) in zip(base,vector):
            detail.append(dict(key,arm=name,energy=a,energy_outside_span=b,signed_inner=c,signed_inner_outside_span=d))
    return score,detail,err


def main():
    set_device()
    RESULTS.mkdir(exist_ok=True)
    checkpoint = SNAPSHOTS[-1]
    root = OUT/"42"
    stamp = json.loads((root/"receipt.json").read_text())
    assert stamp["code"]==digest(HERE/"fit_cylinder_state.py")
    scores,details,err=[],[],[]
    models = {arm:restore(arm,checkpoint,root,stamp) for arm in COMMON_ARMS}
    for role,bank,table in read():
        if role=="fit":
            continue
        fields = {k:v for k,v in bank.items() if k!="y"}
        updates = {a:predict(m,fields,table,a)-fields[BASE] for a,m in models.items()}
        score,detail,wrong = attribution(bank,table,updates)
        scores.extend(score)
        details.extend(detail)
        err.append(wrong)
    z = pd.DataFrame(scores)
    assert len(z)==84*20*(1+4*len(COMMON_ARMS))
    z.to_csv(RESULTS/"physical_leads.csv.gz",index=False)
    pd.DataFrame(details).to_csv(RESULTS/"directions.csv",index=False)
    f = z.assign(first=z.mse.where(z.lead.eq(1)),late5=z.mse.where(z.lead.ge(16)))
    comparisons = []
    for (panel,rate),w in f.groupby(["panel","rate"]):
        for mode in ("actual","existing_span","orthogonal","matched_orthogonal"):
            lead = f"{MAIN}_{mode}"
            for ref in ("baseline",*(f"{a}_{mode}" for a in COMMON_ARMS if a!=MAIN)):
                subset = w[w.arm.isin((lead,ref))]
                for metric in ("mse","first","late5","dynamic","lag1","lag4"):
                    result = paired(subset,metric,"arm",lead,ref)
                    comparisons.append(dict(panel=panel,rate=rate,mode=mode,ref=ref,metric=metric,**result))
    pd.DataFrame(comparisons).to_csv(RESULTS/"paired.csv",index=False)
    proof = dict(code=digest(Path(__file__)),training=digest(root/"receipt.json"),physical_leads=len(z),
                 matched_norm_max_abs=max(err),native_calls=0,independent_confirmation_opened=0)
    (RESULTS/"receipt.json").write_text(json.dumps(proof,indent=2)+"\n")
    print("Verified paired spatial/endpoint attribution on",len(z),"lead records",flush=True)


if __name__=="__main__":
    main()
