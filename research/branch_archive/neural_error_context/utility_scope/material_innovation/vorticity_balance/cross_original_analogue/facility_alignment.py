"""Score signed alignment against each frozen point on the older external facility."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import CACHE,sha_file
from fit_horizon_state import save_receipt
from fit_pair_state import ROOT
from replay_hidden_poitiers import ARCHIVE, get_observed
from run_innovations import read_json


def issued(path):
    note=read_json(path)
    cache=CACHE/note["prediction_cache"]
    assert note["future_labels_read"]==0 and sha_file(cache)==note["tensor"]
    return note,torch.load(cache,map_location="cpu",weights_only=True)


def run(role):
    data,key,identity=get_observed()
    before=ROOT.parent/"issued_stage_directions"/"facility"/"issue.json"
    current=ROOT/"facility"/role/"issue.json"
    prior,c=issued(before)
    follow,point=issued(current)
    assert prior["source"]==follow["source"]==identity
    report=ARCHIVE/"target.json"
    proof=read_json(report)
    target=CACHE/f"{key}-labels.pt"
    assert sha_file(target)==proof["labels"] and proof["issue"]==identity
    trial=torch.load(target,map_location="cpu",weights_only=True)
    center=c[f"{role}_anchor"]
    err=trial["y"]-center
    mask=trial["mask"].bool()
    if mask.ndim==4:
        mask=mask.unsqueeze(1)
    valid=mask.expand_as(err)
    weight=valid.sum(dim=(1,3,4))
    assert (weight>0).all()
    reduced=lambda x:(torch.where(valid,x,0.).sum(dim=(1,3,4))/weight).mean(dim=1)
    rows=[]
    for arm,y in point.items():
        d=y-center
        block=torch.stack((reduced(err.square()), reduced((err-d).square()), reduced(2*err*d),
                           reduced(d.square())),dim=1)
        torch.testing.assert_close(block[:,1],block[:,0]-block[:,2]+block[:,3],rtol=2e-5,atol=2e-8)
        fields=["file","group","origin","rate"]
        rows.extend(dict(**{k:r[k] for k in fields},arm=arm,base=s[0],mse=s[1],alignment=s[2],energy=s[3])
                    for r,s in zip(data["rows"],block.tolist()))
    out=ROOT/"facility_alignment"/role
    out.mkdir(exist_ok=True,parents=True)
    table=pd.DataFrame(rows)
    table.to_csv(out/"window_terms.csv",index=False)
    p=table.groupby(["arm","file"])[["base","mse","alignment","energy"]].mean().groupby(level="arm").mean()
    q=p.assign(gain_pct=100*(1-p.mse/p.base),alignment_pct=100*p.alignment/p.base,energy_pct=100*p.energy/p.base)
    q.to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),target=sha_file(report),issue=sha_file(current),
                 anchor=sha_file(before),new_native_denoises=0,new_confirmation_opened=0)
    print(q.round(7).to_string())


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("--role",choices=("measured","mixed"),default="measured")
    run(c.parse_args().role)
