"""Evaluate physically matched source-error directions without a deployment archive."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from analogue_geometry import (ARMS, equality, fitted_gain, power, rescale,
                               retrieval, scale, untile, view)
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
SEED=42


def calibration(part):
    actions, _, _, _ = retrieval(part,part)
    equal=equality(actions)
    result={arm:fitted_gain(part,d) for arm,d in actions.items()}
    result["equal"]=fitted_gain(part,equal["history"])
    return result


def compute(q, donor, scales):
    act, chosen, details, shortlist=retrieval(donor,q)
    eq=equality(act)
    point={f"raw_{k}":scale(q,d,scales[k]) for k,d in act.items()}
    point.update({f"equal_{k}":scale(q,d,scales["equal"]) for k,d in eq.items()})
    norms=torch.stack([power(x) for n,x in point.items() if n.startswith("equal_")])
    torch.testing.assert_close(norms,norms[:1].expand_as(norms),atol=1e-10,rtol=2e-5)
    # Candidate order and energy are set with lawful inputs. The held future only
    # participates in this explicitly diagnostic selection among fixed directions.
    a=rescale(shortlist,power(point["equal_history"]).sqrt()[...,None])
    both=torch.cat((point["equal_history"].unsqueeze(-2),a),dim=-2)
    err=q.error.unsqueeze(-2)
    pick=(both-err).square().mean(-1).argmin(-1,keepdim=True)
    point["offline_shell_oracle"]=both.gather(-2,pick.unsqueeze(-1).expand(-1,-1,-1,both.shape[-1])).squeeze(-2)
    return point,chosen,details


def aggregate_record(p,q,role,fold,medium,action,rights,summary):
    base=q.anchor
    err=p.data["y"]-base
    ids=q.rows[["file","group","boundary","rate"]].to_dict("records")
    for k,delta in action.items():
        physical=untile(delta)
        forecast=base+physical
        records(rights,p,fold,k,0,SEED,forecast.cpu())
        mse=(err-physical).square().mean((1,2,3,4))
        old=err.square().mean((1,2,3,4))
        energy=physical.square().mean((1,2,3,4))
        align=2*(err*physical).mean((1,2,3,4))
        torch.testing.assert_close(mse,old+energy-align,rtol=2e-5,atol=2e-8)
        if k.endswith("offline_shell_oracle"):
            minimum=power(q.error-action[k]).mean(0)
            ref=k.replace("offline_shell_oracle","equal_history")
            assert (minimum<=power(q.error-action[ref]).mean(0)+1e-8).all()
        for m,z in zip(ids,torch.stack((old,mse,align,energy),dim=1).tolist()):
            summary.append(dict(**m,scope=p.scope,role=role,fold=fold,donor_medium=medium,
                                arm=k,base=z[0],mse=z[1],twice_alignment=z[2],energy=z[3]))


def matches(p,q,donor,i,fold,label,counts,summary):
    file_index, files=pd.factorize(donor.rows.file,sort=True)
    keys=q.rows[["file","boundary","rate","group"]].to_dict("records")
    chosen,details=i
    for k in ARMS:
        roster=torch.as_tensor(file_index,device=chosen[k].device)[chosen[k]]
        d,c=details[k]
        table=torch.stack((d.mean((0,2)),c.mean(0)),dim=1).tolist()
        for index,(m,v) in enumerate(zip(keys,table)):
            counts.append(dict(**m,scope=p.scope,fold=fold,role=label,arm=k,
                               history_distance=v[0],coherence=v[1]))
            hist=torch.bincount(roster[:,index].flatten(),minlength=len(files)).tolist()
            summary.extend(dict(**m,scope=p.scope,fold=fold,role=label,arm=k,donor_file=files[j],count=n)
                           for j,n in enumerate(hist) if n)


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    bank=MatchedWindows()
    out=ROOT/"diagnostic"/role
    out.mkdir(exist_ok=True,parents=True)
    baseline=FITS/f"{role}_prefix_{SEED}_480"
    rights,summary,counters,donors,coefficients = [],[],[],[],[]
    for fold in range(len(FOLDS)):
        a,b,panels,matched,_,cutoff,*_=bank.fold(fold)
        total=len(a.data["rows"])
        selected=matched_ids(matched,total)
        slots={"measured":(a,selected["measured"])}
        if role=="mixed":
            slots["numerical"]=(b,[i-total for i in selected["numerical"]])
        anchor,_=strategy(role,fold,SEED,cutoff)
        support={}
        for media,(p,ix) in slots.items():
            part=view(p,ix,anchor(p,ix))
            scales=calibration(part)
            support[media]=part,scales,set(tensor_keys(p.data["x"][ix]))
            for arm, values in scales.items():
                coefficients.extend(dict(fold=fold,donor_medium=media,arm=arm,rate=k,scale=v.item())
                                    for k,v in values.items())
        for p in panels:
            ix=slice(None)
            v=view(p,ix,anchor(p,ix))
            native_media="measured" if p.scope.startswith("measured") else "numerical"
            primary=native_media if role=="mixed" else "measured"
            windows=set(tensor_keys(p.data["x"]))
            records(rights,p,fold,"analogue_anchor",0,SEED,v.anchor.cpu())
            for media,(donor,scales,seen) in support.items():
                assert seen.isdisjoint(windows)
                action,selected,detail=compute(v,donor,scales)
                status="same" if media==primary else "cross"
                if status=="cross":
                    action={f"cross_{k}":value for k,value in action.items()}
                aggregate_record(p,v,role,fold,media,action,rights,summary)
                matches(p,v,donor,(selected,detail),fold,status,counters,donors)
        print("Cross-original physical donor controls",role,fold,flush=True)
    q=with_columns(pd.DataFrame(rights))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not q.duplicated(key+["lead"]).any() and q.groupby(key).lead.nunique().eq(20).all()
    q.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(summary).to_csv(out/"signed_windows.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(counters).to_csv(out/"matching_windows.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(donors).to_csv(out/"source_original_use.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(coefficients).to_csv(out/"source_scalars.csv",index=False)
    save_receipt(out,"receipt.json",code={k:sha_file(ROOT/k) for k in
                 ("analogue_geometry.py","diagnose_analogues.py","PROTOCOL.md")},
                 archive=sha_file(RECORD/"receipt.json"),data=bank.provenance,
                 frozen_anchor=sha_file(baseline/"receipt.json"),new_native_denoises=0,
                 held_future_only_for_evaluation=True,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--role",choices=("measured","mixed"),default="measured")
    a=cli.parse_args()
    configure()
    run(a.role)
