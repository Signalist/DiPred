"""Separate source means, per-window means, and signed dynamic transfer."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from analogue_geometry import fitted_gain, power, rescale, retrieval, scale, untile, view
from data_band import MatchedWindows
from diagnose_analogues import aggregate_record
from fit_episode import FITS, strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from medium_matching import matched_ids
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent


def unconditional(donor,q):
    a,b=donor.rows,q.rows
    same_rate=a.rate.to_numpy()[None,:]==b.rate.to_numpy()[:,None]
    other_group=a.group.to_numpy()[None,:]!=b.group.to_numpy()[:,None]
    other_file=a.file.to_numpy()[None,:]!=b.file.to_numpy()[:,None]
    keep=torch.as_tensor(same_rate&other_group&other_file,device=donor.error.device)
    w=donor.error.new_tensor(1/a.file.map(a.file.value_counts()).to_numpy())
    w=w*keep
    w=w/w.sum(dim=-1,keepdim=True)
    return torch.einsum("qi,sid->sqd",w,donor.error)


def time_mean(e):
    x=e.unflatten(-1,(2,20,2,2))
    return x.mean(dim=-3,keepdim=True).expand_as(x).flatten(-4)


def components(donor,q):
    actions,*_=retrieval(donor,q)
    h,b,w=(actions[k] for k in ("history","native","shifted"))
    a=unconditional(donor,q)
    candidate=dict(global_mean=a,analogue_history=h,analogue_native=b,
                   history_anomaly=h-a,native_anomaly=b-a,shifted_anomaly=w-a,
                   history_steady=time_mean(h),native_steady=time_mean(b))
    dyn={k:v-time_mean(v) for k,v in (("history_dynamic",h),("native_dynamic",b),("shifted_dynamic",w))}
    level=power(dyn["history_dynamic"]).sqrt()
    stable=torch.stack([power(v)>1e-15 for v in dyn.values()]).all(0)
    for key,val in dyn.items():
        torch.testing.assert_close(time_mean(val),torch.zeros_like(val),atol=5e-8,rtol=0)
        candidate[key]=rescale(val,level*stable)
    return candidate


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    out=ROOT/"components"
    out.mkdir(exist_ok=True,parents=True)
    forecast,risk,scales=[],[],[]
    for fold in range(len(FOLDS)):
        a,_,panels,matches,_,cutoff,*_=data.fold(fold)
        ids=matched_ids(matches,len(a.data["rows"]))["measured"]
        method,proxy=strategy("measured",fold,42,cutoff)
        donor=view(a,ids,method(a,ids))
        prior=components(donor,donor)
        weights={n:fitted_gain(donor,d) for n,d in prior.items()}
        for key in ("native_dynamic","shifted_dynamic"):
            weights[key]=weights["history_dynamic"]
        for arm,c in weights.items():
            scales.extend(dict(fold=fold,arm=arm,rate=k,scale=v.item()) for k,v in c.items())
        for p in panels:
            q=view(p,slice(None),method(p,slice(None)))
            evaluation={k:scale(q,v,weights[k]) for k,v in components(donor,q).items()}
            # This arm combines independently fitted orthogonal components.
            evaluation["history_two_scales"]=evaluation["history_steady"]+evaluation["history_dynamic"]
            records(forecast,p,fold,"analogue_anchor",0,42,q.anchor.cpu())
            aggregate_record(p,q,"measured",fold,"measured",evaluation,forecast,risk)
        print("Common source bias, dynamic direction and matched anchor",fold,flush=True)
    table=with_columns(pd.DataFrame(forecast))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(risk).to_csv(out/"signed_windows.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(scales).to_csv(out/"scalars.csv",index=False)
    save_receipt(out,"receipt.json",code={k:sha_file(ROOT/k) for k in ("split_analogue_actions.py",
                                                                       "analogue_geometry.py","diagnose_analogues.py")},
                 diagnostic=sha_file(ROOT/"diagnostic/measured/receipt.json"),
                 anchor=sha_file(FITS/"measured_prefix_42_480/receipt.json"),
                 data=data.provenance,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
